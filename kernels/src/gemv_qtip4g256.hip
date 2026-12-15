// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

// QTIP-4 GEMV: trellis-coded 4-bit weights, fused on-the-fly decode + matvec.
// The 4-bit sibling of gemv_qtip3g256 — 0.516 B/weight (marginally < MQ4's
// 0.531, with the trellis codebook instead of a uniform grid). Same computed
// 1MAD codebook and STATE_BITS=12 trellis; only the per-symbol width (4 vs 3)
// and the on-disk packing change.
//
// Block layout (132 B/group, produced by qtip::pack_qtip4_group):
//   bytes [0..4)   : f32 per-group scale
//   bytes [4..132) : 128 bytes nibble-packed 4-bit trellis symbols (256 weights),
//                    two symbols per byte (low nibble = even index) — the MQ4/HFQ4
//                    nibble convention.
//
// QTIP decode: value = `scale * codebook[state_i]`, where `state_i` is the
// bitshift-trellis state = the last STATE_BITS(=12) code bits. At 4 bits/symbol
// that is the **3** most-recent symbols ending at position i (12/4 = 3), vs the 4
// symbols of the 3-bit kernel. Decode stays embarrassingly parallel: each output
// needs only its own symbol plus the 2 preceding ones. The codebook is COMPUTED
// (QTIP 1MAD hash + baked zero-mean/unit-var renorm), identical to the 3-bit
// kernel and to the offline `qtip::build_codebook` / `decode_group_bits(.., 4)`.
//
// Weights are stored in the FWHT-rotated frame; the caller passes FWHT-rotated x
// (shared `mq_rotate_x` path), so the dot product is taken in the rotated basis.
//
// Per-thread work: 8 weights / thread × 32 threads (wave32) = 256 weights/block.

#include <hip/hip_runtime.h>

// build_codebook() renorm affine over the 2^12 states (computed in Rust, baked);
// identical to gemv_qtip3g256 — the codebook depends only on STATE_BITS.
#define QTIP_MEAN     (-0.0071028476f)
#define QTIP_INV_STD  (0.9959345134f)
#define QTIP_STATE_MASK 0xFFFu   // 12-bit trellis state

// QTIP "1MAD" computed codebook: state (12-bit) -> ~N(0,1). Matches
// qtip::decode_1mad exactly, then the baked affine renormalizes.
__device__ __forceinline__ float qtip_decode(unsigned int state) {
    unsigned int x = state & 0xFFFFFFFFu;
    x = x * 34038481u + 76625530u;           // wrapping mul-add (u32)
    unsigned int bs = (x & 0xFFu) + ((x >> 8) & 0xFFu)
                    + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    float raw = ((float)bs - 510.0f) * (1.0f / 147.800537109375f);
    return (raw - QTIP_MEAN) * QTIP_INV_STD;
}

// state_i = (s[i-2]<<8 | s[i-1]<<4 | s[i]) & 0xFFF — the last 3 symbols ending at
// i (same recurrence as decode_group_bits with bits=4; leading positions use 0).
#define ST4(a,b,c) ((((a)<<8)|((b)<<4)|(c)) & QTIP_STATE_MASK)

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_qtip4g256(
    const char* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const int groups_per_row = K / 256;
    const char* row_ptr = A + (long long)row * groups_per_row * 132;

    float acc = 0.0f;

    for (int g = 0; g < groups_per_row; g++) {
        const char* gptr = row_ptr + g * 132;
        const float scale = *reinterpret_cast<const float*>(gptr);
        const unsigned char* data = (const unsigned char*)(gptr + 4);

        // Own 32-bit symbol window (8 nibbles): symbol j = (pk >> 4j) & 0xf.
        const int boff = tid * 4;
        unsigned int pk = (unsigned int)data[boff]
                        | ((unsigned int)data[boff + 1] << 8)
                        | ((unsigned int)data[boff + 2] << 16)
                        | ((unsigned int)data[boff + 3] << 24);

        // 2 preceding symbols (global tid*8-2, -1) = nibbles 6,7 of the previous
        // thread's chunk. For tid==0 they are leading zeros (decoder starts at 0).
        unsigned int s_m2 = 0u, s_m1 = 0u;
        if (tid > 0) {
            const int pboff = (tid - 1) * 4;
            unsigned int ppk = (unsigned int)data[pboff]
                             | ((unsigned int)data[pboff + 1] << 8)
                             | ((unsigned int)data[pboff + 2] << 16)
                             | ((unsigned int)data[pboff + 3] << 24);
            s_m2 = (ppk >> 24) & 0xfu; // nibble 6 of prev chunk (pos-2)
            s_m1 = (ppk >> 28) & 0xfu; // nibble 7 of prev chunk (pos-1)
        }

        unsigned int q0 = pk & 0xfu;
        unsigned int q1 = (pk >> 4) & 0xfu;
        unsigned int q2 = (pk >> 8) & 0xfu;
        unsigned int q3 = (pk >> 12) & 0xfu;
        unsigned int q4 = (pk >> 16) & 0xfu;
        unsigned int q5 = (pk >> 20) & 0xfu;
        unsigned int q6 = (pk >> 24) & 0xfu;
        unsigned int q7 = (pk >> 28) & 0xfu;

        unsigned int st0 = ST4(s_m2, s_m1, q0);
        unsigned int st1 = ST4(s_m1, q0,  q1);
        unsigned int st2 = ST4(q0,   q1,  q2);
        unsigned int st3 = ST4(q1,   q2,  q3);
        unsigned int st4 = ST4(q2,   q3,  q4);
        unsigned int st5 = ST4(q3,   q4,  q5);
        unsigned int st6 = ST4(q4,   q5,  q6);
        unsigned int st7 = ST4(q5,   q6,  q7);

        const int base_idx = g * 256 + tid * 8;
        acc += scale * qtip_decode(st0) * x[base_idx]
             + scale * qtip_decode(st1) * x[base_idx + 1]
             + scale * qtip_decode(st2) * x[base_idx + 2]
             + scale * qtip_decode(st3) * x[base_idx + 3]
             + scale * qtip_decode(st4) * x[base_idx + 4]
             + scale * qtip_decode(st5) * x[base_idx + 5]
             + scale * qtip_decode(st6) * x[base_idx + 6]
             + scale * qtip_decode(st7) * x[base_idx + 7];
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);

    if (tid == 0) y[row] = acc;
}

// Residual variant: y[row] += W·x (o_proj/down_proj into the residual stream).
// Identical decode; only the final store accumulates.
__launch_bounds__(32, 16)
extern "C" __global__ void gemv_qtip4g256_residual(
    const char* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const int groups_per_row = K / 256;
    const char* row_ptr = A + (long long)row * groups_per_row * 132;

    float acc = 0.0f;

    for (int g = 0; g < groups_per_row; g++) {
        const char* gptr = row_ptr + g * 132;
        const float scale = *reinterpret_cast<const float*>(gptr);
        const unsigned char* data = (const unsigned char*)(gptr + 4);

        const int boff = tid * 4;
        unsigned int pk = (unsigned int)data[boff]
                        | ((unsigned int)data[boff + 1] << 8)
                        | ((unsigned int)data[boff + 2] << 16)
                        | ((unsigned int)data[boff + 3] << 24);

        unsigned int s_m2 = 0u, s_m1 = 0u;
        if (tid > 0) {
            const int pboff = (tid - 1) * 4;
            unsigned int ppk = (unsigned int)data[pboff]
                             | ((unsigned int)data[pboff + 1] << 8)
                             | ((unsigned int)data[pboff + 2] << 16)
                             | ((unsigned int)data[pboff + 3] << 24);
            s_m2 = (ppk >> 24) & 0xfu;
            s_m1 = (ppk >> 28) & 0xfu;
        }

        unsigned int q0 = pk & 0xfu;
        unsigned int q1 = (pk >> 4) & 0xfu;
        unsigned int q2 = (pk >> 8) & 0xfu;
        unsigned int q3 = (pk >> 12) & 0xfu;
        unsigned int q4 = (pk >> 16) & 0xfu;
        unsigned int q5 = (pk >> 20) & 0xfu;
        unsigned int q6 = (pk >> 24) & 0xfu;
        unsigned int q7 = (pk >> 28) & 0xfu;

        unsigned int st0 = ST4(s_m2, s_m1, q0);
        unsigned int st1 = ST4(s_m1, q0,  q1);
        unsigned int st2 = ST4(q0,   q1,  q2);
        unsigned int st3 = ST4(q1,   q2,  q3);
        unsigned int st4 = ST4(q2,   q3,  q4);
        unsigned int st5 = ST4(q3,   q4,  q5);
        unsigned int st6 = ST4(q4,   q5,  q6);
        unsigned int st7 = ST4(q5,   q6,  q7);

        const int base_idx = g * 256 + tid * 8;
        acc += scale * qtip_decode(st0) * x[base_idx]
             + scale * qtip_decode(st1) * x[base_idx + 1]
             + scale * qtip_decode(st2) * x[base_idx + 2]
             + scale * qtip_decode(st3) * x[base_idx + 3]
             + scale * qtip_decode(st4) * x[base_idx + 4]
             + scale * qtip_decode(st5) * x[base_idx + 5]
             + scale * qtip_decode(st6) * x[base_idx + 6]
             + scale * qtip_decode(st7) * x[base_idx + 7];
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);

    if (tid == 0) y[row] += acc;
}

// LUT variant. The hash decode above is ALU-bound (a quarter-rate 32-bit
// multiply per weight): 120 GB/s on gfx1151 at trunk shapes, half the
// bandwidth. Here a 256-thread block computes the 4096-entry codebook into LDS
// ONCE (16 per thread) and its 8 waves then stream QTIP4_LUT_ROWS rows, one
// LDS read per weight. The per-group scale multiplies the group's partial sum
// instead of every weight. Same decode, same results up to f32 reassociation.
#define QTIP4_LUT_ROWS 64
#ifndef QTIP4_V3_R
#define QTIP4_V3_R 4
#endif
#ifndef QTIP4_LUT_U
#define QTIP4_LUT_U 2
#endif

// MAXR > 1: up to MAXR activation rows (`nr`, x [nr][K], y [nr][M]) share
// each decoded weight -- a speculative verify reads the weight once, not per row.
template <bool RESIDUAL, int MAXR>
__device__ __forceinline__ void qtip4_gemv_lut_body(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K, int nr
) {
    // Indexed by the window bits as they lie in memory (oldest symbol in the
    // LOW nibble), so the lookup is one shift + mask. The trellis state puts the
    // oldest symbol HIGH: entry r holds decode(nibble-reversed r).
    __shared__ float lut[4096];
    for (int r = threadIdx.x; r < 4096; r += 256)
        lut[r] = qtip_decode(((r & 0xFu) << 8) | (r & 0xF0u) | ((unsigned int)r >> 8));
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int groups_per_row = K / 256;
    const int r0 = blockIdx.x * QTIP4_LUT_ROWS;
    const int r1 = min(M, r0 + QTIP4_LUT_ROWS);
    for (int row = r0 + wave; row < r1; row += 8) {
        const char* row_ptr = A + (long long)row * groups_per_row * 132;
        float acc[MAXR];
        #pragma unroll
        for (int c = 0; c < MAXR; ++c) acc[c] = 0.0f;
        // QTIP4_LUT_U groups per step with every load issued before any
        // lookup: one 132-B group per wave in flight left the stream
        // latency-bound (~120 GB/s cache-cold, both decodes alike).
        for (int g0 = 0; g0 < groups_per_row; g0 += QTIP4_LUT_U) {
            unsigned int pk[QTIP4_LUT_U], pv[QTIP4_LUT_U];
            float sc[QTIP4_LUT_U];
            #pragma unroll
            for (int u = 0; u < QTIP4_LUT_U; ++u) {
                const int g = min(g0 + u, groups_per_row - 1);
                const char* gptr = row_ptr + g * 132;
                const unsigned int* data = (const unsigned int*)(gptr + 4);
                sc[u] = g0 + u < groups_per_row ? *reinterpret_cast<const float*>(gptr) : 0.0f;
                pk[u] = data[lane];
                pv[u] = lane > 0 ? data[lane - 1] : 0u;
            }
            #pragma unroll
            for (int u = 0; u < QTIP4_LUT_U; ++u) {
                const int g = min(g0 + u, groups_per_row - 1);
                // Symbols -2, -1 (prev nibbles 6, 7) then 0..7, 4 bits each, oldest low.
                const unsigned long long win =
                    ((unsigned long long)pk[u] << 8) | (unsigned long long)(pv[u] >> 24);
                float wv[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    wv[j] = sc[u] * lut[(unsigned int)(win >> (4 * j)) & 0xFFFu];
                #pragma unroll
                for (int c = 0; c < MAXR; ++c) {
                    if (c < nr) {
                        const float* xr = x + (long long)c * K + g * 256 + lane * 8;
                        const float4 xa = *(const float4*)xr;
                        const float4 xb = *(const float4*)(xr + 4);
                        acc[c] += wv[0] * xa.x + wv[1] * xa.y + wv[2] * xa.z + wv[3] * xa.w
                                + wv[4] * xb.x + wv[5] * xb.y + wv[6] * xb.z + wv[7] * xb.w;
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < MAXR; ++c) {
            if (c < nr) {
                float v = acc[c];
                for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
                if (lane == 0) {
                    float* yo = y + (long long)c * M + row;
                    if (RESIDUAL) *yo += v; else *yo = v;
                }
            }
        }
    }
}

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_lut(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    qtip4_gemv_lut_body<false, 1>(A, x, y, M, K, 1);
}

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_lut_residual(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    qtip4_gemv_lut_body<true, 1>(A, x, y, M, K, 1);
}

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_lut_rows(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K, int nr
) {
    qtip4_gemv_lut_body<false, 8>(A, x, y, M, K, nr);
}

// v2: the LUT kernel was still latency/traffic-bound (~180 GB/s cache-cold vs
// 234 for gemv_oq8_grouped_v2) -- 4-B weight loads plus a second load for the
// previous lane's symbols, and 8 B of f32 activation per weight byte (twice
// Oq8's ratio). Here each lane takes 16 B = 32 symbols (8 lanes per 256-group,
// 4 groups per wave step) with ONE 128-bit load; the 2 preceding symbols come
// from lane-1 by shuffle; the block stages x ONCE as f16 in LDS next to an f16
// codebook, and pairs of weights go through v_dot2_f32_f16.
typedef _Float16 qh2 __attribute__((ext_vector_type(2)));

template <bool RESIDUAL>
__device__ __forceinline__ void qtip4_gemv_v2_body(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    extern __shared__ _Float16 smem[];
    _Float16* lut = smem;          // 4096
    _Float16* xs = smem + 4096;    // K
    for (int r = threadIdx.x; r < 4096; r += 256)
        lut[r] = (_Float16)qtip_decode(((r & 0xFu) << 8) | (r & 0xF0u) | ((unsigned int)r >> 8));
    // Padded: 2 halves after every 32, so the 8 lanes of a group (64 B apart)
    // and the 4 groups of a step land on 32 distinct banks.
    #define XP(i) ((i) + (((i) >> 5) << 1))
    for (int i = threadIdx.x * 4; i < K; i += 1024) {
        const float4 v = *(const float4*)(x + i);
        xs[XP(i)] = (_Float16)v.x; xs[XP(i + 1)] = (_Float16)v.y;
        xs[XP(i + 2)] = (_Float16)v.z; xs[XP(i + 3)] = (_Float16)v.w;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int c = lane & 7;          // 16-B chunk within the group
    const int gl = lane >> 3;        // group slot within the step
    const int ng = K / 256;
    const int r0 = blockIdx.x * QTIP4_LUT_ROWS;
    const int r1 = min(M, r0 + QTIP4_LUT_ROWS);
    for (int row = r0 + wave; row < r1; row += 8) {
        const char* row_ptr = A + (long long)row * ng * 132;
        float acc = 0.0f;
        for (int g0 = 0; g0 < ng; g0 += 4) {
            const int g = g0 + gl;
            const bool live = g < ng;
            const char* gptr = row_ptr + (live ? g : 0) * 132;
            const uint4 w = *(const uint4*)(gptr + 4 + c * 16);
            const float sc = live ? *(const float*)gptr : 0.0f;
            // Top byte (symbols 30, 31) of lane-1's chunk = this chunk's two predecessors.
            unsigned int pb = __shfl_up(w.w, 1) >> 24;
            if (c == 0) pb = 0u;
            const unsigned int words[4] = {w.x, w.y, w.z, w.w};
            const _Float16* xg = xs + XP((live ? g : 0) * 256 + c * 32);
            float p = 0.0f;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned long long win =
                    ((unsigned long long)words[t] << 8) | (unsigned long long)(t == 0 ? pb : words[t - 1] >> 24);
                const qh2* xp = (const qh2*)(xg + t * 8);
                #pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    qh2 wv;
                    wv.x = lut[(unsigned int)(win >> (4 * j)) & 0xFFFu];
                    wv.y = lut[(unsigned int)(win >> (4 * (j + 1))) & 0xFFFu];
                    p = __builtin_amdgcn_fdot2(wv, xp[j >> 1], p, false);
                }
            }
            acc += sc * p;
        }
        for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down(acc, offset);
        if (lane == 0) {
            if (RESIDUAL) y[row] += acc; else y[row] = acc;
        }
    }
}

// v3: v2 with R rows per wave whose loads issue before any math. v2 kept one
// 16-B load per lane in flight (512 B per wave) and ran ~165 GB/s in decode.
template <bool RESIDUAL, int R>
__device__ __forceinline__ void qtip4_gemv_v3_body(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    extern __shared__ _Float16 smem[];
    _Float16* lut = smem;
    _Float16* xs = smem + 4096;
    for (int r = threadIdx.x; r < 4096; r += 256)
        lut[r] = (_Float16)qtip_decode(((r & 0xFu) << 8) | (r & 0xF0u) | ((unsigned int)r >> 8));
    for (int i = threadIdx.x * 4; i < K; i += 1024) {
        const float4 v = *(const float4*)(x + i);
        xs[XP(i)] = (_Float16)v.x; xs[XP(i + 1)] = (_Float16)v.y;
        xs[XP(i + 2)] = (_Float16)v.z; xs[XP(i + 3)] = (_Float16)v.w;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int c = lane & 7;
    const int gl = lane >> 3;
    const int ng = K / 256;
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float g_f32;
    const int r0 = blockIdx.x * QTIP4_LUT_ROWS;
    const int r1 = min(M, r0 + QTIP4_LUT_ROWS);
    for (int rb = r0 + wave * R; rb < r1; rb += 8 * R) {
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        for (int g0 = 0; g0 < ng; g0 += 4) {
            const int g = g0 + gl;
            const bool live = g < ng;
            const int gg = live ? g : 0;
            uint4 w[R];
            float sc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = min(rb + r, r1 - 1);
                const char* gptr = A + (row * ng + gg) * 132;
                w[r] = *(g_u4*)(gptr + 4 + c * 16);
                sc[r] = *(g_f32*)gptr;
            }
            const _Float16* xg = xs + XP(gg * 256 + c * 32);
            qh2 xv[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) xv[j] = ((const qh2*)(xg + (j >> 2) * 8))[j & 3];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                unsigned int pb = __shfl_up(w[r].w, 1) >> 24;
                if (c == 0) pb = 0u;
                const unsigned int words[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
                float p = 0.0f;
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const unsigned long long win =
                        ((unsigned long long)words[t] << 8) | (unsigned long long)(t == 0 ? pb : words[t - 1] >> 24);
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        qh2 wv;
                        wv.x = lut[(unsigned int)(win >> (4 * j)) & 0xFFFu];
                        wv.y = lut[(unsigned int)(win >> (4 * (j + 1))) & 0xFFFu];
                        p = __builtin_amdgcn_fdot2(wv, xv[t * 4 + (j >> 1)], p, false);
                    }
                }
                acc[r] += live ? sc[r] * p : 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r];
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
            if (lane == 0 && rb + r < r1) {
                if (RESIDUAL) y[rb + r] += v; else y[rb + r] = v;
            }
        }
    }
}

// v4: v2's lane mapping wasted the tail of every row whose group count is not
// a multiple of 4 (K=2560: 10 groups = 3 steps of 4, the last half dead) and
// kept one 16-B load per lane in flight. A wave here takes R consecutive rows
// as ONE flat list of 16-B chunks (rows are contiguous, so chunk i of the
// list is chunk i of the R*ng groups from rb*ng on) and each lane issues all J
// of its loads before any decode: K=2560, R=2 -> 160 chunks, 5 per lane, none
// dead. Requires R*ng*8 == 32*J. `rpb` rows per block (runtime, multiple of
// 8*R) so the block count can match the CU count.
template <bool RESIDUAL, int R, int J>
__device__ __forceinline__ void qtip4_gemv_v4_body(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K, int rpb
) {
    extern __shared__ _Float16 smem[];
    _Float16* lut = smem;
    _Float16* xs = smem + 4096;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int c = lane & 7;
    const int gl = lane >> 3;
    const int ng = K / 256;
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float g_f32;
    const int r0 = blockIdx.x * rpb;
    const int r1 = min(M, r0 + rpb);
    const long long glast = (long long)r1 * ng - 1;
    uint4 w[J];
    float sc[J];
    auto load = [&](int rb) {
        const long long gb = (long long)rb * ng + gl;
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            const char* gptr = A + min(gb + 4 * j, glast) * 132;
            w[j] = *(g_u4*)(gptr + 4 + c * 16);
            sc[j] = *(g_f32*)gptr;
        }
    };
    for (int r = threadIdx.x; r < 4096; r += 256)
        lut[r] = (_Float16)qtip_decode(((r & 0xFu) << 8) | (r & 0xF0u) | ((unsigned int)r >> 8));
    for (int i = threadIdx.x * 4; i < K; i += 1024) {
        const float4 v = *(const float4*)(x + i);
        xs[XP(i)] = (_Float16)v.x; xs[XP(i + 1)] = (_Float16)v.y;
        xs[XP(i + 2)] = (_Float16)v.z; xs[XP(i + 3)] = (_Float16)v.w;
    }
    __syncthreads();
    for (int rb = r0 + wave * R; rb < r1; rb += 8 * R) {
        load(rb);
        float acc[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        #pragma unroll
        for (int j = 0; j < J; ++j) {
            const int gi = gl + 4 * j;       // group within the R-row list
            const int rr = gi / ng;
            const int g = gi - rr * ng;
            unsigned int pb = __shfl_up(w[j].w, 1) >> 24;
            if (c == 0) pb = 0u;
            const unsigned int words[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
            const qh2* xg = (const qh2*)(xs + XP(g * 256 + c * 32));
            float p = 0.0f;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned long long win =
                    ((unsigned long long)words[t] << 8) | (unsigned long long)(t == 0 ? pb : words[t - 1] >> 24);
                #pragma unroll
                for (int jj = 0; jj < 8; jj += 2) {
                    qh2 wv;
                    wv.x = lut[(unsigned int)(win >> (4 * jj)) & 0xFFFu];
                    wv.y = lut[(unsigned int)(win >> (4 * (jj + 1))) & 0xFFFu];
                    p = __builtin_amdgcn_fdot2(wv, xg[t * 4 + (jj >> 1)], p, false);
                }
            }
            const float v = sc[j] * p;
            #pragma unroll
            for (int r = 0; r < R; ++r) acc[r] += rr == r ? v : 0.0f;
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r];
            for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
            if (lane == 0 && rb + r < r1) {
                if (RESIDUAL) y[rb + r] += v; else y[rb + r] = v;
            }
        }
    }
}

#define QTIP4_V4(NAME, RES, R, J) \
__launch_bounds__(256) \
extern "C" __global__ void NAME( \
    const char* __restrict__ A, const float* __restrict__ x, \
    float* __restrict__ y, int M, int K, int rpb \
) { qtip4_gemv_v4_body<RES, R, J>(A, x, y, M, K, rpb); }
QTIP4_V4(gemv_qtip4g256_v4_r2j5, false, 2, 5)
QTIP4_V4(gemv_qtip4g256_v4_r2j5_residual, true, 2, 5)
QTIP4_V4(gemv_qtip4g256_v4_r1j5, false, 1, 5)
QTIP4_V4(gemv_qtip4g256_v4_r1j5_residual, true, 1, 5)
QTIP4_V4(gemv_qtip4g256_v4_r2j4, false, 2, 4)
QTIP4_V4(gemv_qtip4g256_v4_r2j4_residual, true, 2, 4)
#undef QTIP4_V4

// Verify rows (2-8 x rows): the v1 rows kernel decoded each symbol per x row
// with a runtime row count and ran 4-bit trellis weights at 40-90 GB/s (5 rows,
// 12288x2560: 268 us vs 139 for the 8-bit A8 rows kernel at twice the bytes).
// Here NR x rows sit in LDS as f16, each lane decodes its 32 symbols ONCE per
// weight row (4 weight rows per wave: 2.1x v1 at 5 rows; 1 and 2 were
// slower) and reuses them across all NR rows.
// LDS (4096 + NR*(KC+KC/4))*2 B must fit 64 KB: the dispatch picks KC.
#define QTIP4_ROWS_V2_ROWS 128
template <int NR>
__device__ __forceinline__ void qtip4_rows_v2_body(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K, int rpb, float* __restrict__ y2, int M1,
    int KC
) {
    constexpr int R = 4;
    extern __shared__ _Float16 smem[];
    _Float16* lut = smem;
    _Float16* xs = smem + 4096;
    // 16-B aligned padding (8 halves per 32) so a lane's 32 x values are four
    // 128-bit LDS reads instead of sixteen 32-bit ones.
    #define XQ(i) ((i) + (((i) >> 5) << 3))
    // K chunks of KC (a multiple of 1024) when NR rows of K do not fit LDS
    // (Flash-Next out_proj, K = 6144, at 4-8 verify rows); KC >= K stages once.
    const bool once = KC >= K;
    if (once) KC = K;
    const int KP = KC + KC / 4;
    for (int r = threadIdx.x; r < 4096; r += 256)
        lut[r] = (_Float16)qtip_decode(((r & 0xFu) << 8) | (r & 0xF0u) | ((unsigned int)r >> 8));
    auto stage = [&](int k0) {
        const int kn = min(KC, K - k0);
        for (int n = 0; n < NR; ++n)
            for (int i = threadIdx.x * 4; i < kn; i += 1024) {
                const float4 v = *(const float4*)(x + (long long)n * K + k0 + i);
                _Float16* xr = xs + n * KP;
                xr[XQ(i)] = (_Float16)v.x; xr[XQ(i + 1)] = (_Float16)v.y;
                xr[XQ(i + 2)] = (_Float16)v.z; xr[XQ(i + 3)] = (_Float16)v.w;
            }
    };
    if (once) stage(0);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int c = lane & 7;
    const int gl = lane >> 3;
    const int ng = K / 256;
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float g_f32;
    const int r0 = blockIdx.x * rpb;
    const int r1 = min(M, r0 + rpb);
    // Uniform trip count across waves: the chunked path syncs inside.
    for (int rbase = r0; rbase < r1; rbase += 8 * R) {
        const int rb = rbase + wave * R;
        if (once && rb >= r1) continue;
        float acc[R][NR];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int n = 0; n < NR; ++n) acc[r][n] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += KC) {
        if (!once) {
            __syncthreads();
            stage(k0);
            __syncthreads();
        }
        const int gb = k0 / 256;
        const int ge = min(K, k0 + KC) / 256;
        for (int g0 = gb; g0 < ge; g0 += 4) {
            const int g = g0 + gl;
            const bool live = g < ge;
            const int gg = live ? g : gb;
            uint4 w[R];
            float sc[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long row = min(rb + r, r1 - 1);
                const char* gptr = A + (row * ng + gg) * 132;
                w[r] = *(g_u4*)(gptr + 4 + c * 16);
                sc[r] = live ? *(g_f32*)gptr : 0.0f;
            }
            qh2 wd[R][16];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                unsigned int pb = __shfl_up(w[r].w, 1) >> 24;
                if (c == 0) pb = 0u;
                const unsigned int words[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const unsigned long long win =
                        ((unsigned long long)words[t] << 8) | (unsigned long long)(t == 0 ? pb : words[t - 1] >> 24);
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        wd[r][t * 4 + (j >> 1)].x = lut[(unsigned int)(win >> (4 * j)) & 0xFFFu];
                        wd[r][t * 4 + (j >> 1)].y = lut[(unsigned int)(win >> (4 * (j + 1))) & 0xFFFu];
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < NR; ++n) {
                const uint4* xg = (const uint4*)(xs + n * KP + XQ((gg - gb) * 256 + c * 32));
                uint4 xq[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) xq[q] = xg[q];
                const qh2* xv2 = (const qh2*)xq;
                float p[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) p[r] = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const qh2 xv = xv2[j];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) p[r] = __builtin_amdgcn_fdot2(wd[r][j], xv, p[r], false);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) acc[r][n] += sc[r] * p[r];
            }
        }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int n = 0; n < NR; ++n) {
                float v = acc[r][n];
                for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset);
                // Rows from M1 on are a second matrix's ([nr][M - M1] at y2):
                // two weights concatenated by row, one launch. M1 = M: plain.
                const int row = rb + r;
                if (lane == 0 && row < r1) {
                    if (row < M1) y[(long long)n * M1 + row] = v;
                    else y2[(long long)n * (M - M1) + row - M1] = v;
                }
            }
    }
}

#undef XQ

#define QTIP4_ROWS_V2(N)                                                     \
__launch_bounds__(256)                                                       \
extern "C" __global__ void gemv_qtip4g256_rows_v2_##N(                       \
    const char* __restrict__ A, const float* __restrict__ x,                 \
    float* __restrict__ y, int M, int K, int rpb,                            \
    float* __restrict__ y2, int M1, int KC                                   \
) {                                                                          \
    qtip4_rows_v2_body<N>(A, x, y, M, K, rpb, y2, M1, KC);                   \
}
QTIP4_ROWS_V2(2)
QTIP4_ROWS_V2(3)
QTIP4_ROWS_V2(4)
QTIP4_ROWS_V2(5)
QTIP4_ROWS_V2(6)
QTIP4_ROWS_V2(7)
QTIP4_ROWS_V2(8)

#undef XP

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_v2(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    qtip4_gemv_v2_body<false>(A, x, y, M, K);
}

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_v2_residual(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    qtip4_gemv_v2_body<true>(A, x, y, M, K);
}

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_v3(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    qtip4_gemv_v3_body<false, QTIP4_V3_R>(A, x, y, M, K);
}

__launch_bounds__(256)
extern "C" __global__ void gemv_qtip4g256_v3_residual(
    const char* __restrict__ A, const float* __restrict__ x,
    float* __restrict__ y, int M, int K
) {
    qtip4_gemv_v3_body<true, QTIP4_V3_R>(A, x, y, M, K);
}
