// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Small-batch GEMV: y[r][m] = W[m,:] . x[r][:] for r < nr <= GR_MAXR rows.
//
// A speculative verify (2-8 positions) or a small decode batch is a GEMM with a
// tiny N. The WMMA GEMMs tile N by 16 and re-stage the weight per tile, and the
// Q8_0 "batched rows" kernel re-reads it per row: a 2-row qwen4_exp verify cost
// ~2x a decode step. These read every weight byte ONCE for all rows and keep
// one accumulator per row, in the shape of the decode GEMVs they extend
// (gemv_oq8_grouped_v2_sk: 16-byte loads, two groups per wave, rows split over
// S waves; gemv_q8_0).
//
// X: [nr][K] f32 (rotated into the weights' basis by the caller for Opus).
// Y: [nr][M] f32. `nr` is wave-uniform.
//
// Opus kernels: block 256 = 8 waves; each row is split over S in {1,2,4} waves,
// so a block covers 8/S rows. K % 256 == 0 (an odd group count is guarded).

#include <hip/hip_runtime.h>
#include <stdint.h>

#define GR_MAXR 8
#define GR_SXT8(word, n) ((float)(((int)((uint32_t)(word) << (24 - 8 * (n)))) >> 24))

__device__ __forceinline__ float gr_wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

// 16 dequantized weights of this lane times 16 x of row r, starting at `x`.
__device__ __forceinline__ float gr_dot16(const float* q, const float* __restrict__ x) {
    const float4 x0 = *(const float4*)(x);
    const float4 x1 = *(const float4*)(x + 4);
    const float4 x2 = *(const float4*)(x + 8);
    const float4 x3 = *(const float4*)(x + 12);
    return q[0] * x0.x + q[1] * x0.y + q[2] * x0.z + q[3] * x0.w
         + q[4] * x1.x + q[5] * x1.y + q[6] * x1.z + q[7] * x1.w
         + q[8] * x2.x + q[9] * x2.y + q[10] * x2.z + q[11] * x2.w
         + q[12] * x3.x + q[13] * x3.y + q[14] * x3.z + q[15] * x3.w;
}

// Reduce acc[] over the wave and the row's S waves; write Y.
// Rows from M1 on are a second matrix's ([nr][M - M1] at Y2): two weights
// concatenated by row, one launch. gr_store is the plain M1 = M case.
__device__ __forceinline__ void gr_store_split(
    float* acc, float* Y, int M, int nr, int row, int wave, int lane, int j, int S,
    float* Y2, int M1
) {
    __shared__ float part[8][GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) {
        if (r < nr) {
            const float v = gr_wave_sum(acc[r]);
            if (lane == 0) part[wave][r] = v;
        }
    }
    __syncthreads();
    if (j == 0 && lane < nr && row < M) {
        float t = 0.0f;
        for (int i = 0; i < S; ++i) t += part[wave + i][lane];
        if (row < M1) Y[(long long)lane * M1 + row] = t;
        else Y2[(long long)lane * (M - M1) + row - M1] = t;
    }
}

__device__ __forceinline__ void gr_store(
    float* acc, float* Y, int M, int nr, int row, int wave, int lane, int j, int S
) {
    gr_store_split(acc, Y, M, nr, row, wave, lane, j, S, Y, M);
}

// Opus 8-bit, group 256: W int8 [M][K], Ws f32 [M][K/256].
__launch_bounds__(256)
extern "C" __global__ void gemv_oq8_rows(
    const int8_t* __restrict__ W, const float* __restrict__ Ws,
    const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int nr, int S
) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / S) + wave / S;
    const int j = wave % S;
    const int ng = K >> 8;
    const int elt = (lane & 15) * 16;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    if (row < M) {
        const int8_t* w_row = W + (long long)row * K;
        const float* ws_row = Ws + (long long)row * ng;
        for (int g = 2 * j; g < ng; g += 2 * S) {
            const int gi = g + (lane >> 4);
            if (gi >= ng) continue;
            const int off = gi * 256 + elt;
            const int4 wv = *(const int4*)(w_row + off);
            const float s = ws_row[gi];
            float q[16];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                q[n] = GR_SXT8(wv.x, n) * s;
                q[4 + n] = GR_SXT8(wv.y, n) * s;
                q[8 + n] = GR_SXT8(wv.z, n) * s;
                q[12 + n] = GR_SXT8(wv.w, n) * s;
            }
            #pragma unroll
            for (int r = 0; r < GR_MAXR; ++r)
                if (r < nr) acc[r] += gr_dot16(q, X + (long long)r * K + off);
        }
    }
    gr_store(acc, Y, M, nr, row, wave, lane, j, S);
}

// Opus 4-bit, group 256: W nibbles [M][K/2] (element 2b = low nibble of byte
// b), Ws f32 [M][K/256].
__launch_bounds__(256)
extern "C" __global__ void gemv_oq4_rows(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws,
    const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int nr, int S
) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / S) + wave / S;
    const int j = wave % S;
    const int ng = K >> 8;
    const int lig = lane & 15;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    if (row < M) {
        const uint8_t* w_row = W + (long long)row * (K / 2);
        const float* ws_row = Ws + (long long)row * ng;
        for (int g = 2 * j; g < ng; g += 2 * S) {
            const int gi = g + (lane >> 4);
            if (gi >= ng) continue;
            const uint2 wv = *(const uint2*)(w_row + gi * 128 + lig * 8);
            const float s = ws_row[gi];
            float q[16];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                q[n] = (float)(((int)((wv.x >> (4 * n)) & 0xf) << 28) >> 28) * s;
                q[8 + n] = (float)(((int)((wv.y >> (4 * n)) & 0xf) << 28) >> 28) * s;
            }
            const int off = gi * 256 + lig * 16;
            #pragma unroll
            for (int r = 0; r < GR_MAXR; ++r)
                if (r < nr) acc[r] += gr_dot16(q, X + (long long)r * K + off);
        }
    }
    gr_store(acc, Y, M, nr, row, wave, lane, j, S);
}

// gemv_oq4_rows v2: each lane loads 16 bytes (32 weights) per step. A row
// spans lpr = min(32, K/32) lanes, so a short row (K = 256: 8 lanes) packs
// 32/lpr rows into a wave instead of idling half of it; a long row (lpr 32)
// may be split over S waves (S | 8; S > 1 needs lpr == 32). Sums per
// 32-weight chunk (v1 per 16), so results differ from v1 by f32 rounding.
__launch_bounds__(256)
extern "C" __global__ void gemv_oq4_rows_v2(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws,
    const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int nr, int S
) {
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cpr = K >> 5;
    const int lpr = cpr < 32 ? cpr : 32;
    const int sub = 32 / lpr;
    const int lr = lane % lpr, rs = lane / lpr;
    const int row = blockIdx.x * ((8 / S) * sub) + (wave / S) * sub + rs;
    const int j = wave % S;
    const int ng = K >> 8;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    if (row < M) {
        g_u4* wr = (g_u4*)(W + (long long)row * (K / 2));
        const float* sr = Ws + (long long)row * ng;
        for (int c = lr + j * lpr; c < cpr; c += lpr * S) {
            const uint4 w = wr[c];
            const float sc = sr[c >> 3];
            const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
            float q[32];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                #pragma unroll
                for (int n = 0; n < 8; ++n)
                    q[8 * t + n] = (float)((int)(wd[t] << (28 - 4 * n)) >> 28) * sc;
            }
            #pragma unroll
            for (int r = 0; r < GR_MAXR; ++r)
                if (r < nr) {
                    const float* x = X + (long long)r * K + c * 32;
                    acc[r] += gr_dot16(q, x) + gr_dot16(q + 16, x + 16);
                }
        }
    }
    __shared__ float part[8][GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) {
        if (r < nr) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1)
                if (off < lpr) v += __shfl_xor(v, off);
            acc[r] = v;
        }
    }
    if (S == 1) {
        if (lr == 0 && row < M)
            for (int r = 0; r < nr; ++r) Y[(long long)r * M + row] = acc[r];
        return;
    }
    if (lane == 0)
        for (int r = 0; r < nr; ++r) part[wave][r] = acc[r];
    __syncthreads();
    if (j == 0 && lane < nr && row < M) {
        float t = 0.0f;
        for (int i = 0; i < S; ++i) t += part[wave + i][lane];
        Y[(long long)lane * M + row] = t;
    }
}

// Q8_0: blocks of 32 weights, f16 scale + 32 int8 (34 bytes), [M][K/32].
// 8 waves per block, one row per wave per iteration. Four lanes share a block
// (8 weights each) so a short row (K = 320: 10 blocks) still fills the wave.
// X staged in LDS when it fits (`xlds` != 0, nr*K floats of dynamic shared).
__launch_bounds__(256)
extern "C" __global__ void gemv_q8_0_rows(
    const unsigned char* __restrict__ A, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int nr, int xlds
) {
    extern __shared__ float xs[];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xb_base = X;
    if (xlds) {
        for (int i = threadIdx.x; i < nr * K; i += 256) xs[i] = X[i];
        __syncthreads();
        xb_base = xs;
    }
    const int bpr = K / 32;
    const int sub = lane >> 2, part = lane & 3;
    for (int row = blockIdx.x * 8 + wave; row < M; row += gridDim.x * 8) {
        const unsigned char* row_data = A + (size_t)row * bpr * 34;
        float acc[GR_MAXR];
        #pragma unroll
        for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
        for (int bi = sub; bi < bpr; bi += 8) {
            const unsigned char* block = row_data + (size_t)bi * 34;
            const float d = (float)*((const _Float16*)block);
            const unsigned short* qh = (const unsigned short*)(block + 2 + part * 8);
            float q[8];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const unsigned short h = qh[t];
                q[2 * t] = (float)(signed char)(h & 0xff) * d;
                q[2 * t + 1] = (float)(signed char)(h >> 8) * d;
            }
            #pragma unroll
            for (int r = 0; r < GR_MAXR; ++r) {
                if (r < nr) {
                    const float* xb = xb_base + (long long)r * K + bi * 32 + part * 8;
                    const float4 x0 = *(const float4*)xb;
                    const float4 x1 = *(const float4*)(xb + 4);
                    acc[r] += q[0] * x0.x + q[1] * x0.y + q[2] * x0.z + q[3] * x0.w
                            + q[4] * x1.x + q[5] * x1.y + q[6] * x1.z + q[7] * x1.w;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < GR_MAXR; ++r) {
            if (r < nr) {
                const float v = gr_wave_sum(acc[r]);
                if (lane == 0) Y[(long long)r * M + row] = v;
            }
        }
    }
}

// BF16 W [M][K] (raw u16, K % 256 == 0): the Opus-kernel shape without scales.
// qwen4_exp's routers ([512, 2560] BF16) ran one decode GEMV per verify row.
__launch_bounds__(256)
extern "C" __global__ void gemv_bf16_rows(
    const uint16_t* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int nr, int S
) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / S) + wave / S;
    const int j = wave % S;
    const int ng = K >> 8;
    const int elt = (lane & 15) * 16;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    if (row < M) {
        const uint16_t* w_row = W + (long long)row * K;
        for (int g = 2 * j; g < ng; g += 2 * S) {
            const int gi = g + (lane >> 4);
            if (gi >= ng) continue;
            const int off = gi * 256 + elt;
            const uint4 a = *(const uint4*)(w_row + off);
            const uint4 b = *(const uint4*)(w_row + off + 8);
            const uint32_t wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            float q[16];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                q[2 * n] = __uint_as_float(wd[n] << 16);
                q[2 * n + 1] = __uint_as_float(wd[n] & 0xffff0000u);
            }
            #pragma unroll
            for (int r = 0; r < GR_MAXR; ++r)
                if (r < nr) acc[r] += gr_dot16(q, X + (long long)r * K + off);
        }
    }
    gr_store(acc, Y, M, nr, row, wave, lane, j, S);
}

// Short-K Q8_0 GEMV for 1..8 rows from a BLOCK-MAJOR repack of the weight:
// Q [nb][M][32] int8, S [nb][M] f32 (block b of every output row contiguous).
// Native Q8_0 rows are 34-byte blocks back to back, so at small K (qwen4_exp's
// gated-residual mix_up, K = 320) a lane per row reads unaligned, uncoalesced
// bytes (~140 GB/s single row, ~80 with 3 rows). Here a lane owns an output row
// and each step reads its 32 weights as two aligned 16-byte loads that sit next
// to its neighbours'; the <= 8 activation rows are broadcast from LDS.
// grid [ceil(M/256)], block 256.
__launch_bounds__(256)
extern "C" __global__ void gemv_q8_0_bm_rows(
    const int8_t* __restrict__ Q, const float* __restrict__ S,
    const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int nr, float in_scale, int sig_out, int inter
) {
    // Optional HC gate epilogues, the same arithmetic as hc_scaled_silu /
    // hc_sigmoid: x -> silu(x * in_scale) when in_scale != 0, y -> sigmoid(y).
    // inter > 0: Q/S rows are interleaved by `inter` streams (row d * inter +
    // st holds st * (M / inter) + d, hc_mixup_inj_bm's layout); y is written
    // in natural order.
    extern __shared__ float xl[]; // [nr][K]
    for (int i = threadIdx.x; i < nr * K; i += 256) {
        float v = X[i];
        if (in_scale != 0.0f) { v *= in_scale; v = v / (1.0f + __expf(-v)); }
        xl[i] = v;
    }
    __syncthreads();
    const int row = blockIdx.x * 256 + threadIdx.x;
    if (row >= M) return;
    const int nb = K >> 5;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int4* q4 = (const int4*)(Q + ((long long)b * M + row) * 32);
        const int4 w0 = q4[0], w1 = q4[1];
        const float sc = S[(long long)b * M + row];
        const int wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float q[32];
        #pragma unroll
        for (int d = 0; d < 8; ++d)
            #pragma unroll
            for (int n = 0; n < 4; ++n) q[4 * d + n] = GR_SXT8(wd[d], n);
        #pragma unroll
        for (int r = 0; r < GR_MAXR; ++r) {
            if (r < nr) {
                const float* x = xl + r * K + b * 32;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) dot += q[i] * x[i];
                acc[r] += dot * sc;
            }
        }
    }
    const int yrow = inter > 0 ? (row % inter) * (M / inter) + row / inter : row;
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r)
        if (r < nr) Y[(long long)r * M + yrow] = sig_out ? 1.0f / (1.0f + __expf(-acc[r])) : acc[r];
}

// The hyper-connection read's tail in one launch: gemv_q8_0_bm_rows over the
// block-major mix_up (silu(lowrank * inv) in, sigmoid out) followed by
// hc_input_map_inj_g, same arithmetic in the same order. Block 256 = hc 4 x 64
// elements: thread (st, e) owns mix row st * hidden + d, so the four streams of
// an element meet in LDS and the mix never goes to memory. grid [hidden / 64].
// Q/S must be the stream-interleaved block-major repack (HcWeights::repack).
template <bool OQ4>
__device__ __forceinline__ void hc_mixup_inj_body(
    const int8_t* __restrict__ Q, const float* __restrict__ S,
    const float* __restrict__ X,       // [nr, K] lowrank, raw
    const float* __restrict__ normed,  // [nr, 4 * hidden] unscaled
    const float* __restrict__ part,    // [nr, 4, hidden / 256, 5]
    float* __restrict__ x_out,         // [nr, hidden]
    float* __restrict__ inject,        // [nr, 4]
    int hidden, int K, int nr, float inv, float eps, int has_inject,
    const float* __restrict__ signs1, const float* __restrict__ signs2
) {
    // LDS: x [nr][K], then the partials [nr][4][ngp][5] — loaded by the whole
    // block (a few threads walking them with dependent loads held every block
    // ~8 us before its first weight load).
    extern __shared__ float xl[];
    const int ngp = hidden >> 8;
    float* pl = xl + nr * K;
    __shared__ float sc[GR_MAXR][4];
    __shared__ float ms[4][GR_MAXR][64];
    for (int i = threadIdx.x; i < nr * 4 * ngp * 5; i += 256) pl[i] = part[i];
    for (int i = threadIdx.x; i < nr * K; i += 256) {
        float v = X[i] * inv;
        xl[i] = v / (1.0f + __expf(-v));
    }
    __syncthreads();
    if (OQ4) {
        // mq_rotate_x on each 256-group of the staged rows, same arithmetic:
        // wave w takes groups w, w + 8, ...
        const int lane = threadIdx.x & 31, d0 = lane * 8;
        for (int g = threadIdx.x >> 5; g < nr * (K >> 8); g += 8) {
            float* xg = xl + g * 256 + d0;
            float v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = xg[i] * signs1[d0 + i];
            float t;
            #pragma unroll
            for (int h = 1; h < 8; h <<= 1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    if ((i & h) == 0) { t = v[i]; v[i] = v[i] + v[i + h]; v[i + h] = t - v[i + h]; }
            }
            #define HMBFLY(pat, str) _Pragma("unroll") for (int i = 0; i < 8; ++i) { \
                float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v[i]), (pat))); \
                v[i] = (lane & (str)) ? _p - v[i] : v[i] + _p; }
            HMBFLY(0x041F, 1) HMBFLY(0x081F, 2) HMBFLY(0x101F, 4) HMBFLY(0x201F, 8) HMBFLY(0x401F, 16)
            #undef HMBFLY
            #pragma unroll
            for (int i = 0; i < 8; ++i) xg[i] = v[i] * 0.0625f * signs2[d0 + i];
        }
        __syncthreads();
    }
    if ((int)threadIdx.x < nr * 4) {
        const int r = threadIdx.x >> 2, st = threadIdx.x & 3;
        const float* pr = pl + r * 4 * ngp * 5;
        float t = 0.0f;
        for (int g = 0; g < ngp; ++g) t += pr[(st * ngp + g) * 5];
        sc[r][st] = rsqrtf(t / (float)hidden + eps);
    }
    __syncthreads();
    if (has_inject && blockIdx.x == 0 && (int)threadIdx.x < nr * 4) {
        const int r = threadIdx.x >> 2, j = threadIdx.x & 3;
        const float* pr = pl + r * 4 * ngp * 5;
        float t = 0.0f;
        for (int st = 0; st < 4; ++st) {
            float u = 0.0f;
            for (int g = 0; g < ngp; ++g) u += pr[(st * ngp + g) * 5 + 1 + j];
            t = fmaf(sc[r][st], u, t);
        }
        inject[r * 4 + j] = 2.0f / (1.0f + __expf(-t * inv));
    }
    const int st = threadIdx.x & 3, e = threadIdx.x >> 2;
    const int d = blockIdx.x * 64 + e;
    const int M = 4 * hidden;
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int nb = K >> 5;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        float q[32];
        float scb;
        if (OQ4) {
            // [nb][M][16 B] signed nibbles (element 8t + n = nibble n of word
            // t), S [K / 256][M].
            const int4 w0 = *(const int4*)(Q + ((long long)b * M + row) * 16);
            scb = S[(long long)(b >> 3) * M + row];
            const int wd[4] = {w0.x, w0.y, w0.z, w0.w};
            #pragma unroll
            for (int t = 0; t < 4; ++t)
                #pragma unroll
                for (int n = 0; n < 8; ++n) q[8 * t + n] = (float)((wd[t] << (28 - 4 * n)) >> 28);
        } else {
            const int4* q4 = (const int4*)(Q + ((long long)b * M + row) * 32);
            const int4 w0 = q4[0], w1 = q4[1];
            scb = S[(long long)b * M + row];
            const int wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            #pragma unroll
            for (int dd = 0; dd < 8; ++dd)
                #pragma unroll
                for (int n = 0; n < 4; ++n) q[4 * dd + n] = GR_SXT8(wd[dd], n);
        }
        #pragma unroll
        for (int r = 0; r < GR_MAXR; ++r) {
            if (r < nr) {
                const float* x = xl + r * K + b * 32;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) dot += q[i] * x[i];
                acc[r] += dot * scb;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r)
        if (r < nr) ms[st][r][e] = (1.0f / (1.0f + __expf(-acc[r]))) * sc[r][st];
    __syncthreads();
    if (st == 0) {
        for (int r = 0; r < nr; ++r) {
            const float* nr_ = normed + (long long)r * M + d;
            float a = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) a = fmaf(ms[s2][r][e], nr_[s2 * hidden], a);
            x_out[(long long)r * hidden + d] = a / 4.0f;
        }
    }
}

__launch_bounds__(256)
extern "C" __global__ void hc_mixup_inj_bm(
    const int8_t* __restrict__ Q, const float* __restrict__ S, const float* __restrict__ X,
    const float* __restrict__ normed, const float* __restrict__ part, float* __restrict__ x_out,
    float* __restrict__ inject, int hidden, int K, int nr, float inv, float eps, int has_inject
) {
    hc_mixup_inj_body<false>(Q, S, X, normed, part, x_out, inject, hidden, K, nr, inv, eps,
                             has_inject, nullptr, nullptr);
}
// Oq4G256 mix_up (Qwen4-35B-A3B): the block-major nibble repack, x rotated
// in LDS (the weight is stored in the FWHT-256 frame). Replaces hc_scaled_silu,
// mq_rotate_x, gemv_oq4_rows_v2, hc_sigmoid and hc_input_map_inj_g.
__launch_bounds__(256)
extern "C" __global__ void hc_mixup_inj_bm4(
    const int8_t* __restrict__ Q, const float* __restrict__ S, const float* __restrict__ X,
    const float* __restrict__ normed, const float* __restrict__ part, float* __restrict__ x_out,
    float* __restrict__ inject, int hidden, int K, int nr, float inv, float eps, int has_inject,
    const float* __restrict__ signs1, const float* __restrict__ signs2
) {
    hc_mixup_inj_body<true>(Q, S, X, normed, part, x_out, inject, hidden, K, nr, inv, eps,
                            has_inject, signs1, signs2);
}

// W8A8 twin of gemv_oq8_rows: x arrives quantized per 256-group
// (quantize_act_oq8: xq int8 [nr][K], xs f32 [nr][K/256]). gemv_oq8_rows reads
// 64 B of f32 x per row for every 16 B of weights and ran a 5-row Flash-Next
// verify's trunk at ~157 GB/s; int8 x is 16 B per row and one v_dot4 replaces
// 4 multiply-adds. Flash-Next wt2 KLD with the 8-bit trunk at A8 vs A16:
// 0.08849 vs 0.08824 (p99 0.2034 vs 0.2058). NR is compile-time so the
// accumulators stay in plain registers.
static __device__ __forceinline__ int gr_dot4_i8(int a, int b, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#endif
}

template <int NR>
__device__ __forceinline__ void gr_oq8_a8_body(
    const int8_t* __restrict__ W, const float* __restrict__ Ws,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs, float* __restrict__ Y,
    int M, int K, int S, float* __restrict__ Y2, int M1
) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / S) + wave / S;
    const int j = wave % S;
    const int ng = K >> 8;
    const int elt = (lane & 15) * 16;
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    if (row < M) {
        const int8_t* w_row = W + (long long)row * K;
        const float* ws_row = Ws + (long long)row * ng;
        for (int g = 2 * j; g < ng; g += 2 * S) {
            const int gi = g + (lane >> 4);
            if (gi >= ng) continue;
            const int off = gi * 256 + elt;
            const int4 wv = *(const int4*)(w_row + off);
            const float s = ws_row[gi];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int4 xv = *(const int4*)(Xq + (long long)r * K + off);
                int d = gr_dot4_i8(wv.x, xv.x, 0);
                d = gr_dot4_i8(wv.y, xv.y, d);
                d = gr_dot4_i8(wv.z, xv.z, d);
                d = gr_dot4_i8(wv.w, xv.w, d);
                acc[r] += (float)d * (s * Xs[(long long)r * ng + gi]);
            }
        }
    }
    gr_store_split(acc, Y, M, NR, row, wave, lane, j, S, Y2, M1);
}

#define GR_A8(N)                                                                      \
__launch_bounds__(256)                                                                \
extern "C" __global__ void gemv_oq8_rows_a8_##N(                                      \
    const int8_t* __restrict__ W, const float* __restrict__ Ws,                       \
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs, float* __restrict__ Y, \
    int M, int K, int S, float* __restrict__ Y2, int M1                               \
) {                                                                                   \
    gr_oq8_a8_body<N>(W, Ws, Xq, Xs, Y, M, K, S, Y2, M1);                              \
}
GR_A8(2)
GR_A8(3)
GR_A8(4)
GR_A8(5)
GR_A8(6)
GR_A8(7)
GR_A8(8)

// gemv_oq8_rows_a8 with NS group-pair steps a wave (S = ng / (2 NS)) and
// every load of the wave (weights, scales, each row's int8 x) issued before
// the dot products. Same per-step arithmetic and accumulation order.
template <int NR, int NS>
__device__ __forceinline__ void gr_oq8_a8p_body(
    const int8_t* __restrict__ W, const float* __restrict__ Ws,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs, float* __restrict__ Y,
    int M, int K, int S, float* __restrict__ Y2, int M1
) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * (8 / S) + wave / S;
    const int j = wave % S;
    const int ng = K >> 8;
    const int elt = (lane & 15) * 16;
    const long long rr = min(row, M - 1);
    const int8_t* w_row = W + rr * K;
    const float* ws_row = Ws + rr * ng;
    int4 wv[NS], xv[NS][NR];
    float sc[NS];
    #pragma unroll
    for (int t = 0; t < NS; ++t) {
        const int gi = 2 * (j + t * S) + (lane >> 4);
        const int off = gi * 256 + elt;
        wv[t] = *(const int4*)(w_row + off);
        sc[t] = ws_row[gi];
        #pragma unroll
        for (int r = 0; r < NR; ++r) xv[t][r] = *(const int4*)(Xq + (long long)r * K + off);
    }
    float acc[GR_MAXR];
    #pragma unroll
    for (int r = 0; r < GR_MAXR; ++r) acc[r] = 0.0f;
    #pragma unroll
    for (int t = 0; t < NS; ++t) {
        const int gi = 2 * (j + t * S) + (lane >> 4);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int d = gr_dot4_i8(wv[t].x, xv[t][r].x, 0);
            d = gr_dot4_i8(wv[t].y, xv[t][r].y, d);
            d = gr_dot4_i8(wv[t].z, xv[t][r].z, d);
            d = gr_dot4_i8(wv[t].w, xv[t][r].w, d);
            acc[r] += (float)d * (sc[t] * Xs[(long long)r * ng + gi]);
        }
    }
    gr_store_split(acc, Y, M, NR, row, wave, lane, j, S, Y2, M1);
}
#define GR_A8P(N, NS)                                                                 \
__launch_bounds__(256)                                                                \
extern "C" __global__ void gemv_oq8_rows_a8p##NS##_##N(                               \
    const int8_t* __restrict__ W, const float* __restrict__ Ws,                       \
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs, float* __restrict__ Y, \
    int M, int K, int S, float* __restrict__ Y2, int M1                               \
) {                                                                                   \
    gr_oq8_a8p_body<N, NS>(W, Ws, Xq, Xs, Y, M, K, S, Y2, M1);                         \
}
#define GR_A8P_ALL(NS) GR_A8P(2, NS) GR_A8P(3, NS) GR_A8P(4, NS) GR_A8P(5, NS) \
    GR_A8P(6, NS) GR_A8P(7, NS) GR_A8P(8, NS)
GR_A8P_ALL(1)
GR_A8P_ALL(2)
GR_A8P_ALL(4)

// Q8_0 rows, compile-time NR, 4 weight rows per wave, in gemv_q8_0's exact
// arithmetic order (a lane owns whole 32-weight blocks: s = sum q*x in order,
// acc += d*s, blocks strided by 32 lanes, shfl_down tree), so every row's
// logits equal the decode GEMV's bit for bit and a verify cannot flip a
// near-tie the decode would not. gemv_q8_0_rows re-read the f32 x of every
// activation row per weight row (~10 bytes of x per weight byte at 5 rows:
// cache-bound, 135 GB/s on the 248320-row lm_head); here a lane's x chunk is
// loaded once per block step for all 4 weight rows. grid ceil(M / 32), block
// 256 (8 waves x 4 rows).
template <int NR, int R>
__device__ __forceinline__ void gr_q8_0_rows4_body(
    const unsigned char* __restrict__ A, const float* __restrict__ X, float* __restrict__ Y,
    int M, int K
) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave) * R;
    if (row0 >= M) return;
    const int bpr = K / 32;
    float acc[R][NR];
    #pragma unroll
    for (int i = 0; i < R; ++i)
        #pragma unroll
        for (int r = 0; r < NR; ++r) acc[i][r] = 0.0f;
    const unsigned char* rows[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) rows[i] = A + (size_t)min(row0 + i, M - 1) * bpr * 34;
    for (int bi = lane; bi < bpr; bi += 32) {
        float sacc[R][NR];
        #pragma unroll
        for (int i = 0; i < R; ++i)
            #pragma unroll
            for (int r = 0; r < NR; ++r) sacc[i][r] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {  // 8 weights at a time, in order
            float xv[NR][8];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                const float* xb = X + (long long)r * K + bi * 32 + c * 8;
                const float4 x0 = *(const float4*)xb;
                const float4 x1 = *(const float4*)(xb + 4);
                xv[r][0] = x0.x; xv[r][1] = x0.y; xv[r][2] = x0.z; xv[r][3] = x0.w;
                xv[r][4] = x1.x; xv[r][5] = x1.y; xv[r][6] = x1.z; xv[r][7] = x1.w;
            }
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                const signed char* q = (const signed char*)(rows[i] + (size_t)bi * 34 + 2 + c * 8);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float qe = (float)q[e];
                    #pragma unroll
                    for (int r = 0; r < NR; ++r) sacc[i][r] += qe * xv[r][e];
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            const float d = (float)*((const _Float16*)(rows[i] + (size_t)bi * 34));
            #pragma unroll
            for (int r = 0; r < NR; ++r) acc[i][r] += d * sacc[i][r];
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            float v = acc[i][r];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
            if (lane == 0 && row0 + i < M) Y[(long long)r * M + row0 + i] = v;
        }
    }
}

// Weight rows per wave: 4 while the per-row accumulators stay small, 2 past
// that (register pressure). The dispatch's grid follows GR_Q8_R.
#define GR_Q8_R(N) ((N) <= GR_Q8_R4_MAXN ? 4 : 2)
#ifndef GR_Q8_R4_MAXN
#define GR_Q8_R4_MAXN 3
#endif
#define GR_Q8R4(N)                                                                        \
    __launch_bounds__(256) extern "C" __global__ void gemv_q8_0_rows4_##N(                \
        const unsigned char* __restrict__ A, const float* __restrict__ X,                 \
        float* __restrict__ Y, int M, int K) {                                            \
        gr_q8_0_rows4_body<N, GR_Q8_R(N)>(A, X, Y, M, K);                                             \
    }
GR_Q8R4(2)
GR_Q8R4(3)
GR_Q8R4(4)
GR_Q8R4(5)
GR_Q8R4(6)
GR_Q8R4(7)
GR_Q8R4(8)


// gemv_oq4_rows_v2 for long rows (K >= 1024) and few activation rows: each
// wave computes R = 4 weight rows from ONE register copy of the activation
// chunk, where v2 re-reads x from cache once per weight row. A short, wide
// matrix (Flash-Next's hyper-connection mix-down, 320 x 10240) re-read the
// f32 x ~13 MB per activation row through L2 for 1.6 MB of weights. Lane
// layout per row as v2 (32 weights a lane a step, 32 lanes span 1024); a
// row group may be split over S waves (S | 8). NR = activation rows (<= 4).
// SC: x is hc_read_split_g's UNSCALED rotation of hc = K / group streams;
// each 32-weight chunk's dot is scaled by its stream's rms factor
// rsqrt(sum_g part[r, st, g, 0] / group + eps) (part [NR, hc, group / 256, 5]).
// BITS: 4 (Oq4G256, K / 2 bytes a row) or 8 (Oq8G256, K bytes a row; the same
// frame and scale layout, two 16-byte loads a chunk).
template <int NR, bool SC, int BITS>
__device__ __forceinline__ void oq4_rows_w4_body(
    const uint8_t* __restrict__ W, const float* __restrict__ Ws,
    const float* __restrict__ X, float* __restrict__ Y,
    int M, int K, int S,
    const float* __restrict__ part, int group, float eps
) {
    constexpr int R = 4;
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float4 g_f4;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cpr = K >> 5;
    const int ng = K >> 8;
    const int row0 = (blockIdx.x * (8 / S) + wave / S) * R;
    const int j = wave % S;
    float acc[R][NR];
    #pragma unroll
    for (int rr = 0; rr < R; ++rr)
        #pragma unroll
        for (int r = 0; r < NR; ++r) acc[rr][r] = 0.0f;
    // Lane r * 4 + st holds row r's stream-st scale (hc <= 4).
    float sv = 0.0f;
    if (SC) {
        const int hcs = K / group, ngp = group >> 8;
        const int r = lane >> 2, st = lane & 3;
        if (r < NR && st < hcs) {
            float t = 0.0f;
            for (int g = 0; g < ngp; ++g) t += part[((r * hcs + st) * ngp + g) * 5];
            sv = rsqrtf(t / (float)group + eps);
        }
    }
    if (row0 < M) {
        for (int c = lane + j * 32; c < cpr; c += 32 * S) {
            float cs[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r)
                cs[r] = SC ? __shfl(sv, r * 4 + (c * 32) / group) : 1.0f;
            float4 xv[NR][8];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                g_f4* xp = (g_f4*)(X + (long long)r * K + c * 32);
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv[r][i] = xp[i];
            }
            #pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const int row = row0 + rr;
                if (row >= M) break;
                const float sc = Ws[(long long)row * ng + (c >> 3)];
                float q[32];
                if (BITS == 8) {
                    g_u4* wp = (g_u4*)(W + (long long)row * K) + 2 * c;
                    const uint4 w0 = wp[0], w1 = wp[1];
                    const uint32_t wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    #pragma unroll
                    for (int t = 0; t < 8; ++t)
                        #pragma unroll
                        for (int n = 0; n < 4; ++n)
                            q[4 * t + n] = (float)((int)(wd[t] << (24 - 8 * n)) >> 24) * sc;
                } else {
                    const uint4 w = ((g_u4*)(W + (long long)row * (K / 2)))[c];
                    const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t)
                        #pragma unroll
                        for (int n = 0; n < 8; ++n)
                            q[8 * t + n] = (float)((int)(wd[t] << (28 - 4 * n)) >> 28) * sc;
                }
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    float s0 = 0.0f, s1 = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s0 += q[4 * i] * xv[r][i].x + q[4 * i + 1] * xv[r][i].y
                            + q[4 * i + 2] * xv[r][i].z + q[4 * i + 3] * xv[r][i].w;
                        s1 += q[16 + 4 * i] * xv[r][4 + i].x + q[17 + 4 * i] * xv[r][4 + i].y
                            + q[18 + 4 * i] * xv[r][4 + i].z + q[19 + 4 * i] * xv[r][4 + i].w;
                    }
                    acc[rr][r] = SC ? fmaf(s0 + s1, cs[r], acc[rr][r]) : acc[rr][r] + (s0 + s1);
                }
            }
        }
    }
    #pragma unroll
    for (int rr = 0; rr < R; ++rr)
        #pragma unroll
        for (int r = 0; r < NR; ++r) acc[rr][r] = gr_wave_sum(acc[rr][r]);
    if (S == 1) {
        if (lane == 0)
            #pragma unroll
            for (int rr = 0; rr < R; ++rr)
                if (row0 + rr < M)
                    #pragma unroll
                    for (int r = 0; r < NR; ++r) Y[(long long)r * M + row0 + rr] = acc[rr][r];
        return;
    }
    __shared__ float wpart[8][R * NR];
    if (lane == 0)
        #pragma unroll
        for (int rr = 0; rr < R; ++rr)
            #pragma unroll
            for (int r = 0; r < NR; ++r) wpart[wave][rr * NR + r] = acc[rr][r];
    __syncthreads();
    if (j == 0 && lane < R * NR) {
        const int rr = lane / NR, r = lane % NR;
        if (row0 + rr < M) {
            float t = 0.0f;
            for (int i = 0; i < S; ++i) t += wpart[wave + i][lane];
            Y[(long long)r * M + row0 + rr] = t;
        }
    }
}

#define OQ4_ROWS_W4(NR)                                                              \
    __launch_bounds__(256) extern "C" __global__ void gemv_oq4_rows_w4_##NR(          \
        const uint8_t* __restrict__ W, const float* __restrict__ Ws,                  \
        const float* __restrict__ X, float* __restrict__ Y, int M, int K, int S) {    \
        oq4_rows_w4_body<NR, false, 4>(W, Ws, X, Y, M, K, S, nullptr, 1, 0.0f);       \
    }                                                                                 \
    __launch_bounds__(256) extern "C" __global__ void gemv_oq4_rows_w4s_##NR(         \
        const uint8_t* __restrict__ W, const float* __restrict__ Ws,                  \
        const float* __restrict__ X, float* __restrict__ Y, int M, int K, int S,      \
        const float* __restrict__ part, int group, float eps) {                       \
        oq4_rows_w4_body<NR, true, 4>(W, Ws, X, Y, M, K, S, part, group, eps);        \
    }                                                                                 \
    __launch_bounds__(256) extern "C" __global__ void gemv_oq8_rows_w4s_##NR(         \
        const uint8_t* __restrict__ W, const float* __restrict__ Ws,                  \
        const float* __restrict__ X, float* __restrict__ Y, int M, int K, int S,      \
        const float* __restrict__ part, int group, float eps) {                       \
        oq4_rows_w4_body<NR, true, 8>(W, Ws, X, Y, M, K, S, part, group, eps);        \
    }
OQ4_ROWS_W4(1)
OQ4_ROWS_W4(2)
OQ4_ROWS_W4(3)
OQ4_ROWS_W4(4)
#undef OQ4_ROWS_W4
