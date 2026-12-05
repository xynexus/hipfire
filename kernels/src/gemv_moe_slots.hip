// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Routed-expert decode GEMVs for ALL of a token's experts in one launch.
//
// qwen4_exp decode ran each routed expert as its own rotate + GEMV + SwiGLU +
// GEMV + accumulate: ~60 launches per MoE layer, ~5,000 per token on
// Flash-Next, each a few microseconds of mostly fixed cost. These are the same
// per-row bodies as gemv_oq4_grouped / gemv_oq_compact_grouped (so each
// expert's output is bit-identical to the single-expert kernel), with grid.y
// selecting the expert slot. The experts are separately allocated (paged), so
// their base pointers ride in as up to 16 kernel arguments; no device table,
// no upload.
//
// With `table` non-null the pointers come from a device table indexed by the
// router's top-k ids instead (`ids`, i32), and the 16 pointer args are unused.
//
// x_stride: elements between slots' inputs (0 = every slot reads the same x);
// x_group: consecutive slots sharing one input (a verify's n rows x top-k: k).
// Y is [n_slots][M].

#include <hip/hip_runtime.h>
#include <stdint.h>

#define GMS_PTRS                                                                     \
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3,      \
    const uint8_t* w4, const uint8_t* w5, const uint8_t* w6, const uint8_t* w7,      \
    const uint8_t* w8, const uint8_t* w9, const uint8_t* w10, const uint8_t* w11,    \
    const uint8_t* w12, const uint8_t* w13, const uint8_t* w14, const uint8_t* w15

__device__ __forceinline__ const uint8_t* gms_pick(int s, GMS_PTRS) {
    switch (s) {
    case 0: return w0;   case 1: return w1;   case 2: return w2;   case 3: return w3;
    case 4: return w4;   case 5: return w5;   case 6: return w6;   case 7: return w7;
    case 8: return w8;   case 9: return w9;   case 10: return w10; case 11: return w11;
    case 12: return w12; case 13: return w13; case 14: return w14; default: return w15;
    }
}
#define GMS_ARGS w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15

// Oq4G256 (W4, f32 group scales after the nibbles): body of gemv_oq4_grouped.
__launch_bounds__(256)
extern "C" __global__ void gemv_oq4_grouped_slots(
    GMS_PTRS,
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,
    const float* __restrict__ X, int x_stride, int x_group,
    float* __restrict__ Y,
    int M, int K, int group
) {
    // 8 rows per workgroup, one wave each: the per-row bodies are unchanged.
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= M) return;
    const int s = blockIdx.y;
    // Device expert table: slot s is expert ids[s] (the router's top-k, read on
    // the GPU, so decode needs no host round trip for the expert ids).
    const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS);
    const float* Ws = (const float*)(W + (long long)M * (K / 2));
    X += (long long)(s / x_group) * x_stride;
    Y += (long long)s * M;
    const int lane = threadIdx.x & 31;
    const int ng = K / group;
    const int gbytes = group / 2;
    // Global address space (W is a loaded pointer: flat loads otherwise) and
    // an unrolled group loop, so a row's loads issue together instead of one
    // round trip per group.
    typedef const __attribute__((address_space(1))) uint8_t g_u8;
    typedef const __attribute__((address_space(1))) float g_f32;
    g_u8* w_row = (g_u8*)W + (long long)row * (K / 2);
    g_f32* ws_row = (g_f32*)Ws + (long long)row * ng;

    float facc = 0.0f;
    #pragma unroll 10
    for (int g = 0; g < ng; ++g) {
        const int boff = g * gbytes + lane * 4;
        const int xoff = g * group + lane * 8;
        uint32_t wv = *(const __attribute__((address_space(1))) uint32_t*)(w_row + boff);
        float gsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int qw = (int)((wv >> (4 * n)) & 0xf);
            qw = (qw << 28) >> 28;
            gsum += (float)qw * X[xoff + n];
        }
        facc += gsum * ws_row[g];
    }
    for (int off = 16; off > 0; off >>= 1) facc += __shfl_down(facc, off);
    if (lane == 0) Y[row] = facc;
}

static __device__ __forceinline__ float gms_f16(const uint8_t* p) {
    return (float)(*(const _Float16*)p);
}
static __device__ __forceinline__ int gms_sext4(int q) { return (q << 28) >> 28; }

// Compact Opus (W4 + sparse overlay), G256/G128: body of gemv_oq_compact_grouped.
__launch_bounds__(256)
extern "C" __global__ void gemv_oq_compact_grouped_slots(
    GMS_PTRS,
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,
    const float* __restrict__ X, int x_stride, int x_group,
    float* __restrict__ Y,
    int M, int K, int group, int block_stride
) {
    // 8 rows per workgroup, one wave each: the per-row bodies are unchanged.
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= M) return;
    const int s = blockIdx.y;
    // Device expert table: slot s is expert ids[s] (the router's top-k, read on
    // the GPU, so decode needs no host round trip for the expert ids).
    const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS);
    X += (long long)(s / x_group) * x_stride;
    Y += (long long)s * M;
    const int lane = threadIdx.x & 31;
    const int ng     = K / group;
    const int header = 2 + (group >> 1);
    const int n_ov   = (block_stride - header) >> 1;
    const int per_lane = group >> 5;
    const int bpl      = per_lane >> 1;
    const int nib_bytes   = group >> 1;
    const int side_stride = block_stride - nib_bytes;
    const uint8_t* n_row = W + (long long)row * ng * (long long)nib_bytes;
    const uint8_t* s_row = W + (long long)M * ng * (long long)nib_bytes
                             + (long long)row * ng * (long long)side_stride;
    float facc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const uint8_t* nibbles = n_row + (long long)g * nib_bytes;
        const uint8_t* sb      = s_row + (long long)g * side_stride;
        const uint8_t* table   = sb + 2;
        const float sw = gms_f16(sb);
        uint32_t wv = 0;
        __builtin_memcpy(&wv, nibbles + lane * bpl, bpl);
        const int xoff = g * group + lane * per_lane;
        float gsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n < per_lane) {
                const int qw = gms_sext4((int)((wv >> (4 * n)) & 0xf));
                gsum += (float)qw * X[xoff + n];
            }
        }
        for (int e = 0; e < n_ov; ++e) {
            const int idx = (int)table[2 * e];
            bool superseded = false;
            for (int e2 = e + 1; e2 < n_ov; ++e2) {
                if ((int)table[2 * e2] == idx) { superseded = true; break; }
            }
            if (superseded) continue;
            if (idx / per_lane == lane) {
                const int slot = idx - lane * per_lane;
                const int bulk = gms_sext4((int)((wv >> (4 * slot)) & 0xf));
                const int val  = (int)(int8_t)table[2 * e + 1];
                gsum += (float)(val - bulk) * X[g * group + idx];
            }
        }
        facc += gsum * sw;
    }
    for (int off = 16; off > 0; off >>= 1) facc += __shfl_down(facc, off);
    if (lane == 0) Y[row] = facc;
}

// out[i] = sum_s weights[s] * src[s][i], in slot order: the same sequence of
// operations as moe_accum_scaled run once per slot (slot 0 overwrites).
// grid.y = row: out [rows][n], src [rows][n_slots][n], weights [rows][n_slots].
extern "C" __global__ void moe_combine_slots(
    float* __restrict__ out,
    const float* __restrict__ src,      // [n_slots][n]
    const float* __restrict__ weights,  // [n_slots], on device
    int n, int n_slots,
    // Optional shared expert, added as `+ sh * sigmoid(g)` (moe_shared_gate then
    // add_inplace_f32, same expressions, same order): sh [n], g [1] per row.
    const float* __restrict__ sh, const float* __restrict__ g
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    out += (long long)blockIdx.y * n;
    src += (long long)blockIdx.y * n_slots * n;
    weights += (long long)blockIdx.y * n_slots;
    float acc = weights[0] * src[i];
    for (int s = 1; s < n_slots; ++s) {
        const float v = weights[s] * src[(long long)s * n + i];
        acc = acc + v;
    }
    if (sh != nullptr) {
        const float v = sh[(long long)blockIdx.y * n + i] / (1.0f + __expf(-g[blockIdx.y]));
        acc = acc + v;
    }
    out[i] = acc;
}

// gemv_oq_compact_grouped_slots specialised for G128 with a 4-byte side record
// (f16 scale + one overlay entry): Flash-Next's routed down_proj. The generic
// body issues byte loads for the nibbles, the scale and the overlay bytes; here
// a group is one 16-bit nibble load per lane and one 32-bit side load, and the
// group loop is unrolled so its loads issue together. Same arithmetic, same
// order: bit-identical to the generic kernel.
// Rows per wave: a G128 row at K=640 is 320 bytes of nibbles, so one row per
// wave left each wave a few 64-byte loads and the call at ~95 GB/s.
#define GMS_G128_R 4
extern "C" __global__ void gemv_oq_compact_g128s4_slots(
    GMS_PTRS,
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,
    const float* __restrict__ X, int x_stride, int x_group,
    float* __restrict__ Y,
    int M, int K
) {
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * GMS_G128_R;
    if (row0 >= M) return;
    const int s = blockIdx.y;
    // Device expert table: slot s is expert ids[s] (the router's top-k, read on
    // the GPU, so decode needs no host round trip for the expert ids).
    const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS);
    X += (long long)(s / x_group) * x_stride;
    Y += (long long)s * M;
    const int lane = threadIdx.x & 31;
    const int ng = K >> 7;
    // Global address space: W comes from a loaded pointer, which otherwise
    // compiles to flat loads that also wait on the LDS counter.
    typedef const __attribute__((address_space(1))) uint16_t g_u16;
    typedef const __attribute__((address_space(1))) uint32_t g_u32;
    g_u16* n_base = (g_u16*)W;
    g_u32* s_base = (g_u32*)(W + (long long)M * ng * 64);
    float facc[GMS_G128_R];
    #pragma unroll
    for (int r = 0; r < GMS_G128_R; ++r) facc[r] = 0.0f;
    #pragma unroll 5
    for (int g = 0; g < ng; ++g) {
        const float4 xv = *(const float4*)(X + g * 128 + lane * 4);
        // Every row's loads first, then branch-free math, so the R rows'
        // round trips overlap instead of serializing.
        uint32_t wv[GMS_G128_R], side[GMS_G128_R];
        #pragma unroll
        for (int r = 0; r < GMS_G128_R; ++r) {
            const long long row = min(row0 + r, M - 1);
            wv[r] = n_base[(row * ng + g) * 32 + lane];
            side[r] = s_base[row * ng + g];
        }
        #pragma unroll
        for (int r = 0; r < GMS_G128_R; ++r) {
            const float sw = (float)__builtin_bit_cast(_Float16, (uint16_t)(side[r] & 0xffff));
            const int idx = (side[r] >> 16) & 0xff;
            const int val = (int)(int8_t)(side[r] >> 24);
            float gsum = (float)gms_sext4((int)(wv[r] & 0xf)) * xv.x
                       + (float)gms_sext4((int)((wv[r] >> 4) & 0xf)) * xv.y
                       + (float)gms_sext4((int)((wv[r] >> 8) & 0xf)) * xv.z
                       + (float)gms_sext4((int)((wv[r] >> 12) & 0xf)) * xv.w;
            // The overlay entry patches one weight; its lane already holds
            // x[idx] in xv. Integer masks, no branch: a branch here made every
            // row x group wait on its own memory round trip.
            const int slot = idx & 3;
            const int bulk = gms_sext4((int)((wv[r] >> (4 * slot)) & 0xf));
            const int own = -(int)((idx >> 2) == lane);
            const float xlo = (slot & 1) ? xv.y : xv.x;
            const float xhi = (slot & 1) ? xv.w : xv.z;
            gsum += (float)((val - bulk) & own) * ((slot & 2) ? xhi : xlo);
            facc[r] += gsum * sw;
        }
    }
    #pragma unroll
    for (int r = 0; r < GMS_G128_R; ++r) {
        float v = facc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0 && row0 + r < M) Y[row0 + r] = v;
    }
}

// v2 of the compact G128 slots kernel. Measured in decode (rocprofv3, Flash-
// Next): the s4 body runs routed down_proj at ~121 GB/s and compact gate_up at
// ~150 -- each lane loads 2 B of nibbles per group, so a wave moves 64-byte
// requests and the stream is latency-bound. Here a lane takes 16 B (32
// weights): 4 lanes per 128-group, 8 groups per wave step. x is staged once
// per block in LDS, padded so a phase of 8 lanes' 16-byte reads is
// conflict-free. NOUT overlay entries per group (1: block stride 68, 3: 72).
// Accumulation order differs from the s4 body (f32 reassociation only).
#define GMS2_XP(i) ((i) + (((i) >> 5) << 2))

__device__ __forceinline__ int gms2_nib(const uint4& w, int j) {
    const uint32_t word = j < 8 ? w.x : j < 16 ? w.y : j < 24 ? w.z : w.w;
    return gms_sext4((int)((word >> (4 * (j & 7))) & 0xf));
}

template <int NOUT, int R>
__device__ __forceinline__ void gms2_body(
    const uint8_t* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int M, int K
) {
    extern __shared__ float gms2_xs[];
    for (int i = threadIdx.x * 4; i < K; i += 1024) {
        const float4 v = *(const float4*)(X + i);
        *(float4*)(gms2_xs + GMS2_XP(i)) = v;
    }
    __syncthreads();
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= M) return;
    const int lane = threadIdx.x & 31;
    const int c = lane & 3, gs = lane >> 2;
    const int ng = K >> 7;
    constexpr int SB = 2 + 2 * NOUT; // side bytes per group
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) uint16_t g_u16;
    const uint8_t* s_base = W + (long long)M * ng * 64;
    float facc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) facc[r] = 0.0f;
    for (int g0 = 0; g0 < ng; g0 += 8) {
        const int g = g0 + gs;
        const bool live = g < ng;
        const int gg = live ? g : ng - 1;
        uint4 wv[R];
        uint16_t sd[R][1 + NOUT];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const long long row = min(row0 + r, M - 1);
            wv[r] = *(g_u4*)(W + (row * ng + gg) * 64 + c * 16);
            g_u16* sp = (g_u16*)(s_base + (row * ng + gg) * SB);
            #pragma unroll
            for (int e = 0; e <= NOUT; ++e) sd[r][e] = sp[e];
        }
        const float* xg = gms2_xs + GMS2_XP(gg * 128 + c * 32);
        float4 xv[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) xv[t] = *(const float4*)(xg + 4 * t);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t wd[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
            float gsum = 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t w = wd[t >> 1] >> (16 * (t & 1));
                gsum += (float)gms_sext4((int)(w & 0xf)) * xv[t].x
                      + (float)gms_sext4((int)((w >> 4) & 0xf)) * xv[t].y
                      + (float)gms_sext4((int)((w >> 8) & 0xf)) * xv[t].z
                      + (float)gms_sext4((int)((w >> 12) & 0xf)) * xv[t].w;
            }
            #pragma unroll
            for (int e = 0; e < NOUT; ++e) {
                const int idx = sd[r][1 + e] & 0xff;
                const int val = (int)(int8_t)(sd[r][1 + e] >> 8);
                // A later entry for the same index supersedes this one (the
                // packer pads unused entries with repeats).
                bool sup = false;
                #pragma unroll
                for (int e2 = e + 1; e2 < NOUT; ++e2) sup |= (sd[r][1 + e2] & 0xff) == idx;
                if (!sup && (idx >> 5) == c) {
                    const int j = idx & 31;
                    gsum += (float)(val - gms2_nib(wv[r], j)) * xg[j];
                }
            }
            const float sw = (float)__builtin_bit_cast(_Float16, sd[r][0]);
            facc[r] += live ? gsum * sw : 0.0f;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = facc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0 && row0 + r < M) Y[row0 + r] = v;
    }
}

#define GMS2_KERNEL(NAME, NOUT, R)                                                    \
__launch_bounds__(256)                                                                \
extern "C" __global__ void NAME(                                                      \
    GMS_PTRS,                                                                         \
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,        \
    const float* __restrict__ X, int x_stride, int x_group,                           \
    float* __restrict__ Y, int M, int K                                               \
) {                                                                                   \
    const int s = blockIdx.y;                                                         \
    const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS);  \
    gms2_body<NOUT, R>(W, X + (long long)(s / x_group) * x_stride, Y + (long long)s * M, M, K); \
}
GMS2_KERNEL(gemv_oqc128_slots_v2_o1_r2, 1, 2)
GMS2_KERNEL(gemv_oqc128_slots_v2_o1_r4, 1, 4)
GMS2_KERNEL(gemv_oqc128_slots_v2_o3_r2, 3, 2)
GMS2_KERNEL(gemv_oqc128_slots_v2_o3_r4, 3, 4)
