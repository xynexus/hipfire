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
    int n, int n_slots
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
