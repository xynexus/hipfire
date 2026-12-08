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

// gemv_oq4_grouped_slots, G256 only, R weight rows per wave: each lane loads
// 16 bytes (32 weights) per step and x as float4, so a wave keeps R x
// (K / 32 / lanes-per-row) 16-byte loads in flight where v1 issued one dword
// per lane per group. A row spans lpr = min(32, K/32) lanes; a K=512 row is 16
// lanes, so a wave covers 32/lpr rows per pass. Sums per 32-weight chunk (v1
// per 8), so results differ from v1 by f32 rounding.
template <int R>
__device__ __forceinline__ void oq4s_v2_body(
    const uint8_t* W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float g_f32;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave) * R;
    if (row0 >= M) return;
    const int cpr = K >> 5;                    // 16-byte chunks per row
    const int lpr = cpr < 32 ? cpr : 32;       // lanes per row
    const int sub = 32 / lpr;                  // rows per pass
    const int lr = lane % lpr, rs = lane / lpr;
    const int ng = K >> 8;
    g_f32* Ws = (g_f32*)(W + (long long)M * (K / 2));
    float acc[R];
    #pragma unroll
    for (int p = 0; p < R; ++p) acc[p] = 0.0f;
    #pragma unroll
    for (int p = 0; p < R; ++p) {
        if (p * sub >= R) break;
        const int row = row0 + p * sub + rs;
        if (p * sub + rs >= R || row >= M) continue;
        g_u4* wr = (g_u4*)(W + (long long)row * (K / 2));
        g_f32* sr = Ws + (long long)row * ng;
        #pragma unroll 2
        for (int c = lr; c < cpr; c += lpr) {
            const uint4 w = wr[c];
            const float4* xp = (const float4*)(X + c * 32);
            const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
            float sum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 a = xp[2 * q], b = xp[2 * q + 1];
                const float xs[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int n = 0; n < 8; ++n)
                    sum += (float)((int)(wd[q] << (28 - 4 * n)) >> 28) * xs[n];
            }
            acc[p] += sum * sr[c >> 3];
        }
    }
    #pragma unroll
    for (int p = 0; p < R; ++p) {
        if (p * sub >= R) break;
        float v = acc[p];
        for (int off = 16; off > 0; off >>= 1)
            if (off < lpr) v += __shfl_xor(v, off);
        const int row = row0 + p * sub + rs;
        if (lr == 0 && p * sub + rs < R && row < M) Y[row] = v;
    }
}
#define OQ4S_V2(R)                                                                 \
    __launch_bounds__(256) extern "C" __global__ void gemv_oq4_grouped_slots_v2_r##R( \
        GMS_PTRS, const unsigned long long* __restrict__ table,                  \
        const int* __restrict__ ids, const float* __restrict__ X, int x_stride,   \
        int x_group, float* __restrict__ Y, int M, int K) {                       \
        const int s = blockIdx.y;                                                 \
        const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS); \
        oq4s_v2_body<R>(W, X + (long long)(s / x_group) * x_stride, Y + (long long)s * M, M, K); \
    }
OQ4S_V2(1)
OQ4S_V2(2)
OQ4S_V2(4)

// x-stationary Oq4G256 slots. v2 re-reads 128 B of x from cache for every
// 16 B of nibbles (one row a wave at K = 2048), so the cache, not DRAM, bounds
// it. Here lane l keeps x for the chunks it owns (chunk c = 32 weights, lane
// lr owns c = lr + j * LPR, j < NC) in registers and streams RW rows past
// them; a row spans LPR lanes (32 / LPR rows a pass). Requires K / 32 ==
// LPR * NC. f32 reassociation vs v2 only.
template <int LPR, int NC, int RW>
__device__ __forceinline__ void oq4s_xs_body(
    const uint8_t* W, const float* __restrict__ X, float* __restrict__ Y, int M, int K
) {
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float g_f32;
    constexpr int RPP = 32 / LPR;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane % LPR, rs = lane / LPR;
    const int ng = K >> 8;
    float xv[NC][32];
    #pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float4* xp = (const float4*)(X + (lr + j * LPR) * 32);
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float4 t = xp[q];
            xv[j][4 * q] = t.x; xv[j][4 * q + 1] = t.y; xv[j][4 * q + 2] = t.z; xv[j][4 * q + 3] = t.w;
        }
    }
    g_f32* Ws = (g_f32*)(W + (long long)M * (K / 2));
    const int row_base = (blockIdx.x * 8 + wave) * RW * RPP;
    // Every row's nibbles and scales are requested before any arithmetic:
    // RW * NC 16-byte loads in flight per lane.
    uint4 wv[RW][NC];
    float sv[RW][NC];
    #pragma unroll
    for (int i = 0; i < RW; ++i) {
        const long long rr = min(row_base + i * RPP + rs, M - 1);
        g_u4* wr = (g_u4*)(W + rr * (K / 2));
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            wv[i][j] = wr[lr + j * LPR];
            sv[i][j] = Ws[rr * ng + ((lr + j * LPR) >> 3)];
        }
    }
    #pragma unroll
    for (int i = 0; i < RW; ++i) {
        const int row = row_base + i * RPP + rs;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint32_t wd[4] = {wv[i][j].x, wv[i][j].y, wv[i][j].z, wv[i][j].w};
            float sum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                #pragma unroll
                for (int n = 0; n < 8; ++n)
                    sum += (float)((int)(wd[q] << (28 - 4 * n)) >> 28) * xv[j][8 * q + n];
            acc += sum * sv[i][j];
        }
        #pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        if (lr == 0 && row < M) Y[row] = acc;
    }
}
// Defined below; a slot kernel's 8-bit entry runs it.
template <int R>
__device__ __forceinline__ void oq8s_v2_body(
    const uint8_t* W, const float* __restrict__ X, float* __restrict__ Y, int M, int K,
    int gshift);
// `id8 >= 0`: table entry `id8` is Oq8G256 instead (the shared expert's down,
// folded into the routed launch at 8 bits); its slots run the Oq8 body over
// the same grid, 32 / LPR * RW rows a wave. Needs K >= 512.
#define OQ4S_XS(NAME, LPR, NC, RW)                                                \
    __launch_bounds__(256) extern "C" __global__ void NAME(                       \
        GMS_PTRS, const unsigned long long* __restrict__ table,                  \
        const int* __restrict__ ids, const float* __restrict__ X, int x_stride,   \
        int x_group, float* __restrict__ Y, int M, int K, int id8) {              \
        const int s = blockIdx.y;                                                 \
        const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS); \
        const float* x = X + (long long)(s / x_group) * x_stride;                 \
        if (table && ids[s] == id8) {                                             \
            oq8s_v2_body<RW * (32 / LPR)>(W, x, Y + (long long)s * M, M, K, 4);   \
            return;                                                               \
        }                                                                         \
        oq4s_xs_body<LPR, NC, RW>(W, x, Y + (long long)s * M, M, K);              \
    }
OQ4S_XS(gemv_oq4_slots_xs_l32c2_r1, 32, 2, 1)
OQ4S_XS(gemv_oq4_slots_xs_l32c2_r2, 32, 2, 2)
OQ4S_XS(gemv_oq4_slots_xs_l32c2_r4, 32, 2, 4)
OQ4S_XS(gemv_oq4_slots_xs_l16c1_r1, 16, 1, 1)
OQ4S_XS(gemv_oq4_slots_xs_l16c1_r2, 16, 1, 2)
OQ4S_XS(gemv_oq4_slots_xs_l16c1_r4, 16, 1, 4)

// Oq8G256 / Oq8G128 (int8 rows, then f32 scales per `group`): R weight rows
// per wave, 16 bytes (16 weights) per lane per step, x as float4. A row spans
// lpr = min(32, K/16) lanes. Sums per 16-weight chunk, so results differ from
// gemv_oq8_grouped by f32 rounding. (The MTP head's experts are Oq8.)
template <int R>
__device__ __forceinline__ void oq8s_v2_body(
    const uint8_t* W, const float* __restrict__ X, float* __restrict__ Y, int M, int K,
    int gshift
) {
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) float g_f32;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave) * R;
    if (row0 >= M) return;
    const int cpr = K >> 4;                    // 16-byte chunks per row
    const int lpr = cpr < 32 ? cpr : 32;       // lanes per row
    const int sub = 32 / lpr;                  // rows per pass
    const int lr = lane % lpr, rs = lane / lpr;
    const int ng = K >> (gshift + 4);
    g_f32* Ws = (g_f32*)(W + (long long)M * K);
    float acc[R];
    #pragma unroll
    for (int p = 0; p < R; ++p) acc[p] = 0.0f;
    #pragma unroll
    for (int p = 0; p < R; ++p) {
        if (p * sub >= R) break;
        const int row = row0 + p * sub + rs;
        if (p * sub + rs >= R || row >= M) continue;
        g_u4* wr = (g_u4*)(W + (long long)row * K);
        g_f32* sr = Ws + (long long)row * ng;
        #pragma unroll 2
        for (int c = lr; c < cpr; c += lpr) {
            const uint4 w = wr[c];
            const float4* xp = (const float4*)(X + c * 16);
            const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
            float sum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 a = xp[q];
                const float xs[4] = {a.x, a.y, a.z, a.w};
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                    sum += (float)((int)(wd[q] << (24 - 8 * n)) >> 24) * xs[n];
            }
            acc[p] += sum * sr[c >> gshift];
        }
    }
    #pragma unroll
    for (int p = 0; p < R; ++p) {
        if (p * sub >= R) break;
        float v = acc[p];
        for (int off = 16; off > 0; off >>= 1)
            if (off < lpr) v += __shfl_xor(v, off);
        const int row = row0 + p * sub + rs;
        if (lr == 0 && p * sub + rs < R && row < M) Y[row] = v;
    }
}
// gshift = log2(group / 16): 4 for G256, 3 for G128.
#define OQ8S_V2(R)                                                                 \
    __launch_bounds__(256) extern "C" __global__ void gemv_oq8_grouped_slots_v2_r##R( \
        GMS_PTRS, const unsigned long long* __restrict__ table,                  \
        const int* __restrict__ ids, const float* __restrict__ X, int x_stride,   \
        int x_group, float* __restrict__ Y, int M, int K, int gshift) {           \
        const int s = blockIdx.y;                                                 \
        const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS); \
        oq8s_v2_body<R>(W, X + (long long)(s / x_group) * x_stride, Y + (long long)s * M, M, K, gshift); \
    }
OQ8S_V2(1)
OQ8S_V2(2)
OQ8S_V2(4)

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
    const float* __restrict__ sh, const float* __restrict__ g,
    // 1: each row's src is [shared | n_slots routed] and slot 0 is `sh`.
    int lead
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    out += (long long)blockIdx.y * n;
    src += (long long)blockIdx.y * (n_slots + lead) * n;
    if (lead) {
        sh = src - (long long)blockIdx.y * n;  // sh[blockIdx.y * n + i] == src[i]
        src += n;
    }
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

// One 128-group's contribution of one weight row (gms2_body's arithmetic).
template <int NOUT>
__device__ __forceinline__ float gms2_group(
    const uint4& wv, const uint16_t* sd, const float* xg, int c, bool live
) {
    const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
    float4 xv[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) xv[t] = *(const float4*)(xg + 4 * t);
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
        const int idx = sd[1 + e] & 0xff;
        const int val = (int)(int8_t)(sd[1 + e] >> 8);
        // A later entry for the same index supersedes this one (the
        // packer pads unused entries with repeats).
        bool sup = false;
        #pragma unroll
        for (int e2 = e + 1; e2 < NOUT; ++e2) sup |= (sd[1 + e2] & 0xff) == idx;
        if (!sup && (idx >> 5) == c) {
            const int j = idx & 31;
            gsum += (float)(val - gms2_nib(wv, j)) * xg[j];
        }
    }
    const float sw = (float)__builtin_bit_cast(_Float16, sd[0]);
    return live ? gsum * sw : 0.0f;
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
        #pragma unroll
        for (int r = 0; r < R; ++r) facc[r] += gms2_group<NOUT>(wv[r], sd[r], xg, c, live);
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

// gms2_body with all NS group steps' loads (nibbles and side bytes, every
// row) issued before the arithmetic: at K = 2048 / 2560 a wave has 2 / 3
// steps and the loop issued the second step's loads only after the first's
// math. Same per-group arithmetic and accumulation order (bit-identical).
// Cache-cold, 10 experts, gate_up 1024x2048: 59.5 / 61.4 -> 53.9 / 57.0 us
// (1 / 3 overlay entries); flat at 1280x2560, which v2 already runs at
// ~231 GB/s, so only K 2048 takes it.
template <int NOUT, int R, int NS>
__device__ __forceinline__ void gms2h_body(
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
    constexpr int SB = 2 + 2 * NOUT;
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) uint16_t g_u16;
    const uint8_t* s_base = W + (long long)M * ng * 64;
    uint4 wv[NS][R];
    uint16_t sd[NS][R][1 + NOUT];
    #pragma unroll
    for (int t = 0; t < NS; ++t) {
        const int gg = min(t * 8 + gs, ng - 1);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const long long row = min(row0 + r, M - 1);
            wv[t][r] = *(g_u4*)(W + (row * ng + gg) * 64 + c * 16);
            g_u16* sp = (g_u16*)(s_base + (row * ng + gg) * SB);
            #pragma unroll
            for (int e = 0; e <= NOUT; ++e) sd[t][r][e] = sp[e];
        }
    }
    float facc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) facc[r] = 0.0f;
    #pragma unroll
    for (int t = 0; t < NS; ++t) {
        const int g = t * 8 + gs;
        const bool live = g < ng;
        const int gg = live ? g : ng - 1;
        const float* xg = gms2_xs + GMS2_XP(gg * 128 + c * 32);
        #pragma unroll
        for (int r = 0; r < R; ++r) facc[r] += gms2_group<NOUT>(wv[t][r], sd[t][r], xg, c, live);
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = facc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
        if (lane == 0 && row0 + r < M) Y[row0 + r] = v;
    }
}
#define GMS2H_KERNEL(NAME, NOUT, R, NS)                                               \
__launch_bounds__(256)                                                                \
extern "C" __global__ void NAME(                                                      \
    GMS_PTRS,                                                                         \
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,        \
    const float* __restrict__ X, int x_stride, int x_group,                           \
    float* __restrict__ Y, int M, int K                                               \
) {                                                                                   \
    const int s = blockIdx.y;                                                         \
    const uint8_t* W = table ? (const uint8_t*)table[ids[s]] : gms_pick(s, GMS_ARGS);  \
    gms2h_body<NOUT, R, NS>(W, X + (long long)(s / x_group) * x_stride, Y + (long long)s * M, M, K); \
}
GMS2H_KERNEL(gemv_oqc128_slots_v2h2_o1_r2, 1, 2, 2)
GMS2H_KERNEL(gemv_oqc128_slots_v2h2_o3_r2, 3, 2, 2)

// Multi-row verify, RDNA3 wave32 WMMA: routed slots grouped by EXPERT. A
// verify of n rows x top-k touches far fewer distinct experts than slots (4
// rows x 10: ~26.5), and the per-slot kernels above pay each slot's unpack
// and FMA separately; concentrating a scalar kernel's members on one block
// serialized them (four dedup variants lost). Here the members are the N
// dimension of v_wmma_f32_16x16x16_f16, so up to 8 cost the same as one.
//
// Block (8 waves, 128 weight rows) for slot s leads when s is the first of
// its expert's slots (or the 9th, 17th...); it takes that slot and the next 7
// with the same expert. Each lane decodes its weight row's group (signed int4
// -> f16 * scale, packed: nibbles i and i+4 of a word land side by side), and
// the member inputs are staged as f16 in LDS in that same order, so the dot
// product is unchanged. The overlay (the group's int8 entries) is an exact f32
// correction sc * (val - nib) * x[idx] on the D tile. x and the folded weight
// are f16 (W4A16), so a slot's output is not bit-identical to the scalar
// kernels. LDS: maxm * (K + 16) * 2 B, maxm <= 8 members per block.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
typedef _Float16 gmw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gmw_h2 __attribute__((ext_vector_type(2)));
typedef float gmw_f8 __attribute__((ext_vector_type(8)));
typedef unsigned int gmw_u8 __attribute__((ext_vector_type(8)));

template <int NOUT>
__device__ __forceinline__ void gmw_body(
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,
    const float* __restrict__ X, int x_stride, int x_group,
    float* __restrict__ Y, int M, int K, int n_slots, int maxm
) {
    extern __shared__ _Float16 gmw_xs[];
    __shared__ int mslot[8];
    __shared__ int s_nm;
    const int s = blockIdx.y;
    const int e = ids[s];
    int c = 0;
    for (int i = 0; i < s; ++i) c += ids[i] == e;
    if (c % maxm) return;
    if (threadIdx.x == 0) {
        int nm = 0;
        for (int i = s; i < n_slots && nm < maxm; ++i)
            if (ids[i] == e) mslot[nm++] = i;
        s_nm = nm;
    }
    __syncthreads();
    const int nm = s_nm;
    const int KP = K + 16;
    for (int m = 0; m < nm; ++m) {
        const float* xm = X + (long long)(mslot[m] / x_group) * x_stride;
        for (int i = threadIdx.x * 8; i < K; i += blockDim.x * 8) {
            const float4 a = *(const float4*)(xm + i);
            const float4 b = *(const float4*)(xm + i + 4);
            gmw_h2 p0 = {(_Float16)a.x, (_Float16)b.x}, p1 = {(_Float16)a.y, (_Float16)b.y};
            gmw_h2 p2 = {(_Float16)a.z, (_Float16)b.z}, p3 = {(_Float16)a.w, (_Float16)b.w};
            uint4 v;
            v.x = __builtin_bit_cast(unsigned int, p0); v.y = __builtin_bit_cast(unsigned int, p1);
            v.z = __builtin_bit_cast(unsigned int, p2); v.w = __builtin_bit_cast(unsigned int, p3);
            *(uint4*)(gmw_xs + m * KP + i) = v;
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, l16 = lane & 15, hi = lane >> 4;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 16;
    if (row0 >= M) return;
    const uint8_t* W = (const uint8_t*)table[e];
    const int ng = K >> 7;
    constexpr int SB = 2 + 2 * NOUT;
    typedef const __attribute__((address_space(1))) uint4 g_u4;
    typedef const __attribute__((address_space(1))) uint16_t g_u16;
    const int arow = min(row0 + l16, M - 1);
    const uint8_t* wr = W + (long long)arow * ng * 64;
    const uint8_t* sr = W + (long long)M * ng * 64 + (long long)arow * ng * SB;
    const bool live = l16 < nm;
    const _Float16* xb = gmw_xs + (live ? l16 : 0) * KP;
    // Overlay corrections, accumulated per (this lane's row, member hi*4+i).
    float corr[4] = {0.f, 0.f, 0.f, 0.f};
    gmw_f8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const gmw_h2 off = {(_Float16)1032.0f, (_Float16)1032.0f};
    uint4 nw[4];
    uint16_t nsd[1 + NOUT];
    #pragma unroll
    for (int p = 0; p < 4; ++p) nw[p] = *(g_u4*)(wr + p * 16);
    #pragma unroll
    for (int q = 0; q <= NOUT; ++q) nsd[q] = ((g_u16*)sr)[q];
    for (int g = 0; g < ng; ++g) {
        const unsigned int wd[16] = {nw[0].x, nw[0].y, nw[0].z, nw[0].w, nw[1].x, nw[1].y, nw[1].z, nw[1].w,
                                     nw[2].x, nw[2].y, nw[2].z, nw[2].w, nw[3].x, nw[3].y, nw[3].z, nw[3].w};
        uint16_t sd[1 + NOUT];
        #pragma unroll
        for (int q = 0; q <= NOUT; ++q) sd[q] = nsd[q];
        if (g + 1 < ng) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) nw[p] = *(g_u4*)(wr + (g + 1) * 64 + p * 16);
            #pragma unroll
            for (int q = 0; q <= NOUT; ++q) nsd[q] = ((g_u16*)(sr + (g + 1) * SB))[q];
        }
        const _Float16 sch = __builtin_bit_cast(_Float16, sd[0]);
        const gmw_h2 sc2 = {sch, sch};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            gmw_u8 au;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned int x0 = wd[2 * t + h] ^ 0x88888888u;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    gmw_h2 hv = __builtin_bit_cast(gmw_h2, ((x0 >> (4 * q)) & 0x000F000Fu) | 0x64006400u);
                    hv = (hv - off) * sc2;
                    au[h * 4 + q] = __builtin_bit_cast(unsigned int, hv);
                }
            }
            gmw_h16 b = {};
            if (live) b = *(const gmw_h16*)(xb + g * 128 + t * 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(gmw_h16, au), b, acc);
        }
        #pragma unroll
        for (int q = 0; q < NOUT; ++q) {
            const int idx = sd[1 + q] & 0xff;
            const int val = (int)(int8_t)(sd[1 + q] >> 8);
            bool sup = idx >= 128;   // out of the group: the scalar kernels skip it too
            #pragma unroll
            for (int q2 = q + 1; q2 < NOUT; ++q2) sup |= (sd[1 + q2] & 0xff) == idx;
            unsigned int ws = 0u;
            #pragma unroll
            for (int i = 0; i < 16; ++i) ws = (idx >> 3) == i ? wd[i] : ws;
            const int nib = gms_sext4((int)((ws >> (4 * (idx & 7))) & 0xf));
            const float d = sup ? 0.0f : (float)sch * (float)(val - nib);
            const int ix = g * 128 + ((idx & 0x78) | ((idx & 3) << 1) | ((idx >> 2) & 1));
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (hi * 4 + i < nm) corr[i] += d * (float)gmw_xs[(hi * 4 + i) * KP + ix];
        }
    }
    // D lane (member l16, hi) holds rows 2j+hi; row r's member m correction
    // sits in lane r + 16 * (m >> 2), element m & 3.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int src = 2 * j + hi + 16 * ((l16 >> 2) & 1);
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float t = __shfl(corr[i], src);
            v = (l16 & 3) == i ? t : v;
        }
        acc[j] += v;
    }
    if (live) {
        float* y = Y + (long long)mslot[l16] * M;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = row0 + 2 * j + hi;
            if (r < M) y[r] = acc[j];
        }
    }
}

#define GMW_KERNEL(NAME, NOUT)                                                         \
__launch_bounds__(256)                                                                 \
extern "C" __global__ void NAME(                                                       \
    const unsigned long long* __restrict__ table, const int* __restrict__ ids,         \
    const float* __restrict__ X, int x_stride, int x_group,                            \
    float* __restrict__ Y, int M, int K, int n_slots, int maxm                         \
) {                                                                                    \
    gmw_body<NOUT>(table, ids, X, x_stride, x_group, Y, M, K, n_slots, maxm);          \
}
GMW_KERNEL(gemm_oqc128_slots_wmma_o1, 1)
GMW_KERNEL(gemm_oqc128_slots_wmma_o3, 3)
#undef GMW_KERNEL
#endif
