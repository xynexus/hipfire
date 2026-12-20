// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Prefill bf16 route for compact-resident Opus (qt 36) weights: expand the
// weight to dense bf16 once per pass so a library bf16 GEMM (hipBLASLt) can run
// the projection. The outlier overlay is folded in here, so the GEMM needs no
// correction pass.
//
// Resident split layout (same as gemv_oq_compact_gather_f32):
//   nibbles: [M][ng][128] bytes, byte b of a group = elements 2b (lo), 2b+1 (hi)
//   side   : at M*ng*128, [M][ng][side_stride], side_stride = block_stride-128:
//            f16 scale, then n_ov x (u8 idx, i8 val). The loader zeroed the bulk
//            nibble under each entry, so weight = scale * (q4 + sum of vals).
// Output: W_bf16 [M][K] row-major (K = ng*256), round-to-nearest-even.
//
// One wave32 per (row, group), 8 groups per 256-thread block: a lane reads 4
// nibble bytes (8 weights) and writes one 16-byte bf16 run.

#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t oqd_bf16(float f) {
    uint32_t b = __float_as_uint(f);
    return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

__launch_bounds__(256) extern "C" __global__ void oq_compact_dequant_bf16(
    const uint8_t* __restrict__ W,
    unsigned short* __restrict__ out,
    int M, int K, int block_stride, int pad  // pad: spare elements after each row of out
) {
    __shared__ float vals[8][256];
    const int ng   = K / 256;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long blk = (long long)blockIdx.x * 8 + wave;   // row * ng + g
    const bool live = blk < (long long)M * ng;   // no early return: barriers
    const int side_stride = block_stride - 128;
    const int n_ov = (block_stride - 130) >> 1;
    const uint8_t* sb = W + (long long)M * ng * 128LL + (live ? blk : 0) * side_stride;
    float* v = vals[wave];

    uint32_t w = 0;
    if (live) __builtin_memcpy(&w, W + blk * 128 + lane * 4, 4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[lane * 8 + 2 * j]     = (float)((int)(w << (28 - 8 * j)) >> 28);
        v[lane * 8 + 2 * j + 1] = (float)((int)(w << (24 - 8 * j)) >> 28);
    }
    __syncthreads();
    if (live)
        for (int e = lane; e < n_ov; e += 32)
            atomicAdd(&v[sb[2 + 2 * e]], (float)(int8_t)sb[3 + 2 * e]);
    __syncthreads();
    if (!live) return;
    const float sw = (float)(*(const _Float16*)sb);
    uint4 o;
    o.x = oqd_bf16(v[lane * 8 + 0] * sw) | (oqd_bf16(v[lane * 8 + 1] * sw) << 16);
    o.y = oqd_bf16(v[lane * 8 + 2] * sw) | (oqd_bf16(v[lane * 8 + 3] * sw) << 16);
    o.z = oqd_bf16(v[lane * 8 + 4] * sw) | (oqd_bf16(v[lane * 8 + 5] * sw) << 16);
    o.w = oqd_bf16(v[lane * 8 + 6] * sw) | (oqd_bf16(v[lane * 8 + 7] * sw) << 16);
    *(uint4*)(out + blk * 256 + blk / ng * pad + lane * 8) = o;
}

// Compact Opus G128 ([M][K/2] nibbles, then [M][K/128] side records of
// block_stride - 64 bytes: f16 scale + n_ov x (u8 idx, i8 val); a weight is
// scale * (its overlay value if it has one, a later entry superseding an
// earlier, else its nibble)) to dense bf16 [M][K]. One thread per 8 weights.
extern "C" __global__ void oqc128_dequant_bf16(
    const uint8_t* __restrict__ W,
    unsigned short* __restrict__ out,
    int M, int K, int block_stride, int pad  // pad: spare elements after each row of out
) {
    const long long i8 = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i8 >= (long long)M * K / 8) return;
    const long long blk = i8 >> 4;         // row * (K / 128) + group
    const int pos = (int)(i8 & 15) * 8;    // first of the 8 within the group
    const int ss = block_stride - 64;
    const int n_ov = (ss - 2) >> 1;
    const uint8_t* sb = W + (long long)M * (K / 2) + blk * ss;
    uint32_t w;
    __builtin_memcpy(&w, W + i8 * 4, 4);
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[2 * j]     = (float)((int)(w << (28 - 8 * j)) >> 28);
        v[2 * j + 1] = (float)((int)(w << (24 - 8 * j)) >> 28);
    }
    for (int e = 0; e < n_ov; ++e) {
        const int rel = (int)sb[2 + 2 * e] - pos;
        const float ov = (float)(int8_t)sb[3 + 2 * e];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (i == rel) ? ov : v[i];
    }
    uint16_t sbits;
    __builtin_memcpy(&sbits, sb, 2);
    const float sw = (float)__builtin_bit_cast(_Float16, sbits);
    uint4 o;
    o.x = oqd_bf16(v[0] * sw) | (oqd_bf16(v[1] * sw) << 16);
    o.y = oqd_bf16(v[2] * sw) | (oqd_bf16(v[3] * sw) << 16);
    o.z = oqd_bf16(v[4] * sw) | (oqd_bf16(v[5] * sw) << 16);
    o.w = oqd_bf16(v[6] * sw) | (oqd_bf16(v[7] * sw) << 16);
    *(uint4*)(out + i8 * 8 + i8 * 8 / K * pad) = o;
}

// y[i] (+)= bf16 x[i] -> f32. The GEMM writes bf16 (the only output type
// hipBLASLt has tuned gfx1151 kernels for); callers want f32.
extern "C" __global__ void bf16_to_f32_store(
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    long long n,
    int accumulate
) {
    // 8 elements a thread (16-byte bf16 load, two float4); grid = n / 2048.
    const long long i = ((long long)blockIdx.x * 256 + threadIdx.x) * 8;
    if (i + 8 <= n && (n & 7) == 0) {
        const uint4 h = *(const uint4*)(x + i);
        float4 a = make_float4(__uint_as_float(h.x << 16), __uint_as_float(h.x & 0xffff0000u),
                               __uint_as_float(h.y << 16), __uint_as_float(h.y & 0xffff0000u));
        float4 b = make_float4(__uint_as_float(h.z << 16), __uint_as_float(h.z & 0xffff0000u),
                               __uint_as_float(h.w << 16), __uint_as_float(h.w & 0xffff0000u));
        float4* yp = (float4*)(y + i);
        if (accumulate) {
            const float4 ya = yp[0], yb = yp[1];
            a = make_float4(ya.x + a.x, ya.y + a.y, ya.z + a.z, ya.w + a.w);
            b = make_float4(yb.x + b.x, yb.y + b.y, yb.z + b.z, yb.w + b.w);
        }
        yp[0] = a;
        yp[1] = b;
        return;
    }
    for (long long j = i; j < i + 8 && j < n; ++j) {
        const float v = __uint_as_float((uint32_t)x[j] << 16);
        y[j] = accumulate ? y[j] + v : v;
    }
}

// y[r][c] = bf16 x[r][c] -> f32 + bias[c], for a linear's [rows][m] output: the
// bias rides the widening pass instead of a second read-modify-write of y.
extern "C" __global__ void bf16_to_f32_store_bias(
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    long long n,
    const float* __restrict__ bias,
    int m
) {
    const long long i = ((long long)blockIdx.x * 256 + threadIdx.x) * 8;
    if (i + 8 <= n && (m & 7) == 0) {
        const uint4 h = *(const uint4*)(x + i);
        const float4* bp = (const float4*)(bias + i % m);
        const float4 ba = bp[0], bb = bp[1];
        float4* yp = (float4*)(y + i);
        yp[0] = make_float4(__uint_as_float(h.x << 16) + ba.x, __uint_as_float(h.x & 0xffff0000u) + ba.y,
                            __uint_as_float(h.y << 16) + ba.z, __uint_as_float(h.y & 0xffff0000u) + ba.w);
        yp[1] = make_float4(__uint_as_float(h.z << 16) + bb.x, __uint_as_float(h.z & 0xffff0000u) + bb.y,
                            __uint_as_float(h.w << 16) + bb.z, __uint_as_float(h.w & 0xffff0000u) + bb.w);
        return;
    }
    for (long long j = i; j < i + 8 && j < n; ++j)
        y[j] = __uint_as_float((uint32_t)x[j] << 16) + bias[j % m];
}

// y[i] = f16 x[i] -> f32 (the f16 route's output).
extern "C" __global__ void f16_to_f32_store(
    const _Float16* __restrict__ x, float* __restrict__ y, long long n
) {
    long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    y[i] = (float)x[i];
}

// bf16 SwiGLU + FWHT for the w_down input on the bf16 route:
// out = rotate(silu(gate) * up [/ awq]) with bf16 in and out. Same math and
// order as fused_silu_mul_mq_rotate(_awq) + convert_f32_to_bf16, so the route
// is bit-identical to widening gate/up to f32 first; it skips three f32
// passes over [N x K]. `awq` may be null. grid = [K/256, N], block = 32.
__device__ __forceinline__ float oqd_f32(unsigned short h) {
    return __uint_as_float((uint32_t)h << 16);
}

extern "C" __launch_bounds__(32, 16) __global__ void silu_mul_rotate_bf16(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    const float* __restrict__ awq,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    unsigned short* __restrict__ out,
    int K, int pad
) {
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const long long base = (long long)blockIdx.y * K + blockIdx.x * 256 + d0;
    const int col = blockIdx.x * 256 + d0;
    const uint4 gq = *(const uint4*)(gate + base);
    const uint4 uq = *(const uint4*)(up + base);
    const uint32_t gw[4] = {gq.x, gq.y, gq.z, gq.w};
    const uint32_t uw[4] = {uq.x, uq.y, uq.z, uq.w};
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = oqd_f32((unsigned short)(gw[j >> 1] >> (16 * (j & 1))));
        const float u = oqd_f32((unsigned short)(uw[j >> 1] >> (16 * (j & 1))));
        float a = g / (1.0f + expf(-g)) * u;
        if (awq) a = a / awq[col + j];
        v[j] = a * signs1[d0 + j];
    }
    float t;
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (!(i & s)) { t = v[i]; v[i] = v[i] + v[i + s]; v[i + s] = t - v[i + s]; }
    #define HBFLY(x, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
        if (tid & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
    } while (0)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        HBFLY(v[i], 0x041F, 1);
        HBFLY(v[i], 0x081F, 2);
        HBFLY(v[i], 0x101F, 4);
        HBFLY(v[i], 0x201F, 8);
        HBFLY(v[i], 0x401F, 16);
    }
    #undef HBFLY
    uint32_t o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        o[i] = oqd_bf16(v[2 * i] * 0.0625f * signs2[d0 + 2 * i])
             | (oqd_bf16(v[2 * i + 1] * 0.0625f * signs2[d0 + 2 * i + 1]) << 16);
    *(uint4*)(out + base + (long long)blockIdx.y * pad) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Opus Quant W8 (Oq8G256: int8 [M][K], then f32 group scales [M][K/256]) to
// dense bf16 [M][K] for the hipBLASLt route. One thread per 8 weights.
extern "C" __global__ void oq8_dequant_bf16(
    const int8_t* __restrict__ W,
    const float* __restrict__ Ws,
    unsigned short* __restrict__ out,
    int M, int K, int pad
) {
    const long long i8 = ((long long)blockIdx.x * 256 + threadIdx.x) * 8;
    if (i8 >= (long long)M * K) return;
    const long long row = i8 / K;
    const int col = (int)(i8 - row * K);
    const float s = Ws[row * (K / 256) + col / 256];
    const uint2 w = *(const uint2*)(W + i8);
    uint4 o;
    o.x = oqd_bf16((float)(int8_t)(w.x) * s) | (oqd_bf16((float)(int8_t)(w.x >> 8) * s) << 16);
    o.y = oqd_bf16((float)(int8_t)(w.x >> 16) * s) | (oqd_bf16((float)(int8_t)(w.x >> 24) * s) << 16);
    o.z = oqd_bf16((float)(int8_t)(w.y) * s) | (oqd_bf16((float)(int8_t)(w.y >> 8) * s) << 16);
    o.w = oqd_bf16((float)(int8_t)(w.y >> 16) * s) | (oqd_bf16((float)(int8_t)(w.y >> 24) * s) << 16);
    *(uint4*)(out + i8 + row * pad) = o;
}

// Opus Quant W4 (Oq4G256: nibbles [M][K/2], then f32 group scales [M][K/256])
// to dense bf16 / f16 [M][K] for the hipBLASLt route. One thread per 8 weights.
__device__ __forceinline__ uint32_t oqd_f16(float v) {
    return __builtin_bit_cast(uint16_t, (_Float16)v);
}

template <bool F16>
__device__ __forceinline__ void oq4_dequant(
    const uint8_t* __restrict__ W, unsigned short* __restrict__ out, int M, int K, int pad
) {
    const long long i8 = ((long long)blockIdx.x * 256 + threadIdx.x) * 8;
    if (i8 >= (long long)M * K) return;
    const long long row = i8 / K;
    const int col = (int)(i8 - row * K);
    const float* Ws = (const float*)(W + (long long)M * (K / 2));
    const float s = Ws[row * (K / 256) + col / 256];
    const uint32_t w = *(const uint32_t*)(W + i8 / 2);
    uint32_t o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float lo = (float)((((int)((w >> (8 * i)) & 0xF)) << 28) >> 28) * s;
        const float hi = (float)((((int)((w >> (8 * i + 4)) & 0xF)) << 28) >> 28) * s;
        o[i] = F16 ? oqd_f16(lo) | (oqd_f16(hi) << 16) : oqd_bf16(lo) | (oqd_bf16(hi) << 16);
    }
    *(uint4*)(out + i8 + row * pad) = make_uint4(o[0], o[1], o[2], o[3]);
}
extern "C" __global__ void oq4_dequant_bf16(
    const uint8_t* __restrict__ W, unsigned short* __restrict__ out, int M, int K, int pad
) { oq4_dequant<false>(W, out, M, K, pad); }
extern "C" __global__ void oq4_dequant_f16(
    const uint8_t* __restrict__ W, unsigned short* __restrict__ out, int M, int K, int pad
) { oq4_dequant<true>(W, out, M, K, pad); }

// QTIP-4 trellis (Qtip4G256: per row, K/256 blocks of [f32 scale | 128 B
// nibble symbols], 132 B) to dense bf16 [M][K] for the hipBLASLt route. One
// thread per 8 weights. Decode is `gemv_qtip4g256`'s, verbatim: state_i = the
// last 3 symbols ending at i (leading zeros per group), 1MAD hash, baked renorm.
__device__ __forceinline__ float qtip4d_1mad(unsigned int state) {
    unsigned int x = state * 34038481u + 76625530u;
    unsigned int bs = (x & 0xFFu) + ((x >> 8) & 0xFFu)
                    + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    float raw = ((float)bs - 510.0f) * (1.0f / 147.800537109375f);
    return (raw - (-0.0071028476f)) * 0.9959345134f;
}

extern "C" __global__ void qtip4_dequant_bf16(
    const uint8_t* __restrict__ W,
    unsigned short* __restrict__ out,
    int M, int K, int pad
) {
    const long long i8 = ((long long)blockIdx.x * 256 + threadIdx.x) * 8;
    if (i8 >= (long long)M * K) return;
    const long long row = i8 / K;
    const int col = (int)(i8 - row * K);
    const uint8_t* g = W + (row * (K / 256) + col / 256) * 132;
    const float s = *(const float*)g;
    const int t = (col & 255) >> 3;
    const uint32_t pk = *(const uint32_t*)(g + 4 + t * 4);
    const uint32_t prev = t > 0 ? *(const uint32_t*)(g + 4 + (t - 1) * 4) : 0u;
    // Symbol window: [pos-2, pos-1, q0..q7] as a 40-bit run, newest in the low end.
    unsigned int a = (prev >> 24) & 0xFu, b = (prev >> 28) & 0xFu;
    uint32_t o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int q0 = (pk >> (8 * i)) & 0xFu, q1 = (pk >> (8 * i + 4)) & 0xFu;
        const float lo = s * qtip4d_1mad(((a << 8) | (b << 4) | q0) & 0xFFFu);
        const float hi = s * qtip4d_1mad(((b << 8) | (q0 << 4) | q1) & 0xFFFu);
        o[i] = oqd_bf16(lo) | (oqd_bf16(hi) << 16);
        a = q0;
        b = q1;
    }
    *(uint4*)(out + i8 + row * pad) = make_uint4(o[0], o[1], o[2], o[3]);
}

// DFlash drafter "plain" Opus blocks (arch-20: 256 consecutive weights per
// block, [f16 scale | 128 B signed int4] = 130 B, or [f16 scale | 256 int8]
// = 258 B) to dense bf16 [M][K] for the hipBLASLt route. One thread per 8
// weights; blocks are only 2-byte aligned, so 16-bit loads.
extern "C" __global__ void dflash_oq_plain_dequant_bf16(
    const uint8_t* __restrict__ W,
    unsigned short* __restrict__ out,
    unsigned long long n, // M * K
    int block_stride,     // 130 (int4) or 258 (int8)
    int eight_bit
) {
    const long long i8 = ((long long)blockIdx.x * 256 + threadIdx.x) * 8;
    if (i8 >= n) return;
    const long long blk = i8 >> 8;
    const int pos = (int)(i8 & 255);
    const uint8_t* b = W + blk * block_stride;
    const float s = (float)*(const _Float16*)b;
    float v[8];
    if (eight_bit) {
        const uint16_t* p = (const uint16_t*)(b + 2 + pos);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t w = p[i];
            v[2 * i] = (float)(int8_t)(w & 0xff) * s;
            v[2 * i + 1] = (float)(int8_t)(w >> 8) * s;
        }
    } else {
        const uint16_t* p = (const uint16_t*)(b + 2 + pos / 2);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w = p[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                v[4 * i + j] = (float)((((int)((w >> (4 * j)) & 0xF)) << 28) >> 28) * s;
        }
    }
    uint4 o;
    o.x = oqd_bf16(v[0]) | (oqd_bf16(v[1]) << 16);
    o.y = oqd_bf16(v[2]) | (oqd_bf16(v[3]) << 16);
    o.z = oqd_bf16(v[4]) | (oqd_bf16(v[5]) << 16);
    o.w = oqd_bf16(v[6]) | (oqd_bf16(v[7]) << 16);
    *(uint4*)(out + i8) = o;
}

// Q8_0 ([M][K/32] blocks of {f16 scale, 32 x i8}) expanded to dense f16
// [M][K], for an f16 hipBLASLt GEMM. One thread per weight.
extern "C" __global__ void q8_0_dequant_f16(
    const uint8_t* __restrict__ W,
    _Float16* __restrict__ out,
    long long n
) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const uint8_t* blk = W + (i >> 5) * 34;
    const float sc = (float)*(const _Float16*)blk;
    out[i] = (_Float16)(sc * (float)(int8_t)blk[2 + (i & 31)]);
}
