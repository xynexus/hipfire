// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

// `mq_rotate_x` / `mq_rotate_x_128` (gemv_mq4g256.hip, gemv_mq4g128.hip) with
// the result stored narrow: bf16 (round to nearest even, convert_f32_to_bf16's
// expression) or f16 (the `(_Float16)` cast convert_f32_to_f16 does). Every
// prefill GEMM that takes a 16-bit activation ran the rotation and then a
// conversion pass over its f32 result; this is the same arithmetic in one
// launch, bit-identical to the pair.
//
// E elements a thread (8: FWHT-256, 4: FWHT-128), 32 threads a group.
// Grid: [K / (32 * E), batch, 1]. Block: [32].

#include <hip/hip_runtime.h>
#include <stdint.h>

// The FWHT of one group and the narrow store. `v`: this lane's E elements,
// already times signs1; `out`: the lane's first element.
template <int E, int F16>
__device__ __forceinline__ void mq_fwht_narrow(
    float* v, uint16_t* __restrict__ out, const float* __restrict__ signs2, int d0
) {
    const int tid = threadIdx.x;
    // Local butterfly: strides 1 .. E / 2.
    #pragma unroll
    for (int h = 1; h < E; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < E; ++i) {
            if (!(i & h)) {
                const float t = v[i];
                v[i] = t + v[i + h];
                v[i + h] = t - v[i + h];
            }
        }
    }
    // Wave butterfly: strides 1 .. 16 in thread space via ds_swizzle.
    #define NBFLY(pat, str) \
        _Pragma("unroll") \
        for (int i = 0; i < E; ++i) { \
            const float p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v[i]), (pat))); \
            v[i] = (tid & (str)) ? p - v[i] : v[i] + p; \
        }
    NBFLY(0x041F, 1)
    NBFLY(0x081F, 2)
    NBFLY(0x101F, 4)
    NBFLY(0x201F, 8)
    NBFLY(0x401F, 16)
    #undef NBFLY

    const float s = E == 8 ? 0.0625f : 0.0883883476f; // 1 / sqrt(group)
    #pragma unroll
    for (int i = 0; i < E; ++i) {
        const float r = v[i] * s * signs2[d0 + i];
        if (F16) {
            out[i] = __builtin_bit_cast(uint16_t, (_Float16)r);
        } else {
            const uint32_t bits = __float_as_uint(r);
            out[i] = (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
    }
}

template <int E, int F16>
__device__ __forceinline__ void mq_rotate_narrow(
    const float* __restrict__ x_in,
    uint16_t* __restrict__ x_out,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K,
    int pad // spare elements after each row of x_out
) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    if (group >= K / (32 * E)) return;
    const int d0 = tid * E;
    const long long base = (long long)blockIdx.y * K + group * (32 * E) + d0;

    float v[E];
    #pragma unroll
    for (int i = 0; i < E; ++i) v[i] = x_in[base + i] * signs1[d0 + i];
    mq_fwht_narrow<E, F16>(v, x_out + base + (long long)blockIdx.y * pad, signs2, d0);
}

__device__ __forceinline__ float mqn_bf16(const uint16_t* p, long long i) {
    return __uint_as_float((unsigned int)p[i] << 16);
}

// `qsa_apply_output_gate_qg` then `mq_rotate_x_bf16` in one launch (bit-identical
// to the pair): the attention output times the sigmoid of its gate -- each
// head's second half of the bf16 q_proj row -- rotated to the FWHT-256 frame
// and stored bf16, ready to be the output projection's activation. head_dim
// 256, so a head is a group. Grid: [n_heads, rows]. Block: [32].
extern "C" __launch_bounds__(32, 16)
__global__ void qsa_gate_rotate_bf16(
    const float* __restrict__ ctx,       // [rows, n_heads, 256]
    const uint16_t* __restrict__ qg,     // [rows, n_heads, 512] bf16: query | gate
    uint16_t* __restrict__ out,          // [rows, n_heads, 256] bf16
    const float* __restrict__ signs1, const float* __restrict__ signs2, int n_heads, int pad
) {
    const int d0 = threadIdx.x * 8;
    const long long head = (long long)blockIdx.y * n_heads + blockIdx.x;
    const long long base = head * 256 + d0;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = mqn_bf16(qg, head * 512 + 256 + d0 + i);
        v[i] = (ctx[base + i] / (1.0f + __expf(-g))) * signs1[d0 + i];
    }
    mq_fwht_narrow<8, 0>(v, out + base + (long long)blockIdx.y * pad, signs2, d0);
}

// `gated_norm_sigmoid_f32` (over a bf16 z) then `mq_rotate_x_bf16` in one
// launch: rmsnorm(x) * weight * sigmoid(z) per 128-wide head, two heads a
// group (lanes 0-15 and 16-31), rotated and stored bf16. Bit-identical to the
// pair.
// Grid: [n_heads / 2, rows]. Block: [32].
extern "C" __launch_bounds__(32, 16)
__global__ void gdn_gate_norm_rotate_bf16(
    const float* __restrict__ x,         // [rows, n_heads, 128]
    const uint16_t* __restrict__ z,      // [rows, n_heads, 128] bf16
    const float* __restrict__ weight,    // [128]
    uint16_t* __restrict__ out,          // [rows, n_heads, 128] bf16
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    int n_heads, float eps, int pad
) {
    const int tid = threadIdx.x;
    const int d0 = tid * 8, dh = (tid & 15) * 8;
    const long long base = ((long long)blockIdx.y * n_heads + 2 * blockIdx.x) * 128 + d0;
    float v[8], p[8];
    // The sum of squares in gated_norm_sigmoid's order, so the result is the
    // same bits: there lane t adds elements t, t+32, t+64, t+96 and the 32
    // partials reduce by xor 16, 8, 4, 2, 1. Here element e sits in lane e/8,
    // slot e%8, so partial 8L+s forms in lane L < 4 from lanes L, L+4, L+8,
    // L+12, and the tree is lanes ^2, ^1 then slots ^4, ^2, ^1. Lanes 0-3 of
    // each half hold the true sum; lane 0's is broadcast. The fmaf chain is
    // what that kernel's `sq += x * x` loop compiles to (bench_qsa_query_prep
    // checks the two stay equal).
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = x[base + i];
        const float a = __shfl_xor(v[i], 4), b = __shfl_xor(v[i], 8), c = __shfl_xor(v[i], 12);
        p[i] = fmaf(c, c, fmaf(b, b, fmaf(a, a, v[i] * v[i])));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] += __shfl_xor(p[i], 2);
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] += __shfl_xor(p[i], 1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[i] += p[i + 4];
    p[0] += p[2]; p[1] += p[3];
    const float sq = __shfl(p[0] + p[1], tid & 16);
    const float inv_rms = rsqrtf(sq / 128.0f + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float normed = v[i] * inv_rms * weight[dh + i];
        const float gate = 1.0f / (1.0f + __expf(-mqn_bf16(z, base + i)));
        v[i] = (normed * gate) * signs1[d0 + i];
    }
    mq_fwht_narrow<8, 0>(v, out + base + (long long)blockIdx.y * pad, signs2, d0);
}

// `silu_mul_f32` over a bf16 gate and up (two GEMM products as hipBLASLt left
// them) then `mq_rotate_x_bf16`, in one launch: the SwiGLU of a dense expert
// written as its down projection's operand. Bit-identical to widening both,
// silu_mul_f32 and the rotate-and-narrow. Grid: [K / 256, rows]. Block: [32].
extern "C" __launch_bounds__(32, 16)
__global__ void silu_mul_rotate_narrow(
    const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
    uint16_t* __restrict__ out,
    const float* __restrict__ signs1, const float* __restrict__ signs2, int K, int pad
) {
    const int d0 = threadIdx.x * 8;
    const long long base = (long long)blockIdx.y * K + blockIdx.x * 256 + d0;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = mqn_bf16(gate, base + i);
        v[i] = ((g / (1.0f + expf(-g))) * mqn_bf16(up, base + i)) * signs1[d0 + i];
    }
    mq_fwht_narrow<8, 0>(v, out + base + (long long)blockIdx.y * pad, signs2, d0);
}

#define MQ_ROTATE_NARROW(NAME, E, F16) \
extern "C" __launch_bounds__(32, 16) \
__global__ void NAME( \
    const float* __restrict__ x_in, uint16_t* __restrict__ x_out, \
    const float* __restrict__ signs1, const float* __restrict__ signs2, int K, int pad \
) { \
    mq_rotate_narrow<E, F16>(x_in, x_out, signs1, signs2, K, pad); \
}
MQ_ROTATE_NARROW(mq_rotate_x_bf16, 8, 0)
MQ_ROTATE_NARROW(mq_rotate_x_f16, 8, 1)
MQ_ROTATE_NARROW(mq_rotate_x_128_f16, 4, 1)
MQ_ROTATE_NARROW(mq_rotate_x_128_bf16, 4, 0)
