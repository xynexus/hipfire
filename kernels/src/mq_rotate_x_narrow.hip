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

template <int E, int F16>
__device__ __forceinline__ void mq_rotate_narrow(
    const float* __restrict__ x_in,
    uint16_t* __restrict__ x_out,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K
) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    if (group >= K / (32 * E)) return;
    const int d0 = tid * E;
    const long long base = (long long)blockIdx.y * K + group * (32 * E) + d0;

    float v[E];
    #pragma unroll
    for (int i = 0; i < E; ++i) v[i] = x_in[base + i] * signs1[d0 + i];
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
            x_out[base + i] = __builtin_bit_cast(uint16_t, (_Float16)r);
        } else {
            const uint32_t bits = __float_as_uint(r);
            x_out[base + i] = (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
    }
}

#define MQ_ROTATE_NARROW(NAME, E, F16) \
extern "C" __launch_bounds__(32, 16) \
__global__ void NAME( \
    const float* __restrict__ x_in, uint16_t* __restrict__ x_out, \
    const float* __restrict__ signs1, const float* __restrict__ signs2, int K \
) { \
    mq_rotate_narrow<E, F16>(x_in, x_out, signs1, signs2, K); \
}
MQ_ROTATE_NARROW(mq_rotate_x_bf16, 8, 0)
MQ_ROTATE_NARROW(mq_rotate_x_f16, 8, 1)
MQ_ROTATE_NARROW(mq_rotate_x_128_f16, 4, 1)
MQ_ROTATE_NARROW(mq_rotate_x_128_bf16, 4, 0)
