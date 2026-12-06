// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// MagnumQuant GEMV: FWHT-rotated HFQ4-G256.
// x_rot is PRE-ROTATED by the caller (one FWHT pass on x, not per-row).
// The inner loop is identical to standard HFQ4-G256 — zero rotation overhead.

__launch_bounds__(32, 16)
extern "C" __global__ void gemv_mq4g256(
    const char* __restrict__ A,
    const float* __restrict__ x_rot,   // PRE-ROTATED x (FWHT already applied)
    float* __restrict__ y,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;

    const int groups_per_row = K / 256;
    const int row_bytes = groups_per_row * 136;
    const char* row_ptr = A + (long long)row * row_bytes;

    float acc = 0.0f;

    for (int g = 0; g < groups_per_row; g++) {
        const char* gptr = row_ptr + g * 136;
        float scale = __builtin_bit_cast(float, *(const unsigned int*)(gptr));
        float zero  = __builtin_bit_cast(float, *(const unsigned int*)(gptr + 4));
        const unsigned char* nibbles = (const unsigned char*)(gptr + 8);

        int base_idx = g * 256 + tid * 8;
        int byte_off = tid * 4;

        unsigned char b0 = nibbles[byte_off];
        unsigned char b1 = nibbles[byte_off + 1];
        unsigned char b2 = nibbles[byte_off + 2];
        unsigned char b3 = nibbles[byte_off + 3];

        acc += (scale * (float)(b0 & 0xF) + zero) * x_rot[base_idx]
             + (scale * (float)(b0 >> 4)  + zero) * x_rot[base_idx + 1]
             + (scale * (float)(b1 & 0xF) + zero) * x_rot[base_idx + 2]
             + (scale * (float)(b1 >> 4)  + zero) * x_rot[base_idx + 3]
             + (scale * (float)(b2 & 0xF) + zero) * x_rot[base_idx + 4]
             + (scale * (float)(b2 >> 4)  + zero) * x_rot[base_idx + 5]
             + (scale * (float)(b3 & 0xF) + zero) * x_rot[base_idx + 6]
             + (scale * (float)(b3 >> 4)  + zero) * x_rot[base_idx + 7];
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_down(acc, offset);

    if (tid == 0) y[row] = acc;
}

// Rotate x in-place: applies FWHT to each 256-element group.
// Called ONCE before the GEMV, not per-row.
// 32 threads per group, 8 elements per thread, ds_swizzle butterfly.
//
// Grid: [groups_total, batch, 1]. For decode the caller passes batch=1 and
// blockIdx.y is always 0 (byte-identical to the pre-batching version).
// For prefill, batch=N; each block processes one group × one batch row.
// x_in / x_out are laid out as [batch × K] row-major.
extern "C" __launch_bounds__(32, 16)
__global__ void mq_rotate_x(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K
) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (group >= groups_total) return;

    const long long batch_off = (long long)blockIdx.y * K;
    const float* x_in_b  = x_in  + batch_off;
          float* x_out_b = x_out + batch_off;

    int d0 = tid * 8;
    int base = group * 256 + d0;

    float v0 = x_in_b[base]     * signs1[d0];
    float v1 = x_in_b[base + 1] * signs1[d0 + 1];
    float v2 = x_in_b[base + 2] * signs1[d0 + 2];
    float v3 = x_in_b[base + 3] * signs1[d0 + 3];
    float v4 = x_in_b[base + 4] * signs1[d0 + 4];
    float v5 = x_in_b[base + 5] * signs1[d0 + 5];
    float v6 = x_in_b[base + 6] * signs1[d0 + 6];
    float v7 = x_in_b[base + 7] * signs1[d0 + 7];

    // Local butterfly: strides 1, 2, 4
    float t;
    t = v0; v0 = v0 + v1; v1 = t - v1;
    t = v2; v2 = v2 + v3; v3 = t - v3;
    t = v4; v4 = v4 + v5; v5 = t - v5;
    t = v6; v6 = v6 + v7; v7 = t - v7;

    t = v0; v0 = v0 + v2; v2 = t - v2;
    t = v1; v1 = v1 + v3; v3 = t - v3;
    t = v4; v4 = v4 + v6; v6 = t - v6;
    t = v5; v5 = v5 + v7; v7 = t - v7;

    t = v0; v0 = v0 + v4; v4 = t - v4;
    t = v1; v1 = v1 + v5; v5 = t - v5;
    t = v2; v2 = v2 + v6; v6 = t - v6;
    t = v3; v3 = v3 + v7; v7 = t - v7;

    // Wave butterfly: strides 1-16 in thread space via ds_swizzle
    #define HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (tid & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while(0)

    #define HBFLY8(pat, str) \
        HBFLY(v0,pat,str); HBFLY(v1,pat,str); HBFLY(v2,pat,str); HBFLY(v3,pat,str); \
        HBFLY(v4,pat,str); HBFLY(v5,pat,str); HBFLY(v6,pat,str); HBFLY(v7,pat,str)

    HBFLY8(0x041F, 1);
    HBFLY8(0x081F, 2);
    HBFLY8(0x101F, 4);
    HBFLY8(0x201F, 8);
    HBFLY8(0x401F, 16);
    #undef HBFLY8
    #undef HBFLY

    const float s = 0.0625f;
    x_out_b[base]     = v0 * s * signs2[d0];
    x_out_b[base + 1] = v1 * s * signs2[d0 + 1];
    x_out_b[base + 2] = v2 * s * signs2[d0 + 2];
    x_out_b[base + 3] = v3 * s * signs2[d0 + 3];
    x_out_b[base + 4] = v4 * s * signs2[d0 + 4];
    x_out_b[base + 5] = v5 * s * signs2[d0 + 5];
    x_out_b[base + 6] = v6 * s * signs2[d0 + 6];
    x_out_b[base + 7] = v7 * s * signs2[d0 + 7];
}

// mq_rotate_x over the SwiGLU of an interleaved gate_up result:
// x[r, c] = silu(gu[r, c]) * gu[r, inter + c] (zaya_silu_mul_gate_up_f32's
// expression), rotated per 256-group; `inter % 256 == 0`. Bit-identical to the
// two-launch sequence. Grid: [total / 256, 1, 1], 32 threads.
extern "C" __launch_bounds__(32, 16)
__global__ void mq_rotate_x_swiglu(
    const float* __restrict__ gate_up,
    float* __restrict__ x_out,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int inter,
    int total
) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    if (group >= total / 256) return;
    const int d0 = tid * 8;
    const int i0 = group * 256 + d0;
    const int r = i0 / inter;
    const int c = i0 - r * inter;
    const float* row = gate_up + (long long)r * 2 * inter;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = row[c + i];
        v[i] = ((g / (1.0f + expf(-g))) * row[inter + c + i]) * signs1[d0 + i];
    }
    float t;
    #pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & h) == 0) { t = v[i]; v[i] = v[i] + v[i + h]; v[i + h] = t - v[i + h]; }
        }
    }
    #define WBFLY(x, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
        if (tid & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
    } while (0)
    #pragma unroll
    for (int i = 0; i < 8; ++i) WBFLY(v[i], 0x041F, 1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) WBFLY(v[i], 0x081F, 2);
    #pragma unroll
    for (int i = 0; i < 8; ++i) WBFLY(v[i], 0x101F, 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) WBFLY(v[i], 0x201F, 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) WBFLY(v[i], 0x401F, 16);
    #undef WBFLY
    #pragma unroll
    for (int i = 0; i < 8; ++i) x_out[i0 + i] = v[i] * 0.0625f * signs2[d0 + i];
}

// mq_rotate_x fused with quantize_act_oq8 (group 256 = this block's group):
// writes the rotated f32 row AND its int8 + per-group scale, the quantizer's
// expressions on the same stored values, so both outputs are bit-identical to
// the two-launch sequence. Grid/block as mq_rotate_x.
extern "C" __launch_bounds__(32, 16)
__global__ void mq_rotate_x_q8(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    signed char* __restrict__ xq,
    float* __restrict__ xs,
    int K
) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (group >= groups_total) return;
    const long long batch_off = (long long)blockIdx.y * K;
    const int d0 = tid * 8;
    const long long base = batch_off + group * 256 + d0;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = x_in[base + i] * signs1[d0 + i];
    float t;
    #pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & h) == 0) { t = v[i]; v[i] = v[i] + v[i + h]; v[i + h] = t - v[i + h]; }
        }
    }
    #define QBFLY(x, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
        if (tid & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
    } while (0)
    #pragma unroll
    for (int i = 0; i < 8; ++i) QBFLY(v[i], 0x041F, 1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) QBFLY(v[i], 0x081F, 2);
    #pragma unroll
    for (int i = 0; i < 8; ++i) QBFLY(v[i], 0x101F, 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) QBFLY(v[i], 0x201F, 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) QBFLY(v[i], 0x401F, 16);
    #undef QBFLY
    const float s = 0.0625f;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = v[i] * s * signs2[d0 + i];
        x_out[base + i] = v[i];
        amax = fmaxf(amax, fabsf(v[i]));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (tid == 0) xs[(long long)blockIdx.y * groups_total + group] = scale;
    int q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = max(-127, min(127, (int)lroundf(v[i] * inv)));
    *(uint2*)(xq + base) = make_uint2(
        (q[0] & 0xff) | ((q[1] & 0xff) << 8) | ((q[2] & 0xff) << 16) | ((unsigned)(q[3] & 0xff) << 24),
        (q[4] & 0xff) | ((q[5] & 0xff) << 8) | ((q[6] & 0xff) << 16) | ((unsigned)(q[7] & 0xff) << 24));
}
