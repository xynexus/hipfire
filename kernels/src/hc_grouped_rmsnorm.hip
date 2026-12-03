// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Grouped RMSNorm over a widened residual stream, for Qwen3.8-Flash-Next.
//
// The residual is `n_groups` streams of `group` floats laid out contiguously, and
// each stream normalises INDEPENDENTLY — not jointly over the full width. A flat
// norm over `n_groups * group` is the obvious wrong implementation and produces
// plausible output, so this is a separate kernel rather than a reuse of the model
// -wide RMSNorm.
//
// Two details from the reference (`Qwen4ExpTextRMSNorm`, which inherits
// `Qwen3_5RMSNorm.forward` and overrides only `_norm` to add the grouping):
//
//   * the scale is `(1.0f + weight[i])`, NOT `weight[i]` — the parameter is
//     zero-initialised, so multiplying by it alone collapses the stream to zero;
//   * `weight` spans the WHOLE vector, not one group, matching the checkpoint's
//     `hc_norm [hc_count * hidden]`.
//
// Differenced against `hipfire_arch_qwen4exp::hc::grouped_rmsnorm`, which shares
// no code with this.
//
// Grid: (n_groups). Block = BLOCK, striding over `group`.

#define BLOCK 256

__launch_bounds__(BLOCK)
extern "C" __global__ void hc_grouped_rmsnorm(
    const float* __restrict__ x,       // [n_groups, group]
    const float* __restrict__ weight,  // [n_groups, group]
    float*       __restrict__ out,     // [n_groups, group]
    int   group,
    int   n_groups,
    float eps
) {
    const int g = blockIdx.x;
    if (g >= n_groups) return;

    // grid.y = row of a batch: each row is n_groups groups and the weight spans
    // exactly one row's groups.
    const long long base = ((long long)blockIdx.y * n_groups + g) * group;
    const float* __restrict__ xg = x + base;
    const float* __restrict__ wg = weight + (long long)g * group;
    float*       __restrict__ og = out + base;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < group; i += BLOCK) {
        const float v = xg[i];
        acc = fmaf(v, v, acc);
    }

    __shared__ float red[BLOCK];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Mean of squares over THIS group only.
    const float scale = rsqrtf(red[0] / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += BLOCK) {
        og[i] = xg[i] * scale * (1.0f + wg[i]);
    }
}

// One residual READ's front half, fused, for a batch of rows (prefill). Per row
// (grid.x = row, BLOCK threads):
//   * per-stream RMS scale -> `scale_out[row][g]` (the reduction order of
//     hc_grouped_rmsnorm, so the scale is bit-identical);
//   * the normed row, held in LDS only -- hc_input_map_norm_sig recomputes it
//     from the raw streams with the same expression;
//   * `inject_out[row][j] = normed . inject_w[j]` (f16 weights, f32 dot), when
//     `inject_w` is non-null;
//   * the FWHT-256 rotation of the normed row (mq_rotate_x's butterflies and
//     signs, bit for bit) rounded to bf16 (RNE, as convert_f32_to_bf16) for the
//     mix_down GEMM.
// The unfused read wrote the f32 normed row, rotated it, converted it to bf16,
// converted it again to f16 for the inject GEMM, and re-read it in input_map.
// Dynamic LDS: (group * hc + BLOCK) floats.
__launch_bounds__(BLOCK)
extern "C" __global__ void hc_norm_read_rows(
    const float*    __restrict__ x,          // [rows, hc * group]
    const float*    __restrict__ weight,     // [hc * group]
    const float*    __restrict__ signs1,     // [256]
    const float*    __restrict__ signs2,     // [256]
    const _Float16* __restrict__ inject_w,   // [hc, hc * group] or null
    float*          __restrict__ scale_out,  // [rows, hc]
    unsigned short* __restrict__ xrot16,     // [rows, hc * group] bf16
    float*          __restrict__ inject_out, // [rows, hc]
    int   group,
    int   hc,
    float eps
) {
    extern __shared__ float sm[];
    const int width = group * hc;
    float* nl = sm;
    float* red = sm + width;
    const int tid = threadIdx.x;
    const long long row = blockIdx.x;
    const float* __restrict__ xr = x + row * width;

    for (int g = 0; g < hc; ++g) {
        const float* __restrict__ xg = xr + (long long)g * group;
        float acc = 0.0f;
        for (int i = tid; i < group; i += BLOCK) {
            const float v = xg[i];
            acc = fmaf(v, v, acc);
        }
        red[tid] = acc;
        __syncthreads();
        for (int s = BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        const float scale = rsqrtf(red[0] / (float)group + eps);
        __syncthreads();
        if (tid == 0) scale_out[row * hc + g] = scale;
        const float* __restrict__ wg = weight + (long long)g * group;
        for (int i = tid; i < group; i += BLOCK) nl[g * group + i] = xg[i] * scale * (1.0f + wg[i]);
    }
    __syncthreads();

    if (inject_w != nullptr) {
        for (int j = 0; j < hc; ++j) {
            const _Float16* __restrict__ wj = inject_w + (long long)j * width;
            float a = 0.0f;
            for (int i = tid; i < width; i += BLOCK) a = fmaf(nl[i], (float)wj[i], a);
            red[tid] = a;
            __syncthreads();
            for (int s = BLOCK / 2; s > 0; s >>= 1) {
                if (tid < s) red[tid] += red[tid + s];
                __syncthreads();
            }
            if (tid == 0) inject_out[row * hc + j] = red[0];
            __syncthreads();
        }
    }

    const int lane = tid & 31;
    const int d0 = lane * 8;
    #define HNR_BFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while (0)
    for (int blk = tid >> 5; blk < width / 256; blk += BLOCK / 32) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = nl[blk * 256 + d0 + i] * signs1[d0 + i];
        float t;
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & h) == 0) { t = v[i]; v[i] = v[i] + v[i + h]; v[i + h] = t - v[i + h]; }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            HNR_BFLY(v[i], 0x041F, 1);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x081F, 2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x101F, 4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x201F, 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x401F, 16);
        uint32_t packed[4];
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            uint32_t b[2];
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint32_t bits = __float_as_uint(v[i + e] * 0.0625f * signs2[d0 + i + e]);
                b[e] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            }
            packed[i >> 1] = b[0] | (b[1] << 16);
        }
        *(uint4*)(xrot16 + row * width + blk * 256 + d0) =
            make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
    #undef HNR_BFLY
}
