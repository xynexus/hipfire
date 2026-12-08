// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Per-channel gated-residual read side, for Qwen3.8-Flash-Next (qwen4_exp).
//
// Sibling of `hc_input_map_4stream`, which serves DeepSeek V4. The two agree on
// the residual LAYOUT — `hc_mult` streams of `hidden` floats — and on nothing
// else, so this is a separate kernel rather than a flag on that one:
//
//   deepseek4:  x_out[d] = SUM_s  a_vec[s]            * X[s, d]   (4 scalars)
//   qwen4_exp:  x_out[d] = MEAN_s w[s * hidden + d]   * X[s, d]   (per channel)
//
// Two differences, both of which change the result rather than the performance:
// the gate is per-CHANNEL (a `[hc_mult, hidden]` plane, not four scalars), and
// the collapse is a MEAN, not a sum — a sum would come out `hc_mult` times too
// large. See `Qwen4ExpTextGatedResidual.forward` in the vendored reference, and
// `crates/hipfire-arch-qwen4exp/src/hc.rs` for the CPU oracle this is differenced
// against.
//
// `mix` is expected already sigmoid-activated and `streams` already normalised;
// both are produced by the low-rank gate and the grouped RMSNorm respectively, so
// this kernel is a pure elementwise collapse and stays trivially correct.
//
// Grid: (ceil(hidden / BLOCK_HIDDEN)). Block = BLOCK_HIDDEN.

#define BLOCK_HIDDEN 256

__launch_bounds__(BLOCK_HIDDEN)
extern "C" __global__ void hc_input_map_perchannel(
    const float* __restrict__ mix,      // [hc_mult, hidden] fp32, post-sigmoid
    const float* __restrict__ streams,  // [hc_mult, hidden] fp32, post-norm
    float*       __restrict__ x_out,    // [hidden] fp32
    int hidden,
    int hc_mult
) {
    const int d = blockIdx.x * BLOCK_HIDDEN + threadIdx.x;
    if (d >= hidden) return;
    // grid.y = row of a batch.
    mix += (long long)blockIdx.y * hc_mult * hidden;
    streams += (long long)blockIdx.y * hc_mult * hidden;
    x_out += (long long)blockIdx.y * hidden;

    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        const long long i = (long long)s * hidden + d;
        acc = fmaf(mix[i], streams[i], acc);
    }
    // MEAN, not sum — see the header.
    x_out[d] = acc / (float)hc_mult;
}

// hc_input_map_perchannel fed by hc_norm_read_rows: the mix arrives RAW (the
// sigmoid is applied here) and the normed streams are recomputed from the raw
// ones and the per-stream scale. Both with the unfused kernels' expressions, so
// the result is bit-identical while two full-width passes go away.
// Grid: (ceil(hidden / BLOCK_HIDDEN), rows).
__launch_bounds__(BLOCK_HIDDEN)
extern "C" __global__ void hc_input_map_norm_sig(
    const float* __restrict__ mix,      // [rows, hc_mult, hidden] pre-sigmoid
    const float* __restrict__ streams,  // [rows, hc_mult, hidden] raw
    const float* __restrict__ scale,    // [rows, hc_mult]
    const float* __restrict__ weight,   // [hc_mult, hidden] norm weight
    float*       __restrict__ x_out,    // [rows, hidden]
    int hidden,
    int hc_mult
) {
    const int d = blockIdx.x * BLOCK_HIDDEN + threadIdx.x;
    if (d >= hidden) return;
    const long long r = blockIdx.y;
    mix += r * hc_mult * hidden;
    streams += r * hc_mult * hidden;
    scale += r * hc_mult;
    x_out += r * hidden;

    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        const long long i = (long long)s * hidden + d;
        const float m = 1.0f / (1.0f + __expf(-mix[i]));
        const float nv = streams[i] * scale[s] * (1.0f + weight[i]);
        acc = fmaf(m, nv, acc);
    }
    x_out[d] = acc / (float)hc_mult;
}

// hc_input_map_norm_sig with the pre-sigmoid mix in f16 (hipBLASLt's f16
// output; f32 output picks a 5x slower kernel at this shape).
__launch_bounds__(BLOCK_HIDDEN)
extern "C" __global__ void hc_input_map_norm_sig_h(
    const _Float16* __restrict__ mix,   // [rows, hc_mult, hidden] pre-sigmoid
    const float* __restrict__ streams,  // [rows, hc_mult, hidden] raw
    const float* __restrict__ scale,    // [rows, hc_mult]
    const float* __restrict__ weight,   // [hc_mult, hidden] norm weight
    float*       __restrict__ x_out,    // [rows, hidden]
    int hidden,
    int hc_mult
) {
    const int d = blockIdx.x * BLOCK_HIDDEN + threadIdx.x;
    if (d >= hidden) return;
    const long long r = blockIdx.y;
    mix += r * hc_mult * hidden;
    streams += r * hc_mult * hidden;
    scale += r * hc_mult;
    x_out += r * hidden;

    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        const long long i = (long long)s * hidden + d;
        const float m = 1.0f / (1.0f + __expf(-(float)mix[i]));
        const float nv = streams[i] * scale[s] * (1.0f + weight[i]);
        acc = fmaf(m, nv, acc);
    }
    x_out[d] = acc / (float)hc_mult;
}

// hc_input_map_norm_sig_h over f16 streams (hc_norm_read_rows_sh's).
__launch_bounds__(BLOCK_HIDDEN)
extern "C" __global__ void hc_input_map_norm_sig_hh(
    const _Float16* __restrict__ mix,     // [rows, hc_mult, hidden] pre-sigmoid
    const _Float16* __restrict__ streams, // [rows, hc_mult, hidden] raw
    const float* __restrict__ scale,      // [rows, hc_mult]
    const float* __restrict__ weight,     // [hc_mult, hidden] norm weight
    float*       __restrict__ x_out,      // [rows, hidden]
    int hidden,
    int hc_mult
) {
    const int d = blockIdx.x * BLOCK_HIDDEN + threadIdx.x;
    if (d >= hidden) return;
    const long long r = blockIdx.y;
    mix += r * hc_mult * hidden;
    streams += r * hc_mult * hidden;
    scale += r * hc_mult;
    x_out += r * hidden;

    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        const long long i = (long long)s * hidden + d;
        const float m = 1.0f / (1.0f + __expf(-(float)mix[i]));
        const float nv = (float)streams[i] * scale[s] * (1.0f + weight[i]);
        acc = fmaf(m, nv, acc);
    }
    x_out[d] = acc / (float)hc_mult;
}

// hc_input_map_perchannel after hc_read_split_rows: the same per-channel mean,
// and block x == 0 also finishes the write gates from the per-stream partial
// inject dots: inject[r][j] = 2 * sigmoid(sum_g inj_part[r][g][j] * inv)
// (hc_inject_gate's expression). `inj_part` null = no inject projection.
// Grid: (ceil(hidden / BLOCK_HIDDEN), rows).
__launch_bounds__(BLOCK_HIDDEN)
extern "C" __global__ void hc_input_map_inj(
    const float* __restrict__ mix,       // [rows, hc_mult, hidden] post-sigmoid
    const float* __restrict__ streams,   // [rows, hc_mult, hidden] post-norm
    float*       __restrict__ x_out,     // [rows, hidden]
    const float* __restrict__ inj_part,  // [rows, hc_mult, 4] or null
    float*       __restrict__ inject,    // [rows, hc_mult]
    int hidden,
    int hc_mult,
    float inv_scale
) {
    const long long r = blockIdx.y;
    if (inj_part != nullptr && blockIdx.x == 0 && (int)threadIdx.x < hc_mult) {
        const int j = threadIdx.x;
        float t = 0.0f;
        for (int g = 0; g < hc_mult; ++g) t += inj_part[(r * hc_mult + g) * 4 + j];
        inject[r * hc_mult + j] = 2.0f / (1.0f + __expf(-t * inv_scale));
    }
    const int d = blockIdx.x * BLOCK_HIDDEN + threadIdx.x;
    if (d >= hidden) return;
    mix += r * hc_mult * hidden;
    streams += r * hc_mult * hidden;
    x_out += r * hidden;
    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        const long long i = (long long)s * hidden + d;
        acc = fmaf(mix[i], streams[i], acc);
    }
    x_out[d] = acc / (float)hc_mult;
}

// hc_input_map_inj over hc_read_split_g's outputs: `normed` is the UNSCALED
// u = v * (1 + weight) and `part` [rows, hc, hidden / 256, 5] the per-group
// (sum v^2, 4 inject dots of u). Applies each stream's rms factor
// rsqrt(sum v^2 / hidden + eps) to the mix and to the inject dots.
// Grid: (ceil(hidden / 256), rows). Block = 256.
extern "C" __launch_bounds__(BLOCK_HIDDEN)
__global__ void hc_input_map_inj_g(
    const float* __restrict__ mix,       // [rows, hc_mult, hidden] post-sigmoid
    const float* __restrict__ normed,    // [rows, hc_mult, hidden] unscaled
    float*       __restrict__ x_out,     // [rows, hidden]
    const float* __restrict__ part,      // [rows, hc_mult, hidden / 256, 5]
    float*       __restrict__ inject,    // [rows, hc_mult]
    int hidden,
    int hc_mult,
    float inv_scale,
    float eps,
    int has_inject
) {
    __shared__ float sc[4];
    const long long r = blockIdx.y;
    const int ngp = hidden >> 8;
    const float* pr = part + r * hc_mult * ngp * 5;
    if ((int)threadIdx.x < hc_mult) {
        const int st = threadIdx.x;
        float t = 0.0f;
        for (int g = 0; g < ngp; ++g) t += pr[(st * ngp + g) * 5];
        sc[st] = rsqrtf(t / (float)hidden + eps);
    }
    __syncthreads();
    if (has_inject && blockIdx.x == 0 && (int)threadIdx.x < hc_mult) {
        const int j = threadIdx.x;
        float t = 0.0f;
        for (int st = 0; st < hc_mult; ++st) {
            float u = 0.0f;
            for (int g = 0; g < ngp; ++g) u += pr[(st * ngp + g) * 5 + 1 + j];
            t = fmaf(sc[st], u, t);
        }
        inject[r * hc_mult + j] = 2.0f / (1.0f + __expf(-t * inv_scale));
    }
    const int d = blockIdx.x * BLOCK_HIDDEN + threadIdx.x;
    if (d >= hidden) return;
    mix += r * hc_mult * hidden;
    normed += r * hc_mult * hidden;
    x_out += r * hidden;
    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        const long long i = (long long)s * hidden + d;
        acc = fmaf(mix[i] * sc[s], normed[i], acc);
    }
    x_out[d] = acc / (float)hc_mult;
}
