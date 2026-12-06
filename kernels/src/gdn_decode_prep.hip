// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// One decode token's GatedDeltaNet input prep in one launch, replacing
//
//   fused_sigmoid_alpha_gate_f32   (beta = sigmoid(b), alpha gate)
//   conv1d_silu_split_f32          (4-tap causal conv + SiLU, Q/K/V split)
//   fused_qk_l2_norm_scale_f32     (Q, K l2-norm, Q scale)
//   repeat_interleave_qk_f32       (Q, K up to the V head count)
//
// with each step's arithmetic copied verbatim (same expressions, same
// summation order), so the output is bit-identical to the four launches.
//
// grid [key_heads + value_heads], block = head_dim (a multiple of 32, <= 256;
// key and value heads the same width). Block h < key_heads: the Q and K
// channels of key head h — conv, norm, then `ratio` copies. Block
// key_heads + j: value head j's V channels, and its two gates.
// n_tokens > 1 (speculative verify rows): every buffer is per token
// ([t][...]), each channel's ring advances token by token, and with
// `snapshots` the ring after token t lands at snapshots + t * channels * 3
// (conv1d_silu_split_f32's layout), which rollback restores from.
__launch_bounds__(256)
extern "C" __global__ void gdn_decode_prep_f32(
    float* __restrict__ q_out,          // [n][key_heads * ratio * hd]
    float* __restrict__ k_out,          // [n][key_heads * ratio * hd]
    float* __restrict__ v_out,          // [n][value_heads * hd]
    const float* __restrict__ input,    // [n][2 * k_dim + v_dim] fused projection
    const float* __restrict__ weight,   // [channels * 4]
    float* __restrict__ state,          // [channels * 3]
    float* __restrict__ beta,           // [n][value_heads] in place
    float* __restrict__ alpha,          // [n][value_heads] in place
    const float* __restrict__ dt_bias,  // [value_heads]
    const float* __restrict__ a_log,    // [value_heads]
    int key_heads, int ratio, int hd, float q_scale, float eps,
    int n_tokens, float* __restrict__ snapshots
) {
    __shared__ float qs[256], ks[256];
    const int tid = threadIdx.x;
    const int k_dim = key_heads * hd;
    const int value_heads = key_heads * ratio;
    const int n_channels = 2 * k_dim + value_heads * hd;
    auto conv = [&](int t, int c) -> float {
        float x = input[t * n_channels + c];
        float s0 = state[c * 3];
        float s1 = state[c * 3 + 1];
        float s2 = state[c * 3 + 2];
        float y = weight[c * 4 + 3] * x + weight[c * 4 + 2] * s0
                + weight[c * 4 + 1] * s1 + weight[c * 4] * s2;
        float result = y / (1.0f + expf(-y));
        state[c * 3 + 2] = s1;
        state[c * 3 + 1] = s0;
        state[c * 3]     = x;
        if (snapshots != nullptr) {
            float* snap = snapshots + (size_t)t * (size_t)n_channels * 3 + (size_t)c * 3;
            snap[0] = x;
            snap[1] = s0;
            snap[2] = s1;
        }
        return result;
    };
    if ((int)blockIdx.x >= key_heads) {
        const int j = blockIdx.x - key_heads;
        for (int t = 0; t < n_tokens; ++t) {
            v_out[t * value_heads * hd + j * hd + tid] = conv(t, 2 * k_dim + j * hd + tid);
            if (tid == 0) {
                float* bt = beta + t * value_heads;
                float* at = alpha + t * value_heads;
                bt[j] = 1.0f / (1.0f + expf(-bt[j]));
                float biased = at[j] + dt_bias[j];
                float sp = (biased > 20.0f) ? biased
                         : ((biased < -20.0f) ? expf(biased) : logf(1.0f + expf(biased)));
                at[j] = sp * (-expf(a_log[j]));
            }
        }
        return;
    }
    const int h = blockIdx.x;
    const int lane = tid & 31;
    for (int t = 0; t < n_tokens; ++t) {
        qs[tid] = conv(t, h * hd + tid);
        ks[tid] = conv(t, k_dim + h * hd + tid);
        __syncthreads();
        // fused_qk_l2_norm_scale_f32's reductions are one wave's: lane l sums
        // elements l, l + 32, ... then a 32-lane xor tree. Every wave repeats
        // them, so each has the norms without another barrier.
        float q_sq = 0.0f, k_sq = 0.0f;
        for (int i = lane; i < hd; i += 32) q_sq += qs[i] * qs[i];
        for (int i = lane; i < hd; i += 32) k_sq += ks[i] * ks[i];
        for (int o = 16; o > 0; o >>= 1) {
            q_sq += __shfl_xor(q_sq, o);
            k_sq += __shfl_xor(k_sq, o);
        }
        float q = qs[tid] * rsqrtf(q_sq + eps);
        q *= q_scale;
        const float k = ks[tid] * rsqrtf(k_sq + eps);
        float* qo = q_out + t * value_heads * hd;
        float* ko = k_out + t * value_heads * hd;
        for (int r = 0; r < ratio; ++r) {
            qo[(h * ratio + r) * hd + tid] = q;
            ko[(h * ratio + r) * hd + tid] = k;
        }
        __syncthreads();
    }
}
