// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Batched partial RoPE, half-split convention (HF rotate_half) — see
// kernels/src/rope_partial_halfsplit.hip for the per-position twin and
// docs/plans/qwen35-mq4-quality-gap.md §"RoPE convention probe / halfsplit fix"
// for the rationale. Pairs are (i, i + n_rot/2). Dispatched from
// rope_partial_interleaved_f32_batched as the default since 2026-05-12;
// the interleaved batched kernel remains available for legacy reproducibility
// behind HIPFIRE_ROPE_INTERLEAVED_LEGACY=1.
//
// Grid: [ceil(n_rot/2 / 32), batch_size, 1], block (32, 8).
// Q/K are [batch_size × n_heads × head_dim] row-major.

extern "C" __global__ void rope_partial_halfsplit_batched_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ positions,
    int n_heads_q,
    int n_heads_k,
    int head_dim,
    int n_rot,
    int basis_dim,
    float freq_base,
    int batch_size,
    int pos_offset   // added to positions[b] for RoPE angle only;
                     // KV writes still use the raw physical slot.
) {
    // blockDim = (32 pairs, 8 head lanes). The angles are computed once per
    // (token, pair) and shared: cosf/sinf of a large angle is the costly
    // part, and one thread per pair looping over every head left a 2.7K-row
    // prefill latency-bound (27B: 2 ms for ~33 MB).
    __shared__ float cs[2][32];
    const int i = blockIdx.x * 32 + threadIdx.x;
    const int b = blockIdx.y;
    const int n_pairs = n_rot / 2;
    const int half = basis_dim / 2;
    if (b >= batch_size) return;
    if (threadIdx.y == 0 && i < n_pairs) {
        const int pos = positions[b] + pos_offset;
        const float freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)basis_dim);
        const float angle = (float)pos * freq;
        cs[0][threadIdx.x] = cosf(angle);
        cs[1][threadIdx.x] = sinf(angle);
    }
    __syncthreads();
    if (i >= n_pairs) return;
    const float cos_a = cs[0][threadIdx.x], sin_a = cs[1][threadIdx.x];
    for (int h = threadIdx.y; h < n_heads_q + n_heads_k; h += blockDim.y) {
        float* x = h < n_heads_q ? q + ((long long)b * n_heads_q + h) * head_dim
                                 : k + ((long long)b * n_heads_k + (h - n_heads_q)) * head_dim;
        const float v0 = x[i];
        const float v1 = x[i + half];
        x[i]        = v0 * cos_a - v1 * sin_a;
        x[i + half] = v0 * sin_a + v1 * cos_a;
    }
}
