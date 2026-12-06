// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// MoE router softmax + top-8 + (optional) renormalize, in a single launch.
// Reads [n_exp] logits (up to 1024, bounded by one workgroup = 1024 threads),
// writes [8] i32 indices and [8] f32 weights to device buffers — no D2H
// sync required. Replaces the CPU-side softmax/sort/renorm that would
// otherwise block hipGraph capture.
//
// One workgroup, 256 threads. Supports n_exp up to 1024 by looping (each
// thread holds up to 4 logits). For n_exp == 256 (A3B) each thread handles
// one logit and the loops degenerate.
//
// Algorithm:
//   1. Load logits into shared memory, pad with -INF.
//   2. Numerically-stable softmax (find max → exp(l - max) → sum → divide).
//   3. Iteratively pick top-K: argmax reduction, record (idx, prob),
//      then replace the winning slot with -INF so the next iteration
//      picks a different expert.
//   4. If norm_topk_prob, renormalize the 8 weights to sum to 1.

#define BLOCK_SIZE 256
#define MAX_NEXP   1024
// Top-K is a RUNTIME argument. It was `#define K_TOP 8`, which is fine for the
// families that ship k=8 but excludes Qwen3.8-Flash-Next, whose router is top-10
// of 512. Only the shared-array bound is compile-time now.
#define MAX_K      16

extern "C" __launch_bounds__(BLOCK_SIZE, 2)
__global__ void moe_softmax_topk_renorm(
    const float* __restrict__ logits_in,   // [n_exp]
    int*         __restrict__ topk_idx,    // [k_top]
    float*       __restrict__ topk_w,      // [k_top]
    int n_exp,
    int norm_topk,                          // 0 = keep raw probs, 1 = renormalize
    int k_top,                              // clamped to [1, MAX_K]
    // >= 0: each idx row is [lead_id | k_top ids] (stride k_top + 1), so a
    // slot launch can run that row's shared expert as slot 0. Weights keep k_top.
    int lead_id,
    // Row stride of logits_in (>= n_exp). With sg_out, row r's logits_in[n_exp]
    // (the shared expert's gate logit riding the router GEMV) goes to sg_out[r].
    int stride,
    float* __restrict__ sg_out
) {
    const int K_TOP = (k_top < 1) ? 1 : ((k_top > MAX_K) ? MAX_K : k_top);
    // Row-batched: workgroup x handles row x (one launch per token row in
    // batched prefill); a [1] grid is the single-row call it always was.
    logits_in += (long long)blockIdx.x * stride;
    if (sg_out != nullptr && threadIdx.x == 0) sg_out[blockIdx.x] = logits_in[n_exp];
    if (lead_id >= 0) {
        topk_idx += (long long)blockIdx.x * (k_top + 1);
        if (threadIdx.x == 0) topk_idx[0] = lead_id;
        topk_idx += 1;
    } else {
        topk_idx += (long long)blockIdx.x * k_top;
    }
    topk_w += (long long)blockIdx.x * k_top;
    __shared__ float smem_v[MAX_NEXP];
    __shared__ int   smem_i[MAX_NEXP];
    __shared__ float reduce_v[BLOCK_SIZE];
    __shared__ int   reduce_i[BLOCK_SIZE];
    __shared__ int   picked_idx[MAX_K];
    __shared__ float picked_w[MAX_K];

    const int tid = threadIdx.x;

    // ── 1. Load logits into shared memory ──
    // Each thread may hold up to ceil(n_exp / BLOCK_SIZE) values.
    for (int i = tid; i < MAX_NEXP; i += BLOCK_SIZE) {
        smem_v[i] = (i < n_exp) ? logits_in[i] : -INFINITY;
        smem_i[i] = i;
    }
    __syncthreads();

    // ── 2. Softmax over n_exp ──
    // 2a. Find max (for numerical stability). Wave shuffles plus one barrier
    // instead of a barrier per tree level; max is order-independent.
    const int lane0 = tid & 31;
    float my_max = -INFINITY;
    for (int i = tid; i < n_exp; i += BLOCK_SIZE) {
        my_max = fmaxf(my_max, smem_v[i]);
    }
    reduce_v[tid] = my_max;
    __syncthreads();
    float mx = -INFINITY;
    #pragma unroll
    for (int w = 0; w < BLOCK_SIZE / 32; ++w) mx = fmaxf(mx, reduce_v[w * 32 + lane0]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
    const float max_val = mx;

    // 2b. Exp and sum. The sum keeps the shared-memory tree's addition order
    // (strides 128, 64, 32 across waves, then 16..1), so it is bit-identical.
    float my_sum = 0.0f;
    for (int i = tid; i < n_exp; i += BLOCK_SIZE) {
        float e = expf(smem_v[i] - max_val);
        smem_v[i] = e;
        my_sum += e;
    }
    reduce_i[tid] = __float_as_int(my_sum);
    __syncthreads();
    float sv[BLOCK_SIZE / 32];
    #pragma unroll
    for (int w = 0; w < BLOCK_SIZE / 32; ++w) sv[w] = __int_as_float(reduce_i[w * 32 + lane0]);
    #pragma unroll
    for (int st = BLOCK_SIZE / 64; st > 0; st >>= 1) {
        #pragma unroll
        for (int w = 0; w < st; ++w) sv[w] += sv[w + st];
    }
    float sm = sv[0];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down(sm, off);
    const float sum_exp = __shfl(sm, 0);
    const float inv_sum = 1.0f / sum_exp;

    // 2c. Divide → smem_v now holds softmaxed probs.
    for (int i = tid; i < n_exp; i += BLOCK_SIZE) {
        smem_v[i] = smem_v[i] * inv_sum;
    }
    __syncthreads();

    // ── 3. Iterative top-K: k_top rounds of argmax + mask ──
    // One barrier per round (it was one per tree level, ~9 a round). Every
    // wave reduces the round's per-thread candidates itself, in the SAME
    // order the shared-memory tree used -- strides 128, 64, 32 across waves,
    // then 16..1 within one, the lower slot keeping ties -- so the winner,
    // including tie-breaks, is unchanged. Candidates are double-buffered by
    // round parity: a round's writes cannot overtake the previous round's
    // reads, which all precede the barrier the writer has already passed.
    // The masked slot is only ever read again by the thread that owns it.
    __shared__ float cand_v[2][BLOCK_SIZE];
    __shared__ int   cand_i[2][BLOCK_SIZE];
    const int lane = tid & 31;
    for (int k = 0; k < K_TOP; k++) {
        float best_v = -INFINITY;
        int   best_i = -1;
        for (int i = tid; i < n_exp; i += BLOCK_SIZE) {
            float v = smem_v[i];
            if (v > best_v) { best_v = v; best_i = smem_i[i]; }
        }
        const int p = k & 1;
        cand_v[p][tid] = best_v;
        cand_i[p][tid] = best_i;
        __syncthreads();
        // Slot `lane` after the cross-wave levels: tree strides 128, 64, 32.
        float v[8];
        int   ix[8];
        #pragma unroll
        for (int w = 0; w < BLOCK_SIZE / 32; ++w) { v[w] = cand_v[p][w * 32 + lane]; ix[w] = cand_i[p][w * 32 + lane]; }
        #pragma unroll
        for (int s = BLOCK_SIZE / 64; s > 0; s >>= 1) {
            #pragma unroll
            for (int w = 0; w < s; ++w) {
                if (v[w + s] > v[w]) { v[w] = v[w + s]; ix[w] = ix[w + s]; }
            }
        }
        float bv = v[0];
        int   bi = ix[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off);
            const int   oi = __shfl_down(bi, off);
            if (lane + off < 32 && ov > bv) { bv = ov; bi = oi; }
        }
        const int   winner = __shfl(bi, 0);
        const float winner_w = __shfl(bv, 0);
        if (tid == 0) {
            picked_idx[k] = winner;
            picked_w[k]   = winner_w;
        }
        if (winner >= 0 && winner < n_exp) {
            if ((winner & (BLOCK_SIZE - 1)) == tid) {
                smem_v[winner] = -INFINITY;
            }
        }
    }
    __syncthreads();

    // ── 4. Optional renormalize of the picked probs ──
    if (tid == 0) {
        float s = 0.0f;
        for (int k = 0; k < K_TOP; k++) s += picked_w[k];
        if (norm_topk && s > 0.0f) {
            const float inv = 1.0f / s;
            for (int k = 0; k < K_TOP; k++) picked_w[k] *= inv;
        }
    }
    __syncthreads();

    // ── 5. Write output ──
    // Clamp the winner to a valid expert range before write-out. Under MQ4
    // expert quant on 122B-A10B, a NaN in the softmax can cause the argmax
    // reduction to select the sentinel `-1` (or any garbage); without this
    // guard the dispatch picks an out-of-bounds expert and the matmul
    // either GPU-faults (aperture violation) or reads stale weights.
    // Clamp: if invalid, route to expert 0 with weight 0 — output stays
    // mathematically correct (zero contribution) and dispatch stays in-bounds.
    // Closes #152.
    if (tid < K_TOP) {
        int   safe_idx = picked_idx[tid];
        float safe_w   = picked_w[tid];
        if (safe_idx < 0 || safe_idx >= n_exp) {
            safe_idx = 0;
            safe_w   = 0.0f;
        }
        topk_idx[tid] = safe_idx;
        topk_w[tid]   = safe_w;
    }
}
