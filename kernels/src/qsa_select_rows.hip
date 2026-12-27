// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// QSA block selection for every row of a prefill chunk in one launch.
//
// Per row r (query position pos0 + r): score each of its nb = (pos + 1) /
// ratio full blocks against the pooled block keys as qsa_score_prepared does
// (sum over indexer heads of relu(q_h . k_b), / sqrt(head_dim)), then keep the
// top k_max with qsa_topk_mask's rule (threshold bisection; ties at the
// threshold filled in increasing block order). Output is a bitmask per row,
// `words` u32 per row. Rows with nb <= k_max select every block and skip the
// scoring. The open tail (positions past the last full block) is not in the
// mask: the attention always admits it, as qsa_select_indices does.
//
// The prefill used to run pool + score + top-k + select + a host sync for the
// selected count once per row per layer.
//
// grid = [rows], block = 256, dynamic LDS = 4 * n_blocks_max bytes. A prefix too
// long for that (`gsc` non-null) keeps the scores in gsc[rows][pre_stride] and
// sets mask bits in global memory when words > 512; dynamic LDS is then 0.

#include <hip/hip_runtime.h>

#define QSR_T 256

// A few rows (a speculative verify): the select kernel's grid is one
// workgroup per row, so a 2-row verify scored ~1000 blocks at 4K context on 2
// of 40 CUs (~125 us a layer). This scores them one wave per (row, block),
// 8 blocks a workgroup, with qsa_score_prepared's exact arithmetic (each
// product rounded alone, the same 256-slot tree, relu per head, / sqrt), so a
// verify row selects what decode would. head_dim <= 256.
// grid = [ceil(n_blocks_max / 8), rows], block = 256.
extern "C" __launch_bounds__(QSR_T) __global__ void qsa_score_rows(
    const float* __restrict__ ix_q,        // [rows][n_heads * head_dim]
    const float* __restrict__ block_keys,  // [n_blocks_total][head_dim]
    float* __restrict__ scores,            // [rows][stride]
    int pos0, int ratio, int n_heads, int head_dim, int stride
) {
    __shared__ float qs[4 * 256];
    const int r = blockIdx.y;
    const int qw = n_heads * head_dim;
    for (int i = threadIdx.x; i < qw; i += QSR_T) qs[i] = ix_q[(long long)r * qw + i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * (QSR_T / 32) + (threadIdx.x >> 5);
    if (b >= (pos0 + r + 1) / ratio) return;
    const float* bk = block_keys + (long long)b * head_dim;
    float kv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) kv[j] = lane + 32 * j < head_dim ? bk[lane + 32 * j] : 0.0f;
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + 32 * j;
            v[j] = i < head_dim ? fmaf(qs[h * head_dim + i], kv[j], 0.0f) : 0.0f;
        }
        // red[t] += red[t + s], s = 128, 64, 32 in-lane (slot t = lane + 32 j).
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] += v[j + 4];
        v[0] += v[2];
        v[1] += v[3];
        v[0] += v[1];
        float x = v[0];
        for (int s = 16; s > 0; s >>= 1) {
            const float o = __shfl_down(x, s, 32);
            if (lane < s) x += o;
        }
        total += fmaxf(__shfl(x, 0, 32), 0.0f);
    }
    if (lane == 0) scores[(long long)r * stride + b] = total / sqrtf((float)head_dim);
}

extern "C" __launch_bounds__(QSR_T) __global__ void qsa_select_rows_mask(
    const float* __restrict__ ix_q,        // [rows][n_heads * head_dim]
    const float* __restrict__ block_keys,  // [n_blocks_total][head_dim]
    unsigned int* __restrict__ mask,       // [rows][words]
    int pos0, int ratio, int k_max, int n_heads, int head_dim, int words,
    const float* __restrict__ pre,         // [rows][pre_stride] qsa_score_rows, or null
    int pre_stride,
    int pre_heads,                         // > 0: pre is [rows][pre_heads][pre_stride] raw q.k
    float* __restrict__ gsc                // [rows][pre_stride] score scratch, or null (LDS)
) {
    extern __shared__ float lds_sc[];
    __shared__ float qs[4 * 256];
    __shared__ float red[QSR_T];
    __shared__ int ired[QSR_T];
    __shared__ float s_lo, s_hi, s_band;
    __shared__ int s_above;
    __shared__ unsigned int bits[512];

    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const int nb = (pos0 + r + 1) / ratio;
    unsigned int* m = mask + (long long)r * words;
    float* sc = gsc ? gsc + (long long)r * pre_stride : lds_sc;
    unsigned int* bw = words > 512 ? m : bits;
    const int k = k_max < nb ? k_max : nb;
    for (int w = tid; w < words; w += QSR_T) bw[w] = 0u;
    __syncthreads();
    if (k >= nb) {
        for (int b = tid; b < nb; b += QSR_T) atomicOr(&bw[b >> 5], 1u << (b & 31));
        __syncthreads();
        if (bw == bits) for (int w = tid; w < words; w += QSR_T) m[w] = bits[w];
        return;
    }
    const int qw = n_heads * head_dim;
    for (int i = tid; i < qw; i += QSR_T) qs[i] = ix_q[(long long)r * qw + i];
    __syncthreads();
    const float inv = 1.0f / sqrtf((float)head_dim);
    if (pre && pre_heads > 0) {
        // Per-head dot products from a GEMM: the relu and the head sum are here.
        for (int b = tid; b < nb; b += QSR_T) {
            float total = 0.0f;
            for (int h = 0; h < pre_heads; ++h)
                total += fmaxf(pre[((long long)r * pre_heads + h) * pre_stride + b], 0.0f);
            sc[b] = total * inv;
        }
    } else if (pre) {
        for (int b = tid; b < nb; b += QSR_T) sc[b] = pre[(long long)r * pre_stride + b];
    } else for (int b = tid; b < nb; b += QSR_T) {
        const float* bk = block_keys + (long long)b * head_dim;
        float total = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            float dot = 0.0f;
            for (int i = 0; i < head_dim; ++i) dot = fmaf(qs[h * head_dim + i], bk[i], dot);
            total += fmaxf(dot, 0.0f);
        }
        sc[b] = total * inv;
    }
    __syncthreads();

    // qsa_topk_mask over sc[0..nb), k < nb.
    float lo = INFINITY, hi = -INFINITY;
    for (int i = tid; i < nb; i += QSR_T) { lo = fminf(lo, sc[i]); hi = fmaxf(hi, sc[i]); }
    red[tid] = lo; __syncthreads();
    for (int s = QSR_T / 2; s > 0; s >>= 1) { if (tid < s) red[tid] = fminf(red[tid], red[tid + s]); __syncthreads(); }
    if (tid == 0) s_lo = red[0];
    red[tid] = hi; __syncthreads();
    for (int s = QSR_T / 2; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]); __syncthreads(); }
    if (tid == 0) s_hi = red[0];
    __syncthreads();
    for (int it = 0; it < 64; ++it) {
        const float mid = 0.5f * (s_lo + s_hi);
        if (mid <= s_lo || mid >= s_hi) break;
        int c = 0;
        for (int i = tid; i < nb; i += QSR_T) c += (sc[i] > mid) ? 1 : 0;
        ired[tid] = c; __syncthreads();
        for (int s = QSR_T / 2; s > 0; s >>= 1) { if (tid < s) ired[tid] += ired[tid + s]; __syncthreads(); }
        if (tid == 0) { if (ired[0] > k) s_lo = mid; else s_hi = mid; }
        __syncthreads();
    }
    const float t = s_hi;
    int c = 0;
    for (int i = tid; i < nb; i += QSR_T) {
        if (sc[i] > t) { atomicOr(&bw[i >> 5], 1u << (i & 31)); c += 1; }
    }
    ired[tid] = c; __syncthreads();
    for (int s = QSR_T / 2; s > 0; s >>= 1) { if (tid < s) ired[tid] += ired[tid + s]; __syncthreads(); }
    if (tid == 0) s_above = ired[0];
    __syncthreads();
    if (s_above < k) {
        float band = -INFINITY;
        for (int i = tid; i < nb; i += QSR_T) if (sc[i] <= t) band = fmaxf(band, sc[i]);
        red[tid] = band; __syncthreads();
        for (int s = QSR_T / 2; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]); __syncthreads(); }
        if (tid == 0) s_band = red[0];
        __syncthreads();
        if (tid == 0) {
            int need = k - s_above;
            for (int i = 0; i < nb && need > 0; ++i) {
                if (sc[i] == s_band) { bw[i >> 5] |= 1u << (i & 31); --need; }
            }
        }
    }
    __syncthreads();
    if (bw == bits) for (int w = tid; w < words; w += QSR_T) m[w] = bits[w];
}
