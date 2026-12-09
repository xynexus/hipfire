// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

#define BLOCK 256

// Per-head RMSNorm with a weight SHARED across heads.
//
// Distinct from `hc_grouped_rmsnorm`, whose weight is full-width `[n_groups,
// group]`. The q/k norms here carry one `[head_dim]` vector reused by every head,
// so indexing it per-group would read past the end of the tensor.
//
// Same `1 + w` convention as the rest of this family's `Qwen4ExpTextRMSNorm`.
__launch_bounds__(BLOCK)
extern "C" __global__ void rms_norm_heads_shared_w(
    const float* __restrict__ x,       // [n_heads, head_dim]
    const float* __restrict__ weight,  // [head_dim], shared
    float*       __restrict__ out,     // [n_heads, head_dim]
    int   head_dim,
    int   n_heads,
    float eps
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const long long base = (long long)h * head_dim;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += BLOCK) {
        const float v = x[base + i];
        acc = fmaf(v, v, acc);
    }
    __shared__ float red[BLOCK];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / (float)head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += BLOCK) {
        out[base + i] = x[base + i] * scale * (1.0f + weight[i]);
    }
}

// Split the doubled `q_proj` output into the query and its output gate.
//
// The layout is PER HEAD — `[query(head_dim) | gate(head_dim)]` repeated for each
// head — not two contiguous blocks of `n_heads * head_dim`. Reading it the other
// way is shape-compatible and silently mixes head 0's gate into head 1's query.
extern "C" __global__ void qsa_split_query_gate(
    const float* __restrict__ qg,     // [n_heads, 2 * head_dim]
    float*       __restrict__ query,  // [n_heads, head_dim]
    float*       __restrict__ gate,   // [n_heads, head_dim]
    int n_heads,
    int head_dim
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    const int total = n_heads * head_dim;
    if (i >= total) return;
    const int h = i / head_dim;
    const int d = i - h * head_dim;
    // grid.y = row of a batch.
    const long long r = blockIdx.y;
    const long long src = r * 2 * total + (long long)h * 2 * head_dim + d;
    query[r * total + i] = qg[src];
    gate[r * total + i] = qg[src + head_dim];
}

// `out = ctx * sigmoid(gate)` — the attention output gate, applied before o_proj.
extern "C" __global__ void qsa_apply_output_gate(
    const float* __restrict__ ctx,
    const float* __restrict__ gate,
    float*       __restrict__ out,
    int n
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    out[i] = ctx[i] / (1.0f + __expf(-gate[i]));
}

// Write one token's K (or V) into a slot-major cache at `pos`.
//
// The cache is `[n_kv, max_seq, head_dim]`, so a token's heads are NOT contiguous
// — they are `max_seq * head_dim` apart. A flat copy would write head 0's data
// across the first heads' slots and silently corrupt the cache.
extern "C" __global__ void qsa_cache_write(
    const float* __restrict__ src,    // [n_kv, head_dim]
    float*       __restrict__ cache,  // [n_kv, max_seq, head_dim]
    int pos,
    int n_kv,
    int head_dim,
    int max_seq
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n_kv * head_dim) return;
    const int kv = i / head_dim;
    const int d = i - kv * head_dim;
    cache[((long long)kv * max_seq + pos) * head_dim + d] = src[i];
}

// f16-storage twin of `qsa_cache_write` (the indexer's raw keys). Narrowing is
// on store only; every reader accumulates in f32.
extern "C" __global__ void qsa_cache_write_f16(
    const float* __restrict__ src,    // [n_kv, head_dim]
    _Float16*    __restrict__ cache,  // [n_kv, max_seq, head_dim]
    int pos,
    int n_kv,
    int head_dim,
    int max_seq
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n_kv * head_dim) return;
    const int kv = i / head_dim;
    const int d = i - kv * head_dim;
    cache[((long long)kv * max_seq + pos) * head_dim + d] = (_Float16)src[i];
}

// Row-batched rms_norm_heads_shared_w over strided rows: row r (grid.y) reads
// n_heads heads at x + r * x_stride and writes out + r * out_stride. Same
// arithmetic per head, one launch instead of one per row.
extern "C" __global__ void rms_norm_heads_shared_w_rows(
    const float* __restrict__ x, int x_stride,
    const float* __restrict__ weight,
    float*       __restrict__ out, int out_stride,
    int   head_dim,
    int   n_heads,
    float eps
) {
    const int h = blockIdx.x;
    if (h >= n_heads) return;
    const long long xb = (long long)blockIdx.y * x_stride + (long long)h * head_dim;
    const long long ob = (long long)blockIdx.y * out_stride + (long long)h * head_dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += BLOCK) {
        const float v = x[xb + i];
        acc = fmaf(v, v, acc);
    }
    __shared__ float red[BLOCK];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / (float)head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += BLOCK) {
        out[ob + i] = x[xb + i] * scale * (1.0f + weight[i]);
    }
}

// Row-batched `qsa_cache_write` / `_f16`: row r (grid.y) of `src`, `src_stride`
// floats apart, lands at position pos0 + r. Batched prefill wrote these one
// launch per token row.
extern "C" __global__ void qsa_cache_write_rows(
    const float* __restrict__ src, int src_stride,
    float*       __restrict__ cache,
    int pos0, int n_kv, int head_dim, int max_seq
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n_kv * head_dim) return;
    const int r = blockIdx.y;
    const int kv = i / head_dim;
    const int d = i - kv * head_dim;
    cache[((long long)kv * max_seq + pos0 + r) * head_dim + d] = src[(long long)r * src_stride + i];
}

extern "C" __global__ void qsa_cache_write_rows_f16(
    const float* __restrict__ src, int src_stride,
    _Float16*    __restrict__ cache,
    int pos0, int n_kv, int head_dim, int max_seq
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n_kv * head_dim) return;
    const int r = blockIdx.y;
    const int kv = i / head_dim;
    const int d = i - kv * head_dim;
    cache[((long long)kv * max_seq + pos0 + r) * head_dim + d] =
        (_Float16)src[(long long)r * src_stride + i];
}

// Accumulate one expert's contribution into the MoE output.
//
// `accumulate == 0` OVERWRITES, so the first routed expert seeds the buffer and no
// separate zero-fill pass is needed. Every later slot adds.
extern "C" __global__ void moe_accum_scaled(
    float*       __restrict__ acc,
    const float* __restrict__ src,
    const float* __restrict__ weights,  // [k] routing weights, on device
    int slot,
    int n,
    int accumulate
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    const float v = weights[slot] * src[i];
    acc[i] = accumulate ? (acc[i] + v) : v;
}

// `out = a * sigmoid(g)` where `g` is a single scalar read from device memory —
// the always-on shared expert's gate.
extern "C" __global__ void moe_shared_gate(
    const float* __restrict__ a,
    const float* __restrict__ g,   // [1]
    float*       __restrict__ out,
    int n
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    // grid.y = row: row r scales a[r] by sigmoid(g[r]).
    const long long r = blockIdx.y;
    out[r * n + i] = a[r * n + i] / (1.0f + __expf(-g[r]));
}

// moe_shared_gate over a bf16 `a` (the down projection's product, unwidened).
extern "C" __global__ void moe_shared_gate_b16(
    const unsigned short* __restrict__ a,
    const float* __restrict__ g,   // [rows]
    float*       __restrict__ out,
    int n
) {
    const int i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    const long long r = blockIdx.y;
    out[r * n + i] = __uint_as_float((unsigned int)a[r * n + i] << 16) / (1.0f + __expf(-g[r]));
}

// One row's query path in one pass, where it was a widening of the q_proj row,
// qsa_split_query_gate, rms_norm_heads_shared_w, the RoPE pass and mq_rotate_x
// (five passes over [rows, n_heads * 256] f32): the query half of each head is
// read as the bf16 the GEMM wrote, RMS-normed, rotated by partial half-split
// RoPE and, when `rot`, taken to the FWHT-256 frame the cached keys are in.
// Same expressions as those kernels; the reductions run in another order.
// A wave per head, 8 dims a lane. head_dim 256; n_rot a multiple of 16, at
// most 256 (basis == n_rot). Block 32 * n_heads (128..1024), grid = rows.
__launch_bounds__(1024)
extern "C" __global__ void qsa_query_prep(
    const unsigned short* __restrict__ qg,   // [rows, n_heads, 512] bf16: query | gate
    const float* __restrict__ weight,        // [256] norm weight
    const int*   __restrict__ positions,     // [rows]
    const float* __restrict__ signs1,        // [256] (rot)
    const float* __restrict__ signs2,        // [256] (rot)
    float*       __restrict__ out,           // [rows, n_heads, 256]
    int n_heads, int n_rot, float freq_base, float eps, int rot
) {
    __shared__ float cs[256];  // cos [128] | sin [128]
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int h = tid >> 5;
    const int d0 = lane * 8;
    const long long r = blockIdx.x;
    const int half = n_rot / 2;
    if (tid < half) {
        const float freq = 1.0f / powf(freq_base, (float)(2 * tid) / (float)n_rot);
        const float angle = (float)positions[r] * freq;
        cs[tid] = cosf(angle);
        cs[128 + tid] = sinf(angle);
    }
    __syncthreads();

    const uint4 hb = *(const uint4*)(qg + (r * n_heads + h) * 512 + d0);
    const unsigned int hw[4] = {hb.x, hb.y, hb.z, hb.w};
    float v[8];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = __uint_as_float(((hw[i >> 1] >> (16 * (i & 1))) & 0xffffu) << 16);
        acc = fmaf(v[i], v[i], acc);
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o);
    const float scale = rsqrtf(acc / 256.0f + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * scale * (1.0f + weight[d0 + i]);

    // RoPE pairs (i, i + half), i < half: `half / 8` lanes apart.
    const bool lo = d0 < half;
    const bool hi = !lo && d0 < 2 * half;
    const int src = lo ? lane + (half >> 3) : (hi ? lane - (half >> 3) : lane);
    float p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = __shfl(v[i], src);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = ((lo ? d0 : d0 - half) + i) & 127;
        const float c = cs[idx];
        const float s = cs[128 + idx];
        if (lo) v[i] = v[i] * c - p[i] * s;
        else if (hi) v[i] = p[i] * s + v[i] * c;
    }

    if (rot) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= signs1[d0 + i];
        float t;
        #pragma unroll
        for (int st = 1; st < 8; st <<= 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & st) == 0) { t = v[i]; v[i] = v[i] + v[i + st]; v[i + st] = t - v[i + st]; }
            }
        }
        #define QQP_BFLY(x, pat, str) do { \
            float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
            if (lane & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
        } while (0)
        #pragma unroll
        for (int i = 0; i < 8; ++i) QQP_BFLY(v[i], 0x041F, 1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) QQP_BFLY(v[i], 0x081F, 2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) QQP_BFLY(v[i], 0x101F, 4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) QQP_BFLY(v[i], 0x201F, 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) QQP_BFLY(v[i], 0x401F, 16);
        #undef QQP_BFLY
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = v[i] * 0.0625f * signs2[d0 + i];
    }
    float* o = out + (r * n_heads + h) * 256 + d0;
    *(float4*)o = make_float4(v[0], v[1], v[2], v[3]);
    *(float4*)(o + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// qsa_apply_output_gate with the gate read where the bf16 q_proj row has it
// (each head's second half): no split pass. Grid ceil(n / BLOCK).
__launch_bounds__(BLOCK)
extern "C" __global__ void qsa_apply_output_gate_qg(
    const float* __restrict__ ctx,           // [n] = rows * n_heads * head_dim
    const unsigned short* __restrict__ qg,   // [rows * n_heads, 2 * head_dim] bf16
    float*       __restrict__ out,
    int head_dim,
    long long n
) {
    const long long i = (long long)blockIdx.x * BLOCK + threadIdx.x;
    if (i >= n) return;
    const long long hh = i / head_dim;
    const int d = (int)(i - hh * head_dim);
    const float g = __uint_as_float((unsigned int)qg[hh * 2 * head_dim + head_dim + d] << 16);
    out[i] = ctx[i] / (1.0f + __expf(-g));
}
