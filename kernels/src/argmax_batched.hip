// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Batched argmax over F32 rows. Grid.x is the batch dim (one block per row);
// each block reduces `n` values via a per-block shared-memory tournament.
//
// Used in the DFlash spec-decode verify path to fold B argmaxes into a
// single launch that lands just B × 4 bytes on the host — avoiding the
// ~15 MB-per-verify D2H of full logits on the 4B Q8 lm_head.
//
// 1024 threads and 16-byte loads: with 256 threads of scalar loads a 248K-vocab
// row took ~340 us (one load in flight per thread, ~24 GB/s); the wide form
// keeps 4x the bytes in flight per load. Ties go to the LOWEST index.
#define AMB_THREADS 1024

static __device__ __forceinline__ void amb_take(float v, int i, float& m, int& mi) {
    if (v > m || (v == m && i < mi)) { m = v; mi = i; }
}

__launch_bounds__(AMB_THREADS)
extern "C" __global__ void argmax_f32_batched(
    const float* __restrict__ data,   // [batch, n] row-major
    int* __restrict__ result,          // [batch]
    int n
) {
    extern __shared__ float s[];
    int* si = (int*)(s + blockDim.x);
    const int batch_idx = blockIdx.x;
    const float* row = data + (size_t)batch_idx * n;

    float lmax = -INFINITY;
    int lidx = 0x7fffffff;
    // 16-byte loads need a 16-byte aligned row: rows of n % 4 == 0 floats.
    const int n4 = ((n & 3) == 0) ? (n >> 2) : 0;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        const float4 v = row4[j];
        const int i = j << 2;
        amb_take(v.x, i, lmax, lidx);
        amb_take(v.y, i + 1, lmax, lidx);
        amb_take(v.z, i + 2, lmax, lidx);
        amb_take(v.w, i + 3, lmax, lidx);
    }
    for (int i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) amb_take(row[i], i, lmax, lidx);
    s[threadIdx.x] = lmax;
    si[threadIdx.x] = lidx;
    __syncthreads();

    for (int sz = blockDim.x / 2; sz > 0; sz >>= 1) {
        if (threadIdx.x < sz) {
            const float v = s[threadIdx.x + sz];
            const int i = si[threadIdx.x + sz];
            if (v > s[threadIdx.x] || (v == s[threadIdx.x] && i < si[threadIdx.x])) {
                s[threadIdx.x] = v;
                si[threadIdx.x] = i;
            }
        }
        __syncthreads();
    }

    // An all-NaN row never takes a value: report index 0, as before.
    if (threadIdx.x == 0) result[batch_idx] = si[0] == 0x7fffffff ? 0 : si[0];
}

// Top-1 softmax probability of one logits row: 1 / sum(exp(x - max)).
// One block of 1024 threads; -inf entries (a two-stage head's non-shortlist)
// contribute nothing. Speculative drafters read it to stop a chain early.
extern "C" __global__ void softmax_top1_prob_f32(
    const float* __restrict__ x, int n, float* __restrict__ out
) {
    __shared__ float red[32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    float m = -INFINITY;
    for (int i = tid; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o));
    if (lane == 0) red[w] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < (int)(blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float s = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) s += __expf(x[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor(s, o);
    if (lane == 0) red[w] = s;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
        out[0] = 1.0f / t;
    }
}
