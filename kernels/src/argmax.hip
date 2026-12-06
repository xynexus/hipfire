// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>
extern "C" __global__ void argmax_f32(
    const float* __restrict__ data, int* __restrict__ result, int n
) {
    extern __shared__ float s[];
    int* si = (int*)(s + blockDim.x);
    float lmax = -1e30f; int lidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (data[i] > lmax) { lmax = data[i]; lidx = i; }
    }
    s[threadIdx.x] = lmax; si[threadIdx.x] = lidx;
    __syncthreads();
    for (int sz = blockDim.x/2; sz > 0; sz >>= 1) {
        if (threadIdx.x < sz && s[threadIdx.x + sz] > s[threadIdx.x]) {
            s[threadIdx.x] = s[threadIdx.x + sz]; si[threadIdx.x] = si[threadIdx.x + sz];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) result[0] = si[0];
}

// One argmax per pointer, all in one launch: block b reduces `ptrs[b]`. Same
// block size, loop and reduction as `argmax_f32`, so each result — ties
// included — is exactly what `argmax_f32` returns for that tensor. A batched
// decode step used to call `argmax_f32` once per session: one 256-thread block
// over the 248K-entry vocab plus a blocking readback, 64 times a step at 64
// sessions (~0.35 ms each, 5.6% of the step).
extern "C" __global__ void argmax_f32_ptrs(
    const unsigned long long* __restrict__ ptrs, int* __restrict__ result, int n
) {
    const float* __restrict__ data = (const float*)ptrs[blockIdx.x];
    extern __shared__ float s[];
    int* si = (int*)(s + blockDim.x);
    float lmax = -1e30f; int lidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (data[i] > lmax) { lmax = data[i]; lidx = i; }
    }
    s[threadIdx.x] = lmax; si[threadIdx.x] = lidx;
    __syncthreads();
    for (int sz = blockDim.x/2; sz > 0; sz >>= 1) {
        if (threadIdx.x < sz && s[threadIdx.x + sz] > s[threadIdx.x]) {
            s[threadIdx.x] = s[threadIdx.x + sz]; si[threadIdx.x] = si[threadIdx.x + sz];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) result[blockIdx.x] = si[0];
}

// Whole-device argmax in one launch: each block reduces a strided share to a
// partial, and the last block to finish (atomic ticket) reduces the partials
// and re-arms the ticket. Ties go to the LOWEST index; values not above -1e30
// (and NaN) never win, so an all -inf row returns 0 like `argmax_f32`. One
// 1024-thread block over a 248K vocab read 1 MB from one CU (60-140 us).
//
// With `out_prob`, the partial also carries an online softmax sum (relative to
// the partial's max) and out_prob[0] = 1 / sum exp(x - max): the top-1
// probability, as `softmax_top1_prob_f32` computes it, in the same pass.
#define ARGMAX_GRID_BLOCKS 64
struct AmPart { float m, s; int i; };
__device__ __forceinline__ AmPart am_merge(AmPart a, AmPart b) {
    const float M = fmaxf(a.m, b.m);
    const float sa = a.m == -INFINITY ? 0.0f : a.s * __expf(a.m - M);
    const float sb = b.m == -INFINITY ? 0.0f : b.s * __expf(b.m - M);
    const int i = (b.m > a.m || (b.m == a.m && b.i < a.i)) ? b.i : a.i;
    return {M, sa + sb, i};
}
__device__ __forceinline__ AmPart am_shfl(AmPart p, int o) {
    return {__shfl_xor(p.m, o), __shfl_xor(p.s, o), __shfl_xor(p.i, o)};
}
extern "C" __global__ __launch_bounds__(256) void argmax_f32_grid(
    const float* __restrict__ data, int* __restrict__ result, int n,
    float* __restrict__ out_prob,
    float* __restrict__ part_m, float* __restrict__ part_s, int* __restrict__ part_i,
    unsigned int* __restrict__ ticket
) {
    __shared__ AmPart sp[8];
    __shared__ bool last;
    AmPart p = {-INFINITY, 0.0f, 0x7fffffff};
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float x = data[i];
        if (x > p.m) {   // ascending i: the first max is kept
            p.s = p.s * __expf(p.m - x) + 1.0f;
            p.m = x;
            p.i = i;
        } else if (x != -INFINITY) {
            p.s += __expf(x - p.m);
        }
    }
    for (int o = 16; o > 0; o >>= 1) p = am_merge(p, am_shfl(p, o));
    if ((threadIdx.x & 31) == 0) sp[threadIdx.x >> 5] = p;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k) p = am_merge(p, sp[k]);
        part_m[blockIdx.x] = p.m; part_s[blockIdx.x] = p.s; part_i[blockIdx.x] = p.i;
        __threadfence();
        last = atomicAdd(ticket, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 32) {
        p = {-INFINITY, 0.0f, 0x7fffffff};
        for (int b = threadIdx.x; b < (int)gridDim.x; b += 32)
            p = am_merge(p, {((volatile float*)part_m)[b], ((volatile float*)part_s)[b],
                             ((volatile int*)part_i)[b]});
        for (int o = 16; o > 0; o >>= 1) p = am_merge(p, am_shfl(p, o));
        if (threadIdx.x == 0) {
            result[0] = p.m > -1e30f ? p.i : 0;
            if (out_prob) out_prob[0] = 1.0f / p.s;
            *ticket = 0u;
        }
    }
}
