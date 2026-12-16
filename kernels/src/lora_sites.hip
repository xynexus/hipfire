// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//
// Weight-site LoRA apply over n rows:  Y[row] += scale * B (A X[row]).
//   A [r, d_in]  bf16 row-major (LoRA down)
//   B [d_out, r] bf16 row-major (LoRA up)
// Two launches: lora_down_bf16 (T = X Aᵀ, [n, r]) then lora_up_add_bf16.
// For an output-side edit X is Y itself: T is complete before Y is touched.
// Plain shared-memory tree reduction: correct on wave32 and wave64 alike.

#include <hip/hip_runtime.h>

static __device__ __forceinline__ float bf16f(unsigned short u) {
    return __uint_as_float(((unsigned int)u) << 16);
}

// grid (r, n), block 256
extern "C" __global__ void lora_down_bf16(
    const unsigned short* __restrict__ A,
    const float* __restrict__ X,
    float* __restrict__ T,
    int r, int d_in, int x_stride
) {
    __shared__ float red[256];
    const int j = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    const unsigned short* a = A + (size_t)j * d_in;
    const float* x = X + (size_t)row * x_stride;
    float acc = 0.0f;
    for (int i = tid; i < d_in; i += 256) acc += bf16f(a[i]) * x[i];
    red[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) T[(size_t)row * r + j] = red[0];
}

// grid (ceil(d_out / 256), n), block 256
extern "C" __global__ void lora_up_add_bf16(
    const unsigned short* __restrict__ B,
    const float* __restrict__ T,
    float* __restrict__ Y,
    int d_out, int r, int y_stride, float scale
) {
    const int o = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if (o >= d_out) return;
    const unsigned short* b = B + (size_t)o * r;
    const float* t = T + (size_t)row * r;
    float s = 0.0f;
    for (int j = 0; j < r; ++j) s += bf16f(b[j]) * t[j];
    Y[(size_t)row * y_stride + o] += scale * s;
}

// One launch for small ranks (r <= 8) with X distinct from Y: every block
// recomputes T = A x[row] (r dot products of d_in; A is a few KB at these
// ranks, cache-resident across blocks), then adds its slice of B T.
// grid (ceil(d_out / 256), n), block 256
extern "C" __global__ void lora_fused_bf16(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int r, int d_in, int d_out, int x_stride, int y_stride, float scale
) {
    __shared__ float red[256];
    __shared__ float t[8];
    const int tid = threadIdx.x, row = blockIdx.y;
    const float* x = X + (size_t)row * x_stride;
    for (int j = 0; j < r; ++j) {
        const unsigned short* a = A + (size_t)j * d_in;
        float acc = 0.0f;
        for (int i = tid; i < d_in; i += 256) acc += bf16f(a[i]) * x[i];
        red[tid] = acc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        if (tid == 0) t[j] = red[0];
        __syncthreads();
    }
    const int o = blockIdx.x * 256 + tid;
    if (o >= d_out) return;
    const unsigned short* b = B + (size_t)o * r;
    float s = 0.0f;
    for (int j = 0; j < r; ++j) s += bf16f(b[j]) * t[j];
    Y[(size_t)row * y_stride + o] += scale * s;
}
