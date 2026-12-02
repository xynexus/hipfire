// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Prefill bf16 route for compact-resident Opus (qt 36) weights: expand the
// weight to dense bf16 once per pass so a library bf16 GEMM (hipBLASLt) can run
// the projection. The outlier overlay is folded in here, so the GEMM needs no
// correction pass.
//
// Resident split layout (same as gemv_oq_compact_gather_f32):
//   nibbles: [M][ng][128] bytes, byte b of a group = elements 2b (lo), 2b+1 (hi)
//   side   : at M*ng*128, [M][ng][side_stride], side_stride = block_stride-128:
//            f16 scale, then n_ov x (u8 idx, i8 val). The loader zeroed the bulk
//            nibble under each entry, so weight = scale * (q4 + sum of vals).
// Output: W_bf16 [M][K] row-major (K = ng*256), round-to-nearest-even.
//
// One wave32 per (row, group), 8 groups per 256-thread block: a lane reads 4
// nibble bytes (8 weights) and writes one 16-byte bf16 run.

#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t oqd_bf16(float f) {
    uint32_t b = __float_as_uint(f);
    return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

__launch_bounds__(256) extern "C" __global__ void oq_compact_dequant_bf16(
    const uint8_t* __restrict__ W,
    unsigned short* __restrict__ out,
    int M, int K, int block_stride
) {
    __shared__ float vals[8][256];
    const int ng   = K / 256;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long blk = (long long)blockIdx.x * 8 + wave;   // row * ng + g
    const bool live = blk < (long long)M * ng;   // no early return: barriers
    const int side_stride = block_stride - 128;
    const int n_ov = (block_stride - 130) >> 1;
    const uint8_t* sb = W + (long long)M * ng * 128LL + (live ? blk : 0) * side_stride;
    float* v = vals[wave];

    uint32_t w = 0;
    if (live) __builtin_memcpy(&w, W + blk * 128 + lane * 4, 4);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[lane * 8 + 2 * j]     = (float)((int)(w << (28 - 8 * j)) >> 28);
        v[lane * 8 + 2 * j + 1] = (float)((int)(w << (24 - 8 * j)) >> 28);
    }
    __syncthreads();
    if (live)
        for (int e = lane; e < n_ov; e += 32)
            atomicAdd(&v[sb[2 + 2 * e]], (float)(int8_t)sb[3 + 2 * e]);
    __syncthreads();
    if (!live) return;
    const float sw = (float)(*(const _Float16*)sb);
    uint4 o;
    o.x = oqd_bf16(v[lane * 8 + 0] * sw) | (oqd_bf16(v[lane * 8 + 1] * sw) << 16);
    o.y = oqd_bf16(v[lane * 8 + 2] * sw) | (oqd_bf16(v[lane * 8 + 3] * sw) << 16);
    o.z = oqd_bf16(v[lane * 8 + 4] * sw) | (oqd_bf16(v[lane * 8 + 5] * sw) << 16);
    o.w = oqd_bf16(v[lane * 8 + 6] * sw) | (oqd_bf16(v[lane * 8 + 7] * sw) << 16);
    *(uint4*)(out + blk * 256 + lane * 8) = o;
}

// y[i] (+)= bf16 x[i] -> f32. The GEMM writes bf16 (the only output type
// hipBLASLt has tuned gfx1151 kernels for); callers want f32.
extern "C" __global__ void bf16_to_f32_store(
    const unsigned short* __restrict__ x,
    float* __restrict__ y,
    long long n,
    int accumulate
) {
    long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = __uint_as_float((uint32_t)x[i] << 16);
    y[i] = accumulate ? y[i] + v : v;
}
