// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Per-row symmetric Q2 GEMV (coarse lm_head scorer): y[m] = scale[m] * sum_k q2[m,k]*x[k].
// Weight layout: `w2` = [M, K/4] bytes, 4 signed 2-bit (twos-complement: 00→0, 01→1,
// 10→-2, 11→-1) per byte — dim 4i+j in bits [2j, 2j+1]. `scale` = [M] f32. This is the
// most aggressive coarse quant, viable only with row-wise L2 normalisation (the norm is
// separated + exact; the 2-bit direction is 3σ-clipped). gfx1103 wave32, F32 accumulate.
//
// Vectorized: each lane consumes a uint32 (16 2-bit values) per load, so the unpack ALU
// stops throttling the weight stream (byte-at-a-time sat ~110 GB/s; see gemv_q4sym_f32).
// Row stride 4-byte aligned (K/4 % 4 == 0 for K a multiple of 16). grid=[M], wave32.
//
// L = true: the Lloyd grid (`gemv_q2l_*`): code n -> level 2n-3 in {-3,-1,1,3},
// the symmetric 4-level quantizer of a Gaussian (+-0.5, +-1.5 steps; the builder
// folds the half step into the row scale). The shared two-stage lm_head tier
// uses it; zaya's own tier keeps the twos-complement codes.
template <bool L>
__device__ __forceinline__ int zq2_dec(int n) { return L ? 2 * n - 3 : (n << 30) >> 30; }

template <bool L>
__device__ __forceinline__ void gemv_q2_body(
    const unsigned char* __restrict__ w2,
    const float* __restrict__ scale,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K
) {
    const int lane = threadIdx.x; // wave32
    const int n32 = K / 16;       // uint32 words per row (16 2-bit values each)
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const unsigned int* __restrict__ w32 =
            reinterpret_cast<const unsigned int*>(w2 + (size_t)row * (K / 4));
        float sum = 0.0f;
        for (int i = lane; i < n32; i += 32) {
            const unsigned int p = w32[i];
            const float* __restrict__ xr = x + (size_t)16 * i;
#pragma unroll
            for (int j = 0; j < 16; j++) {
                sum += (float)zq2_dec<L>((int)((p >> (2 * j)) & 0x3)) * xr[j];
            }
        }
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
        if (lane == 0) y[row] = scale[row] * sum;
    }
}

__launch_bounds__(32, 16) extern "C" __global__ void gemv_q2sym_f32(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    gemv_q2_body<false>(w2, scale, x, y, M, K);
}
__launch_bounds__(32, 16) extern "C" __global__ void gemv_q2l_f32(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    gemv_q2_body<true>(w2, scale, x, y, M, K);
}

// x-stationary variant for K == 32 * 16 * XW (K = 2560 => XW = 5): lane l owns
// words l, l+32, .. of every row and keeps those words' 16 x values each in
// registers for all the rows it visits, so a weight word costs one coalesced
// load and no x traffic. gemv_q2sym_f32 re-read 64 bytes of x per 4-byte word
// and was cache-bound (no faster than the 4-bit scorer at half the bytes).
// 4 rows in flight per wave; grid-strides over row quads. block 256 (8 waves).
template <int XW, bool L>
__device__ __forceinline__ void gemv_q2sym_xs_body(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M
) {
    constexpr int K = 32 * 16 * XW, N32 = K / 16;
    const int lane = threadIdx.x & 31;
    float xv[XW][16];
#pragma unroll
    for (int t = 0; t < XW; ++t)
#pragma unroll
        for (int j = 0; j < 16; ++j) xv[t][j] = x[16 * (lane + 32 * t) + j];
    const int wave = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int waves = gridDim.x * (blockDim.x >> 5);
    for (int r0 = wave * 4; r0 < M; r0 += waves * 4) {
        unsigned int p[4][XW];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int* w32 = reinterpret_cast<const unsigned int*>(
                w2 + (size_t)min(r0 + i, M - 1) * (K / 4));
#pragma unroll
            for (int t = 0; t < XW; ++t) p[i][t] = w32[lane + 32 * t];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int t = 0; t < XW; ++t)
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    sum += (float)zq2_dec<L>((int)((p[i][t] >> (2 * j)) & 0x3)) * xv[t][j];
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
            if (lane == 0 && r0 + i < M) y[r0 + i] = scale[r0 + i] * sum;
        }
    }
    (void)N32;
}

extern "C" __global__ __launch_bounds__(256) void gemv_q2sym_f32_xs5(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K
) {
    (void)K;
    gemv_q2sym_xs_body<5, false>(w2, scale, x, y, M);
}
extern "C" __global__ __launch_bounds__(256) void gemv_q2l_f32_xs5(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K
) {
    (void)K;
    gemv_q2sym_xs_body<5, true>(w2, scale, x, y, M);
}
// K = 2048 (Qwen4-35B-A3B).
extern "C" __global__ __launch_bounds__(256) void gemv_q2l_f32_xs4(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K
) {
    (void)K;
    gemv_q2sym_xs_body<4, true>(w2, scale, x, y, M);
}

// R rows of x (K = 2560) against the same 2-bit rows: x staged once in LDS (4
// floats of padding per 16 so a lane's 16-float slice reads conflict-free),
// each weight word decoded once and applied to every row. y is [R][M]. The
// verify of a speculative chain scores every row's coarse logits for one read
// of the 2-bit tier instead of one per row.
#define Q2R_XP(i) ((i) + (((i) >> 4) << 2))
template <int XW, int R>
__device__ __forceinline__ void gemv_q2sym_rows_body(
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M
) {
    constexpr int K = 32 * 16 * XW, KP = K + K / 4;
    __shared__ float xs[R * KP];
    for (int i = threadIdx.x * 4; i < R * K; i += blockDim.x * 4) {
        const int r = i / K, c = i - r * K;
        *(float4*)(xs + r * KP + Q2R_XP(c)) = *(const float4*)(x + i);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int waves = gridDim.x * (blockDim.x >> 5);
    for (int r0 = wave * 4; r0 < M; r0 += waves * 4) {
        unsigned int p[4][XW];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned int* w32 = reinterpret_cast<const unsigned int*>(
                w2 + (size_t)min(r0 + i, M - 1) * (K / 4));
#pragma unroll
            for (int t = 0; t < XW; ++t) p[i][t] = w32[lane + 32 * t];
        }
        float sum[4][R];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < R; ++r) sum[i][r] = 0.0f;
        // Rolled over the x slices (unrolled, the compiler hoists every slice's
        // LDS reads and spills); the weight words rotate so p[i][0] is always
        // the current slice's.
#pragma unroll 1
        for (int t = 0; t < XW; ++t) {
            float xv[R][16];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float* xr = xs + r * KP + Q2R_XP(16 * (lane + 32 * t));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 v = *(const float4*)(xr + 4 * q);
                    xv[r][4 * q] = v.x; xv[r][4 * q + 1] = v.y;
                    xv[r][4 * q + 2] = v.z; xv[r][4 * q + 3] = v.w;
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float wq = (float)zq2_dec<true>((int)((p[i][0] >> (2 * j)) & 0x3));
#pragma unroll
                    for (int r = 0; r < R; ++r) sum[i][r] += wq * xv[r][j];
                }
#pragma unroll
                for (int u = 0; u + 1 < XW; ++u) p[i][u] = p[i][u + 1];
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = sum[i][r];
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off);
                if (lane == 0 && r0 + i < M) y[(size_t)r * M + r0 + i] = scale[r0 + i] * s;
            }
    }
}

#define Q2SYM_ROWS(XW, R)                                                             \
extern "C" __global__ __launch_bounds__(1024) void gemv_q2l_f32_rows##XW##_##R(     \
    const unsigned char* __restrict__ w2, const float* __restrict__ scale,            \
    const float* __restrict__ x, float* __restrict__ y, int M) {                      \
    gemv_q2sym_rows_body<XW, R>(w2, scale, x, y, M);                                  \
}
Q2SYM_ROWS(5, 2)
Q2SYM_ROWS(5, 3)
Q2SYM_ROWS(5, 4)
Q2SYM_ROWS(4, 2)
Q2SYM_ROWS(4, 3)
Q2SYM_ROWS(4, 4)

// 1-bit (sign) coarse lm_head tier, K = 512 XW: y[m] = scale[m] * sum_k s[m,k] x[k]
// with s = +1 where the code bit is set, -1 where clear (x already in the tier's
// signed-FWHT-128 basis). x-stationary like gemv_q2l_f32_xs5: lane l keeps the
// 16 XW x values of dims 16*(l+32t)+j (t < XW, j < 16) in registers. The codes
// are packed for that mapping, 4 rows at a time: row group g, lane l owns 2 XW
// contiguous words holding bit i*16XW + t*16 + j = row 4g+i, dim 16*(l+32t)+j,
// so a wave's 4-row step is one contiguous read. M is
// padded to a multiple of 4 by the builder. Half the bytes of the 2-bit tier;
// only a draft head, which needs its argmax inside a rescored shortlist, uses it.
template <int XW>
__device__ __forceinline__ void gemv_q1_body(
    const unsigned int* __restrict__ w1, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M
) {
    constexpr int NW = 2 * XW;  // words a lane owns per 4-row group
    const int lane = threadIdx.x & 31;
    float xv[XW][16];
#pragma unroll
    for (int t = 0; t < XW; ++t)
#pragma unroll
        for (int j = 0; j < 16; ++j) xv[t][j] = x[16 * (lane + 32 * t) + j];
    const int wave = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int waves = gridDim.x * (blockDim.x >> 5);
    const int groups = (M + 3) >> 2;
    for (int g = wave; g < groups; g += waves) {
        const uint2* p = reinterpret_cast<const uint2*>(w1 + ((size_t)g * 32 + lane) * NW);
        unsigned int wd[NW];
#pragma unroll
        for (int q = 0; q < XW; ++q) {
            const uint2 v = p[q];
            wd[2 * q] = v.x;
            wd[2 * q + 1] = v.y;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sum = 0.0f;
#pragma unroll
            for (int t = 0; t < XW; ++t)
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int b = i * 16 * XW + t * 16 + j;
                    const float v = xv[t][j];
                    sum += ((wd[b >> 5] >> (b & 31)) & 1u) ? v : -v;
                }
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off);
            const int r = 4 * g + i;
            if (lane == 0 && r < M) y[r] = scale[r] * sum;
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void gemv_q1_f32_xs5(
    const unsigned int* __restrict__ w1, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K
) {
    (void)K;
    gemv_q1_body<5>(w1, scale, x, y, M);
}
// K = 2048 (Qwen4-35B-A3B): lane l, 64 x values, 8 words a 4-row group.
extern "C" __global__ __launch_bounds__(256) void gemv_q1_f32_xs4(
    const unsigned int* __restrict__ w1, const float* __restrict__ scale,
    const float* __restrict__ x, float* __restrict__ y, int M, int K
) {
    (void)K;
    gemv_q1_body<4>(w1, scale, x, y, M);
}
