// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// F16-weight × F32-input GEMV: y[m] = W_f16[m, k] @ x_f32[k].
//
// Use case: full-precision MTP weights. The WMMA F16 path converts
// F32 input to F16 (10-bit) before the matmul — that input precision
// loss makes F16 weights worse than Q8 (which keeps F32 input) in
// some downstream tasks (e.g. DeepSeek V4 MTP per-HC-row math).
//
// This kernel keeps F32 input precision: each thread reads F16
// weights, casts to F32, multiplies by F32 input, and accumulates
// in F32. Same shape contract as gemv_q8_0 / gemv_f32:
//   grid = [M, 1, 1], block = [32, 1, 1]  (1 warp per output row)
//
// Per-row work: K F16 weight loads + K F32 input loads + K FMA.
// Bandwidth: 2K bytes per row from weight, 4K from input, 4 bytes
// out → bandwidth-bound on weight + input streams.
__launch_bounds__(32)
extern "C" __global__ void gemv_f16_xf32(
    const _Float16* __restrict__ W,   // [M, K] F16
    const float*    __restrict__ x,   // [K] F32
    float*          __restrict__ y,   // [M] F32
    int M, int K
) {
    const int tid = threadIdx.x;
    // Grid-strided over rows: a capped grid (e.g. min(M, 8192)) avoids dispatching
    // one workgroup per row at huge M (lm_head, 262k rows) where the command
    // processor dominates. Backward-compatible: grid=[M] ⇒ one row per block.
    for (int row = blockIdx.x; row < M; row += gridDim.x) {
        const _Float16* w_row = W + (size_t)row * K;
        float sum = 0.0f;
        // Each warp lane strides by 32 across the K dim.
        for (int i = tid; i < K; i += 32) {
            sum += (float)w_row[i] * x[i];
        }
        // Wave-shuffle reduction (wave32).
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down(sum, offset);
        }
        if (tid == 0) y[row] = sum;
    }
}

// Short-M, long-K variant: one 256-thread workgroup per row. gemv_f16_xf32
// gives a row 32 lanes, so a [4 x 10240] weight (qwen4_exp's gated-residual
// block_inject, 96 calls per token) is 320 serial steps per lane, ~30 us.
// grid.y = input row (x [B][K], y [B][M]): a verify's rows in one launch, where
// a launch per row was ~500 launches per Flash-Next 5-row step.
__launch_bounds__(256)
extern "C" __global__ void gemv_f16_xf32_wide(
    const _Float16* __restrict__ W,   // [M, K] F16
    const float*    __restrict__ x,   // [B, K] F32
    float*          __restrict__ y,   // [B, M] F32
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    x += (size_t)blockIdx.y * K;
    y += (size_t)blockIdx.y * M;
    const int tid = threadIdx.x;
    const _Float16* w_row = W + (size_t)row * K;
    float sum = 0.0f;
    if ((K & 7) == 0) {
        // 8 halves (16 bytes) per lane per step.
        for (int i = tid * 8; i < K; i += 2048) {
            const uint4 w8 = *(const uint4*)(w_row + i);
            const float4 xa = *(const float4*)(x + i);
            const float4 xb = *(const float4*)(x + i + 4);
            const _Float16* h = (const _Float16*)&w8;
            sum += (float)h[0] * xa.x + (float)h[1] * xa.y + (float)h[2] * xa.z + (float)h[3] * xa.w
                 + (float)h[4] * xb.x + (float)h[5] * xb.y + (float)h[6] * xb.z + (float)h[7] * xb.w;
        }
    } else {
        for (int i = tid; i < K; i += 256) sum += (float)w_row[i] * x[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset);
    __shared__ float part[8];
    if ((tid & 31) == 0) part[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += part[w];
        y[row] = t;
    }
}
