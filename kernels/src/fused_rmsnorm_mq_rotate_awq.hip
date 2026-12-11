// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Fused RMSNorm + AWQ per-channel divide + FWHT rotation for MQ4-AWQ inputs.
// Variant of fused_rmsnorm_mq_rotate.hip with an additional `awq_scale`
// argument: after the RMSNorm step computes `x_norm[i] = x[i] * γ[i] * rms`,
// divide elementwise by `awq_scale[i]` BEFORE the FWHT rotation. Completes
// the AWQ math `(W·s) · (x/s) = W·x` where W·s is baked at quantize time
// (see hipfire-quantize's `awq_pre_scale_weights`).
//
// Phase A Stage A — see docs/plans/awq_hipfire.md §6 for the integration
// pattern and the rationale for putting the divide here (before the FWHT)
// rather than in the GEMM kernel.
//
// Backward compatibility: this kernel is dispatched ONLY when the upcoming
// linear layer carries an `awq_scale` GpuTensor (loaded from a sidecar
// `<weight>.awq_scale.weight` tensor in the .hfq file). Otherwise the
// standard fused_rmsnorm_mq_rotate kernel runs. Both produce identical
// output on .hfq files that don't carry AWQ scales.
//
// Layout / phases: identical to fused_rmsnorm_mq_rotate.hip aside from the
// extra Phase 1d divide. See that kernel's preamble for the FWHT details.

// 1024 rather than 256: this kernel runs as a SINGLE workgroup (the RMS
// reduction and the FWHT both need the whole row), so the workgroup width is
// the only parallelism it has. At K=5120 phase 2 has 20 FWHT groups; 8 warps
// meant three serial rounds, 32 warps means one. The caller sizes the dynamic
// LDS as (K + blockDim.x) floats, so `reduce` grows with the block.
__launch_bounds__(1024, 1)
extern "C" __global__ void fused_rmsnorm_mq_rotate_awq(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ awq_scale,    // [K], FP32 (host-side F16→F32)
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ x_rot,
    int K,
    float eps
) {
    extern __shared__ float smem[];
    float* x_shared = smem;            // [K]
    float* reduce   = smem + K;        // [blockDim.x]

    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = block_size >> 5;

    // Batch row: this block processes x[blockIdx.x * K .. (blockIdx.x+1) * K].
    const long long batch_off = (long long)blockIdx.x * K;
    const float* x_b     = x     + batch_off;
          float* x_rot_b = x_rot + batch_off;

    // Phase 1a: gather → cache to LDS and accumulate sum-of-squares.
    float local_sum = 0.0f;
    for (int i = tid; i < K; i += block_size) {
        float v = x_b[i];
        x_shared[i] = v;
        local_sum += v * v;
    }
    reduce[tid] = local_sum;
    __syncthreads();

    // Phase 1b: block reduction → RMS.
    for (int s = block_size >> 1; s > 0; s >>= 1) {
        if (tid < s) reduce[tid] += reduce[tid + s];
        __syncthreads();
    }
    const float rms = rsqrtf(reduce[0] / (float)K + eps);

    // Phase 1c + AWQ: normalize + per-channel divide. The single FMA-ish
    // expression `x_shared[i] * γ[i] * rms / awq_scale[i]` collapses the
    // two element-wise multiplies of the non-AWQ kernel plus the AWQ
    // divide. Numerically: division is slower than multiplication on
    // RDNA — but this loop is bandwidth-bound (K * 4 bytes streaming in
    // from γ + awq_scale + x_shared), not arithmetic-bound, so the perf
    // cost of the divide is negligible at typical K values (4096-12288).
    //
    // Alternative considered: precompute reciprocal at upload time and
    // multiply here. ~Same wall-time, marginally cleaner kernel. Defer
    // to a perf-tuning follow-up.
    for (int i = tid; i < K; i += block_size) {
        x_shared[i] = x_shared[i] * weight[i] * rms / awq_scale[i];
    }
    __syncthreads();

    // Phase 2: FWHT per 256-element group. Identical to fused_rmsnorm_mq_rotate.
    const int groups_total = K / 256;
    const int groups_per_warp = (groups_total + num_warps - 1) / num_warps;
    const int warp_group_start = warp_id * groups_per_warp;

    for (int gi = 0; gi < groups_per_warp; gi++) {
        const int group = warp_group_start + gi;
        if (group >= groups_total) break;

        const int d0 = lane_id * 8;
        const int base = group * 256 + d0;

        float v0 = x_shared[base]     * signs1[d0];
        float v1 = x_shared[base + 1] * signs1[d0 + 1];
        float v2 = x_shared[base + 2] * signs1[d0 + 2];
        float v3 = x_shared[base + 3] * signs1[d0 + 3];
        float v4 = x_shared[base + 4] * signs1[d0 + 4];
        float v5 = x_shared[base + 5] * signs1[d0 + 5];
        float v6 = x_shared[base + 6] * signs1[d0 + 6];
        float v7 = x_shared[base + 7] * signs1[d0 + 7];

        // Local butterfly: strides 1, 2, 4.
        float t;
        t = v0; v0 = v0 + v1; v1 = t - v1;
        t = v2; v2 = v2 + v3; v3 = t - v3;
        t = v4; v4 = v4 + v5; v5 = t - v5;
        t = v6; v6 = v6 + v7; v7 = t - v7;

        t = v0; v0 = v0 + v2; v2 = t - v2;
        t = v1; v1 = v1 + v3; v3 = t - v3;
        t = v4; v4 = v4 + v6; v6 = t - v6;
        t = v5; v5 = v5 + v7; v7 = t - v7;

        t = v0; v0 = v0 + v4; v4 = t - v4;
        t = v1; v1 = v1 + v5; v5 = t - v5;
        t = v2; v2 = v2 + v6; v6 = t - v6;
        t = v3; v3 = v3 + v7; v7 = t - v7;

        // Wave butterfly via ds_swizzle (wave-local, 5 stages of stride 1-16).
        #define HBFLY(v, pat, str) do { \
            float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
            if (lane_id & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
        } while (0)
        #define HBFLY8(pat, str) \
            HBFLY(v0,pat,str); HBFLY(v1,pat,str); HBFLY(v2,pat,str); HBFLY(v3,pat,str); \
            HBFLY(v4,pat,str); HBFLY(v5,pat,str); HBFLY(v6,pat,str); HBFLY(v7,pat,str)

        HBFLY8(0x041F, 1);
        HBFLY8(0x081F, 2);
        HBFLY8(0x101F, 4);
        HBFLY8(0x201F, 8);
        HBFLY8(0x401F, 16);
        #undef HBFLY8
        #undef HBFLY

        const float s = 0.0625f;
        x_rot_b[base]     = v0 * s * signs2[d0];
        x_rot_b[base + 1] = v1 * s * signs2[d0 + 1];
        x_rot_b[base + 2] = v2 * s * signs2[d0 + 2];
        x_rot_b[base + 3] = v3 * s * signs2[d0 + 3];
        x_rot_b[base + 4] = v4 * s * signs2[d0 + 4];
        x_rot_b[base + 5] = v5 * s * signs2[d0 + 5];
        x_rot_b[base + 6] = v6 * s * signs2[d0 + 6];
        x_rot_b[base + 7] = v7 * s * signs2[d0 + 7];
    }
}

// Batched prefill form: one 256-thread workgroup per row, the row held in
// registers. Wave w owns FWHT groups w, w+8, w+16, ...; lane l holds that
// group's elements l*8 .. l*8+7, loaded as two float4 straight from global, so
// there is no LDS staging and one barrier (the RMS). The kernel above stages
// the row through LDS with an 8-step tree reduction -- built for one decode row
// on a 1024-wide block, it ran the 27B's 2.7K-row prefill at ~130 GB/s.
// Same per-element expression and the same sum-of-squares order: bit-identical.
// K <= 8 * 256 * FRR_MAXG.
#define FRR_MAXG 4
__device__ __forceinline__ uint32_t frr_h(float v) {
    return __builtin_bit_cast(uint16_t, (_Float16)fminf(fmaxf(v, -65504.0f), 65504.0f));
}
__device__ __forceinline__ void frr_load16(const float* row, int base, float* v) {
    const uint4 h = *(const uint4*)((const unsigned short*)row + base);
    const uint32_t hv[4] = {h.x, h.y, h.z, h.w};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[2 * j] = (float)__builtin_bit_cast(_Float16, (uint16_t)hv[j]);
        v[2 * j + 1] = (float)__builtin_bit_cast(_Float16, (uint16_t)(hv[j] >> 16));
    }
}

// Rows packed as f16 (see `pk` below) back to f32, plus an optional bf16 add.
__launch_bounds__(256)
extern "C" __global__ void residual_unpack_rows(float* x, const unsigned short* add16, int K) {
    const int d0 = (threadIdx.x & 31) * 8, w = threadIdx.x >> 5, G = K >> 8;
    const long long off = (long long)blockIdx.x * K;
    float v[FRR_MAXG][8];
    #pragma unroll
    for (int gi = 0; gi < FRR_MAXG; ++gi) {
        const int g = w + 8 * gi;
        if (g >= G) break;
        const int base = g * 256 + d0;
        frr_load16(x + off, base, v[gi]);
        if (add16) {
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                v[gi][j] += __uint_as_float((uint32_t)add16[off + base + j] << 16);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int gi = 0; gi < FRR_MAXG; ++gi) {
        const int g = w + 8 * gi;
        if (g >= G) break;
        float4* q = (float4*)(x + off + g * 256 + d0);
        q[0] = make_float4(v[gi][0], v[gi][1], v[gi][2], v[gi][3]);
        q[1] = make_float4(v[gi][4], v[gi][5], v[gi][6], v[gi][7]);
    }
}

__launch_bounds__(256)
extern "C" __global__ void fused_rmsnorm_mq_rotate_awq_rows(
    float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ awq_scale,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    float* __restrict__ x_rot,        // null: bf16 only
    int K,
    float eps,
    unsigned short* __restrict__ x16,  // optional bf16 copy (hipBLASLt input), RNE as convert_f32_to_bf16
    const unsigned short* __restrict__ add16,  // optional bf16 residual: x += add16 first, written back
    int pad,  // spare elements after each row of x16
    int pk  // x's rows are f16 packed at each row's start, its stride still f32's: 1 as read, 2 as written back
) {
    __shared__ float red[8];
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int G = K >> 8;
    const long long off = (long long)blockIdx.x * K;
    const int d0 = lane * 8;

    float v[FRR_MAXG][8], ss[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int gi = 0; gi < FRR_MAXG; ++gi) {
        const int g = w + 8 * gi;
        if (g < G) {
            const int base = g * 256 + d0;
            if (pk & 1) {
                frr_load16(x + off, base, v[gi]);
            } else {
                const float4* p = (const float4*)(x + off + base);
                const float4 a = p[0], b = p[1];
                const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[gi][j] = xv[j];
            }
            if (add16) {
                const uint4 h = *(const uint4*)(add16 + off + base);
                const uint32_t hv[4] = {h.x, h.y, h.z, h.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[gi][2 * j] += __uint_as_float(hv[j] << 16);
                    v[gi][2 * j + 1] += __uint_as_float(hv[j] & 0xffff0000u);
                }
                if (!(pk & 2)) {
                    float4* q = (float4*)(x + off + base);
                    q[0] = make_float4(v[gi][0], v[gi][1], v[gi][2], v[gi][3]);
                    q[1] = make_float4(v[gi][4], v[gi][5], v[gi][6], v[gi][7]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss[j] += v[gi][j] * v[gi][j];
        }
    }
    float r = ((ss[0] + ss[1]) + (ss[2] + ss[3])) + ((ss[4] + ss[5]) + (ss[6] + ss[7]));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) r += __shfl_down(r, o, 32);
    if (lane == 0) red[w] = r;
    __syncthreads();
    const float rms = rsqrtf((((red[0] + red[1]) + (red[2] + red[3])) +
                              ((red[4] + red[5]) + (red[6] + red[7]))) / (float)K + eps);

    float sg1[8], sg2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { sg1[j] = signs1[d0 + j]; sg2[j] = signs2[d0 + j]; }

    #pragma unroll
    for (int gi = 0; gi < FRR_MAXG; ++gi) {
        const int g = w + 8 * gi;
        if (g >= G) break;
        const int base = g * 256 + d0;
        // Past the barrier: packed, it lands where other waves read f32.
        if (add16 && (pk & 2)) {
            uint32_t h[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                h[j] = frr_h(v[gi][2 * j]) | (frr_h(v[gi][2 * j + 1]) << 16);
            *(uint4*)((unsigned short*)(x + off) + base) = make_uint4(h[0], h[1], h[2], h[3]);
        }
        const float4* pw = (const float4*)(weight + base);
        const float4* pa = (const float4*)(awq_scale + base);
        const float4 wa = pw[0], wb = pw[1], aa = pa[0], ab = pa[1];
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        const float av[8] = {aa.x, aa.y, aa.z, aa.w, ab.x, ab.y, ab.z, ab.w};
        float u[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            u[j] = v[gi][j] * wv[j] * rms / av[j] * sg1[j];

        float t;
        #pragma unroll
        for (int s = 1; s < 8; s <<= 1)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                if (!(j & s)) { t = u[j]; u[j] = u[j] + u[j + s]; u[j + s] = t - u[j + s]; }

        #define RBFLY(pat, str) _Pragma("unroll") for (int j = 0; j < 8; ++j) { \
            float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(u[j]), (pat))); \
            u[j] = (lane & (str)) ? _p - u[j] : u[j] + _p; }
        RBFLY(0x041F, 1);
        RBFLY(0x081F, 2);
        RBFLY(0x101F, 4);
        RBFLY(0x201F, 8);
        RBFLY(0x401F, 16);
        #undef RBFLY

        #pragma unroll
        for (int j = 0; j < 8; ++j) u[j] = u[j] * 0.0625f * sg2[j];
        if (x_rot) {
            float4* q = (float4*)(x_rot + off + base);
            q[0] = make_float4(u[0], u[1], u[2], u[3]);
            q[1] = make_float4(u[4], u[5], u[6], u[7]);
        }
        if (x16) {
            uint32_t h[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a = __float_as_uint(u[2 * j]), b = __float_as_uint(u[2 * j + 1]);
                a = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16;
                b = (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
                h[j] = a | (b << 16);
            }
            *(uint4*)(x16 + off + (long long)blockIdx.x * pad + base) = make_uint4(h[0], h[1], h[2], h[3]);
        }
    }
}
