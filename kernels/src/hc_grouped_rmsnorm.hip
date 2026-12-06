// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// Grouped RMSNorm over a widened residual stream, for Qwen3.8-Flash-Next.
//
// The residual is `n_groups` streams of `group` floats laid out contiguously, and
// each stream normalises INDEPENDENTLY — not jointly over the full width. A flat
// norm over `n_groups * group` is the obvious wrong implementation and produces
// plausible output, so this is a separate kernel rather than a reuse of the model
// -wide RMSNorm.
//
// Two details from the reference (`Qwen4ExpTextRMSNorm`, which inherits
// `Qwen3_5RMSNorm.forward` and overrides only `_norm` to add the grouping):
//
//   * the scale is `(1.0f + weight[i])`, NOT `weight[i]` — the parameter is
//     zero-initialised, so multiplying by it alone collapses the stream to zero;
//   * `weight` spans the WHOLE vector, not one group, matching the checkpoint's
//     `hc_norm [hc_count * hidden]`.
//
// Differenced against `hipfire_arch_qwen4exp::hc::grouped_rmsnorm`, which shares
// no code with this.
//
// Grid: (n_groups). Block = BLOCK, striding over `group`.

#define BLOCK 256

__launch_bounds__(BLOCK)
extern "C" __global__ void hc_grouped_rmsnorm(
    const float* __restrict__ x,       // [n_groups, group]
    const float* __restrict__ weight,  // [n_groups, group]
    float*       __restrict__ out,     // [n_groups, group]
    int   group,
    int   n_groups,
    float eps
) {
    const int g = blockIdx.x;
    if (g >= n_groups) return;

    // grid.y = row of a batch: each row is n_groups groups and the weight spans
    // exactly one row's groups.
    const long long base = ((long long)blockIdx.y * n_groups + g) * group;
    const float* __restrict__ xg = x + base;
    const float* __restrict__ wg = weight + (long long)g * group;
    float*       __restrict__ og = out + base;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < group; i += BLOCK) {
        const float v = xg[i];
        acc = fmaf(v, v, acc);
    }

    __shared__ float red[BLOCK];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Mean of squares over THIS group only.
    const float scale = rsqrtf(red[0] / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += BLOCK) {
        og[i] = xg[i] * scale * (1.0f + wg[i]);
    }
}

// One residual READ's front half, fused, for a batch of rows (prefill). Per row
// (grid.x = row, BLOCK threads):
//   * per-stream RMS scale -> `scale_out[row][g]` (the reduction order of
//     hc_grouped_rmsnorm, so the scale is bit-identical);
//   * the normed row, held in registers only -- hc_input_map_norm_sig recomputes it
//     from the raw streams with the same expression;
//   * `inject_out[row][j] = normed . inject_w[:, j]` (f16 weights transposed to
//     [width][4], f32 dot), when `inject_w` is non-null;
//   * the FWHT-256 rotation of the normed row (mq_rotate_x's butterflies and
//     signs, bit for bit) rounded to bf16 (RNE, as convert_f32_to_bf16) for the
//     mix_down GEMM.
// The unfused read wrote the f32 normed row, rotated it, converted it to bf16,
// converted it again to f16 for the inject GEMM, and re-read it in input_map.
// Dynamic LDS: (group + HNR_MAXG * BLOCK) floats. hc <= HNR_MAXG and
// group <= HNR_MAXJ * BLOCK (a multiple of BLOCK); the caller checks.
#define HNR_MAXG 4
#define HNR_MAXJ 16
__launch_bounds__(BLOCK)
extern "C" __global__ void hc_norm_read_rows(
    const float*    __restrict__ x,          // [rows, hc * group]
    const float*    __restrict__ weight,     // [hc * group]
    const float*    __restrict__ signs1,     // [256]
    const float*    __restrict__ signs2,     // [256]
    const _Float16* __restrict__ inject_w,   // [hc * group, 4] or null
    float*          __restrict__ scale_out,  // [rows, hc]
    unsigned short* __restrict__ xrot16,     // [rows, hc * group] bf16
    float*          __restrict__ inject_out, // [rows, hc]
    int   group,
    int   hc,
    float eps
) {
    extern __shared__ float sm[];
    const int width = group * hc;
    float* nl = sm;           // [group]: one stream for the FWHT
    float* red = sm + group;  // [HNR_MAXG][BLOCK]
    const int tid = threadIdx.x;
    const long long row = blockIdx.x;
    const float* __restrict__ xr = x + row * width;
    const int nj = group / BLOCK;

    // The row stays in registers between the sum and the scale; each stream's
    // sum runs in hc_grouped_rmsnorm's order (fmaf over i = tid + BLOCK*j, then
    // the same pairwise tree), all streams through one tree pass.
    float xv[HNR_MAXG][HNR_MAXJ];
    #pragma unroll
    for (int g = 0; g < HNR_MAXG; ++g) {
        float acc = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < HNR_MAXJ; ++jj) {
            if (g < hc && jj < nj) {
                const float v = xr[g * group + tid + BLOCK * jj];
                xv[g][jj] = v;
                acc = fmaf(v, v, acc);
            }
        }
        if (g < hc) red[g * BLOCK + tid] = acc;
    }
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            for (int g = 0; g < hc; ++g) red[g * BLOCK + tid] += red[g * BLOCK + tid + s];
        }
        __syncthreads();
    }
    // Normalise in registers (the unfused kernel's expression).
    #pragma unroll
    for (int g = 0; g < HNR_MAXG; ++g) {
        if (g < hc) {
            const float scale = rsqrtf(red[g * BLOCK] / (float)group + eps);
            if (tid == 0) scale_out[row * hc + g] = scale;
            #pragma unroll
            for (int jj = 0; jj < HNR_MAXJ; ++jj) {
                if (jj < nj) {
                    const int i = g * group + tid + BLOCK * jj;
                    xv[g][jj] = xv[g][jj] * scale * (1.0f + weight[i]);
                }
            }
        }
    }

    if (inject_w != nullptr) {
        // inject_w is [width][4] f16 (transposed, zero-padded): one 8-byte load
        // per element gives all four dots' weights.
        float a[HNR_MAXG] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int g = 0; g < HNR_MAXG; ++g) {
            #pragma unroll
            for (int jj = 0; jj < HNR_MAXJ; ++jj) {
                if (g < hc && jj < nj) {
                    const uint2 w4 = *(const uint2*)(inject_w + 4LL * (g * group + tid + BLOCK * jj));
                    const float v = xv[g][jj];
                    a[0] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.x & 0xffffu)), a[0]);
                    a[1] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.x >> 16)), a[1]);
                    a[2] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.y & 0xffffu)), a[2]);
                    a[3] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.y >> 16)), a[3]);
                }
            }
        }
        __syncthreads();  // the scale reads of red[] are done
        #pragma unroll
        for (int jdx = 0; jdx < HNR_MAXG; ++jdx)
            if (jdx < hc) red[jdx * BLOCK + tid] = a[jdx];
        __syncthreads();
        for (int s = BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                for (int jdx = 0; jdx < hc; ++jdx) red[jdx * BLOCK + tid] += red[jdx * BLOCK + tid + s];
            }
            __syncthreads();
        }
        if (tid < hc) inject_out[row * hc + tid] = red[tid * BLOCK];
    }

    // FWHT one stream at a time through a group-sized LDS buffer (the whole
    // row in LDS held occupancy to one block per CU).
    const int lane = tid & 31;
    const int d0 = lane * 8;
    #define HNR_BFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while (0)
    #pragma unroll
    for (int g = 0; g < HNR_MAXG; ++g) {
        if (g >= hc) break;
        __syncthreads();
        #pragma unroll
        for (int jj = 0; jj < HNR_MAXJ; ++jj)
            if (jj < nj) nl[tid + BLOCK * jj] = xv[g][jj];
        __syncthreads();
        for (int blk = tid >> 5; blk < nj; blk += BLOCK / 32) {
            float v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = nl[blk * 256 + d0 + i] * signs1[d0 + i];
            float t;
            #pragma unroll
            for (int h = 1; h < 8; h <<= 1) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if ((i & h) == 0) { t = v[i]; v[i] = v[i] + v[i + h]; v[i + h] = t - v[i + h]; }
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x041F, 1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x081F, 2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x101F, 4);
            #pragma unroll
            for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x201F, 8);
            #pragma unroll
            for (int i = 0; i < 8; ++i) HNR_BFLY(v[i], 0x401F, 16);
            uint32_t packed[4];
            #pragma unroll
            for (int i = 0; i < 8; i += 2) {
                uint32_t b[2];
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t bits = __float_as_uint(v[i + e] * 0.0625f * signs2[d0 + i + e]);
                    b[e] = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
                }
                packed[i >> 1] = b[0] | (b[1] << 16);
            }
            *(uint4*)(xrot16 + row * width + g * group + blk * 256 + d0) =
                make_uint4(packed[0], packed[1], packed[2], packed[3]);
        }
    }
    #undef HNR_BFLY
}

// One residual READ's front half for a few rows (a verify, a draft, decode),
// split over (stream, row) blocks. hc_norm_read_rows gives a whole row to one
// block, which is latency-bound below ~16 rows (a 10240-wide row and 40 FWHT
// groups on one CU); the unfused read is seven launches. Per (stream g, row r):
//   * optionally the PREVIOUS block's residual write first:
//     streams += inj_prev[r][g] * block_out[r] (hc_residual_inject's fmaf);
//   * the stream's RMS norm (hc_grouped_rmsnorm's order: bit-identical) ->
//     `normed` (f32, input_map reads it);
//   * its FWHT-256 groups (mq_rotate_x's butterflies and signs, bit for bit)
//     -> `xrot` (f32, the mix_down GEMV's pre-rotated input);
//   * `inj_part[r][g][j] = normed_g . inject_w[g-th slice, j]` (f32), which
//     hc_input_map_inj sums over streams and gates.
// Grid: (hc, rows). Dynamic LDS: group floats. group <= HNR_MAXJ * BLOCK.
__launch_bounds__(BLOCK)
extern "C" __global__ void hc_read_split_rows(
    float*          __restrict__ streams,    // [rows, hc * group]
    const float*    __restrict__ block_out,  // [rows, group] or null
    const float*    __restrict__ inj_prev,   // [rows, hc] gated, with block_out
    const float*    __restrict__ weight,     // [hc * group]
    const float*    __restrict__ signs1,     // [256]
    const float*    __restrict__ signs2,     // [256]
    const _Float16* __restrict__ inject_w,   // [hc * group, 4] or null
    float*          __restrict__ normed,     // [rows, hc * group]
    float*          __restrict__ xrot,       // [rows, hc * group]
    float*          __restrict__ inj_part,   // [rows, hc, 4]
    int   group,
    int   hc,
    float eps
) {
    extern __shared__ float nl[];
    __shared__ float red[4][BLOCK];
    const int tid = threadIdx.x;
    const int g = blockIdx.x;
    const long long r = blockIdx.y;
    const int width = group * hc;
    const long long base = r * width + (long long)g * group;
    const int nj = group / BLOCK;
    float xv[HNR_MAXJ];
    float acc = 0.0f;
    const float gate = block_out ? inj_prev[r * hc + g] : 0.0f;
    #pragma unroll
    for (int jj = 0; jj < HNR_MAXJ; ++jj) {
        if (jj < nj) {
            const int i = tid + BLOCK * jj;
            float v = streams[base + i];
            if (block_out) {
                v = fmaf(gate, block_out[r * group + i], v);
                streams[base + i] = v;
            }
            xv[jj] = v;
            acc = fmaf(v, v, acc);
        }
    }
    // Wave sums, then the 8 wave partials (one barrier, not a log2(BLOCK) tree).
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    if ((tid & 31) == 0) red[0][tid >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < BLOCK / 32; ++w) tot += red[0][w];
    const float scale = rsqrtf(tot / (float)group + eps);
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int jj = 0; jj < HNR_MAXJ; ++jj) {
        if (jj < nj) {
            const int i = tid + BLOCK * jj;
            const float v = xv[jj] * scale * (1.0f + weight[g * group + i]);
            normed[base + i] = v;
            nl[i] = v;
            if (inject_w != nullptr) {
                const uint2 w4 = *(const uint2*)(inject_w + 4LL * (g * group + i));
                a[0] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.x & 0xffffu)), a[0]);
                a[1] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.x >> 16)), a[1]);
                a[2] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.y & 0xffffu)), a[2]);
                a[3] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.y >> 16)), a[3]);
            }
        }
    }
    if (inject_w != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            for (int off = 16; off > 0; off >>= 1) a[j] += __shfl_xor(a[j], off);
        if ((tid & 31) == 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) red[1 + (j & 1)][(tid >> 5) + 8 * (j >> 1)] = a[j];
        }
    }
    __syncthreads();  // nl complete; wave inject partials staged
    if (inject_w != nullptr && tid < 4) {
        float t = 0.0f;
        #pragma unroll
        for (int w = 0; w < BLOCK / 32; ++w) t += red[1 + (tid & 1)][w + 8 * (tid >> 1)];
        inj_part[(r * hc + g) * 4 + tid] = t;
    }
    const int lane = tid & 31;
    const int d0 = lane * 8;
    #define HRS_BFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while (0)
    for (int blk = tid >> 5; blk < nj; blk += BLOCK / 32) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = nl[blk * 256 + d0 + i] * signs1[d0 + i];
        float t;
        #pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if ((i & h) == 0) { t = v[i]; v[i] = v[i] + v[i + h]; v[i + h] = t - v[i + h]; }
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) HRS_BFLY(v[i], 0x041F, 1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HRS_BFLY(v[i], 0x081F, 2);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HRS_BFLY(v[i], 0x101F, 4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HRS_BFLY(v[i], 0x201F, 8);
        #pragma unroll
        for (int i = 0; i < 8; ++i) HRS_BFLY(v[i], 0x401F, 16);
        float* o = xrot + base + blk * 256 + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = v[i] * 0.0625f * signs2[d0 + i];
    }
    #undef HRS_BFLY
}
