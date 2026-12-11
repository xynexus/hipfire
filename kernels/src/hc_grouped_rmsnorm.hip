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
//   * `block_out` non-null: the previous block's residual write is still owed
//     and is applied on the way in -- `x += gate * block_out`
//     (hc_residual_inject's fmaf), stored back -- with the gates read from
//     `inject_out` before this read's own projections replace them;
//   * per-stream RMS scale -> `scale_out[row][g]`;
//   * the normed row, held in registers only -- hc_input_map_norm_sig recomputes
//     it from the raw streams and `scale_out` with the same expression;
//   * `inject_out[row][j] = normed . inject_w[:, j]` (f16 weights transposed to
//     [width][4], f32 dot), when `inject_w` is non-null;
//   * the FWHT-256 rotation of the normed row (mq_rotate_x's butterflies and
//     signs) rounded to bf16 (RNE, as convert_f32_to_bf16) for the mix_down GEMM.
// The unfused read wrote the f32 normed row, rotated it, converted it to bf16,
// converted it again to f16 for the inject GEMM, and re-read it in input_map.
//
// A thread holds 8 CONTIGUOUS elements of each 256-block it owns (wave = block,
// lane = position): the layout the FWHT wants, so the rotation runs in
// registers, the loads are 16 bytes wide, and LDS carries only the two sums.
// Sums are per thread, then across the 8 waves, then down wave 0 by swizzle --
// two barriers each. (The first form held strided elements, in
// hc_grouped_rmsnorm's summation order for a bit-identical scale: a 9-barrier
// LDS tree per sum and a trip through LDS per stream to reach the FWHT layout,
// 27 barriers a row, 1.9 ms for 2.7K rows of 4 x 2048 against a ~1 ms
// bandwidth floor. The scale now differs from that kernel's in the last bits.)
// LDS: HNR_MAXG * BLOCK floats. hc <= HNR_MAXG, group a multiple of 256 up to
// 256 * 8 * HNR_MAXI; the caller checks.
#define HNR_MAXG 4
#define HNR_MAXI 2
#define HNR_MAXJ 16  // the few-row reads below: strided elements a thread
// Sum over the wave's 32 lanes, left in lane 0 (every lane active).
__device__ __forceinline__ float hnr_wave_sum(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F));
    return v;
}
// Wave 0, after every thread stored its partial at red[tid]: the total.
__device__ __forceinline__ float hnr_block_sum(const float* red, int tid) {
    const float* r = red + tid;
    return hnr_wave_sum(((r[0] + r[128]) + (r[64] + r[192])) + ((r[32] + r[160]) + (r[96] + r[224])));
}
// SH: the streams are f16 (`x` points at halves). Half the bytes of the two
// widest passes; the row norm and everything after read the rounded values the
// store leaves, so hc_input_map_norm_sig_hh rebuilds the same normed row.
// Stores saturate (streams peak near 1e2 on the models seen; f16 ends at 65504).
__device__ __forceinline__ float hnr_widen(uint32_t bits) {
    return (float)__builtin_bit_cast(_Float16, (uint16_t)bits);
}
__device__ __forceinline__ uint32_t hnr_narrow(float v) {
    return __builtin_bit_cast(uint16_t, (_Float16)fminf(fmaxf(v, -65504.0f), 65504.0f));
}
// OB 1: `block_out` is bf16 (a GEMM's product as hipBLASLt left it), widened
// exactly on load.
// OB 2: the owed block is an MoE's, not yet combined. `block_out` is the shared
// expert's bf16 down product, and this kernel gates it (moe_shared_gate_b16's
// expression) and adds the row's k routed expert outputs (moe_combine_sorted's
// fmaf chain, slot order), so neither of those kernels runs and the combined
// f32 row is never written.
// OB 3: OB 2 with an f32 seed (the shared expert's down product where it did
// not take the bf16 chain), gated and combined the same way.
template <int SH, int OB>
__device__ __forceinline__ void hnr_rows_body(
    float*          __restrict__ red,        // LDS [HNR_MAXG][BLOCK]
    float*          __restrict__ x,          // [rows, hc * group]; updated when owed
    const float*    __restrict__ weight,     // [hc * group]
    const float*    __restrict__ signs1,     // [256]
    const float*    __restrict__ signs2,     // [256]
    const _Float16* __restrict__ inject_w,   // [hc * group, 4] or null
    float*          __restrict__ scale_out,  // [rows, hc]
    unsigned short* __restrict__ xrot16,     // [rows, hc * group] bf16
    float*          __restrict__ inject_out, // [rows, hc]; in: the owed write's gates
    const float*    __restrict__ block_out,  // [rows, group] or null
    int   group,
    int   hc,
    float eps,
    const float*    __restrict__ sgate = nullptr,  // OB 2: [rows] shared gate logits
    const _Float16* __restrict__ eo = nullptr,     // OB 2: [rows * k, group] sorted expert rows
    const int*      __restrict__ inv = nullptr,    // OB 2: [rows, k] (token, slot) -> eo row
    const float*    __restrict__ rw = nullptr,     // OB 2: [rows, k] routing weights
    int   k = 0,
    int   pad = 0     // spare elements after each row of xrot16
) {
    const int width = group * hc;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int d0 = lane * 8;
    const long long row = blockIdx.x;
    float* __restrict__ xr = x + row * (SH ? width / 2 : width);
    _Float16* __restrict__ xs = (_Float16*)x + row * width;
    const int nb = group / 256;
    const bool owed = block_out != nullptr;

    // Element 0 of this thread's 8 in stream g, pass `it`; valid while blk < nb.
    #define HNR_BLK(it) ((tid >> 5) + (BLOCK / 32) * (it))
    #define HNR_EACH(g, it) \
        _Pragma("unroll") for (int g = 0; g < HNR_MAXG; ++g) \
        _Pragma("unroll") for (int it = 0; it < HNR_MAXI; ++it) \
            if (g < hc && HNR_BLK(it) < nb)

    // The owed block's 8 elements a pass: the same for every stream.
    float bo[HNR_MAXI][8];
    #pragma unroll
    for (int it = 0; it < HNR_MAXI; ++it) {
        if (owed && HNR_BLK(it) < nb) {
            const long long e = row * group + HNR_BLK(it) * 256 + d0;
            if (OB == 1 || OB == 2) {
                const uint4 h = *(const uint4*)((const unsigned short*)block_out + e);
                const uint32_t w16[8] = {h.x & 0xffffu, h.x >> 16, h.y & 0xffffu, h.y >> 16,
                                         h.z & 0xffffu, h.z >> 16, h.w & 0xffffu, h.w >> 16};
                #pragma unroll
                for (int i = 0; i < 8; ++i) bo[it][i] = __uint_as_float(w16[i] << 16);
            } else {
                const float4 blo = *(const float4*)(block_out + e);
                const float4 bhi = *(const float4*)(block_out + e + 4);
                const float f[8] = {blo.x, blo.y, blo.z, blo.w, bhi.x, bhi.y, bhi.z, bhi.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) bo[it][i] = f[i];
            }
            if (OB >= 2) {
                const float den = 1.0f + __expf(-sgate[row]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) bo[it][i] = bo[it][i] / den;
                for (int j = 0; j < k; ++j) {
                    const float wj = rw[row * k + j];
                    const uint4 h = *(const uint4*)(eo + (long long)inv[row * k + j] * group
                                                    + HNR_BLK(it) * 256 + d0);
                    const uint32_t w16[8] = {h.x & 0xffffu, h.x >> 16, h.y & 0xffffu, h.y >> 16,
                                             h.z & 0xffffu, h.z >> 16, h.w & 0xffffu, h.w >> 16};
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) bo[it][i] = fmaf(wj, hnr_widen(w16[i]), bo[it][i]);
                }
            }
        }
    }

    float xv[HNR_MAXG][HNR_MAXI][8];
    #pragma unroll
    for (int g = 0; g < HNR_MAXG; ++g) {
        float acc = 0.0f;
        const float gate = (owed && g < hc) ? inject_out[row * hc + g] : 0.0f;
        #pragma unroll
        for (int it = 0; it < HNR_MAXI; ++it) {
            if (g < hc && HNR_BLK(it) < nb) {
                const int e = HNR_BLK(it) * 256 + d0;
                float4 lo, hi;
                if (SH) {
                    const uint4 h = *(const uint4*)(xs + g * group + e);
                    lo = make_float4(hnr_widen(h.x), hnr_widen(h.x >> 16),
                                     hnr_widen(h.y), hnr_widen(h.y >> 16));
                    hi = make_float4(hnr_widen(h.z), hnr_widen(h.z >> 16),
                                     hnr_widen(h.w), hnr_widen(h.w >> 16));
                } else {
                    lo = *(const float4*)(xr + g * group + e);
                    hi = *(const float4*)(xr + g * group + e + 4);
                }
                if (owed) {
                    const float4 blo = make_float4(bo[it][0], bo[it][1], bo[it][2], bo[it][3]);
                    const float4 bhi = make_float4(bo[it][4], bo[it][5], bo[it][6], bo[it][7]);
                    lo = make_float4(fmaf(gate, blo.x, lo.x), fmaf(gate, blo.y, lo.y),
                                     fmaf(gate, blo.z, lo.z), fmaf(gate, blo.w, lo.w));
                    hi = make_float4(fmaf(gate, bhi.x, hi.x), fmaf(gate, bhi.y, hi.y),
                                     fmaf(gate, bhi.z, hi.z), fmaf(gate, bhi.w, hi.w));
                    if (SH) {
                        const uint4 h = make_uint4(
                            hnr_narrow(lo.x) | (hnr_narrow(lo.y) << 16),
                            hnr_narrow(lo.z) | (hnr_narrow(lo.w) << 16),
                            hnr_narrow(hi.x) | (hnr_narrow(hi.y) << 16),
                            hnr_narrow(hi.z) | (hnr_narrow(hi.w) << 16));
                        *(uint4*)(xs + g * group + e) = h;
                        lo = make_float4(hnr_widen(h.x), hnr_widen(h.x >> 16),
                                         hnr_widen(h.y), hnr_widen(h.y >> 16));
                        hi = make_float4(hnr_widen(h.z), hnr_widen(h.z >> 16),
                                         hnr_widen(h.w), hnr_widen(h.w >> 16));
                    } else {
                        *(float4*)(xr + g * group + e) = lo;
                        *(float4*)(xr + g * group + e + 4) = hi;
                    }
                }
                const float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[g][it][i] = v[i];
                    acc = fmaf(v[i], v[i], acc);
                }
            }
        }
        if (g < hc) red[g * BLOCK + tid] = acc;
    }
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int g = 0; g < HNR_MAXG; ++g) {
            if (g < hc) {
                const float t = hnr_block_sum(red + g * BLOCK, tid);
                if (tid == 0) red[g * BLOCK] = t;
            }
        }
    }
    __syncthreads();
    // Normalise in registers (the unfused kernel's expression).
    #pragma unroll
    for (int g = 0; g < HNR_MAXG; ++g) {
        if (g < hc) {
            const float scale = rsqrtf(red[g * BLOCK] / (float)group + eps);
            if (tid == 0) scale_out[row * hc + g] = scale;
            #pragma unroll
            for (int it = 0; it < HNR_MAXI; ++it) {
                if (HNR_BLK(it) < nb) {
                    const float* wp = weight + g * group + HNR_BLK(it) * 256 + d0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        xv[g][it][i] = xv[g][it][i] * scale * (1.0f + wp[i]);
                }
            }
        }
    }

    if (inject_w != nullptr) {
        // inject_w is [width][4] f16 (transposed, zero-padded): one 8-byte load
        // per element gives all four dots' weights.
        float a[HNR_MAXG] = {0.0f, 0.0f, 0.0f, 0.0f};
        HNR_EACH(g, it) {
            const _Float16* wp = inject_w + 4LL * (g * group + HNR_BLK(it) * 256 + d0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 w4 = *(const uint2*)(wp + 4 * i);
                const float v = xv[g][it][i];
                a[0] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.x & 0xffffu)), a[0]);
                a[1] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.x >> 16)), a[1]);
                a[2] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.y & 0xffffu)), a[2]);
                a[3] = fmaf(v, (float)__builtin_bit_cast(_Float16, (uint16_t)(w4.y >> 16)), a[3]);
            }
        }
        __syncthreads();  // the scale reads of red[] are done
        #pragma unroll
        for (int jdx = 0; jdx < HNR_MAXG; ++jdx)
            if (jdx < hc) red[jdx * BLOCK + tid] = a[jdx];
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int jdx = 0; jdx < HNR_MAXG; ++jdx) {
                if (jdx < hc) {
                    const float t = hnr_block_sum(red + jdx * BLOCK, tid);
                    if (tid == 0) inject_out[row * hc + jdx] = t;
                }
            }
        }
    }

    // FWHT-256 of each block, in registers.
    #define HNR_BFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (lane & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while (0)
    HNR_EACH(g, it) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = xv[g][it][i] * signs1[d0 + i];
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
        *(uint4*)(xrot16 + row * (width + pad) + g * group + HNR_BLK(it) * 256 + d0) =
            make_uint4(packed[0], packed[1], packed[2], packed[3]);
    }
    #undef HNR_BFLY
    #undef HNR_EACH
    #undef HNR_BLK
}

#define HNR_ROWS(NAME, SH, OB) \
__launch_bounds__(BLOCK) \
extern "C" __global__ void NAME( \
    float* __restrict__ x, const float* __restrict__ weight, \
    const float* __restrict__ signs1, const float* __restrict__ signs2, \
    const _Float16* __restrict__ inject_w, float* __restrict__ scale_out, \
    unsigned short* __restrict__ xrot16, float* __restrict__ inject_out, \
    const float* __restrict__ block_out, int group, int hc, float eps, int pad \
) { \
    extern __shared__ float red[]; \
    hnr_rows_body<SH, OB>(red, x, weight, signs1, signs2, inject_w, scale_out, xrot16, \
                      inject_out, block_out, group, hc, eps, nullptr, nullptr, nullptr, nullptr, 0, pad); \
}
HNR_ROWS(hc_norm_read_rows, 0, 0)
HNR_ROWS(hc_norm_read_rows_sh, 1, 0)
HNR_ROWS(hc_norm_read_rows_sh_ob, 1, 1)

__launch_bounds__(BLOCK)
extern "C" __global__ void hc_norm_read_rows_sh_rc(
    float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    const _Float16* __restrict__ inject_w, float* __restrict__ scale_out,
    unsigned short* __restrict__ xrot16, float* __restrict__ inject_out,
    const float* __restrict__ block_out, int group, int hc, float eps,
    const float* __restrict__ sgate, const _Float16* __restrict__ eo,
    const int* __restrict__ inv, const float* __restrict__ rw, int k, int pad
) {
    extern __shared__ float red[];
    hnr_rows_body<1, 2>(red, x, weight, signs1, signs2, inject_w, scale_out, xrot16,
                        inject_out, block_out, group, hc, eps, sgate, eo, inv, rw, k, pad);
}
__launch_bounds__(BLOCK)
extern "C" __global__ void hc_norm_read_rows_sh_rcf(
    float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ signs1, const float* __restrict__ signs2,
    const _Float16* __restrict__ inject_w, float* __restrict__ scale_out,
    unsigned short* __restrict__ xrot16, float* __restrict__ inject_out,
    const float* __restrict__ block_out, int group, int hc, float eps,
    const float* __restrict__ sgate, const _Float16* __restrict__ eo,
    const int* __restrict__ inv, const float* __restrict__ rw, int k, int pad
) {
    extern __shared__ float red[];
    hnr_rows_body<1, 3>(red, x, weight, signs1, signs2, inject_w, scale_out, xrot16,
                        inject_out, block_out, group, hc, eps, sgate, eo, inv, rw, k, pad);
}

// The streams between f32 and the f16 the `_sh` read keeps (saturating).
// Grid ceil(n / 256), block 256.
extern "C" __global__ void hc_streams_to_f16(
    const float* __restrict__ x, _Float16* __restrict__ y, long long n
) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = (_Float16)fminf(fmaxf(x[i], -65504.0f), 65504.0f);
}
extern "C" __global__ void hc_streams_to_f32(
    const _Float16* __restrict__ x, float* __restrict__ y, long long n
) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = (float)x[i];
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

// hc_read_split_rows with the work split one block per 256-group instead of
// one per stream: the per-stream rms scale s is NOT applied here. Writes the
// unscaled u = v * (1 + weight) to `normed`, FWHT-256(u) to `xrot`, and per
// group partials [rows, hc, groups, 5] = (sum v^2, 4 inject dots of u) to
// `part`; consumers apply s = rsqrt(sum_g part[.,0] / group + eps) (both
// outputs are linear in it). 32 threads, 8 elements each: one load round, no
// barriers. Grid: [group / 256, hc, rows].
extern "C" __launch_bounds__(32)
__global__ void hc_read_split_g(
    float*          __restrict__ streams,    // [rows, hc * group]
    const float*    __restrict__ block_out,  // [rows, group] or null
    const float*    __restrict__ inj_prev,   // [rows, hc] gated, with block_out
    const float*    __restrict__ weight,     // [hc * group]
    const float*    __restrict__ signs1,     // [256]
    const float*    __restrict__ signs2,     // [256]
    const _Float16* __restrict__ inject_w,   // [hc * group, 4] or null
    float*          __restrict__ normed,     // [rows, hc * group] unscaled
    float*          __restrict__ xrot,       // [rows, hc * group] unscaled
    float*          __restrict__ part,       // [rows, hc, group / 256, 5]
    int   group,
    int   hc
) {
    const int gi = blockIdx.x, st = blockIdx.y;
    const long long r = blockIdx.z;
    const int lane = threadIdx.x, d0 = lane * 8;
    const int width = group * hc;
    const int col = st * group + gi * 256 + d0;
    const long long base = r * width + col;
    const float gate = block_out ? inj_prev[r * hc + st] : 0.0f;
    float v[8];
    const float4 a0 = *(const float4*)(streams + base);
    const float4 a1 = *(const float4*)(streams + base + 4);
    v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
    v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
    if (block_out) {
        const float* bo = block_out + r * group + gi * 256 + d0;
        const float4 b0 = *(const float4*)bo;
        const float4 b1 = *(const float4*)(bo + 4);
        v[0] = fmaf(gate, b0.x, v[0]); v[1] = fmaf(gate, b0.y, v[1]);
        v[2] = fmaf(gate, b0.z, v[2]); v[3] = fmaf(gate, b0.w, v[3]);
        v[4] = fmaf(gate, b1.x, v[4]); v[5] = fmaf(gate, b1.y, v[5]);
        v[6] = fmaf(gate, b1.z, v[6]); v[7] = fmaf(gate, b1.w, v[7]);
        *(float4*)(streams + base) = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(streams + base + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    const float4 w0 = *(const float4*)(weight + col);
    const float4 w1 = *(const float4*)(weight + col + 4);
    const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float u[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = v[i] * (1.0f + wv[i]);
    float* nb = normed + base;
    *(float4*)nb = make_float4(u[0], u[1], u[2], u[3]);
    *(float4*)(nb + 4) = make_float4(u[4], u[5], u[6], u[7]);
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (inject_w != nullptr) {
        const uint4* iw = (const uint4*)(inject_w + 4LL * col);
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint4 q = iw[h];  // elements 2h, 2h+1: 4 f16 each
            const uint32_t qa[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float x = u[2 * h + e];
                a[0] = fmaf(x, (float)__builtin_bit_cast(_Float16, (uint16_t)(qa[2 * e] & 0xffffu)), a[0]);
                a[1] = fmaf(x, (float)__builtin_bit_cast(_Float16, (uint16_t)(qa[2 * e] >> 16)), a[1]);
                a[2] = fmaf(x, (float)__builtin_bit_cast(_Float16, (uint16_t)(qa[2 * e + 1] & 0xffffu)), a[2]);
                a[3] = fmaf(x, (float)__builtin_bit_cast(_Float16, (uint16_t)(qa[2 * e + 1] >> 16)), a[3]);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j] += __shfl_xor(a[j], off);
    }
    if (lane < 5) {
        const float pv = lane == 0 ? ss : a[lane - 1];
        part[((r * hc + st) * (group >> 8) + gi) * 5 + lane] = pv;
    }
    float t;
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] *= signs1[d0 + i];
    #pragma unroll
    for (int h = 1; h < 8; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if ((i & h) == 0) { t = u[i]; u[i] = u[i] + u[i + h]; u[i + h] = t - u[i + h]; }
        }
    }
    #define HSG_BFLY(x, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), (pat))); \
        if (lane & (str)) { (x) = _p - (x); } else { (x) = (x) + _p; } \
    } while (0)
    #pragma unroll
    for (int i = 0; i < 8; ++i) HSG_BFLY(u[i], 0x041F, 1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) HSG_BFLY(u[i], 0x081F, 2);
    #pragma unroll
    for (int i = 0; i < 8; ++i) HSG_BFLY(u[i], 0x101F, 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) HSG_BFLY(u[i], 0x201F, 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) HSG_BFLY(u[i], 0x401F, 16);
    #undef HSG_BFLY
    float* o = xrot + base;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = u[i] * 0.0625f * signs2[d0 + i];
}
