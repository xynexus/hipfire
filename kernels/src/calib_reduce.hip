// SPDX-License-Identifier: Apache-2.0
// hipfire — calibration activation reductions (Tier-1 native Hessian/imatrix).
//
// One indexed staging primitive plus two accumulate-in-place reductions over a
// captured activation block
// x[N, K] (row-major, F32; N = tokens this call, K = linear input dim):
//
//   calib_gather_rows_f32       dst[d+r,:] = src[sorted[s+r]/div,:]
//   calib_sumsq_reduce_f32      acc[c]   += Σ_n x[n,c]²          (imatrix / diag(H))
//   calib_hessian_outer_f32     H[i,j]   += Σ_n x[n,i]·x[n,j]    (GPTQ Hessian, K×K)
//   calib_actstats_reduce_f32   acc[4,K] += Σx, Σ|x|, Σx⁴, max|x| (activation SHAPE)
//   calib_group_crest_reduce_f32 acc[2,ng]: mean/max over tokens of the
//                               PER-(token, group) crest the quantizer sees
//
// Both ADD into their destination so the caller accumulates across the whole
// calibration corpus (one call per captured linear per forward). Destinations
// are caller-zeroed once at start.

#include <hip/hip_runtime.h>

// Gather a contiguous expert segment from the grouped-MoE sorted-slot
// permutation into a persistent calibration tile. `x_row_div=K_TOP` maps a
// gate/up routed slot back to its token row; `x_row_div=1` selects the flattened
// post-activation row used by down projections. The admission planner excludes
// padding, but retain the negative-slot guard so malformed work never reads src.
extern "C" __global__ void calib_gather_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ sorted_slot_index,
    float* __restrict__ dst,
    int sorted_start,
    int dst_start,
    int N,
    int K,
    int x_row_div
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * K;
    if (i >= total) return;
    int row = (int)(i / K);
    int col = (int)(i - (long long)row * K);
    int flat = sorted_slot_index[sorted_start + row];
    if (flat < 0) return;
    int src_row = flat / x_row_div;
    dst[(long long)(dst_start + row) * K + col] =
        src[(long long)src_row * K + col];
}

// acc[c] += Σ_n x[n,c]².  One thread per column; the inner loop walks rows.
// Threads in a warp cover consecutive columns → coalesced reads of x[n, c..c+31].
extern "C" __global__ void calib_sumsq_reduce_f32(
    const float* __restrict__ x,
    float* __restrict__ acc,
    int N, int K
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float s = 0.0f;
    for (int n = 0; n < N; n++) {
        float v = x[(long long)n * K + c];
        s += v * v;
    }
    acc[c] += s;
}

// H[i,j] += Σ_n x[n,i]·x[n,j]  (GPTQ Hessian, full symmetric K×K, row-major).
//
// Register-tiled SYRK: a 256-thread block owns one 64×64 output tile and each
// thread a 4×4 sub-tile, streaming N through LDS 16 rows at a time. Only tiles
// on or below the diagonal (bi >= bj) are computed — H is symmetric — and an
// off-diagonal tile is written twice, the mirror transposed through LDS so both
// stores stay coalesced. Replaced a 16×16 one-output-per-thread kernel that ran
// ~1.3 TFLOP/s on gfx1151 and was 44% of a Gemma 4 31B calibration layer once
// the projections were batched. Plain f32 FMA (no WMMA): the inputs are f32
// activations and this keeps the accumulation exactly f32. Portable to every
// RDNA (LDS 2×16×68 + 64×65 floats ≈ 25 KB).
#define HT 64
#define HK 16
extern "C" __global__ __launch_bounds__(256) void calib_hessian_outer_f32(
    const float* __restrict__ x,
    float* __restrict__ H,
    int N, int K
) {
    const int bi = blockIdx.y, bj = blockIdx.x;
    if (bj > bi) return;
    // +4 pad keeps each row 16-byte aligned for the float4 LDS accesses.
    __shared__ float As[HK][HT + 4]; // As[t][c] = x[n0+t, i0+c]
    __shared__ float Bs[HK][HT + 4]; // Bs[t][c] = x[n0+t, j0+c]
    __shared__ float Ts[HT][HT + 1]; // transpose stage for the mirror store
    const int tid = threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    const int i0 = bi * HT, j0 = bj * HT;
    const bool vec4 = (K & 3) == 0; // rows 16-byte aligned → float4 global loads
    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int c = 0; c < 4; c++) acc[r][c] = 0.0f;

    for (int n0 = 0; n0 < N; n0 += HK) {
        {
            // 16 rows × 64 cols per operand = one float4 per thread each.
            const int t = tid >> 4, c = (tid & 15) * 4;
            const int n = n0 + t;
            const float* row = x + (long long)n * K;
            float4 va = make_float4(0.f, 0.f, 0.f, 0.f), vb = va;
            if (n < N) {
                if (vec4 && i0 + c + 3 < K) {
                    va = *reinterpret_cast<const float4*>(row + i0 + c);
                } else {
                    va.x = i0 + c < K ? row[i0 + c] : 0.f;
                    va.y = i0 + c + 1 < K ? row[i0 + c + 1] : 0.f;
                    va.z = i0 + c + 2 < K ? row[i0 + c + 2] : 0.f;
                    va.w = i0 + c + 3 < K ? row[i0 + c + 3] : 0.f;
                }
                if (vec4 && j0 + c + 3 < K) {
                    vb = *reinterpret_cast<const float4*>(row + j0 + c);
                } else {
                    vb.x = j0 + c < K ? row[j0 + c] : 0.f;
                    vb.y = j0 + c + 1 < K ? row[j0 + c + 1] : 0.f;
                    vb.z = j0 + c + 2 < K ? row[j0 + c + 2] : 0.f;
                    vb.w = j0 + c + 3 < K ? row[j0 + c + 3] : 0.f;
                }
            }
            *reinterpret_cast<float4*>(&As[t][c]) = va;
            *reinterpret_cast<float4*>(&Bs[t][c]) = vb;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < HK; t++) {
            const float4 a = *reinterpret_cast<const float4*>(&As[t][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[t][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int c = 0; c < 4; c++) acc[r][c] += av[r] * bv[c];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; r++) {
        const int i = i0 + ty * 4 + r;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            const int j = j0 + tx * 4 + c;
            if (i < K && j < K) H[(long long)i * K + j] += acc[r][c];
        }
    }
    if (bi == bj) return;
    // Mirror: H[j, i] += acc. Stage the tile, then store it transposed so that
    // consecutive threads still hit consecutive addresses.
    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int c = 0; c < 4; c++) Ts[ty * 4 + r][tx * 4 + c] = acc[r][c];
    __syncthreads();
    for (int l = tid; l < HT * HT; l += 256) {
        const int jr = l / HT, ic = l % HT; // output row j0+jr, column i0+ic
        const int j = j0 + jr, i = i0 + ic;
        if (i < K && j < K) H[(long long)j * K + i] += Ts[ic][jr];
    }
}
#undef HT
#undef HK

// Tile for the remaining one-output-per-thread kernels below.
#define CALIB_TILE 16

// acc[c] += Σ_n w[n]·x[n,c]².  Per-row-weighted column sum-of-squares = the
// diagonal of the weighted Hessian (diag(H̄)). One thread per column.
extern "C" __global__ void calib_sumsq_weighted_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ acc,
    int N, int K
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float s = 0.0f;
    for (int n = 0; n < N; n++) {
        float v = x[(long long)n * K + c];
        s += w[n] * v * v;
    }
    acc[c] += s;
}

// w[n] += (1/K) Σ_c d[n,c]².  One thread per ROW (token); the inner loop walks
// the K columns. Used by GuidedQuant calibration to turn a linear's output-grad
// block d[N,K] (∂ℓ/∂z) into the per-token Fisher weight w[n] that reweights the
// Hessian. ADDS into w (caller-zeroed) so it can accumulate if needed; for the
// per-batch use the caller passes a fresh w.
extern "C" __global__ void calib_row_meansq_f32(
    const float* __restrict__ d,
    float* __restrict__ w,
    int N, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float s = 0.0f;
    for (int c = 0; c < K; c++) {
        float v = d[(long long)n * K + c];
        s += v * v;
    }
    w[n] += s / (float)K;
}

// H[i,j] += Σ_n w[n]·x[n,i]·x[n,j].  The per-row-weighted Hessian (GuidedQuant /
// empirical-Fisher): identical tiling to calib_hessian_outer_f32, but each
// rank-1 contribution x[n,:]x[n,:]ᵀ is scaled by the token weight w[n]. With
// w≡1 this reduces exactly to the unweighted outer product.
extern "C" __global__ void calib_hessian_outer_weighted_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ H,
    int N, int K
) {
    __shared__ float As[CALIB_TILE][CALIB_TILE];
    __shared__ float Bs[CALIB_TILE][CALIB_TILE];

    int i = blockIdx.y * CALIB_TILE + threadIdx.y;
    int j = blockIdx.x * CALIB_TILE + threadIdx.x;

    float acc = 0.0f;
    for (int n0 = 0; n0 < N; n0 += CALIB_TILE) {
        int load_i = blockIdx.y * CALIB_TILE + threadIdx.x;
        int load_j = blockIdx.x * CALIB_TILE + threadIdx.x;
        int rA = n0 + threadIdx.y;
        int rB = n0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (rA < N && load_i < K) ? x[(long long)rA * K + load_i] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (rB < N && load_j < K) ? x[(long long)rB * K + load_j] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < CALIB_TILE; t++) {
            int row = n0 + t;
            float wt = (row < N) ? w[row] : 0.0f;
            acc += wt * As[t][threadIdx.y] * Bs[t][threadIdx.x];
        }
        __syncthreads();
    }
    if (i < K && j < K) {
        H[(long long)i * K + j] += acc;
    }
}

// Per-channel activation SHAPE statistics, in one pass over the same staged rows.
//
// Everything the calibration captured until now was a second moment: Σx² per
// channel (imatrix) and Σxxᵀ (Hessian). Those measure channel ENERGY, which is
// what AWQ-style weight scaling wants, and they are the WRONG statistic for
// deciding anything about ACTIVATION quantization. Two channels with identical
// Σx² are indistinguishable in the imatrix and opposite in what 4-bit
// activations do to them: one whose mass is spread evenly quantizes cleanly,
// one whose mass sits in a single spike is destroyed. Second moments cannot tell
// them apart, so W4A4 had no measurement to design against.
//
// These four do, and they are all one fused pass over rows already staged:
//
//   acc[0,c] += Σ_n x[n,c]      first moment — asymmetry, i.e. whether a
//                               symmetric quantizer is even the right choice
//   acc[1,c] += Σ_n |x[n,c]|    L1; with Σx² gives a peakedness ratio that needs
//                               no fourth moment to be useful
//   acc[2,c] += Σ_n x[n,c]⁴     with Σx² gives kurtosis, THE heavy-tail signal
//   acc[3,c]  = max(acc, max|x|) range; with rms gives the crest factor, which
//                               is directly "how many bits does this channel
//                               need" — signed int4 has 15 levels, so a crest
//                               factor of 3 is comfortable and 30 clips badly
//
// f32 accumulation is deliberate even for Σx⁴, whose dynamic range is the worst
// of the four. These are corpus ESTIMATES whose sampling noise dwarfs f32
// rounding, and RDNA runs f64 at ~1:16 — per the repo's precision rule, spend
// width where the data needs it, and a calibration statistic does not.
//
// ADDs into its destination like the other two (max for the range row), so the
// caller accumulates across the corpus; the destination is caller-zeroed once.
// One thread owns a column, so the max needs no atomic.
extern "C" __global__ void calib_actstats_reduce_f32(
    const float* __restrict__ x,
    float* __restrict__ acc,   // [4, K]
    int N, int K
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    float s = 0.0f, sa = 0.0f, s4 = 0.0f, mx = 0.0f;
    for (int n = 0; n < N; n++) {
        const float v = x[(long long)n * K + c];
        const float a = fabsf(v);
        const float v2 = v * v;
        s  += v;
        sa += a;
        s4 += v2 * v2;
        mx = fmaxf(mx, a);
    }
    acc[c]             += s;
    acc[K + c]         += sa;
    acc[2 * K + c]     += s4;
    acc[3 * K + c]      = fmaxf(acc[3 * K + c], mx);
}

// Per-(token, group) crest factor — what the ACTUAL quantizer experiences.
//
// `calib_actstats_reduce_f32` reduces over tokens, so its crest is
// `max|x| over the WHOLE CORPUS / rms over the whole corpus`, per channel. That
// is not the quantizer's world. An Opus scale is chosen per (token, group of
// `group` channels), a far narrower window, and a channel whose magnitude drifts
// slowly across the corpus has a huge corpus-wide crest and a perfectly tame
// per-token one.
//
// The gap is not academic: the corpus-wide statistic reported crest 226 on
// Qwen3.8-27B down_proj, which against int8's 127 levels should be
// catastrophic — while that model serves coherently at W4A8 today. The
// statistic was wrong, not the model.
//
// So this reduces the other way round: for each (token, group) take
// `max|x|` and `rms` ACROSS THE GROUP's channels, form their ratio, and
// aggregate that over tokens.
//
//   acc[0, g] += Σ_tokens crest(t, g)      (÷ n_tokens at write time → mean)
//   acc[1, g]  = max_tokens crest(t, g)
//
// One wave per (token, group); the wave reduces `group` values. Cross-token
// aggregation needs atomics because many tokens land on the same group — the max
// uses an integer atomicMax on the float bit pattern, which is exact here
// because crest is non-negative and IEEE-754 orders non-negative floats
// identically to their unsigned bit patterns.
extern "C" __global__ void calib_group_crest_reduce_f32(
    const float* __restrict__ x,
    float* __restrict__ acc,   // [2, ng]
    int N, int K, int group
) {
    const int waves = blockDim.x >> 5;
    const int idx   = blockIdx.x * waves + (threadIdx.x >> 5);
    const int ng    = K / group;
    if (idx >= N * ng) return;
    const int n = idx / ng;
    const int g = idx - n * ng;
    const int lane = threadIdx.x & 31;

    const float* row = x + (long long)n * K + (long long)g * group;
    float mx = 0.0f, ss = 0.0f;
    for (int i = lane; i < group; i += 32) {
        const float v = row[i];
        mx = fmaxf(mx, fabsf(v));
        ss += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off));
        ss += __shfl_xor(ss, off);
    }
    if (lane == 0) {
        const float rms = sqrtf(ss / (float)group);
        const float crest = (rms > 1e-20f) ? (mx / rms) : 0.0f;
        atomicAdd(&acc[g], crest);
        atomicMax((unsigned int*)&acc[ng + g], __float_as_uint(crest));
    }
}
