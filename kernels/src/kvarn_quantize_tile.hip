// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

// KVarN tile quantizer (Phase D1 component #2 core): variance-normalize
// (log-domain Sinkhorn) + per-row 4-bit affine quantize + pack to the on-device
// KVarN record. One BLOCK per [r_dim × c_dim] tile. The tile stays in GLOBAL
// memory (re-read each Sinkhorn pass); only the small per-row/per-col scale
// arrays (and their exponentials) live in LDS — this avoids the gfx1103 large-LDS hang hazard while still
// being a register/wave-friendly reduction. Mirrors kvarn.rs::quantize_tile +
// pack_kvarn_tile (the CPU golden oracle); GPU uses f32 where CPU uses f64, so
// validate by dequant cos-sim, not bit-exact.
//
// Record layout (== pack_kvarn_tile_bits), `bits` per code, 8/bits codes/byte:
//   [ (r*c)/(8/bits) ]  packed q codes (LSB-first, row-major)
//   [ r_dim*2  ]   scale_abs[r] fp16
//   [ r_dim*2  ]   zp_abs[r]    fp16
//   [ c_dim*2  ]   s_col[c]     fp16
// Dequant: (q*scale_abs[r] + zp_abs[r]) * s_col[c].
//
// `bits` in {2,4,8}: codes/byte = 8/bits; qmax = 2^bits - 1. bits=4 is the
// legacy nibble layout. Constraints: c_dim*bits % 8 == 0 (each row owns whole
// bytes → the one-thread-per-row pack is race-free); c_dim <= 256, r_dim <= 512.
// Grid:[n_tiles], block:[256]. SINKHORN_ITERS matches kvarn.rs.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define KVARN_SINKHORN_ITERS 10
// Max r_dim (head_dim) supported: gemma4 global layers are head_dim 512, so the
// per-row LDS scale arrays must span up to 512 (c_dim = GROUP = 128 always fits).
// ~8 KB LDS total — well within budget; loops are bounded by r_dim/c_dim so the
// head_dim-256 path stays bit-identical.
#define KVARN_RMAX 512

__device__ __forceinline__ float kvarn_log_clamp(float x) {
    return fminf(fmaxf(x, -0.3f), 10.0f);
}

// One block per tile. Tile pointer = T + tile_idx * (r_dim*c_dim).
__launch_bounds__(256)
extern "C" __global__ void kvarn_quantize_tile(
    const float*  __restrict__ T,      // [n_tiles, r_dim*c_dim] f32 row-major tiles
    uint8_t*      __restrict__ REC,     // [n_tiles, record_bytes]
    int n_tiles, int r_dim, int c_dim, int record_bytes,
    int bits                            // per-code bits in {2,4,8}; 8/bits codes/byte
) {
    const float qmax = (float)((1 << bits) - 1);
    const int cpb = 8 / bits;           // codes per byte
    const int codemask = (1 << bits) - 1;
    const int t = blockIdx.x;
    if (t >= n_tiles) return;
    const int tid = threadIdx.x;
    const int nth = blockDim.x;
    const float* tile = T + (long long)t * r_dim * c_dim;
    uint8_t* rec = REC + (long long)t * record_bytes;

    __shared__ float lc[KVARN_RMAX];      // log_s_col[c]
    __shared__ float lr[KVARN_RMAX];      // log_s_row[r]
    __shared__ float blc[KVARN_RMAX];     // best log_s_col
    __shared__ float blr[KVARN_RMAX];     // best log_s_row
    // exp(-lc[c]) / exp(-lr[r]) at the current scales, computed once per
    // update where every element of a pass used to recompute them, and each
    // column's variance at the current scales (below).
    __shared__ float ec_s[KVARN_RMAX];
    __shared__ float er_s[KVARN_RMAX];
    __shared__ float cvar[KVARN_RMAX];
    // Standard deviations are >= 0, so their float bits order as ints: the
    // min/max reductions are LDS atomics (one barrier, not a tree of them).
    __shared__ int s_cmin, s_cmax, s_rmin, s_rmax;
    __shared__ float best_imb_s;

    for (int c = tid; c < c_dim; c += nth) { lc[c] = 0.0f; blc[c] = 0.0f; ec_s[c] = __expf(-0.0f); }
    for (int r = tid; r < r_dim; r += nth) { lr[r] = 0.0f; blr[r] = 0.0f; er_s[r] = __expf(-0.0f); }
    if (tid == 0) best_imb_s = 3.4e38f;
    __syncthreads();

    // Column c's variance down the rows of cur[r,c] = tile * exp(-lr) * exp(-lc).
    auto col_var = [&](int c) {
        float sum = 0.f, sq = 0.f;
        const float ec = ec_s[c];
        // Unrolled so a step's loads are issued together; the sums stay in order.
#pragma unroll 16
        for (int r = 0; r < r_dim; ++r) {
            float v = tile[r * c_dim + c] * er_s[r] * ec;
            sum += v; sq += v * v;
        }
        float n = (float)r_dim;
        return fmaxf(sq / n - (sum / n) * (sum / n), 0.f);
    };
    auto row_var = [&](int r) {
        float sum = 0.f, sq = 0.f;
        const float er = er_s[r];
        // Unrolled so a step's loads are issued together; the sums stay in order.
#pragma unroll 16
        for (int c = 0; c < c_dim; ++c) {
            float v = tile[r * c_dim + c] * er * ec_s[c];
            sum += v; sq += v * v;
        }
        float n = (float)c_dim;
        return fmaxf(sq / n - (sum / n) * (sum / n), 0.f);
    };

    for (int it = 0; it < KVARN_SINKHORN_ITERS; ++it) {
        // ── Column pass: std down rows of cur[r,c]. Past the first iteration
        // the previous one's imbalance pass already measured these variances
        // at these very scales.
        for (int c = tid; c < c_dim; c += nth) {
            const float var = it == 0 ? col_var(c) : cvar[c];
            float sd = fminf(fmaxf(sqrtf(var), 1e-3f), 1e3f);
            lc[c] = kvarn_log_clamp(lc[c] + __logf(sd));
            ec_s[c] = __expf(-lc[c]);
        }
        if (tid == 0) {
            s_cmin = s_rmin = __float_as_int(3.4e38f);
            s_cmax = s_rmax = 0;
        }
        __syncthreads();
        // ── Row pass: one thread per row, std across columns of cur[r,c].
        // Each row reads only its own er_s entry, so it may rewrite it here.
        for (int r = tid; r < r_dim; r += nth) {
            float sd = fminf(fmaxf(sqrtf(row_var(r)), 1e-3f), 1e3f);
            lr[r] = kvarn_log_clamp(lr[r] + __logf(sd));
            er_s[r] = __expf(-lr[r]);
        }
        __syncthreads();
        // ── Imbalance of candidate = col_max/col_min + row_max/row_min.
        for (int c = tid; c < c_dim; c += nth) {
            const float var = col_var(c);
            cvar[c] = var;
            const int sd = __float_as_int(sqrtf(var));
            atomicMin(&s_cmin, sd); atomicMax(&s_cmax, sd);
        }
        for (int r = tid; r < r_dim; r += nth) {
            const int sd = __float_as_int(sqrtf(row_var(r)));
            atomicMin(&s_rmin, sd); atomicMax(&s_rmax, sd);
        }
        __syncthreads();
        float imb = __int_as_float(s_cmax) / fmaxf(__int_as_float(s_cmin), 1e-8f)
                  + __int_as_float(s_rmax) / fmaxf(__int_as_float(s_rmin), 1e-8f);
        // Every thread must compare against the SAME best_imb_s before any of
        // them lowers it. Without this barrier thread 0 could store imb first; a
        // lagging wave then read imb < imb == false, skipped copying its rows'
        // scales into blr/blc, and quantized them with an older iteration's --
        // 3-4% of identical 256x128 tiles came out different from the rest.
        const bool better = imb < best_imb_s;
        __syncthreads();
        if (better) {
            if (tid == 0) best_imb_s = imb;
            for (int c = tid; c < c_dim; c += nth) blc[c] = lc[c];
            for (int r = tid; r < r_dim; r += nth) blr[r] = lr[r];
        }
        __syncthreads();
    }
    for (int c = tid; c < c_dim; c += nth) ec_s[c] = __expf(-blc[c]);
    __syncthreads();

    // ── Quantize using best scales: per-row `bits`-bit min/max of balanced tile.
    const int n = r_dim * c_dim;
    // cpb is a power of two (bits in {2,4,8}); shift+mask instead of a runtime
    // integer divide in the per-element loop below.
    const int cpb_shift = (bits == 8) ? 0 : ((bits == 4) ? 1 : 2);
    const int cpb_mask = cpb - 1;
    const int qbytes = (n + cpb - 1) / cpb;
    const int off_scale = qbytes;
    const int off_zp = off_scale + r_dim * 2;
    const int off_scol = off_zp + r_dim * 2;
    for (int r = tid; r < r_dim; r += nth) {
        float er = __expf(-blr[r]);
        float lo = 3.4e38f, hi = -3.4e38f;
        for (int c = 0; c < c_dim; ++c) {
            float v = tile[r * c_dim + c] * er * ec_s[c];
            lo = fminf(lo, v); hi = fmaxf(hi, v);
        }
        float scale = fmaxf((hi - lo) / qmax, 1e-8f);
        float s_row = __expf(blr[r]);
        // q codes for this row: c_dim*bits % 8 == 0 → each row owns whole bytes,
        // so this single-thread-per-row pack is race-free. LSB-first within byte.
        for (int c = 0; c < c_dim; ++c) {
            float v = tile[r * c_dim + c] * er * ec_s[c];
            int code = (int)(fminf(fmaxf(roundf((v - lo) / scale), 0.f), qmax));
            int gi = r * c_dim + c;
            int sub = gi & cpb_mask;
            uint8_t shifted = (uint8_t)((code & codemask) << (sub * bits));
            if (sub == 0) rec[gi >> cpb_shift] = shifted;   // first code in byte clears it
            else rec[gi >> cpb_shift] |= shifted;
        }
        __half sa = __float2half(scale * s_row);
        __half za = __float2half(lo * s_row);
        *(__half*)(rec + off_scale + r * 2) = sa;
        *(__half*)(rec + off_zp + r * 2) = za;
    }
    for (int c = tid; c < c_dim; c += nth) {
        *(__half*)(rec + off_scol + c * 2) = __float2half(__expf(blc[c]));
    }
}
