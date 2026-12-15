// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Nick Woolmer
// hipfire — see LICENSE and NOTICE in the project root.

#include <hip/hip_runtime.h>

// GPU top-K, last two passes of the two-stage lm_head, over the `stats` buffer
// [0, nbins) histogram | ~min key | max key | write cursor | threshold (u32 keys).
//
// lmhead_coarse_tau (one wave): scan the bins top-down to the threshold, on the
// device, so the top-K needs no host round trip. It stops at the first bin where
// the running count reaches `kk`, or BEFORE a bin that would take it past `cap`
// (the top bin always stands). Every kept key is above every dropped one, so the
// shortlist always holds the coarse argmax; in practice it reaches `kk` long
// before `cap`.
//
// lmhead_coarse_compact: stream-compact the row indices whose key >= threshold
// into `idx` (at most `cap`; the caller fills `idx` with 0xFFFFFFFF sentinels,
// which the fine gathers skip). Order is arbitrary.
__device__ __forceinline__ unsigned int zmk_mono_c(float f) {
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

extern "C" __global__ void lmhead_coarse_tau(
    unsigned int* __restrict__ stats, int nbins, int kk, int cap
) {
    const int lane = threadIdx.x;  // 32 lanes; nbins a multiple of 32
    unsigned int cum = 0;
    int boundary = 0;
    for (int base = nbins - 32; base >= 0; base -= 32) {
        const int b = base + 31 - lane;  // lane 0 = the chunk's highest bin
        unsigned int p = stats[b];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned int n = __shfl_up(p, off, 32);
            if (lane >= off) p += n;
        }
        const unsigned int tot = cum + p;
        const bool over = tot > (unsigned int)cap, reach = tot >= (unsigned int)kk;
        const unsigned long long hit = __ballot(over || reach);
        if (hit) {
            const int f = __ffsll((long long)hit) - 1;
            const bool f_over = __shfl(over ? 1 : 0, f, 32) != 0;
            const int bf = base + 31 - f;
            boundary = (f_over && bf != nbins - 1) ? bf + 1 : bf;
            break;
        }
        cum += __shfl(p, 31, 32);
    }
    if (lane == 0) {
        const unsigned int lo = ~stats[nbins], hi = stats[nbins + 1];
        const unsigned long long range = (unsigned long long)hi - (unsigned long long)lo + 1ull;
        stats[nbins + 3] =
            (unsigned int)((unsigned long long)lo + (unsigned long long)boundary * range / (unsigned long long)nbins);
    }
}

extern "C" __global__ void lmhead_coarse_compact(
    const float* __restrict__ coarse, int V, unsigned int* __restrict__ stats, int nbins,
    unsigned int* __restrict__ idx, int cap
) {
    const unsigned int tau = stats[nbins + 3];
    unsigned int* counter = &stats[nbins + 2];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += gridDim.x * blockDim.x) {
        if (zmk_mono_c(coarse[i]) >= tau) {
            unsigned int p = atomicAdd(counter, 1u);
            if (p < (unsigned int)cap) idx[p] = (unsigned int)i;
        }
    }
}
