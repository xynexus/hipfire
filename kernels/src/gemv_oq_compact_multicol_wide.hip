// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

// WIDE-LOAD twin of `gemv_oq_compact_multicol`. Same contract, same output
// layout, same exact-integer-per-group scaling; what changes is the shape of
// BOTH memory streams.
//
// The narrow kernel is issue-bound, by its own diagnosis: per group-round only
// about 4 of ~32 memory instructions carry weights, so ~12% of issue slots move
// weight traffic and it sustains ~63 GB/s of a ~250 GB/s part. Widening the
// WEIGHT load alone does not fix that -- activations scale with weights, so the
// ratio is unchanged. Both sides have to widen together:
//
//   narrow: lane owns  8 weights   1 dword weight  + BC*2 dword activation
//   wide:   lane owns 32 weights   1 dwordx4 "     + BC*2 dwordx4 "
//
// Same instruction count per group-round, 4x the weights. That is the whole
// idea, and it is the shape `gemv_oq_compact_grouped_v3` already uses to reach
// ~239 GB/s on this same weight layout at B=1.
//
// Lane split follows v3: 8 lanes per group, so one wave32 covers FOUR groups per
// round and `ng % 4 == 0` is required (K % 1024 == 0). Callers fall back to the
// narrow kernel otherwise.
//
//   W  : compact SPLIT-PLANE blocks (all nibbles, then all [f16 scale][table])
//   Xq : [B, K] int8   Xs : [B, K/256] f32   Y : [B, M] f32

// Quant-basis contract: input activation `x` must already be rotated into the
// weights' quantization basis by the dispatch caller (rotate_x_*); a raw `x`
// runs but yields garbage. See kernels/AGENTS.md.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define OQCMW_MAX_B 32

static __device__ __forceinline__ int oqcmw_dot4_i8(int a, int b, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#endif
}

// Decode one nibble dword into two packed int8x4, MSB-safe sign extension.
// Identical to the narrow kernel's decode so the two agree bit-for-bit on the
// weight values.
static __device__ __forceinline__ void oqcmw_decode(uint32_t w, uint32_t* p0, uint32_t* p1) {
    const uint32_t lo4 = w & 0x0F0F0F0Fu;
    const uint32_t hi4 = (w >> 4) & 0x0F0F0F0Fu;
    uint32_t a = __builtin_amdgcn_perm(hi4, lo4, 0x05010400u);
    uint32_t b = __builtin_amdgcn_perm(hi4, lo4, 0x07030602u);
    a |= ((a >> 3) & 0x01010101u) * 0xF0u;
    b |= ((b >> 3) & 0x01010101u) * 0xF0u;
    *p0 = a;
    *p1 = b;
}

typedef unsigned oqcmw_v4u __attribute__((ext_vector_type(4)));

// One group-round's operands, loaded by `oqcmw_load` and consumed by the round's
// math. `xt` is this thread's share of the workgroup's activation tile (16 bytes
// per chunk), on its way to LDS.
template <int BC, int RW>
struct oqcmw_round {
    static constexpr int XCH = (4 * BC * 256 + 256 * 16 - 1) / (256 * 16);
    oqcmw_v4u xt[XCH];
    uint32_t wv[RW][4];
    float sw[RW];
    const uint8_t* table[RW];
    int oidx[RW];
    int oval[RW];
    float sx[BC];
};

struct oqcmw_src {
    const int8_t* Xq;
    const float* Xs;
    const uint8_t* const* n_row;
    const uint8_t* const* s_row;
    int K, ng, n_ov, side_stride, gir, lig;
};

template <int BC, int RW>
static __device__ __forceinline__ void oqcmw_load(oqcmw_round<BC, RW>& R, const oqcmw_src& s,
                                                  int g0) {
    const int gi = g0 + s.gir;
    #pragma unroll
    for (int c = 0; c < oqcmw_round<BC, RW>::XCH; ++c) {
        const int off = (threadIdx.x + c * 256) * 16;
        if (off < 4 * BC * 256) {
            const int gl = off / (BC * 256);
            const int rem = off - gl * (BC * 256);
            const int b = rem >> 8;
            const int byte = rem & 255;
            const int gsrc = g0 + gl;
            const int8_t* src = (gsrc < s.ng)
                ? s.Xq + (long long)b * s.K + (long long)gsrc * 256 + byte
                : s.Xq;
            R.xt[c] = *reinterpret_cast<const oqcmw_v4u*>(src);
        }
    }
    // 16 bytes = this lane's 32 weights, 16-byte aligned inside a 128-byte-aligned row.
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        __builtin_memcpy(R.wv[r], s.n_row[r] + (long long)gi * 128 + s.lig * 16, 16);
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const uint8_t* sb = s.s_row[r] + (long long)gi * s.side_stride;
        R.table[r] = sb + 2;
        R.sw[r] = (float)(*(const _Float16*)sb);
    }
    // Overlay: 8 lanes per group, so lane `lig` owns slot `lig`, exactly as v3
    // does. Branchless -- the inactive lanes multiply by zero.
    const bool has_ov = s.lig < s.n_ov;
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int oe = has_ov ? s.lig : 0;
        R.oidx[r] = (int)R.table[r][2 * oe];
        R.oval[r] = has_ov ? (int)(int8_t)R.table[r][2 * oe + 1] : 0;
    }
    #pragma unroll
    for (int b = 0; b < BC; ++b) R.sx[b] = s.Xs[(long long)b * s.ng + gi];
}

template <int BC, int RW>
static __device__ __forceinline__ void oqcmw_body(
    const uint8_t* __restrict__ W,
    const int8_t*  __restrict__ Xq,
    const float*   __restrict__ Xs,
    float*         __restrict__ Y,
    int M, int K, int block_stride
) {
    const int lane = threadIdx.x & 31;
    const int wpb  = blockDim.x >> 5;
    const int wid  = blockIdx.x * wpb + (threadIdx.x >> 5);
    const int nw   = gridDim.x * wpb;
    const int ng   = K / 256;
    const int n_ov = (block_stride - 130) >> 1;

    const int side_stride = block_stride - 128;
    const long long side_base = (long long)M * ng * 128LL;

    const int gir = lane >> 3;   // 0..3 — which of the four groups this round
    const int lig = lane & 7;    // 0..7 — which 32-weight chunk of that group
    const int elt = lig * 32;    // weight/activation offset inside the group

    // ACTIVATION TILE IN LDS. Every wave was re-loading the same activations
    // from global: at RW=3 a wave-round moves ~8 KB of activations against
    // ~1.5 KB of weights, and all 8 waves of a workgroup load the SAME bytes.
    // They are L2 hits, so this is not DRAM bandwidth -- it is that weight
    // traffic is a minority of the instruction stream. Staging the tile once per
    // workgroup divides the activation side by the wave count and lets weights
    // dominate, which is the only thing that can move a kernel already at
    // ~140 GB/s toward the ~250 GB/s ceiling.
    //
    // 4 groups in flight x BC columns x 256 bytes = 8 KB at BC=8, well inside
    // the 64 KB LDS.
    // SINGLE-BUFFERED on purpose. Double-buffering this tile — fill round g0+4
    // into a second half while computing g0, removing the fill/compute
    // serialisation — measured WORSE: verify 82.0ms against 80.2ms. The extra
    // 8 KB costs more in occupancy than the overlap recovers, so the barrier
    // stall was not what the remaining gap was made of. Tried, measured,
    // reverted; do not re-run it.
    __shared__ int8_t lds_x[4 * BC * 256];

    // The barriers below must be reached by every wave the same number of times,
    // so the row-block loop runs a UNIFORM trip count with bounds checks rather
    // than a grid-stride `row0 < M` test that different waves exit at different
    // times. A divergent __syncthreads() hangs the workgroup.
    const int total_blocks = (M + RW - 1) / RW;
    const int trips = (total_blocks + nw - 1) / nw;

    for (int t = 0; t < trips; ++t) {
        const int row0 = (wid + t * nw) * RW;
        const bool row_active = row0 < M;
        const uint8_t* n_row[RW];
        const uint8_t* s_row[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (row_active && row0 + r < M) ? (row0 + r) : (M - 1);
            n_row[r] = W + (long long)row * ng * 128LL;
            s_row[r] = W + side_base + (long long)row * ng * (long long)side_stride;
        }

        float facc[RW][BC];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int b = 0; b < BC; ++b) facc[r][b] = 0.0f;

        // EVERY GLOBAL LOAD OF A ROUND IS ISSUED TOGETHER -- the activation
        // tile's, the weights', their scales and overlay tables, the activation
        // scales -- and the tile reaches LDS through registers between two
        // LDS-only barriers, so a round exposes one memory latency, not two (the
        // tile used to be fetched after the first barrier and the weights after
        // the second, in lockstep across the workgroup). At up to 4 columns (8
        // with one row per wave) the NEXT round's loads are also issued before
        // this round's math, so they fly under it; wider, the second register
        // set costs more occupancy than it hides (cold, 3-row waves at 8
        // columns: 27B qkv 89.6% of 233 GB/s without it, 82.0% with). At
        // K = 2048 a wave's whole job is two rounds, so the latency it waits on
        // is most of its time. Same arithmetic in the same order: bit-identical.
        constexpr bool PIPE = BC <= 4 || (RW == 1 && BC <= 8);
        const oqcmw_src src{Xq, Xs, n_row, s_row, K, ng, n_ov, side_stride, gir, lig};
        oqcmw_round<BC, RW> cur, nxt;
        if constexpr (PIPE) oqcmw_load<BC, RW>(cur, src, 0);
        for (int g0 = 0; g0 < ng; g0 += 4) {
            if constexpr (!PIPE) oqcmw_load<BC, RW>(cur, src, g0);
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            #pragma unroll
            for (int c = 0; c < oqcmw_round<BC, RW>::XCH; ++c) {
                const int off = (threadIdx.x + c * 256) * 16;
                if (off < 4 * BC * 256) *reinterpret_cast<oqcmw_v4u*>(&lds_x[off]) = cur.xt[c];
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            if constexpr (PIPE) {
                if (g0 + 4 < ng) oqcmw_load<BC, RW>(nxt, src, g0 + 4);
            }

            uint32_t p[RW][8];
            #pragma unroll
            for (int r = 0; r < RW; ++r)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    oqcmw_decode(cur.wv[r][j], &p[r][2 * j], &p[r][2 * j + 1]);

            #pragma unroll
            for (int b = 0; b < BC; ++b) {
                const int8_t* xq = &lds_x[((gir * BC) + b) * 256];
                // 32 activations for this lane's 32 weights: two dwordx4.
                uint32_t xv[8];
                __builtin_memcpy(&xv[0], xq + elt, 16);
                __builtin_memcpy(&xv[4], xq + elt + 16, 16);
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    int acc = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc = oqcmw_dot4_i8((int)p[r][j], (int)xv[j], acc);
                    acc += cur.oval[r] * (int)xq[cur.oidx[r]];
                    for (int e = lig + 8; e < n_ov; e += 8) {
                        acc += (int)(int8_t)cur.table[r][2 * e + 1] * (int)xq[(int)cur.table[r][2 * e]];
                    }
                    facc[r][b] += (float)acc * cur.sw[r] * cur.sx[b];
                }
            }
            if constexpr (PIPE) cur = nxt;
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int b = 0; b < BC; ++b) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][b] += __shfl_xor(facc[r][b], off);
            }
        if (lane == 0 && row_active) {
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (row0 + r >= M) break;
                #pragma unroll
                for (int b = 0; b < BC; ++b)
                    Y[(long long)b * M + row0 + r] = facc[r][b];
            }
        }
    }
}

// SPLIT-K. For short-and-wide matrices (M = 5120: the out-projections and down at
// K = 4096..17408) a 3-row wave gives the GPU ~1700 waves, each walking a long
// serial chain of groups: the call is bound by how few waves are waiting on
// memory, the same limit `gemv_oq_compact_grouped_v3_splitk` lifts for decode.
// Here the S waves of a row-set each take a contiguous ng/S slice of the
// groups; the workgroup stages S activation tiles per round (one per slice) so
// the LDS sharing of the unsplit body survives; the slices are summed low-to-high
// through LDS at the end. Inner arithmetic is the unsplit body's; only the group
// association differs (as decode's split-K). Slices are whole 4-group rounds,
// ceil(rounds / S) each, so the last slice may be one round short (it idles
// through that round's barriers): ng % 4 == 0 is the only shape constraint.
template <int BC, int RW, int S>
static __device__ __forceinline__ void oqcmw_body_split(
    const uint8_t* __restrict__ W,
    const int8_t*  __restrict__ Xq,
    const float*   __restrict__ Xs,
    float*         __restrict__ Y,
    int M, int K, int block_stride
) {
    constexpr int WPB = 8;               // waves per workgroup (256 threads)
    constexpr int SETS = WPB / S;        // row-sets per workgroup
    constexpr int TILE = 4 * BC * 256;   // one slice's staged activations
    constexpr int XCH = (TILE * S + 256 * 16 - 1) / (256 * 16);
    const int lane = threadIdx.x & 31;
    const int wig  = threadIdx.x >> 5;
    const int set  = wig / S;
    const int sl   = wig % S;
    const int ng   = K / 256;
    const int rounds = ng >> 2;          // 4 groups per round
    const int rps  = (rounds + S - 1) / S;  // rounds per slice (last may be short)
    const int n_ov = (block_stride - 130) >> 1;
    const int side_stride = block_stride - 128;
    const long long side_base = (long long)M * ng * 128LL;
    const int gir = lane >> 3;
    const int lig = lane & 7;
    const int elt = lig * 32;

    __shared__ int8_t lds_x[S * TILE];
    __shared__ float part[WPB][RW * BC];

    const int rows_per_wg = SETS * RW;
    const int total_wg = (M + rows_per_wg - 1) / rows_per_wg;
    const int trips = (total_wg + gridDim.x - 1) / gridDim.x;

    for (int t = 0; t < trips; ++t) {
        const int row0 = (blockIdx.x + t * gridDim.x) * rows_per_wg + set * RW;
        const bool row_active = row0 < M;
        const uint8_t* n_row[RW];
        const uint8_t* s_row[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (row_active && row0 + r < M) ? (row0 + r) : (M - 1);
            n_row[r] = W + (long long)row * ng * 128LL;
            s_row[r] = W + side_base + (long long)row * ng * (long long)side_stride;
        }
        float facc[RW][BC];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int b = 0; b < BC; ++b) facc[r][b] = 0.0f;

        for (int rr = 0; rr < rps; ++rr) {
            // Activation tiles for all S slices, staged cooperatively.
            oqcmw_v4u xt[XCH];
            #pragma unroll
            for (int c = 0; c < XCH; ++c) {
                const int off = (threadIdx.x + c * 256) * 16;
                if (off < S * TILE) {
                    const int ts = off / TILE;
                    const int rem0 = off - ts * TILE;
                    const int gl = rem0 / (BC * 256);
                    const int rem = rem0 - gl * (BC * 256);
                    const int b = rem >> 8;
                    const int byte = rem & 255;
                    const int tr = ts * rps + rr;
                    const int gsrc = (tr < rounds ? tr : 0) * 4 + gl;
                    xt[c] = *reinterpret_cast<const oqcmw_v4u*>(
                        Xq + (long long)b * K + (long long)gsrc * 256 + byte);
                }
            }
            const int my_round = sl * rps + rr;
            const bool live = my_round < rounds;   // wave-uniform
            const int gi = (live ? my_round : 0) * 4 + gir;
            uint32_t wv[RW][4];
            float sw[RW];
            const uint8_t* table[RW];
            int oidx[RW], oval[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r)
                __builtin_memcpy(wv[r], n_row[r] + (long long)gi * 128 + lig * 16, 16);
            const bool has_ov = lig < n_ov;
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const uint8_t* sb = s_row[r] + (long long)gi * side_stride;
                table[r] = sb + 2;
                sw[r] = (float)(*(const _Float16*)sb);
                const int oe = has_ov ? lig : 0;
                oidx[r] = (int)table[r][2 * oe];
                oval[r] = has_ov ? (int)(int8_t)table[r][2 * oe + 1] : 0;
            }
            float sx[BC];
            #pragma unroll
            for (int b = 0; b < BC; ++b) sx[b] = Xs[(long long)b * ng + gi];

            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
            #pragma unroll
            for (int c = 0; c < XCH; ++c) {
                const int off = (threadIdx.x + c * 256) * 16;
                if (off < S * TILE) *reinterpret_cast<oqcmw_v4u*>(&lds_x[off]) = xt[c];
            }
            asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

            if (!live) continue;   // after both barriers: no divergence across them
            uint32_t p[RW][8];
            #pragma unroll
            for (int r = 0; r < RW; ++r)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    oqcmw_decode(wv[r][j], &p[r][2 * j], &p[r][2 * j + 1]);
            #pragma unroll
            for (int b = 0; b < BC; ++b) {
                const int8_t* xq = &lds_x[sl * TILE + ((gir * BC) + b) * 256];
                uint32_t xv[8];
                __builtin_memcpy(&xv[0], xq + elt, 16);
                __builtin_memcpy(&xv[4], xq + elt + 16, 16);
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    int acc = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc = oqcmw_dot4_i8((int)p[r][j], (int)xv[j], acc);
                    acc += oval[r] * (int)xq[oidx[r]];
                    for (int e = lig + 8; e < n_ov; e += 8)
                        acc += (int)(int8_t)table[r][2 * e + 1] * (int)xq[(int)table[r][2 * e]];
                    facc[r][b] += (float)acc * sw[r] * sx[b];
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int b = 0; b < BC; ++b) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    facc[r][b] += __shfl_xor(facc[r][b], off);
            }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < RW; ++r)
                #pragma unroll
                for (int b = 0; b < BC; ++b) part[wig][r * BC + b] = facc[r][b];
        }
        __syncthreads();
        // Slice 0's wave folds the S partials low-to-high, one (row, column) per lane.
        if (sl == 0 && row_active) {
            for (int i = lane; i < RW * BC; i += 32) {
                const int r = i / BC;
                const int b = i - r * BC;
                if (row0 + r < M) {
                    float v = 0.0f;
                    #pragma unroll
                    for (int s2 = 0; s2 < S; ++s2) v += part[set * S + s2][i];
                    Y[(long long)b * M + row0 + r] = v;
                }
            }
        }
        __syncthreads();
    }
}

#define OQCMW_ENTRY_SPLIT(N, S)                                                \
    __launch_bounds__(256) extern "C" __global__                               \
    void gemv_oq_compact_multicol_w##N##_s##S(                                 \
        const uint8_t* __restrict__ W, const int8_t* __restrict__ Xq,          \
        const float* __restrict__ Xs, float* __restrict__ Y,                   \
        int M, int K, int B, int block_stride                                  \
    ) { (void)B; oqcmw_body_split<N, 3, S>(W, Xq, Xs, Y, M, K, block_stride); }

// Only the measured winner ships. gfx1151, cold weights, n_out 3, B=8, % of
// 233 GB/s, split 1 / 2 / 4:
//     out-proj 5120x6144    72 / 81 / 61      (FA o_proj, DeltaNet out_proj)
//     out-proj 5120x4096    47 / 67 / 63
//     down     5120x17408   86 / 88 / 86      (17 rounds: already enough work)
//     gate/up 17408x5120    94 / 91 / 46      (tall: the extra LDS tiles cost)
// B=16 gains nothing at any split (every shape 44-69%: a different limit), and
// B<=4 at these M takes the one-row-per-wave entry instead.
OQCMW_ENTRY_SPLIT(8, 2)

#define OQCMW_ENTRY(N)                                                         \
    __launch_bounds__(256) extern "C" __global__                               \
    void gemv_oq_compact_multicol_w##N(                                        \
        const uint8_t* __restrict__ W, const int8_t* __restrict__ Xq,          \
        const float* __restrict__ Xs, float* __restrict__ Y,                   \
        int M, int K, int B, int block_stride                                  \
    ) { (void)B; oqcmw_body<N, (N <= 16 ? 3 : 2)>(W, Xq, Xs, Y, M, K, block_stride); }

// ONE ROW PER WAVE, for calls with too few waves to keep loads in flight: a
// 3-row wave at 1-4 columns does little math per byte, so the call is bounded by
// how many waves are waiting on memory, and 2048-row wo at 3 rows gives the whole
// GPU ~680 waves. Per-row arithmetic does not depend on RW: bit-identical. The
// dispatch rule is in `Gpu::gemv_oq_compact_multicol`.
#define OQCMW_ENTRY_R1(N)                                                      \
    __launch_bounds__(256) extern "C" __global__                               \
    void gemv_oq_compact_multicol_w##N##_r1(                                   \
        const uint8_t* __restrict__ W, const int8_t* __restrict__ Xq,          \
        const float* __restrict__ Xs, float* __restrict__ Y,                   \
        int M, int K, int B, int block_stride                                  \
    ) { (void)B; oqcmw_body<N, 1>(W, Xq, Xs, Y, M, K, block_stride); }

OQCMW_ENTRY_R1(1) OQCMW_ENTRY_R1(2) OQCMW_ENTRY_R1(3) OQCMW_ENTRY_R1(4)
OQCMW_ENTRY_R1(5) OQCMW_ENTRY_R1(6) OQCMW_ENTRY_R1(7) OQCMW_ENTRY_R1(8)

OQCMW_ENTRY(1)  OQCMW_ENTRY(2)  OQCMW_ENTRY(3)  OQCMW_ENTRY(4)
OQCMW_ENTRY(5)  OQCMW_ENTRY(6)  OQCMW_ENTRY(7)  OQCMW_ENTRY(8)
OQCMW_ENTRY(9)  OQCMW_ENTRY(10) OQCMW_ENTRY(11) OQCMW_ENTRY(12)
OQCMW_ENTRY(13) OQCMW_ENTRY(14) OQCMW_ENTRY(15) OQCMW_ENTRY(16)
// 17..32 for tree verify; see the narrow kernel's note. RW=2 past 16, chosen by
// MEASUREMENT not by counting registers — the register argument said 1 and that
// was 2.6x slower. gate/up [17408,5120], weight bytes constant at 45.2 MiB:
//
//     B      RW=1      RW=2      RW=3
//     17    1.032ms   0.390ms   0.549ms
//     24    1.458     0.533     0.958
//     32    1.942     0.735     2.446
//
// RW=1 starves each wave of row-level reuse of the staged activation tile; RW=3
// spills past B=24. 2 is the knee at every width above 16.
OQCMW_ENTRY(17) OQCMW_ENTRY(18) OQCMW_ENTRY(19) OQCMW_ENTRY(20)
OQCMW_ENTRY(21) OQCMW_ENTRY(22) OQCMW_ENTRY(23) OQCMW_ENTRY(24)
OQCMW_ENTRY(25) OQCMW_ENTRY(26) OQCMW_ENTRY(27) OQCMW_ENTRY(28)
OQCMW_ENTRY(29) OQCMW_ENTRY(30) OQCMW_ENTRY(31) OQCMW_ENTRY(32)
