// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Chunked gated DeltaNet for batched prefill on RDNA3 WMMA (gfx11 wave32
// fragment layout). Same recurrence as gated_delta_net_f32 (`hipfire_rdna::
// gdn_chunk` has the derivation and the f64 reference); C tokens per step:
//
//   L      = inclusive cumsum of the log-gate over the chunk
//   A[t,s] = b_t e^{L_t-L_s} (k_t . k_s)          s < t
//   T      = (I + A)^-1                           (independent of S)
//   B      = diag(b) (V - diag(e^L) K S^T)
//   U      = T B
//   O      = diag(e^L) Q S^T + P U,   P[t,s] = e^{L_t-L_s} (q_t . k_s), s <= t
//   S'     = e^{L_C} S + U^T diag(e^{L_C-L_t}) K
//
// Work split. Every term that involves S is independent per value row, so each
// wave owns 16 value rows: it keeps that slice of S^T (128 x 16, f32) in WMMA
// accumulators for the whole call and runs X, Y, B, U, O and the state update
// entirely in registers. An accumulator tile becomes the next product's B
// operand in-register (`acc_to_b`: one permlanex16 swap of row halves), so the
// state-dependent chain has no LDS round trip and no barrier.
//
// The per-head terms that do not involve S (staging q/k as f16, KK^T, QK^T,
// the C x C triangular solve) are shared through LDS and run one chunk ahead,
// double-buffered, so each chunk costs two barriers and the solve overlaps the
// chain. Global loads (q/k two chunks ahead, v one ahead) are issued early and
// consumed later.
//
// q/k may be the raw conv output with fewer heads (`ratio` value heads per key
// head, kh = h / ratio): with `normalize` the kernel applies the L2 norm (and
// q_scale) itself, matching fused_qk_l2_norm_scale_interleave_f32_batched.
//
// With `normed` non-null (and one workgroup per head) the output is fused with
// gated_norm_f32: normed = rmsnorm(o) * norm_w * silu(z), and `out` is unused.
//
// Layout: q,k [n][qk_heads][128]; v,out,z,normed [n][n_heads][128]; gate,beta [n][n_heads];
// state [n_heads][128 (v)][128 (k)]. grid = n_heads * 128/(16*NW), block = 32*NW.

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 gdnw_half16 __attribute__((ext_vector_type(16)));
typedef float gdnw_float8 __attribute__((ext_vector_type(8)));

#define GDNW_HD 128
#define GDNW_LDK (GDNW_HD + 8)

#define GDNW_MMA(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((a), (b), (c))

__device__ __forceinline__ gdnw_half16 gdnw_ld16(const _Float16* p) {
    gdnw_half16 r;
    const uint4 a = ((const uint4*)p)[0];
    const uint4 b = ((const uint4*)p)[1];
    __builtin_memcpy(&r, &a, 16);
    __builtin_memcpy((char*)&r + 16, &b, 16);
    return r;
}

__device__ __forceinline__ uint32_t gdnw_pk(float a, float b) {
    _Float16 x = (_Float16)a, y = (_Float16)b;
    uint16_t ux, uy;
    __builtin_memcpy(&ux, &x, 2);
    __builtin_memcpy(&uy, &y, 2);
    return (uint32_t)ux | ((uint32_t)uy << 16);
}

// Accumulator tile M (lane holds column lo, rows 2j+hi) -> B operand of M
// (lane holds column lo, all 16 rows in order; both half-waves identical).
__device__ __forceinline__ gdnw_half16 acc_to_b(const gdnw_float8& a, int hi) {
    uint32_t own[4], oth[4], o[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        own[i] = gdnw_pk(a[2 * i], a[2 * i + 1]);
        oth[i] = __builtin_amdgcn_permlanex16(own[i], own[i], 0x76543210u, 0xfedcba98u,
                                              false, false);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // even rows come from the hi=0 half, odd rows from the hi=1 half
        const uint32_t ev = hi ? oth[i] : own[i];
        const uint32_t od = hi ? own[i] : oth[i];
        o[2 * i] = (ev & 0xffffu) | (od << 16);
        o[2 * i + 1] = (ev >> 16) | (od & 0xffff0000u);
    }
    gdnw_half16 r;
    __builtin_memcpy(&r, o, 32);
    return r;
}

template <int C, int NW>
__device__ __forceinline__ void gdn_chunk_wmma_body(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate,
    const float* __restrict__ beta, float* __restrict__ state,
    float* __restrict__ out, int n_tokens, int n_heads, int qk_heads,
    int ratio, int normalize, float q_scale, float eps,
    const float* __restrict__ z, const float* __restrict__ norm_w, float norm_eps,
    float* __restrict__ normed)
{
    constexpr int HD = GDNW_HD, LDK = GDNW_LDK;
    constexpr int LDC = C + 8, LDA = C + 1;
    constexpr int VT = 16 * NW, NVT = HD / VT;
    constexpr int TB = C / 16, CB = HD / 16;
    constexpr int TPW = (C + NW - 1) / NW;   // staged tokens per wave
    constexpr int NJOB = TB * (TB + 1);      // lower KK^T and QK^T tiles
    static_assert(C % 16 == 0 && C <= 32, "gate scan uses one lane per token");
    // C = 32 double-buffered needs 70 KB of LDS (limit 64 KB): C = 16 only for now.

    __shared__ _Float16 Ks[2][C * LDK];
    __shared__ _Float16 Qs[2][C * LDK];
    __shared__ _Float16 Kt[2][HD * LDC];
    __shared__ _Float16 Ts[2][C * LDC];
    __shared__ _Float16 Ps[2][C * LDC];
    __shared__ float Af[C * LDA];
    __shared__ float Ls[2][C], eLs[2][C], gams[2][C], bls[2][C];
    __shared__ float red[NW][C];   // fused gated norm: per-wave sum of squares

    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int h = blockIdx.x / NVT;
    const int rw = (blockIdx.x % NVT) * VT + wave * 16;   // this wave's value rows
    const int kh = h / ratio;
    const long long qk_stride = (long long)qk_heads * HD;
    const long long v_stride = (long long)n_heads * HD;
    const int n_chunks = (n_tokens + C - 1) / C;
    // Fused gated RMSNorm (gated_norm_f32) needs the whole head in this
    // workgroup: NVT == 1. Otherwise `normed` is null and `out` is written.
    const bool fuse = NVT == 1 && normed != nullptr;

    // ---- shared-prep helpers (all take the lane index opaquely; see below)
    // q/k rows of chunk c -> registers (issued early, consumed by stage_write)
    auto stage_load = [&](int c, int ln, float4* k4, float4* q4, float& g, float& b) {
#pragma unroll
        for (int u = 0; u < TPW; ++u) {
            const int t = wave + u * NW, tg = c * C + t;
            k4[u] = q4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < C && tg < n_tokens) {
                k4[u] = *(const float4*)(k + tg * qk_stride + kh * HD + ln * 4);
                q4[u] = *(const float4*)(q + tg * qk_stride + kh * HD + ln * 4);
            }
        }
        g = b = 0.f;
        if (wave == 0 && ln < C && c * C + ln < n_tokens) {
            g = gate[(long long)(c * C + ln) * n_heads + h];
            b = beta[(long long)(c * C + ln) * n_heads + h];
        }
    };
    auto stage_write = [&](int p, int ln, const float4* k4, const float4* q4, float g, float b) {
#pragma unroll
        for (int u = 0; u < TPW; ++u) {
            const int t = wave + u * NW;
            if (t >= C) break;
            float kq[4] = {k4[u].x, k4[u].y, k4[u].z, k4[u].w};
            float qq[4] = {q4[u].x, q4[u].y, q4[u].z, q4[u].w};
            if (normalize) {
                float sk = 0.f, sq = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) { sk += kq[i] * kq[i]; sq += qq[i] * qq[i]; }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    sk += __shfl_xor(sk, o);
                    sq += __shfl_xor(sq, o);
                }
                const float ik = rsqrtf(sk + eps), iq = rsqrtf(sq + eps) * q_scale;
#pragma unroll
                for (int i = 0; i < 4; ++i) { kq[i] *= ik; qq[i] *= iq; }
            }
            *(uint2*)&Ks[p][t * LDK + ln * 4] = make_uint2(gdnw_pk(kq[0], kq[1]), gdnw_pk(kq[2], kq[3]));
            *(uint2*)&Qs[p][t * LDK + ln * 4] = make_uint2(gdnw_pk(qq[0], qq[1]), gdnw_pk(qq[2], qq[3]));
#pragma unroll
            for (int i = 0; i < 4; ++i) Kt[p][(ln * 4 + i) * LDC + t] = (_Float16)kq[i];
        }
        if (wave == 0) {
            float L = g;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float nb = __shfl_up(L, o);
                if (ln >= o) L += nb;
            }
            const float LC = __shfl(L, C - 1);
            if (ln < C) {
                Ls[p][ln] = L;
                bls[p][ln] = b;
                eLs[p][ln] = expf(L);
                gams[p][ln] = expf(LC - L);
            }
        }
    };
    // KK^T -> A (f32, strictly lower), QK^T -> P (f16, lower incl. diagonal)
    auto kkqk = [&](int p, int ln) {
        const int lo = ln & 15, hi = ln >> 4;
        for (int job = wave; job < NJOB; job += NW) {
            const bool is_q = job & 1;
            int tb = 0, sb = job >> 1;
            while (sb > tb) { sb -= tb + 1; ++tb; }
            const _Float16* Am = is_q ? Qs[p] : Ks[p];
            gdnw_float8 acc = {};
#pragma unroll 4
            for (int k0 = 0; k0 < HD; k0 += 16)
                acc = GDNW_MMA(gdnw_ld16(&Am[(tb * 16 + lo) * LDK + k0]),
                               gdnw_ld16(&Ks[p][(sb * 16 + lo) * LDK + k0]), acc);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int t = tb * 16 + 2 * j + hi, s = sb * 16 + lo;
                const float d = s <= t ? expf(Ls[p][t] - Ls[p][s]) : 0.f;
                if (is_q) Ps[p][t * LDC + s] = (_Float16)(d * acc[j]);
                else Af[t * LDA + s] = s < t ? bls[p][t] * d * acc[j] : 0.f;
            }
        }
    };
    // (I + A) T = I by forward substitution, one column per lane of the last wave.
    auto tsolve = [&](int p, int ln) {
        if (wave != NW - 1 || ln >= C) return;
        float Tc[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            float acc = t == ln ? 1.f : 0.f;
#pragma unroll
            for (int s = 0; s < t; ++s) acc -= Af[t * LDA + s] * Tc[s];
            Tc[t] = acc;
            Ts[p][t * LDC + ln] = (_Float16)acc;
        }
    };

    // ---- this wave's slice of S^T: ST[cb] rows c = cb*16 + 2j + hi, column r = rw + lo
    gdnw_float8 ST[CB];
    {
        const int lo = lane & 15, hi = lane >> 4;
        const float* Sg = state + (long long)h * HD * HD + (long long)(rw + lo) * HD;
#pragma unroll
        for (int cb = 0; cb < CB; ++cb)
#pragma unroll
            for (int j = 0; j < 8; ++j) ST[cb][j] = Sg[cb * 16 + 2 * j + hi];
    }

    float4 k4[TPW], q4[TPW];
    float gq, bq;
    float vpre[TB][8];
    auto v_load = [&](int c, int ln) {
        const int lo = ln & 15, hi = ln >> 4;
#pragma unroll
        for (int tb = 0; tb < TB; ++tb)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tg = c * C + tb * 16 + 2 * j + hi;
                vpre[tb][j] = tg < n_tokens ? v[tg * v_stride + h * HD + rw + lo] : 0.f;
            }
    };

    // prologue: stage chunks 0 and 1, prep chunk 0 fully
    stage_load(0, lane, k4, q4, gq, bq);
    stage_write(0, lane, k4, q4, gq, bq);
    __syncthreads();
    if (n_chunks > 1) stage_load(1, lane, k4, q4, gq, bq);
    kkqk(0, lane);
    v_load(0, lane);
    if (n_chunks > 1) stage_write(1, lane, k4, q4, gq, bq);
    __syncthreads();
    tsolve(0, lane);
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        // Opaque per iteration: otherwise every lane-derived address below is
        // hoisted out of the loop and held live (VGPR spills).
        int ln = lane;
        asm volatile("" : "+v"(ln));
        const int lo = ln & 15, hi = ln >> 4;
        const int p = c & 1;
        const bool more1 = c + 1 < n_chunks, more2 = c + 2 < n_chunks;
        if (more2) stage_load(c + 2, ln, k4, q4, gq, bq);

        float zc[TB][8];
        if (fuse) {
#pragma unroll
            for (int tb = 0; tb < TB; ++tb)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tg = c * C + tb * 16 + 2 * j + hi;
                    zc[tb][j] = tg < n_tokens ? z[tg * v_stride + h * HD + rw + lo] : 0.f;
                }
        }

        // ===== phase A: the S chain for chunk c (wave-local), KK/QK for c+1
        float vcur[TB][8];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb)
#pragma unroll
            for (int j = 0; j < 8; ++j) vcur[tb][j] = vpre[tb][j];
        if (more1) v_load(c + 1, ln);

        gdnw_float8 X[TB], Y[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) X[tb] = Y[tb] = gdnw_float8{};
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            const gdnw_half16 sb = acc_to_b(ST[cb], hi);
#pragma unroll
            for (int tb = 0; tb < TB; ++tb) {
                X[tb] = GDNW_MMA(gdnw_ld16(&Ks[p][(tb * 16 + lo) * LDK + cb * 16]), sb, X[tb]);
                Y[tb] = GDNW_MMA(gdnw_ld16(&Qs[p][(tb * 16 + lo) * LDK + cb * 16]), sb, Y[tb]);
            }
        }
        // B = b (v - e^L X), then U = T B (T lower triangular)
        gdnw_half16 Bb[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            gdnw_float8 bm;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int t = tb * 16 + 2 * j + hi;
                bm[j] = bls[p][t] * (vcur[tb][j] - eLs[p][t] * X[tb][j]);
            }
            Bb[tb] = acc_to_b(bm, hi);
        }
        gdnw_half16 Ub[TB], Gb[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            gdnw_float8 u = {};
#pragma unroll
            for (int sb = 0; sb <= tb; ++sb)
                u = GDNW_MMA(gdnw_ld16(&Ts[p][(tb * 16 + lo) * LDC + sb * 16]), Bb[sb], u);
            Ub[tb] = acc_to_b(u, hi);
            gdnw_float8 gu;
#pragma unroll
            for (int j = 0; j < 8; ++j) gu[j] = gams[p][tb * 16 + 2 * j + hi] * u[j];
            Gb[tb] = acc_to_b(gu, hi);
        }
        // O = e^L Y + P U
        gdnw_float8 O[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            gdnw_float8& o = O[tb];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j] = eLs[p][tb * 16 + 2 * j + hi] * Y[tb][j];
#pragma unroll
            for (int sb = 0; sb <= tb; ++sb)
                o = GDNW_MMA(gdnw_ld16(&Ps[p][(tb * 16 + lo) * LDC + sb * 16]), Ub[sb], o);
            if (fuse) {
                // this wave's 16 columns of each token's sum of squares
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float sq = o[j] * o[j];
#pragma unroll
                    for (int m = 1; m < 16; m <<= 1) sq += __shfl_xor(sq, m, 16);
                    if (lo == 0) red[wave][tb * 16 + 2 * j + hi] = sq;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tg = c * C + tb * 16 + 2 * j + hi;
                    if (tg < n_tokens) out[tg * v_stride + h * HD + rw + lo] = o[j];
                }
            }
        }
        // S^T = e^{L_C} S^T + K^T (gamma U)
        const float eLC = eLs[p][C - 1];
#pragma unroll
        for (int cb = 0; cb < CB; ++cb) {
            gdnw_float8 s = ST[cb] * eLC;
#pragma unroll
            for (int tb = 0; tb < TB; ++tb)
                s = GDNW_MMA(gdnw_ld16(&Kt[p][(cb * 16 + lo) * LDC + tb * 16]), Gb[tb], s);
            ST[cb] = s;
        }
        if (more1) kkqk(p ^ 1, ln);
        __syncthreads();

        // ===== phase B: solve T for c+1, stage chunk c+2 into the buffers c used
        if (fuse) {
            const float w = norm_w[rw + lo];
#pragma unroll
            for (int tb = 0; tb < TB; ++tb)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int t = tb * 16 + 2 * j + hi, tg = c * C + t;
                    float ss = 0.f;
#pragma unroll
                    for (int w2 = 0; w2 < NW; ++w2) ss += red[w2][t];
                    const float zz = zc[tb][j];
                    const float val = O[tb][j] * rsqrtf(ss / (float)HD + norm_eps) * w
                                    * (zz / (1.0f + expf(-zz)));
                    if (tg < n_tokens) normed[tg * v_stride + h * HD + rw + lo] = val;
                }
        }
        if (more1) tsolve(p ^ 1, ln);
        if (more2) stage_write(p, ln, k4, q4, gq, bq);
        __syncthreads();
    }

    {
        const int lo = lane & 15, hi = lane >> 4;
        float* Sg = state + (long long)h * HD * HD + (long long)(rw + lo) * HD;
#pragma unroll
        for (int cb = 0; cb < CB; ++cb)
#pragma unroll
            for (int j = 0; j < 8; ++j) Sg[cb * 16 + 2 * j + hi] = ST[cb][j];
    }
}

#define GDNW_KERNEL(NAME, C, NW)                                                    \
    extern "C" __launch_bounds__(32 * NW) __global__ void NAME(                     \
        const float* __restrict__ q, const float* __restrict__ k,                   \
        const float* __restrict__ v, const float* __restrict__ gate,                \
        const float* __restrict__ beta, float* __restrict__ state,                  \
        float* __restrict__ out, int n_tokens, int n_heads, int qk_heads,           \
        int ratio, int normalize, float q_scale, float eps,                         \
        const float* __restrict__ z, const float* __restrict__ norm_w,              \
        float norm_eps, float* __restrict__ normed) {                               \
        gdn_chunk_wmma_body<C, NW>(q, k, v, gate, beta, state, out, n_tokens,       \
                                   n_heads, qk_heads, ratio, normalize, q_scale,    \
                                   eps, z, norm_w, norm_eps, normed);               \
    }

GDNW_KERNEL(gdn_chunk_wmma_c16_w8, 16, 8)
GDNW_KERNEL(gdn_chunk_wmma_c16_w4, 16, 4)
