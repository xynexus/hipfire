// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Causal prefill attention for qwen4_exp's QSA layers (RDNA3 wave32 WMMA,
// head_dim 256), over the chunk's gathered prefix with each row's indexer
// block selection.
//
// One workgroup owns 64 query rows (4 waves x 16) of one head; Q is staged to
// LDS as f16, pre-scaled by scale * log2(e) so the softmax runs on exp2. K/V
// (f16, head-major [n_kv][L][256]) stream in 16-key tiles staged once per
// workgroup (V transposed so P.V's B operand is a contiguous LDS read); a tile
// no row of the workgroup admits is skipped. Same structure as
// attention_prefill_kvarn_wmma. The variant built from attention_dflash_wmma
// ran one wave per 16 rows and re-read f32 K/V per wave: ~0.5 TFLOPS.
//
// Masks: key j is visible to row r (position q_off + r) if j <= q_off + r and,
// with `sel` given, j's indexer block (j / ratio) is selected in row r's
// bitmask or lies past the row's last full block (the open tail).
//
// Grid: [n_heads, ceil(B / 64)]. Block: [128].

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 __attribute__((ext_vector_type(16))) aq_half16;
typedef float __attribute__((ext_vector_type(8))) aq_float8;

#define AQ_HD 256
#define AQ_MQ 64
#define AQ_NT 16
#define AQ_QS (AQ_HD + 8)
#define AQ_KS (AQ_HD + 8)
#define AQ_VS (AQ_NT + 8)
#define AQ_PS (AQ_NT + 8)

__device__ __forceinline__ float aq_row16_max(float v) {
#define XM(M) { int s_ = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | (M), 0xf, 0xf, true); \
                v = fmaxf(v, __builtin_bit_cast(float, s_)); }
    XM(1) XM(2) XM(4) XM(8)
#undef XM
    return v;
}
__device__ __forceinline__ float aq_row16_sum(float v) {
#define XM(M) { int s_ = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | (M), 0xf, 0xf, true); \
                v += __builtin_bit_cast(float, s_); }
    XM(1) XM(2) XM(4) XM(8)
#undef XM
    return v;
}

__device__ __forceinline__ bool aq_admit(
    const unsigned int* __restrict__ sel, int words, int ratio, int row, int pos, int j
) {
    if (j > pos) return false;
    if (!sel) return true;
    const int blk = j / ratio;
    if (blk >= (pos + 1) / ratio) return true;
    return (sel[(long long)row * words + (blk >> 5)] >> (blk & 31)) & 1u;
}

extern "C" __launch_bounds__(128, 1) __global__ void attention_qsa_prefill_wmma(
    const float* __restrict__ q,          // [B][n_heads][256]
    const _Float16* __restrict__ k,       // [n_kv][L][256]
    const _Float16* __restrict__ v,       // [n_kv][L][256]
    float* __restrict__ out,              // [B][n_heads][256]
    int B, int L, int n_heads, int n_kv_heads, float scale, int q_off,
    const unsigned int* __restrict__ sel, int words, int ratio
) {
    const int h = blockIdx.x;
    const int q_start = blockIdx.y * AQ_MQ;
    if (q_start >= B) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int half = lane & 15, half_id = lane >> 4;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int q_dim = n_heads * AQ_HD;
    const _Float16* kh = k + (long long)kv_h * L * AQ_HD;
    const _Float16* vh = v + (long long)kv_h * L * AQ_HD;

    __shared__ _Float16 Q_lds[AQ_MQ * AQ_QS];
    __shared__ _Float16 K_lds[AQ_NT * AQ_KS];
    __shared__ _Float16 V_T[AQ_HD * AQ_VS];
    __shared__ _Float16 P_lds[4 * 16 * AQ_PS];
    __shared__ int s_any;

    const float qscale = scale * 1.4426950408889634f;
    for (int i = tid; i < AQ_MQ * AQ_HD; i += 128) {
        const int r = i / AQ_HD, d = i - r * AQ_HD, gq = q_start + r;
        const float x = gq < B ? q[(long long)gq * q_dim + h * AQ_HD + d] * qscale : 0.0f;
        Q_lds[r * AQ_QS + d] = (_Float16)x;
    }
    const int last_row = min(q_start + AQ_MQ, B) - 1;
    const int kv_len = min(q_off + last_row + 1, L);

    // This lane's 8 rows in the WMMA C layout: q_start + wave*16 + 2j + half_id.
    const int row_base = q_start + wave * 16 + half_id;
    float m_row[8], l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -INFINITY;
        l_row[j] = 0.0f;
    }
    aq_float8 O[AQ_HD / 16];
    #pragma unroll
    for (int dc = 0; dc < AQ_HD / 16; ++dc) O[dc] = (aq_float8){0, 0, 0, 0, 0, 0, 0, 0};
    __syncthreads();

    for (int kt = 0; kt < kv_len; kt += AQ_NT) {
        // Does any row of this workgroup admit a key of this tile?
        if (tid == 0) s_any = 0;
        __syncthreads();
        if (tid < AQ_MQ) {
            const int gq = q_start + tid;
            if (gq < B) {
                const int pos = q_off + gq;
                for (int jj = 0; jj < AQ_NT; jj += (sel ? ratio : AQ_NT)) {
                    if (aq_admit(sel, words, ratio, gq, pos, kt + jj)) { s_any = 1; break; }
                }
            }
        }
        __syncthreads();
        if (!s_any) continue;

        // Stage K (token-major) and V (dim-major), f16, zero past L.
        for (int i = tid; i < AQ_NT * AQ_HD / 8; i += 128) {
            const int t = i / (AQ_HD / 8), d8 = (i - t * (AQ_HD / 8)) * 8, tok = kt + t;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (tok < L) {
                kw = *(const uint4*)(kh + (long long)tok * AQ_HD + d8);
                vw = *(const uint4*)(vh + (long long)tok * AQ_HD + d8);
            }
            *(uint4*)(K_lds + t * AQ_KS + d8) = kw;
            const _Float16* vv = (const _Float16*)&vw;
            #pragma unroll
            for (int e = 0; e < 8; ++e) V_T[(d8 + e) * AQ_VS + t] = vv[e];
        }
        __syncthreads();

        // S = Q K^T for this wave's 16 rows x 16 keys.
        aq_float8 s = (aq_float8){0, 0, 0, 0, 0, 0, 0, 0};
        const _Float16* qrow = Q_lds + (wave * 16 + half) * AQ_QS;
        const _Float16* krow = K_lds + half * AQ_KS;
        #pragma unroll 2
        for (int dc = 0; dc < AQ_HD / 16; ++dc) {
            aq_half16 a, b;
            #pragma unroll
            for (int j = 0; j < 16; ++j) { a[j] = qrow[dc * 16 + j]; b[j] = krow[dc * 16 + j]; }
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s);
        }
        const int tok = kt + half;
        float alpha[8];
        _Float16* prow = P_lds + wave * 16 * AQ_PS;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gq = row_base + 2 * j;
            const bool ok = gq < B && tok < L && aq_admit(sel, words, ratio, gq, q_off + gq, tok);
            const float x = ok ? s[j] : -INFINITY;
            const float m_new = fmaxf(m_row[j], aq_row16_max(x));
            const bool none = m_new == -INFINITY;
            const float a_ = none ? 1.0f : exp2f(m_row[j] - m_new);
            const float p = none ? 0.0f : exp2f(x - m_new);
            l_row[j] = l_row[j] * a_ + aq_row16_sum(p);
            m_row[j] = m_new;
            alpha[j] = a_;
            prow[(2 * j + half_id) * AQ_PS + half] = (_Float16)p;
        }
        __syncthreads();

        aq_half16 pa;
        #pragma unroll
        for (int j = 0; j < 16; ++j) pa[j] = prow[half * AQ_PS + j];
        bool rescale = false;
        #pragma unroll
        for (int j = 0; j < 8; ++j) rescale |= alpha[j] != 1.0f;
        if (rescale) {
            #pragma unroll
            for (int dc = 0; dc < AQ_HD / 16; ++dc)
                #pragma unroll
                for (int j = 0; j < 8; ++j) O[dc][j] *= alpha[j];
        }
        #pragma unroll
        for (int dc = 0; dc < AQ_HD / 16; ++dc) {
            aq_half16 vb;
            const _Float16* vrow = V_T + (dc * 16 + half) * AQ_VS;
            #pragma unroll
            for (int j = 0; j < 16; ++j) vb[j] = vrow[j];
            O[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O[dc]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int gq = row_base + 2 * j;
        if (gq >= B) continue;
        const float inv_l = l_row[j] > 0.0f ? 1.0f / l_row[j] : 0.0f;
        float* orow = out + (long long)gq * q_dim + h * AQ_HD;
        #pragma unroll
        for (int dc = 0; dc < AQ_HD / 16; ++dc) orow[dc * 16 + half] = O[dc][j] * inv_l;
    }
}
