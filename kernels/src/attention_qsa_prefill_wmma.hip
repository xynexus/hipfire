// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Causal prefill attention for qwen4_exp's QSA layers (RDNA3 wave32 WMMA,
// head_dim 256), over the chunk's gathered prefix with each row's indexer
// block selection.
//
// One wave owns 16 query rows of one head (4 waves a workgroup share the Q
// staging: f16 in LDS, pre-scaled by scale * log2(e) so the softmax runs on
// exp2). K and V are WMMA operands read straight from memory, 16 keys a tile:
// K as stored (f16, head-major [n_kv][L][256]: a lane is a key, 16 dims a
// load), V from qsa_v_tiles_f16 ([n_kv][ceil(L / 16)][256][16]: a lane is a
// dim, its tile's 16 keys a load). Nothing is staged per tile and the loop has
// no barrier: P goes through wave-private LDS, and a wave skips a tile none of
// its 16 rows admits.
//
// Staging K/V to LDS per tile and workgroup (V transposed element by element)
// was half of this kernel: 8.8 ms at 2714 rows x 16 heads (gfx1151), 4.6 with
// the staging removed, every WMMA together 1.5.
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
#define AQ_PS (AQ_NT + 8)
// The default scheduler sinks every load to just before its WMMA and waits
// its latency out there, one at a time. A load cannot move past this (an
// empty statement with unmodeled side effects), so loads written before it
// are issued together, ahead of the WMMAs written after it.
#define AQ_FENCE() __asm__ volatile("")
// K/V operands (16 dims of 16 keys) loaded per group, two groups in flight.
#define AQ_G 2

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

// Bit e: row `row` (position `pos`) admits key j0 + e, e < 8. Two mask words
// cover the 8 keys' blocks; a word index past the mask belongs to blocks in
// the row's open tail, which do not read it.
__device__ __forceinline__ uint32_t aq_admit8(
    const unsigned int* __restrict__ sel, int words, int ratio, int row, int pos, int j0, int L
) {
    const int b0 = j0 / ratio, b1 = (j0 + 7) / ratio, tail = (pos + 1) / ratio;
    uint32_t w0 = 0, w1 = 0;
    if (sel) {
        const unsigned int* r = sel + (long long)row * words;
        w0 = r[min(b0 >> 5, words - 1)];
        w1 = r[min(b1 >> 5, words - 1)];
    }
    uint32_t m = 0;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int j = j0 + e, blk = j / ratio;
        const uint32_t w = (blk >> 5) == (b0 >> 5) ? w0 : w1;
        const bool pick = !sel || blk >= tail || ((w >> (blk & 31)) & 1u);
        m |= (uint32_t)(j <= pos && j < L && pick) << e;
    }
    return m;
}

// V[n_kv][L][256] f32 -> out[n_kv][ceil(L / 16)][256][16] f16, zero past L:
// each 16-key tile dim-major. One thread a (head, tile, dim). Grid:
// [ceil(n_kv * ceil(L / 16) * 256 / 256)]. Block: [256].
extern "C" __launch_bounds__(256) __global__ void qsa_v_tiles_f16(
    const float* __restrict__ v, _Float16* __restrict__ out, int n_kv, int L
) {
    const int nt = (L + AQ_NT - 1) / AQ_NT;
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= (long long)n_kv * nt * AQ_HD) return;
    const int d = (int)(i % AQ_HD), t = (int)((i / AQ_HD) % nt), h = (int)(i / AQ_HD / nt);
    const float* src = v + ((long long)h * L + (long long)t * AQ_NT) * AQ_HD + d;
    _Float16 r[AQ_NT];
    #pragma unroll
    for (int e = 0; e < AQ_NT; ++e)
        r[e] = t * AQ_NT + e < L ? (_Float16)src[(long long)e * AQ_HD] : (_Float16)0.0f;
    __builtin_memcpy(out + i * AQ_NT, r, sizeof(r));
}

extern "C" __launch_bounds__(128, 1) __global__ void attention_qsa_prefill_wmma(
    const float* __restrict__ q,          // [B][n_heads][256]
    const _Float16* __restrict__ k,       // [n_kv][L][256]
    const _Float16* __restrict__ v,       // qsa_v_tiles_f16: [n_kv][ceil(L/16)][256][16]
    float* __restrict__ out,              // [B][n_heads][256]
    int B, int L, int n_heads, int n_kv_heads, float scale, int q_off,
    const unsigned int* __restrict__ sel, int words, int ratio
) {
    const int h = blockIdx.x;
    // Heaviest (last, longest-prefix) row blocks first: a causal launch
    // otherwise ends on its biggest workgroups.
    const int q_start = (gridDim.y - 1 - blockIdx.y) * AQ_MQ;
    if (q_start >= B) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int half = lane & 15, half_id = lane >> 4;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int q_dim = n_heads * AQ_HD;
    const _Float16* kh = k + (long long)kv_h * L * AQ_HD;
    const _Float16* vh = v + (long long)kv_h * ((L + AQ_NT - 1) / AQ_NT) * (AQ_HD * AQ_NT);

    __shared__ _Float16 Q_lds[AQ_MQ * AQ_QS];
    __shared__ _Float16 P_lds[4 * 16 * AQ_PS];
    // Per wave: [row parity][row / 2][key / 8] admit bytes of the tile.
    __shared__ uint8_t M_lds[4 * 32];

    const float qscale = scale * 1.4426950408889634f;
    for (int i = tid; i < AQ_MQ * AQ_HD; i += 128) {
        const int r = i / AQ_HD, d = i - r * AQ_HD, gq = q_start + r;
        const float x = gq < B ? q[(long long)gq * q_dim + h * AQ_HD + d] * qscale : 0.0f;
        Q_lds[r * AQ_QS + d] = (_Float16)x;
    }
    // This wave's rows only: no other wave waits on it.
    const int last_row = min(q_start + wave * 16 + 16, B) - 1;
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
        // This lane's row over its half of the tile's keys; a tile no row of
        // the wave admits is skipped.
        {
            const int gq = q_start + wave * 16 + half;
            const uint32_t m8 =
                gq < B ? aq_admit8(sel, words, ratio, gq, q_off + gq, kt + half_id * 8, L) : 0u;
            if (!__ballot(m8 != 0)) continue;
            M_lds[wave * 32 + (half & 1) * 16 + (half >> 1) * 2 + half_id] = (uint8_t)m8;
        }

        // S = Q K^T for this wave's 16 rows x 16 keys.
        aq_float8 s = (aq_float8){0, 0, 0, 0, 0, 0, 0, 0};
        const _Float16* qrow = Q_lds + (wave * 16 + half) * AQ_QS;
        // A key past L is masked below; its lane reads the last key's row.
        const _Float16* krow = kh + (long long)min(kt + half, L - 1) * AQ_HD;
        aq_half16 kb[2][AQ_G];
        #pragma unroll
        for (int i = 0; i < AQ_G; ++i) kb[0][i] = *(const aq_half16*)(krow + i * 16);
        AQ_FENCE();
        #pragma unroll
        for (int g = 0; g < AQ_HD / 16 / AQ_G; ++g) {
            if (g + 1 < AQ_HD / 16 / AQ_G) {
                #pragma unroll
                for (int i = 0; i < AQ_G; ++i)
                    kb[(g + 1) & 1][i] = *(const aq_half16*)(krow + ((g + 1) * AQ_G + i) * 16);
                AQ_FENCE();
            }
            #pragma unroll
            for (int i = 0; i < AQ_G; ++i) {
                const aq_half16 a = *(const aq_half16*)(qrow + (g * AQ_G + i) * 16);
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, kb[g & 1][i], s);
            }
        }
        // This lane's 8 rows (2j + half_id) at its key (`half`).
        const uint4 mw = *(const uint4*)(M_lds + wave * 32 + half_id * 16);
        const uint32_t mws[4] = {mw.x, mw.y, mw.z, mw.w};
        float alpha[8];
        _Float16* prow = P_lds + wave * 16 * AQ_PS;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool ok = (mws[j >> 1] >> ((j & 1) * 16 + half)) & 1u;
            const float x = ok ? s[j] : -INFINITY;
            const float m_new = fmaxf(m_row[j], aq_row16_max(x));
            // exp2 unconditionally (a select on its argument, no branch).
            const float a_ = exp2f(m_new == -INFINITY ? 0.0f : m_row[j] - m_new);
            const float p = exp2f(x - (ok ? m_new : 0.0f));
            l_row[j] = l_row[j] * a_ + aq_row16_sum(p);
            m_row[j] = m_new;
            alpha[j] = a_;
            prow[(2 * j + half_id) * AQ_PS + half] = (_Float16)p;
        }
        // Wave-private LDS: written and read by this wave, no barrier.

        bool rescale = false;
        #pragma unroll
        for (int j = 0; j < 8; ++j) rescale |= alpha[j] != 1.0f;
        if (rescale) {
            #pragma unroll
            for (int dc = 0; dc < AQ_HD / 16; ++dc)
                #pragma unroll
                for (int j = 0; j < 8; ++j) O[dc][j] *= alpha[j];
        }
        const _Float16* vt = vh + (long long)(kt / AQ_NT) * (AQ_HD * AQ_NT) + half * AQ_NT;
        aq_half16 vb[2][AQ_G];
        #pragma unroll
        for (int i = 0; i < AQ_G; ++i) vb[0][i] = *(const aq_half16*)(vt + i * 16 * AQ_NT);
        AQ_FENCE();
        #pragma unroll
        for (int g = 0; g < AQ_HD / 16 / AQ_G; ++g) {
            if (g + 1 < AQ_HD / 16 / AQ_G) {
                #pragma unroll
                for (int i = 0; i < AQ_G; ++i)
                    vb[(g + 1) & 1][i] =
                        *(const aq_half16*)(vt + ((g + 1) * AQ_G + i) * 16 * AQ_NT);
                AQ_FENCE();
            }
            // P read per group, after the fence: the group's WMMAs then stay
            // behind it too (they would otherwise each follow their own load).
            const aq_half16 pa = *(const aq_half16*)(prow + half * AQ_PS);
            #pragma unroll
            for (int i = 0; i < AQ_G; ++i)
                O[g * AQ_G + i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    pa, vb[g & 1][i], O[g * AQ_G + i]);
        }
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

// Row-sparse variant for 8 query heads a KV head and indexer blocks of 4 keys
// (Qwen4-35B-A3B: 16/2 heads, ratio 4, budget 2048). One wave owns 2 query
// rows x the 8 heads of one KV head (the 16 WMMA rows) and walks only the
// blocks one of its 2 rows selects, plus the open tail: a key tile is 4
// gathered blocks. The kernel above gives a wave 16 rows of one head and
// skips a 16-key tile only when none of the 16 rows admits any of its keys,
// so past a few thousand tokens it attends nearly densely (18 ms a layer for
// 2428 rows at a 10.6K prefix, where the budget is 2048 keys a row).
//
// K is read per lane (a lane is a key), so gathering it is free; V comes from
// the same qsa_v_tiles_f16 tiles, a block's 4 keys one 8-byte load per dim
// (one 32-byte load when the tile's 4 blocks are one aligned run).
//
// Block: [128].
__device__ __forceinline__ uint32_t as_word(
    const unsigned int* __restrict__ sel, int words, int row, int ok, int wi
) {
    return ok ? (sel ? sel[(long long)row * words + wi] : 0xffffffffu) : 0u;
}
// AS_G query heads a KV head, AS_R rows a wave (AS_G * AS_R <= 16; WMMA rows
// past it are padding: zero Q, no output).
template <int AS_G, int AS_R>
__device__ __forceinline__ void as_body(
    const float* __restrict__ q, const _Float16* __restrict__ k,
    const _Float16* __restrict__ v, float* __restrict__ out,
    int B, int L, int n_heads, float scale, int q_off,
    const unsigned int* __restrict__ sel, int words
) {
    const int kv_h = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int half = lane & 15, half_id = lane >> 4;
    // Heaviest (longest-prefix) rows first.
    const int r0 = ((gridDim.y - 1 - blockIdx.y) * 4 + wave) * AS_R;
    const int q_dim = n_heads * AQ_HD;
    const _Float16* kh = k + (long long)kv_h * L * AQ_HD;
    const _Float16* vh = v + (long long)kv_h * ((L + AQ_NT - 1) / AQ_NT) * (AQ_HD * AQ_NT);

    __shared__ _Float16 Q_lds[4 * 16 * AQ_QS];
    __shared__ _Float16 P_lds[4 * 16 * AQ_PS];
    _Float16* Qw = Q_lds + wave * 16 * AQ_QS;

    // WMMA row m = query row r0 + m / 8, head kv_h * 8 + m % 8: 8 contiguous
    // heads of one row are 2048 contiguous floats.
    const float qscale = scale * 1.4426950408889634f;
    for (int i = lane; i < 16 * AQ_HD; i += 32) {
        const int m = i / AQ_HD, d = i - m * AQ_HD, gq = r0 + m / AS_G;
        const float x = gq < B && m < AS_G * AS_R
            ? q[(long long)gq * q_dim + (kv_h * AS_G + m % AS_G) * AQ_HD + d] * qscale : 0.0f;
        Qw[m * AQ_QS + d] = (_Float16)x;
    }
    // Wave-private LDS from here on: written and read by this wave only.
    __builtin_amdgcn_wave_barrier();
    if (r0 >= B) return;

    const int ok1 = AS_R > 1 && r0 + 1 < B;
    const int pos0 = q_off + r0, pos1 = pos0 + ok1;
    const int tail0 = (pos0 + 1) / 4, tail1 = (pos1 + 1) / 4;
    const int kv_hi = min(pos1 + 1, L);
    const int end_blk = (kv_hi + 3) / 4;
    // Phase A: blocks below row 0's tail that either row selects (the union of
    // their masks). Phase B: every block from there to the last visible key.
    const int a_words = (tail0 + 31) >> 5;
    int wi = 0;
    uint32_t w0 = 0, w1 = 0, bits = 0;
    if (a_words > 0) {
        w0 = as_word(sel, words, r0, 1, 0);
        w1 = as_word(sel, words, r0 + 1, ok1, 0);
        bits = w0 | w1;
        if (a_words == 1 && (tail0 & 31)) bits &= (1u << (tail0 & 31)) - 1u;
    }
    int next_b = tail0;

    float m_row[8], l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -INFINITY;
        l_row[j] = 0.0f;
    }
    aq_float8 O[AQ_HD / 16];
    #pragma unroll
    for (int dc = 0; dc < AQ_HD / 16; ++dc) O[dc] = (aq_float8){0, 0, 0, 0, 0, 0, 0, 0};

    for (;;) {
        // The tile's 4 blocks and, per block, which of the 2 rows it admits
        // (bit 0: row 0, bit 1: row 1) before the causal limit. Wave-uniform.
        int blk[4], adm[4], cnt = 0;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            while (bits == 0 && wi + 1 < a_words) {
                ++wi;
                w0 = as_word(sel, words, r0, 1, wi);
                w1 = as_word(sel, words, r0 + 1, ok1, wi);
                bits = w0 | w1;
                if (wi == a_words - 1 && (tail0 & 31)) bits &= (1u << (tail0 & 31)) - 1u;
            }
            if (bits) {
                const int t = __builtin_ctz(bits);
                bits &= bits - 1u;
                blk[s] = wi * 32 + t;
                adm[s] = (int)((w0 >> t) & 1u) | (int)(((w1 >> t) & 1u) << 1);
                ++cnt;
            } else if (next_b < end_blk) {
                const int b = next_b++;
                const int s1 = !ok1 ? 0
                    : (b >= tail1 || !sel) ? 1
                    : (int)((sel[(long long)(r0 + 1) * words + (b >> 5)] >> (b & 31)) & 1u);
                blk[s] = b;
                adm[s] = 1 | (s1 << 1);
                ++cnt;
            } else {
                blk[s] = -1;
                adm[s] = 0;
            }
        }
        if (cnt == 0) break;

        // This lane's key (`half`): slot half / 4, key half % 4 of its block.
        const int sl = half >> 2;
        const int my_blk = sl == 0 ? blk[0] : sl == 1 ? blk[1] : sl == 2 ? blk[2] : blk[3];
        const int my_adm = sl == 0 ? adm[0] : sl == 1 ? adm[1] : sl == 2 ? adm[2] : adm[3];
        const int key = my_blk * 4 + (half & 3);
        const bool in = my_blk >= 0 && key < L;
        const bool a0 = in && (my_adm & 1) && key <= pos0;
        const bool a1 = in && (my_adm & 2) && key <= pos1;

        aq_float8 s = (aq_float8){0, 0, 0, 0, 0, 0, 0, 0};
        const _Float16* qrow = Qw + half * AQ_QS;
        const _Float16* krow = kh + (long long)min(max(key, 0), L - 1) * AQ_HD;
        aq_half16 kb[2][AQ_G];
        #pragma unroll
        for (int i = 0; i < AQ_G; ++i) kb[0][i] = *(const aq_half16*)(krow + i * 16);
        AQ_FENCE();
        #pragma unroll
        for (int g = 0; g < AQ_HD / 16 / AQ_G; ++g) {
            if (g + 1 < AQ_HD / 16 / AQ_G) {
                #pragma unroll
                for (int i = 0; i < AQ_G; ++i)
                    kb[(g + 1) & 1][i] = *(const aq_half16*)(krow + ((g + 1) * AQ_G + i) * 16);
                AQ_FENCE();
            }
            #pragma unroll
            for (int i = 0; i < AQ_G; ++i) {
                const aq_half16 a = *(const aq_half16*)(qrow + (g * AQ_G + i) * 16);
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, kb[g & 1][i], s);
            }
        }
        // This lane's 8 WMMA rows 2j + half_id: row 0 for j < 4, row 1 after.
        float alpha[8];
        _Float16* prow = P_lds + wave * 16 * AQ_PS;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int mj = 2 * j + half_id;
            const bool okj = mj < AS_G * AS_R && (mj / AS_G == 0 ? a0 : a1);
            const float x = okj ? s[j] : -INFINITY;
            const float m_new = fmaxf(m_row[j], aq_row16_max(x));
            const float a_ = exp2f(m_new == -INFINITY ? 0.0f : m_row[j] - m_new);
            const float p = exp2f(x - (okj ? m_new : 0.0f));
            l_row[j] = l_row[j] * a_ + aq_row16_sum(p);
            m_row[j] = m_new;
            alpha[j] = a_;
            prow[(2 * j + half_id) * AQ_PS + half] = (_Float16)p;
        }
        bool rescale = false;
        #pragma unroll
        for (int j = 0; j < 8; ++j) rescale |= alpha[j] != 1.0f;
        if (rescale) {
            #pragma unroll
            for (int dc = 0; dc < AQ_HD / 16; ++dc)
                #pragma unroll
                for (int j = 0; j < 8; ++j) O[dc][j] *= alpha[j];
        }

        // V: this lane is dim `half` of each 16-dim group; its 16 keys are the
        // 4 blocks' 4 keys each (an invalid block reads block 0, its P is 0).
        const bool run = blk[1] == blk[0] + 1 && blk[2] == blk[0] + 2 && blk[3] == blk[0] + 3
            && (blk[0] & 3) == 0;
        long long vo[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int b = max(blk[t], 0);
            vo[t] = (long long)(b >> 2) * (AQ_HD * AQ_NT) + half * AQ_NT + (b & 3) * 4;
        }
        aq_half16 vb[2][AQ_G];
        auto vload = [&](int dg) -> aq_half16 {
            if (run) return *(const aq_half16*)(vh + vo[0] + dg * 16 * AQ_NT);
            union { aq_half16 h; uint2 u[4]; } r;
            #pragma unroll
            for (int t = 0; t < 4; ++t) r.u[t] = *(const uint2*)(vh + vo[t] + dg * 16 * AQ_NT);
            return r.h;
        };
        #pragma unroll
        for (int i = 0; i < AQ_G; ++i) vb[0][i] = vload(i);
        AQ_FENCE();
        #pragma unroll
        for (int g = 0; g < AQ_HD / 16 / AQ_G; ++g) {
            if (g + 1 < AQ_HD / 16 / AQ_G) {
                #pragma unroll
                for (int i = 0; i < AQ_G; ++i) vb[(g + 1) & 1][i] = vload((g + 1) * AQ_G + i);
                AQ_FENCE();
            }
            const aq_half16 pa = *(const aq_half16*)(prow + half * AQ_PS);
            #pragma unroll
            for (int i = 0; i < AQ_G; ++i)
                O[g * AQ_G + i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    pa, vb[g & 1][i], O[g * AQ_G + i]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int m = 2 * j + half_id, gq = r0 + m / AS_G;
        if (m >= AS_G * AS_R || gq >= B) continue;
        const float inv_l = l_row[j] > 0.0f ? 1.0f / l_row[j] : 0.0f;
        float* orow = out + (long long)gq * q_dim + (kv_h * AS_G + m % AS_G) * AQ_HD;
        #pragma unroll
        for (int dc = 0; dc < AQ_HD / 16; ++dc) orow[dc * 16 + half] = O[dc][j] * inv_l;
    }
}

#define AS_KERNEL(NAME, G, R) \
extern "C" __launch_bounds__(128, 1) __global__ void NAME( \
    const float* __restrict__ q, const _Float16* __restrict__ k, \
    const _Float16* __restrict__ v, float* __restrict__ out, \
    int B, int L, int n_heads, int n_kv_heads, float scale, int q_off, \
    const unsigned int* __restrict__ sel, int words, int ratio \
) { as_body<G, R>(q, k, v, out, B, L, n_heads, scale, q_off, sel, words); }
// Qwen4-35B-A3B (16/2 heads): 2 rows x 8 heads. Grid [n_kv, ceil(B / 8)].
AS_KERNEL(attention_qsa_prefill_sparse, 8, 2)
// Flash-Next (24/2 heads): 1 row x 12 heads, 4 WMMA rows idle.
// Grid [n_kv, ceil(B / 4)].
AS_KERNEL(attention_qsa_prefill_sparse12, 12, 1)
