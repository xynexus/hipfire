// Routed-expert gate_up over a tile-major 4-bit copy of the weights, with its
// gather, SwiGLU and the down projection's rotation (wave32, f16 WMMA, gfx11):
// what gemm_moe_tiles_f16_wmma.hip's `_qgu_r` kernels do, from row-major ones.
//
// A wave owns four 16-row weight tiles (a "quad": gate tiles i, up i, gate
// i + 1, up i + 1) and up to three 16-row token tiles, i.e. twelve output
// tiles: a weight operand serves three WMMAs, a token operand four. Copy:
//   nibbles [M / 64 quads][K / 32 steps][ST bytes]: [32 lanes][4 tiles][8 B],
//     lane l = tile row l & 15, its columns 32 step + 16 (l >> 4) .. + 16;
//     under ESC then [32 lanes][4 tiles] u8, the f16 high byte of nibble code 8
//   scales  [M / 64][K / SG + 1][4 tiles][2][8] f32, SG = 128 under ESC, else
//     256: entry [g] = scale[g - 1] / scale[g] (g = 0: 1), the last =
//     scale[last]; [h][j] is tile row 2 j + h (the WMMA's output registers)
// Entries cover up to 48 rows. Grid: [ceil(M / 512), n_tiles]. Block: [256].
//
// HIPFIRE_COMPILER_FLAGS: -Xclang -target-feature -Xclang -real-true16
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float __attribute__((ext_vector_type(8))) tm_f8;
typedef uint32_t __attribute__((ext_vector_type(8))) tm_u8;
typedef uint32_t __attribute__((ext_vector_type(4))) tm_u4;
#define TM_T 3
// Halves between staged token rows. Not 128: 16 lanes read 16 rows at once, and
// rows a multiple of 32 dwords apart all lie in the same LDS bank.
#define TM_XS 144

// Eight two's-complement nibbles as four f16 pairs, through a 16-entry byte
// table: v_perm takes selectors 0-7 from its operands and gives a KNOWN 0x00 /
// 0xFF for 8-15 (8-11 replicate sign bits of operand bytes 1, 3, 5, 7), so the
// lookups of n and n ^ 8 xor to any 16 bytes. Entry 8 (no Opus code) is
// `esc`'s low byte: the row's one outlier in this 16-column step.
__device__ __forceinline__ void tm_deq8(uint32_t u, uint32_t esc, uint32_t* out) {
    const uint32_t ne = u & 0x0F0F0F0Fu, no = (u >> 4) & 0x0F0F0F0Fu;
    const uint32_t e = __builtin_amdgcn_perm(0xB8B9BA44u, 0x42403CFFu, ne)
        ^ __builtin_amdgcn_perm(0x433F3DC4u, esc, ne ^ 0x08080808u);
    const uint32_t o = __builtin_amdgcn_perm(0xB8B9BA44u, 0x42403CFFu, no)
        ^ __builtin_amdgcn_perm(0x433F3DC4u, esc, no ^ 0x08080808u);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        out[j] = __builtin_amdgcn_perm(o, e,
            0x000C000Cu | ((uint32_t)j << 8) | ((uint32_t)(4 + j) << 24));
}

__device__ __forceinline__ uint32_t tm_swap(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

// The f16 WMMA as asm: through the builtin, the compiler rebuilds every weight
// register from its 16-bit halves first (v_bfi x, x: 8 per weight tile).
__device__ __forceinline__ void tm_wmma(tm_f8& c, tm_u8 a, tm_u8 b) {
    asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
}

// The epilogue's rotation: one token tile at a time through LDS, 16 threads a
// row of the workgroup's 256 columns. `f(t, o)`: this lane's two output tiles
// of token tile t.
template <int RO, typename F>
__device__ __forceinline__ void tm_rot(
    float* lf, float* Y, const float* s1, const float* s2, int out_m, int row0, int nrows, int ntt,
    int wave, bool live, F f
) {
    constexpr int RT = RO / 16, LDR = 256 + 4;
    const int tid = threadIdx.x, lane = tid & 15, half = (tid >> 4) & 1;
    const int rr = tid >> 4, sub = tid & 15, sp = (sub & (RT - 1)) * 16;
    #pragma unroll
    for (int t = 0; t < TM_T; ++t) {
        if (t >= ntt) break;
        __syncthreads();
        if (live) {
            tm_f8 o[2];
            f(t, o);
            #pragma unroll
            for (int w = 0; w < 2; ++w)
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    lf[lane * LDR + wave * 32 + w * 16 + 2 * j + half] = o[w][j];
        }
        __syncthreads();
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = lf[rr * LDR + sub * 16 + i] * s1[sp + i];
        #pragma unroll
        for (int h = 1; h < 16; h <<= 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (!(i & h)) {
                    const float a = v[i];
                    v[i] = a + v[i + h];
                    v[i + h] = a - v[i + h];
                }
            }
        }
        #pragma unroll
        for (int str = 1; str < RT; str <<= 1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float p = __shfl_xor(v[i], str);
                v[i] = (sub & str) ? p - v[i] : v[i] + p;
            }
        }
        const float rs = RO == 256 ? 0.0625f : 0.0883883476f;
        const int r = t * 16 + rr;
        if (r < nrows && blockIdx.x * 256 + sub * 16 < out_m) {
            uint32_t pk[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const _Float16 a = (_Float16)(v[2 * i] * rs * s2[sp + 2 * i]);
                const _Float16 b = (_Float16)(v[2 * i + 1] * rs * s2[sp + 2 * i + 1]);
                pk[i] = (uint32_t)__builtin_bit_cast(uint16_t, a) | ((uint32_t)__builtin_bit_cast(uint16_t, b) << 16);
            }
            tm_u4* dst = (tm_u4*)((_Float16*)Y + (long long)(row0 + r) * out_m + blockIdx.x * 256 + sub * 16);
            dst[0] = (tm_u4){pk[0], pk[1], pk[2], pk[3]};
            dst[1] = (tm_u4){pk[4], pk[5], pk[6], pk[7]};
        }
    }
}

// RO (128 or 256): the FWHT group Y is rotated in.
// DN: the down projection instead. X rows are already in sorted order (no
// gather), and Y [rows, M] f16 takes the scaled products as they are: no
// SwiGLU, no rotation.
template <int RO, int ESC, int DN = 0, int TT = TM_T>
__device__ __forceinline__ void tm_body(
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X,
    const int* __restrict__ rows, float* __restrict__ Y, int M, int K,
    const float* __restrict__ s1, const float* __restrict__ s2
) {
    __shared__ _Float16 xs[2][16 * TT * TM_XS];
    const int tid = threadIdx.x, wave = tid >> 5, lane32 = tid & 31, lane = tid & 15, half = lane32 >> 4;
    const uint8_t* W = (const uint8_t*)tiles
        + (long long)(tiles[2 * blockIdx.y] - (unsigned long long)tiles);
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu), nrows = (int)(meta >> 32);
    const int ntt = (nrows + 15) >> 4;
    const int quads = M >> 6, quad = blockIdx.x * 8 + wave;
    const bool live = quad < quads;
    const int q = live ? quad : 0;
    const int ng = K >> 7, ns = K >> 5;
    constexpr int ST = ESC ? 1152 : 1024, SG = ESC ? 7 : 8;  // step bytes, log2(scale group)
    const uint8_t* nib = W + (long long)q * ns * ST + lane32 * 32;
    const uint8_t* side = W + (long long)quads * ns * ST + (long long)q * ((K >> SG) + 1) * 256 + half * 32;

    // Staging: thread t moves uint4s TT t .. TT t + TT - 1 of the [16 TT][16] per group.
    const tm_u4* xp[TT];
    int xd[TT];
    #pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int u = TT * tid + i, r = u >> 4, c = (u & 15) * 8;
        const int sr = row0 + (r < nrows ? r : nrows - 1);
        xp[i] = (const tm_u4*)(X + (long long)(DN ? sr : rows[sr]) * K + c);
        xd[i] = r * TM_XS + c;
    }
    tm_u4 pre[TT];
    #pragma unroll
    for (int i = 0; i < TT; ++i) *(tm_u4*)(&xs[0][xd[i]]) = xp[i][0];
    #pragma unroll
    for (int i = 0; i < TT; ++i) pre[i] = xp[i][ng > 1 ? 16 : 0];

    if (!live) {
        // A wave past the last quad only stages tokens for the others.
        for (int g = 0; g < ng; ++g) {
            __syncthreads();
            const int gx = g + 2 < ng ? g + 2 : ng - 1;
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                *(tm_u4*)(&xs[(g + 1) & 1][xd[i]]) = pre[i];
                pre[i] = xp[i][gx * 16];
            }
        }
        if (DN) return;
        tm_rot<RO>((float*)&xs[0][0], Y, s1, s2, M / 2, row0, nrows, ntt, wave, false, [](int, tm_f8*) {});
        return;
    }
    tm_f8 acc[4][TT];
    #pragma unroll
    for (int w = 0; w < 4; ++w)
        #pragma unroll
        for (int t = 0; t < TT; ++t) acc[w][t] = (tm_f8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    tm_u4 na = ((const tm_u4*)nib)[0], nb = ((const tm_u4*)nib)[1];
    const int eo = 1024 - lane32 * 28;  // a lane's escapes, from its nibbles
    uint32_t ne = ESC ? *(const uint32_t*)(nib + eo) : 0;

    for (int g = 0; g < ng; ++g) {
        __syncthreads();
        // Everyone is done with group g - 1: its buffer takes group g + 1.
        #pragma unroll
        for (int i = 0; i < TT; ++i) *(tm_u4*)(&xs[(g + 1) & 1][xd[i]]) = pre[i];
        const int gx = g + 2 < ng ? g + 2 : ng - 1;
        #pragma unroll
        for (int i = 0; i < TT; ++i) pre[i] = xp[i][gx * 16];
        const _Float16* buf = xs[g & 1];
        if ((ESC || (g & 1) == 0) && g > 0) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const tm_f8 ra = *(const tm_f8*)(side + (g >> (SG - 7)) * 256 + w * 64);
                #pragma unroll
                for (int t = 0; t < TT; ++t)
                    acc[w][t] *= ra;
            }
        }
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const tm_u4 a = na, b = nb;
            const uint32_t ea = ne, eb = ESC ? tm_swap(ne) : 0;
            const int sn = g * 4 + s + 1 < ns ? g * 4 + s + 1 : ns - 1;
            na = ((const tm_u4*)(nib + sn * ST))[0];
            nb = ((const tm_u4*)(nib + sn * ST))[1];
            if (ESC) ne = *(const uint32_t*)(nib + sn * ST + eo);
            const uint32_t own[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            uint32_t st[2][8];  // this step's two 16-column halves
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t oth = tm_swap(own[i]);
                st[0][i] = half ? oth : own[i];
                st[1][i] = half ? own[i] : oth;
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                asm volatile("");
                const uint32_t e4 = (h == half) ? ea : eb;
                tm_u8 wo[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t d[8];
                    const uint32_t esc = ESC
                        ? __builtin_amdgcn_perm(0x3A39C700u, e4, 0x07060500u | (uint32_t)w)
                        : 0x3A39C700u;
                    tm_deq8(st[h][2 * w], esc, d);
                    tm_deq8(st[h][2 * w + 1], esc, d + 4);
                    wo[w] = (tm_u8){d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
                }
                #pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t < ntt) {
                        const tm_u8 x = *(const tm_u8*)(buf + (t * 16 + lane) * TM_XS + (s * 2 + h) * 16);
                        #pragma unroll
                        for (int w = 0; w < 4; ++w)
                            tm_wmma(acc[w][t], wo[w], x);
                    }
                }
            }
        }
    }
    tm_f8 sc[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) sc[w] = *(const tm_f8*)(side + (K >> SG) * 256 + w * 64);
    if (DN) {
        // Lane pairs (l, l ^ 16) hold the even and odd rows of a tile for the
        // same token: swap, then each lane stores 8 consecutive columns.
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int r = t * 16 + lane;
            if (t >= ntt) break;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float o[8], p[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o[j] = acc[w][t][j] * sc[w][j];
                    p[j] = __uint_as_float(tm_swap(__float_as_uint(o[j])));
                }
                uint32_t pk[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float lo = half ? p[4 + i] : o[i], hi = half ? o[4 + i] : p[i];
                    pk[i] = (uint32_t)__builtin_bit_cast(uint16_t, (_Float16)lo)
                        | ((uint32_t)__builtin_bit_cast(uint16_t, (_Float16)hi) << 16);
                }
                if (r < nrows)
                    *(tm_u4*)((_Float16*)Y + (long long)(row0 + r) * M + q * 64 + w * 16 + half * 8) =
                        (tm_u4){pk[0], pk[1], pk[2], pk[3]};
            }
        }
        return;
    }
    tm_rot<RO>((float*)&xs[0][0], Y, s1, s2, M / 2, row0, nrows, ntt, wave, true,
        [&](int t, tm_f8* o) __attribute__((always_inline)) {
            #pragma unroll
            for (int w = 0; w < 2; ++w)
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float gt = acc[2 * w][t][j] * sc[2 * w][j];
                    o[w][j] = (gt / (1.0f + expf(-gt))) * (acc[2 * w + 1][t][j] * sc[2 * w + 1][j]);
                }
        });
}

#define TM_GUR(NAME, RO, ESC) \
__launch_bounds__(256) __attribute__((amdgpu_num_vgpr(192))) \
extern "C" __global__ void NAME( \
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X, \
    const int* __restrict__ rows, float* __restrict__ Y, int M, int K, \
    const float* __restrict__ s1, const float* __restrict__ s2 \
) { tm_body<RO, ESC>(tiles, X, rows, Y, M, K, s1, s2); }
TM_GUR(gemm_moe_tm_gu_r, 256, 0)
TM_GUR(gemm_moe_tm_gu_r128, 128, 0)
TM_GUR(gemm_moe_tm_gu_esc_r, 256, 1)
TM_GUR(gemm_moe_tm_gu_esc_r128, 128, 1)

#ifndef TM_DN_T
#define TM_DN_T 4
#endif
// Down projection over a tile-major Oq4G256 copy (moe_tm_pack_oq4_dn): Y [rows,
// M] f16 in X's sorted row order. Grid: [ceil(M / 512), n_tiles]. Block: [256].
__launch_bounds__(256) __attribute__((amdgpu_num_vgpr(192)))
extern "C" __global__ void gemm_moe_tm_dn(
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X,
    _Float16* __restrict__ Y, int M, int K
) { tm_body<256, 0, 1, TM_DN_T>(tiles, X, nullptr, (float*)Y, M, K, nullptr, nullptr); }

// Row-major expert (Oq4G256, or compact Opus G128 with NOUT overlay entries)
// -> the layout above. An overlay value becomes its row's escape in that
// 16-column step, at f16-high-byte precision (3 significant bits); a step's
// further entries take the nearer of the escape and +-7.
// DN: plain row order (the down projection) and exact f32 scales.
template <int NOUT, int DN = 0>
__device__ __forceinline__ void tm_pack_body(const uint8_t* src, uint8_t* dst, int M, int K) {
    constexpr int SS = NOUT ? 2 + 2 * NOUT : 4, SG = NOUT ? 7 : 8, ST = NOUT ? 1152 : 1024;
    const int quads = M >> 6, ns = K >> 5, ng = K >> SG;
    const int q = blockIdx.x, st = blockIdx.y, lane = threadIdx.x;
    const uint8_t* side = src + (long long)M * (K / 2);
    auto row = [&](int t, int r) {
        return DN ? q * 64 + t * 16 + r : (t & 1) * (M / 2) + (q * 2 + (t >> 1)) * 16 + r;
    };
    if (st < ns) {
        uint8_t* out = dst + ((long long)q * ns + st) * ST;
        const int step = st * 2 + (lane >> 4);  // 16-column step
        for (int t = 0; t < 4; ++t) {
            const int r = row(t, lane & 15);
            const uint8_t* n = src + (long long)r * (K / 2) + step * 8;
            uint8_t c[16];
            for (int i = 0; i < 16; ++i) c[i] = (n[i >> 1] >> (4 * (i & 1))) & 15;
            uint8_t eb = 0;
            if (NOUT) {
                const uint8_t* rec = side + ((long long)r * ng + (step >> 3)) * SS;
                int val[16];
                for (int i = 0; i < 16; ++i) val[i] = (int)(c[i] ^ 8) - 8;
                for (int e = 0; e < NOUT; ++e) {
                    const int idx = rec[2 + 2 * e];
                    if ((idx >> 4) == (step & 7)) val[idx & 15] = (int8_t)rec[3 + 2 * e];
                }
                int ev = 0;
                for (int i = 0; i < 16; ++i) if (abs(val[i]) > abs(ev)) ev = val[i];
                if (abs(ev) > 7) {
                    int a = abs(ev);
                    const int sh = 29 - __builtin_clz(a);
                    a = ((a + (1 << (sh - 1))) >> sh) << sh;
                    ev = ev < 0 ? -a : a;
                    eb = (uint8_t)(__builtin_bit_cast(uint16_t, (_Float16)ev) >> 8);
                } else {
                    ev = 0;
                }
                for (int i = 0; i < 16; ++i) {
                    const int c7 = val[i] < -7 ? -7 : val[i] > 7 ? 7 : val[i];
                    c[i] = abs(val[i] - ev) < abs(val[i] - c7) ? 8 : (uint8_t)(c7 & 15);
                }
            }
            for (int i = 0; i < 8; ++i) out[lane * 32 + t * 8 + i] = c[2 * i] | (c[2 * i + 1] << 4);
            if (NOUT) out[1024 + lane * 4 + t] = eb;
        }
        return;
    }
    // Scales of group st - ns: threads are [2 halves][16], two launches of the
    // tile pair (t = 0, 1 then 2, 3) folded into one loop.
    const int g = st - ns;
    float* out = (float*)(dst + (long long)quads * ns * ST + ((long long)q * (ng + 1) + g) * 256);
    auto scale = [&](int r, int gi) -> float {
        const uint8_t* rec = side + ((long long)r * ng + gi) * SS;
        return NOUT ? (float)*(const _Float16*)rec
            : DN ? *(const float*)rec : (float)(_Float16)*(const float*)rec;
    };
    for (int i = 0; i < 2; ++i) {
        const int at = i * 32 + lane, t = at >> 4, h = (at >> 3) & 1, j = at & 7;
        const int r = row(t, 2 * j + h);
        // A zero group (its values zero too) keeps the units of the last one.
        float prev = 1.0f, cur = 1.0f;
        for (int gi = 0; gi <= g && gi < ng; ++gi) {
            prev = cur;
            const float v = scale(r, gi);
            if (v != 0.0f) cur = v;
        }
        out[at] = g == ng ? cur : prev / cur;
    }
}
#define TM_PACK(NAME, NOUT, DN) \
__launch_bounds__(32) \
extern "C" __global__ void NAME(const uint8_t* src, uint8_t* dst, int M, int K) { \
    tm_pack_body<NOUT, DN>(src, dst, M, K); \
}
TM_PACK(moe_tm_pack_oq4, 0, 0)
TM_PACK(moe_tm_pack_o1, 1, 0)
TM_PACK(moe_tm_pack_o3, 3, 0)
TM_PACK(moe_tm_pack_oq4_dn, 0, 1)
