// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

// Routed-expert prefill GEMMs for EVERY expert of a layer in one launch
// (gfx11 wave32 WMMA, f16 activations, f32 accumulate).
//
// The rows routed to an expert are contiguous in X (the caller sorts them by
// expert). `tiles` has one entry per run of rows of one expert: {weight base
// pointer, row0 | nrows << 32}; workgroup (x, y) computes 16 weight rows (x)
// for the token rows of entry y. gate_up (Oq4) entries are 16 rows; down
// (compact, whose dequant patches the overlay and so costs more) entries are
// up to 16 * GMT_TT rows, each weight tile dequantized once for all of them.
// qwen4_exp's batched prefill used to run gather -> rotate -> convert -> GEMM
// -> SwiGLU -> rotate -> quantize -> GEMM -> scatter once per expert: ~10
// launches x 512 experts x 48 layers.
//
// Y is [R][M] (row-major per token row, the layout of the per-expert GEMMs).

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 __attribute__((ext_vector_type(16))) gmt_half16;
typedef float    __attribute__((ext_vector_type(8)))  gmt_float8;

#define GMT_SEXT4(v) ((((int)(v)) << 28) >> 28)
// Token tiles per table entry: an entry covers up to 16 * GMT_TT rows of one
// expert, so its weight tiles are dequantized once for all of them.
#define GMT_TT 4

// Oq4G256 ([M][K/2] nibbles, then [M][K/group] f32 scales): body of
// gemm_oq4_grouped_f16_wmma with the expert and row range taken from `tiles`.
__launch_bounds__(32, 4)
extern "C" __global__ void gemm_oq4_moe_tiles_f16_wmma(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int group
) {
    const int tid = threadIdx.x;
    const int lane = tid & 15;
    const int row_start = blockIdx.x * 16;
    if (row_start >= M) return;
    const uint8_t* W = (const uint8_t*)tiles[2 * blockIdx.y];
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);

    const int a_row = row_start + lane;
    const int safe_a = (a_row < M) ? a_row : (M - 1);
    const int x_row = row0 + ((lane < nrows) ? lane : (nrows - 1));
    const int stride = K / 2;
    const int n_groups = K / group;
    const int tiles_per_group = group / 16;
    const float* Ws = (const float*)(W + (long long)M * stride);
    const uint8_t* w_row = W + (long long)safe_a * stride;
    const float* ws_row = Ws + (long long)safe_a * n_groups;
    const _Float16* x_prow = X + (long long)x_row * K;

    // Two accumulators (even / odd k-tiles) so consecutive WMMAs do not wait
    // on each other; each pair's loads issue before either is dequantized.
    gmt_float8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    gmt_float8 acc1 = acc;
    for (int g = 0; g < n_groups; ++g) {
        const _Float16 sw = (_Float16)ws_row[g];
        const int g_byte = g * (group / 2);
        const _Float16* x_g = x_prow + g * group;
        for (int kt = 0; kt < tiles_per_group; kt += 2) {
            const uint4 pw = *(const uint4*)(w_row + g_byte + kt * 8);
            const gmt_half16 xa = *(const gmt_half16*)(x_g + kt * 16);
            const gmt_half16 xb = *(const gmt_half16*)(x_g + kt * 16 + 16);
            gmt_half16 a, b;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = sw * (_Float16)(float)GMT_SEXT4((pw.x >> (4 * i)) & 0xF);
                a[8 + i] = sw * (_Float16)(float)GMT_SEXT4((pw.y >> (4 * i)) & 0xF);
                b[i] = sw * (_Float16)(float)GMT_SEXT4((pw.z >> (4 * i)) & 0xF);
                b[8 + i] = sw * (_Float16)(float)GMT_SEXT4((pw.w >> (4 * i)) & 0xF);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, xa, acc);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, xb, acc1);
        }
    }
    acc += acc1;
    if (lane < nrows) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int out_row = row_start + 2 * j + (tid >> 4);
            if (out_row < M) Y[(long long)(row0 + lane) * M + out_row] = acc[j];
        }
    }
}

// gemm_oq4_moe_tiles_f16_wmma with the token tile shared through LDS: 8 waves
// (128 weight rows) per workgroup stage each 256-wide K group of the entry's
// 16 activation rows once (double-buffered), instead of every one-wave
// workgroup re-reading the whole 16 x K tile from L2 (80 of them per tile at
// gate_up's M = 1280: ~1.3 TB of L2 traffic per 4.5K-token prefill). Same
// per-wave arithmetic. Requires group == 256. Grid: [ceil(M / 128), n_tiles].
#define GMT_XS (256 + 16)
__launch_bounds__(256)
extern "C" __global__ void gemm_oq4_moe_tiles_f16_wmma_lds(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K
) {
    __shared__ _Float16 xs[2][16 * GMT_XS];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 15;
    const int row_start = blockIdx.x * 128 + wave * 16;
    const uint8_t* W = (const uint8_t*)tiles[2 * blockIdx.y];
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);

    const int a_row = row_start + lane;
    const int safe_a = (a_row < M) ? a_row : (M - 1);
    const int stride = K / 2;
    const int n_groups = K / 256;
    const float* Ws = (const float*)(W + (long long)M * stride);
    const uint8_t* w_row = W + (long long)safe_a * stride;
    const float* ws_row = Ws + (long long)safe_a * n_groups;

    // Staging: thread t copies 16 halves (2 x uint4) of the 16 x 256 group.
    const int st_r = tid >> 4;            // token row 0..15
    const int st_c = (tid & 15) * 16;     // column within the group
    const _Float16* x_src = X + (long long)(row0 + (st_r < nrows ? st_r : nrows - 1)) * K + st_c;
    uint4 pre0 = *(const uint4*)(x_src);
    uint4 pre1 = *(const uint4*)(x_src + 8);

    gmt_float8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    gmt_float8 acc1 = acc;
    for (int g = 0; g < n_groups; ++g) {
        _Float16* buf = xs[g & 1];
        *(uint4*)(buf + st_r * GMT_XS + st_c) = pre0;
        *(uint4*)(buf + st_r * GMT_XS + st_c + 8) = pre1;
        __syncthreads();
        if (g + 1 < n_groups) {
            pre0 = *(const uint4*)(x_src + (g + 1) * 256);
            pre1 = *(const uint4*)(x_src + (g + 1) * 256 + 8);
        }
        const _Float16 sw = (_Float16)ws_row[g];
        const int g_byte = g * 128;
        const _Float16* xr = buf + lane * GMT_XS;
        #pragma unroll 2
        for (int kt = 0; kt < 16; kt += 2) {
            const uint4 pw = *(const uint4*)(w_row + g_byte + kt * 8);
            const gmt_half16 xa = *(const gmt_half16*)(xr + kt * 16);
            const gmt_half16 xb = *(const gmt_half16*)(xr + kt * 16 + 16);
            gmt_half16 a, b;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = sw * (_Float16)(float)GMT_SEXT4((pw.x >> (4 * i)) & 0xF);
                a[8 + i] = sw * (_Float16)(float)GMT_SEXT4((pw.y >> (4 * i)) & 0xF);
                b[i] = sw * (_Float16)(float)GMT_SEXT4((pw.z >> (4 * i)) & 0xF);
                b[8 + i] = sw * (_Float16)(float)GMT_SEXT4((pw.w >> (4 * i)) & 0xF);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, xa, acc);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, xb, acc1);
        }
    }
    acc += acc1;
    if (lane < nrows && row_start < M) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int out_row = row_start + 2 * j + (tid >> 4 & 1);
            if (out_row < M) Y[(long long)(row0 + lane) * M + out_row] = acc[j];
        }
    }
}

// Compact Opus at group 128 (nibbles [M][ng][64], then side records
// [M][ng][block_stride - 64]: f16 scale + n_ov x (u8 idx, i8 val), a later entry
// for the same index superseding an earlier one). Weight = scale * (overlay
// value at its index, else the nibble). f16 activations.
__launch_bounds__(32)
extern "C" __global__ void gemm_oqc128_moe_tiles_f16_wmma(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int block_stride
) {
    const int tid = threadIdx.x;
    const int lane = tid & 15;
    const int row_start = blockIdx.x * 16;
    if (row_start >= M) return;
    const uint8_t* W = (const uint8_t*)tiles[2 * blockIdx.y];
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);
    const int ntt = (nrows + 15) >> 4;

    const int a_row = row_start + lane;
    const int safe_a = (a_row < M) ? a_row : (M - 1);
    const int ng = K >> 7;
    const int side_stride = block_stride - 64;
    const int n_ov = (side_stride - 2) >> 1;
    const uint8_t* n_row = W + (long long)safe_a * ng * 64;
    const uint8_t* s_row = W + (long long)M * ng * 64 + (long long)safe_a * ng * side_stride;
    const _Float16* x_rows[GMT_TT];
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) {
        const int r = t * 16 + lane;
        x_rows[t] = X + (long long)(row0 + (r < nrows ? r : nrows - 1)) * K;
    }

    gmt_float8 acc[GMT_TT];
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) acc[t] = (gmt_float8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < ng; ++g) {
        const uint8_t* sb = s_row + (long long)g * side_stride;
        const _Float16 sw = *(const _Float16*)sb;
        const uint8_t* nib = n_row + (long long)g * 64;
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t p0 = *(const uint32_t*)(nib + kt * 8);
            const uint32_t p1 = *(const uint32_t*)(nib + kt * 8 + 4);
            int q[16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = GMT_SEXT4((p0 >> (4 * i)) & 0xF);
                q[8 + i] = GMT_SEXT4((p1 >> (4 * i)) & 0xF);
            }
            for (int e = 0; e < n_ov; ++e) {
                const int idx = (int)sb[2 + 2 * e] - kt * 16;
                if (idx >= 0 && idx < 16) {
                    const int v = (int)(int8_t)sb[3 + 2 * e];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) if (i == idx) q[i] = v;
                }
            }
            gmt_half16 a;
            #pragma unroll
            for (int i = 0; i < 16; ++i) a[i] = sw * (_Float16)(float)q[i];
            const int koff = g * 128 + kt * 16;
            #pragma unroll
            for (int t = 0; t < GMT_TT; ++t) {
                if (t < ntt) {
                    const gmt_half16 xb = *(const gmt_half16*)(x_rows[t] + koff);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, xb, acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) {
        const int r = t * 16 + lane;
        if (t < ntt && r < nrows) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int out_row = row_start + 2 * j + (tid >> 4);
                if (out_row < M) Y[(long long)(row0 + r) * M + out_row] = acc[t][j];
            }
        }
    }
}

// gemm_oqc128_moe_tiles_f16_wmma with the entry's (up to 16 * GMT_TT) token
// rows shared through LDS per 128-wide K group (double-buffered), 8 waves =
// 128 weight rows per workgroup: the one-wave kernel re-read the whole token
// tile from L2 once per 16 weight rows. Same per-wave arithmetic.
// Grid: [ceil(M / 128), n_tiles]. Block: [256].
#define GMT_CS (128 + 16)
// 8 signed nibbles (nibble i -> half i) as 4 packed f16 pairs, times `sw`.
// Offset-binary nibbles are OR'd under 0x6400 (f16 1024 + u), so `h - 1032` is
// the exact integer and the one f16 multiply rounds exactly as
// `sw * (_Float16)(float)sext4(n)` does: bit-identical, ~half the VALU.
typedef _Float16 __attribute__((ext_vector_type(2))) gmt_half2;
__device__ __forceinline__ void gmt_deq8(uint32_t w, gmt_half2 sw2, _Float16* out) {
    const uint32_t u = w ^ 0x88888888u;
    const uint32_t e = u & 0x0F0F0F0Fu;
    const uint32_t o = (u >> 4) & 0x0F0F0F0Fu;
    const gmt_half2 bias = {(_Float16)1032.0f, (_Float16)1032.0f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sel = (uint32_t)j | 0x0C00u | ((uint32_t)(4 + j) << 16) | 0x0C000000u;
        const uint32_t pr = __builtin_amdgcn_perm(o, e, sel) | 0x64006400u;
        const gmt_half2 v = (__builtin_bit_cast(gmt_half2, pr) - bias) * sw2;
        out[2 * j] = v[0];
        out[2 * j + 1] = v[1];
    }
}

// gemm_oq4_moe_tiles_f16_wmma_lds over entries of up to 16 * GMT_TT token rows:
// each wave dequantizes its 16-row weight fragment ONCE per K step and runs it
// against every token tile of the entry (the 16-row kernel re-dequantized it
// per tile, and was VALU-bound on that). Tokens staged 128 columns at a time
// (double-buffered, 36 KB). Grid: [ceil(M / 128), n_tiles]. Block: [256].
__launch_bounds__(256)
extern "C" __global__ void gemm_oq4_moe_tiles_f16_wmma_lds_tt(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K
) {
    __shared__ _Float16 xs[2][16 * GMT_TT * GMT_CS];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 15;
    const int row_start = blockIdx.x * 128 + wave * 16;
    const uint8_t* W = (const uint8_t*)tiles[2 * blockIdx.y];
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);
    const int ntt = (nrows + 15) >> 4;

    const int a_row = row_start + lane;
    const int safe_a = (a_row < M) ? a_row : (M - 1);
    const int stride = K / 2;
    const int n_steps = K >> 7;
    const float* Ws = (const float*)(W + (long long)M * stride);
    const uint8_t* w_row = W + (long long)safe_a * stride;
    const float* ws_row = Ws + (long long)safe_a * (K >> 8);

    const int st_r = tid >> 2;
    const int st_c = (tid & 3) * 32;
    const bool st_live = st_r < ntt * 16;
    const _Float16* x_src = X + (long long)(row0 + (st_r < nrows ? st_r : nrows - 1)) * K + st_c;
    uint4 pre[4];
    if (st_live) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(x_src + 8 * i);
    }

    // Even and odd 16-column steps accumulate apart and sum at the end: the
    // 16-row kernel's order, so the two agree bit for bit.
    gmt_float8 acc[GMT_TT], acc1[GMT_TT];
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) {
        acc[t] = (gmt_float8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[t] = acc[t];
    }
    for (int s = 0; s < n_steps; ++s) {
        _Float16* buf = xs[s & 1];
        if (st_live) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4*)(buf + st_r * GMT_CS + st_c + 8 * i) = pre[i];
        }
        __syncthreads();
        if (st_live && s + 1 < n_steps) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(x_src + (s + 1) * 128 + 8 * i);
        }
        const _Float16 sw = (_Float16)ws_row[s >> 1];
        const gmt_half2 sw2 = {sw, sw};
        const uint8_t* nib = w_row + s * 64;
        #pragma unroll 2
        for (int kt = 0; kt < 8; kt += 2) {
            const uint4 pw = *(const uint4*)(nib + kt * 8);
            gmt_half16 a, b;
            _Float16 t16[32];
            gmt_deq8(pw.x, sw2, t16);
            gmt_deq8(pw.y, sw2, t16 + 8);
            gmt_deq8(pw.z, sw2, t16 + 16);
            gmt_deq8(pw.w, sw2, t16 + 24);
            #pragma unroll
            for (int i = 0; i < 16; ++i) { a[i] = t16[i]; b[i] = t16[16 + i]; }
            #pragma unroll
            for (int t = 0; t < GMT_TT; ++t) {
                if (t < ntt) {
                    const _Float16* xr = buf + (t * 16 + lane) * GMT_CS + kt * 16;
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a, *(const gmt_half16*)xr, acc[t]);
                    acc1[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        b, *(const gmt_half16*)(xr + 16), acc1[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) acc[t] += acc1[t];
    if (row_start < M) {
        #pragma unroll
        for (int t = 0; t < GMT_TT; ++t) {
            const int r = t * 16 + lane;
            if (t < ntt && r < nrows) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int out_row = row_start + 2 * j + (tid >> 4 & 1);
                    if (out_row < M) Y[(long long)(row0 + r) * M + out_row] = acc[t][j];
                }
            }
        }
    }
}

__launch_bounds__(256)
extern "C" __global__ void gemm_oqc128_moe_tiles_f16_wmma_lds(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K, int block_stride
) {
    __shared__ _Float16 xs[2][16 * GMT_TT * GMT_CS];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 15;
    const int row_start = blockIdx.x * 128 + wave * 16;
    const uint8_t* W = (const uint8_t*)tiles[2 * blockIdx.y];
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);
    const int ntt = (nrows + 15) >> 4;

    const int a_row = row_start + lane;
    const int safe_a = (a_row < M) ? a_row : (M - 1);
    const int ng = K >> 7;
    const int side_stride = block_stride - 64;
    const int n_ov = (side_stride - 2) >> 1;
    const uint8_t* n_row = W + (long long)safe_a * ng * 64;
    const uint8_t* s_row = W + (long long)M * ng * 64 + (long long)safe_a * ng * side_stride;

    // Staging: thread t copies 32 halves of one of the 64 token rows.
    const int st_r = tid >> 2;
    const int st_c = (tid & 3) * 32;
    const bool st_live = st_r < ntt * 16;
    const _Float16* x_src = X + (long long)(row0 + (st_r < nrows ? st_r : nrows - 1)) * K + st_c;
    uint4 pre[4];
    if (st_live) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(x_src + 8 * i);
    }

    gmt_float8 acc[GMT_TT];
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) acc[t] = (gmt_float8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int g = 0; g < ng; ++g) {
        _Float16* buf = xs[g & 1];
        if (st_live) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4*)(buf + st_r * GMT_CS + st_c + 8 * i) = pre[i];
        }
        __syncthreads();
        if (st_live && g + 1 < ng) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(x_src + (g + 1) * 128 + 8 * i);
        }
        const uint8_t* sb = s_row + (long long)g * side_stride;
        const _Float16 sw = *(const _Float16*)sb;
        const uint8_t* nib = n_row + (long long)g * 64;
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t p0 = *(const uint32_t*)(nib + kt * 8);
            const uint32_t p1 = *(const uint32_t*)(nib + kt * 8 + 4);
            int q[16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = GMT_SEXT4((p0 >> (4 * i)) & 0xF);
                q[8 + i] = GMT_SEXT4((p1 >> (4 * i)) & 0xF);
            }
            for (int e = 0; e < n_ov; ++e) {
                const int idx = (int)sb[2 + 2 * e] - kt * 16;
                if (idx >= 0 && idx < 16) {
                    const int v = (int)(int8_t)sb[3 + 2 * e];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) if (i == idx) q[i] = v;
                }
            }
            gmt_half16 a;
            #pragma unroll
            for (int i = 0; i < 16; ++i) a[i] = sw * (_Float16)(float)q[i];
            #pragma unroll
            for (int t = 0; t < GMT_TT; ++t) {
                if (t < ntt) {
                    const gmt_half16 xb =
                        *(const gmt_half16*)(buf + (t * 16 + lane) * GMT_CS + kt * 16);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, xb, acc[t]);
                }
            }
        }
    }
    if (row_start < M) {
        #pragma unroll
        for (int t = 0; t < GMT_TT; ++t) {
            const int r = t * 16 + lane;
            if (t < ntt && r < nrows) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int out_row = row_start + 2 * j + (tid >> 4 & 1);
                    if (out_row < M) Y[(long long)(row0 + r) * M + out_row] = acc[t][j];
                }
            }
        }
    }
}

// gemm_oqc128_moe_tiles_f16_wmma_lds with the oq4 `_tt` inner loop: 16-byte
// nibble loads and gmt_deq8 (two 16-column steps at a time), the side record
// read ONCE per K group, NOUT (1 or 3) overlay entries patched after the
// dequant. The generic body re-read the side bytes from memory on every
// 16-column step in a runtime-length loop: 3 entries ran Flash-Next's gate_up
// at ~29 ms per call against 11.8 for oq4. The patched value is
// sw * (_Float16)v as in the generic body. Even and odd 16-column steps
// accumulate apart (as the oq4 `_tt` kernel does): f32 reassociation only.
template <int NOUT>
__device__ __forceinline__ void gmt_oqc128_tt_body(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    float* __restrict__ Y,
    int M, int K
) {
    __shared__ _Float16 xs[2][16 * GMT_TT * GMT_CS];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 15;
    const int row_start = blockIdx.x * 128 + wave * 16;
    const uint8_t* W = (const uint8_t*)tiles[2 * blockIdx.y];
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);
    const int ntt = (nrows + 15) >> 4;

    const int a_row = row_start + lane;
    const int safe_a = (a_row < M) ? a_row : (M - 1);
    const int ng = K >> 7;
    constexpr int SS = 2 + 2 * NOUT; // side bytes per group
    const uint8_t* n_row = W + (long long)safe_a * ng * 64;
    const uint16_t* s_row =
        (const uint16_t*)(W + (long long)M * ng * 64 + (long long)safe_a * ng * SS);

    const int st_r = tid >> 2;
    const int st_c = (tid & 3) * 32;
    const bool st_live = st_r < ntt * 16;
    const _Float16* x_src = X + (long long)(row0 + (st_r < nrows ? st_r : nrows - 1)) * K + st_c;
    uint4 pre[4];
    if (st_live) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(x_src + 8 * i);
    }

    gmt_float8 acc[GMT_TT], acc1[GMT_TT];
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) {
        acc[t] = (gmt_float8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc1[t] = acc[t];
    }
    for (int g = 0; g < ng; ++g) {
        _Float16* buf = xs[g & 1];
        if (st_live) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) *(uint4*)(buf + st_r * GMT_CS + st_c + 8 * i) = pre[i];
        }
        __syncthreads();
        if (st_live && g + 1 < ng) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) pre[i] = *(const uint4*)(x_src + (g + 1) * 128 + 8 * i);
        }
        const uint16_t* sb = s_row + (long long)g * (SS / 2);
        uint16_t side[1 + NOUT];
        #pragma unroll
        for (int e = 0; e <= NOUT; ++e) side[e] = sb[e];
        const _Float16 sw = __builtin_bit_cast(_Float16, side[0]);
        const gmt_half2 sw2 = {sw, sw};
        int oidx[NOUT];
        _Float16 oval[NOUT];
        #pragma unroll
        for (int e = 0; e < NOUT; ++e) {
            oidx[e] = side[1 + e] & 0xff;
            oval[e] = sw * (_Float16)(float)(int)(int8_t)(side[1 + e] >> 8);
        }
        const uint8_t* nib = n_row + (long long)g * 64;
        #pragma unroll 2
        for (int kt = 0; kt < 8; kt += 2) {
            const uint4 pw = *(const uint4*)(nib + kt * 8);
            _Float16 t16[32];
            gmt_deq8(pw.x, sw2, t16);
            gmt_deq8(pw.y, sw2, t16 + 8);
            gmt_deq8(pw.z, sw2, t16 + 16);
            gmt_deq8(pw.w, sw2, t16 + 24);
            #pragma unroll
            for (int e = 0; e < NOUT; ++e) {
                const int rel = oidx[e] - kt * 16;
                #pragma unroll
                for (int i = 0; i < 32; ++i) t16[i] = (rel == i) ? oval[e] : t16[i];
            }
            gmt_half16 a, b;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { a[i] = t16[i]; b[i] = t16[16 + i]; }
            #pragma unroll
            for (int t = 0; t < GMT_TT; ++t) {
                if (t < ntt) {
                    const _Float16* xr = buf + (t * 16 + lane) * GMT_CS + kt * 16;
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, *(const gmt_half16*)xr, acc[t]);
                    acc1[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, *(const gmt_half16*)(xr + 16), acc1[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < GMT_TT; ++t) acc[t] += acc1[t];
    if (row_start < M) {
        #pragma unroll
        for (int t = 0; t < GMT_TT; ++t) {
            const int r = t * 16 + lane;
            if (t < ntt && r < nrows) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int out_row = row_start + 2 * j + (tid >> 4 & 1);
                    if (out_row < M) Y[(long long)(row0 + r) * M + out_row] = acc[t][j];
                }
            }
        }
    }
}

__launch_bounds__(256)
extern "C" __global__ void gemm_oqc128_moe_tiles_f16_wmma_lds_tt_o1(
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X,
    float* __restrict__ Y, int M, int K, int /*block_stride*/
) {
    gmt_oqc128_tt_body<1>(tiles, X, Y, M, K);
}

__launch_bounds__(256)
extern "C" __global__ void gemm_oqc128_moe_tiles_f16_wmma_lds_tt_o3(
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X,
    float* __restrict__ Y, int M, int K, int /*block_stride*/
) {
    gmt_oqc128_tt_body<3>(tiles, X, Y, M, K);
}

// The `_tt` kernels with NW = 2 weight tiles (32 rows) per wave, GMT_QW = 16
// waves per workgroup (512 weight rows) and GMT_QT = 8 token tiles per entry
// (128 rows): a token tile is read from LDS once for both weight tiles, and
// the nibbles of the NEXT 32 columns are loaded before the current 32 are
// multiplied. NW = 4 needs 256 VGPRs and a scratch frame (2.4x slower).
//
// What bounds these kernels (Qwen4-35B-A3B gate_up, 256 experts [1024 x
// 2048] with 3 overlay entries, 21.7K rows, gfx1151, 6.6 ms at 8 waves and 4
// token tiles): not the WMMAs -- the same time with them removed. Without the
// weight loads 4.1 ms, without the activation staging 5.4, with neither 3.95,
// of which the WMMAs are 1.3. So:
//   - bytes. A workgroup reads its entry's weight rows and stages its entry's
//     activations: 4 token tiles re-read an expert's weights once per 64
//     rows, and 256 weight rows re-read the activations M / 256 times. 8
//     token tiles and 512 weight rows: 5.5 ms. 32 waves a workgroup is slower
//     (8.0), and so is anything that reads a token tile from LDS twice (LDS
//     reads are the next limit at 16 waves).
//   - the weight operand. It is BIAS + value, unscaled (see `xsum`), built
//     with integer ops only; the per-group scale multiplies the accumulator.
//   - codegen: without `-real-true16` the compiler rebuilds the 16-half weight
//     operand from 16-bit subregisters before EVERY WMMA (16 v_mov_b16 + 8
//     shifts, x4 per dequant). The flag line below is for that; the
//     per-function `target("no-real-true16")` attribute removes the moves
//     too but measures 12% slower than the flag.
// One accumulator per output tile. NOUT = 0: Oq4G256 (f32 scale per 256
// columns). NOUT = 1 or 3: compact Opus G128 with that many overlay entries.
// Requires M % 32 == 0 and K % 128 == 0 (256 for Oq4G256). Entries of up to
// 16 * GMT_QT rows. Grid: [ceil(M / 512), n_tiles]. Block: [512].
//
// HIPFIRE_COMPILER_FLAGS: -Xclang -target-feature -Xclang -real-true16
//
// GU = 1 is the gate_up projection with its gather and SwiGLU: the wave's two
// weight tiles are 16 rows of the gate half and the same 16 of the up half (M
// = 2 * inter, gate half first), so Y is [R][inter] = silu(gate) * up and the
// [R][2 * inter] product never reaches memory; and `rows` maps a sorted row to
// its token row in X ([tokens][K], not gathered: the staging loads follow the
// map, which is the whole gather). Grid: [ceil(inter / 256), n_tiles].
typedef uint32_t __attribute__((ext_vector_type(8))) gmt_uint8v;
// 8 nibbles as 4 packed f16 pairs holding 1032 + value (unscaled).
__device__ __forceinline__ void gmt_deq8d(uint32_t w, uint32_t* out) {
    const uint32_t u = w ^ 0x88888888u;
    const uint32_t e = u & 0x0F0F0F0Fu;
    const uint32_t o = (u >> 4) & 0x0F0F0F0Fu;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sel = (uint32_t)j | 0x0C00u | ((uint32_t)(4 + j) << 16) | 0x0C000000u;
        out[j] = __builtin_amdgcn_perm(o, e, sel) | 0x64006400u;
    }
}
// Sum of a staged dword's two f16.
__device__ __forceinline__ float gmt_sum2(uint32_t d) {
    return (float)__builtin_bit_cast(_Float16, (uint16_t)d)
        + (float)__builtin_bit_cast(_Float16, (uint16_t)(d >> 16));
}
__device__ __forceinline__ float gmt_sum8(uint4 v) {
    return (gmt_sum2(v.x) + gmt_sum2(v.y)) + (gmt_sum2(v.z) + gmt_sum2(v.w));
}

#ifndef GMT_NW
#define GMT_NW 2
#endif
// Pairs of 16-column steps the nibble loads run ahead of their use (1, 2 and
// 4 measure the same: the loads cost throughput, not latency).
#define GMT_PD 1
#ifndef GMT_XH
#define GMT_XH 1
#endif
// Waves per workgroup. 8, not 16: 128 output columns a gate_up workgroup
// split Flash-Next's 640 evenly (16 left a third workgroup half idle) and
// give twice the workgroups; bench_moe_tiles on real routing, 16 vs 8 waves:
// Flash-Next gate_up 7.60 vs 7.37 ms, down 3.52 vs 3.26; Qwen4 gate_up 5.45
// vs 5.31, down 2.74 vs 2.70. The FWHT-256 epilogue (`RO` 256) needs 16.
#ifndef GMT_QW
#define GMT_QW 8
#endif
// Token tiles (of 16 rows) per entry. Past 4 the staged activations take one
// LDS buffer and a second barrier a group (two would not fit).
#ifndef GMT_QT
#define GMT_QT 8
#endif
#define GMT_NB (GMT_QT > 4 ? 1 : 2)
// Staging: lanes per token row, and the uint4 (8 columns) each one moves.
#define GMT_TPR (2 * GMT_QW / GMT_QT)
#define GMT_NP (8 * GMT_QT / GMT_QW)
// Sum over each aligned run of GMT_TPR lanes.
__device__ __forceinline__ float gmt_rown_sum(float v) {
#define XM(M) if (GMT_TPR > (M)) { int s_ = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | (M), 0xf, 0xf, true); \
                v += __builtin_bit_cast(float, s_); }
    XM(1) XM(2) XM(4) XM(8)
#undef XM
    return v;
}
// YH: Y holds f16, not f32 (half the store, and half the combine's read). A
// template parameter: as a runtime flag it cost the f32 kernel 25%.
// RO (gate_up only; 128 or 256): Y is the down projection's activation as
// mq_rotate_x_f16 / mq_rotate_x_128_f16 would write it from the f32 SwiGLU
// output -- times signs s1, FWHT over each RO-wide group of the workgroup's 256
// columns, times 1/sqrt(RO) and s2, f16 -- with the same butterfly order, so
// bit-identical without the f32 round trip.
template <int NOUT, int NW, int GU, int YH, int RO = 0>
__device__ __forceinline__ void gmt_q_body(
    const unsigned long long* __restrict__ tiles,
    const _Float16* __restrict__ X,
    const int* __restrict__ rows,
    float* __restrict__ Y,
    int M, int K,
    const float* __restrict__ s1 = nullptr, const float* __restrict__ s2 = nullptr,
    int xpad = 0  // spare halves after each row of X (a padded producer's)
) {
    __shared__ _Float16 xs[GMT_NB][16 * GMT_QT * GMT_CS];
    // The WMMA's weight operand is BIAS + value, unscaled (an exact f16, no
    // arithmetic per weight): a group adds scale * (sum - BIAS * sum(x)), so
    // each staged row carries -BIAS * (its 128-column sum) and the accumulator
    // is kept in units of the current group's scale -- one fma per accumulator
    // register per group where there were a subtract and a multiply per weight.
    __shared__ float xsum[GMT_NB][16 * GMT_QT];
    // A register of the accumulator is one weight row (2j + half), which
    // another lane decodes: scales cross lanes through wave-private LDS.
    __shared__ float rs[GMT_QW][NW][2][8];
    constexpr float BIAS = NOUT == 0 ? 1032.0f : 1152.0f;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 15;
    // Rows between a lane's weight tiles, and the output columns of Y.
    const int wrows = GU ? M / 2 : 16;
    const int out_m = GU ? M / 2 : M;
    const int row_start = GU ? blockIdx.x * (16 * GMT_QW) + wave * 16
                             : blockIdx.x * (16 * GMT_QW * NW) + wave * (16 * NW);
    const bool live = row_start < out_m;
    // The expert's address as an offset from a kernel argument: a pointer cast
    // from the table's integer is FLAT to the compiler (it may be LDS or
    // scratch), and a flat load is waited on with every LDS read.
    const uint8_t* W = (const uint8_t*)tiles
        + (long long)(tiles[2 * blockIdx.y] - (unsigned long long)tiles);
    const unsigned long long meta = tiles[2 * blockIdx.y + 1];
    const int row0 = (int)(meta & 0xffffffffu);
    const int nrows = (int)(meta >> 32);
    const int ntt = (nrows + 15) >> 4;

    const int ng = K >> 7;
    const int n_pairs = K >> 5;
    const long long stride = K / 2;
    // Weight tile w of this lane is row `row_start + wrows * w + lane`.
    const int a_row = live ? row_start + lane : lane;
    const uint8_t* n_row = W + (long long)a_row * stride;
    constexpr int SS = NOUT == 0 ? 4 : 2 + 2 * NOUT; // side bytes per record
    const int n_side = NOUT == 0 ? (K >> 8) : ng;     // records per row
    const uint8_t* s_row = W + (long long)M * stride + (long long)a_row * n_side * SS;
    const long long s_tile = (long long)wrows * n_side * SS;

    // Staging is unconditional (rows past the entry repeat its last row): a
    // load under a divergent branch is spilled to scratch and waited on at once.
    const int st_r = tid / GMT_TPR;
    const int st_c = (tid % GMT_TPR) * (8 * GMT_NP);
    const int st_row = row0 + (st_r < nrows ? st_r : nrows - 1);
    const _Float16* x_src = X + (long long)(GU ? rows[st_row] : st_row) * (K + xpad) + st_c;
    uint4 pre[GMT_NP];
    #pragma unroll
    for (int i = 0; i < GMT_NP; ++i) pre[i] = *(const uint4*)(x_src + 8 * i);
    // Nibbles of the next GMT_PD pairs, and the side record of the next group.
    const int half = (tid >> 4) & 1;
    uint4 nx[GMT_PD][NW];
    uint32_t nsd[NW][SS / 4 + (SS % 4 != 0)];
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        #pragma unroll
        for (int d = 0; d < GMT_PD; ++d)
            nx[d][w] = *(const uint4*)(n_row + w * wrows * stride
                + (GMT_XH ? half : (d < n_pairs ? d : n_pairs - 1)) * 16);
        #pragma unroll
        for (int i = 0; i < SS / 4 + (SS % 4 != 0); ++i)
            nsd[w][i] = *(const uint32_t*)(s_row + w * s_tile + 4 * i);
    }

    gmt_float8 acc[NW][GMT_QT];
    #pragma unroll
    for (int w = 0; w < NW; ++w) {
        #pragma unroll
        for (int t = 0; t < GMT_QT; ++t) acc[w][t] = (gmt_float8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    // This lane's weight rows' scales: of the previous group with a nonzero one.
    float s_cur[NW];
    #pragma unroll
    for (int w = 0; w < NW; ++w) s_cur[w] = 1.0f;
    const int rs_h = lane & 1, rs_j = lane >> 1;
    for (int g = 0; g < ng; ++g) {
        _Float16* buf = xs[g % GMT_NB];
        if (GMT_NB == 1) __syncthreads();
        {
            // The row's GMT_TPR staging lanes are adjacent.
            float sx = 0.0f;
            #pragma unroll
            for (int i = 0; i < GMT_NP; ++i) {
                *(uint4*)(buf + st_r * GMT_CS + st_c + 8 * i) = pre[i];
                sx += gmt_sum8(pre[i]);
            }
            sx = gmt_rown_sum(sx);
            if (tid % GMT_TPR == 0) xsum[g % GMT_NB][st_r] = -BIAS * sx;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < GMT_NP; ++i)
            pre[i] = *(const uint4*)(x_src + (g + 1 < ng ? g + 1 : g) * 128 + 8 * i);
        if (!live) continue;
        float ratio[NW][8];
        // Overlay entry e of a row: `ocode` = 4 * (16-column step) + (source
        // dword) * 2 + (odd nibble), the byte register it lands in; `odel`
        // turns that register's identity byte selector into "byte e of `ov`".
        uint32_t ocode[NW][NOUT + 1], odel[NW][NOUT + 1], ov[NW];
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            {
                // The f16 the scaled form multiplied by. A zero scale (an
                // all-zero group, its values zero too) keeps the units.
                const float swf = NOUT == 0
                    ? (float)(_Float16)__builtin_bit_cast(float, nsd[w][0])
                    : (float)__builtin_bit_cast(_Float16, (uint16_t)(nsd[w][0] & 0xffffu));
                const float s_new = swf != 0.0f ? swf : s_cur[w];
                rs[wave][w][rs_h][rs_j] = s_cur[w] / s_new;
                s_cur[w] = s_new;
            }
            if (NOUT != 0) {
                uint32_t idx[NOUT + 1];
                ov[w] = 0;
                #pragma unroll
                for (int e = 0; e < NOUT; ++e) {
                    // Record: u16 scale, then NOUT x (u8 idx, i8 val).
                    const uint32_t rec = (nsd[w][(1 + e) / 2] >> (16 * ((1 + e) & 1))) & 0xffffu;
                    idx[e] = rec & 0xffu;
                    const uint32_t bp = (idx[e] >> 1) & 3u;
                    ocode[w][e] = ((idx[e] >> 4) << 2) | (((idx[e] >> 3) & 1u) << 1) | (idx[e] & 1u);
                    odel[w][e] = (bp ^ (4u + e)) << (8u * bp);
                    ov[w] |= (((rec >> 8) + 128u) & 0xffu) << (8 * e);
                }
                // A later entry for the same index supersedes an earlier one.
                #pragma unroll
                for (int e = 0; e < NOUT; ++e) {
                    #pragma unroll
                    for (int f = e + 1; f < NOUT; ++f) ocode[w][e] = (idx[e] == idx[f]) ? 0xffu : ocode[w][e];
                }
            }
            // Next group's record (the last group re-reads its own).
            const int gn = (NOUT == 0) ? ((g + 1 < ng ? g + 1 : g) >> 1) : (g + 1 < ng ? g + 1 : g);
            #pragma unroll
            for (int i = 0; i < SS / 4 + (SS % 4 != 0); ++i)
                nsd[w][i] = *(const uint32_t*)(s_row + w * s_tile + (long long)gn * SS + 4 * i);
        }
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) ratio[w][j] = rs[wave][w][half][j];
        }
        #pragma unroll
        for (int t = 0; t < GMT_QT; ++t) {
            if (t < ntt) {
                const float bx = xsum[g % GMT_NB][t * 16 + lane];
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[w][t][j] = fmaf(acc[w][t][j], ratio[w][j], bx);
                }
            }
        }
#if GMT_XH
        // The WMMA wants the weight operand in both half-waves. Lanes 16-31
        // load the NEXT 16-byte step of the same row and the halves swap with
        // v_permlanex16: half the load instructions, 32 bytes of each row's
        // line per instruction instead of 16.
        #pragma unroll 1
        for (int p2 = 0; p2 < 2; ++p2) {
            uint4 X[NW], Yx[NW];
            const int qn = g * 4 + 2 * p2 + 2 + half;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                X[w] = nx[0][w];
                nx[0][w] = *(const uint4*)(n_row + w * wrows * stride
                                           + (long long)(qn < n_pairs ? qn : n_pairs - 1) * 16);
                Yx[w].x = __builtin_amdgcn_permlanex16(X[w].x, X[w].x, 0x76543210u, 0xfedcba98u, false, false);
                Yx[w].y = __builtin_amdgcn_permlanex16(X[w].y, X[w].y, 0x76543210u, 0xfedcba98u, false, false);
                Yx[w].z = __builtin_amdgcn_permlanex16(X[w].z, X[w].z, 0x76543210u, 0xfedcba98u, false, false);
                Yx[w].w = __builtin_amdgcn_permlanex16(X[w].w, X[w].w, 0x76543210u, 0xfedcba98u, false, false);
            }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int p = 2 * p2 + sub;
            uint4 cur[NW];
            #pragma unroll
            for (int w = 0; w < NW; ++w) cur[w] = (sub ^ half) ? Yx[w] : X[w];
#else
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int q = g * 4 + p;
            uint4 cur[NW];
            const int qn = (q + GMT_PD < n_pairs) ? q + GMT_PD : n_pairs - 1;
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                cur[w] = nx[0][w];
                #pragma unroll
                for (int d = 0; d + 1 < GMT_PD; ++d) nx[d][w] = nx[d + 1][w];
                nx[GMT_PD - 1][w] = *(const uint4*)(n_row + w * wrows * stride + (long long)qn * 16);
            }
#endif
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                // Both weight tiles' operands first, then one token tile at a
                // time for both: holding four token tiles with eight
                // accumulator tiles per weight tile spills.
                gmt_half16 a[NW];
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    uint32_t d[8];
                    if (NOUT == 0) {
                        gmt_deq8d(h ? cur[w].z : cur[w].x, d);
                        gmt_deq8d(h ? cur[w].w : cur[w].y, d + 4);
                    } else {
                        // Nibbles as bytes offset by 128 (an overlay value is an
                        // i8), entries patched in with one byte permute per
                        // register, then 1024 + byte as f16 bits: 1152 + value.
                        #pragma unroll
                        for (int sd = 0; sd < 2; ++sd) {
                            const uint32_t src = h ? (sd ? cur[w].w : cur[w].z) : (sd ? cur[w].y : cur[w].x);
                            const uint32_t u = src ^ 0x88888888u;
                            uint32_t eo[2] = {(u & 0x0F0F0F0Fu) + 0x78787878u,
                                              ((u >> 4) & 0x0F0F0F0Fu) + 0x78787878u};
                            #pragma unroll
                            for (int par = 0; par < 2; ++par) {
                                const uint32_t code = (uint32_t)((p * 2 + h) * 4 + sd * 2 + par);
                                uint32_t sel = 0x03020100u;
                                #pragma unroll
                                for (int e = 0; e < NOUT; ++e) sel ^= (ocode[w][e] == code) ? odel[w][e] : 0u;
                                eo[par] = __builtin_amdgcn_perm(ov[w], eo[par], sel);
                            }
                            #pragma unroll
                            for (int j2 = 0; j2 < 4; ++j2) {
                                const uint32_t sj = (uint32_t)j2 | 0x0C00u | ((uint32_t)(4 + j2) << 16) | 0x0C000000u;
                                d[sd * 4 + j2] = __builtin_amdgcn_perm(eo[1], eo[0], sj) | 0x64006400u;
                            }
                        }
                    }
                    a[w] = __builtin_bit_cast(
                        gmt_half16, (gmt_uint8v){d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]});
                }
                #pragma unroll
                for (int t = 0; t < GMT_QT; ++t) {
                    if (t < ntt) {
                        const gmt_half16 x =
                            *(const gmt_half16*)(buf + (t * 16 + lane) * GMT_CS + (p * 2 + h) * 16);
                        #pragma unroll
                        for (int w = 0; w < NW; ++w)
                            acc[w][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[w], x, acc[w][t]);
                    }
                }
            }
        }
#if GMT_XH
        }
#endif
    }
    if constexpr (RO) {
        static_assert(GU && (RO == 128 || RO == 256) && RO <= 16 * GMT_QW,
                      "RO: FWHT groups of 128 or 256 within the workgroup's columns");
        constexpr int RT = RO / 16;  // threads a group
        constexpr int LDR = 16 * GMT_QW + 4;
        static_assert(32 * LDR * 4 <= (int)sizeof(xs), "RO: two token tiles of f32 in xs");
        float sc[NW][8];
        if (live) {
            #pragma unroll
            for (int w = 0; w < NW; ++w) rs[wave][w][rs_h][rs_j] = s_cur[w];
            #pragma unroll
            for (int w = 0; w < NW; ++w) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) sc[w][j] = rs[wave][w][half][j];
            }
        }
        float* lf = (float*)&xs[0][0];
        const int rr = tid / GMT_QW, sub = tid % GMT_QW;
        // Unrolled: a runtime token index into acc would put it in scratch.
        #pragma unroll
        for (int t0 = 0; t0 < GMT_QT; t0 += 2) {
            if (t0 >= ntt) break;  // uniform: the tile's rows are the block's
            __syncthreads();
            if (live) {
                #pragma unroll
                for (int tt = 0; tt < 2; ++tt) {
                    const int t = t0 + tt, r = t * 16 + lane;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float o = 0.0f;
                        if (t < ntt && r < nrows) {
                            const float g = acc[0][t][j] * sc[0][j];
                            o = (g / (1.0f + expf(-g))) * (acc[NW - 1][t][j] * sc[NW - 1][j]);
                        }
                        lf[(tt * 16 + lane) * LDR + wave * 16 + 2 * j + half] = o;
                    }
                }
            }
            __syncthreads();
            const int r = t0 * 16 + rr;
            float v[16];
            const int sp = (sub & (RT - 1)) * 16;  // position in the group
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
            // mq_fwht_narrow's constants.
            const float rs_g = RO == 256 ? 0.0625f : 0.0883883476f;
            if (r < nrows && blockIdx.x * (16 * GMT_QW) + sub * 16 < out_m) {
                uint32_t pk[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const _Float16 a = (_Float16)(v[2 * i] * rs_g * s2[sp + 2 * i]);
                    const _Float16 b = (_Float16)(v[2 * i + 1] * rs_g * s2[sp + 2 * i + 1]);
                    pk[i] = (uint32_t)__builtin_bit_cast(uint16_t, a) | ((uint32_t)__builtin_bit_cast(uint16_t, b) << 16);
                }
                uint4* dst = (uint4*)((_Float16*)Y + (long long)(row0 + r) * out_m + blockIdx.x * (16 * GMT_QW) + sub * 16);
                dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
                dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
            }
        }
    } else if (live) {
        // Back to weight units: each register's own row's last scale.
        float sc[NW][8];
        #pragma unroll
        for (int w = 0; w < NW; ++w) rs[wave][w][rs_h][rs_j] = s_cur[w];
        #pragma unroll
        for (int w = 0; w < NW; ++w) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sc[w][j] = rs[wave][w][half][j];
        }
        #pragma unroll
        for (int w = 0; w < (GU ? 1 : NW); ++w) {
            #pragma unroll
            for (int t = 0; t < GMT_QT; ++t) {
                const int r = t * 16 + lane;
                if (t < ntt && r < nrows) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int out_row = row_start + w * 16 + 2 * j + (tid >> 4 & 1);
                        // expf, as zaya_silu_mul_gate_up_f32 does.
                        const float g = acc[0][t][j] * sc[0][j];
                        const float o =
                            GU ? (g / (1.0f + expf(-g))) * (acc[NW - 1][t][j] * sc[NW - 1][j])
                               : acc[w][t][j] * sc[w][j];
                        const long long at = (long long)(row0 + r) * out_m + out_row;
                        if (YH) ((_Float16*)Y)[at] = (_Float16)o;
                        else Y[at] = o;
                    }
                }
            }
        }
    }
}

// The trailing int is unused (the compact entry points' block stride slot).
#define GMT_Q(NAME, NOUT, YH) \
__launch_bounds__(32 * GMT_QW) \
extern "C" __global__ void NAME( \
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X, \
    float* __restrict__ Y, int M, int K, int \
) { \
    gmt_q_body<NOUT, GMT_NW, 0, YH>(tiles, X, nullptr, Y, M, K); \
}
GMT_Q(gemm_oq4_moe_tiles_f16_wmma_q, 0, 0)
GMT_Q(gemm_oqc128_moe_tiles_f16_wmma_q_o1, 1, 0)
GMT_Q(gemm_oqc128_moe_tiles_f16_wmma_q_o3, 3, 0)
GMT_Q(gemm_oq4_moe_tiles_f16_wmma_q_h, 0, 1)
GMT_Q(gemm_oqc128_moe_tiles_f16_wmma_q_o1_h, 1, 1)
GMT_Q(gemm_oqc128_moe_tiles_f16_wmma_q_o3_h, 3, 1)

#define GMT_QGU(NAME, NOUT) \
__launch_bounds__(32 * GMT_QW) \
extern "C" __global__ void NAME( \
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X, \
    const int* __restrict__ rows, float* __restrict__ Y, int M, int K \
) { \
    gmt_q_body<NOUT, 2, 1, 0>(tiles, X, rows, Y, M, K); \
}
GMT_QGU(gemm_oq4_moe_tiles_f16_wmma_qgu, 0)
GMT_QGU(gemm_oqc128_moe_tiles_f16_wmma_qgu_o1, 1)
GMT_QGU(gemm_oqc128_moe_tiles_f16_wmma_qgu_o3, 3)

// The fused gate_up writing the down projection's FWHT-256-rotated f16
// activation (RO above): Y = [rows][m / 2] f16; m / 2 a multiple of RO.
#define GMT_QGU_R(NAME, NOUT, RO) \
__launch_bounds__(32 * GMT_QW) \
extern "C" __global__ void NAME( \
    const unsigned long long* __restrict__ tiles, const _Float16* __restrict__ X, \
    const int* __restrict__ rows, float* __restrict__ Y, int M, int K, \
    const float* __restrict__ s1, const float* __restrict__ s2, int xpad \
) { \
    gmt_q_body<NOUT, 2, 1, 0, RO>(tiles, X, rows, Y, M, K, s1, s2, xpad); \
}
#if GMT_QW >= 16
GMT_QGU_R(gemm_oq4_moe_tiles_f16_wmma_qgu_r, 0, 256)
GMT_QGU_R(gemm_oqc128_moe_tiles_f16_wmma_qgu_o1_r, 1, 256)
GMT_QGU_R(gemm_oqc128_moe_tiles_f16_wmma_qgu_o3_r, 3, 256)
#endif
GMT_QGU_R(gemm_oq4_moe_tiles_f16_wmma_qgu_r128, 0, 128)
GMT_QGU_R(gemm_oqc128_moe_tiles_f16_wmma_qgu_o1_r128, 1, 128)
GMT_QGU_R(gemm_oqc128_moe_tiles_f16_wmma_qgu_o3_r128, 3, 128)

// out[t] += sum_j w[t*k + j] * eo[inv[t*k + j]]: every routed expert's output
// for token row t, in slot order. `inv` maps a (token, slot) to its row in the
// expert-sorted eo. One launch for the layer, no atomics (a token's k rows are
// summed by the thread that owns its output element). grid = [ceil(hidden/256), n].
extern "C" __global__ void moe_combine_sorted(
    float* __restrict__ out,
    const float* __restrict__ eo,
    const int* __restrict__ inv,
    const float* __restrict__ w,
    int hidden, int k,
    int eo_h  // eo holds f16 (the `_q` kernels' yh)
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= hidden) return;
    const long long t = blockIdx.y;
    float acc = out[t * hidden + d];
    for (int j = 0; j < k; ++j) {
        const long long r = inv[t * k + j];
        const float e = eo_h ? (float)((const _Float16*)eo)[r * hidden + d] : eo[r * hidden + d];
        acc = fmaf(w[t * k + j], e, acc);
    }
    out[t * hidden + d] = acc;
}
