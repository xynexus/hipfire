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

// out[t] += sum_j w[t*k + j] * eo[inv[t*k + j]]: every routed expert's output
// for token row t, in slot order. `inv` maps a (token, slot) to its row in the
// expert-sorted eo. One launch for the layer, no atomics (a token's k rows are
// summed by the thread that owns its output element). grid = [ceil(hidden/256), n].
extern "C" __global__ void moe_combine_sorted(
    float* __restrict__ out,
    const float* __restrict__ eo,
    const int* __restrict__ inv,
    const float* __restrict__ w,
    int hidden, int k
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= hidden) return;
    const long long t = blockIdx.y;
    float acc = out[t * hidden + d];
    for (int j = 0; j < k; ++j) {
        const long long r = inv[t * k + j];
        acc = fmaf(w[t * k + j], eo[r * hidden + d], acc);
    }
    out[t * hidden + d] = acc;
}
