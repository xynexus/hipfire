#include <hip/hip_runtime.h>

// AWQ-aware variant of `mq_rotate_x` (in `gemv_mq4g256.hip`).
//
// Phase A Stage A — F2 follow-up. The original `mq_rotate_x` is used as the
// input-rotation stage before the post-projection linear (o_proj / out_proj),
// which Stage A's AWQ whitelist excluded because no AWQ-aware rotate existed
// for that path. This kernel completes the AWQ math `(W·s) · (x/s) = W·x`
// by dividing each input element by `awq_scale[i]` BEFORE the FWHT — exact
// mirror of `fused_rmsnorm_mq_rotate_awq.hip` Phase 1c.
//
// Backward compatibility: this kernel is dispatched ONLY when the upcoming
// linear carries an `awq_scale` GpuTensor. Otherwise the standard
// `mq_rotate_x` runs. Both produce identical output on .hfq files that
// don't carry AWQ scales.
//
// Layout: identical to `mq_rotate_x` aside from the extra divide. See that
// kernel's preamble for FWHT details.
//
// awq_scale: 1D FP32 buffer length K (host-side F16 → F32 conversion happens
// in the loader; see hfq.rs::load_awq_scale).

extern "C" __launch_bounds__(32, 16)
__global__ void rotate_x_mq_awq(
    const float* __restrict__ x_in,
    float* __restrict__ x_out,
    const float* __restrict__ awq_scale,   // [K], FP32
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int K,
    unsigned short* __restrict__ x16,  // optional bf16 copy (hipBLASLt input); x_out may then be null
    const unsigned short* __restrict__ qg16   // optional bf16 [heads x (256 q | 256 gate)] rows: x *= sigmoid(gate)
) {
    const int group = blockIdx.x;
    const int tid = threadIdx.x;
    const int groups_total = K / 256;
    if (group >= groups_total) return;

    const long long batch_off = (long long)blockIdx.y * K;
    const float* x_in_b  = x_in  + batch_off;
          float* x_out_b = x_out + batch_off;

    int d0 = tid * 8;
    int base = group * 256 + d0;

    // AWQ divide + signs1 gather. The divide happens BEFORE the FWHT to
    // mirror the offline weight side `W' = W · diag(s)` — quantize-time
    // pre-scaling cancels the runtime per-channel divide so that
    // `(W·s) · (x/s) = W·x`. awq_scale is 1D length-K, indexed in the
    // unrotated x basis (not FWHT-rotated).
    float gs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    if (qg16) {
        const unsigned short* g = qg16 + 2 * batch_off + group * 512 + 256 + d0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            gs[j] = 1.0f / (1.0f + expf(-__uint_as_float((unsigned int)g[j] << 16)));
    }
    float v0 = (x_in_b[base    ] * gs[0] / awq_scale[base    ]) * signs1[d0    ];
    float v1 = (x_in_b[base + 1] * gs[1] / awq_scale[base + 1]) * signs1[d0 + 1];
    float v2 = (x_in_b[base + 2] * gs[2] / awq_scale[base + 2]) * signs1[d0 + 2];
    float v3 = (x_in_b[base + 3] * gs[3] / awq_scale[base + 3]) * signs1[d0 + 3];
    float v4 = (x_in_b[base + 4] * gs[4] / awq_scale[base + 4]) * signs1[d0 + 4];
    float v5 = (x_in_b[base + 5] * gs[5] / awq_scale[base + 5]) * signs1[d0 + 5];
    float v6 = (x_in_b[base + 6] * gs[6] / awq_scale[base + 6]) * signs1[d0 + 6];
    float v7 = (x_in_b[base + 7] * gs[7] / awq_scale[base + 7]) * signs1[d0 + 7];

    // Local butterfly: strides 1, 2, 4
    float t;
    t = v0; v0 = v0 + v1; v1 = t - v1;
    t = v2; v2 = v2 + v3; v3 = t - v3;
    t = v4; v4 = v4 + v5; v5 = t - v5;
    t = v6; v6 = v6 + v7; v7 = t - v7;

    t = v0; v0 = v0 + v2; v2 = t - v2;
    t = v1; v1 = v1 + v3; v3 = t - v3;
    t = v4; v4 = v4 + v6; v6 = t - v6;
    t = v5; v5 = v5 + v7; v7 = t - v7;

    t = v0; v0 = v0 + v4; v4 = t - v4;
    t = v1; v1 = v1 + v5; v5 = t - v5;
    t = v2; v2 = v2 + v6; v6 = t - v6;
    t = v3; v3 = v3 + v7; v7 = t - v7;

    // Wave butterfly: strides 1-16 in thread space via ds_swizzle.
    #define HBFLY(v, pat, str) do { \
        float _p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (pat))); \
        if (tid & (str)) { (v) = _p - (v); } else { (v) = (v) + _p; } \
    } while(0)

    #define HBFLY8(pat, str) \
        HBFLY(v0,pat,str); HBFLY(v1,pat,str); HBFLY(v2,pat,str); HBFLY(v3,pat,str); \
        HBFLY(v4,pat,str); HBFLY(v5,pat,str); HBFLY(v6,pat,str); HBFLY(v7,pat,str)

    HBFLY8(0x041F, 1);
    HBFLY8(0x081F, 2);
    HBFLY8(0x101F, 4);
    HBFLY8(0x201F, 8);
    HBFLY8(0x401F, 16);
    #undef HBFLY8
    #undef HBFLY

    const float s = 0.0625f;
    float u[8] = {v0 * s * signs2[d0], v1 * s * signs2[d0 + 1], v2 * s * signs2[d0 + 2],
                  v3 * s * signs2[d0 + 3], v4 * s * signs2[d0 + 4], v5 * s * signs2[d0 + 5],
                  v6 * s * signs2[d0 + 6], v7 * s * signs2[d0 + 7]};
    if (x_out) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) x_out_b[base + j] = u[j];
    }
    if (x16) {
        // RNE, as convert_f32_to_bf16.
        unsigned int h[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int a = __float_as_uint(u[2 * j]), c = __float_as_uint(u[2 * j + 1]);
            a = (a + 0x7fffu + ((a >> 16) & 1u)) >> 16;
            c = (c + 0x7fffu + ((c >> 16) & 1u)) >> 16;
            h[j] = a | (c << 16);
        }
        *(uint4*)(x16 + batch_off + base) = make_uint4(h[0], h[1], h[2], h[3]);
    }
}

// The 27B's full-attention Q and K on their way to the KVarN attention, in one
// pass per head row of 256: widen (Q: bf16, the q halves of the gated [q |
// gate] projection), RMS norm, half-split RoPE over the first 64 dims, FWHT.
// Was five passes (f32 store, deinterleave, norm, RoPE, rotate), ~4 ms a layer
// at 2.7K rows. A wave is one head: lane l holds dims l + 32 j, so a RoPE pair
// (i, i + 32) sits in one lane. Grid (heads_q + heads_k, rows).
extern "C" __launch_bounds__(32)
__global__ void fa_qk_norm_rope_rotate(
    const unsigned short* __restrict__ qg16,  // [rows x heads_q x 512]
    float* __restrict__ q,                    // out [rows x heads_q x 256]
    float* __restrict__ k,                    // in/out [rows x heads_k x 256]
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int* __restrict__ positions,
    const float* __restrict__ signs1,
    const float* __restrict__ signs2,
    int heads_q,
    int heads_k,
    int pos_offset,
    float freq_base,
    float eps
) {
    const int l = threadIdx.x, h = blockIdx.x;
    const long long row = blockIdx.y;
    const bool is_q = h < heads_q;
    const unsigned short* qs = qg16 + (row * heads_q + h) * 512 + l;
    float* out = (is_q ? q + (row * heads_q + h) * 256 : k + (row * heads_k + h - heads_q) * 256) + l;
    const float* nw = (is_q ? q_norm : k_norm) + l;

    float v[8], ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = is_q ? __uint_as_float((unsigned int)qs[32 * j] << 16) : out[32 * j];
        ss += v[j] * v[j];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down(ss, o, 32);
    ss = __shfl(ss, 0, 32);
    const float inv = rsqrtf(ss / 256.0f + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = v[j] * nw[32 * j] * inv;

    const float angle = (float)(positions[row] + pos_offset) *
                        (1.0f / powf(freq_base, (float)(2 * l) / 64.0f));
    const float c = cosf(angle), sn = sinf(angle), a = v[0], b = v[1];
    v[0] = a * c - b * sn;
    v[1] = a * sn + b * c;

    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= signs1[l + 32 * j];
    #pragma unroll
    for (int s = 1; s < 8; s <<= 1)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & s)) { const float t = v[j]; v[j] = t + v[j + s]; v[j + s] = t - v[j + s]; }
    #define QKBFLY(pat, str) _Pragma("unroll") for (int j = 0; j < 8; ++j) { \
        const float p = __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v[j]), (pat))); \
        v[j] = (l & (str)) ? p - v[j] : v[j] + p; }
    QKBFLY(0x041F, 1);
    QKBFLY(0x081F, 2);
    QKBFLY(0x101F, 4);
    QKBFLY(0x201F, 8);
    QKBFLY(0x401F, 16);
    #undef QKBFLY
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[32 * j] = v[j] * 0.0625f * signs2[l + 32 * j];
}
