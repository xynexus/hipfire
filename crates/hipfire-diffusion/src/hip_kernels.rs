// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! HIP kernel source strings for the diffusion GPU boundary ops. Compiled only
//! under the `rocm` feature; each constant is the device source for one
//! `*_hip_on_gpu` dispatch in the crate root.

pub(crate) const DIFFUSION_RGB_TENSOR_TO_U8_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_rgb_tensor_to_u8(
    const float* input,
    unsigned char* output,
    int total_pixels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pixels) {
        return;
    }
    int pixels_per_batch = height * width;
    int b = idx / pixels_per_batch;
    int rem = idx - b * pixels_per_batch;
    int y = rem / width;
    int x = rem - y * width;
    for (int c = 0; c < 3; ++c) {
        int input_idx = ((b * 3 + c) * height + y) * width + x;
        float value = input[input_idx] * 0.5f + 0.5f;
        value = fminf(fmaxf(value, 0.0f), 1.0f);
        output[idx * 3 + c] = (unsigned char)floorf(value * 255.0f + 0.5f);
    }
}
"#;

pub(crate) const DIFFUSION_VAE_BOUNDARY_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_rgb_u8_to_vae_nchw_f32(
    const unsigned char* input,
    float* output,
    int total_outputs,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int x = idx % width;
    int t = idx / width;
    int y = t % height;
    t /= height;
    int c = t % 3;
    int b = t / 3;
    int rgb_idx = (b * height * width + y * width + x) * 3 + c;
    output[idx] = ((float)input[rgb_idx]) / 127.5f - 1.0f;
}

extern "C" __global__ void diffusion_vae_moments_to_latents_f32(
    const float* moments,
    float* output,
    int total_outputs,
    int moments_channels,
    int latent_channels,
    int height,
    int width,
    float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int x = idx % width;
    int t = idx / width;
    int y = t % height;
    t /= height;
    int c = t % latent_channels;
    int b = t / latent_channels;
    int moments_idx = ((b * moments_channels + c) * height + y) * width + x;
    output[idx] = moments[moments_idx] * scale;
}
"#;

pub(crate) const DIFFUSION_INPAINT_MASK_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>
#include <math.h>

extern "C" __global__ void diffusion_latent_mask_weights_from_rgb_f32(
    const unsigned char* mask,
    float* output,
    int total_outputs,
    int mask_height,
    int mask_width,
    int latent_height,
    int latent_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int latent_pixels = latent_height * latent_width;
    int b = idx / latent_pixels;
    int rem = idx - b * latent_pixels;
    int y = rem / latent_width;
    int x = rem - y * latent_width;
    int source_y = (y * mask_height) / latent_height;
    int source_x = (x * mask_width) / latent_width;
    int max_y = mask_height > 0 ? mask_height - 1 : 0;
    int max_x = mask_width > 0 ? mask_width - 1 : 0;
    source_y = source_y < max_y ? source_y : max_y;
    source_x = source_x < max_x ? source_x : max_x;
    int mask_idx = (b * mask_height * mask_width + source_y * mask_width + source_x) * 3;
    float luma = ((float)mask[mask_idx] + (float)mask[mask_idx + 1] + (float)mask[mask_idx + 2])
        / (3.0f * 255.0f);
    output[idx] = fminf(fmaxf(luma, 0.0f), 1.0f);
}

extern "C" __global__ void diffusion_masked_rgb_for_inpaint_u8(
    const unsigned char* image,
    const unsigned char* mask,
    unsigned char* output,
    int total_pixels
) {
    int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= total_pixels) {
        return;
    }
    int idx = pixel * 3;
    float weight = ((float)mask[idx] + (float)mask[idx + 1] + (float)mask[idx + 2])
        / (3.0f * 255.0f);
    float keep = 1.0f - fminf(fmaxf(weight, 0.0f), 1.0f);
    output[idx] = (unsigned char)fminf(fmaxf(floorf((float)image[idx] * keep + 0.5f), 0.0f), 255.0f);
    output[idx + 1] = (unsigned char)fminf(fmaxf(floorf((float)image[idx + 1] * keep + 0.5f), 0.0f), 255.0f);
    output[idx + 2] = (unsigned char)fminf(fmaxf(floorf((float)image[idx + 2] * keep + 0.5f), 0.0f), 255.0f);
}

extern "C" __global__ void diffusion_blend_latents_with_mask_f32(
    const float* generated,
    const float* init,
    const float* mask,
    float* output,
    int total_outputs,
    int channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int x = idx % width;
    int t = idx / width;
    int y = t % height;
    t /= height;
    int c = t % channels;
    int b = t / channels;
    int mask_idx = (b * height + y) * width + x;
    float weight = mask[mask_idx];
    output[idx] = init[idx] * (1.0f - weight) + generated[idx] * weight;
}
"#;

pub(crate) const DIFFUSION_EULER_STEP_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>
#include <float.h>

extern "C" __global__ void diffusion_euler_step_f32(
    const float* sample,
    const float* model_output,
    float* output,
    int n,
    float sigma,
    float next_sigma,
    int prediction_type
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float s = sample[idx];
    float m = model_output[idx];
    float derivative = m;
    if (fabsf(sigma) > FLT_MIN) {
        if (prediction_type == 1) {
            derivative = (s - m) / sigma;
        } else if (prediction_type == 2) {
            float sigma_sq = sigma * sigma;
            float denom = sigma_sq + 1.0f;
            float pred_original_sample = m * (-sigma / sqrtf(denom)) + s / denom;
            derivative = (s - pred_original_sample) / sigma;
        }
    }
    output[idx] = s + derivative * (next_sigma - sigma);
}
"#;

pub(crate) const DIFFUSION_DENOISE_VECTOR_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_scale_model_input_f32(
    const float* sample,
    float* output,
    int n,
    float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    output[idx] = sample[idx] * scale;
}

extern "C" __global__ void diffusion_cfg_guidance_f32(
    const float* negative_pred,
    const float* positive_pred,
    float* output,
    int n,
    float cfg_scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float negative = negative_pred[idx];
    float positive = positive_pred[idx];
    output[idx] = negative + cfg_scale * (positive - negative);
}

extern "C" __global__ void diffusion_tensor_add_f32(
    const float* a,
    const float* b,
    float* output,
    int n,
    float unused
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    output[idx] = a[idx] + b[idx];
}

extern "C" __global__ void diffusion_scaled_add_f32(
    const float* a,
    const float* b,
    float* output,
    int n,
    float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    output[idx] = a[idx] + scale * b[idx];
}

extern "C" __global__ void diffusion_center_unet_input_f32(
    const float* sample,
    float* output,
    int n,
    float unused
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    output[idx] = sample[idx] * 2.0f - 1.0f;
}
"#;

pub(crate) const DIFFUSION_TIMESTEP_EMBEDDING_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_timestep_embedding_f32(
    const float* timesteps,
    float* output,
    int total_outputs,
    int dim,
    int half,
    int flip_sin_to_cos,
    float freq_shift
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % dim;
    int row = idx / dim;
    if (half <= 0 || col >= half * 2) {
        output[idx] = 0.0f;
        return;
    }
    int frequency_idx = col < half ? col : col - half;
    float denom = fmaxf((float)half - freq_shift, 1.0f);
    float frequency = expf(-logf(10000.0f) * (float)frequency_idx / denom);
    float value = timesteps[row] * frequency;
    if (col < half) {
        output[idx] = flip_sin_to_cos ? cosf(value) : sinf(value);
    } else {
        output[idx] = flip_sin_to_cos ? sinf(value) : cosf(value);
    }
}
"#;

pub(crate) const DIFFUSION_CONV2D_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_conv2d_nchw_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int total_outputs,
    int batch,
    int in_channels,
    int in_h,
    int in_w,
    int out_channels,
    int out_h,
    int out_w,
    int kernel_h,
    int kernel_w,
    int padding,
    int stride,
    int has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int ox = idx % out_w;
    int t = idx / out_w;
    int oy = t % out_h;
    t /= out_h;
    int oc = t % out_channels;
    int b = t / out_channels;

    float acc = has_bias ? bias[oc] : 0.0f;
    for (int ic = 0; ic < in_channels; ++ic) {
        for (int ky = 0; ky < kernel_h; ++ky) {
            int iy_with_pad = oy * stride + ky;
            if (iy_with_pad < padding || iy_with_pad >= in_h + padding) {
                continue;
            }
            int iy = iy_with_pad - padding;
            for (int kx = 0; kx < kernel_w; ++kx) {
                int ix_with_pad = ox * stride + kx;
                if (ix_with_pad < padding || ix_with_pad >= in_w + padding) {
                    continue;
                }
                int ix = ix_with_pad - padding;
                int input_idx = ((b * in_channels + ic) * in_h + iy) * in_w + ix;
                int weight_idx = ((oc * in_channels + ic) * kernel_h + ky) * kernel_w + kx;
                acc += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[idx] = acc;
}
"#;

// Convolution on the matrix units, as a sum over taps of small GEMMs.
//
// `diffusion_conv_band_nhwc_f16` turns a horizontal band of the f32 NCHW input
// into zero-padded f16 NHWC, channels rounded up to 16. With the weight stored
// `[OC, tap, IC]` (`RocmWeightCache::resident_conv_f16`) both WMMA operands are
// then contiguous 16-element runs: no per-element address arithmetic, which was
// what starved the previous gather-as-you-go kernel.
//
// Each wave owns 32 output channels x 32 output positions and loads every
// operand once for two products. WMMA layout (AMD matrix calculator): operand
// lane t holds row t&15, columns 0..15; D[reg j][lane t] -> (2j+(t>>4), t&15).
pub(crate) const DIFFUSION_CONV2D_WMMA_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float    __attribute__((ext_vector_type(8)))  float8_t;

// A transpose through LDS: a 256-thread block owns 64 band pixels x 32
// channels, reads them along x (coalesced in NCHW) and writes them along c
// (coalesced in NHWC). Reading NCHW with c fastest made every lane of a wave
// touch a different channel plane.
__launch_bounds__(256)
extern "C" __global__ void diffusion_conv_band_nhwc_f16(
    const float* __restrict__ input,   // [IC, IH, IW] of one batch entry
    _Float16*    __restrict__ band,    // [BH, PW, ICP]
    int total, int IC, int ICP, int IH, int IW, int PW,
    int pad, int y0                    // band row 0 is input row y0 - pad
) {
    __shared__ _Float16 tile[32][66];
    const int tid = threadIdx.x;
    const long npix = total / ICP;
    const long p0 = (long)blockIdx.x * 64;
    const int c0 = blockIdx.y * 32;
    {
        const int tx = tid & 63;
        const long pix = p0 + tx;
        const int x = (int)(pix % PW) - pad;
        const int y = (int)(pix / PW) + y0 - pad;
        const bool inside = pix < npix && x >= 0 && x < IW && y >= 0 && y < IH;
        const long base = (long)y * IW + x;
        #pragma unroll
        for (int cl = tid >> 6; cl < 32; cl += 4) {
            const int c = c0 + cl;
            float v = 0.0f;
            if (inside && c < IC) v = input[(long)c * IH * IW + base];
            tile[cl][tx] = (_Float16)v;
        }
    }
    __syncthreads();
    const int cl = tid & 31;
    if (c0 + cl >= ICP) return;
    #pragma unroll
    for (int pl = tid >> 5; pl < 64; pl += 8) {
        const long pix = p0 + pl;
        if (pix < npix) band[pix * ICP + c0 + cl] = tile[cl][pl];
    }
}

// One wave owns MT*16 output channels x NT*16 positions: MT+NT operand loads
// feed MT*NT WMMAs. Rows past OC read row OC-1 and are never stored.
template <int MT, int NT>
__device__ __forceinline__ void conv2d_wmma_tile(
    const _Float16* __restrict__ W, const _Float16* __restrict__ X,
    float* __restrict__ Y, int OC, int OHW, int OW, int n0, int n_band,
    int ICP, int PW, int KH, int KW, int stride
) {
    const int tid = threadIdx.x, t = tid & 15, hi = tid >> 4;
    const int r0 = blockIdx.x * (16 * MT);
    const int p0 = blockIdx.y * (16 * NT);
    const _Float16* wp[MT];
    const _Float16* xp[NT];
    #pragma unroll
    for (int h = 0; h < MT; h++)
        wp[h] = W + (long)min(r0 + 16 * h + t, OC - 1) * KH * KW * ICP;
    #pragma unroll
    for (int h = 0; h < NT; h++) {
        int n = min(p0 + 16 * h + t, n_band - 1);
        xp[h] = X + ((long)(n / OW) * stride * PW + (n % OW) * stride) * ICP;
    }
    float8_t acc[MT][NT];
    #pragma unroll
    for (int i = 0; i < MT; i++)
        #pragma unroll
        for (int k = 0; k < NT; k++) acc[i][k] = (float8_t)(0.0f);

    for (int ky = 0; ky < KH; ky++) {
        for (int kx = 0; kx < KW; kx++) {
            const int wo = (ky * KW + kx) * ICP;
            const long xo = (long)(ky * PW + kx) * ICP;
            for (int c = 0; c < ICP; c += 16) {
                half16_t a[MT], b[NT];
                #pragma unroll
                for (int i = 0; i < MT; i++) a[i] = *(const half16_t*)(wp[i] + wo + c);
                #pragma unroll
                for (int k = 0; k < NT; k++) b[k] = *(const half16_t*)(xp[k] + xo + c);
                #pragma unroll
                for (int i = 0; i < MT; i++)
                    #pragma unroll
                    for (int k = 0; k < NT; k++)
                        acc[i][k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[k], acc[i][k]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < MT; i++)
        #pragma unroll
        for (int k = 0; k < NT; k++) {
            int n = p0 + 16 * k + t;
            if (n >= n_band) continue;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int r = r0 + 16 * i + 2 * j + hi;
                if (r < OC) Y[(long)r * OHW + n0 + n] = acc[i][k][j];
            }
        }
}

// Implicit GEMM through LDS: a 128-thread block owns 128 output channels x 128
// positions, each wave a 64x64 quarter (4x4 WMMA tiles). K walks taps then
// 32-channel slices (ICP % 32 == 0); both operand tiles of the next K step are
// loaded from global into registers while the current one is multiplied out of
// LDS, so every operand crosses L2 once per block instead of once per wave.
#define LDS_K 32
#define LDS_STRIDE (LDS_K + 8)   // halves; +16 B per row breaks bank conflicts
__launch_bounds__(128)
extern "C" __global__ void diffusion_conv2d_wmma_f16_lds(
    const _Float16* __restrict__ W, const _Float16* __restrict__ X,
    float* __restrict__ Y, int OC, int OHW, int OW, int n0, int n_band,
    int ICP, int PW, int KH, int KW, int stride
) {
    __shared__ _Float16 As[2][128 * LDS_STRIDE];
    __shared__ _Float16 Bs[2][128 * LDS_STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, t = lane & 15, hi = lane >> 4;
    const int wave = tid >> 5, wm = wave & 1, wn = wave >> 1;
    const int r0 = blockIdx.x * 128, p0 = blockIdx.y * 128;

    // Loader: thread tid moves row (tid) of both tiles, 32 halves = 4 x 16 B.
    const _Float16* wrow = W + (long)min(r0 + tid, OC - 1) * KH * KW * ICP;
    const int n = min(p0 + tid, n_band - 1);
    const _Float16* xrow = X + ((long)(n / OW) * stride * PW + (n % OW) * stride) * ICP;
    const int csteps = ICP / LDS_K, ksteps = KH * KW * csteps;

    typedef _Float16 __attribute__((ext_vector_type(8))) half8_t;
    half8_t ra[4], rb[4];
    auto fetch = [&](int ks) {
        const int tap = ks / csteps, c = (ks - tap * csteps) * LDS_K;
        const int ky = tap / KW, kx = tap - ky * KW;
        const half8_t* wa = (const half8_t*)(wrow + tap * ICP + c);
        const half8_t* xb = (const half8_t*)(xrow + (long)(ky * PW + kx) * ICP + c);
        #pragma unroll
        for (int q = 0; q < 4; q++) { ra[q] = wa[q]; rb[q] = xb[q]; }
    };
    auto stash = [&](int buf) {
        half8_t* a = (half8_t*)(As[buf] + tid * LDS_STRIDE);
        half8_t* b = (half8_t*)(Bs[buf] + tid * LDS_STRIDE);
        #pragma unroll
        for (int q = 0; q < 4; q++) { a[q] = ra[q]; b[q] = rb[q]; }
    };

    float8_t acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int k = 0; k < 4; k++) acc[i][k] = (float8_t)(0.0f);

    fetch(0);
    stash(0);
    __syncthreads();
    for (int ks = 0; ks < ksteps; ks++) {
        const int buf = ks & 1;
        if (ks + 1 < ksteps) fetch(ks + 1);
        #pragma unroll
        for (int kk = 0; kk < LDS_K; kk += 16) {
            half16_t a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
                a[i] = *(const half16_t*)(As[buf] + (wm * 64 + i * 16 + t) * LDS_STRIDE + kk);
            #pragma unroll
            for (int k = 0; k < 4; k++)
                b[k] = *(const half16_t*)(Bs[buf] + (wn * 64 + k * 16 + t) * LDS_STRIDE + kk);
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int k = 0; k < 4; k++)
                    acc[i][k] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[k], acc[i][k]);
        }
        if (ks + 1 < ksteps) stash(buf ^ 1);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int nn = p0 + wn * 64 + 16 * k + t;
            if (nn >= n_band) continue;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const int r = r0 + wm * 64 + 16 * i + 2 * j + hi;
                if (r < OC) Y[(long)r * OHW + n0 + nn] = acc[i][k][j];
            }
        }
}

#define CONV2D_WMMA_ARGS \
    const _Float16* __restrict__ W, const _Float16* __restrict__ X, \
    float* __restrict__ Y, int OC, int OHW, int OW, int n0, int n_band, \
    int ICP, int PW, int KH, int KW, int stride
#define CONV2D_WMMA_PASS W, X, Y, OC, OHW, OW, n0, n_band, ICP, PW, KH, KW, stride

__launch_bounds__(32)
extern "C" __global__ void diffusion_conv2d_wmma_f16(CONV2D_WMMA_ARGS) {
    conv2d_wmma_tile<2, 2>(CONV2D_WMMA_PASS);
}

__launch_bounds__(32)
extern "C" __global__ void diffusion_conv2d_wmma_f16_4x4(CONV2D_WMMA_ARGS) {
    conv2d_wmma_tile<4, 4>(CONV2D_WMMA_PASS);
}
"#;

pub(crate) const DIFFUSION_F32_TO_F16_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

extern "C" __global__ void diffusion_f32_to_f16(
    const float* input,
    _Float16* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = (_Float16)input[idx];
    }
}
"#;

pub(crate) const DIFFUSION_CONV_BIAS_NCHW_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// Add a per-output-channel bias to an NCHW output [B, OC, OH*OW].
extern "C" __global__ void diffusion_conv_bias_nchw_f32(
    float* output,
    const float* bias,
    int total,
    int spatial,
    int out_channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int oc = (idx / spatial) % out_channels;
    output[idx] += bias[oc];
}
"#;

pub(crate) const DIFFUSION_GROUP_NORM_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_group_norm_nchw_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int total_elements,
    int channels,
    int height,
    int width,
    int groups,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }
    int t = idx / width;
    t /= height;
    int c = t % channels;
    int b = t / channels;
    int channels_per_group = channels / groups;
    int group = c / channels_per_group;
    int c_start = group * channels_per_group;
    int c_end = c_start + channels_per_group;
    int elems_per_group = channels_per_group * height * width;

    float sum = 0.0f;
    for (int gc = c_start; gc < c_end; ++gc) {
        for (int gy = 0; gy < height; ++gy) {
            for (int gx = 0; gx < width; ++gx) {
                int sample_idx = ((b * channels + gc) * height + gy) * width + gx;
                sum += input[sample_idx];
            }
        }
    }
    float mean = sum / (float)elems_per_group;

    float var_sum = 0.0f;
    for (int gc = c_start; gc < c_end; ++gc) {
        for (int gy = 0; gy < height; ++gy) {
            for (int gx = 0; gx < width; ++gx) {
                int sample_idx = ((b * channels + gc) * height + gy) * width + gx;
                float centered = input[sample_idx] - mean;
                var_sum += centered * centered;
            }
        }
    }
    float inv_std = rsqrtf(var_sum / (float)elems_per_group + eps);
    output[idx] = (input[idx] - mean) * inv_std * weight[c] + bias[c];
}
"#;

// Phase 3 — two-pass group-norm.
//
// The single-kernel `diffusion_group_norm_nchw_f32` above recomputes the full
// per-group mean and variance reduction *inside every output thread*, i.e.
// O(N * group_size) ~ O((H*W)^2) per call. At VAE-decode resolutions that
// dominates wall-clock. These two kernels split it into an O(N) reduction
// (one wave per (batch, group), pure register + wave-shuffle, no LDS — so it
// is wedge-safe on gfx1103) followed by an O(N) elementwise apply.

// Phase 3 — per-row bias for the WMMA linear. The WMMA GEMM writes
// Y[rows, out_features] row-major with no bias; this adds bias[out] to every row.
pub(crate) const DIFFUSION_ROW_BIAS_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_row_bias_f32(
    float* output,
    const float* bias,
    int total,
    int out_features
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    output[idx] += bias[idx % out_features];
}
"#;

pub(crate) const DIFFUSION_GROUP_NORM_STATS_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// One workgroup per (batch, group). A group's channels are contiguous in NCHW
// within a batch, so its elements are one contiguous span. Two passes over that
// span (mean, then sum of squared deviations) match the CPU reference formula
// and avoid catastrophic cancellation.
__device__ __forceinline__ float group_sum(float value, float* waves) {
    for (int off = 16; off > 0; off >>= 1) value += __shfl_down(value, off);
    const int wave = threadIdx.x >> 5, n = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) waves[wave] = value;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < n; i++) total += waves[i];
    __syncthreads();
    return total;
}

extern "C" __global__ void diffusion_group_norm_stats_f32(
    const float* input,
    float* mean_out,
    float* inv_std_out,
    int channels,
    int height,
    int width,
    int groups,
    float eps
) {
    __shared__ float waves[32];
    int bg = blockIdx.x;                 // 0 .. batch*groups - 1
    int group = bg % groups;
    int b = bg / groups;
    int cpg = channels / groups;
    long hw = (long)height * (long)width;
    long group_size = (long)cpg * hw;
    const float* x = input + ((long)b * channels + (long)group * cpg) * hw;
    const int step = blockDim.x;

    float s = 0.0f;
    for (long i = threadIdx.x; i < group_size; i += step) s += x[i];
    float mean = group_sum(s, waves) / (float)group_size;

    float vs = 0.0f;
    for (long i = threadIdx.x; i < group_size; i += step) {
        float d = x[i] - mean;
        vs += d * d;
    }
    vs = group_sum(vs, waves);
    if (threadIdx.x == 0) {
        mean_out[bg] = mean;
        inv_std_out[bg] = rsqrtf(vs / (float)group_size + eps);
    }
}
"#;

pub(crate) const DIFFUSION_GROUP_NORM_APPLY_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_group_norm_apply_f32(
    const float* input,
    const float* mean_in,
    const float* inv_std_in,
    const float* weight,
    const float* bias,
    float* output,
    int total_elements,
    int channels,
    int height,
    int width,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }
    long hw = (long)height * (long)width;
    int c = (int)((idx / hw) % channels);
    int b = (int)(idx / ((long)channels * hw));
    int cpg = channels / groups;
    int group = c / cpg;
    int bg = b * groups + group;
    float mean = mean_in[bg];
    float inv_std = inv_std_in[bg];
    output[idx] = (input[idx] - mean) * inv_std * weight[c] + bias[c];
}
"#;

pub(crate) const DIFFUSION_SILU_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_silu_f32(
    const float* input,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float value = input[idx];
    output[idx] = value / (1.0f + expf(-value));
}
"#;

pub(crate) const DIFFUSION_LEAKY_RELU_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_leaky_relu_f32(
    const float* input,
    float* output,
    int n,
    float alpha
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float value = input[idx];
    output[idx] = value >= 0.0f ? value : alpha * value;
}
"#;

pub(crate) const DIFFUSION_QUICK_GELU_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_quick_gelu_f32(
    const float* input,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float value = input[idx];
    output[idx] = value / (1.0f + expf(-1.702f * value));
}

extern "C" __global__ void diffusion_gelu_f32(
    const float* input,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float value = input[idx];
    output[idx] = 0.5f * value * (1.0f + erff(value * 0.70710678f));
}

extern "C" __global__ void diffusion_gelu_tanh_f32(
    const float* input,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float value = input[idx];
    float arg = 0.7978845608f * (value + 0.044715f * value * value * value);
    output[idx] = 0.5f * value * (1.0f + tanhf(arg));
}
"#;

pub(crate) const DIFFUSION_CLIP_EMBEDDINGS_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_clip_token_position_embedding_f32(
    const float* token_embedding,
    const float* position_embedding,
    const unsigned int* tokens,
    float* output,
    int total_outputs,
    int hidden
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % hidden;
    int pos = idx / hidden;
    unsigned int token = tokens[pos];
    output[idx] = token_embedding[token * hidden + col] + position_embedding[pos * hidden + col];
}
"#;

pub(crate) const DIFFUSION_UPSAMPLE_NEAREST2D_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_upsample_nearest2d_nchw_f32(
    const float* input,
    float* output,
    int total_outputs,
    int channels,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int ox = idx % out_w;
    int t = idx / out_w;
    int oy = t % out_h;
    t /= out_h;
    int c = t % channels;
    int b = t / channels;
    int iy = oy / scale;
    int ix = ox / scale;
    int input_idx = ((b * channels + c) * in_h + iy) * in_w + ix;
    output[idx] = input[input_idx];
}
"#;

pub(crate) const DIFFUSION_PIXEL_UNSHUFFLE_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// Space-to-depth by `scale` (inverse of pixel-shuffle), NCHW. Matches
// PyTorch/basicsr pixel_unshuffle: for an r=scale block, output channel
// c_out = c * r*r + dy * r + dx gathers input[n, c, oh*r + dy, ow*r + dx].
// Used by the RealESRGAN x2 (RRDBNet) input stage.
extern "C" __global__ void diffusion_pixel_unshuffle_nchw_f32(
    const float* input,
    float* output,
    int total_outputs,
    int out_channels,
    int out_h,
    int out_w,
    int scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int ow = idx % out_w;
    int t = idx / out_w;
    int oh = t % out_h;
    t /= out_h;
    int c_out = t % out_channels;
    int b = t / out_channels;

    int rr = scale * scale;
    int in_channels = out_channels / rr;
    int c = c_out / rr;
    int rem = c_out - c * rr;
    int dy = rem / scale;
    int dx = rem - dy * scale;

    int in_h = out_h * scale;
    int in_w = out_w * scale;
    int ih = oh * scale + dy;
    int iw = ow * scale + dx;
    int input_idx = ((b * in_channels + c) * in_h + ih) * in_w + iw;
    output[idx] = input[input_idx];
}
"#;

pub(crate) const DIFFUSION_LAYOUT_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_add_channel_bias_nchw_f32(
    const float* input,
    const float* bias,
    float* output,
    int total_elements,
    int channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }
    int t = idx / width;
    t /= height;
    int c = t % channels;
    int b = t / channels;
    output[idx] = input[idx] + bias[b * channels + c];
}

extern "C" __global__ void diffusion_nchw_to_bsc_f32(
    const float* input,
    float* output,
    int total_elements,
    int channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }
    int x = idx % width;
    int t = idx / width;
    int y = t % height;
    t /= height;
    int c = t % channels;
    int b = t / channels;
    int seq = height * width;
    int s = y * width + x;
    output[(b * seq + s) * channels + c] = input[idx];
}

extern "C" __global__ void diffusion_bsc_to_nchw_f32(
    const float* input,
    float* output,
    int total_elements,
    int channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) {
        return;
    }
    int x = idx % width;
    int t = idx / width;
    int y = t % height;
    t /= height;
    int c = t % channels;
    int b = t / channels;
    int seq = height * width;
    int s = y * width + x;
    output[idx] = input[(b * seq + s) * channels + c];
}
"#;

pub(crate) const DIFFUSION_CONCAT_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_concat_channels_nchw_f32(
    const float* a,
    const float* b,
    float* output,
    int total_outputs,
    int a_channels,
    int b_channels,
    int height,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int out_channels = a_channels + b_channels;
    int x = idx % width;
    int t = idx / width;
    int y = t % height;
    t /= height;
    int c = t % out_channels;
    int batch = t / out_channels;
    if (c < a_channels) {
        output[idx] = a[((batch * a_channels + c) * height + y) * width + x];
    } else {
        int bc = c - a_channels;
        output[idx] = b[((batch * b_channels + bc) * height + y) * width + x];
    }
}

extern "C" __global__ void diffusion_concat_last_dim_f32(
    const float* a,
    const float* b,
    float* output,
    int total_outputs,
    int left_width,
    int right_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int out_width = left_width + right_width;
    int col = idx % out_width;
    int row = idx / out_width;
    if (col < left_width) {
        output[idx] = a[row * left_width + col];
    } else {
        output[idx] = b[row * right_width + (col - left_width)];
    }
}

extern "C" __global__ void diffusion_concat_sequence_3d_f32(
    const float* left,
    const float* right,
    float* output,
    int total_outputs,
    int left_seq,
    int right_seq,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % width;
    int token = (idx / width) % (left_seq + right_seq);
    int batch = idx / (width * (left_seq + right_seq));
    if (token < left_seq) {
        output[idx] = left[(batch * left_seq + token) * width + col];
    } else {
        output[idx] = right[(batch * right_seq + token - left_seq) * width + col];
    }
}

extern "C" __global__ void diffusion_slice_sequence_3d_f32(
    const float* input,
    float* output,
    int total_outputs,
    int input_seq,
    int start,
    int output_seq,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % width;
    int token = (idx / width) % output_seq;
    int batch = idx / (width * output_seq);
    output[idx] = input[(batch * input_seq + start + token) * width + col];
}

extern "C" __global__ void diffusion_slice_last_dim_3d_f32(
    const float* input,
    float* output,
    int total_outputs,
    int input_width,
    int start,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % output_width;
    int row = idx / output_width;
    output[idx] = input[row * input_width + start + col];
}
"#;

pub(crate) const DIFFUSION_LINEAR_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_linear_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int total_outputs,
    int in_features,
    int out_features,
    int has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int out_col = idx % out_features;
    int row = idx / out_features;
    int input_row = row * in_features;
    int weight_row = out_col * in_features;
    float acc = has_bias ? bias[out_col] : 0.0f;
    for (int k = 0; k < in_features; ++k) {
        acc += input[input_row + k] * weight[weight_row + k];
    }
    output[idx] = acc;
}
"#;

// Phase 3 — wave-per-row layer-norm. The naive kernel below recomputes the full
// per-row mean+variance reduction inside every output thread (O(rows*cols^2)).
// This assigns one wave (32 lanes) per row: lanes stride over cols, reduce via
// __shfl for mean then variance, and write the row's outputs — O(rows*cols), no
// LDS (wedge-safe on gfx1103). Used by the resident path; the naive kernel stays
// for the preflight probe.
pub(crate) const DIFFUSION_LAYER_NORM_ROWS_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_layer_norm_rows_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int rows,
    int cols,
    float eps
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int row = blockIdx.x * (blockDim.x >> 5) + wave;
    if (row >= rows) {
        return;
    }
    long base = (long)row * cols;

    float s = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        s += input[base + c];
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down(s, off);
    }
    float mean = __shfl(s, 0) / (float)cols;

    float vs = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float d = input[base + c] - mean;
        vs += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) {
        vs += __shfl_down(vs, off);
    }
    float inv_std = rsqrtf(__shfl(vs, 0) / (float)cols + eps);

    for (int c = lane; c < cols; c += 32) {
        output[base + c] = (input[base + c] - mean) * inv_std * weight[c] + bias[c];
    }
}

extern "C" __global__ void diffusion_layer_norm_no_affine_rows_f32(
    const float* input,
    float* output,
    int rows,
    int cols,
    float eps
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int row = blockIdx.x * (blockDim.x >> 5) + wave;
    if (row >= rows) {
        return;
    }
    long base = (long)row * cols;
    float s = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        s += input[base + c];
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down(s, off);
    }
    float mean = __shfl(s, 0) / (float)cols;
    float vs = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float d = input[base + c] - mean;
        vs += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) {
        vs += __shfl_down(vs, off);
    }
    float inv_std = rsqrtf(__shfl(vs, 0) / (float)cols + eps);
    for (int c = lane; c < cols; c += 32) {
        output[base + c] = (input[base + c] - mean) * inv_std;
    }
}
"#;

pub(crate) const DIFFUSION_RMS_NORM_ROWS_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// Weighted RMSNorm, wave-per-row, single reduction pass, no LDS (gfx1103-safe).
// out[c] = x[c] / sqrt(mean(x^2) + eps) * weight[c]. Matches the CPU
// rms_norm_3d reference exactly. With `shift`/`scale` ([batch, cols], rows in
// batches of `seq`) the adaLN modulation follows in the same pass:
// out = norm * (1 + scale) + shift, as diffusion_modulate_3d_f32 computes it.
extern "C" __global__ void diffusion_rms_norm_rows_f32(
    const float* input,
    const float* weight,
    float* output,
    int rows,
    int cols,
    float eps,
    const float* shift,
    const float* scale,
    const float* cos_tab,
    const float* sin_tab,
    int seq,
    int heads
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int row = blockIdx.x * (blockDim.x >> 5) + wave;
    if (row >= rows) {
        return;
    }
    long base = (long)row * cols;

    // Unrolled so a lane has several loads in flight; the sum keeps its order.
    float ss = 0.0f;
    #pragma unroll 8
    for (int c = lane; c < cols; c += 32) {
        float v = input[base + c];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down(ss, off);
    }
    float inv_rms = rsqrtf(__shfl(ss, 0) / (float)cols + eps);

    if (cos_tab) {
        // Rows are heads of `heads` per token; interleaved-pair RoPE as
        // diffusion_rope_qwen_f32 applies it, the pair partner one lane over
        // (cols is a multiple of 32, so every lane runs every iteration).
        const long freq = (long)((row / heads) % seq) * (cols >> 1);
        #pragma unroll 4
        for (int c = lane; c < cols; c += 32) {
            const float own = input[base + c] * inv_rms * weight[c];
            const float other = __shfl_xor(own, 1);
            const float cs = cos_tab[freq + (c >> 1)], sn = sin_tab[freq + (c >> 1)];
            output[base + c] = (c & 1) ? other * sn + own * cs : own * cs - other * sn;
        }
        return;
    }
    if (shift) {
        const long mod = (long)(row / seq) * cols;
        #pragma unroll 8
        for (int c = lane; c < cols; c += 32) {
            const float normed = input[base + c] * inv_rms * weight[c];
            output[base + c] = normed * (1.0f + scale[mod + c]) + shift[mod + c];
        }
        return;
    }
    for (int c = lane; c < cols; c += 32) {
        output[base + c] = input[base + c] * inv_rms * weight[c];
    }
}
"#;

pub(crate) const DIFFUSION_LAYER_NORM_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_layer_norm_f32(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int total_outputs,
    int cols,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % cols;
    int row = idx / cols;
    int base = row * cols;

    float sum = 0.0f;
    for (int k = 0; k < cols; ++k) {
        sum += input[base + k];
    }
    float mean = sum / (float)cols;

    float var_sum = 0.0f;
    for (int k = 0; k < cols; ++k) {
        float centered = input[base + k] - mean;
        var_sum += centered * centered;
    }
    float inv_std = rsqrtf(var_sum / (float)cols + eps);
    output[idx] = (input[idx] - mean) * inv_std * weight[col] + bias[col];
}
"#;

pub(crate) const DIFFUSION_SOFTMAX_ROWS_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_softmax_rows_f32(
    const float* input,
    float* output,
    int rows,
    int cols
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    int base = row * cols;
    float max_value = input[base];
    for (int col = 1; col < cols; ++col) {
        max_value = fmaxf(max_value, input[base + col]);
    }

    float sum = 0.0f;
    for (int col = 0; col < cols; ++col) {
        float value = expf(input[base + col] - max_value);
        output[base + col] = value;
        sum += value;
    }
    if (sum > 0.0f) {
        for (int col = 0; col < cols; ++col) {
            output[base + col] /= sum;
        }
    }
}
"#;

// Flash attention on the matrix units (f16 operands, f32 accumulators).
//
// A wave owns 16 queries of one (batch, head) and streams the keys 16 at a
// time. Both products are taken transposed — K.Qt and Vt.Pt — so that in every
// result lane t&15 is the query: the running max, the softmax sum and the
// rescale of the accumulators stay lane-local, with one half-wave swap per key
// tile instead of a five-step reduction per score.
//
// NP = head_dim/16 score tiles. ND value tiles are accumulated per wave; when
// ND < NP (wide heads, where NP accumulators do not fit in registers) several
// waves share a query tile and each recomputes the scores.
pub(crate) const DIFFUSION_WMMA_ATTENTION_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float    __attribute__((ext_vector_type(8)))  float8_t;

// Value of the same lane in the other half-wave.
__device__ __forceinline__ unsigned swap_u32(unsigned x) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
}

// [batch, seq, hidden] f32 -> f16 tiles of 16 positions, contiguous per head, so a
// wave reads whole cache lines: [batch, head, tile, position, dim] for queries and
// keys, [batch, head, tile, dim, position] for values. Short tiles end in zeros.
extern "C" __global__ void diffusion_attention_pack_f16(
    const float* __restrict__ in, _Float16* __restrict__ out,
    int total, int seq, int seqp, int hidden, int heads, int values
) {
    // Threads follow the input's rows: across them, a 3072-wide input packs at a
    // quarter of the speed.
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned)total) return;
    const unsigned dims = hidden / heads, row = i / hidden, col = i % hidden;
    const unsigned s = row % seqp, b = row / seqp, h = col / dims, d = col % dims;
    const float x = s < seq ? in[((long)b * seq + s) * hidden + col] : 0.0f;
    const unsigned at = values ? d * 16 + s % 16 : (s % 16) * dims + d;
    out[(((long)b * heads + h) * seqp + (s & ~15u)) * dims + at] = (_Float16)x;
}

template <int NP, int ND>
__device__ __forceinline__ void attention_body(
    const _Float16* __restrict__ q, const _Float16* __restrict__ k,
    const _Float16* __restrict__ vt, float* __restrict__ output,
    int batch, int q_seq, int k_seq, int hidden, int heads, int kv_heads, int causal
) {
    const int tid = threadIdx.x & 31, t = tid & 15, hi = tid >> 4;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int q_tiles = (q_seq + 15) / 16;
    constexpr int SPLIT = NP / ND;
    if (gid >= batch * heads * q_tiles * SPLIT) return;
    const int split = gid % SPLIT;
    const int qt = (gid / SPLIT) % q_tiles;
    const int bh = gid / SPLIT / q_tiles;
    const int b = bh / heads, head_off = (bh % heads) * NP * 16;
    // Grouped-query attention: query head h reads key/value head
    // h / (heads / kv_heads). Four query heads on one K/V head also share it in L2.
    const int bkv = b * kv_heads + (bh % heads) / (heads / kv_heads);
    const int seqp = (k_seq + 15) & ~15;
    const int qi = qt * 16 + t;
    constexpr int DIMS = NP * 16;
    const _Float16* qrow = q + ((long)bh * q_tiles * 16 + qi) * DIMS;
    const _Float16* vrow = vt + (long)bkv * seqp * DIMS + (split * ND * 16 + t) * 16;
    const _Float16* kbase = k + ((long)bkv * seqp + t) * DIMS;
    // Scores in log2 units, so the softmax is the native exp2.
    const float scale = 1.44269504f * rsqrtf((float)(NP * 16));

    constexpr bool HOLD_Q = NP <= 8;
    half16_t qreg[HOLD_Q ? NP : 1];
    if (HOLD_Q) {
        #pragma unroll
        for (int c = 0; c < NP; c++) qreg[c] = *(const half16_t*)(qrow + c * 16);
    }
    float8_t acc[ND];
    #pragma unroll
    for (int d = 0; d < ND; d++) acc[d] = (float8_t)(0.0f);
    float m = -INFINITY, l = 0.0f;

    // A causal query sees its own position and those before it. With more keys
    // than queries the queries are the last rows (a segment attending over the
    // prefix before it too); with fewer, the keys are a valid-length prefix.
    const int k_off = max(0, k_seq - q_seq);
    const int k_end = causal ? min(k_seq, qt * 16 + 16 + k_off) : k_seq;
    const int k_last = causal ? min(k_seq - 1, qi + k_off) : k_seq - 1;
    for (int k0 = 0; k0 < k_end; k0 += 16) {
        const _Float16* krow = kbase + (long)k0 * DIMS;
        float8_t s = (float8_t)(0.0f);
        #pragma unroll
        for (int c = 0; c < NP; c++) {
            half16_t qc = HOLD_Q ? qreg[HOLD_Q ? c : 0] : *(const half16_t*)(qrow + c * 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                *(const half16_t*)(krow + c * 16), qc, s);
        }
        // s[j] is this lane's query against key k0 + 2j + hi.
        float best = m;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            s[j] = (k0 + 2 * j + hi <= k_last) ? s[j] * scale : -INFINITY;
            best = fmaxf(best, s[j]);
        }
        best = fmaxf(best, __uint_as_float(swap_u32(__float_as_uint(best))));
        float corr = __builtin_amdgcn_exp2f(m - best);
        m = best;

        union { half16_t h; unsigned u[8]; } p;
        float sum = 0.0f;
        _Float16 own[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float e = __builtin_amdgcn_exp2f(s[j] - best);
            own[j] = (_Float16)e;
            sum += e;
        }
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            union { _Float16 h[2]; unsigned u; } mine, theirs;
            mine.h[0] = own[j];
            mine.h[1] = own[j + 1];
            theirs.u = swap_u32(mine.u);
            p.h[2 * j]     = hi ? theirs.h[0] : mine.h[0];
            p.h[2 * j + 1] = hi ? mine.h[0] : theirs.h[0];
            p.h[2 * j + 2] = hi ? theirs.h[1] : mine.h[1];
            p.h[2 * j + 3] = hi ? mine.h[1] : theirs.h[1];
        }
        sum += __uint_as_float(swap_u32(__float_as_uint(sum)));
        l = l * corr + sum;
        #pragma unroll
        for (int d = 0; d < ND; d++) {
            acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                *(const half16_t*)(vrow + (long)k0 * DIMS + d * 256), p.h, acc[d] * corr);
        }
    }

    if (qi >= q_seq) return;
    const float inv = 1.0f / l;
    float* out = output + ((long)b * q_seq + qi) * hidden + head_off + split * ND * 16;
    #pragma unroll
    for (int d = 0; d < ND; d++) {
        #pragma unroll
        for (int j = 0; j < 8; j++) out[d * 16 + 2 * j + hi] = acc[d][j] * inv;
    }
}

#define ATTENTION(HEAD_DIM, ND)                                                        \
extern "C" __global__ void diffusion_attention_wmma_h##HEAD_DIM(                       \
    const _Float16* q, const _Float16* k, const _Float16* vt, float* output,           \
    int batch, int q_seq, int k_seq, int hidden, int heads, int kv_heads, int causal) {\
    attention_body<HEAD_DIM / 16, ND>(                                                 \
        q, k, vt, output, batch, q_seq, k_seq, hidden, heads, kv_heads, causal);       \
}
ATTENTION(64, 4)
ATTENTION(80, 5)
ATTENTION(128, 8)
ATTENTION(256, 8)
ATTENTION(384, 8)
ATTENTION(512, 8)
"#;

// SwiGLU on bf16 products, in place: up = bf16(up * silu(gate)), rounded to
// nearest even as convert_f32_to_bf16 rounds.
pub(crate) const DIFFUSION_SWIGLU_BF16_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_swiglu_bf16(
    unsigned short* __restrict__ up, const unsigned short* __restrict__ gate, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = __uint_as_float((unsigned)up[i] << 16);
    const float g = __uint_as_float((unsigned)gate[i] << 16);
    const unsigned bits = __float_as_uint(u * (g / (1.0f + expf(-g))));
    up[i] = (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
"#;

// Phase 3 — flash-style attention (online softmax, no seq×seq materialization).
//
// The naive `diffusion_sdpa_3d_f32` below is one thread per output element and
// recomputes the full QKᵀ score row once PER output channel AND twice (a max
// pass then a sum pass) — ~2·head_dim× redundant. This kernel assigns one wave
// (32 lanes) to each (batch, head, query): the lanes split head_dim, compute
// each score once via a wave-shuffle dot reduction, and stream keys with an
// online-softmax running (max, sum, accumulator). No LDS (pure registers +
// `__shfl` → wedge-safe on gfx1103), F32 throughout (matches the reference
// closely). head_dim is capped at 16 channels/lane = 512; the host falls back
// to the naive kernel above that.
pub(crate) const DIFFUSION_FLASH_ATTENTION_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

#define FLASH_ACC_MAX 16

extern "C" __global__ void diffusion_flash_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int batch,
    int q_seq,
    int k_seq,
    int hidden,
    int heads,
    int head_dim
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int waves_per_block = blockDim.x >> 5;
    int gid = blockIdx.x * waves_per_block + wave;
    int total = batch * heads * q_seq;
    if (gid >= total) {
        return;
    }
    int qi = gid % q_seq;
    int t = gid / q_seq;
    int head = t % heads;
    int b = t / heads;
    int head_off = head * head_dim;
    float scale = rsqrtf((float)head_dim);
    long qbase = ((long)(b * q_seq + qi) * hidden) + head_off;

    float qreg[FLASH_ACC_MAX];
    float acc[FLASH_ACC_MAX];
    int np = 0;
    for (int c = lane; c < head_dim; c += 32) {
        qreg[np] = q[qbase + c];
        acc[np] = 0.0f;
        np++;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (int ki = 0; ki < k_seq; ++ki) {
        long kbase = ((long)(b * k_seq + ki) * hidden) + head_off;
        float part = 0.0f;
        int ii = 0;
        for (int c = lane; c < head_dim; c += 32) {
            part += qreg[ii] * k[kbase + c];
            ii++;
        }
        for (int off = 16; off > 0; off >>= 1) {
            part += __shfl_down(part, off);
        }
        float s = __shfl(part, 0) * scale;
        float new_m = fmaxf(m, s);
        float corr = expf(m - new_m);
        float p = expf(s - new_m);
        l = l * corr + p;
        long vbase = ((long)(b * k_seq + ki) * hidden) + head_off;
        ii = 0;
        for (int c = lane; c < head_dim; c += 32) {
            acc[ii] = acc[ii] * corr + p * v[vbase + c];
            ii++;
        }
        m = new_m;
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    int ii = 0;
    for (int c = lane; c < head_dim; c += 32) {
        output[qbase + c] = acc[ii] * inv;
        ii++;
    }
}
"#;

// Register-tiled flash attention: each wave owns a tile of FLASH_Q_TILE queries
// of one (batch, head) and streams K/V once for the whole tile (each K/V element
// loaded once and reused across all FLASH_Q_TILE queries), instead of one wave
// per query re-reading all of K/V. Cuts the dominant redundant K/V traffic by
// FLASH_Q_TILE and runs FLASH_Q_TILE independent online-softmax chains for ILP.
// Zero LDS. Same online-softmax math and output layout as the 1-query kernel.
//
// FLASH_NP (channels/lane) is compile-time so the per-query register arrays are
// statically indexed and stay in VGPRs (a runtime channel count spills them to
// scratch and erases the win). FLASH_NP=4 ⇒ head_dim=128; the dispatch only
// selects this kernel when head_dim == FLASH_NP*32.
pub(crate) const DIFFUSION_FLASH_ATTENTION_QTILE_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

#define FLASH_NP 4          // channels per lane (head_dim = FLASH_NP * 32 = 128)
#define FLASH_Q_TILE 8

extern "C" __global__ void diffusion_flash_attention_qtile_f32(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int batch,
    int q_seq,
    int k_seq,
    int hidden,
    int heads,
    int head_dim
) {
    int lane = threadIdx.x & 31;
    int wave = threadIdx.x >> 5;
    int waves_per_block = blockDim.x >> 5;
    int gid = blockIdx.x * waves_per_block + wave;
    int q_tiles = (q_seq + FLASH_Q_TILE - 1) / FLASH_Q_TILE;
    int total = batch * heads * q_tiles;
    if (gid >= total) {
        return;
    }
    int qtile = gid % q_tiles;
    int t = gid / q_tiles;
    int head = t % heads;
    int b = t / heads;
    int head_off = head * head_dim;
    int q0 = qtile * FLASH_Q_TILE;
    float scale = rsqrtf((float)head_dim);

    float qreg[FLASH_Q_TILE][FLASH_NP];
    float acc[FLASH_Q_TILE][FLASH_NP];
    float m[FLASH_Q_TILE];
    float l[FLASH_Q_TILE];
    #pragma unroll
    for (int qt = 0; qt < FLASH_Q_TILE; ++qt) {
        int qi = q0 + qt;
        int qq = (qi < q_seq) ? qi : (q_seq - 1);
        long qbase = ((long)(b * q_seq + qq) * hidden) + head_off + lane;
        #pragma unroll
        for (int j = 0; j < FLASH_NP; ++j) {
            qreg[qt][j] = q[qbase + j * 32];
            acc[qt][j] = 0.0f;
        }
        m[qt] = -INFINITY;
        l[qt] = 0.0f;
    }

    for (int ki = 0; ki < k_seq; ++ki) {
        long kbase = ((long)(b * k_seq + ki) * hidden) + head_off + lane;
        float kreg[FLASH_NP];
        float vreg[FLASH_NP];
        #pragma unroll
        for (int j = 0; j < FLASH_NP; ++j) {
            kreg[j] = k[kbase + j * 32];
            vreg[j] = v[kbase + j * 32];
        }
        #pragma unroll
        for (int qt = 0; qt < FLASH_Q_TILE; ++qt) {
            float part = 0.0f;
            #pragma unroll
            for (int j = 0; j < FLASH_NP; ++j) part += qreg[qt][j] * kreg[j];
            for (int off = 16; off > 0; off >>= 1) part += __shfl_down(part, off);
            float s = __shfl(part, 0) * scale;
            float new_m = fmaxf(m[qt], s);
            float corr = expf(m[qt] - new_m);
            float p = expf(s - new_m);
            l[qt] = l[qt] * corr + p;
            #pragma unroll
            for (int j = 0; j < FLASH_NP; ++j) acc[qt][j] = acc[qt][j] * corr + p * vreg[j];
            m[qt] = new_m;
        }
    }
    #pragma unroll
    for (int qt = 0; qt < FLASH_Q_TILE; ++qt) {
        int qi = q0 + qt;
        if (qi >= q_seq) continue;
        long qbase = ((long)(b * q_seq + qi) * hidden) + head_off + lane;
        float inv = (l[qt] > 0.0f) ? (1.0f / l[qt]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < FLASH_NP; ++j) output[qbase + j * 32] = acc[qt][j] * inv;
    }
}
"#;

pub(crate) const DIFFUSION_SDPA_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_sdpa_3d_f32(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int total_outputs,
    int q_seq,
    int k_seq,
    int hidden,
    int heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int d = idx % hidden;
    int t = idx / hidden;
    int qi = t % q_seq;
    int b = t / q_seq;
    int head = d / head_dim;
    int head_off = head * head_dim;
    int local_d = d - head_off;
    float scale = rsqrtf((float)head_dim);

    float max_score = -INFINITY;
    for (int ki = 0; ki < k_seq; ++ki) {
        float dot = 0.0f;
        for (int hd = 0; hd < head_dim; ++hd) {
            int q_idx = ((b * q_seq + qi) * hidden) + head_off + hd;
            int k_idx = ((b * k_seq + ki) * hidden) + head_off + hd;
            dot += q[q_idx] * k[k_idx];
        }
        float score = dot * scale;
        max_score = fmaxf(max_score, score);
    }

    float sum = 0.0f;
    float acc = 0.0f;
    for (int ki = 0; ki < k_seq; ++ki) {
        float dot = 0.0f;
        for (int hd = 0; hd < head_dim; ++hd) {
            int q_idx = ((b * q_seq + qi) * hidden) + head_off + hd;
            int k_idx = ((b * k_seq + ki) * hidden) + head_off + hd;
            dot += q[q_idx] * k[k_idx];
        }
        float weight = expf(dot * scale - max_score);
        int v_idx = ((b * k_seq + ki) * hidden) + head_off + local_d;
        acc += weight * v[v_idx];
        sum += weight;
    }
    output[idx] = sum > 0.0f ? acc / sum : 0.0f;
}
"#;

pub(crate) const DIFFUSION_CLIP_CAUSAL_ATTENTION_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_clip_causal_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int total_outputs,
    int seq,
    int hidden,
    int heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int d = idx % hidden;
    int qi = idx / hidden;
    int head = d / head_dim;
    int head_off = head * head_dim;
    int local_d = d - head_off;
    float scale = rsqrtf((float)head_dim);

    float max_score = -INFINITY;
    for (int ki = 0; ki <= qi; ++ki) {
        float dot = 0.0f;
        for (int hd = 0; hd < head_dim; ++hd) {
            dot += q[qi * hidden + head_off + hd] * k[ki * hidden + head_off + hd];
        }
        max_score = fmaxf(max_score, dot * scale);
    }

    float sum = 0.0f;
    float acc = 0.0f;
    for (int ki = 0; ki <= qi; ++ki) {
        float dot = 0.0f;
        for (int hd = 0; hd < head_dim; ++hd) {
            dot += q[qi * hidden + head_off + hd] * k[ki * hidden + head_off + hd];
        }
        float weight = expf(dot * scale - max_score);
        acc += weight * v[ki * hidden + head_off + local_d];
        sum += weight;
    }
    output[idx] = sum > 0.0f ? acc / sum : 0.0f;
}

// Qwen3 right-padded causal attention. `valid_keys` is the length of the
// contiguous true prefix in the tokenizer attention mask. Padded queries are
// still evaluated, but they can only attend to real prefix keys, exactly as
// the additive Transformers attention mask specifies.
extern "C" __global__ void diffusion_qwen3_masked_causal_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int total_outputs,
    int seq,
    int hidden,
    int heads,
    int head_dim,
    int valid_keys
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int d = idx % hidden;
    int qi = idx / hidden;
    int head = d / head_dim;
    int head_off = head * head_dim;
    int local_d = d - head_off;
    int key_limit = min(qi + 1, valid_keys);
    float scale = rsqrtf((float)head_dim);

    float max_score = -INFINITY;
    for (int ki = 0; ki < key_limit; ++ki) {
        float dot = 0.0f;
        for (int hd = 0; hd < head_dim; ++hd) {
            dot += q[qi * hidden + head_off + hd] * k[ki * hidden + head_off + hd];
        }
        max_score = fmaxf(max_score, dot * scale);
    }

    float sum = 0.0f;
    float acc = 0.0f;
    for (int ki = 0; ki < key_limit; ++ki) {
        float dot = 0.0f;
        for (int hd = 0; hd < head_dim; ++hd) {
            dot += q[qi * hidden + head_off + hd] * k[ki * hidden + head_off + hd];
        }
        float weight = expf(dot * scale - max_score);
        acc += weight * v[ki * hidden + head_off + local_d];
        sum += weight;
    }
    output[idx] = sum > 0.0f ? acc / sum : 0.0f;
}
"#;

pub(crate) const DIFFUSION_GEGLU_GATE_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_geglu_gate_3d_f32(
    const float* input,
    float* output,
    int total_outputs,
    int inner,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % inner;
    int row = idx / inner;
    int src = row * width;
    float value = input[src + col];
    float gate_value = input[src + inner + col];
    float gelu_arg = 0.7978845608f * (gate_value + 0.044715f * gate_value * gate_value * gate_value);
    float gate = 0.5f * gate_value * (1.0f + tanhf(gelu_arg));
    output[idx] = value * gate;
}

// FLUX.2 fused MLP projection: out = silu(first_half) * second_half.
extern "C" __global__ void diffusion_silu_glu_first_3d_f32(
    const float* input,
    float* output,
    int total_outputs,
    int inner,
    int width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }
    int col = idx % inner;
    int row = idx / inner;
    int src = row * width;
    float first = input[src + col];
    float second = input[src + inner + col];
    output[idx] = (first / (1.0f + expf(-first))) * second;
}
"#;

pub(crate) const DIFFUSION_TWO_INPUT_GATE_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// SwiGLU gate from two separate projections: out = up * silu(gate).
extern "C" __global__ void diffusion_swiglu_gate_f32(
    const float* up,
    const float* gate,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    float g = gate[idx];
    output[idx] = up[idx] * (g / (1.0f + expf(-g)));
}

// Sigmoid gate: out = value * sigmoid(gate).
extern "C" __global__ void diffusion_sigmoid_gate_f32(
    const float* value,
    const float* gate,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    output[idx] = value[idx] * (1.0f / (1.0f + expf(-gate[idx])));
}
"#;

pub(crate) const DIFFUSION_ROPE_QWEN_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// Qwen interleaved RoPE: one thread per (b, token, head, pair). Rotates the
// (real=2p, imag=2p+1) pair in each head by cos/sin[token, pair]. Matches the
// CPU apply_qwen_rotary_embedding. cos/sin are [seq, head_dim/2].
extern "C" __global__ void diffusion_rope_qwen_f32(
    const float* input,
    const float* cos_tab,
    const float* sin_tab,
    float* output,
    int total_pairs,
    int seq,
    int heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) {
        return;
    }
    int freq_width = head_dim >> 1;
    int width = heads * head_dim;

    int pair = idx % freq_width;
    int t = idx / freq_width;
    int head = t % heads;
    int t2 = t / heads;
    int token = t2 % seq;
    int b = t2 / seq;

    long token_base = ((long)(b * seq + token)) * width + (long)head * head_dim;
    long real_idx = token_base + (long)pair * 2;
    long imag_idx = real_idx + 1;
    long freq_idx = (long)token * freq_width + pair;

    float real = input[real_idx];
    float imag = input[imag_idx];
    float c = cos_tab[freq_idx];
    float s = sin_tab[freq_idx];
    output[real_idx] = real * c - imag * s;
    output[imag_idx] = real * s + imag * c;
}
"#;

pub(crate) const DIFFUSION_ADALN_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// adaLN modulate: out[b,s,c] = in[b,s,c]*(1+scale[r,c]) + shift[r,c] with r = b,
// b + batch for tokens s >= split, b + 2*batch for s >= split2 (further row
// sets: Qwen-Image-Edit-2511's reference tokens at timestep 0, FLUX.3's
// text | image | reference). split >= seq broadcasts one row set over seq.
extern "C" __global__ void diffusion_modulate_3d_f32(
    const float* input,
    const float* shift,
    const float* scale,
    float* output,
    int total,
    int seq,
    int width,
    int split,
    int split2,
    int batch
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int c = idx % width;
    int token = idx / width;
    int s = token % seq;
    int b = token / seq + ((s >= split) + (s >= split2)) * batch;
    int mod_base = b * width + c;
    output[idx] = input[idx] * (1.0f + scale[mod_base]) + shift[mod_base];
}

// Gated residual: out[b,s,c] = residual[b,s,c] + update[b,s,c]*gate[r,c], rows as above.
extern "C" __global__ void diffusion_gated_residual_3d_f32(
    const float* residual,
    const float* update,
    const float* gate,
    float* output,
    int total,
    int seq,
    int width,
    int split,
    int split2,
    int batch
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int c = idx % width;
    int token = idx / width;
    int s = token % seq;
    int b = token / seq + ((s >= split) + (s >= split2)) * batch;
    output[idx] = residual[idx] + update[idx] * gate[b * width + c];
}
"#;

pub(crate) const DIFFUSION_REPEAT_KV_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// GQA expand: [b, s, kv_heads*head_dim] -> [b, s, heads*head_dim]. Query head h
// reads KV head h/(heads/kv_heads) (PyTorch repeat_kv ordering). One thread per
// output element.
extern "C" __global__ void diffusion_repeat_kv_heads_f32(
    const float* input,
    float* output,
    int total_out,
    int seq,
    int heads,
    int kv_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) {
        return;
    }
    int in_width = kv_heads * head_dim;
    int dim = idx % head_dim;
    int t = idx / head_dim;
    int head = t % heads;
    int t2 = t / heads;
    int token = t2 % seq;
    int b = t2 / seq;

    int group = heads / kv_heads;
    int kv_head = head / group;
    long src = ((long)(b * seq + token)) * in_width + (long)kv_head * head_dim + dim;
    output[idx] = input[src];
}
"#;

// RMSNorm over the channels of an NCHW tensor, optionally followed by SiLU. One
// work-item per position; both passes walk the channels.
pub(crate) const DIFFUSION_RMS_NORM_NCHW_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

extern "C" __global__ void diffusion_rms_norm_nchw_f32(
    const float* __restrict__ input, const float* __restrict__ gamma,
    float* __restrict__ output, int batch, int channels, int spatial, int silu, float eps
) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)batch * spatial) return;
    long base = (idx / spatial) * channels * spatial + idx % spatial;
    float sum = 0.0f;
    for (int c = 0; c < channels; c++) {
        float v = input[base + (long)c * spatial];
        sum += v * v;
    }
    const float inv = rsqrtf(sum / channels + eps);
    for (int c = 0; c < channels; c++) {
        float v = input[base + (long)c * spatial] * inv * gamma[c];
        output[base + (long)c * spatial] = silu ? v / (1.0f + expf(-v)) : v;
    }
}
"#;

/// LTX-2 video: see `ltx.rs`.
pub(crate) const DIFFUSION_LTX_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

#define ITEM(total) \
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i >= (unsigned)total) return

// Rotate in place. A head's first half holds real parts, its second imaginary; the
// table is [cos | sin][token][width / 2] with angles of its own for every head.
extern "C" __global__ void diffusion_ltx_rope(
    float* __restrict__ x, const float* __restrict__ table,
    int total, int tokens, int width, int head_dim
) {
    ITEM(total);
    const unsigned half = width / 2, quarter = head_dim / 2;
    const unsigned token = i / half, col = i % half;
    const unsigned at = token * width + col / quarter * head_dim + col % quarter;
    const float c = table[i], s = table[(long)tokens * half + i];
    const float re = x[at], im = x[at + quarter];
    x[at] = re * c - im * s;
    x[at + quarter] = im * c + re * s;
}

// x[token][head][..] *= 2 * sigmoid(gate[token][head])
extern "C" __global__ void diffusion_ltx_head_gate(
    float* __restrict__ x, const float* __restrict__ gate, int total, int width, int heads
) {
    ITEM(total);
    const unsigned head = (i % width) / (width / heads);
    x[i] *= 2.0f / (1.0f + expf(-gate[i / width * heads + head]));
}

extern "C" __global__ void diffusion_ltx_multiply(
    float* __restrict__ x, const float* __restrict__ y, int total
) {
    ITEM(total);
    x[i] *= y[i];
}

// out[t][3c + k] = in[start + t + k - 1][c], frames beyond the ends repeating.
extern "C" __global__ void diffusion_ltx_stack_frames(
    const float* __restrict__ in, float* __restrict__ out,
    int total, int frames, int stacked, int pixels, int start
) {
    ITEM(total);
    const unsigned pixel = i % pixels, rest = i / pixels;
    const unsigned channel = rest % stacked;
    const int t = start + (int)(rest / stacked) + (int)(channel % 3) - 1;
    const long frame = min(max(t, 0), frames - 1);
    out[i] = in[(frame * (stacked / 3) + channel / 3) * pixels + pixel];
}

// [t][c][st][sh][sw][h][w] -> [t * st + a][c][h * sh + b][w * sw + d], without the
// first st - 1 frames. Sizes are the output's.
extern "C" __global__ void diffusion_ltx_unfold(
    const float* __restrict__ in, float* __restrict__ out,
    int total, int channels, int height, int width, int st, int sh, int sw
) {
    ITEM(total);
    const unsigned x = i % width, y = i / width % height;
    const unsigned c = i / width / height % channels;
    const unsigned t = i / width / height / channels + st - 1;
    const unsigned fold = ((c * st + t % st) * sh + y % sh) * sw + x % sw;
    const unsigned folds = channels * st * sh * sw, h = height / sh, w = width / sw;
    out[i] = in[(((long)(t / st) * folds + fold) * h + y / sh) * w + x / sw];
}

// Zeros around; `above` and `left` of them before the first row and column.
extern "C" __global__ void diffusion_ltx_conv(
    const float* __restrict__ in, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    int total, int channels, int in_height, int height, int width,
    int kh, int kw, int dilation, int above, int left
) {
    ITEM(total);
    const int x = i % width, y = i / width % height, o = i / width / height;
    float sum = bias[o];
    const float* k = w + (long)o * channels * kh * kw;
    for (int c = 0; c < channels; ++c) {
        const float* plane = in + (long)c * in_height * width;
        for (int a = 0; a < kh; ++a) {
            const int row = y + a - above;
            for (int b = 0; b < kw; ++b, ++k) {
                const int col = x + b * dilation - left;
                if (row >= 0 && row < in_height && col >= 0 && col < width)
                    sum += plane[row * width + col] * *k;
            }
        }
    }
    out[i] = sum;
}

// Transposed convolution along the width; w is [in][out][kernel].
extern "C" __global__ void diffusion_ltx_upsample(
    const float* __restrict__ in, const float* __restrict__ w,
    const float* __restrict__ bias, float* __restrict__ out,
    int total, int channels, int outputs, int width, int kernel, int rate, int pad
) {
    ITEM(total);
    const int o = i / (width * rate), at = i % (width * rate) + pad;
    const int first = max(0, (at - kernel + rate) / rate), last = min(width - 1, at / rate);
    float sum = bias[o];
    for (int c = 0; c < channels; ++c)
        for (int s = first; s <= last; ++s)
            sum += in[(long)c * width + s] * w[((long)c * outputs + o) * kernel + at - s * rate];
    out[i] = sum;
}

// Twice the rate, x + sin^2(alpha x) * beta, and back, each through 12 taps.
extern "C" __global__ void diffusion_ltx_snake(
    const float* __restrict__ in, const float* __restrict__ alpha,
    const float* __restrict__ beta, const float* __restrict__ up,
    const float* __restrict__ down, float* __restrict__ out, int total, int width
) {
    ITEM(total);
    const int t = i % width, c = i / width;
    const float* row = in + (long)c * width;
    float sum = 0;
    for (int k = 0; k < 12; ++k) {
        const int at = min(max(2 * t + k - 5, 0), 2 * width - 1) + 15;
        float x = 0;
        for (int s = (at - 10) / 2; s <= at / 2; ++s)
            x += row[min(max(s - 5, 0), width - 1)] * up[at - 2 * s];
        x *= 2;
        const float wave = sinf(x * alpha[c]);
        sum += down[k] * (x + wave * wave * beta[c]);
    }
    out[i] = sum;
}

extern "C" __global__ void diffusion_ltx_double(
    const float* __restrict__ in, float* __restrict__ out, int total, int height, int width
) {
    ITEM(total);
    const unsigned x = i % (2 * width), y = i / (2 * width);
    out[i] = in[((long)(y / (2 * height)) * height + y % (2 * height) / 2) * width + x / 2];
}

extern "C" __global__ void diffusion_ltx_divide(float* x, int total, int by) {
    ITEM(total);
    x[i] /= by;
}
"#;

/// Weightless channel<->space shortcuts of the residual Wan VAE blocks
/// (`DupUp3D`, `AvgDown3D`), one frame, added in place into `output`.
/// `ft`/`fs` are the temporal/spatial factors, `f = ft*fs*fs`. One frame keeps
/// only temporal phase `ft-1`: the last for `DupUp` (first chunk), the real
/// frame after `AvgDown`'s front zero padding.
pub(crate) const DIFFUSION_WAN_SHUFFLE_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

// output[B, out_c, H*fs, W*fs] += skip[B, in_c, H, W][(o*f + phase)/repeats]
extern "C" __global__ void diffusion_wan_dup_up_add_f32(
    const float* skip, float* output, int total, int out_c, int in_c,
    int out_h, int out_w, int ft, int fs, int repeats
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int x = idx % out_w;
    int t = idx / out_w;
    int y = t % out_h;
    t /= out_h;
    int o = t % out_c;
    int b = t / out_c;
    int in_h = out_h / fs, in_w = out_w / fs;
    int j = o * ft * fs * fs + (ft - 1) * fs * fs + (y % fs) * fs + (x % fs);
    int c = j / repeats;
    output[idx] += skip[((b * in_c + c) * in_h + y / fs) * in_w + x / fs];
}

// output[B, out_c, H, W] += mean over j in [o*group, (o+1)*group) of the
// space-to-channel view of skip[B, in_c, H*fs, W*fs] (zero for the pad phase).
extern "C" __global__ void diffusion_wan_avg_down_add_f32(
    const float* skip, float* output, int total, int out_c, int in_c,
    int out_h, int out_w, int ft, int fs, int group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int x = idx % out_w;
    int t = idx / out_w;
    int y = t % out_h;
    t /= out_h;
    int o = t % out_c;
    int b = t / out_c;
    int in_h = out_h * fs, in_w = out_w * fs, ss = fs * fs, f = ft * ss;
    float sum = 0.0f;
    for (int k = 0; k < group; ++k) {
        int j = o * group + k;
        int c = j / f, r = j % f;
        if (r / ss != ft - 1) continue;
        int s = r % ss;
        sum += skip[((b * in_c + c) * in_h + y * fs + s / fs) * in_w + x * fs + s % fs];
    }
    output[idx] += sum / (float)group;
}
"#;
