// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! LTX-2.5's video decoder: latents to pixels by neighbourhood attention.
//!
//! Four stages of attention blocks, each followed by a linear pixel shuffle, make a
//! picture-sized context from the latents; then one denoising step from noise at
//! t = 1, eight blocks conditioned on that context, gives the frames. Everything is
//! channels-last `[1, frames * height * width, channels]`, and each block works
//! through the frames in chunks so the widest temporaries stay bounded.

use super::*;

const HEAD_DIM: usize = 64;
/// Elements of the widest temporary one chunk of frames may make: 240 MiB of f32,
/// under the 256 MiB past which the GPU pool stops caching freed buffers (each
/// larger one is a fresh hipMalloc, 50-90 ms on GTT).
const CHUNK_ELEMENTS: usize = 60 << 20;
const NA_EPS: f32 = 1e-6;
/// Channels, blocks and window of each stage, the last being the denoiser's.
const STAGES: [(usize, [usize; 3]); 5] = [
    (4, [3, 7, 7]),
    (6, [3, 7, 7]),
    (4, [3, 5, 5]),
    (2, [3, 5, 5]),
    (8, [11, 11, 11]),
];
/// Frames, rows and columns each stage's shuffle multiplies by.
const STRIDES: [[usize; 3]; 4] = [[1, 2, 2], [2, 1, 1], [2, 2, 2], [2, 2, 2]];
const CHANNELS: [usize; 5] = [2048, 1024, 512, 512, 256];
/// Latent frames repeated after the last before decoding, and cut after.
const TRAILING: usize = 2;
const PATCH: usize = 4;

#[derive(Debug, Clone)]
struct Attention {
    qkv: Linear,
    proj: Linear,
    /// Times `HEAD_DIM^-0.5`: the attention itself is unscaled.
    q_norm: CpuTensor,
    k_norm: CpuTensor,
    window: [usize; 3],
}

#[derive(Debug, Clone)]
struct Block {
    norms: [CpuTensor; 2],
    attention: Attention,
    gate: Linear,
    up: Linear,
    down: Linear,
}

#[derive(Debug, Clone)]
struct DenoiserBlock {
    context: Linear,
    /// `[7, channels]`, added to the shared modulation.
    table: Vec<f32>,
    block: Block,
}

#[derive(Debug, Clone)]
pub(super) struct NaDecoder {
    input: Linear,
    stages: Vec<(Vec<Block>, Linear)>,
    time: [Linear; 2],
    adaln: Linear,
    noise_in: Linear,
    blocks: Vec<DenoiserBlock>,
    norm_out: CpuTensor,
    output: Linear,
}

/// `(shift, scale)` of the attention's norm, then of the MLP's.
type Modulation = [(GpuTensor, GpuTensor); 2];

impl Block {
    fn load(hfq: &HfqFile, prefix: &str, window: [usize; 3]) -> DiffusionResult<Self> {
        let tensor = |name: &str| cpu_tensor_from_hfq(hfq, &format!("{prefix}.{name}.weight"));
        let linear = |name: &str| Linear::load(hfq, &format!("{prefix}.{name}"));
        let mut q_norm = tensor("attn.q_norm")?;
        let scale = (HEAD_DIM as f32).sqrt().recip();
        q_norm.data.iter_mut().for_each(|w| *w *= scale);
        Ok(Self {
            norms: [tensor("norm1")?, tensor("norm2")?],
            attention: Attention {
                qkv: linear("attn.qkv")?,
                proj: linear("attn.proj")?,
                q_norm,
                k_norm: tensor("attn.k_norm")?,
                window,
            },
            gate: linear("mlp.w_gate")?,
            up: linear("mlp.w_up")?,
            down: linear("mlp.w_down")?,
        })
    }

    /// `x += attention(norm1 x); x += mlp(norm2 x)`, in place.
    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        x: &GpuTensor,
        dims: [usize; 3],
        modulation: Option<&Modulation>,
        packed: &Packed,
    ) -> DiffusionResult<()> {
        let [frames, height, width] = dims;
        let (plane, channels) = (height * width, x.shape[2]);
        let window = self.attention.window;
        let window = [
            window[0].min(frames),
            window[1].min(height),
            window[2].min(width),
        ];
        let norm = |gpu: &mut Gpu, cache: &mut RocmWeightCache, part: &GpuTensor, i: usize| {
            let modulation = modulation.map(|m| (&m[i].0, &m[i].1));
            rms_norm_modulate_resident(gpu, cache, part, &self.norms[i], NA_EPS, modulation)
        };

        // Every frame's q, k and v are packed before any attention is added.
        let q_norm = upload(gpu, &self.attention.q_norm.data, &[HEAD_DIM])?;
        let k_norm = upload(gpu, &self.attention.k_norm.data, &[HEAD_DIM])?;
        for_chunks(frames, plane * 3 * channels, |first, last| {
            let normed = norm(gpu, cache, &frames_of(x, plane, first, last), 0)?;
            let qkv = self.attention.qkv.consume(gpu, cache, normed)?;
            na_pack(gpu, &qkv, [&q_norm, &k_norm], packed, dims, first)?;
            free_resident(gpu, qkv)
        })?;
        free_resident(gpu, q_norm)?;
        free_resident(gpu, k_norm)?;
        let wmma = gpu.arch_caps.has_wmma_w32();
        for_chunks(frames, plane * channels, |first, last| {
            let out = alloc_resident_f32(gpu, &[1, (last - first) * plane, channels])?;
            na_attend(gpu, packed, &out, dims, window, [first, last], wmma)?;
            let update = self.attention.proj.consume(gpu, cache, out)?;
            add_into(gpu, &frames_of(x, plane, first, last), update)
        })?;

        let hidden = self.gate.weight.shape()[0];
        for_chunks(frames, plane * hidden, |first, last| {
            let part = frames_of(x, plane, first, last);
            let normed = norm(gpu, cache, &part, 1)?;
            let weights = [&self.up.weight, &self.gate.weight, &self.down.weight];
            if weights.iter().all(|w| expands(gpu, w)) {
                let [up, gate, down] = weights;
                let update = swiglu_ffn_bf16_resident(gpu, cache, &normed, up, gate, down)?;
                free_resident(gpu, normed)?;
                return add_into(gpu, &part, update);
            }
            let gate = self.gate.forward(gpu, cache, &normed)?;
            let up = self.up.consume(gpu, cache, normed)?;
            activation_into(gpu, &gate, &gate, "diffusion_silu_f32")?;
            launch(
                gpu,
                "diffusion_ltx_multiply",
                &[&up, &gate],
                up.shape.iter().product(),
                &[],
            )?;
            free_resident(gpu, gate)?;
            let update = self.down.consume(gpu, cache, up)?;
            add_into(gpu, &part, update)
        })
    }
}

impl NaDecoder {
    pub(super) fn load(hfq: &HfqFile) -> DiffusionResult<Self> {
        let root = "vae/tensors/decoder";
        let linear = |name: &str| Linear::load(hfq, &format!("{root}.{name}"));
        let mut stages = Vec::new();
        for (index, &(depth, window)) in STAGES[..4].iter().enumerate() {
            let blocks = (0..depth)
                .map(|b| Block::load(hfq, &format!("{root}.det_stages.{index}.{b}"), window))
                .collect::<DiffusionResult<_>>()?;
            stages.push((blocks, linear(&format!("upsamples.{index}.proj"))?));
        }
        let (depth, window) = STAGES[4];
        let blocks = (0..depth)
            .map(|b| {
                let prefix = format!("{root}.diff_blocks.{b}");
                Ok(DenoiserBlock {
                    context: Linear::load(hfq, &format!("{prefix}.context_proj"))?,
                    table: cpu_tensor_from_hfq(hfq, &format!("{prefix}.scale_shift_table"))?.data,
                    block: Block::load(hfq, &prefix, window)?,
                })
            })
            .collect::<DiffusionResult<_>>()?;
        Ok(Self {
            input: linear("conv_in")?,
            stages,
            time: [linear("t_embedder.mlp.0")?, linear("t_embedder.mlp.2")?],
            adaln: linear("shared_adaln.proj")?,
            noise_in: linear("conv_in_x_t")?,
            blocks,
            norm_out: cpu_tensor_from_hfq(hfq, &format!("{root}.norm_out.weight"))?,
            output: linear("conv_out")?,
        })
    }

    /// RGB8 frames from un-normalized `[1, frames * height * width, channels]` latents.
    pub(super) fn decode(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        latent: &[f32],
        [frames, height, width]: [usize; 3],
        seed: i64,
        progress: VideoProgress,
    ) -> DiffusionResult<Vec<u8>> {
        let plane = height * width;
        let mut padded = latent.to_vec();
        let last = &latent[(frames - 1) * plane * LATENT_CHANNELS..];
        for _ in 0..TRAILING {
            padded.extend_from_slice(last);
        }
        let mut dims = [frames + TRAILING, height, width];
        let x = upload(gpu, &padded, &[1, dims[0] * plane, LATENT_CHANNELS])?;
        let mut x = self.input.consume(gpu, cache, x)?;
        let output_frames = TIME_SCALE * (frames - 1) + 1;
        let mut largest = Packed::elements(dims, CHANNELS[0]);
        let mut grown = dims;
        for (index, [st, sh, sw]) in STRIDES.into_iter().enumerate() {
            grown = [grown[0] * st - (st - 1), grown[1] * sh, grown[2] * sw];
            largest = largest.max(Packed::elements(grown, CHANNELS[index + 1]));
        }
        let packed = Packed::new(gpu, largest)?;
        let total = STAGES.iter().map(|s| s.0).sum::<usize>() as f32;
        let mut done = 0.0;
        for (index, (blocks, upsample)) in self.stages.iter().enumerate() {
            for block in blocks {
                report(gpu, progress, DECODING + (1.0 - DECODING) * done / total)?;
                block.forward(gpu, cache, &x, dims, None, &packed)?;
                done += 1.0;
            }
            let limit = (index == 3).then_some(output_frames);
            (x, dims) = shuffle(gpu, cache, upsample, x, dims, STRIDES[index], limit)?;
        }
        let context = x;

        // One step from noise at t = 1 to the clean frames.
        let [frames5, h5, w5] = dims;
        let (rows, cols) = (h5 * PATCH, w5 * PATCH);
        use rayon::prelude::*;
        // Each frame's noise from its own stream, so they can be drawn in parallel.
        let noise: Vec<Vec<f32>> = (0..frames5)
            .into_par_iter()
            .map(|t| {
                let seed = seed.wrapping_add(t as i64);
                LatentBatch::seeded_normal(1, 3, rows, cols, &[seed]).data
            })
            .collect();
        let channels = 3 * PATCH * PATCH;
        let mut patches = vec![0.0f32; frames5 * h5 * w5 * channels];
        patches.par_iter_mut().enumerate().for_each(|(i, out)| {
            let (token, channel) = (i / channels, i % channels);
            let (c, r, q) = (channel / 16, channel / 4 % 4, channel % 4);
            let (t, y, x) = (token / (h5 * w5), token / w5 % h5, token % w5);
            *out = noise[t][(c * rows + y * PATCH + q) * cols + x * PATCH + r];
        });
        let patches = upload(gpu, &patches, &[1, frames5 * h5 * w5, channels])?;
        let x = self.noise_in.consume(gpu, cache, patches)?;
        let modulation = self.modulation(gpu, cache)?;
        let plane5 = h5 * w5;
        let width5 = x.shape[2];
        for block in &self.blocks {
            report(gpu, progress, DECODING + (1.0 - DECODING) * done / total)?;
            for_chunks(frames5, plane5 * width5, |first, last| {
                let update =
                    block
                        .context
                        .forward(gpu, cache, &frames_of(&context, plane5, first, last))?;
                add_into(gpu, &frames_of(&x, plane5, first, last), update)
            })?;
            let mut row = |i: usize| {
                let values: Vec<f32> = (0..width5)
                    .map(|c| modulation[i * width5 + c] + block.table[i * width5 + c])
                    .collect();
                upload(gpu, &values, &[1, width5])
            };
            let tables = [(row(1)?, row(0)?), (row(4)?, row(3)?)];
            block
                .block
                .forward(gpu, cache, &x, dims, Some(&tables), &packed)?;
            for (shift, scale) in tables {
                free_resident(gpu, shift)?;
                free_resident(gpu, scale)?;
            }
            done += 1.0;
        }
        free_resident(gpu, context)?;
        packed.free(gpu)?;
        let mut pixels = vec![0.0f32; frames5 * plane5 * channels];
        for_chunks(frames5, plane5 * width5, |first, last| {
            let part = frames_of(&x, plane5, first, last);
            let normed = rms_norm_resident(gpu, cache, &part, &self.norm_out, NA_EPS)?;
            let out = self.output.consume(gpu, cache, normed)?;
            let host = download_resident(gpu, &out)?;
            free_resident(gpu, out)?;
            pixels[first * plane5 * channels..last * plane5 * channels].copy_from_slice(&host.data);
            Ok(())
        })?;
        free_resident(gpu, x)?;
        // Channels-last tokens to the [frames, channels, h, w] the patch reader takes.
        let mut planar = vec![0.0f32; pixels.len()];
        planar.par_iter_mut().enumerate().for_each(|(i, out)| {
            let (pixel, rest) = (i % plane5, i / plane5);
            let (channel, frame) = (rest % channels, rest / channels);
            *out = pixels[(frame * plane5 + pixel) * channels + channel];
        });
        Ok(unpatchify(&CpuTensor {
            shape: vec![frames5, channels, h5, w5],
            data: planar,
        }))
    }

    /// The shared modulation at t = 1 (the model sees 1000): seven rows of channels.
    fn modulation(&self, gpu: &mut Gpu, cache: &mut RocmWeightCache) -> DiffusionResult<Vec<f32>> {
        const FREQS: usize = 128;
        let mut embedding = vec![0.0f32; 2 * FREQS];
        for i in 0..FREQS {
            let angle = 1000.0 * (-(10_000f32).ln() * i as f32 / FREQS as f32).exp();
            (embedding[i], embedding[FREQS + i]) = (angle.cos(), angle.sin());
        }
        let x = upload(gpu, &embedding, &[1, 1, 2 * FREQS])?;
        let x = self.time[0].consume(gpu, cache, x)?;
        activation_into(gpu, &x, &x, "diffusion_silu_f32")?;
        let x = self.time[1].consume(gpu, cache, x)?;
        activation_into(gpu, &x, &x, "diffusion_silu_f32")?;
        let x = self.adaln.consume(gpu, cache, x)?;
        let host = download_resident(gpu, &x)?;
        free_resident(gpu, x)?;
        Ok(host.data)
    }
}

/// f16 q and k `[head, frame, row, padded column, dim]` and v transposed in runs of
/// 16 columns `[head, frame, row, column / 16, dim, column % 16]` of a whole grid,
/// allocated once for the largest stage.
struct Packed([GpuTensor; 3]);

impl Packed {
    fn new(gpu: &mut Gpu, elements: usize) -> DiffusionResult<Self> {
        let mut alloc = || {
            gpu.alloc_tensor(&[elements], hipfire_rdna::DType::F16)
                .map_err(backend)
        };
        Ok(Self([alloc()?, alloc()?, alloc()?]))
    }

    /// Elements each buffer needs for a grid of `dims` with `channels`.
    fn elements([frames, height, width]: [usize; 3], channels: usize) -> usize {
        frames * height * width.next_multiple_of(16) * channels
    }

    fn free(self, gpu: &mut Gpu) -> DiffusionResult<()> {
        for tensor in self.0 {
            free_resident(gpu, tensor)?;
        }
        Ok(())
    }
}

/// Packs a `[tokens, 3C]` chunk of projections starting at frame `first`, q and k
/// normed and rotated.
fn na_pack(
    gpu: &mut Gpu,
    qkv: &GpuTensor,
    [q_norm, k_norm]: [&GpuTensor; 2],
    packed: &Packed,
    [frames, height, width]: [usize; 3],
    first: usize,
) -> DiffusionResult<()> {
    let heads = qkv.shape[2] / 3 / HEAD_DIM;
    let padded = width.next_multiple_of(16);
    let chunk_rows = qkv.shape[1] / width;
    if Packed::elements([frames, height, width], heads * HEAD_DIM) > packed.0[0].shape[0] {
        return Err(DiffusionError::InvalidMetadata(
            "LTX decoder: packed attention buffers too small".into(),
        ));
    }
    let [q, k, v] = &packed.0;
    na_launch(
        gpu,
        "ltx_na_pack",
        &[qkv, q_norm, k_norm, q, k, v],
        3 * heads * chunk_rows * padded,
        &[heads, height, width, padded, first, frames * height],
    )
}

/// Neighbourhood attention of query frames `first..last` into `out`, from the
/// packed grid; `wmma` picks the matrix-unit kernel.
fn na_attend(
    gpu: &mut Gpu,
    packed: &Packed,
    out: &GpuTensor,
    [frames, height, width]: [usize; 3],
    [kt, kh, kw]: [usize; 3],
    [first, last]: [usize; 2],
    wmma: bool,
) -> DiffusionResult<()> {
    let heads = out.shape[2] / HEAD_DIM;
    let padded = width.next_multiple_of(16);
    let [q, k, v] = &packed.0;
    if !wmma {
        return na_launch(
            gpu,
            "ltx_na_attend",
            &[q, k, v, out],
            (last - first) * height * width * heads,
            &[heads, frames, height, width, padded, kt, kh, kw, first],
        );
    }
    let offset = 16usize.saturating_sub(kw / 2);
    let tiles = (width - 1 + offset) / 16 + 1;
    let waves = heads * (last - first) * height * tiles;
    let mut args = hip_bridge::KernargBlob::new();
    for tensor in [q, k, v, out] {
        args.push_ptr(tensor.buf.as_ptr());
    }
    for value in [
        waves,
        last - first,
        frames,
        height,
        width,
        padded,
        kt,
        kh,
        kw,
        first,
        heads,
    ] {
        args.push_i32(i32_kernel_dim("LTX decoder attention", value)?);
    }
    args.pad_to(16);
    ensure_and_launch_diffusion_kernel(
        gpu,
        "diffusion_ltx_na",
        NA_HIP_SRC,
        "ltx_na_attend_wmma",
        [waves.div_ceil(4) as u32, 1, 1],
        [128, 1, 1],
        0,
        &mut args,
    )
}

/// Frames `first..last` of a `[1, frames * plane, channels]` tensor, as a view.
fn frames_of(x: &GpuTensor, plane: usize, first: usize, last: usize) -> GpuTensor {
    let channels = x.shape[2];
    view_resident(
        x,
        first * plane * channels,
        &[1, (last - first) * plane, channels],
    )
}

/// Runs `body` over chunks of frames, each of at most [`CHUNK_ELEMENTS`] at `per_frame`.
fn for_chunks(
    frames: usize,
    per_frame: usize,
    mut body: impl FnMut(usize, usize) -> DiffusionResult<()>,
) -> DiffusionResult<()> {
    let step = (CHUNK_ELEMENTS / per_frame).max(1);
    for first in (0..frames).step_by(step) {
        body(first, (first + step).min(frames))?;
    }
    Ok(())
}

/// `x += update`, freeing `update`.
fn add_into(gpu: &mut Gpu, x: &GpuTensor, update: GpuTensor) -> DiffusionResult<()> {
    na_launch(
        gpu,
        "ltx_na_add",
        &[x, &update],
        update.shape.iter().product(),
        &[],
    )?;
    free_resident(gpu, update)
}

/// A linear to `stride` times the channels, then those spread over `stride` times
/// the frames, rows and columns. Doubling time drops the first new frame; `limit`
/// cuts the frames after.
fn shuffle(
    gpu: &mut Gpu,
    cache: &mut RocmWeightCache,
    proj: &Linear,
    x: GpuTensor,
    [frames, height, width]: [usize; 3],
    stride: [usize; 3],
    limit: Option<usize>,
) -> DiffusionResult<(GpuTensor, [usize; 3])> {
    let [st, sh, sw] = stride;
    let plane = height * width;
    let wide = proj.weight.shape()[0];
    let channels = wide / (st * sh * sw);
    let out_frames = limit.unwrap_or(frames * st - (st - 1));
    let dims = [out_frames, height * sh, width * sw];
    let out = alloc_resident_f32(gpu, &[1, dims.iter().product(), channels])?;
    for_chunks(frames, plane * wide, |first, last| {
        let part = proj.forward(gpu, cache, &frames_of(&x, plane, first, last))?;
        na_launch(
            gpu,
            "ltx_na_shuffle",
            &[&part, &out],
            part.shape.iter().product(),
            &[height, width, channels, st, sh, sw, first, out_frames],
        )?;
        free_resident(gpu, part)
    })?;
    free_resident(gpu, x)?;
    Ok((out, dims))
}

fn na_launch(
    gpu: &mut Gpu,
    function: &str,
    tensors: &[&GpuTensor],
    total: usize,
    values: &[usize],
) -> DiffusionResult<()> {
    let mut args = hip_bridge::KernargBlob::new();
    for tensor in tensors {
        args.push_ptr(tensor.buf.as_ptr());
    }
    args.push_i32(i32_kernel_dim("LTX decoder kernel", total)?);
    for &value in values {
        args.push_i32(i32_kernel_dim("LTX decoder kernel", value)?);
    }
    args.pad_to(16);
    ensure_and_launch_diffusion_kernel(
        gpu,
        "diffusion_ltx_na",
        NA_HIP_SRC,
        function,
        [total.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        &mut args,
    )
}

const NA_HIP_SRC: &str = r#"
#include <hip/hip_runtime.h>

#define ITEM(total) \
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i >= (unsigned)total) return

typedef _Float16 __attribute__((ext_vector_type(16))) half16_t;
typedef float    __attribute__((ext_vector_type(8)))  float8_t;

// RMS norm with weights, then rotary angles interleaved over pairs (2j, 2j+1):
// pairs 0-7 by frame, 8-19 by row, 20-31 by column.
__device__ __forceinline__ void norm_rope(float* x, const float* weight, const float pos[3]) {
    float sum = 0.0f;
    for (int d = 0; d < 64; ++d) sum += x[d] * x[d];
    const float inv = rsqrtf(sum / 64.0f + 1e-6f);
    for (int j = 0; j < 32; ++j) {
        const int axis = j < 8 ? 0 : (j < 20 ? 1 : 2);
        const int local = j < 8 ? j : (j < 20 ? j - 8 : j - 20);
        const float dim = axis == 0 ? 16.0f : 24.0f;
        const float freq = 1.0f / powf(10000.0f, 2.0f * local / dim);
        float s, c;
        sincosf(pos[axis] * freq, &s, &c);
        const float a = x[2 * j] * inv * weight[2 * j];
        const float b = x[2 * j + 1] * inv * weight[2 * j + 1];
        x[2 * j] = c * a - s * b;
        x[2 * j + 1] = s * a + c * b;
    }
}

// Value of the same lane in the other half-wave.
__device__ __forceinline__ unsigned swap_u32(unsigned x) {
    return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false);
}

// One (padded position, head, q/k/v) per thread, from a [rows * w, 3C] chunk whose
// first frame is `first`, into the whole grid's buffers; padding columns are zeros.
extern "C" __global__ void ltx_na_pack(
    const float* __restrict__ qkv, const float* __restrict__ qw, const float* __restrict__ kw,
    _Float16* __restrict__ q16, _Float16* __restrict__ k16, _Float16* __restrict__ vt16,
    int total, int heads, int h, int w, int wp, int first, int all_rows
) {
    ITEM(total);
    const unsigned which = i % 3, head = i / 3 % heads, pos = i / 3 / heads;
    const unsigned x = pos % wp, row = pos / wp;
    const unsigned channels = heads * 64;
    float v[64];
    if (x < (unsigned)w) {
        const float* in = qkv + ((long)row * w + x) * 3 * channels + which * channels + head * 64;
        for (int d = 0; d < 64; ++d) v[d] = in[d];
        if (which < 2) {
            const float at[3] = {(float)(row / h + first), (float)(row % h), (float)x};
            norm_rope(v, which ? kw : qw, at);
        }
    } else {
        for (int d = 0; d < 64; ++d) v[d] = 0.0f;
    }
    const long line = (long)head * all_rows + (long)first * h + row;
    if (which < 2) {
        _Float16* out = (which ? k16 : q16) + (line * wp + x) * 64;
        for (int d = 0; d < 64; ++d) out[d] = (_Float16)v[d];
    } else {
        _Float16* out = vt16 + (line * (wp / 16) + x / 16) * 1024 + x % 16;
        for (int d = 0; d < 64; ++d) out[d * 16] = (_Float16)v[d];
    }
}

// A wave owns 16 queries along a row, offset so their column windows fall in two
// aligned 16-key tiles, and walks the window's (frame, row) pairs: K.Qt scores
// masked per query to its own columns, then Vt.Pt, as diffusion_attention_wmma
// lays them out (lane t&15 is the query).
extern "C" __global__ void ltx_na_attend_wmma(
    const _Float16* __restrict__ q16, const _Float16* __restrict__ k16,
    const _Float16* __restrict__ vt16, float* __restrict__ out,
    int waves, int qframes, int frames, int h, int w, int wp,
    int kt, int kh, int kw, int first, int heads
) {
    const int tid = threadIdx.x & 31, t = tid & 15, hi = tid >> 4;
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= waves) return;
    const int offset = max(16 - kw / 2, 0);
    const int tiles = (w - 1 + offset) / 16 + 1;
    const int tile = gid % tiles, y = gid / tiles % h;
    const int tq = gid / tiles / h % qframes + first, head = gid / tiles / h / qframes;
    const int x = tile * 16 + t - offset, xe = min(max(x, 0), w - 1);
    const int t0 = min(max(tq - kt / 2, 0), frames - kt);
    const int y0 = min(max(y - kh / 2, 0), h - kh);
    const int sx = min(max(xe - kw / 2, 0), w - kw);
    const int x_lo = min(max(tile * 16 - offset, 0), w - 1);
    const int x_hi = min(max(tile * 16 + 15 - offset, 0), w - 1);
    const int tile_lo = min(max(x_lo - kw / 2, 0), w - kw) / 16;
    const int tile_hi = (min(max(x_hi - kw / 2, 0), w - kw) + kw - 1) / 16;
    const long rows = (long)frames * h;
    const _Float16* qrow = q16 + (((long)head * rows + tq * h + y) * wp + xe) * 64;
    half16_t q[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) q[c] = *(const half16_t*)(qrow + c * 16);
    float8_t acc[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) acc[d] = (float8_t)(0.0f);
    float m = -INFINITY, l = 0.0f;
    const float LOG2E = 1.44269504f;
    for (int dt = 0; dt < kt; ++dt)
    for (int dy = 0; dy < kh; ++dy) {
        const long line = (long)head * rows + (t0 + dt) * h + y0 + dy;
        const _Float16* kline = k16 + line * wp * 64;
        const _Float16* vline = vt16 + line * (wp / 16) * 1024;
        for (int kx = tile_lo; kx <= tile_hi; ++kx) {
            const _Float16* krow = kline + (kx * 16 + t) * 64;
            float8_t s = (float8_t)(0.0f);
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    *(const half16_t*)(krow + c * 16), q[c], s);
            float best = m;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int key = kx * 16 + 2 * j + hi;
                s[j] = (key >= sx && key < sx + kw) ? s[j] * LOG2E : -INFINITY;
                best = fmaxf(best, s[j]);
            }
            best = fmaxf(best, __uint_as_float(swap_u32(__float_as_uint(best))));
            const float corr = best == -INFINITY ? 1.0f : __builtin_amdgcn_exp2f(m - best);
            m = best;
            union { half16_t h; unsigned u[8]; } p;
            float sum = 0.0f;
            _Float16 own[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float e = s[j] == -INFINITY ? 0.0f : __builtin_amdgcn_exp2f(s[j] - best);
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
            const _Float16* vtile = vline + kx * 1024 + t * 16;
            #pragma unroll
            for (int d = 0; d < 4; ++d)
                acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    *(const half16_t*)(vtile + d * 256), p.h, acc[d] * corr);
        }
    }
    if (x < 0 || x >= w) return;
    const float inv = 1.0f / l;
    float* o = out + ((long)(tq - first) * h * w + y * w + x) * heads * 64 + head * 64;
    #pragma unroll
    for (int d = 0; d < 4; ++d)
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[d * 16 + 2 * j + hi] = acc[d][j] * inv;
}

extern "C" __global__ void ltx_na_add(float* x, const float* __restrict__ y, int total) {
    ITEM(total);
    x[i] += y[i];
}

// in: [frames, h, w, (c st sh sw)] of input frames from `first`; out: the whole
// [out_frames, h sh, w sw, c]. Doubled time drops the first output frame.
extern "C" __global__ void ltx_na_shuffle(
    const float* __restrict__ in, float* __restrict__ out, int total,
    int h, int w, int c, int st, int sh, int sw, int first, int out_frames
) {
    ITEM(total);
    const unsigned wide = c * st * sh * sw;
    const unsigned fold = i % wide, token = i / wide;
    const unsigned x = token % w, y = token / w % h, t = token / w / h + first;
    const unsigned p3 = fold % sw, p2 = fold / sw % sh, p1 = fold / sw / sh % st;
    const unsigned ch = fold / sw / sh / st;
    const int frame = (int)(t * st + p1) - (st - 1);
    if (frame < 0 || frame >= out_frames) return;
    out[(((long)frame * h * sh + y * sh + p2) * w * sw + x * sw + p3) * c + ch] = in[i];
}

// One query and head per thread over the packed grid: softmax over its window
// (kt, kh, kw), which shifts inward at the borders; out holds frames from `first`.
// The path without matrix units.
extern "C" __global__ void ltx_na_attend(
    const _Float16* __restrict__ q16, const _Float16* __restrict__ k16,
    const _Float16* __restrict__ vt16, float* __restrict__ out, int total,
    int heads, int frames, int h, int w, int wp, int kt, int kh, int kw, int first
) {
    ITEM(total);
    const unsigned queries = total / heads;
    const unsigned head = i / queries, token = i % queries;
    const int t = token / (h * w) + first, y = token / w % h, x = token % w;
    const int t0 = min(max(t - kt / 2, 0), frames - kt);
    const int y0 = min(max(y - kh / 2, 0), h - kh);
    const int x0 = min(max(x - kw / 2, 0), w - kw);
    const long rows = (long)frames * h;
    const _Float16* qrow = q16 + (((long)head * rows + t * h + y) * wp + x) * 64;
    float q[64], acc[64];
    for (int d = 0; d < 64; ++d) {
        q[d] = (float)qrow[d];
        acc[d] = 0.0f;
    }
    float best = -INFINITY, total_weight = 0.0f;
    for (int dt = 0; dt < kt; ++dt)
    for (int dy = 0; dy < kh; ++dy) {
        const long line = (long)head * rows + (t0 + dt) * h + y0 + dy;
        for (int dx = 0; dx < kw; ++dx) {
            const int kx = x0 + dx;
            const _Float16* k = k16 + (line * wp + kx) * 64;
            const _Float16* v = vt16 + (line * (wp / 16) + kx / 16) * 1024 + kx % 16;
            float score = 0.0f;
            for (int d = 0; d < 64; ++d) score += q[d] * (float)k[d];
            const float next = fmaxf(best, score);
            const float fade = __expf(best - next), weight = __expf(score - next);
            total_weight = total_weight * fade + weight;
            for (int d = 0; d < 64; ++d) acc[d] = acc[d] * fade + weight * (float)v[d * 16];
            best = next;
        }
    }
    float* o = out + (long)token * heads * 64 + head * 64;
    for (int d = 0; d < 64; ++d) o[d] = acc[d] / total_weight;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// The matrix-unit kernel against the plain one, on odd grids with windows that
    /// shift at every border; and packing in two chunks against packing at once.
    #[test]
    fn wmma_attention_matches_scalar() {
        let Ok(mut gpu) = Gpu::init_with_device(0) else {
            eprintln!("skip: no ROCm GPU");
            return;
        };
        if !gpu.arch_caps.has_wmma_w32() {
            eprintln!("skip: no WMMA");
            return;
        }
        let gpu = &mut gpu;
        for (dims, window, heads) in [([7, 9, 37], [3, 5, 11], 2), ([5, 6, 9], [3, 5, 5], 3)] {
            let [frames, height, width] = dims;
            let (plane, channels) = (height * width, heads * HEAD_DIM);
            let mut seed = 12345u64;
            let mut random = || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
            };
            let qkv: Vec<f32> = (0..frames * plane * 3 * channels)
                .map(|_| random())
                .collect();
            let norms: Vec<f32> = (0..2 * HEAD_DIM).map(|_| 0.5 + random().abs()).collect();
            let q_norm = upload(gpu, &norms[..HEAD_DIM], &[HEAD_DIM]).unwrap();
            let k_norm = upload(gpu, &norms[HEAD_DIM..], &[HEAD_DIM]).unwrap();
            let (first, last) = (1, frames - 1);
            let queries = (last - first) * plane;
            let mut results = Vec::new();
            for (wmma, splits) in [
                (false, vec![0, 3, frames]),
                (true, vec![0, 3, frames]),
                (true, vec![0, frames]),
            ] {
                let packed = Packed::new(gpu, Packed::elements(dims, channels)).unwrap();
                for pair in splits.windows(2) {
                    let part = &qkv[pair[0] * plane * 3 * channels..pair[1] * plane * 3 * channels];
                    let rows = (pair[1] - pair[0]) * plane;
                    let input = upload(gpu, part, &[1, rows, 3 * channels]).unwrap();
                    na_pack(gpu, &input, [&q_norm, &k_norm], &packed, dims, pair[0]).unwrap();
                    free_resident(gpu, input).unwrap();
                }
                let out = alloc_resident_f32(gpu, &[1, queries, channels]).unwrap();
                na_attend(gpu, &packed, &out, dims, window, [first, last], wmma).unwrap();
                results.push(download_resident(gpu, &out).unwrap().data);
                packed.free(gpu).unwrap();
            }
            assert_eq!(results[1], results[2], "{dims:?}: chunked packing differs");
            // f16 operands: about 1e-3 relative on values near 1, so a bound on the
            // mean catches a misplaced key that one large outlier bound would not.
            let errors: Vec<f32> = results[0]
                .iter()
                .zip(&results[1])
                .map(|(a, b)| (a - b).abs())
                .collect();
            let worst = errors.iter().fold(0.0f32, |a, &b| a.max(b));
            let mean = errors.iter().sum::<f32>() / errors.len() as f32;
            eprintln!("{dims:?} {window:?}: worst {worst}, mean {mean}");
            assert!(
                worst < 5e-2 && mean < 3e-3,
                "{dims:?} {window:?}: worst {worst}, mean {mean}"
            );
        }
    }

    /// Stage-5-shaped timing of the matrix-unit kernel: `cargo test --release
    /// -p hipfire-diffusion na_attention_bench -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing, not a check"]
    fn na_attention_bench() {
        let mut gpu = Gpu::init_with_device(0).unwrap();
        let gpu = &mut gpu;
        let (dims, window, heads) = ([25, 80, 128], [11, 11, 11], 4);
        let channels = heads * HEAD_DIM;
        let packed = Packed::new(gpu, Packed::elements(dims, channels)).unwrap();
        let tokens = dims.iter().product::<usize>();
        let qkv: Vec<f32> = (0..tokens * 3 * channels)
            .map(|i| ((i * 2654435761) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let norms = upload(gpu, &[1.0; HEAD_DIM], &[HEAD_DIM]).unwrap();
        let input = upload(gpu, &qkv, &[1, tokens, 3 * channels]).unwrap();
        na_pack(gpu, &input, [&norms, &norms], &packed, dims, 0).unwrap();
        let out = alloc_resident_f32(gpu, &[1, tokens, channels]).unwrap();
        for round in 0..4 {
            gpu.hip.device_synchronize().unwrap();
            let start = std::time::Instant::now();
            na_attend(gpu, &packed, &out, dims, window, [0, dims[0]], true).unwrap();
            gpu.hip.device_synchronize().unwrap();
            let seconds = start.elapsed().as_secs_f64();
            let useful = (tokens * heads * 1331 * HEAD_DIM * 4) as f64;
            println!(
                "round {round}: {:.1} ms, {:.1} useful TFLOPS",
                seconds * 1e3,
                useful / seconds / 1e12
            );
        }
    }
}
