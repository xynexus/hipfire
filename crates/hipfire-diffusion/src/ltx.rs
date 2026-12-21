// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! LTX-2.3, video from a prompt and optionally its first frame: the Gemma 3 prompt
//! encoder, the text connectors, the joint video + audio transformer, the video coder
//! and the sound.
//!
//! The distilled checkpoint samples in eight Euler steps without guidance.
//!
//! Every tensor stays on the device between the prompt and the frames. Weights
//! come and go by stage: the encoder's are freed before the transformer's load,
//! and those before the decoder runs.

use super::*;
use hipfire_rdna::{Gpu, GpuTensor};

mod audio;
mod na_decoder;
pub use audio::AUDIO_RATE;

const EPS: f32 = 1e-6;
const TEXT_TOKENS: usize = 1024;
const SIGMAS: [f32; 9] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
];
/// Pixels per latent cell, in time and in space.
const TIME_SCALE: usize = 8;
const SPACE_SCALE: usize = 32;
const LATENT_CHANNELS: usize = 128;
const AUDIO_LATENTS_PER_SECOND: f64 = 25.0;

#[derive(Debug, Clone)]
pub struct VideoRequest {
    pub prompt: String,
    /// Multiples of 32.
    pub width: usize,
    pub height: usize,
    /// One more than a multiple of 8.
    pub frames: usize,
    pub fps: f32,
    pub seed: i64,
    /// What the first frame shows; scaled to cover the frame, the overhang cut off.
    pub image: Option<RgbImageBatch>,
}

#[derive(Debug, Clone)]
pub struct VideoOutput {
    pub width: usize,
    pub height: usize,
    pub fps: f32,
    /// RGB8, frame after frame.
    pub rgb: Vec<u8>,
    /// Interleaved stereo at [`AUDIO_RATE`].
    pub sound: Vec<f32>,
}

impl VideoRequest {
    fn validate(&self) -> DiffusionResult<()> {
        let ok = self.width > 0
            && self.height > 0
            && self.width % SPACE_SCALE == 0
            && self.height % SPACE_SCALE == 0
            && self.frames % TIME_SCALE == 1
            && self.fps.is_finite()
            && self.fps > 0.0;
        if !ok {
            return Err(DiffusionError::InvalidRequest(format!(
                "a video needs a width and height divisible by {SPACE_SCALE}, a frame count one \
                 above a multiple of {TIME_SCALE} and a positive frame rate, got {}x{}, {} frames \
                 at {} fps",
                self.width, self.height, self.frames, self.fps
            )));
        }
        Ok(())
    }

    fn latent_frames(&self) -> usize {
        self.frames / TIME_SCALE + 1
    }

    fn audio_frames(&self) -> usize {
        let seconds = self.frames as f64 / f64::from(self.fps);
        ((seconds * AUDIO_LATENTS_PER_SECOND).round() as usize).max(1)
    }
}

/// Told how much of the work is done, several times a second; may block to let other
/// work have the GPU, or fail to stop.
pub type VideoProgress<'a> = &'a mut dyn FnMut(f32) -> DiffusionResult<()>;

/// Finish what is queued, so that a pause really leaves the GPU idle, then report.
fn report(gpu: &Gpu, progress: VideoProgress, done: f32) -> DiffusionResult<()> {
    gpu.hip.device_synchronize().map_err(backend)?;
    progress(done)
}

/// Where the sampler and the decoder begin, of a typical clip's whole time.
const SAMPLING: f32 = 0.06;
const DECODING: f32 = 0.74;

fn backend(error: impl std::fmt::Display) -> DiffusionError {
    DiffusionError::BackendUnavailable(error.to_string())
}

fn upload(gpu: &mut Gpu, data: &[f32], shape: &[usize]) -> DiffusionResult<GpuTensor> {
    gpu.upload_f32(data, shape).map_err(backend)
}

/// Row `index` of a `[rows, width]` table as the `[1, width]` the adaLN ops take.
fn row(table: &GpuTensor, index: usize) -> GpuTensor {
    let width = table.shape[1];
    view_resident(table, index * width, &[1, width])
}

/// One of this module's elementwise kernels, over `total` work items.
fn launch(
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
    args.push_i32(i32_kernel_dim("LTX kernel", total)?);
    for &value in values {
        args.push_i32(i32_kernel_dim("LTX kernel", value)?);
    }
    args.pad_to(16);
    ensure_and_launch_diffusion_kernel(
        gpu,
        "diffusion_ltx",
        DIFFUSION_LTX_HIP_SRC,
        function,
        [total.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        &mut args,
    )
}

/// `a + b`, freeing both.
fn add(gpu: &mut Gpu, a: GpuTensor, b: GpuTensor) -> DiffusionResult<GpuTensor> {
    let sum = tensor_add_resident(gpu, &a, &b)?;
    free_resident(gpu, a)?;
    free_resident(gpu, b)?;
    Ok(sum)
}

#[derive(Debug, Clone)]
struct Linear {
    weight: ResidentWeight,
    bias: Option<CpuTensor>,
}

impl Linear {
    fn load(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        Ok(Self {
            weight: ResidentWeight::from_hfq(hfq, &format!("{prefix}.weight"))?,
            bias: optional_tensor(hfq, &format!("{prefix}.bias"))?,
        })
    }

    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        input: &GpuTensor,
    ) -> DiffusionResult<GpuTensor> {
        linear_resident_weight_resident(gpu, cache, input, &self.weight, self.bias.as_ref())
    }

    fn consume(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        input: GpuTensor,
    ) -> DiffusionResult<GpuTensor> {
        let output = self.forward(gpu, cache, &input)?;
        free_resident(gpu, input)?;
        Ok(output)
    }
}

/// `head_dim/2` angles for each head of each token. Unlike the image models' tables,
/// heads differ: one set of frequencies is spread over all of them.
struct Rope(GpuTensor);

impl Rope {
    /// `positions` holds a row of `axes` fractions for each token.
    fn upload(
        gpu: &mut Gpu,
        positions: &[f32],
        axes: usize,
        width: usize,
    ) -> DiffusionResult<Self> {
        let table = rope_table(positions, axes, width);
        let tokens = positions.len() / axes;
        upload(gpu, &table, &[2, tokens, width / 2]).map(Self)
    }

    /// Rotate `[batch 1, tokens, width]` in place. Each head is split in half: the
    /// first half holds the real parts.
    fn apply(&self, gpu: &mut Gpu, input: &GpuTensor, heads: usize) -> DiffusionResult<()> {
        let [_, tokens, width] = resident_dims3(&input.shape, "LTX rope")?;
        if self.0.shape != [2, tokens, width / 2] {
            return Err(DiffusionError::InvalidMetadata(format!(
                "rope table {:?} does not fit {:?}",
                self.0.shape, input.shape
            )));
        }
        launch(
            gpu,
            "diffusion_ltx_rope",
            &[input, &self.0],
            tokens * width / 2,
            &[tokens, width, width / heads],
        )
    }
}

/// Cosines of every token, then sines. Frequencies are laid out `[freq, axis]`, with
/// what does not divide evenly left unrotated at the front.
fn rope_table(positions: &[f32], axes: usize, width: usize) -> Vec<f32> {
    let (half, tokens) = (width / 2, positions.len() / axes);
    let count = half / axes;
    let pad = half - count * axes;
    let freqs: Vec<f32> = (0..count)
        .map(|i| {
            let t = i as f64 / (count - 1) as f64;
            (10000f64.powf(t) * std::f64::consts::FRAC_PI_2) as f32
        })
        .collect();
    let mut table = vec![0.0; 2 * tokens * half];
    let (cos, sin) = table.split_at_mut(tokens * half);
    for (token, position) in positions.chunks_exact(axes).enumerate() {
        let at = token * half;
        cos[at..at + pad].fill(1.0);
        for (i, freq) in freqs.iter().enumerate() {
            for (axis, p) in position.iter().enumerate() {
                let (s, c) = ((p * 2.0 - 1.0) * freq).sin_cos();
                cos[at + pad + i * axes + axis] = c;
                sin[at + pad + i * axes + axis] = s;
            }
        }
    }
    table
}

/// Token positions as fractions of the model's 20 s x 2048 x 2048 span: the middle of
/// the pixels a latent covers. The first latent frame covers a single picture frame.
fn video_positions(frames: usize, height: usize, width: usize, fps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * height * width * 3);
    let time = |t: usize| ((t * TIME_SCALE + 1) as f32 - TIME_SCALE as f32).max(0.0) / fps;
    let space = |i: usize| (i as f32 + 0.5) * SPACE_SCALE as f32 / 2048.0;
    for t in 0..frames {
        for y in 0..height {
            for x in 0..width {
                out.extend([(time(t) + time(t + 1)) / 2.0 / 20.0, space(y), space(x)]);
            }
        }
    }
    out
}

/// A sound latent covers four 10 ms spectrogram rows, the first one a single row.
fn audio_positions(frames: usize) -> Vec<f32> {
    let time = |t: usize| ((t * 4 + 1) as f32 - 4.0).max(0.0) * 160.0 / 16000.0;
    (0..frames)
        .map(|t| (time(t) + time(t + 1)) / 2.0 / 20.0)
        .collect()
}

#[derive(Debug, Clone)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    gate: Linear,
    q_norm: CpuTensor,
    k_norm: CpuTensor,
}

impl Attention {
    const HEADS: usize = 32;

    fn load(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        let linear = |name: &str| Linear::load(hfq, &format!("{prefix}.{name}"));
        let norm = |name: &str| cpu_tensor_from_hfq(hfq, &format!("{prefix}.{name}.weight"));
        Ok(Self {
            q: linear("to_q")?,
            k: linear("to_k")?,
            v: linear("to_v")?,
            out: linear("to_out.0")?,
            gate: linear("to_gate_logits")?,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
        })
    }

    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        input: &GpuTensor,
        context: &GpuTensor,
        ropes: Option<[&Rope; 2]>,
    ) -> DiffusionResult<GpuTensor> {
        let mut project = |linear: &Linear, norm: &CpuTensor, from: &GpuTensor| {
            let projected = linear.forward(gpu, cache, from)?;
            let normed = rms_norm_resident(gpu, cache, &projected, norm, EPS)?;
            free_resident(gpu, projected)?;
            Ok::<_, DiffusionError>(normed)
        };
        let q = project(&self.q, &self.q_norm, input)?;
        let k = project(&self.k, &self.k_norm, context)?;
        if let Some([q_rope, k_rope]) = ropes {
            q_rope.apply(gpu, &q, Self::HEADS)?;
            k_rope.apply(gpu, &k, Self::HEADS)?;
        }
        let v = self.v.forward(gpu, cache, context)?;
        let attended = scaled_dot_product_attention_resident(gpu, &q, &k, &v, Self::HEADS)?;
        for tensor in [q, k, v] {
            free_resident(gpu, tensor)?;
        }
        let gate = self.gate.forward(gpu, cache, input)?;
        let [_, tokens, width] = resident_dims3(&attended.shape, "LTX attention")?;
        launch(
            gpu,
            "diffusion_ltx_head_gate",
            &[&attended, &gate],
            tokens * width,
            &[width, Self::HEADS],
        )?;
        free_resident(gpu, gate)?;
        self.out.consume(gpu, cache, attended)
    }
}

#[derive(Debug, Clone)]
struct FeedForward {
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn load(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        Ok(Self {
            up: Linear::load(hfq, &format!("{prefix}.net.0.proj"))?,
            down: Linear::load(hfq, &format!("{prefix}.net.2"))?,
        })
    }

    fn consume(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        input: GpuTensor,
    ) -> DiffusionResult<GpuTensor> {
        let hidden = self.up.consume(gpu, cache, input)?;
        activation_into(gpu, &hidden, &hidden, "diffusion_gelu_tanh_f32")?;
        self.down.consume(gpu, cache, hidden)
    }
}

/// `adaLN-single`: a timestep's embedding, and modulation rows made from it.
#[derive(Debug, Clone)]
struct AdaLn {
    up: Linear,
    down: Linear,
    out: Linear,
}

impl AdaLn {
    fn load(hfq: &HfqFile, name: &str) -> DiffusionResult<Self> {
        let prefix = format!("transformer/tensors/{name}");
        let embedder = format!("{prefix}.emb.timestep_embedder");
        Ok(Self {
            up: Linear::load(hfq, &format!("{embedder}.linear_1"))?,
            down: Linear::load(hfq, &format!("{embedder}.linear_2"))?,
            out: Linear::load(hfq, &format!("{prefix}.linear"))?,
        })
    }

    /// The modulation rows, and the embedding itself.
    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        sigma: f32,
    ) -> DiffusionResult<[Vec<f32>; 2]> {
        let wave = timestep_embedding(&[sigma * 1000.0], 256, true, 0.0)?;
        let wave = upload(gpu, &wave.data, &[1, 256])?;
        let hidden = self.up.consume(gpu, cache, wave)?;
        let active = silu_resident(gpu, &hidden)?;
        free_resident(gpu, hidden)?;
        let embedding = self.down.consume(gpu, cache, active)?;
        let active = silu_resident(gpu, &embedding)?;
        let rows = self.out.consume(gpu, cache, active)?;
        let host = [
            download_resident(gpu, &rows)?.data,
            download_resident(gpu, &embedding)?.data,
        ];
        free_resident(gpu, rows)?;
        free_resident(gpu, embedding)?;
        Ok(host)
    }
}

/// `table + rows`, the modulation of one block.
fn modulation(table: &CpuTensor, rows: &[f32], out: &mut Vec<f32>) {
    out.extend(table.data.iter().zip(rows).map(|(a, b)| a + b));
}

/// The first `tokens` of `[1, all, width]`.
fn head(tensor: &GpuTensor, tokens: usize) -> GpuTensor {
    view_resident(tensor, 0, &[1, tokens, tensor.shape[2]])
}

/// Put `part` over the first tokens of `whole`; frees it.
fn overwrite_head(gpu: &mut Gpu, whole: &GpuTensor, part: GpuTensor) -> DiffusionResult<()> {
    let bytes = part.shape.iter().product::<usize>() * 4;
    gpu.copy_d2d(&part, whole, bytes).map_err(backend)?;
    free_resident(gpu, part)
}

/// Whether the table's row for timestep zero is to be used on the given tokens. The
/// crossing between picture and sound has none.
fn given_row(state: &Modality, index: usize) -> Option<usize> {
    (state.given > 0 && index < rows::PROMPT).then_some(rows::GIVEN + index)
}

/// Root-mean-square norm without weights, then `x * (1 + scale) + shift`.
fn modulated_norm(
    gpu: &mut Gpu,
    cache: &mut RocmWeightCache,
    state: &Modality,
    table: &GpuTensor,
    [shift, scale]: [usize; 2],
) -> DiffusionResult<GpuTensor> {
    let normed = rms_norm_resident(gpu, cache, &state.hidden, state.ones, EPS)?;
    let output = modulate_3d_resident(gpu, &normed, &row(table, shift), &row(table, scale))?;
    if let (Some(shift), Some(scale)) = (given_row(state, shift), given_row(state, scale)) {
        let part = head(&normed, state.given);
        let part = modulate_3d_resident(gpu, &part, &row(table, shift), &row(table, scale))?;
        overwrite_head(gpu, &output, part)?;
    }
    free_resident(gpu, normed)?;
    Ok(output)
}

/// `state += update * gate`, freeing what it replaces.
fn gated_add(
    gpu: &mut Gpu,
    state: &mut Modality,
    update: GpuTensor,
    table: &GpuTensor,
    gate: usize,
) -> DiffusionResult<()> {
    let next = gated_residual_3d_resident(gpu, &state.hidden, &update, &row(table, gate))?;
    if let Some(gate) = given_row(state, gate) {
        let [old, part] = [&state.hidden, &update].map(|tensor| head(tensor, state.given));
        let part = gated_residual_3d_resident(gpu, &old, &part, &row(table, gate))?;
        overwrite_head(gpu, &next, part)?;
    }
    free_resident(gpu, update)?;
    free_resident(gpu, std::mem::replace(&mut state.hidden, next))
}

/// One modality's half of a transformer block.
#[derive(Debug, Clone)]
struct Stream {
    self_attention: Attention,
    text_attention: Attention,
    feed_forward: FeedForward,
    /// Queries from this modality, keys from the other.
    cross_attention: Attention,
    table: CpuTensor,
    prompt_table: CpuTensor,
    cross_table: CpuTensor,
}

/// Rows of the modulation table a block uploads.
mod rows {
    pub const SELF: usize = 0;
    pub const FEED_FORWARD: usize = 3;
    pub const TEXT: usize = 6;
    pub const PROMPT: usize = 9;
    /// Scale and shift of this modality as the query of the other's sound-to-video
    /// attention, then of video-to-sound, then the gate.
    pub const CROSS: usize = 11;
    pub const CROSS_GATE: usize = 15;
    /// The rows before `PROMPT` once more, for tokens that are given.
    pub const GIVEN: usize = 16;
}

impl Stream {
    fn load(hfq: &HfqFile, block: &str, audio: bool) -> DiffusionResult<Self> {
        let p = if audio { "audio_" } else { "" };
        let (cross, table) = if audio {
            ("video_to_audio_attn", "scale_shift_table_a2v_ca_audio")
        } else {
            ("audio_to_video_attn", "scale_shift_table_a2v_ca_video")
        };
        let tensor = |name: String| cpu_tensor_from_hfq(hfq, &format!("{block}.{name}"));
        Ok(Self {
            self_attention: Attention::load(hfq, &format!("{block}.{p}attn1"))?,
            text_attention: Attention::load(hfq, &format!("{block}.{p}attn2"))?,
            feed_forward: FeedForward::load(hfq, &format!("{block}.{p}ff"))?,
            cross_attention: Attention::load(hfq, &format!("{block}.{cross}"))?,
            table: tensor(format!("{p}scale_shift_table"))?,
            prompt_table: tensor(format!("{p}prompt_scale_shift_table"))?,
            cross_table: tensor(table.to_string())?,
        })
    }

    fn modulation(&self, gpu: &mut Gpu, step: &StepRows) -> DiffusionResult<GpuTensor> {
        let width = self.table.shape[1];
        let mut data = Vec::with_capacity(25 * width);
        modulation(&self.table, &step.main, &mut data);
        modulation(&self.prompt_table, &step.prompt, &mut data);
        let cross: Vec<f32> = step.cross.iter().chain(&step.gate).copied().collect();
        modulation(&self.cross_table, &cross, &mut data);
        if let Some([main, _]) = &step.given {
            modulation(&self.table, main, &mut data);
        }
        upload(gpu, &data, &[data.len() / width, width])
    }

    fn attend_self_and_text(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        state: &mut Modality,
        m: &GpuTensor,
    ) -> DiffusionResult<()> {
        let at = [rows::SELF, rows::SELF + 1];
        let x = modulated_norm(gpu, cache, state, m, at)?;
        let ropes = Some([&state.rope, &state.rope]);
        let update = self.self_attention.forward(gpu, cache, &x, &x, ropes)?;
        free_resident(gpu, x)?;
        gated_add(gpu, state, update, m, rows::SELF + 2)?;

        let at = [rows::TEXT, rows::TEXT + 1];
        let x = modulated_norm(gpu, cache, state, m, at)?;
        let text = modulate_3d_resident(
            gpu,
            &state.text,
            &row(m, rows::PROMPT),
            &row(m, rows::PROMPT + 1),
        )?;
        let update = self.text_attention.forward(gpu, cache, &x, &text, None)?;
        free_resident(gpu, x)?;
        free_resident(gpu, text)?;
        gated_add(gpu, state, update, m, rows::TEXT + 2)
    }

    fn feed(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        state: &mut Modality,
        m: &GpuTensor,
    ) -> DiffusionResult<()> {
        let at = [rows::FEED_FORWARD, rows::FEED_FORWARD + 1];
        let x = modulated_norm(gpu, cache, state, m, at)?;
        let update = self.feed_forward.consume(gpu, cache, x)?;
        gated_add(gpu, state, update, m, rows::FEED_FORWARD + 2)
    }
}

/// The activations of one modality on their way through the blocks.
struct Modality<'a> {
    hidden: GpuTensor,
    /// How many tokens, from the first, are given instead of sampled.
    given: usize,
    /// Tokens of the first latent frame, which LTX-2.5 marks as a keyframe.
    first_frame: usize,
    text: GpuTensor,
    rope: Rope,
    cross_rope: Rope,
    ones: &'a CpuTensor,
}

/// What a timestep contributes to every block of one modality.
struct StepRows {
    main: Vec<f32>,
    /// `main` and `embedding` at timestep zero, for tokens that are given.
    given: Option<[Vec<f32>; 2]>,
    prompt: Vec<f32>,
    cross: Vec<f32>,
    gate: Vec<f32>,
    embedding: Vec<f32>,
}

/// A modality's layers outside the blocks.
#[derive(Debug, Clone)]
struct Ends {
    input: Linear,
    /// LTX-2.5: added to the first latent frame's tokens after `input`, in
    /// every generation (the reference marks that frame whether or not a
    /// picture is given).
    keyframes: Option<CpuTensor>,
    output: Linear,
    output_table: CpuTensor,
    main: AdaLn,
    prompt: AdaLn,
    cross: AdaLn,
    gate: AdaLn,
    ones: CpuTensor,
}

impl Ends {
    fn load(hfq: &HfqFile, audio: bool) -> DiffusionResult<Self> {
        let p = if audio { "audio_" } else { "" };
        let (cross, gate) = if audio {
            ("audio", "v2a")
        } else {
            ("video", "a2v")
        };
        let linear = |name: &str| Linear::load(hfq, &format!("transformer/tensors/{p}{name}"));
        let table = format!("transformer/tensors/{p}scale_shift_table");
        let output_table = cpu_tensor_from_hfq(hfq, &table)?;
        let width = output_table.shape[1];
        Ok(Self {
            input: linear("patchify_proj")?,
            keyframes: optional_tensor(
                hfq,
                &format!("transformer/tensors/{p}keyframes_abs_pos_embedding"),
            )?,
            output: linear("proj_out")?,
            main: AdaLn::load(hfq, &format!("{p}adaln_single"))?,
            prompt: AdaLn::load(hfq, &format!("{p}prompt_adaln_single"))?,
            cross: AdaLn::load(hfq, &format!("av_ca_{cross}_scale_shift_adaln_single"))?,
            gate: AdaLn::load(hfq, &format!("av_ca_{gate}_gate_adaln_single"))?,
            ones: ones(width),
            output_table,
        })
    }

    fn step_rows(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        sigma: f32,
        given: usize,
    ) -> DiffusionResult<StepRows> {
        let given = match given {
            0 => None,
            _ => Some(self.main.forward(gpu, cache, 0.0)?),
        };
        let [main, embedding] = self.main.forward(gpu, cache, sigma)?;
        let [prompt, _] = self.prompt.forward(gpu, cache, sigma)?;
        let [cross, _] = self.cross.forward(gpu, cache, sigma)?;
        let [gate, _] = self.gate.forward(gpu, cache, sigma)?;
        Ok(StepRows {
            main,
            given,
            prompt,
            cross,
            gate,
            embedding,
        })
    }

    fn finish(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        state: &Modality,
        step: &StepRows,
    ) -> DiffusionResult<CpuTensor> {
        let width = self.output_table.shape[1];
        let given = step.given.as_ref().map(|[_, embedding]| embedding);
        let mut table = Vec::with_capacity(4 * width);
        for embedding in [Some(&step.embedding), given].into_iter().flatten() {
            modulation(&self.output_table, &embedding.repeat(2), &mut table);
        }
        let table = upload(gpu, &table, &[table.len() / width, width])?;
        let normed = layer_norm_no_affine_resident(gpu, &state.hidden, EPS)?;
        let x = modulate_3d_resident(gpu, &normed, &row(&table, 0), &row(&table, 1))?;
        if state.given > 0 {
            let part = head(&normed, state.given);
            let part = modulate_3d_resident(gpu, &part, &row(&table, 2), &row(&table, 3))?;
            overwrite_head(gpu, &x, part)?;
        }
        free_resident(gpu, normed)?;
        free_resident(gpu, table)?;
        let output = self.output.consume(gpu, cache, x)?;
        let host = download_resident(gpu, &output)?;
        free_resident(gpu, output)?;
        Ok(host)
    }
}

fn ones(width: usize) -> CpuTensor {
    CpuTensor {
        shape: vec![width],
        data: vec![1.0; width],
    }
}

#[derive(Debug, Clone)]
struct Transformer {
    video: Ends,
    audio: Ends,
    blocks: Vec<[Stream; 2]>,
}

impl Transformer {
    fn load(hfq: &HfqFile) -> DiffusionResult<Self> {
        let mut blocks = Vec::new();
        loop {
            let block = format!("transformer/tensors/transformer_blocks.{}", blocks.len());
            if hfq
                .find_tensor_info(&format!("{block}.scale_shift_table"))
                .is_none()
            {
                break;
            }
            blocks.push([
                Stream::load(hfq, &block, false)?,
                Stream::load(hfq, &block, true)?,
            ]);
        }
        Ok(Self {
            video: Ends::load(hfq, false)?,
            audio: Ends::load(hfq, true)?,
            blocks,
        })
    }

    /// The velocities of the two modalities at `sigma`.
    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        latents: [&CpuTensor; 2],
        conditions: &mut [Modality; 2],
        sigma: f32,
        progress: VideoProgress,
    ) -> DiffusionResult<[CpuTensor; 2]> {
        let ends = [&self.video, &self.audio];
        let steps = [
            self.video
                .step_rows(gpu, cache, sigma, conditions[0].given)?,
            self.audio
                .step_rows(gpu, cache, sigma, conditions[1].given)?,
        ];
        for i in 0..2 {
            let x = upload(gpu, &latents[i].data, &latents[i].shape)?;
            let hidden = ends[i].input.consume(gpu, cache, x)?;
            if let (Some(mark), first) = (&ends[i].keyframes, conditions[i].first_frame) {
                let width = mark.data.len();
                let mark = upload(gpu, &mark.data, &[1, width])?;
                let zero = upload(gpu, &vec![0.0; width], &[1, width])?;
                // head + mark: the modulation with a zero scale.
                let part = modulate_3d_resident(gpu, &head(&hidden, first), &mark, &zero)?;
                overwrite_head(gpu, &hidden, part)?;
                free_resident(gpu, mark)?;
                free_resident(gpu, zero)?;
            }
            free_resident(gpu, std::mem::replace(&mut conditions[i].hidden, hidden))?;
        }
        for (index, block) in self.blocks.iter().enumerate() {
            if index % 4 == 0 {
                report(gpu, progress, index as f32 / self.blocks.len() as f32)?;
            }
            let tables = [
                block[0].modulation(gpu, &steps[0])?,
                block[1].modulation(gpu, &steps[1])?,
            ];
            for i in 0..2 {
                block[i].attend_self_and_text(gpu, cache, &mut conditions[i], &tables[i])?;
            }
            // Each modality looks at the other as it was before either changed.
            let mut sides = Vec::with_capacity(4);
            for pair in 0..2 {
                for i in 0..2 {
                    let at = rows::CROSS + 2 * pair;
                    let x = modulated_norm(gpu, cache, &conditions[i], &tables[i], [at + 1, at])?;
                    sides.push(x);
                }
            }
            for i in 0..2 {
                let (query, keys) = (&sides[2 * i + i], &sides[2 * i + 1 - i]);
                let ropes = [&conditions[i].cross_rope, &conditions[1 - i].cross_rope];
                let update =
                    block[i]
                        .cross_attention
                        .forward(gpu, cache, query, keys, Some(ropes))?;
                gated_add(
                    gpu,
                    &mut conditions[i],
                    update,
                    &tables[i],
                    rows::CROSS_GATE,
                )?;
            }
            for side in sides {
                free_resident(gpu, side)?;
            }
            for i in 0..2 {
                block[i].feed(gpu, cache, &mut conditions[i], &tables[i])?;
            }
            for table in tables {
                free_resident(gpu, table)?;
            }
        }
        Ok([
            self.video.finish(gpu, cache, &conditions[0], &steps[0])?,
            self.audio.finish(gpu, cache, &conditions[1], &steps[1])?,
        ])
    }
}

/// Turns the prompt encoder's features into one modality's text context.
#[derive(Debug, Clone)]
struct Connector {
    projection: Linear,
    registers: CpuTensor,
    blocks: Vec<(Attention, FeedForward)>,
    ones: CpuTensor,
}

impl Connector {
    fn load(hfq: &HfqFile, modality: &str) -> DiffusionResult<Self> {
        let prefix = format!("transformer/tensors/{modality}_embeddings_connector");
        let registers = cpu_tensor_from_hfq(hfq, &format!("{prefix}.learnable_registers"))?;
        let mut blocks = Vec::new();
        loop {
            let block = format!("{prefix}.transformer_1d_blocks.{}", blocks.len());
            if hfq
                .find_tensor_info(&format!("{block}.attn1.q_norm.weight"))
                .is_none()
            {
                break;
            }
            blocks.push((
                Attention::load(hfq, &format!("{block}.attn1"))?,
                FeedForward::load(hfq, &format!("{block}.ff"))?,
            ));
        }
        Ok(Self {
            projection: Linear::load(
                hfq,
                &format!("text_projection/tensors/{modality}_aggregate_embed"),
            )?,
            ones: ones(registers.shape[1]),
            registers,
            blocks,
        })
    }

    /// `features` is `[1, tokens, hidden * states]`; the result always has
    /// [`TEXT_TOKENS`] tokens, learned ones filling in for the missing.
    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        features: &CpuTensor,
        hidden_size: usize,
    ) -> DiffusionResult<GpuTensor> {
        let [count, width] = self.registers.shape[..] else {
            return Err(DiffusionError::InvalidMetadata(
                "LTX registers must be 2-D".into(),
            ));
        };
        let gain = (width as f32 / hidden_size as f32).sqrt();
        let scaled: Vec<f32> = features.data.iter().map(|v| v * gain).collect();
        let scaled = upload(gpu, &scaled, &features.shape)?;
        let projected = self.projection.consume(gpu, cache, scaled)?;
        let mut tokens = download_resident(gpu, &projected)?.data;
        free_resident(gpu, projected)?;
        for token in tokens.len() / width..TEXT_TOKENS {
            let at = token % count * width;
            tokens.extend_from_slice(&self.registers.data[at..at + width]);
        }
        let positions: Vec<f32> = (0..TEXT_TOKENS).map(|i| i as f32 / 4096.0).collect();
        let rope = Rope::upload(gpu, &positions, 1, width)?;
        let mut hidden = upload(gpu, &tokens, &[1, TEXT_TOKENS, width])?;
        for (attention, feed_forward) in &self.blocks {
            let x = rms_norm_resident(gpu, cache, &hidden, &self.ones, EPS)?;
            let update = attention.forward(gpu, cache, &x, &x, Some([&rope, &rope]))?;
            free_resident(gpu, x)?;
            hidden = add(gpu, hidden, update)?;
            let x = rms_norm_resident(gpu, cache, &hidden, &self.ones, EPS)?;
            let update = feed_forward.consume(gpu, cache, x)?;
            hidden = add(gpu, hidden, update)?;
        }
        let output = rms_norm_resident(gpu, cache, &hidden, &self.ones, EPS)?;
        free_resident(gpu, hidden)?;
        free_resident(gpu, rope.0)?;
        Ok(output)
    }
}

#[derive(Debug, Clone)]
struct GemmaLayer {
    norms: [CpuTensor; 4],
    q: Linear,
    k: Linear,
    /// Gemma 4's global layers have none: their values are the raw keys.
    v: Option<Linear>,
    o: Linear,
    q_norm: CpuTensor,
    k_norm: CpuTensor,
    gate: Linear,
    up: Linear,
    down: Linear,
    global: bool,
    head_dim: usize,
    kv_heads: usize,
    /// Gemma 4: values get a weightless RMS norm, and the layer's output is
    /// multiplied by this.
    gemma4: Option<f32>,
}

/// Gemma 3 or Gemma 4 12B's language model, run for its hidden states.
#[derive(Debug, Clone)]
struct Gemma {
    embed: ResidentWeight,
    layers: Vec<GemmaLayer>,
    norm: CpuTensor,
}

impl Gemma {
    // The 12B models' shape; LTX is trained against these encoders.
    const HEADS: usize = 16;
    const KV_HEADS: usize = 8;
    const HEAD_DIM: usize = 256;
    const GLOBAL_EVERY: usize = 6;
    /// Gemma 4's global layers: one key/value head of 512.
    const GLOBAL_HEAD_DIM: usize = 512;

    fn load(hfq: &HfqFile) -> DiffusionResult<Self> {
        let root = "text_encoder/tensors/language_model";
        let gemma4 = hfq
            .find_tensor_info(&format!("{root}.layers.0.layer_scalar"))
            .is_some();
        // Gemma 3 stores its norm weights as an offset from one, Gemma 4 plainly.
        let norm = |name: String| {
            let mut weight = cpu_tensor_from_hfq(hfq, &format!("{root}.{name}.weight"))?;
            if !gemma4 {
                weight.data.iter_mut().for_each(|w| *w += 1.0);
            }
            Ok::<_, DiffusionError>(weight)
        };
        let mut layers = Vec::new();
        loop {
            let index = layers.len();
            let layer = format!("layers.{index}");
            if hfq
                .find_tensor_info(&format!("{root}.{layer}.input_layernorm.weight"))
                .is_none()
            {
                break;
            }
            let linear = |name: &str| Linear::load(hfq, &format!("{root}.{layer}.{name}_proj"));
            let global = (index + 1) % Self::GLOBAL_EVERY == 0;
            let (head_dim, kv_heads) = match (gemma4, global) {
                (true, true) => (Self::GLOBAL_HEAD_DIM, 1),
                _ => (Self::HEAD_DIM, Self::KV_HEADS),
            };
            let mut q_norm = norm(format!("{layer}.self_attn.q_norm"))?;
            if gemma4 {
                // Gemma 4 attends unscaled; the kernel divides by sqrt(head_dim).
                let undo = (head_dim as f32).sqrt();
                q_norm.data.iter_mut().for_each(|w| *w *= undo);
            }
            let has_v = hfq
                .find_tensor_info(&format!("{root}.{layer}.self_attn.v_proj.weight"))
                .is_some();
            layers.push(GemmaLayer {
                norms: [
                    norm(format!("{layer}.input_layernorm"))?,
                    norm(format!("{layer}.post_attention_layernorm"))?,
                    norm(format!("{layer}.pre_feedforward_layernorm"))?,
                    norm(format!("{layer}.post_feedforward_layernorm"))?,
                ],
                q: linear("self_attn.q")?,
                k: linear("self_attn.k")?,
                v: has_v.then(|| linear("self_attn.v")).transpose()?,
                o: linear("self_attn.o")?,
                q_norm,
                k_norm: norm(format!("{layer}.self_attn.k_norm"))?,
                gate: linear("mlp.gate")?,
                up: linear("mlp.up")?,
                down: linear("mlp.down")?,
                global,
                head_dim,
                kv_heads,
                gemma4: if gemma4 {
                    let scalar = cpu_tensor_from_hfq(hfq, &format!("{root}.{layer}.layer_scalar"))?;
                    Some(scalar.data[0])
                } else {
                    None
                },
            });
        }
        Ok(Self {
            embed: ResidentWeight::from_hfq(hfq, &format!("{root}.embed_tokens.weight"))?,
            layers,
            norm: norm("norm".into())?,
        })
    }

    fn hidden_size(&self) -> usize {
        self.norm.data.len()
    }

    /// Angles of `tokens` positions for `heads` heads of `layer`'s shape, which
    /// share them. Global layers: base 1e6, Gemma 3 with positions over 8,
    /// Gemma 4 turning only the first quarter of the pairs ("proportional").
    fn rope(
        gpu: &mut Gpu,
        tokens: usize,
        heads: usize,
        layer: &GemmaLayer,
    ) -> DiffusionResult<Rope> {
        let half = layer.head_dim / 2;
        let (base, divisor, turning) = match (layer.global, layer.gemma4.is_some()) {
            (false, _) => (1e4f64, 1.0, half),
            (true, false) => (1e6, 8.0, half),
            (true, true) => (1e6, 1.0, half / 4),
        };
        let mut table = vec![0.0f32; 2 * tokens * heads * half];
        let (cos, sin) = table.split_at_mut(tokens * heads * half);
        for (i, (cos, sin)) in cos.iter_mut().zip(sin).enumerate() {
            let (position, dim) = (i / (heads * half), i % half);
            let angle = match dim < turning {
                true => position as f64 / divisor * base.powf(-(dim as f64) / half as f64),
                false => 0.0,
            };
            (*sin, *cos) = (angle.sin() as f32, angle.cos() as f32);
        }
        upload(gpu, &table, &[2, tokens, heads * half]).map(Rope)
    }

    /// `[1, tokens, hidden * (layers + 1)]`: each token's embedding and the state after
    /// each layer, each scaled to unit root mean square, states varying fastest.
    ///
    /// The reference pads the prompt on the left to 1024 tokens and masks the padding
    /// out. Positions only enter as differences, so leaving it out changes nothing.
    fn features(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        tokens: &[u32],
        progress: VideoProgress,
    ) -> DiffusionResult<CpuTensor> {
        use rayon::prelude::*;
        let (seq, width, states) = (tokens.len(), self.hidden_size(), self.layers.len() + 1);
        // sqrt(hidden) as the bf16 the reference multiplies with.
        let scale = f32::from_bits(((width as f32).sqrt().to_bits() + 0x8000) & 0xffff_0000);
        let mut embedded = Vec::with_capacity(seq * width);
        for &token in tokens {
            let row = self.embed.read_bf16_row(token as usize)?;
            embedded.extend(row.iter().map(|v| v * scale));
        }
        let mut features = CpuTensor::zeros(&[1, seq, width * states]);
        let mut keep = |state: usize, hidden: &[f32]| {
            features
                .data
                .par_chunks_mut(width * states)
                .zip(hidden.par_chunks(width))
                .for_each(|(out, token)| {
                    let mean = token.iter().map(|v| v * v).sum::<f32>() / width as f32;
                    let inv = (mean + EPS).sqrt().recip();
                    for (i, v) in token.iter().enumerate() {
                        out[i * states + state] = v * inv;
                    }
                });
        };
        keep(0, &embedded);
        // One pair of tables per layer kind (sliding, global).
        let mut ropes = Vec::new();
        for global in [false, true] {
            let Some(layer) = self.layers.iter().find(|l| l.global == global) else {
                continue;
            };
            ropes.push([
                Self::rope(gpu, seq, Self::HEADS, layer)?,
                Self::rope(gpu, seq, layer.kv_heads, layer)?,
            ]);
        }
        let mut hidden = upload(gpu, &embedded, &[1, seq, width])?;
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward(gpu, cache, hidden, &ropes[usize::from(layer.global)])?;
            let state = if index + 1 == self.layers.len() {
                let normed = rms_norm_resident(gpu, cache, &hidden, &self.norm, EPS)?;
                let host = download_resident(gpu, &normed)?;
                free_resident(gpu, normed)?;
                host
            } else {
                download_resident(gpu, &hidden)?
            };
            keep(index + 1, &state.data);
            progress(SAMPLING * index as f32 / self.layers.len() as f32)?;
        }
        free_resident(gpu, hidden)?;
        for rope in ropes.into_iter().flatten() {
            free_resident(gpu, rope.0)?;
        }
        Ok(features)
    }
}

impl GemmaLayer {
    fn forward(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        hidden: GpuTensor,
        [q_rope, k_rope]: &[Rope; 2],
    ) -> DiffusionResult<GpuTensor> {
        const HEADS: usize = Gemma::HEADS;
        let (kv, dim) = (self.kv_heads, self.head_dim);
        let seq = hidden.shape[1];
        let x = rms_norm_resident(gpu, cache, &hidden, &self.norms[0], EPS)?;
        let q = self.q.forward(gpu, cache, &x)?;
        let k = self.k.forward(gpu, cache, &x)?;
        let v = match &self.v {
            Some(v) => v.consume(gpu, cache, x)?,
            None => {
                free_resident(gpu, x)?;
                clone_resident(gpu, &k)?
            }
        };
        let v = match self.gemma4 {
            Some(_) => qk_norm_heads_resident(gpu, cache, v, None, kv, dim, EPS)?,
            None => v,
        };
        let q = qk_norm_heads_resident(gpu, cache, q, Some(&self.q_norm), HEADS, dim, EPS)?;
        let k = qk_norm_heads_resident(gpu, cache, k, Some(&self.k_norm), kv, dim, EPS)?;
        q_rope.apply(gpu, &q, HEADS)?;
        k_rope.apply(gpu, &k, kv)?;
        let wide_k = repeat_kv_heads_resident(gpu, &k, HEADS, kv, dim)?;
        let wide_v = repeat_kv_heads_resident(gpu, &v, HEADS, kv, dim)?;
        free_resident(gpu, k)?;
        free_resident(gpu, v)?;
        let flat = [seq, HEADS * dim];
        let mut attended = qwen3_masked_causal_self_attention_resident(
            gpu,
            &view_resident(&q, 0, &flat),
            &view_resident(&wide_k, 0, &flat),
            &view_resident(&wide_v, 0, &flat),
            HEADS,
            seq,
        )?;
        attended.shape = vec![1, seq, HEADS * dim];
        for tensor in [q, wide_k, wide_v] {
            free_resident(gpu, tensor)?;
        }
        let update = self.o.consume(gpu, cache, attended)?;
        let normed = rms_norm_resident(gpu, cache, &update, &self.norms[1], EPS)?;
        free_resident(gpu, update)?;
        let hidden = add(gpu, hidden, normed)?;

        let x = rms_norm_resident(gpu, cache, &hidden, &self.norms[2], EPS)?;
        let gate = self.gate.forward(gpu, cache, &x)?;
        let up = self.up.consume(gpu, cache, x)?;
        activation_into(gpu, &gate, &gate, "diffusion_gelu_tanh_f32")?;
        let elements = up.shape.iter().product();
        launch(gpu, "diffusion_ltx_multiply", &[&up, &gate], elements, &[])?;
        free_resident(gpu, gate)?;
        let update = self.down.consume(gpu, cache, up)?;
        let normed = rms_norm_resident(gpu, cache, &update, &self.norms[3], EPS)?;
        free_resident(gpu, update)?;
        let hidden = add(gpu, hidden, normed)?;
        match self.gemma4 {
            // hidden * s, as hidden + (s - 1) hidden.
            Some(scalar) => {
                let scaled = scaled_add_resident(gpu, &hidden, &hidden, scalar - 1.0)?;
                free_resident(gpu, hidden)?;
                Ok(scaled)
            }
            None => Ok(hidden),
        }
    }
}

/// A 3x3x3 convolution that repeats the first and last frame beyond the ends.
///
/// Frames are a batch of images here, so it runs as a 2-D one over each frame stacked
/// with its neighbours. Stacking puts a channel's three frames side by side, which is
/// how the file orders the kernel's `[out, in, time, y, x]`.
#[derive(Debug, Clone)]
struct Conv3 {
    weight: LazyWeight,
    bias: CpuTensor,
}

impl Conv3 {
    fn load(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        let mut weight = LazyWeight::from_hfq(hfq, &format!("{prefix}.conv.weight"))?;
        let [out, inputs, 3, 3, 3] = weight.shape[..] else {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{prefix}: expected a 3x3x3 convolution, got {:?}",
                weight.shape
            )));
        };
        weight.shape = vec![out, inputs * 3, 3, 3];
        Ok(Self {
            weight,
            bias: cpu_tensor_from_hfq(hfq, &format!("{prefix}.conv.bias"))?,
        })
    }

    /// Consumes `[frames, channels, height, width]`.
    fn consume(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        input: GpuTensor,
    ) -> DiffusionResult<GpuTensor> {
        let [frames, channels, height, width] = resident_dims4(&input.shape, "LTX conv")?;
        let (stacked, pixels) = (channels * 3, height * width);
        let out_channels = self.weight.shape[0];
        let output = alloc_resident_f32(gpu, &[frames, out_channels, height, width])?;
        // A quarter gigabyte of stacked frames at a time.
        let step = ((1 << 26) / (stacked * pixels)).clamp(1, frames);
        for start in (0..frames).step_by(step) {
            let count = step.min(frames - start);
            let window = alloc_resident_f32(gpu, &[count, stacked, height, width])?;
            launch(
                gpu,
                "diffusion_ltx_stack_frames",
                &[&input, &window],
                count * stacked * pixels,
                &[frames, stacked, pixels, start],
            )?;
            let part = conv2d_nchw_wmma_resident(
                gpu,
                cache,
                &window,
                &self.weight,
                Some(&self.bias),
                [1, 1],
                1,
            )?;
            free_resident(gpu, window)?;
            let elements = count * out_channels * pixels;
            let to = view_resident(&output, start * out_channels * pixels, &[elements]);
            gpu.copy_d2d(&part, &to, elements * 4).map_err(backend)?;
            free_resident(gpu, part)?;
        }
        free_resident(gpu, input)?;
        Ok(output)
    }
}

#[derive(Debug, Clone)]
struct Residual {
    convs: [Conv3; 2],
    ones: CpuTensor,
}

impl Residual {
    fn load(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        let first = Conv3::load(hfq, &format!("{prefix}.conv1"))?;
        Ok(Self {
            ones: ones(first.weight.shape[1] / 3),
            convs: [first, Conv3::load(hfq, &format!("{prefix}.conv2"))?],
        })
    }

    fn consume(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        x: GpuTensor,
    ) -> DiffusionResult<GpuTensor> {
        let active = norm_silu(gpu, cache, &x, &self.ones)?;
        let update = self.convs[0].consume(gpu, cache, active)?;
        let active = norm_silu(gpu, cache, &update, &self.ones)?;
        free_resident(gpu, update)?;
        let update = self.convs[1].consume(gpu, cache, active)?;
        add(gpu, x, update)
    }
}

/// `ltx/config.json`: the checkpoint's transformer, coder and scheduler sections.
fn ltx_config(hfq: &HfqFile) -> DiffusionResult<serde_json::Value> {
    let (_, config) = hfq
        .tensor_data_vec("ltx/config.json")
        .ok_or_else(|| DiffusionError::InvalidMetadata("no ltx/config.json".into()))?;
    serde_json::from_slice(&config).map_err(|e| DiffusionError::InvalidMetadata(e.to_string()))
}

/// LTX-2.5's ancestral Euler step (eta 1) from `x` at `sigma` with the model's
/// clean estimate `denoised`, to `next`; `noise` is a fresh N(0, 1) sample.
fn ancestral_step(x: f32, denoised: f32, sigma: f32, next: f32, noise: Option<f32>) -> f32 {
    if next == 0.0 {
        return denoised;
    }
    let down = next * next / sigma;
    let r = down / sigma;
    let x = r * x + (1.0 - r) * denoised;
    let (a_next, a_down) = (1.0 - next, 1.0 - down);
    let c = (next * next - down * down * a_next * a_next / (a_down * a_down))
        .max(0.0)
        .sqrt();
    a_next / a_down * x + noise.unwrap_or(0.0) * c
}

/// The `[kind, options]` list the checkpoint describes its video coder with.
fn vae_blocks(hfq: &HfqFile, which: &str) -> DiffusionResult<Vec<serde_json::Value>> {
    let config = ltx_config(hfq)?;
    // 2.3 lists `encoder_blocks`; 2.5 nests them as `encoder.blocks`.
    let nested = &config["vae"][which.trim_end_matches("_blocks")]["blocks"];
    config["vae"][which]
        .as_array()
        .or(nested.as_array())
        .cloned()
        .ok_or_else(|| DiffusionError::InvalidMetadata(format!("no LTX {which}")))
}

#[derive(Debug, Clone)]
enum EncoderBlock {
    Residual(Residual),
    /// Folds `stride` frames, rows and columns into channels.
    Downsample(Conv3, [usize; 3]),
}

/// The video encoder, for one picture. Frames only look back, and before the first one
/// is the first one again, so a still needs no time axis: where the encoder folds two
/// frames into one, they are the same frame twice.
#[derive(Debug, Clone)]
struct ImageEncoder {
    input: Conv3,
    blocks: Vec<EncoderBlock>,
    output: Conv3,
    output_ones: CpuTensor,
}

impl ImageEncoder {
    fn load(hfq: &HfqFile) -> DiffusionResult<Self> {
        let root = "vae/tensors/encoder";
        let mut blocks = Vec::new();
        for (index, block) in vae_blocks(hfq, "encoder_blocks")?.iter().enumerate() {
            let prefix = format!("{root}.down_blocks.{index}");
            let stride = match block[0].as_str() {
                Some("res_x") => {
                    for layer in 0..block[1]["num_layers"].as_u64().unwrap_or(0) {
                        let layer = Residual::load(hfq, &format!("{prefix}.res_blocks.{layer}"))?;
                        blocks.push(EncoderBlock::Residual(layer));
                    }
                    continue;
                }
                Some("compress_space_res") => [1, 2, 2],
                Some("compress_time_res") => [2, 1, 1],
                Some("compress_all_res") => [2, 2, 2],
                other => {
                    return Err(DiffusionError::InvalidMetadata(format!(
                        "unsupported LTX encoder block {other:?}"
                    )))
                }
            };
            let conv = Conv3::load(hfq, &format!("{prefix}.conv"))?;
            blocks.push(EncoderBlock::Downsample(conv, stride));
        }
        let output = Conv3::load(hfq, &format!("{root}.conv_out"))?;
        Ok(Self {
            input: Conv3::load(hfq, &format!("{root}.conv_in"))?,
            blocks,
            output_ones: ones(output.weight.shape[1] / 3),
            output,
        })
    }

    /// The tokens of latent frame 0, scaled as the sampler has them.
    fn encode(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        image: &RgbImageBatch,
        decoder: &Decoder,
        request: &VideoRequest,
    ) -> DiffusionResult<Vec<f32>> {
        let pixels = cover(image, request.width, request.height)?;
        let x = fold(&pixels, 4);
        let x = upload(gpu, &x.data, &x.shape)?;
        let mut x = self.input.consume(gpu, cache, x)?;
        for block in &self.blocks {
            x = match block {
                EncoderBlock::Residual(block) => block.consume(gpu, cache, x)?,
                EncoderBlock::Downsample(conv, [time, side, _]) => {
                    let skip = twice(fold(&download_resident(gpu, &x)?, *side), *side, *time);
                    let folded = conv.consume(gpu, cache, x)?;
                    let mut out =
                        twice(fold(&download_resident(gpu, &folded)?, *side), *side, *time);
                    free_resident(gpu, folded)?;
                    let plane = out.shape[2] * out.shape[3];
                    let group = skip.shape[1] / out.shape[1];
                    for (i, value) in out.data.iter_mut().enumerate() {
                        let (channel, at) = (i / plane, i % plane);
                        let sum: f32 = (channel * group..(channel + 1) * group)
                            .map(|from| skip.data[from * plane + at])
                            .sum();
                        *value += sum / group as f32;
                    }
                    upload(gpu, &out.data, &out.shape)?
                }
            };
        }
        let active = norm_silu(gpu, cache, &x, &self.output_ones)?;
        free_resident(gpu, x)?;
        let output = self.output.consume(gpu, cache, active)?;
        let latent = download_resident(gpu, &output)?;
        free_resident(gpu, output)?;
        // The last channel is a variance, which a still's encoding leaves out.
        let cells = latent.shape[2] * latent.shape[3];
        Ok((0..cells * LATENT_CHANNELS)
            .map(|i| {
                let (cell, channel) = (i / LATENT_CHANNELS, i % LATENT_CHANNELS);
                (latent.data[channel * cells + cell] - decoder.mean[channel]) / decoder.std[channel]
            })
            .collect())
    }
}

/// `[1, 3, height, width]` in -1..1: the picture scaled to cover the frame and cropped.
fn cover(image: &RgbImageBatch, width: usize, height: usize) -> DiffusionResult<CpuTensor> {
    if image.batch != 1 || image.width == 0 || image.height == 0 {
        return Err(DiffusionError::InvalidRequest(
            "a video starts from one picture".into(),
        ));
    }
    let scale = (width as f64 / image.width as f64).max(height as f64 / image.height as f64);
    let side = |from: usize, least: usize| ((from as f64 * scale).round() as usize).max(least);
    let scaled = resize_rgb_batch_smooth(
        image,
        side(image.width, width),
        side(image.height, height),
        image::imageops::FilterType::Lanczos3,
    )?;
    let cropped = crop_rgb_batch_center(&scaled, width, height)?;
    let mut pixels = CpuTensor::zeros(&[1, 3, height, width]);
    for (i, value) in cropped.data.iter().enumerate() {
        pixels.data[i % 3 * width * height + i / 3] = f32::from(*value) / 127.5 - 1.0;
    }
    Ok(pixels)
}

/// Folds `side` rows and columns of `[1, c, h, w]` into channels. The 4x4 patches of the
/// picture have columns varying slowest, the later ones rows.
fn fold(input: &CpuTensor, side: usize) -> CpuTensor {
    let [_, channels, height, width] = input.shape[..] else {
        unreachable!("a picture has four dimensions")
    };
    let (h, w) = (height / side, width / side);
    let mut out = CpuTensor::zeros(&[1, channels * side * side, h, w]);
    for (i, value) in input.data.iter().enumerate() {
        let (x, y, c) = (i % width, i / width % height, i / width / height);
        let (slow, fast) = match side {
            4 => (x % side, y % side),
            _ => (y % side, x % side),
        };
        let channel = (c * side + slow) * side + fast;
        out.data[(channel * h + y / side) * w + x / side] = *value;
    }
    out
}

/// The channels `fold` made of each input channel, `times` over.
fn twice(input: CpuTensor, side: usize, times: usize) -> CpuTensor {
    let [_, channels, h, w] = input.shape[..] else {
        unreachable!("folded")
    };
    let group = side * side * h * w;
    CpuTensor {
        shape: vec![1, channels * times, h, w],
        data: input
            .data
            .chunks(group)
            .flat_map(|chunk| chunk.repeat(times))
            .collect(),
    }
}

#[derive(Debug, Clone)]
enum DecoderBlock {
    Residual(Residual),
    /// Unfolds channels into `stride` times the frames, rows and columns.
    Upsample(Conv3, [usize; 3]),
}

#[derive(Debug, Clone)]
struct VideoDecoder {
    input: Conv3,
    blocks: Vec<DecoderBlock>,
    output: Conv3,
    output_ones: CpuTensor,
}

/// LTX-2.3's convolutional decoder or LTX-2.5's attention one; both read latents
/// normalized by the same statistics.
#[derive(Debug, Clone)]
struct Decoder {
    kind: DecoderKind,
    mean: Vec<f32>,
    std: Vec<f32>,
}

#[derive(Debug, Clone)]
enum DecoderKind {
    Conv(VideoDecoder),
    Attention(na_decoder::NaDecoder),
}

impl Decoder {
    fn load(hfq: &HfqFile) -> DiffusionResult<Self> {
        let statistics = |name: &str| {
            cpu_tensor_from_hfq(hfq, &format!("vae/tensors/per_channel_statistics.{name}"))
                .map(|tensor| tensor.data)
        };
        let attention = hfq
            .find_tensor_info("vae/tensors/decoder.diff_blocks.0.norm1.weight")
            .is_some();
        Ok(Self {
            kind: match attention {
                true => DecoderKind::Attention(na_decoder::NaDecoder::load(hfq)?),
                false => DecoderKind::Conv(VideoDecoder::load(hfq)?),
            },
            mean: statistics("mean-of-means")?,
            std: statistics("std-of-means")?,
        })
    }

    /// RGB8 frames from `[1, frames * height * width, channels]` latent tokens.
    fn decode(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        tokens: &CpuTensor,
        size: [usize; 3],
        seed: i64,
        progress: VideoProgress,
    ) -> DiffusionResult<Vec<u8>> {
        match &self.kind {
            DecoderKind::Conv(conv) => conv.decode(gpu, cache, tokens, size, self, progress),
            DecoderKind::Attention(na) => {
                let latent: Vec<f32> = tokens
                    .data
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        v * self.std[i % LATENT_CHANNELS] + self.mean[i % LATENT_CHANNELS]
                    })
                    .collect();
                na.decode(gpu, cache, &latent, size, seed, progress)
            }
        }
    }
}

/// Norm over channels at each pixel, then SiLU; frees its input.
fn norm_silu(
    gpu: &mut Gpu,
    cache: &mut RocmWeightCache,
    input: &GpuTensor,
    ones: &CpuTensor,
) -> DiffusionResult<GpuTensor> {
    rms_norm_nchw_resident(gpu, cache, input, ones, 1e-8, true)
}

impl VideoDecoder {
    fn load(hfq: &HfqFile) -> DiffusionResult<Self> {
        let described = vae_blocks(hfq, "decoder_blocks")?;
        let root = "vae/tensors/decoder";
        let mut blocks = Vec::new();
        // The config lists the decoder from its output end.
        for (index, block) in described.iter().rev().enumerate() {
            let prefix = format!("{root}.up_blocks.{index}");
            let stride = match block[0].as_str() {
                Some("res_x") => {
                    for layer in 0..block[1]["num_layers"].as_u64().unwrap_or(0) {
                        let layer = Residual::load(hfq, &format!("{prefix}.res_blocks.{layer}"))?;
                        blocks.push(DecoderBlock::Residual(layer));
                    }
                    continue;
                }
                Some("compress_space") => [1, 2, 2],
                Some("compress_time") => [2, 1, 1],
                Some("compress_all") => [2, 2, 2],
                other => {
                    return Err(DiffusionError::InvalidMetadata(format!(
                        "unsupported LTX decoder block {other:?}"
                    )))
                }
            };
            let conv = Conv3::load(hfq, &format!("{prefix}.conv"))?;
            blocks.push(DecoderBlock::Upsample(conv, stride));
        }
        let output = Conv3::load(hfq, &format!("{root}.conv_out"))?;
        Ok(Self {
            input: Conv3::load(hfq, &format!("{root}.conv_in"))?,
            blocks,
            output_ones: ones(output.weight.shape[1] / 3),
            output,
        })
    }

    /// RGB8 frames from `[1, frames * height * width, channels]` latent tokens.
    fn decode(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        tokens: &CpuTensor,
        [frames, height, width]: [usize; 3],
        stats: &Decoder,
        progress: VideoProgress,
    ) -> DiffusionResult<Vec<u8>> {
        use rayon::prelude::*;
        let pixels = height * width;
        let mut latent = vec![0.0f32; tokens.data.len()];
        latent.par_iter_mut().enumerate().for_each(|(i, out)| {
            let (pixel, rest) = (i % pixels, i / pixels);
            let (channel, frame) = (rest % LATENT_CHANNELS, rest / LATENT_CHANNELS);
            let value = tokens.data[(frame * pixels + pixel) * LATENT_CHANNELS + channel];
            *out = value * stats.std[channel] + stats.mean[channel];
        });
        let x = upload(gpu, &latent, &[frames, LATENT_CHANNELS, height, width])?;
        let mut x = self.input.consume(gpu, cache, x)?;
        for (index, block) in self.blocks.iter().enumerate() {
            let done = index as f32 / self.blocks.len() as f32;
            report(gpu, progress, DECODING + (1.0 - DECODING) * done)?;
            x = match block {
                DecoderBlock::Residual(block) => block.consume(gpu, cache, x)?,
                DecoderBlock::Upsample(conv, stride) => {
                    let folded = conv.consume(gpu, cache, x)?;
                    let unfolded = unfold(gpu, &folded, *stride)?;
                    free_resident(gpu, folded)?;
                    unfolded
                }
            };
        }
        let active = norm_silu(gpu, cache, &x, &self.output_ones)?;
        free_resident(gpu, x)?;
        let patches = self.output.consume(gpu, cache, active)?;
        let host = download_resident(gpu, &patches)?;
        free_resident(gpu, patches)?;
        Ok(unpatchify(&host))
    }
}

/// `[t, c * st * sh * sw, h, w]` to `[t * st - (st - 1), c, h * sh, w * sw]`: the first
/// latent frame stands for a single picture, so what it unfolds into ahead goes.
fn unfold(gpu: &mut Gpu, input: &GpuTensor, stride: [usize; 3]) -> DiffusionResult<GpuTensor> {
    let [frames, channels, height, width] = resident_dims4(&input.shape, "LTX unfold")?;
    let [st, sh, sw] = stride;
    let shape = [
        frames * st - (st - 1),
        channels / (st * sh * sw),
        height * sh,
        width * sw,
    ];
    let output = alloc_resident_f32(gpu, &shape)?;
    launch(
        gpu,
        "diffusion_ltx_unfold",
        &[input, &output],
        shape.iter().product(),
        &[shape[1], shape[2], shape[3], st, sh, sw],
    )?;
    Ok(output)
}

/// `[frames, 3 * 4 * 4, h, w]` to RGB8, columns of a patch varying slowest.
fn unpatchify(patches: &CpuTensor) -> Vec<u8> {
    use rayon::prelude::*;
    let [_, channels, h, w] = patches.shape[..] else {
        unreachable!("checked by the decoder")
    };
    let row_bytes = w * 4 * 3;
    let mut rgb = vec![0u8; patches.data.len()];
    rgb.par_chunks_mut(row_bytes * h * 4)
        .zip(patches.data.par_chunks(channels * h * w))
        .for_each(|(frame, patch)| {
            for (i, out) in frame.iter_mut().enumerate() {
                let (y, rest) = (i / row_bytes, i % row_bytes);
                let (x, c) = (rest / 3, rest % 3);
                let channel = c * 16 + (x % 4) * 4 + y % 4;
                let value = patch[(channel * h + y / 4) * w + x / 4];
                *out = ((value + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            }
        });
    rgb
}

/// An LTX-2.3 model file, open for generation.
pub struct LtxRuntime {
    tokenizer: hipfire_model::tokenizer::Tokenizer,
    gemma: Gemma,
    connectors: [Connector; 2],
    transformer: Transformer,
    decoder: Decoder,
    encoder: ImageEncoder,
    audio: audio::AudioDecoder,
    /// LTX-2.5 samples with ancestral Euler: [`ancestral_step`].
    ancestral: bool,
}

impl LtxRuntime {
    pub const PIPELINE_CLASS: &'static str = "LTX2Pipeline";

    pub fn load(path: impl AsRef<Path>) -> DiffusionResult<Self> {
        let hfq = HfqFile::open_index_only(path.as_ref())
            .map_err(|error| DiffusionError::Io(error.to_string()))?;
        let (_, tokenizer) = hfq
            .tensor_data_vec("tokenizer/tokenizer.json")
            .ok_or_else(|| DiffusionError::InvalidMetadata("no tokenizer".into()))?;
        let tokenizer = String::from_utf8(tokenizer)
            .map_err(|e| DiffusionError::InvalidMetadata(e.to_string()))?;
        Ok(Self {
            tokenizer: hipfire_model::tokenizer::Tokenizer::from_hf_json(&tokenizer)
                .map_err(|e| DiffusionError::InvalidMetadata(format!("{e:?}")))?,
            gemma: Gemma::load(&hfq)?,
            connectors: [
                Connector::load(&hfq, "video")?,
                Connector::load(&hfq, "audio")?,
            ],
            transformer: Transformer::load(&hfq)?,
            decoder: Decoder::load(&hfq)?,
            encoder: ImageEncoder::load(&hfq)?,
            audio: audio::AudioDecoder(path.as_ref().to_path_buf()),
            ancestral: ltx_config(&hfq)?["model_version"]
                .as_str()
                .and_then(|v| {
                    let mut parts = v.split('.').map(|p| p.parse::<u32>().ok());
                    Some((parts.next()??, parts.next()??))
                })
                .is_some_and(|version| version >= (2, 5)),
        })
    }

    /// Gemma's start token, then the prompt.
    fn tokens(&self, prompt: &str) -> Vec<u32> {
        const BOS: u32 = 2;
        let mut tokens = self.tokenizer.encode(prompt.trim());
        if tokens.first() != Some(&BOS) {
            tokens.insert(0, BOS);
        }
        tokens.truncate(TEXT_TOKENS);
        tokens
    }

    pub fn generate(
        &self,
        request: &VideoRequest,
        options: DiffusionGenerationRuntimeOptions,
        progress: VideoProgress,
    ) -> DiffusionResult<VideoOutput> {
        request.validate()?;
        let mut context = DiffusionGenerationRuntimeContext::new(options);
        let tokens = self.tokens(&request.prompt);
        let mut text = context.with_rocm_gpu_weighted(|gpu, cache| {
            let features = self.gemma.features(gpu, cache, &tokens, progress)?;
            let hidden = self.gemma.hidden_size();
            let mut contexts = Vec::with_capacity(2);
            for connector in &self.connectors {
                contexts.push(connector.forward(gpu, cache, &features, hidden)?);
            }
            for (name, tensor) in ["ltx_text_video", "ltx_text_audio"].iter().zip(&contexts) {
                if std::env::var_os("HIPFIRE_DIFFUSION_DUMP_DIR").is_some() {
                    dump_debug_tensor(name, &download_resident(gpu, tensor)?);
                }
            }
            Ok(contexts)
        })?;
        for prefix in [
            "text_",
            "transformer/tensors/video_embeddings",
            "transformer/tensors/audio_embeddings",
        ] {
            context.free_weights(prefix)?;
        }

        let size = [
            request.latent_frames(),
            request.height / SPACE_SCALE,
            request.width / SPACE_SCALE,
        ];
        let counts = [size.iter().product(), request.audio_frames()];
        let noise = LatentBatch::seeded_normal(
            1,
            LATENT_CHANNELS,
            counts[0] + counts[1],
            1,
            &[request.seed],
        )
        .data;
        let (video, audio) = noise.split_at(counts[0] * LATENT_CHANNELS);
        let mut latents = [video, audio].map(|data| CpuTensor {
            shape: vec![1, data.len() / LATENT_CHANNELS, LATENT_CHANNELS],
            data: data.to_vec(),
        });
        let given = match &request.image {
            None => 0,
            Some(image) => {
                let first = context.with_rocm_gpu_weighted(|gpu, cache| {
                    self.encoder
                        .encode(gpu, cache, image, &self.decoder, request)
                })?;
                context.free_weights("vae/")?;
                latents[0].data[..first.len()].copy_from_slice(&first);
                first.len() / LATENT_CHANNELS
            }
        };
        dump_debug_tensor("ltx_latent_0_video", &latents[0]);
        dump_debug_tensor("ltx_latent_0_audio", &latents[1]);
        let mut conditions = context.with_rocm_gpu_weighted(|gpu, _| {
            let [frames, height, width] = size;
            let video = video_positions(frames, height, width, request.fps);
            let frame_tokens = height * width;
            let audio = audio_positions(counts[1]);
            let video_time: Vec<f32> = video.iter().step_by(3).copied().collect();
            let mut modality = |ends, text, positions: &[f32], axes, time: &[f32], width| {
                Ok::<_, DiffusionError>(Modality {
                    given: if axes == 3 { given } else { 0 },
                    first_frame: if axes == 3 { frame_tokens } else { 0 },
                    hidden: alloc_resident_f32(gpu, &[1])?,
                    text,
                    rope: Rope::upload(gpu, positions, axes, width)?,
                    cross_rope: Rope::upload(gpu, time, 1, 2048)?,
                    ones: ends,
                })
            };
            let (audio_text, video_text) = (text.pop(), text.pop());
            let (Some(video_text), Some(audio_text)) = (video_text, audio_text) else {
                unreachable!("one context per connector")
            };
            let t = &self.transformer;
            Ok([
                modality(&t.video.ones, video_text, &video, 3, &video_time, 4096)?,
                modality(&t.audio.ones, audio_text, &audio, 1, &audio, 2048)?,
            ])
        })?;
        let steps = SIGMAS.len() - 1;
        for step in 0..steps {
            // Fresh noise for an ancestral step, video's then audio's.
            let fresh = (self.ancestral && SIGMAS[step + 1] > 0.0).then(|| {
                let seed = request.seed.wrapping_add(10_000 + step as i64 * 7919);
                LatentBatch::seeded_normal(1, LATENT_CHANNELS, counts[0] + counts[1], 1, &[seed])
                    .data
            });
            let (sigma, next) = (SIGMAS[step], SIGMAS[step + 1]);
            let velocities = context.with_rocm_gpu_weighted(|gpu, cache| {
                let [video, audio] = &latents;
                let mut within = |part: f32| {
                    let done = (step as f32 + part) / steps as f32;
                    progress(SAMPLING + (DECODING - SAMPLING) * done)
                };
                self.transformer.forward(
                    gpu,
                    cache,
                    [video, audio],
                    &mut conditions,
                    sigma,
                    &mut within,
                )
            })?;
            let mut noise = fresh.as_deref().unwrap_or_default().iter().copied();
            for (latent, velocity, given) in
                [(0, given), (1, 0)].map(|(i, given)| (i, &velocities[i], given * LATENT_CHANNELS))
            {
                let all = latents[latent].data.len();
                let mut noise = noise.by_ref().take(all).skip(given);
                let sampled = latents[latent].data[given..].iter_mut();
                for (x, v) in sampled.zip(&velocity.data[given..]) {
                    *x = match self.ancestral {
                        false => *x + (next - sigma) * v,
                        true => ancestral_step(*x, *x - sigma * v, sigma, next, noise.next()),
                    };
                }
            }
            dump_debug_tensor(&format!("ltx_latent_{}_video", step + 1), &latents[0]);
            dump_debug_tensor(&format!("ltx_latent_{}_audio", step + 1), &latents[1]);
        }
        context.with_rocm_gpu_weighted(|gpu, _| {
            for state in conditions {
                for tensor in [state.hidden, state.text, state.rope.0, state.cross_rope.0] {
                    free_resident(gpu, tensor)?;
                }
            }
            Ok(())
        })?;
        context.free_weights("transformer/")?;
        let (sound, rgb) = context.with_rocm_gpu_weighted(|gpu, cache| {
            let sound = self.audio.decode(gpu, cache, &latents[1], progress)?;
            dump_debug_tensor(
                "ltx_sound",
                &CpuTensor {
                    shape: vec![sound.len() / 2, 2],
                    data: sound.clone(),
                },
            );
            let rgb = self
                .decoder
                .decode(gpu, cache, &latents[0], size, request.seed, progress)?;
            Ok((sound, rgb))
        })?;
        Ok(VideoOutput {
            width: request.width,
            height: request.height,
            fps: request.fps,
            rgb,
            sound,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_and_rope_follow_the_reference() {
        // Latent frame 0 is one picture (0..1), frame 1 the next eight (1..9).
        let video = video_positions(2, 1, 2, 24.0);
        let at = |i: usize| &video[i * 3..i * 3 + 3];
        assert_eq!(at(0), [0.5 / 24.0 / 20.0, 16.0 / 2048.0, 16.0 / 2048.0]);
        assert_eq!(at(1)[2], 48.0 / 2048.0);
        assert!((at(2)[0] - 5.0 / 24.0 / 20.0).abs() < 1e-9);
        assert!((audio_positions(2)[1] - 0.03 / 20.0).abs() < 1e-9);
        // Width 16 over 3 axes: two frequencies each, two unrotated in front.
        let table = rope_table(&[0.5, 1.0, 0.75], 3, 16);
        let (cos, sin) = table.split_at(8);
        assert_eq!((&cos[..3], &sin[..3]), (&[1.0; 3][..], &[0.0; 3][..]));
        assert!((sin[3] - 1.0).abs() < 1e-6, "axis 1 turns a quarter");
        assert!((sin[4] - std::f32::consts::FRAC_PI_4.sin()).abs() < 1e-6);
    }

    #[test]
    fn folding_a_picture_is_the_inverse_of_unpatchify() {
        let rgb: Vec<u8> = (0..8 * 4 * 3).map(|i| i as u8 * 2).collect();
        let image = RgbImageBatch {
            batch: 1,
            width: 8,
            height: 4,
            data: rgb.clone(),
        };
        let patches = fold(&cover(&image, 8, 4).unwrap(), 4);
        assert_eq!(patches.shape, [1, 48, 1, 2]);
        assert_eq!(unpatchify(&patches), rgb);
        assert_eq!(cover(&image, 4, 4).unwrap().shape, [1, 3, 4, 4]);
        // Two frames of one channel's four cells follow each other.
        let x = CpuTensor {
            shape: vec![1, 2, 2, 2],
            data: (0..8).map(|v| v as f32).collect(),
        };
        let folded = twice(fold(&x, 2), 2, 2);
        assert_eq!(folded.data[..8], [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn patches_unfold_with_columns_slowest() {
        let mut patches = CpuTensor::zeros(&[1, 48, 1, 1]);
        patches.data[16 + 4] = 1.0; // green, column 1, row 0
        let rgb = unpatchify(&patches);
        let lit: Vec<usize> = (0..48).filter(|&i| rgb[i] == 255).collect();
        assert_eq!(lit, [3 + 1]);
    }
}
