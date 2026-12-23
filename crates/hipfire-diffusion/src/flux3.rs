// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! FLUX.3 denoiser (`Flux3Transformer2DModel`): text-to-image and edits.
//!
//! Every block is the same parallel block: `LN`, `(1 + scale)`/`shift`, then
//! `x + gate * (attn(h) + ff(h))` with a SwiGLU feed-forward. The text and the
//! image first run through their own mode blocks (each stream attends only to
//! itself), then the single blocks run over the joint `[text | image]`
//! sequence, each half modulated from its own rows.
//!
//! The step-distilled checkpoints are flow maps: every stream's embedding also
//! carries the embedding of the timestep the step jumps to, so the forward needs
//! `sigma_{i+1}` as well as `sigma_i`. The image is modulated from
//! `TE(sigma_i) + TTE(sigma_{i+1})`, the text from `TE(0) + TTE(sigma_{i+1})`.
//! Edits add reference pictures (`image_cond`): their VAE latents get their own
//! embedder, mode blocks and modulation (at sigma 0, like the text), sit on the
//! `l` rope axis at -1, -2, ..., and join the single blocks after the image.

use super::qwen21::bf16_round;
use super::*;

const PREFIX: &str = "transformer/tensors/";
const EPS: f32 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;
/// `(t, h, w, l)` rotary axes.
const ROPE_AXES: [usize; 4] = [32, 32, 32, 32];
/// Image positions are `(0, row, col, 0)` scaled by this (fractional).
const IMAGE_ROPE_SCALE: f32 = 0.5;

struct Block {
    attn: TransformerAttentionStreamProjection,
    linear_in: ResidentWeight,
    linear_out: ResidentWeight,
}

/// The reference-picture stream, present when the artifact kept it.
struct CondStream {
    x_embedder: ResidentWeight,
    early: ResidentWeight,
    single: ResidentWeight,
    blocks: Vec<Block>,
}

pub(crate) struct Flux3Denoiser {
    x_embedder: ResidentWeight,
    cond: Option<CondStream>,
    context_embedder: ResidentWeight,
    time_1: ResidentWeight,
    time_2: ResidentWeight,
    target_1: ResidentWeight,
    target_2: ResidentWeight,
    early_image: ResidentWeight,
    early_txt: ResidentWeight,
    single_image: ResidentWeight,
    single_txt: ResidentWeight,
    norm_out: ResidentWeight,
    proj_out: ResidentWeight,
    txt_blocks: Vec<Block>,
    image_blocks: Vec<Block>,
    single_blocks: Vec<Block>,
    heads: usize,
    head_dim: usize,
    channels: usize,
    text_width: usize,
    mlp: usize,
}

/// One block's `shift`/`scale`/`gate` rows on the device: `[1, width]`, or
/// `[text ; image (; reference)]` rows for the single blocks.
struct Modulation {
    shift: hipfire_rdna::GpuTensor,
    scale: hipfire_rdna::GpuTensor,
    gate: hipfire_rdna::GpuTensor,
}

impl Modulation {
    fn free(self, gpu: &mut hipfire_rdna::Gpu) -> DiffusionResult<()> {
        for t in [self.shift, self.scale, self.gate] {
            free_resident(gpu, t)?;
        }
        Ok(())
    }
}

/// Every modulation of one step (shared by all samples of the batch).
struct StepModulation {
    early_txt: Modulation,
    early_image: Modulation,
    early_cond: Option<Modulation>,
    single: Modulation,
    out_shift: hipfire_rdna::GpuTensor,
    out_scale: hipfire_rdna::GpuTensor,
}

impl StepModulation {
    fn free(self, gpu: &mut hipfire_rdna::Gpu) -> DiffusionResult<()> {
        self.early_txt.free(gpu)?;
        self.early_image.free(gpu)?;
        if let Some(m) = self.early_cond {
            m.free(gpu)?;
        }
        self.single.free(gpu)?;
        free_resident(gpu, self.out_shift)?;
        free_resident(gpu, self.out_scale)
    }
}

/// Interleaved-pair rotary table (`[tokens, head_dim/2]`) for fractional
/// `(t, h, w, l)` positions; the angles are computed in f64 as the reference does.
fn rope_table(positions: &[[f32; 4]]) -> RotaryFrequencies {
    let width: usize = ROPE_AXES.iter().sum::<usize>() / 2;
    let mut cos = Vec::with_capacity(positions.len() * width);
    let mut sin = Vec::with_capacity(positions.len() * width);
    for pos in positions {
        for (axis, &dim) in ROPE_AXES.iter().enumerate() {
            for f in 0..dim / 2 {
                let angle = pos[axis] as f64 / ROPE_THETA.powf((2 * f) as f64 / dim as f64);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let shape = vec![positions.len(), width];
    RotaryFrequencies {
        cos: CpuTensor {
            shape: shape.clone(),
            data: cos,
        },
        sin: CpuTensor { shape, data: sin },
    }
}

/// Text at `(0, 0, 0, i)` (pads included), the image at `(0, 0.5*row, 0.5*col, 0)`.
fn rope_positions(text: usize, h: usize, w: usize) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let text_pos = (0..text).map(|i| [0.0, 0.0, 0.0, i as f32]).collect();
    let image_pos = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                [
                    0.0,
                    y as f32 * IMAGE_ROPE_SCALE,
                    x as f32 * IMAGE_ROPE_SCALE,
                    0.0,
                ]
            })
        })
        .collect();
    (text_pos, image_pos)
}

impl Flux3Denoiser {
    pub(crate) fn is_flux3(hfq: &HfqFile) -> bool {
        hfq.find_tensor_info(&format!(
            "{PREFIX}single_stream_modulations.txt.linear.weight"
        ))
        .is_some()
            && hfq
                .find_tensor_info(&format!("{PREFIX}txt_mode_blocks.0.ff.linear_in.weight"))
                .is_some()
    }

    pub(crate) fn from_hfq(hfq: &HfqFile) -> DiffusionResult<Self> {
        let w = |name: &str| ResidentWeight::from_hfq(hfq, &format!("{PREFIX}{name}.weight"));
        let dims = |name: &str| {
            hfq.find_tensor_info(&format!("{PREFIX}{name}.weight"))
                .map(|info| info.shape.iter().map(|&d| d as usize).collect::<Vec<_>>())
                .ok_or_else(|| DiffusionError::InvalidMetadata(format!("FLUX.3 is missing {name}")))
        };
        let [hidden, channels] = dims("x_embedders.image")?[..] else {
            return Err(DiffusionError::InvalidMetadata(
                "FLUX.3 x_embedders.image is not 2-D".into(),
            ));
        };
        let text_width = dims("context_embedder")?[1];
        let head_dim = dims("txt_mode_blocks.0.attn.norm_q")?[0];
        let heads = hidden / head_dim.max(1);
        let mlp = dims("txt_mode_blocks.0.ff.linear_in")?[0] / 2;
        let blocks = |prefix: &str| -> DiffusionResult<Vec<Block>> {
            let mut out = Vec::new();
            for n in 0.. {
                let b = format!("{PREFIX}{prefix}.{n}");
                let Some(attn) = TransformerAttentionStreamProjection::from_hfq(
                    hfq,
                    "flux3",
                    &format!("{b}.attn.to_q.weight"),
                    &format!("{b}.attn.to_q.bias"),
                    &format!("{b}.attn.to_k.weight"),
                    &format!("{b}.attn.to_k.bias"),
                    &format!("{b}.attn.to_v.weight"),
                    &format!("{b}.attn.to_v.bias"),
                    &format!("{b}.attn.norm_q.weight"),
                    &format!("{b}.attn.norm_k.weight"),
                    &format!("{b}.attn.to_out.0.weight"),
                    &format!("{b}.attn.to_out.0.bias"),
                    false,
                    heads,
                    Some(hidden),
                    Some(hidden),
                    Some(head_dim),
                    false,
                )?
                else {
                    break;
                };
                out.push(Block {
                    attn,
                    linear_in: ResidentWeight::from_hfq(hfq, &format!("{b}.ff.linear_in.weight"))?,
                    linear_out: ResidentWeight::from_hfq(
                        hfq,
                        &format!("{b}.ff.linear_out.weight"),
                    )?,
                });
            }
            if out.is_empty() {
                return Err(DiffusionError::InvalidMetadata(format!(
                    "FLUX.3 transformer has no {prefix}"
                )));
            }
            Ok(out)
        };
        let cond = if hfq
            .find_tensor_info(&format!("{PREFIX}x_embedders.image_cond.weight"))
            .is_some()
        {
            Some(CondStream {
                x_embedder: w("x_embedders.image_cond")?,
                early: w("early_stream_modulations.image_cond.linear")?,
                single: w("single_stream_modulations.image_cond.linear")?,
                blocks: blocks("mode_blocks.image_cond")?,
            })
        } else {
            None
        };
        Ok(Self {
            x_embedder: w("x_embedders.image")?,
            cond,
            context_embedder: w("context_embedder")?,
            time_1: w("timestep_embedder.linear_1")?,
            time_2: w("timestep_embedder.linear_2")?,
            target_1: w("target_timestep_embedder.linear_1")?,
            target_2: w("target_timestep_embedder.linear_2")?,
            early_image: w("early_stream_modulations.image.linear")?,
            early_txt: w("early_stream_modulations.txt.linear")?,
            single_image: w("single_stream_modulations.image.linear")?,
            single_txt: w("single_stream_modulations.txt.linear")?,
            norm_out: w("norm_out.linear")?,
            proj_out: w("proj_out")?,
            txt_blocks: blocks("txt_mode_blocks")?,
            image_blocks: blocks("mode_blocks.image")?,
            single_blocks: blocks("single_transformer_blocks")?,
            heads,
            head_dim,
            channels,
            text_width,
            mlp,
        })
    }

    fn linear(
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        input: &hipfire_rdna::GpuTensor,
        weight: &ResidentWeight,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        linear_resident_weight_resident(gpu, cache, input, weight, None)
    }

    /// `TimestepEmbedding(sinusoid(1000 * sigma))`, `[1, 1, hidden]`. The
    /// pipeline casts `sigma` to bf16 and the model multiplies by 1000 in bf16.
    fn temb(
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        sigma: f32,
        linear_1: &ResidentWeight,
        linear_2: &ResidentWeight,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let t = bf16_round(bf16_round(sigma) * 1000.0);
        let sinusoid = timestep_embedding(&[t], 256, true, 0.0)?;
        let x = upload(gpu, &sinusoid.data, &[1, 1, 256])?;
        let h = Self::linear(gpu, cache, &x, linear_1)?;
        free_resident(gpu, x)?;
        let a = silu_resident(gpu, &h)?;
        free_resident(gpu, h)?;
        let out = Self::linear(gpu, cache, &a, linear_2)?;
        free_resident(gpu, a)?;
        Ok(out)
    }

    /// `silu(TE(sigma) + TTE(target))`.
    fn silu_stream_temb(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        sigma: f32,
        target: f32,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let te = Self::temb(gpu, cache, sigma, &self.time_1, &self.time_2)?;
        let tte = Self::temb(gpu, cache, target, &self.target_1, &self.target_2)?;
        let sum = tensor_add_resident(gpu, &te, &tte)?;
        free_resident(gpu, te)?;
        free_resident(gpu, tte)?;
        let out = silu_resident(gpu, &sum)?;
        free_resident(gpu, sum)?;
        Ok(out)
    }

    /// A modulation head's output on the host, `chunks * hidden` values.
    fn head(
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        silu_temb: &hipfire_rdna::GpuTensor,
        weight: &ResidentWeight,
    ) -> DiffusionResult<Vec<f32>> {
        let m = Self::linear(gpu, cache, silu_temb, weight)?;
        let host = download_resident(gpu, &m)?.data;
        free_resident(gpu, m)?;
        Ok(host)
    }

    fn step_modulation(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        sigma: f32,
        target: f32,
        references: bool,
    ) -> DiffusionResult<StepModulation> {
        let cond = self.cond.as_ref().filter(|_| references);
        let image = self.silu_stream_temb(gpu, cache, sigma, target)?;
        let txt = self.silu_stream_temb(gpu, cache, 0.0, target)?;
        let early_image = Self::head(gpu, cache, &image, &self.early_image)?;
        let early_txt = Self::head(gpu, cache, &txt, &self.early_txt)?;
        let single_image = Self::head(gpu, cache, &image, &self.single_image)?;
        let single_txt = Self::head(gpu, cache, &txt, &self.single_txt)?;
        // References sit at sigma 0, like the text.
        let (early_cond, single_cond) = match cond {
            Some(c) => (
                Some(Self::head(gpu, cache, &txt, &c.early)?),
                Some(Self::head(gpu, cache, &txt, &c.single)?),
            ),
            None => (None, None),
        };
        // diffusers order: [scale; shift].
        let out = Self::head(gpu, cache, &image, &self.norm_out)?;
        free_resident(gpu, image)?;
        free_resident(gpu, txt)?;
        let d = out.len() / 2;
        let chunk = |host: &[f32], i: usize| host[i * d..(i + 1) * d].to_vec();
        // Chunks are `[shift, scale, gate]`.
        let rows = |gpu: &mut hipfire_rdna::Gpu, host: &[f32]| -> DiffusionResult<Modulation> {
            Ok(Modulation {
                shift: upload(gpu, &chunk(host, 0), &[1, d])?,
                scale: upload(gpu, &chunk(host, 1), &[1, d])?,
                gate: upload(gpu, &chunk(host, 2), &[1, d])?,
            })
        };
        let joint = |gpu: &mut hipfire_rdna::Gpu, i: usize| {
            let mut row = chunk(&single_txt, i);
            row.extend_from_slice(&single_image[i * d..(i + 1) * d]);
            if let Some(c) = &single_cond {
                row.extend_from_slice(&c[i * d..(i + 1) * d]);
            }
            upload(gpu, &row, &[row.len() / d, d])
        };
        Ok(StepModulation {
            early_txt: rows(gpu, &early_txt)?,
            early_image: rows(gpu, &early_image)?,
            early_cond: early_cond.map(|m| rows(gpu, &m)).transpose()?,
            single: Modulation {
                shift: joint(gpu, 0)?,
                scale: joint(gpu, 1)?,
                gate: joint(gpu, 2)?,
            },
            out_scale: upload(gpu, &chunk(&out, 0), &[1, d])?,
            out_shift: upload(gpu, &chunk(&out, 1), &[1, d])?,
        })
    }

    /// One parallel block, consuming `x`. `split` = where each further row set
    /// of `m` starts when `x` is the joint sequence (`[text ; image (; refs)]`).
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        block: &Block,
        x: hipfire_rdna::GpuTensor,
        m: &Modulation,
        rope: &RotaryFrequencies,
        split: &[usize],
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let normed = layer_norm_no_affine_resident(gpu, &x, EPS)?;
        let h = modulate_3d_split_resident(gpu, &normed, &m.shift, &m.scale, split)?;
        free_resident(gpu, normed)?;
        let (q, k, v) = block.attn.project_qkv_resident(
            &h,
            self.heads,
            self.head_dim,
            Some(rope),
            gpu,
            cache,
        )?;
        let attention = scaled_dot_product_attention_resident(gpu, &q, &k, &v, self.heads)?;
        for t in [q, k, v] {
            free_resident(gpu, t)?;
        }
        let attn_out = block.attn.project_output_resident(&attention, gpu, cache)?;
        free_resident(gpu, attention)?;
        let ff_in = Self::linear(gpu, cache, &h, &block.linear_in)?;
        free_resident(gpu, h)?;
        // `linear_in` = [gate ; up]; SwiGLU is `silu(gate) * up`.
        let gate = slice_last_dim_3d_resident(gpu, &ff_in, 0, self.mlp)?;
        let up = slice_last_dim_3d_resident(gpu, &ff_in, self.mlp, self.mlp)?;
        free_resident(gpu, ff_in)?;
        let act = swiglu_gate_3d_resident(gpu, &up, &gate)?;
        free_resident(gpu, up)?;
        free_resident(gpu, gate)?;
        let ff_out = Self::linear(gpu, cache, &act, &block.linear_out)?;
        free_resident(gpu, act)?;
        let update = tensor_add_resident(gpu, &attn_out, &ff_out)?;
        free_resident(gpu, attn_out)?;
        free_resident(gpu, ff_out)?;
        let out = gated_residual_3d_split_resident(gpu, &x, &update, &m.gate, split)?;
        free_resident(gpu, x)?;
        free_resident(gpu, update)?;
        Ok(out)
    }

    /// Velocity for one sample: `latent` `[1, C, h, w]`, `text` `[1, L, D]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_one(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        latent: &[f32],
        h: usize,
        w: usize,
        text: &CpuTensor,
        references: &[(&[f32], usize, usize)],
        m: &StepModulation,
    ) -> DiffusionResult<Vec<f32>> {
        let text_len = text.shape[1];
        let image_len = h * w;
        let (text_pos, image_pos) = rope_positions(text_len, h, w);
        let text_rope = rope_table(&text_pos);
        let image_rope = rope_table(&image_pos);

        let raw = upload(gpu, &text.data, &text.shape)?;
        let mut txt = Self::linear(gpu, cache, &raw, &self.context_embedder)?;
        free_resident(gpu, raw)?;
        let nchw = upload(gpu, latent, &[1, self.channels, h, w])?;
        let tokens = nchw_to_bsc_resident(gpu, &nchw)?;
        free_resident(gpu, nchw)?;
        let mut img = Self::linear(gpu, cache, &tokens, &self.x_embedder)?;
        free_resident(gpu, tokens)?;

        for block in &self.txt_blocks {
            txt = self.block(gpu, cache, block, txt, &m.early_txt, &text_rope, &[])?;
        }
        for block in &self.image_blocks {
            img = self.block(gpu, cache, block, img, &m.early_image, &image_rope, &[])?;
        }
        let mut x = concat_sequence_3d_resident(gpu, &txt, &img)?;
        free_resident(gpu, txt)?;
        free_resident(gpu, img)?;
        let mut split = vec![text_len];
        let mut joint_pos = [text_pos, image_pos].concat();
        if let (Some(cond), Some(early), false) = (&self.cond, &m.early_cond, references.is_empty())
        {
            // Each reference on its own `l`: -1, -2, ...
            let mut cond_pos = Vec::new();
            let mut tokens: Option<hipfire_rdna::GpuTensor> = None;
            for (index, &(latent, rh, rw)) in references.iter().enumerate() {
                let l = -(1.0 + index as f32);
                cond_pos.extend((0..rh).flat_map(|y| {
                    (0..rw).map(move |x| {
                        [
                            0.0,
                            y as f32 * IMAGE_ROPE_SCALE,
                            x as f32 * IMAGE_ROPE_SCALE,
                            l,
                        ]
                    })
                }));
                let nchw = upload(gpu, latent, &[1, self.channels, rh, rw])?;
                let t = nchw_to_bsc_resident(gpu, &nchw)?;
                free_resident(gpu, nchw)?;
                tokens = Some(match tokens {
                    None => t,
                    Some(prev) => {
                        let joined = concat_sequence_3d_resident(gpu, &prev, &t)?;
                        free_resident(gpu, prev)?;
                        free_resident(gpu, t)?;
                        joined
                    }
                });
            }
            let tokens = tokens.expect("references is not empty");
            let mut refs = Self::linear(gpu, cache, &tokens, &cond.x_embedder)?;
            free_resident(gpu, tokens)?;
            let cond_rope = rope_table(&cond_pos);
            for block in &cond.blocks {
                refs = self.block(gpu, cache, block, refs, early, &cond_rope, &[])?;
            }
            let joined = concat_sequence_3d_resident(gpu, &x, &refs)?;
            free_resident(gpu, x)?;
            free_resident(gpu, refs)?;
            x = joined;
            split.push(text_len + image_len);
            joint_pos.extend(cond_pos);
        }
        let joint_rope = rope_table(&joint_pos);
        for block in &self.single_blocks {
            x = self.block(gpu, cache, block, x, &m.single, &joint_rope, &split)?;
        }
        let img = slice_sequence_3d_resident(gpu, &x, text_len, image_len)?;
        free_resident(gpu, x)?;
        let normed = layer_norm_no_affine_resident(gpu, &img, EPS)?;
        free_resident(gpu, img)?;
        let y = modulate_3d_resident(gpu, &normed, &m.out_shift, &m.out_scale)?;
        free_resident(gpu, normed)?;
        let out = Self::linear(gpu, cache, &y, &self.proj_out)?;
        free_resident(gpu, y)?;
        let nchw = bsc_to_nchw_resident(gpu, &out, 1, self.channels, h, w)?;
        free_resident(gpu, out)?;
        let host = download_resident(gpu, &nchw)?;
        free_resident(gpu, nchw)?;
        Ok(host.data)
    }

    /// `attention_mask` marks each sample's own text window (its prompt padded
    /// to a multiple of 80); anything past it is batch padding and is dropped.
    /// Within the window the DiT attends to every token, pads included.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_runtime_context(
        &self,
        sample: &CpuTensor,
        sigma: f32,
        target: f32,
        encoder_states: &CpuTensor,
        attention_mask: Option<&CpuTensor>,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        let [batch, channels, h, w] = shape4(sample)?;
        let [text_batch, text_len, text_width] = shape3(encoder_states)?;
        if channels != self.channels || text_batch != batch || text_width != self.text_width {
            return Err(DiffusionError::InvalidMetadata(format!(
                "FLUX.3 got latents {:?}, text {:?}",
                sample.shape, encoder_states.shape
            )));
        }
        if runtime_context.rocm_device_id().is_none() {
            return Err(DiffusionError::BackendUnavailable(
                "FLUX.3 runs on the GPU path only".into(),
            ));
        }
        let plane = channels * h * w;
        let mut out = CpuTensor::zeros(&sample.shape);
        let references = std::mem::take(&mut runtime_context.reference);
        if !references.is_empty() && self.cond.is_none() {
            return Err(DiffusionError::InvalidRequest(
                "this FLUX.3 artifact has no reference-picture stream; re-import it to edit".into(),
            ));
        }
        if let Some(r) = references.iter().find(|r| r.channels != channels) {
            return Err(DiffusionError::InvalidMetadata(format!(
                "FLUX.3 reference latents have {} channels, not {channels}",
                r.channels
            )));
        }
        let result = runtime_context.with_rocm_gpu_weighted(|gpu, cache| {
            gpu.bind_thread()
                .map_err(|e| DiffusionError::BackendUnavailable(e.to_string()))?;
            let m = self.step_modulation(gpu, cache, sigma, target, !references.is_empty())?;
            for b in 0..batch {
                let valid = attention_mask
                    .map(|mask| {
                        mask.data[b * text_len..(b + 1) * text_len]
                            .iter()
                            .filter(|&&v| v > 0.5)
                            .count()
                    })
                    .unwrap_or(text_len)
                    .max(1);
                let start = b * text_len * text_width;
                let text = CpuTensor {
                    shape: vec![1, valid, text_width],
                    data: encoder_states.data[start..start + valid * text_width].to_vec(),
                };
                let refs: Vec<(&[f32], usize, usize)> = references
                    .iter()
                    .map(|r| {
                        let plane = r.channels * r.height * r.width;
                        let i = b % r.batch.max(1);
                        (&r.data[i * plane..(i + 1) * plane], r.height, r.width)
                    })
                    .collect();
                let velocity = self.forward_one(
                    gpu,
                    cache,
                    &sample.data[b * plane..(b + 1) * plane],
                    h,
                    w,
                    &text,
                    &refs,
                    &m,
                )?;
                out.data[b * plane..(b + 1) * plane].copy_from_slice(&velocity);
            }
            m.free(gpu)
        });
        runtime_context.reference = references;
        result?;
        Ok(out)
    }
}

fn upload(
    gpu: &mut hipfire_rdna::Gpu,
    data: &[f32],
    shape: &[usize],
) -> DiffusionResult<hipfire_rdna::GpuTensor> {
    gpu.upload_f32(data, shape)
        .map_err(|e| DiffusionError::BackendUnavailable(e.to_string()))
}

/// `(sigma_i, sigma_{i+1})` of the schedule step whose model timestep
/// (`sigma * 1000`) is `timestep`.
fn step_sigmas(schedule: &DiffusionSchedule, timestep: f32) -> (f32, f32) {
    let index = schedule
        .timesteps
        .iter()
        .enumerate()
        .min_by(|a, b| (a.1 - timestep).abs().total_cmp(&(b.1 - timestep).abs()))
        .map_or(0, |(i, _)| i);
    let sigma = |i: usize| schedule.sigmas.get(i).copied().unwrap_or(0.0);
    (sigma(index), sigma(index + 1))
}

impl DiffusionNoiseBackend for Flux3Denoiser {
    fn model_input_channels(&self) -> usize {
        self.channels
    }

    fn denoise_latents_with_runtime_context(
        &self,
        latents: LatentBatch,
        schedule: &DiffusionSchedule,
        _cfg_scale: f32,
        positive_embeddings: &CpuTensor,
        negative_embeddings: &CpuTensor,
        positive_attention_mask: Option<&CpuTensor>,
        negative_attention_mask: Option<&CpuTensor>,
        positive_sdxl_conditioning: Option<&SdxlDenoiseConditioning<'_>>,
        negative_sdxl_conditioning: Option<&SdxlDenoiseConditioning<'_>>,
        inpaint_conditioning: Option<&InpaintDenoiseConditioning>,
        masked_reference: Option<&MaskedDenoiseReference<'_>>,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
        progress: Option<&mut dyn FnMut(DiffusionProgress) -> DiffusionResult<()>>,
    ) -> DiffusionResult<DenoiseLatentsOutput> {
        if positive_sdxl_conditioning.is_some()
            || negative_sdxl_conditioning.is_some()
            || inpaint_conditioning.is_some()
            || masked_reference.is_some()
        {
            return Err(DiffusionError::InvalidRequest(
                "FLUX.3 supports text-to-image only".to_string(),
            ));
        }
        // The shared Euler loop hands the closure only the step's timestep; the
        // flow map also needs the next sigma, recovered from the schedule (the
        // timesteps are distinct, so the nearest one names the step). Reusing
        // the loop keeps progress, pause and tracing. Distilled: no CFG, so the
        // scale is forced to 1 (one forward per step, negative unused).
        denoise_latents_with_cfg_progress_and_runtime_context(
            latents,
            schedule,
            1.0,
            None,
            positive_embeddings,
            negative_embeddings,
            |sample, timesteps, encoder_states, attention_mask, _sdxl, runtime_context| {
                let (sigma, target) =
                    step_sigmas(schedule, timesteps.first().copied().unwrap_or(0.0));
                self.forward_with_runtime_context(
                    sample,
                    sigma,
                    target,
                    encoder_states,
                    attention_mask,
                    runtime_context,
                )
            },
            positive_attention_mask,
            negative_attention_mask,
            None,
            None,
            None,
            None,
            runtime_context,
            progress,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_is_the_constant_shift_then_zero() {
        let schedule = DiffusionSchedule::flux3(4, 6.93).unwrap();
        let expected = |s: f32| 6.93 * s / (1.0 + 5.93 * s);
        assert_eq!(schedule.sigmas.len(), 5);
        assert_eq!(schedule.sigmas[0], 1.0);
        for (i, s) in [1.0, 0.75, 0.5, 0.25].into_iter().enumerate() {
            assert!((schedule.sigmas[i] - expected(s)).abs() < 1e-6);
            assert!((schedule.timesteps[i] - expected(s) * 1000.0).abs() < 1e-3);
        }
        assert_eq!(schedule.sigmas[4], 0.0);
        // Each step finds its own sigma and the next one.
        let (sigma, target) = step_sigmas(&schedule, schedule.timesteps[3]);
        assert_eq!((sigma, target), (schedule.sigmas[3], 0.0));
        let (sigma, target) = step_sigmas(&schedule, schedule.timesteps[1]);
        assert_eq!((sigma, target), (schedule.sigmas[1], schedule.sigmas[2]));
    }

    #[test]
    fn rope_puts_text_on_the_last_axis_and_halves_image_positions() {
        let (text, image) = rope_positions(3, 2, 3);
        let text = rope_table(&text);
        let image = rope_table(&image);
        assert_eq!(text.cos.shape, [3, 64]);
        assert_eq!(image.cos.shape, [6, 64]);
        // Text token 2: the first three axes are at 0, the last at 2.
        assert_eq!(text.cos.data[2 * 64], 1.0);
        assert!((text.cos.data[2 * 64 + 48] - 2.0f32.cos()).abs() < 1e-6);
        assert!((text.sin.data[2 * 64 + 48] - 2.0f32.sin()).abs() < 1e-6);
        // Second frequency of the last axis: 2 / 10000^(2/32).
        let angle = 2.0f64 / 10_000f64.powf(2.0 / 32.0);
        assert!((text.cos.data[2 * 64 + 49] - angle.cos() as f32).abs() < 1e-6);
        // Image token (row 1, col 2) = index 5: h at 0.5, w at 1.0.
        assert!((image.sin.data[5 * 64 + 16] - 0.5f32.sin()).abs() < 1e-6);
        assert!((image.sin.data[5 * 64 + 32] - 1.0f32.sin()).abs() < 1e-6);
        assert_eq!(image.sin.data[5 * 64], 0.0);
        assert_eq!(image.sin.data[5 * 64 + 48], 0.0);
    }

    #[test]
    fn bf16_timestep_rounding() {
        assert_eq!(bf16_round(bf16_round(1.0) * 1000.0), 1000.0);
        // 0.3 -> bf16 0.30078125 -> *1000 = 300.78125 -> bf16 300.0 (step 2).
        assert_eq!(bf16_round(bf16_round(0.3) * 1000.0), 300.0);
    }
}
