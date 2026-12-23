// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen-Image-2.1 denoiser (`QwenImage21Transformer2DModel`), text-to-image.
//!
//! A single-stream transformer over `[text | target image]`, with:
//! - one modulation vector shared by every block, chunks
//!   `[scale1, gate1, scale2, gate2]`, and tanh gates (no shift);
//! - `causal_condition`: text tokens are modulated from `t = 0`;
//! - block-causal attention: text attends causally to text, image tokens to
//!   everything.
//!
//! Text never attends to the image, so each step runs the text through the
//! blocks first (causal, `t = 0`), keeping every layer's K/V, then the image
//! attends over `[text K/V ; image K/V]`. That is the reference's KV-cache
//! split, done per step.
// ponytail: the text pass is recomputed every step (~L/N of a step, a few %
// at 1024px); cache it across steps if it shows up in a profile.

use super::*;

const PREFIX: &str = "transformer/tensors/";
const EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 10_000.0;
const ROPE_AXES: [usize; 3] = [16, 56, 56];

struct Block {
    attn: TransformerAttentionStreamProjection,
    up: ResidentWeight,
    gate: ResidentWeight,
    down: ResidentWeight,
}

pub(crate) struct Qwen21Denoiser {
    img_in: ResidentWeight,
    /// `txt_in.text_norm`, stored as `scale - 1`; loaded as the scale.
    text_norm: CpuTensor,
    text_in: ResidentWeight,
    text_out: ResidentWeight,
    time_1: ResidentWeight,
    time_2: ResidentWeight,
    modulation: ResidentWeight,
    norm_out: ResidentWeight,
    proj_out: ResidentWeight,
    blocks: Vec<Block>,
    heads: usize,
    head_dim: usize,
    channels: usize,
}

/// The four per-token modulation rows of one timestep, on the device.
struct Modulation {
    scale1: hipfire_rdna::GpuTensor,
    gate1: hipfire_rdna::GpuTensor,
    scale2: hipfire_rdna::GpuTensor,
    gate2: hipfire_rdna::GpuTensor,
    zero: hipfire_rdna::GpuTensor,
}

impl Modulation {
    fn free(self, gpu: &mut hipfire_rdna::Gpu) -> DiffusionResult<()> {
        for t in [self.scale1, self.gate1, self.scale2, self.gate2, self.zero] {
            free_resident(gpu, t)?;
        }
        Ok(())
    }
}

/// Round to bf16 (nearest even), as the reference pipeline casts timesteps.
pub(crate) fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Rotary tables for `text` tokens then an `h x w` target image: text at
/// `[i, i, i]`, the image at frame `text` on a grid centred on zero.
/// One run of the prefix: text tokens, or a condition picture's latent grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    Text(usize),
    Picture(usize, usize),
}

impl Piece {
    fn len(self) -> usize {
        match self {
            Piece::Text(n) => n,
            Piece::Picture(h, w) => h * w,
        }
    }
}

/// The prefix layout for a conditioning of `text` tokens whose picture slots
/// sit at `slots` (`(start, rows, cols)`, one slot per 2x2 latent tokens).
fn prefix_layout(text: usize, slots: &[(usize, usize, usize)]) -> Vec<Piece> {
    let mut pieces = Vec::with_capacity(2 * slots.len() + 1);
    let mut at = 0;
    for &(start, rows, cols) in slots {
        pieces.push(Piece::Text(start - at));
        pieces.push(Piece::Picture(2 * rows, 2 * cols));
        at = start + rows * cols;
    }
    pieces.push(Piece::Text(text - at));
    pieces.retain(|piece| piece.len() > 0);
    pieces
}

/// RoPE for the prefix and the target (`QwenImage21Rope`): text advances one
/// position per token on every axis; a picture freezes the frame axis where
/// the text left it, lays its tokens on a grid centred on zero, and moves the
/// position on by its longer side. The target comes after the whole prefix.
fn rope_tables(
    layout: &[Piece],
    h: usize,
    w: usize,
    head_dim: usize,
) -> (RotaryFrequencies, RotaryFrequencies) {
    let width = head_dim / 2;
    let table = |positions: &[[isize; 3]]| {
        let mut cos = vec![0.0; positions.len() * width];
        let mut sin = vec![0.0; positions.len() * width];
        for (token, pos) in positions.iter().enumerate() {
            write_qwen_rope_token(
                &mut cos, &mut sin, token, width, &ROPE_AXES, ROPE_THETA, pos,
            );
        }
        let shape = vec![positions.len(), width];
        RotaryFrequencies {
            cos: CpuTensor {
                shape: shape.clone(),
                data: cos,
            },
            sin: CpuTensor { shape, data: sin },
        }
    };
    let grid = |frame: isize, h: usize, w: usize| {
        let (h0, w0) = ((h - h / 2) as isize, (w - w / 2) as isize);
        (0..h as isize).flat_map(move |y| (0..w as isize).map(move |x| [frame, y - h0, x - w0]))
    };
    let mut prefix = Vec::new();
    let mut position = 0isize;
    for &piece in layout {
        match piece {
            Piece::Text(n) => {
                prefix.extend((position..position + n as isize).map(|i| [i, i, i]));
                position += n as isize;
            }
            Piece::Picture(h, w) => {
                prefix.extend(grid(position, h, w));
                position += h.max(w) as isize;
            }
        }
    }
    let target: Vec<[isize; 3]> = grid(position, h, w).collect();
    (table(&prefix), table(&target))
}

/// Rows `[start, start + rows)` of a `[1, seq, width]` f32 tensor, no copy.
fn rows_view(
    tensor: &hipfire_rdna::GpuTensor,
    start: usize,
    rows: usize,
) -> hipfire_rdna::GpuTensor {
    let width = tensor.shape[2];
    let f = std::mem::size_of::<f32>();
    let base = unsafe { (tensor.buf.as_ptr() as *mut u8).add(start * width * f) };
    hipfire_rdna::GpuTensor {
        buf: unsafe { hip_bridge::DeviceBuffer::from_raw(base.cast(), rows * width * f) },
        shape: vec![1, rows, width],
        dtype: hipfire_rdna::DType::F32,
    }
}

impl Qwen21Denoiser {
    pub(crate) fn is_qwen21(hfq: &HfqFile) -> bool {
        hfq.find_tensor_info(&format!("{PREFIX}modulation.1.weight"))
            .is_some()
            && hfq
                .find_tensor_info(&format!(
                    "{PREFIX}transformer_blocks.0.img_mlp.gate_layer.weight"
                ))
                .is_some()
    }

    pub(crate) fn from_hfq(hfq: &HfqFile) -> DiffusionResult<Self> {
        let w = |name: &str| ResidentWeight::from_hfq(hfq, &format!("{PREFIX}{name}.weight"));
        let dims = |name: &str| {
            hfq.find_tensor_info(&format!("{PREFIX}{name}.weight"))
                .map(|info| info.shape.iter().map(|&d| d as usize).collect::<Vec<_>>())
                .ok_or_else(|| {
                    DiffusionError::InvalidMetadata(format!("Qwen-Image-2.1 is missing {name}"))
                })
        };
        let hidden = dims("img_in")?[0];
        let channels = dims("img_in")?[1];
        let head_dim = dims("transformer_blocks.0.attn.norm_q")?[0];
        let heads = hidden / head_dim.max(1);
        let mut blocks = Vec::new();
        for n in 0.. {
            let b = format!("{PREFIX}transformer_blocks.{n}");
            let Some(attn) = TransformerAttentionStreamProjection::from_hfq(
                hfq,
                "qwen21",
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
            let mlp =
                |name: &str| ResidentWeight::from_hfq(hfq, &format!("{b}.img_mlp.{name}.weight"));
            blocks.push(Block {
                attn,
                up: mlp("proj")?,
                gate: mlp("gate_layer")?,
                down: mlp("out")?,
            });
        }
        if blocks.is_empty() {
            return Err(DiffusionError::InvalidMetadata(
                "Qwen-Image-2.1 transformer has no blocks".into(),
            ));
        }
        let mut text_norm = cpu_tensor_from_hfq(hfq, &format!("{PREFIX}txt_in.text_norm.weight"))?;
        text_norm.data.iter_mut().for_each(|v| *v += 1.0);
        Ok(Self {
            img_in: w("img_in")?,
            text_norm,
            text_in: w("txt_in.in_layer")?,
            text_out: w("txt_in.out_layer")?,
            time_1: w("time_text_embed.timestep_embedder.linear_1")?,
            time_2: w("time_text_embed.timestep_embedder.linear_2")?,
            modulation: w("modulation.1")?,
            norm_out: w("norm_out.linear")?,
            proj_out: w("proj_out")?,
            blocks,
            heads,
            head_dim,
            channels,
        })
    }

    fn linear(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        input: &hipfire_rdna::GpuTensor,
        weight: &ResidentWeight,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        linear_resident_weight_resident(gpu, cache, input, weight, None)
    }

    /// `silu(temb)` for a model timestep (`sigma * 1000`), `[1, 1, hidden]`.
    fn silu_temb(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        timestep: f32,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        // The pipeline casts t/1000 to bf16, the model then t to bf16 again.
        let t = bf16_round(bf16_round(timestep) / 1000.0) * 1000.0;
        let sinusoid = timestep_embedding(&[t], 256, true, 0.0)?;
        let x = upload(gpu, &sinusoid.data, &[1, 1, 256])?;
        let h = self.linear(gpu, cache, &x, &self.time_1)?;
        free_resident(gpu, x)?;
        let a = silu_resident(gpu, &h)?;
        free_resident(gpu, h)?;
        let temb = self.linear(gpu, cache, &a, &self.time_2)?;
        free_resident(gpu, a)?;
        let out = silu_resident(gpu, &temb)?;
        free_resident(gpu, temb)?;
        Ok(out)
    }

    fn modulation(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        silu_temb: &hipfire_rdna::GpuTensor,
    ) -> DiffusionResult<Modulation> {
        let m = self.linear(gpu, cache, silu_temb, &self.modulation)?;
        let mut host = download_resident(gpu, &m)?.data;
        free_resident(gpu, m)?;
        let d = host.len() / 4;
        for chunk in [1, 3] {
            host[chunk * d..(chunk + 1) * d]
                .iter_mut()
                .for_each(|g| *g = g.tanh());
        }
        let row =
            |gpu: &mut hipfire_rdna::Gpu, i: usize| upload(gpu, &host[i * d..(i + 1) * d], &[1, d]);
        Ok(Modulation {
            scale1: row(gpu, 0)?,
            gate1: row(gpu, 1)?,
            scale2: row(gpu, 2)?,
            gate2: row(gpu, 3)?,
            zero: upload(gpu, &vec![0.0; d], &[1, d])?,
        })
    }

    /// `LayerNorm(x) * (1 + scale)`.
    fn norm_scale(
        gpu: &mut hipfire_rdna::Gpu,
        x: &hipfire_rdna::GpuTensor,
        zero: &hipfire_rdna::GpuTensor,
        scale: &hipfire_rdna::GpuTensor,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let normed = layer_norm_no_affine_resident(gpu, x, EPS)?;
        let out = modulate_3d_resident(gpu, &normed, zero, scale)?;
        free_resident(gpu, normed)?;
        Ok(out)
    }

    /// `x + gate * update`, consuming both.
    fn gated_add(
        gpu: &mut hipfire_rdna::Gpu,
        x: hipfire_rdna::GpuTensor,
        update: hipfire_rdna::GpuTensor,
        gate: &hipfire_rdna::GpuTensor,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let out = gated_residual_3d_resident(gpu, &x, &update, gate)?;
        free_resident(gpu, x)?;
        free_resident(gpu, update)?;
        Ok(out)
    }

    /// One block. `text_kv` `None` is the text pass (causal self-attention; the
    /// K/V are returned); `Some` is the image pass over `[text ; image]`.
    /// `attend_and_mlp` false only projects K/V (the text's last block).
    #[allow(clippy::too_many_arguments)]
    fn block(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        block: &Block,
        x: hipfire_rdna::GpuTensor,
        m: &Modulation,
        rope: &RotaryFrequencies,
        text_kv: Option<&(hipfire_rdna::GpuTensor, hipfire_rdna::GpuTensor)>,
        layout: &[Piece],
        attend_and_mlp: bool,
    ) -> DiffusionResult<(
        hipfire_rdna::GpuTensor,
        Option<(hipfire_rdna::GpuTensor, hipfire_rdna::GpuTensor)>,
    )> {
        let h1 = Self::norm_scale(gpu, &x, &m.zero, &m.scale1)?;
        let (q, k, v) = block.attn.project_qkv_resident(
            &h1,
            self.heads,
            self.head_dim,
            Some(rope),
            gpu,
            cache,
        )?;
        free_resident(gpu, h1)?;
        if !attend_and_mlp {
            free_resident(gpu, q)?;
            return Ok((x, Some((k, v))));
        }
        let (attention, kept) = match text_kv {
            None => {
                // Block-causal: each run attends over everything before it,
                // text causally within itself, a picture both ways.
                if !has_wmma_attention(gpu, self.head_dim) {
                    // ponytail: WMMA-only; a flash fallback needs a causal flag there.
                    return Err(DiffusionError::BackendUnavailable(
                        "Qwen-Image-2.1 needs the WMMA attention kernel (RDNA3 or newer)".into(),
                    ));
                }
                let out = alloc_resident_f32(gpu, &q.shape.clone())?;
                let mut at = 0;
                for &piece in layout {
                    let (n, end) = (piece.len(), at + piece.len());
                    attention_wmma_resident(
                        gpu,
                        &rows_view(&q, at, n),
                        &rows_view(&k, 0, end),
                        &rows_view(&v, 0, end),
                        &rows_view(&out, at, n),
                        self.heads,
                        matches!(piece, Piece::Text(_)),
                    )?;
                    at = end;
                }
                free_resident(gpu, q)?;
                (out, Some((k, v)))
            }
            Some((text_k, text_v)) => {
                let joint_k = concat_sequence_3d_resident(gpu, text_k, &k)?;
                let joint_v = concat_sequence_3d_resident(gpu, text_v, &v)?;
                for t in [k, v] {
                    free_resident(gpu, t)?;
                }
                let out =
                    scaled_dot_product_attention_resident(gpu, &q, &joint_k, &joint_v, self.heads)?;
                for t in [q, joint_k, joint_v] {
                    free_resident(gpu, t)?;
                }
                (out, None)
            }
        };
        let projected = block.attn.project_output_resident(&attention, gpu, cache)?;
        free_resident(gpu, attention)?;
        let x = Self::gated_add(gpu, x, projected, &m.gate1)?;
        let h2 = Self::norm_scale(gpu, &x, &m.zero, &m.scale2)?;
        let up = self.linear(gpu, cache, &h2, &block.up)?;
        let gate = self.linear(gpu, cache, &h2, &block.gate)?;
        free_resident(gpu, h2)?;
        let act = swiglu_gate_3d_resident(gpu, &up, &gate)?;
        free_resident(gpu, up)?;
        free_resident(gpu, gate)?;
        let down = self.linear(gpu, cache, &act, &block.down)?;
        free_resident(gpu, act)?;
        let x = Self::gated_add(gpu, x, down, &m.gate2)?;
        Ok((x, kept))
    }

    /// `txt_in`: zero-centred RMSNorm, linear, tanh-GELU, linear.
    fn project_text(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        text: &CpuTensor,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let x = upload(gpu, &text.data, &text.shape)?;
        let normed = rms_norm_resident(gpu, cache, &x, &self.text_norm, EPS)?;
        free_resident(gpu, x)?;
        let h = self.linear(gpu, cache, &normed, &self.text_in)?;
        free_resident(gpu, normed)?;
        let host = gelu_tanh(download_resident(gpu, &h)?);
        free_resident(gpu, h)?;
        let a = upload(gpu, &host.data, &host.shape)?;
        let out = self.linear(gpu, cache, &a, &self.text_out)?;
        free_resident(gpu, a)?;
        Ok(out)
    }

    /// Replace the picture slots of the projected text `[1, L, D]` with the
    /// pictures' latent tokens (`img_in`), giving the prefix `layout` lays out.
    fn splice_pictures(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        text: hipfire_rdna::GpuTensor,
        layout: &[Piece],
        pictures: &[(&[f32], usize, usize)],
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let width = text.shape[2];
        let total: usize = layout.iter().map(|piece| piece.len()).sum();
        let prefix = alloc_resident_f32(gpu, &[1, total, width])?;
        let bytes = |rows: usize| rows * width * std::mem::size_of::<f32>();
        let gpu_err = |e: hip_bridge::HipError| DiffusionError::BackendUnavailable(e.to_string());
        let (mut at, mut text_at) = (0, 0);
        let mut pictures = pictures.iter();
        for &piece in layout {
            match piece {
                Piece::Text(n) => {
                    gpu.copy_d2d(
                        &rows_view(&text, text_at, n),
                        &rows_view(&prefix, at, n),
                        bytes(n),
                    )
                    .map_err(gpu_err)?;
                    text_at += n;
                }
                Piece::Picture(ph, pw) => {
                    let &(latent, lh, lw) = pictures.next().ok_or_else(|| {
                        DiffusionError::InvalidRequest("fewer pictures than slots".into())
                    })?;
                    if (lh, lw) != (ph, pw) {
                        return Err(DiffusionError::InvalidMetadata(format!(
                            "picture latents {lh}x{lw} do not fill its {ph}x{pw} slots"
                        )));
                    }
                    let nchw = upload(gpu, latent, &[1, self.channels, lh, lw])?;
                    let tokens = nchw_to_bsc_resident(gpu, &nchw)?;
                    free_resident(gpu, nchw)?;
                    let projected = self.linear(gpu, cache, &tokens, &self.img_in)?;
                    free_resident(gpu, tokens)?;
                    let n = piece.len();
                    gpu.copy_d2d(&projected, &rows_view(&prefix, at, n), bytes(n))
                        .map_err(gpu_err)?;
                    free_resident(gpu, projected)?;
                    // The slots stood for these tokens, one per 2x2.
                    text_at += n / 4;
                }
            }
            at += piece.len();
        }
        free_resident(gpu, text)?;
        Ok(prefix)
    }

    /// Velocity for one sample: `latent` `[1, C, h, w]`, `text` `[1, L, D]`.
    fn forward_one(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
        latent: &[f32],
        h: usize,
        w: usize,
        timestep: f32,
        text: &CpuTensor,
        pictures: &[(&[f32], usize, usize)],
        slots: &[(usize, usize, usize)],
        prefix_cache: &mut Vec<(u64, Qwen21PrefixKv)>,
    ) -> DiffusionResult<Vec<f32>> {
        let text_len = text.shape[1];
        let layout = prefix_layout(text_len, slots);
        let (text_rope, image_rope) = rope_tables(&layout, h, w, self.head_dim);

        // Prefix pass at t = 0, keeping every layer's K/V: once per
        // conditioning, then reused by every later step.
        let key = prefix_key(text, pictures);
        if !prefix_cache.iter().any(|(k, _)| *k == key) {
            let temb0 = self.silu_temb(gpu, cache, 0.0)?;
            let m0 = self.modulation(gpu, cache, &temb0)?;
            free_resident(gpu, temb0)?;
            let mut x = self.project_text(gpu, cache, text)?;
            if !pictures.is_empty() {
                x = self.splice_pictures(gpu, cache, x, &layout, pictures)?;
            }
            let mut kv = Vec::with_capacity(self.blocks.len());
            for (i, block) in self.blocks.iter().enumerate() {
                let last = i + 1 == self.blocks.len();
                let (next, kept) =
                    self.block(gpu, cache, block, x, &m0, &text_rope, None, &layout, !last)?;
                x = next;
                kv.push(
                    kept.ok_or_else(|| {
                        DiffusionError::InvalidMetadata("prefix K/V missing".into())
                    })?,
                );
            }
            free_resident(gpu, x)?;
            m0.free(gpu)?;
            prefix_cache.push((key, kv));
        }
        let kv = &prefix_cache
            .iter()
            .find(|(k, _)| *k == key)
            .expect("prefix K/V cached above")
            .1;

        // Image pass at the sample's timestep.
        let temb = self.silu_temb(gpu, cache, timestep)?;
        let m = self.modulation(gpu, cache, &temb)?;
        let nchw = upload(gpu, latent, &[1, self.channels, h, w])?;
        let tokens = nchw_to_bsc_resident(gpu, &nchw)?;
        free_resident(gpu, nchw)?;
        let mut x = self.linear(gpu, cache, &tokens, &self.img_in)?;
        free_resident(gpu, tokens)?;
        for (block, text_kv) in self.blocks.iter().zip(kv) {
            x = self
                .block(
                    gpu,
                    cache,
                    block,
                    x,
                    &m,
                    &image_rope,
                    Some(text_kv),
                    &[],
                    true,
                )?
                .0;
        }
        let scale = self.linear(gpu, cache, &temb, &self.norm_out)?;
        free_resident(gpu, temb)?;
        let d = *scale.shape.last().unwrap_or(&0);
        let mut scale_row = scale;
        scale_row.shape = vec![1, d];
        let y = Self::norm_scale(gpu, &x, &m.zero, &scale_row)?;
        free_resident(gpu, x)?;
        free_resident(gpu, scale_row)?;
        m.free(gpu)?;
        let out = self.linear(gpu, cache, &y, &self.proj_out)?;
        free_resident(gpu, y)?;
        let nchw = bsc_to_nchw_resident(gpu, &out, 1, self.channels, h, w)?;
        free_resident(gpu, out)?;
        let host = download_resident(gpu, &nchw)?;
        free_resident(gpu, nchw)?;
        Ok(host.data)
    }

    fn forward_with_runtime_context(
        &self,
        sample: &CpuTensor,
        timesteps: &[f32],
        encoder_states: &CpuTensor,
        attention_mask: Option<&CpuTensor>,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        let [batch, channels, h, w] = shape4(sample)?;
        let [text_batch, text_len, text_width] = shape3(encoder_states)?;
        if channels != self.channels || text_batch != batch || timesteps.len() != batch {
            return Err(DiffusionError::InvalidMetadata(format!(
                "Qwen-Image-2.1 got latents {:?}, text {:?}, {} timesteps",
                sample.shape,
                encoder_states.shape,
                timesteps.len()
            )));
        }
        if runtime_context.rocm_device_id().is_none() {
            return Err(DiffusionError::BackendUnavailable(
                "Qwen-Image-2.1 runs on the GPU path only".into(),
            ));
        }
        let plane = channels * h * w;
        let mut out = CpuTensor::zeros(&sample.shape);
        let references = runtime_context.reference.clone();
        let slots = runtime_context.picture_slots.clone();
        if references.len() != slots.len() {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{} condition pictures but {} picture slots in the prompt",
                references.len(),
                slots.len()
            )));
        }
        let mut prefix_cache = std::mem::take(&mut runtime_context.qwen21_prefix);
        let result = runtime_context.with_rocm_gpu_weighted(|gpu, cache| {
            gpu.bind_thread()
                .map_err(|e| DiffusionError::BackendUnavailable(e.to_string()))?;
            for b in 0..batch {
                // Padding (if any) sits at the end of a sample's text.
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
                // Guidance runs both prompts as one batch; each picture was
                // encoded once per prompt.
                let pictures: Vec<(&[f32], usize, usize)> = references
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
                    timesteps[b],
                    &text,
                    &pictures,
                    &slots,
                    &mut prefix_cache,
                )?;
                out.data[b * plane..(b + 1) * plane].copy_from_slice(&velocity);
            }
            Ok(())
        });
        runtime_context.qwen21_prefix = prefix_cache;
        result?;
        Ok(out)
    }
}

/// Identifies a conditioning and its pictures across steps.
fn prefix_key(text: &CpuTensor, pictures: &[(&[f32], usize, usize)]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.shape.hash(&mut hasher);
    for v in &text.data {
        v.to_bits().hash(&mut hasher);
    }
    for (latent, h, w) in pictures {
        (h, w).hash(&mut hasher);
        for v in latent.iter() {
            v.to_bits().hash(&mut hasher);
        }
    }
    hasher.finish()
}

fn upload(
    gpu: &mut hipfire_rdna::Gpu,
    data: &[f32],
    shape: &[usize],
) -> DiffusionResult<hipfire_rdna::GpuTensor> {
    gpu.upload_f32(data, shape)
        .map_err(|e| DiffusionError::BackendUnavailable(e.to_string()))
}

impl DiffusionNoiseBackend for Qwen21Denoiser {
    fn model_input_channels(&self) -> usize {
        self.channels
    }

    fn denoise_latents_with_runtime_context(
        &self,
        latents: LatentBatch,
        schedule: &DiffusionSchedule,
        cfg_scale: f32,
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
                "Qwen-Image-2.1 supports text-to-image only".to_string(),
            ));
        }
        denoise_latents_with_cfg_progress_and_runtime_context(
            latents,
            schedule,
            cfg_scale,
            // Plain CFG: no norm rescale.
            None,
            positive_embeddings,
            negative_embeddings,
            |sample, timesteps, encoder_states, attention_mask, _sdxl, runtime_context| {
                self.forward_with_runtime_context(
                    sample,
                    timesteps,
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
    fn bf16_round_is_nearest_even() {
        assert_eq!(bf16_round(1.0), 1.0);
        assert_eq!(bf16_round(1.0 + 1.0 / 256.0), 1.0); // tie -> even
        assert_eq!(bf16_round(1.0 + 3.0 / 256.0), 1.0 + 4.0 / 256.0);
        assert_eq!(bf16_round(1000.0), 1000.0);
    }

    #[test]
    fn rope_puts_text_on_the_diagonal_and_centres_the_image() {
        let (text, image) = rope_tables(&[Piece::Text(3)], 2, 3, 128);
        assert_eq!(text.cos.shape, [3, 64]);
        assert_eq!(image.cos.shape, [6, 64]);
        // Token 2 of the text: angle 2 on the first frequency of every axis.
        for axis_start in [0, 8, 36] {
            assert!((text.cos.data[2 * 64 + axis_start] - 2.0f32.cos()).abs() < 1e-6);
        }
        // Image token (y=0, x=0): frame 3, height -1, width -2.
        assert!((image.cos.data[0] - 3.0f32.cos()).abs() < 1e-6);
        assert!((image.sin.data[8] - (-1.0f32).sin()).abs() < 1e-6);
        assert!((image.sin.data[36] - (-2.0f32).sin()).abs() < 1e-6);
    }

    #[test]
    fn a_picture_freezes_the_frame_and_moves_on_by_its_longer_side() {
        // 10 conditioning tokens, a 1x2-slot picture at 2: 2 text, a 2x4
        // latent grid, 6 text.
        let layout = prefix_layout(10, &[(2, 1, 2)]);
        assert_eq!(
            layout,
            [Piece::Text(2), Piece::Picture(2, 4), Piece::Text(6)]
        );
        let (prefix, target) = rope_tables(&layout, 2, 2, 128);
        assert_eq!(prefix.cos.shape, [16, 64]);
        let frame = |token: usize, f: f32| (prefix.cos.data[token * 64] - f.cos()).abs() < 1e-6;
        assert!(frame(2, 2.0) && frame(9, 2.0)); // the picture at frame 2
        assert!(frame(10, 6.0) && frame(15, 11.0)); // text resumes at 2 + 4
                                                    // The target follows the last text token (11).
        assert!((target.cos.data[0] - 12.0f32.cos()).abs() < 1e-6);
    }
}
