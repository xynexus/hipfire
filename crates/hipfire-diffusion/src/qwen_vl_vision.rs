//! Qwen2.5-VL vision tower: how Qwen-Image-Edit's text encoder sees the picture
//! it is asked to change. Follows transformers' `modeling_qwen2_5_vl`.

use super::*;

const PATCH: usize = 14;
/// Patches are merged 2x2 into one language-model token.
const MERGE: usize = 2;
/// Windowed blocks attend within 112 pixels: 4x4 merged tokens.
const WINDOW: usize = 4;
const HEADS: usize = 16;
const EPS: f32 = 1e-6;
/// These blocks attend over the whole picture.
const FULL_ATTENTION: [usize; 4] = [7, 15, 23, 31];
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];

#[derive(Debug, Clone, PartialEq)]
struct Linear {
    weight: ResidentWeight,
    bias: CpuTensor,
}

impl Linear {
    fn from_hfq(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        Ok(Self {
            weight: ResidentWeight::from_hfq(hfq, &format!("{prefix}.weight"))?,
            bias: cpu_tensor_from_hfq(hfq, &format!("{prefix}.bias"))?,
        })
    }

    fn forward(
        &self,
        input: &CpuTensor,
        context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        linear_3d_resident_with_runtime_context(input, &self.weight, Some(&self.bias), context)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct VisionBlock {
    norm1: CpuTensor,
    norm2: CpuTensor,
    qkv: Linear,
    proj: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// The tokens of one picture, ready to stand in for its `<|image_pad|>` run.
pub(crate) struct VisionTokens {
    /// `[rows * cols, hidden]`
    pub(crate) embeddings: CpuTensor,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// Qwen3-VL: per deepstack layer `[rows * cols, hidden]`, added to the
    /// language model's hidden state at these tokens after its first layers.
    pub(crate) deepstack: Vec<CpuTensor>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QwenVlVision {
    /// `[dim, 3 * 2 * 14 * 14]`
    patch_embed: CpuTensor,
    blocks: Vec<VisionBlock>,
    merge_norm: CpuTensor,
    merge_in: Linear,
    merge_out: Linear,
}

/// Round both sides to whole merged tokens, as Qwen's image processor does. The
/// caller keeps the area near one megapixel, inside the processor's limits.
fn token_grid(width: usize, height: usize) -> (usize, usize) {
    let side = (PATCH * MERGE) as f64;
    let tokens = |pixels: usize| ((pixels as f64 / side).round_ties_even() as usize).max(1);
    (tokens(height), tokens(width))
}

impl QwenVlVision {
    pub(crate) fn from_hfq(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Option<Self>> {
        let patch_entry = format!("{prefix}.patch_embed.proj.weight");
        if hfq.find_tensor_info(&patch_entry).is_none() {
            return Ok(None);
        }
        let mut patch_embed = cpu_tensor_from_hfq(hfq, &patch_entry)?;
        let dim = patch_embed.shape[0];
        patch_embed.shape = vec![dim, patch_embed.data.len() / dim];
        let mut blocks = Vec::new();
        loop {
            let block = format!("{prefix}.blocks.{}", blocks.len());
            if hfq
                .find_tensor_info(&format!("{block}.norm1.weight"))
                .is_none()
            {
                break;
            }
            let linear = |name: &str| Linear::from_hfq(hfq, &format!("{block}.{name}"));
            blocks.push(VisionBlock {
                norm1: cpu_tensor_from_hfq(hfq, &format!("{block}.norm1.weight"))?,
                norm2: cpu_tensor_from_hfq(hfq, &format!("{block}.norm2.weight"))?,
                qkv: linear("attn.qkv")?,
                proj: linear("attn.proj")?,
                gate: linear("mlp.gate_proj")?,
                up: linear("mlp.up_proj")?,
                down: linear("mlp.down_proj")?,
            });
        }
        Ok(Some(Self {
            patch_embed,
            blocks,
            merge_norm: cpu_tensor_from_hfq(hfq, &format!("{prefix}.merger.ln_q.weight"))?,
            merge_in: Linear::from_hfq(hfq, &format!("{prefix}.merger.mlp.0"))?,
            merge_out: Linear::from_hfq(hfq, &format!("{prefix}.merger.mlp.2"))?,
        }))
    }

    /// `image` holds one picture.
    pub(crate) fn encode(
        &self,
        image: &RgbImageBatch,
        context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<VisionTokens> {
        let (rows, cols) = token_grid(image.width, image.height);
        let side = PATCH * MERGE;
        let image = resize_rgb_batch_smooth(
            image,
            cols * side,
            rows * side,
            image::imageops::FilterType::CatmullRom,
        )?;
        let windows = windows(rows, cols);
        let positions = patch_positions(&windows);
        let patches = patch_pixels(&image, &positions);
        let mut hidden =
            linear_3d_with_runtime_context(&patches, &self.patch_embed, None, context)?;
        dump_debug_tensor("vision_patches", &patches);
        let dim = self.patch_embed.shape[0];
        let head_dim = dim / HEADS;
        let (cos, sin) = patch_rotary(&positions, head_dim);
        // Runs of equally sized windows attend as one batch.
        let mut window_runs: Vec<(usize, usize)> = Vec::new();
        for window in &windows {
            let tokens = window.len() * MERGE * MERGE;
            match window_runs.last_mut() {
                Some((size, count)) if *size == tokens => *count += 1,
                _ => window_runs.push((tokens, 1)),
            }
        }
        let whole = [(positions.len(), 1)];
        for (index, block) in self.blocks.iter().enumerate() {
            let runs = if FULL_ATTENTION.contains(&index) {
                &whole[..]
            } else {
                &window_runs
            };
            let normed = rms_norm_3d_with_runtime_context(&hidden, &block.norm1, EPS, context)?;
            let qkv = block.qkv.forward(&normed, context)?;
            let part = |index: usize| CpuTensor {
                shape: hidden.shape.clone(),
                data: qkv
                    .data
                    .chunks_exact(3 * dim)
                    .flat_map(|row| &row[index * dim..(index + 1) * dim])
                    .copied()
                    .collect(),
            };
            let q = apply_rope_halfsplit_3d(&part(0), &cos, &sin, HEADS, head_dim)?;
            let k = apply_rope_halfsplit_3d(&part(1), &cos, &sin, HEADS, head_dim)?;
            let v = part(2);
            let mut attended = Vec::with_capacity(hidden.data.len());
            for &(tokens, count) in runs {
                let from = attended.len();
                let slice = |t: &CpuTensor| CpuTensor {
                    shape: vec![count, tokens, dim],
                    data: t.data[from..from + count * tokens * dim].to_vec(),
                };
                let out = scaled_dot_product_attention_with_runtime_context(
                    &slice(&q),
                    &slice(&k),
                    &slice(&v),
                    HEADS,
                    context,
                )?;
                attended.extend(out.data);
            }
            let attended = CpuTensor {
                shape: hidden.shape.clone(),
                data: attended,
            };
            hidden = residual_add_3d(&hidden, &block.proj.forward(&attended, context)?)?;
            let normed = rms_norm_3d_with_runtime_context(&hidden, &block.norm2, EPS, context)?;
            let mut gated = block.gate.forward(&normed, context)?;
            let up = block.up.forward(&normed, context)?;
            for (gate, up) in gated.data.iter_mut().zip(&up.data) {
                *gate = *gate / (1.0 + (-*gate).exp()) * up;
            }
            hidden = residual_add_3d(&hidden, &block.down.forward(&gated, context)?)?;
        }
        let mut merged = rms_norm_3d_with_runtime_context(&hidden, &self.merge_norm, EPS, context)?;
        merged.shape = vec![1, rows * cols, dim * MERGE * MERGE];
        let mut merged = self.merge_in.forward(&merged, context)?;
        for x in &mut merged.data {
            *x = hipfire_cpu::gelu(*x);
        }
        let merged = self.merge_out.forward(&merged, context)?;
        // Back from window order to reading order.
        let width = merged.shape[2];
        let mut embeddings = CpuTensor::zeros(&[rows * cols, width]);
        for ((row, col), token) in windows
            .iter()
            .flatten()
            .zip(merged.data.chunks_exact(width))
        {
            let at = (row * cols + col) * width;
            embeddings.data[at..at + width].copy_from_slice(token);
        }
        dump_debug_tensor("vision_tokens", &embeddings);
        Ok(VisionTokens {
            embeddings,
            rows,
            cols,
            deepstack: Vec::new(),
        })
    }
}

/// Merged tokens `(row, col)` grouped by attention window.
fn windows(rows: usize, cols: usize) -> Vec<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    for top in (0..rows).step_by(WINDOW) {
        for left in (0..cols).step_by(WINDOW) {
            out.push(
                (top..(top + WINDOW).min(rows))
                    .flat_map(|r| (left..(left + WINDOW).min(cols)).map(move |c| (r, c)))
                    .collect(),
            );
        }
    }
    out
}

/// Patch `(row, col)` in the order the tower runs: by window, then merged token.
fn patch_positions(windows: &[Vec<(usize, usize)>]) -> Vec<(usize, usize)> {
    windows
        .iter()
        .flatten()
        .flat_map(|&(r, c)| {
            (0..MERGE * MERGE).map(move |i| (r * MERGE + i / MERGE, c * MERGE + i % MERGE))
        })
        .collect()
}

/// `[1, patches, 3 * 2 * 14 * 14]`: channel, then the still frame twice, then pixels.
fn patch_pixels(image: &RgbImageBatch, positions: &[(usize, usize)]) -> CpuTensor {
    let mut data = Vec::with_capacity(positions.len() * 3 * 2 * PATCH * PATCH);
    for &(row, col) in positions {
        for channel in 0..3 {
            for _frame in 0..2 {
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let at = ((row * PATCH + y) * image.width + col * PATCH + x) * 3 + channel;
                        data.push((image.data[at] as f32 / 255.0 - MEAN[channel]) / STD[channel]);
                    }
                }
            }
        }
    }
    CpuTensor {
        shape: vec![1, positions.len(), 3 * 2 * PATCH * PATCH],
        data,
    }
}

/// Half the rotary frequencies turn with the row, half with the column.
fn patch_rotary(positions: &[(usize, usize)], head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let quarter = head_dim / 4;
    let angles: Vec<f32> = positions
        .iter()
        .flat_map(|&(row, col)| {
            [row, col].into_iter().flat_map(move |position| {
                (0..quarter)
                    .map(move |i| position as f32 * 10_000f32.powf(-(i as f32) / quarter as f32))
            })
        })
        .collect();
    (
        angles.iter().map(|a| a.cos()).collect(),
        angles.iter().map(|a| a.sin()).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_every_token_once_and_patches_stay_in_their_token() {
        let windows = windows(6, 5);
        assert_eq!(
            windows.iter().map(Vec::len).collect::<Vec<_>>(),
            [16, 4, 8, 2]
        );
        let mut tokens: Vec<_> = windows.iter().flatten().copied().collect();
        tokens.sort_unstable();
        tokens.dedup();
        assert_eq!(tokens.len(), 30);
        let patches = patch_positions(&windows);
        assert_eq!(patches.len(), 120);
        assert_eq!(patches[4..8], [(0, 2), (0, 3), (1, 2), (1, 3)]);
    }
}

/// The vision tower a prompt encoder sees its pictures through.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum VisionTower {
    /// Qwen-Image-Edit: edit-only models.
    Qwen25(QwenVlVision),
    /// Qwen-Image-2.1: also generates from text alone.
    Qwen3(crate::qwen3_vl_vision::Qwen3VlVision),
}

impl VisionTower {
    pub(crate) fn encode(
        &self,
        image: &RgbImageBatch,
        context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<VisionTokens> {
        match self {
            Self::Qwen25(tower) => tower.encode(image, context),
            Self::Qwen3(tower) => tower.encode(image, context),
        }
    }
}
