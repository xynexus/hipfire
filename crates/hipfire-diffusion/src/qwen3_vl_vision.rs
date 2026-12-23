// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3-VL vision tower: how Qwen-Image-2.1's text encoder sees its condition
//! pictures. Follows transformers' `modeling_qwen3_vl` (`Qwen3VLVisionModel`).
//!
//! Unlike Qwen2.5-VL: 16-pixel patches, LayerNorm and a GELU MLP, every block
//! attends over the whole picture, learned position embeddings (a 48x48 grid,
//! bilinearly resampled to the picture), and "deepstack" features taken after
//! three blocks, each merged like the output and added to the language model's
//! hidden state at the picture's tokens after its first layers.

use super::*;
use crate::qwen_vl_vision::VisionTokens;

/// Pixels per patch side.
const PATCH: usize = 16;
/// Patches are merged 2x2 into one language-model token.
const MERGE: usize = 2;
const HEADS: usize = 16;
const EPS: f32 = 1e-6;
const DEEPSTACK: [usize; 3] = [8, 16, 24];
const MEAN: f32 = 0.5;
const STD: f32 = 0.5;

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
struct Norm {
    weight: CpuTensor,
    bias: CpuTensor,
}

impl Norm {
    fn from_hfq(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        Ok(Self {
            weight: cpu_tensor_from_hfq(hfq, &format!("{prefix}.weight"))?,
            bias: cpu_tensor_from_hfq(hfq, &format!("{prefix}.bias"))?,
        })
    }

    fn forward(
        &self,
        input: &CpuTensor,
        context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        layer_norm_3d_with_runtime_context(input, &self.weight, &self.bias, EPS, context)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct VisionBlock {
    norm1: Norm,
    norm2: Norm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// `norm -> fc1 -> GELU -> fc2` over 2x2 groups of patches. The output merger
/// normalizes each patch; the deepstack mergers normalize the merged group.
#[derive(Debug, Clone, PartialEq)]
struct Merger {
    norm: Norm,
    fc1: Linear,
    fc2: Linear,
    after_shuffle: bool,
}

impl Merger {
    fn from_hfq(hfq: &HfqFile, prefix: &str, after_shuffle: bool) -> DiffusionResult<Self> {
        Ok(Self {
            norm: Norm::from_hfq(hfq, &format!("{prefix}.norm"))?,
            fc1: Linear::from_hfq(hfq, &format!("{prefix}.linear_fc1"))?,
            fc2: Linear::from_hfq(hfq, &format!("{prefix}.linear_fc2"))?,
            after_shuffle,
        })
    }

    /// `hidden` `[1, patches, dim]` in merge order -> `[tokens, out]`.
    fn forward(
        &self,
        hidden: &CpuTensor,
        context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        let [_, patches, dim] = shape3(hidden)?;
        let group = |t: CpuTensor| CpuTensor {
            shape: vec![1, patches / (MERGE * MERGE), dim * MERGE * MERGE],
            data: t.data,
        };
        let merged = if self.after_shuffle {
            self.norm.forward(&group(hidden.clone()), context)?
        } else {
            group(self.norm.forward(hidden, context)?)
        };
        let mut x = self.fc1.forward(&merged, context)?;
        // nn.GELU() is the exact erf form; the tanh form is within 1e-3.
        for v in &mut x.data {
            *v = hipfire_cpu::gelu(*v);
        }
        let mut out = self.fc2.forward(&x, context)?;
        let width = out.shape[2];
        out.shape = vec![patches / (MERGE * MERGE), width];
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Qwen3VlVision {
    /// `[dim, 3 * 2 * 16 * 16]`
    patch_embed: CpuTensor,
    patch_bias: CpuTensor,
    /// `[side * side, dim]`
    pos_embed: CpuTensor,
    blocks: Vec<VisionBlock>,
    merger: Merger,
    deepstack: Vec<Merger>,
}

/// Merged tokens `(rows, cols)` for a picture: sides rounded to 32 pixels, as
/// Qwen's image processor does. The caller sizes pictures in steps of 32 and
/// inside the processor's limits, so this only guards against stray sizes.
pub(crate) fn token_grid(width: usize, height: usize) -> (usize, usize) {
    let side = (PATCH * MERGE) as f64;
    let tokens = |pixels: usize| ((pixels as f64 / side).round_ties_even() as usize).max(1);
    (tokens(height), tokens(width))
}

impl Qwen3VlVision {
    pub(crate) fn from_hfq(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Option<Self>> {
        let patch_entry = format!("{prefix}.patch_embed.proj.weight");
        if hfq.find_tensor_info(&patch_entry).is_none()
            || hfq
                .find_tensor_info(&format!("{prefix}.pos_embed.weight"))
                .is_none()
        {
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
                norm1: Norm::from_hfq(hfq, &format!("{block}.norm1"))?,
                norm2: Norm::from_hfq(hfq, &format!("{block}.norm2"))?,
                qkv: linear("attn.qkv")?,
                proj: linear("attn.proj")?,
                fc1: linear("mlp.linear_fc1")?,
                fc2: linear("mlp.linear_fc2")?,
            });
        }
        let deepstack = (0..DEEPSTACK.len())
            .map(|i| Merger::from_hfq(hfq, &format!("{prefix}.deepstack_merger_list.{i}"), true))
            .collect::<DiffusionResult<Vec<_>>>()?;
        Ok(Some(Self {
            patch_embed,
            patch_bias: cpu_tensor_from_hfq(hfq, &format!("{prefix}.patch_embed.proj.bias"))?,
            pos_embed: cpu_tensor_from_hfq(hfq, &format!("{prefix}.pos_embed.weight"))?,
            blocks,
            merger: Merger::from_hfq(hfq, &format!("{prefix}.merger"), false)?,
            deepstack,
        }))
    }

    /// `image` holds one picture. Its tokens come back in reading order with
    /// the three deepstack feature maps alongside.
    pub(crate) fn encode(
        &self,
        image: &RgbImageBatch,
        context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<VisionTokens> {
        let (rows, cols) = token_grid(image.width, image.height);
        let side = PATCH * MERGE;
        let image = if image.width == cols * side && image.height == rows * side {
            image.clone()
        } else {
            resize_rgb_batch_smooth(
                image,
                cols * side,
                rows * side,
                image::imageops::FilterType::CatmullRom,
            )?
        };
        let positions = patch_positions(rows, cols);
        let patches = patch_pixels(&image, &positions);
        let mut hidden = linear_3d_with_runtime_context(
            &patches,
            &self.patch_embed,
            Some(&self.patch_bias),
            context,
        )?;
        let dim = self.patch_embed.shape[0];
        let grid = (self.pos_embed.shape[0] as f64).sqrt() as usize;
        let pos = interpolated_positions(&self.pos_embed, grid, rows * MERGE, cols * MERGE);
        for (patch, &(row, col)) in positions.iter().enumerate() {
            let from = (row * cols * MERGE + col) * dim;
            for (h, p) in hidden.data[patch * dim..(patch + 1) * dim]
                .iter_mut()
                .zip(&pos[from..from + dim])
            {
                *h += p;
            }
        }
        let head_dim = dim / HEADS;
        let (cos, sin) = patch_rotary(&positions, head_dim);
        let mut deepstack = Vec::with_capacity(DEEPSTACK.len());
        for (index, block) in self.blocks.iter().enumerate() {
            let normed = block.norm1.forward(&hidden, context)?;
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
            let attended = scaled_dot_product_attention_with_runtime_context(
                &q,
                &k,
                &part(2),
                HEADS,
                context,
            )?;
            hidden = residual_add_3d(&hidden, &block.proj.forward(&attended, context)?)?;
            let normed = block.norm2.forward(&hidden, context)?;
            let x = gelu_tanh(block.fc1.forward(&normed, context)?);
            hidden = residual_add_3d(&hidden, &block.fc2.forward(&x, context)?)?;
            if let Some(at) = DEEPSTACK.iter().position(|&layer| layer == index) {
                let features = self.deepstack[at].forward(&hidden, context)?;
                deepstack.push(features);
            }
        }
        let merged = self.merger.forward(&hidden, context)?;
        Ok(VisionTokens {
            embeddings: merged,
            rows,
            cols,
            deepstack,
        })
    }
}

/// Patch `(row, col)` in the order the tower runs: merged token by merged
/// token in reading order, the 2x2 patches of each in reading order.
fn patch_positions(rows: usize, cols: usize) -> Vec<(usize, usize)> {
    (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .flat_map(|(r, c)| {
            (0..MERGE * MERGE).map(move |i| (r * MERGE + i / MERGE, c * MERGE + i % MERGE))
        })
        .collect()
}

/// `[1, patches, 3 * 2 * 16 * 16]`: channel, then the still frame twice, then pixels.
fn patch_pixels(image: &RgbImageBatch, positions: &[(usize, usize)]) -> CpuTensor {
    let mut data = Vec::with_capacity(positions.len() * 3 * 2 * PATCH * PATCH);
    for &(row, col) in positions {
        for channel in 0..3 {
            for _frame in 0..2 {
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let at = ((row * PATCH + y) * image.width + col * PATCH + x) * 3 + channel;
                        data.push((image.data[at] as f32 / 255.0 - MEAN) / STD);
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

/// The learned `grid x grid` position table resampled bilinearly to `h x w`
/// patches (`fast_pos_embed_interpolate`: corners aligned), row-major.
fn interpolated_positions(table: &CpuTensor, grid: usize, h: usize, w: usize) -> Vec<f32> {
    let dim = table.shape[1];
    let axis = |n: usize| -> Vec<(usize, usize, f32)> {
        (0..n)
            .map(|i| {
                // torch.linspace(0, grid - 1, n), in f32 like torch.
                let x = if n == 1 {
                    0.0
                } else {
                    i as f32 * ((grid - 1) as f32 / (n - 1) as f32)
                };
                let lo = x as usize;
                (lo, (lo + 1).min(grid - 1), x - lo as f32)
            })
            .collect()
    };
    let (ys, xs) = (axis(h), axis(w));
    let mut out = vec![0.0; h * w * dim];
    for (y, &(y0, y1, dy)) in ys.iter().enumerate() {
        for (x, &(x0, x1, dx)) in xs.iter().enumerate() {
            let o = (y * w + x) * dim;
            for (index, weight) in [
                (y0 * grid + x0, (1.0 - dy) * (1.0 - dx)),
                (y0 * grid + x1, (1.0 - dy) * dx),
                (y1 * grid + x0, dy * (1.0 - dx)),
                (y1 * grid + x1, dy * dx),
            ] {
                for (out, t) in out[o..o + dim]
                    .iter_mut()
                    .zip(&table.data[index * dim..(index + 1) * dim])
                {
                    *out += weight * t;
                }
            }
        }
    }
    out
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
    fn patches_run_by_merged_token_and_positions_resample_corner_aligned() {
        let patches = patch_positions(2, 3);
        assert_eq!(patches.len(), 24);
        assert_eq!(patches[4..8], [(0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(patches[12..16], [(2, 0), (2, 1), (3, 0), (3, 1)]);
        // A 3x3 table read at 3x3 is itself; at 5 columns the midpoints average.
        let table = CpuTensor {
            shape: vec![9, 1],
            data: (0..9).map(|v| v as f32).collect(),
        };
        assert_eq!(interpolated_positions(&table, 3, 3, 3), table.data);
        assert_eq!(
            interpolated_positions(&table, 3, 1, 5),
            [0.0, 0.5, 1.0, 1.5, 2.0]
        );
        assert_eq!(token_grid(1024, 768), (24, 32));
    }
}
