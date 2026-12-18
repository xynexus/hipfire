// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Wan / Qwen-Image autoencoder (`AutoencoderKLQwenImage`), still images only.
//!
//! The network is a video VAE: causal 3D convolutions and RMSNorm over channels.
//! For one frame the causal temporal padding is all zeros, so only the LAST
//! temporal tap of each kernel contributes and every `Conv3d` loads as a plain
//! `Conv2dLayer`. (Summing the taps instead over-weights each kt=3 conv ~3x and
//! gives a per-channel colour cast.)
//!
//! Every block has a host `forward`, the reference, and a `forward_resident`
//! that stays on the device.

use super::*;

const EPS: f32 = 1e-6;

/// Load `{prefix}.weight` / `.bias`, dropping all but the last temporal tap.
fn wan_conv(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Conv2dLayer> {
    let weight = wan_last_tap(cpu_tensor_from_hfq(hfq, &format!("{prefix}.weight"))?)?;
    Ok(Conv2dLayer {
        padding: (weight.shape[2] - 1) / 2,
        weight: weight.into(),
        bias: Some(cpu_tensor_from_hfq(hfq, &format!("{prefix}.bias"))?),
        pad_end: 0,
        stride: 1,
    })
}

/// `[O, I, KT, K, K]` -> `[O, I, K, K]` (the last tap); a 4D weight is unchanged.
fn wan_last_tap(weight: CpuTensor) -> DiffusionResult<CpuTensor> {
    let (out_c, in_c, kt, kh, kw) = match weight.shape.as_slice() {
        [o, i, h, w] => (*o, *i, 1, *h, *w),
        [o, i, t, h, w] => (*o, *i, *t, *h, *w),
        _ => (0, 0, 0, 0, 0),
    };
    if kt == 0 || kh == 0 || kh != kw {
        return Err(DiffusionError::InvalidMetadata(format!(
            "Wan VAE conv expects a square [O,I,(T,)K,K] weight, got {:?}",
            weight.shape
        )));
    }
    let tap = kh * kw;
    Ok(CpuTensor {
        shape: vec![out_c, in_c, kh, kw],
        data: weight
            .data
            .chunks_exact(kt * tap)
            .flat_map(|taps| &taps[(kt - 1) * tap..])
            .copied()
            .collect(),
    })
}

/// The 3x3 conv of a resampler: a small `Sequential(pad or upsample, Conv2d)`
/// whose conv sits at one of the low indices. `None` when there is no resampler.
/// The temporal `time_conv` does nothing for one frame.
fn wan_resample_conv(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Option<Conv2dLayer>> {
    (0..4)
        .map(|index| format!("{prefix}.resample.{index}"))
        .find(|conv| hfq.find_tensor_info(&format!("{conv}.weight")).is_some())
        .map(|conv| wan_conv(hfq, &conv))
        .transpose()
}

/// Halving convolution: `ZeroPad2d((0, 1, 0, 1))`, then 3x3 with stride 2.
fn wan_downsample(conv: Conv2dLayer) -> Conv2dLayer {
    Conv2dLayer {
        padding: 0,
        pad_end: 1,
        stride: 2,
        ..conv
    }
}

/// RMSNorm over the channel axis, scaled by a per-channel `gamma`.
#[derive(Debug, Clone, PartialEq)]
struct WanRmsNorm {
    gamma: CpuTensor,
}

impl WanRmsNorm {
    fn from_hfq(hfq: &HfqFile, entry: &str) -> DiffusionResult<Self> {
        let data = cpu_tensor_from_hfq(hfq, entry)?.data;
        Ok(Self {
            gamma: CpuTensor {
                shape: vec![data.len()],
                data,
            },
        })
    }

    /// `silu` also applies the activation that follows every norm but the
    /// attention block's.
    fn forward(&self, input: &CpuTensor, silu: bool) -> DiffusionResult<CpuTensor> {
        let [batch, channels, height, width] = shape4(input)?;
        if self.gamma.data.len() != channels {
            return Err(DiffusionError::InvalidMetadata(format!(
                "Wan RMSNorm gamma length {} != channels {channels}",
                self.gamma.data.len()
            )));
        }
        let spatial = height * width;
        let mut out = CpuTensor::zeros(&input.shape);
        for b in 0..batch {
            for pos in 0..spatial {
                let at = |c: usize| (b * channels + c) * spatial + pos;
                let square_sum: f32 = (0..channels).map(|c| input.data[at(c)].powi(2)).sum();
                let inv_rms = (square_sum / channels as f32 + EPS).sqrt().recip();
                for c in 0..channels {
                    let x = input.data[at(c)] * inv_rms * self.gamma.data[c];
                    out.data[at(c)] = if silu { x / (1.0 + (-x).exp()) } else { x };
                }
            }
        }
        Ok(out)
    }

    fn forward_resident(
        &self,
        input: &hipfire_rdna::GpuTensor,
        silu: bool,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        rms_norm_nchw_resident(gpu, cache, input, &self.gamma, EPS, silu)
    }
}

fn wan_add(a: &CpuTensor, b: &CpuTensor) -> DiffusionResult<CpuTensor> {
    if a.shape != b.shape {
        return Err(DiffusionError::InvalidMetadata(format!(
            "Wan VAE add shape mismatch {:?}/{:?}",
            a.shape, b.shape
        )));
    }
    Ok(CpuTensor {
        shape: a.shape.clone(),
        data: a.data.iter().zip(&b.data).map(|(x, y)| x + y).collect(),
    })
}

/// `RMSNorm -> SiLU -> conv -> RMSNorm -> SiLU -> conv`, added to the input
/// (through a 1x1 `conv_shortcut` when the channel count changes).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WanResnetBlock {
    norm1: WanRmsNorm,
    conv1: Conv2dLayer,
    norm2: WanRmsNorm,
    conv2: Conv2dLayer,
    conv_shortcut: Option<Conv2dLayer>,
}

impl WanResnetBlock {
    pub(crate) fn from_hfq(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        let shortcut = format!("{prefix}.conv_shortcut");
        Ok(Self {
            norm1: WanRmsNorm::from_hfq(hfq, &format!("{prefix}.norm1.gamma"))?,
            conv1: wan_conv(hfq, &format!("{prefix}.conv1"))?,
            norm2: WanRmsNorm::from_hfq(hfq, &format!("{prefix}.norm2.gamma"))?,
            conv2: wan_conv(hfq, &format!("{prefix}.conv2"))?,
            conv_shortcut: hfq
                .find_tensor_info(&format!("{shortcut}.weight"))
                .map(|_| wan_conv(hfq, &shortcut))
                .transpose()?,
        })
    }

    pub(crate) fn forward(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let hidden = self.conv1.forward(&self.norm1.forward(input, true)?)?;
        let hidden = self.conv2.forward(&self.norm2.forward(&hidden, true)?)?;
        match &self.conv_shortcut {
            Some(conv) => wan_add(&hidden, &conv.forward(input)?),
            None => wan_add(&hidden, input),
        }
    }

    fn forward_resident(
        &self,
        input: &hipfire_rdna::GpuTensor,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let mut hidden = self.norm1.forward_resident(input, true, gpu, cache)?;
        let next = self.conv1.forward_resident(&hidden, gpu, cache)?;
        free_resident(gpu, std::mem::replace(&mut hidden, next))?;
        let next = self.norm2.forward_resident(&hidden, true, gpu, cache)?;
        free_resident(gpu, std::mem::replace(&mut hidden, next))?;
        let next = self.conv2.forward_resident(&hidden, gpu, cache)?;
        free_resident(gpu, std::mem::replace(&mut hidden, next))?;
        let out = match &self.conv_shortcut {
            Some(conv) => {
                let shortcut = conv.forward_resident(input, gpu, cache)?;
                let out = tensor_add_resident(gpu, &hidden, &shortcut)?;
                free_resident(gpu, shortcut)?;
                out
            }
            None => tensor_add_resident(gpu, &hidden, input)?,
        };
        free_resident(gpu, hidden)?;
        Ok(out)
    }
}

/// Mid-block self-attention over the `H*W` positions: RMSNorm, a 1x1 `to_qkv`,
/// one head, a 1x1 projection, and a residual add.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WanMidAttention {
    norm: WanRmsNorm,
    qkv: Conv2dLayer,
    proj: Conv2dLayer,
}

impl WanMidAttention {
    pub(crate) fn from_hfq(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Self> {
        Ok(Self {
            norm: WanRmsNorm::from_hfq(hfq, &format!("{prefix}.norm.gamma"))?,
            qkv: wan_conv(hfq, &format!("{prefix}.to_qkv"))?,
            proj: wan_conv(hfq, &format!("{prefix}.proj"))?,
        })
    }

    pub(crate) fn forward(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let [batch, channels, height, width] = shape4(input)?;
        // Channels [0, C) are q, [C, 2C) k, [2C, 3C) v.
        let qkv = self.qkv.forward(&self.norm.forward(input, false)?)?;
        let spatial = height * width;
        let scale = (channels as f32).sqrt().recip();
        let get = |b: usize, split: usize, ch: usize, pos: usize| {
            qkv.data[((b * 3 + split) * channels + ch) * spatial + pos]
        };
        let mut attended = CpuTensor::zeros(&input.shape);
        let mut scores = vec![0.0f32; spatial];
        for b in 0..batch {
            for i in 0..spatial {
                for (j, score) in scores.iter_mut().enumerate() {
                    *score = scale
                        * (0..channels)
                            .map(|ch| get(b, 0, ch, i) * get(b, 1, ch, j))
                            .sum::<f32>();
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|s| *s = (*s - max).exp());
                let inv = scores.iter().sum::<f32>().recip();
                for ch in 0..channels {
                    attended.data[(b * channels + ch) * spatial + i] = inv
                        * scores
                            .iter()
                            .enumerate()
                            .map(|(j, score)| score * get(b, 2, ch, j))
                            .sum::<f32>();
                }
            }
        }
        wan_add(input, &self.proj.forward(&attended)?)
    }

    fn forward_resident(
        &self,
        input: &hipfire_rdna::GpuTensor,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let [batch, channels, height, width] = resident_dims4(&input.shape, "Wan VAE attention")?;
        let normed = self.norm.forward_resident(input, false, gpu, cache)?;
        let qkv = self.qkv.forward_resident(&normed, gpu, cache)?;
        free_resident(gpu, normed)?;
        let rows = nchw_to_bsc_resident(gpu, &qkv)?;
        free_resident(gpu, qkv)?;
        let q = slice_last_dim_3d_resident(gpu, &rows, 0, channels)?;
        let k = slice_last_dim_3d_resident(gpu, &rows, channels, channels)?;
        let v = slice_last_dim_3d_resident(gpu, &rows, 2 * channels, channels)?;
        free_resident(gpu, rows)?;
        let attended = scaled_dot_product_attention_resident(gpu, &q, &k, &v, 1)?;
        for tensor in [q, k, v] {
            free_resident(gpu, tensor)?;
        }
        let spatial = bsc_to_nchw_resident(gpu, &attended, batch, channels, height, width)?;
        free_resident(gpu, attended)?;
        let projected = self.proj.forward_resident(&spatial, gpu, cache)?;
        free_resident(gpu, spatial)?;
        let out = tensor_add_resident(gpu, input, &projected)?;
        free_resident(gpu, projected)?;
        Ok(out)
    }
}

/// One step of either network's body.
#[derive(Debug, Clone, PartialEq)]
enum WanStep {
    Conv(Conv2dLayer),
    Resnet(WanResnetBlock),
    Attention(WanMidAttention),
    /// 2x nearest-neighbour upsample, then the conv.
    Upsample(Conv2dLayer),
    NormSilu(WanRmsNorm),
}

fn mid_steps(hfq: &HfqFile, prefix: &str) -> DiffusionResult<[WanStep; 3]> {
    let mid = format!("{prefix}.mid_block");
    Ok([
        WanStep::Resnet(WanResnetBlock::from_hfq(hfq, &format!("{mid}.resnets.0"))?),
        WanStep::Attention(WanMidAttention::from_hfq(
            hfq,
            &format!("{mid}.attentions.0"),
        )?),
        WanStep::Resnet(WanResnetBlock::from_hfq(hfq, &format!("{mid}.resnets.1"))?),
    ])
}

/// Encoder or decoder: a straight chain of steps.
///
/// Decoder, `[B, z, H, W]` latent to `[B, 3, 8H, 8W]` pixels:
/// `post_quant_conv -> conv_in -> mid -> up_blocks -> norm_out -> conv_out`.
/// Encoder, pixels to `[B, 2z, H/8, W/8]` moments:
/// `conv_in -> down_blocks -> mid -> norm_out -> conv_out -> quant_conv`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WanImageCoder {
    steps: Vec<WanStep>,
}

impl WanImageCoder {
    /// Both loaders return `None` for another VAE family: `norm_out.gamma` is
    /// the RMSNorm that SD's `AutoencoderKL` (`conv_norm_out`) does not have.
    fn is_wan(hfq: &HfqFile, prefix: &str) -> bool {
        hfq.find_tensor_info(&format!("{prefix}.norm_out.gamma"))
            .is_some()
    }

    pub(crate) fn decoder(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Option<Self>> {
        if !Self::is_wan(hfq, prefix) {
            return Ok(None);
        }
        let has = |entry: &str| hfq.find_tensor_info(&format!("{entry}.weight")).is_some();
        let mut steps = Vec::new();
        // A VAE-level tensor, a sibling of `decoder`. Skipping it leaves a colour
        // cast and streaks.
        if has("vae/tensors/post_quant_conv") {
            steps.push(WanStep::Conv(wan_conv(hfq, "vae/tensors/post_quant_conv")?));
        }
        steps.push(WanStep::Conv(wan_conv(hfq, &format!("{prefix}.conv_in"))?));
        steps.extend(mid_steps(hfq, prefix)?);
        for block in (0..).map(|n| format!("{prefix}.up_blocks.{n}")) {
            let resnets = (0..)
                .map(|r| format!("{block}.resnets.{r}"))
                .take_while(|resnet| has(&format!("{resnet}.conv1")))
                .map(|resnet| WanResnetBlock::from_hfq(hfq, &resnet).map(WanStep::Resnet))
                .collect::<DiffusionResult<Vec<_>>>()?;
            if resnets.is_empty() {
                break;
            }
            steps.extend(resnets);
            steps.extend(
                wan_resample_conv(hfq, &format!("{block}.upsamplers.0"))?.map(WanStep::Upsample),
            );
        }
        let norm = WanRmsNorm::from_hfq(hfq, &format!("{prefix}.norm_out.gamma"))?;
        steps.push(WanStep::NormSilu(norm));
        steps.push(WanStep::Conv(wan_conv(hfq, &format!("{prefix}.conv_out"))?));
        Ok(Some(Self { steps }))
    }

    pub(crate) fn encoder(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Option<Self>> {
        if !Self::is_wan(hfq, prefix) {
            return Ok(None);
        }
        let mut steps = vec![WanStep::Conv(wan_conv(hfq, &format!("{prefix}.conv_in"))?)];
        // A flat list mixing residual blocks and downsamplers.
        for block in (0..).map(|n| format!("{prefix}.down_blocks.{n}")) {
            let resnet = format!("{block}.conv1.weight");
            steps.push(if hfq.find_tensor_info(&resnet).is_some() {
                WanStep::Resnet(WanResnetBlock::from_hfq(hfq, &block)?)
            } else if let Some(conv) = wan_resample_conv(hfq, &block)? {
                WanStep::Conv(wan_downsample(conv))
            } else {
                break;
            });
        }
        steps.extend(mid_steps(hfq, prefix)?);
        let norm = WanRmsNorm::from_hfq(hfq, &format!("{prefix}.norm_out.gamma"))?;
        steps.push(WanStep::NormSilu(norm));
        steps.push(WanStep::Conv(wan_conv(hfq, &format!("{prefix}.conv_out"))?));
        steps.push(WanStep::Conv(wan_conv(hfq, "vae/tensors/quant_conv")?));
        Ok(Some(Self { steps }))
    }

    pub(crate) fn forward(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let mut hidden = input.clone();
        for step in &self.steps {
            hidden = match step {
                WanStep::Conv(conv) => conv.forward(&hidden)?,
                WanStep::Resnet(resnet) => resnet.forward(&hidden)?,
                WanStep::Attention(attention) => attention.forward(&hidden)?,
                WanStep::Upsample(conv) => conv.forward(&upsample_nearest2d_nchw(&hidden, 2)?)?,
                WanStep::NormSilu(norm) => norm.forward(&hidden, true)?,
            };
        }
        Ok(hidden)
    }

    /// `forward` on the device when the context has one, else on the host.
    pub(crate) fn forward_with_runtime_context(
        &self,
        input: &CpuTensor,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        if runtime_context.rocm_device_id().is_none() {
            return self.forward(input);
        }
        runtime_context.with_rocm_gpu_weighted(|gpu, cache| {
            gpu.bind_thread()
                .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
            let mut hidden = gpu
                .upload_f32(&input.data, &input.shape)
                .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
            for step in &self.steps {
                let next = match step {
                    WanStep::Conv(conv) => conv.forward_resident(&hidden, gpu, cache)?,
                    WanStep::Resnet(resnet) => resnet.forward_resident(&hidden, gpu, cache)?,
                    WanStep::Attention(block) => block.forward_resident(&hidden, gpu, cache)?,
                    WanStep::Upsample(conv) => {
                        let large = upsample_nearest2d_nchw_resident(gpu, &hidden, 2)?;
                        let next = conv.forward_resident(&large, gpu, cache)?;
                        free_resident(gpu, large)?;
                        next
                    }
                    WanStep::NormSilu(norm) => norm.forward_resident(&hidden, true, gpu, cache)?,
                };
                free_resident(gpu, std::mem::replace(&mut hidden, next))?;
            }
            let output = download_resident(gpu, &hidden)?;
            free_resident(gpu, hidden)?;
            Ok(output)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_frame_uses_the_last_temporal_tap() {
        let weight = CpuTensor {
            shape: vec![2, 1, 3, 1, 1],
            data: vec![5.0, 7.0, 11.0, 1.0, 2.0, 3.0],
        };
        let weight = wan_last_tap(weight).unwrap();
        assert_eq!(weight.shape, [2, 1, 1, 1]);
        assert_eq!(weight.data, [11.0, 3.0]);
    }

    #[test]
    fn rms_norm_runs_over_channels_and_matches_the_device() {
        // Position 0 holds channels [3, 4], position 1 [6, 8].
        let input = CpuTensor {
            shape: vec![1, 2, 1, 2],
            data: vec![3.0, 6.0, 4.0, 8.0],
        };
        let norm = WanRmsNorm {
            gamma: CpuTensor {
                shape: vec![2],
                data: vec![2.0, 0.5],
            },
        };
        let out = norm.forward(&input, false).unwrap();
        let want = [3.0 * 2.0, 6.0 * 2.0, 4.0 * 0.5, 8.0 * 0.5];
        let rms = [12.5f32.sqrt(), 50.0f32.sqrt()];
        for (i, value) in out.data.iter().enumerate() {
            assert!((value - want[i] / rms[i % 2]).abs() < 1e-5);
        }
        let Ok(mut gpu) = hipfire_rdna::Gpu::init_with_device(0) else {
            return;
        };
        let mut cache = RocmWeightCache::default();
        let x = gpu.upload_f32(&input.data, &input.shape).unwrap();
        for silu in [false, true] {
            let host = norm.forward(&input, silu).unwrap();
            let y = norm
                .forward_resident(&x, silu, &mut gpu, &mut cache)
                .unwrap();
            let device = download_resident(&mut gpu, &y).unwrap();
            for (a, b) in device.data.iter().zip(&host.data) {
                assert!((a - b).abs() < 1e-5, "{a} {b}");
            }
        }
    }
}
