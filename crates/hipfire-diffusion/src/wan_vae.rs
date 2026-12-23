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

/// `wan_conv` keeping only the first three output channels: the RGB of an RGBA
/// decoder (Qwen-Image-2.1). The alpha plane is not composited, just dropped.
fn wan_conv_rgb(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Conv2dLayer> {
    let mut conv = wan_conv(hfq, prefix)?;
    if conv_channels(hfq, prefix, 0)? == 4 {
        let mut weight = wan_last_tap(cpu_tensor_from_hfq(hfq, &format!("{prefix}.weight"))?)?;
        weight.data.truncate(weight.data.len() / 4 * 3);
        weight.shape[0] = 3;
        conv.weight = weight.into();
        if let Some(bias) = conv.bias.as_mut() {
            bias.data.truncate(3);
            bias.shape = vec![3];
        }
    }
    Ok(conv)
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

/// The weightless shortcut of a residual block (Qwen-Image-2.1's VAE): `DupUp3D`
/// (channels to space, decoder) or `AvgDown3D` (space to channels, encoder),
/// for one frame. Added to the block's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WanShuffle {
    up: bool,
    in_c: usize,
    out_c: usize,
    ft: usize,
    fs: usize,
}

impl WanShuffle {
    fn factor(&self) -> usize {
        self.ft * self.fs * self.fs
    }

    /// `DupUp`'s channel repeats or `AvgDown`'s group size.
    fn count(&self) -> DiffusionResult<usize> {
        let (num, den) = if self.up {
            (self.out_c * self.factor(), self.in_c)
        } else {
            (self.in_c * self.factor(), self.out_c)
        };
        if den == 0 || num % den != 0 {
            return Err(DiffusionError::InvalidMetadata(format!(
                "Wan VAE shortcut {self:?} does not divide evenly"
            )));
        }
        Ok(num / den)
    }

    fn out_dims(&self, skip: &[usize]) -> DiffusionResult<[usize; 4]> {
        let [b, c, h, w] = <[usize; 4]>::try_from(skip).map_err(|_| {
            DiffusionError::InvalidMetadata(format!("Wan VAE shortcut input {skip:?}"))
        })?;
        if c != self.in_c || (!self.up && (h % self.fs != 0 || w % self.fs != 0)) {
            return Err(DiffusionError::InvalidMetadata(format!(
                "Wan VAE shortcut {self:?} got input {skip:?}"
            )));
        }
        Ok(if self.up {
            [b, self.out_c, h * self.fs, w * self.fs]
        } else {
            [b, self.out_c, h / self.fs, w / self.fs]
        })
    }

    /// `output += shortcut(skip)` on the host, the reference for the kernels.
    fn add_into(&self, skip: &CpuTensor, output: &mut CpuTensor) -> DiffusionResult<()> {
        let [b_n, out_c, out_h, out_w] = self.out_dims(&skip.shape)?;
        if output.shape != [b_n, out_c, out_h, out_w] {
            return Err(DiffusionError::InvalidMetadata(format!(
                "Wan VAE shortcut output {:?} != {:?}",
                output.shape,
                [b_n, out_c, out_h, out_w]
            )));
        }
        let (in_h, in_w) = (skip.shape[2], skip.shape[3]);
        let (ft, fs, ss) = (self.ft, self.fs, self.fs * self.fs);
        let count = self.count()?;
        let at =
            |b: usize, c: usize, y: usize, x: usize| ((b * self.in_c + c) * in_h + y) * in_w + x;
        for (idx, out) in output.data.iter_mut().enumerate() {
            let (x, y) = (idx % out_w, idx / out_w % out_h);
            let (o, b) = (idx / (out_w * out_h) % out_c, idx / (out_w * out_h * out_c));
            *out += if self.up {
                let j = o * self.factor() + (ft - 1) * ss + (y % fs) * fs + x % fs;
                skip.data[at(b, j / count, y / fs, x / fs)]
            } else {
                (0..count)
                    .map(|k| o * count + k)
                    .filter(|j| j % self.factor() / ss == ft - 1)
                    .map(|j| {
                        let s = j % ss;
                        skip.data[at(b, j / self.factor(), y * fs + s / fs, x * fs + s % fs)]
                    })
                    .sum::<f32>()
                    / count as f32
            };
        }
        Ok(())
    }

    fn add_into_resident(
        &self,
        gpu: &mut hipfire_rdna::Gpu,
        skip: &hipfire_rdna::GpuTensor,
        output: &hipfire_rdna::GpuTensor,
    ) -> DiffusionResult<()> {
        let dims = self.out_dims(&skip.shape)?;
        if output.shape != dims {
            return Err(DiffusionError::InvalidMetadata(format!(
                "Wan VAE shortcut output {:?} != {dims:?}",
                output.shape
            )));
        }
        let total = checked_shape_elements("Wan VAE shortcut", &dims)?;
        let name = if self.up {
            "diffusion_wan_dup_up_add_f32"
        } else {
            "diffusion_wan_avg_down_add_f32"
        };
        let mut kernargs = hip_bridge::KernargBlob::new();
        kernargs.push_ptr(skip.buf.as_ptr());
        kernargs.push_ptr(output.buf.as_ptr());
        for (what, value) in [
            ("total", total),
            ("out_c", self.out_c),
            ("in_c", self.in_c),
            ("out_h", dims[2]),
            ("out_w", dims[3]),
            ("ft", self.ft),
            ("fs", self.fs),
            ("count", self.count()?),
        ] {
            kernargs.push_i32(i32_kernel_dim(what, value)?);
        }
        kernargs.pad_to(16);
        ensure_and_launch_diffusion_kernel(
            gpu,
            "diffusion_wan_shuffle_f32",
            DIFFUSION_WAN_SHUFFLE_HIP_SRC,
            name,
            [((total as u32).saturating_add(255)) / 256, 1, 1],
            [256, 1, 1],
            0,
            &mut kernargs,
        )
    }
}

fn unsaved_shortcut() -> DiffusionError {
    DiffusionError::InvalidMetadata("Wan VAE shortcut without a saved input".to_string())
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
    /// Keep the current activation as the next `Shortcut`'s input.
    Save,
    Shortcut(WanShuffle),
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

/// Channel count of a conv weight: `[O, I, ...]`, `axis` 0 or 1.
fn conv_channels(hfq: &HfqFile, conv: &str, axis: usize) -> DiffusionResult<usize> {
    hfq.find_tensor_info(&format!("{conv}.weight"))
        .and_then(|info| info.shape.get(axis))
        .map(|&c| c as usize)
        .ok_or_else(|| DiffusionError::InvalidMetadata(format!("missing Wan VAE conv {conv}")))
}

/// Qwen-Image-2.1's residual up (decoder) or down (encoder) blocks: resnets,
/// the resampler, plus a weightless `DupUp`/`AvgDown` shortcut from the block
/// input. A temporal resampler (one with a `time_conv`) means a shortcut with
/// `ft = 2`; the `time_conv` itself does nothing for one frame.
fn residual_blocks(hfq: &HfqFile, prefix: &str, up: bool) -> DiffusionResult<Vec<WanStep>> {
    let has = |entry: &str| hfq.find_tensor_info(&format!("{entry}.weight")).is_some();
    let (kind, resampler) = if up {
        ("up_blocks", "upsampler")
    } else {
        ("down_blocks", "downsampler")
    };
    let mut steps = Vec::new();
    for block in (0..).map(|n| format!("{prefix}.{kind}.{n}")) {
        let resnets: Vec<String> = (0..)
            .map(|r| format!("{block}.resnets.{r}"))
            .take_while(|resnet| has(&format!("{resnet}.conv1")))
            .collect();
        let (Some(first), Some(last)) = (resnets.first(), resnets.last()) else {
            break;
        };
        let resample = format!("{block}.{resampler}");
        let conv = wan_resample_conv(hfq, &resample)?;
        // The decoder's last block has no shortcut; every encoder block has one,
        // the last an identity (`fs = ft = 1`).
        let shortcut = (!up || conv.is_some()).then(|| -> DiffusionResult<WanShuffle> {
            Ok(WanShuffle {
                up,
                in_c: conv_channels(hfq, &format!("{first}.conv1"), 1)?,
                out_c: conv_channels(hfq, &format!("{last}.conv2"), 0)?,
                ft: if has(&format!("{resample}.time_conv")) {
                    2
                } else {
                    1
                },
                fs: if conv.is_some() { 2 } else { 1 },
            })
        });
        if shortcut.is_some() {
            steps.push(WanStep::Save);
        }
        for resnet in &resnets {
            steps.push(WanStep::Resnet(WanResnetBlock::from_hfq(hfq, resnet)?));
        }
        steps.extend(conv.map(|conv| match up {
            true => WanStep::Upsample(conv),
            false => WanStep::Conv(wan_downsample(conv)),
        }));
        steps.extend(shortcut.transpose()?.map(WanStep::Shortcut));
    }
    if steps.is_empty() {
        return Err(DiffusionError::InvalidMetadata(format!(
            "residual Wan VAE {prefix} has no {kind}"
        )));
    }
    Ok(steps)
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
    /// Append an opaque (`+1`) alpha channel to RGB input.
    alpha_in: bool,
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
        if has(&format!("{prefix}.up_blocks.0.upsampler.resample.1")) {
            steps.extend(residual_blocks(hfq, prefix, true)?);
        }
        for block in (0..)
            .map(|n| format!("{prefix}.up_blocks.{n}"))
            .take_while(|_| !has(&format!("{prefix}.up_blocks.0.upsampler.resample.1")))
        {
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
        steps.push(WanStep::Conv(wan_conv_rgb(
            hfq,
            &format!("{prefix}.conv_out"),
        )?));
        Ok(Some(Self {
            steps,
            alpha_in: false,
        }))
    }

    pub(crate) fn encoder(hfq: &HfqFile, prefix: &str) -> DiffusionResult<Option<Self>> {
        if !Self::is_wan(hfq, prefix) {
            return Ok(None);
        }
        let mut steps = vec![WanStep::Conv(wan_conv(hfq, &format!("{prefix}.conv_in"))?)];
        let residual = hfq
            .find_tensor_info(&format!("{prefix}.down_blocks.0.resnets.0.conv1.weight"))
            .is_some();
        if residual {
            steps.extend(residual_blocks(hfq, prefix, false)?);
        }
        // A flat list mixing residual blocks and downsamplers.
        for block in (0..)
            .map(|n| format!("{prefix}.down_blocks.{n}"))
            .take_while(|_| !residual)
        {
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
        Ok(Some(Self {
            steps,
            // Qwen-Image-2.1 encodes RGBA; an RGB image is opaque.
            alpha_in: conv_channels(hfq, &format!("{prefix}.conv_in"), 1)? == 4,
        }))
    }

    /// The input as the first conv expects it (see `alpha_in`).
    fn prepare_input(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        if !self.alpha_in {
            return Ok(input.clone());
        }
        let [batch, channels, height, width] = shape4(input)?;
        if channels != 3 {
            return Err(DiffusionError::InvalidRequest(format!(
                "RGBA Wan VAE encoder takes RGB input, got {channels} channels"
            )));
        }
        let plane = 3 * height * width;
        let mut data = Vec::with_capacity(batch * (plane + height * width));
        for image in input.data.chunks_exact(plane) {
            data.extend_from_slice(image);
            data.extend(std::iter::repeat_n(1.0f32, height * width));
        }
        Ok(CpuTensor {
            shape: vec![batch, 4, height, width],
            data,
        })
    }

    pub(crate) fn forward(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let mut hidden = self.prepare_input(input)?;
        let mut saved = None;
        for step in &self.steps {
            hidden = match step {
                WanStep::Save => {
                    saved = Some(hidden.clone());
                    continue;
                }
                WanStep::Shortcut(shuffle) => {
                    let skip = saved.take().ok_or_else(unsaved_shortcut)?;
                    shuffle.add_into(&skip, &mut hidden)?;
                    continue;
                }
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
            let input = self.prepare_input(input)?;
            let mut hidden = gpu
                .upload_f32(&input.data, &input.shape)
                .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
            let mut saved = None;
            let mut keep = false;
            for step in &self.steps {
                let next = match step {
                    WanStep::Save => {
                        keep = true;
                        continue;
                    }
                    WanStep::Shortcut(shuffle) => {
                        let skip = saved.take().ok_or_else(unsaved_shortcut)?;
                        shuffle.add_into_resident(gpu, &skip, &hidden)?;
                        free_resident(gpu, skip)?;
                        continue;
                    }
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
                let previous = std::mem::replace(&mut hidden, next);
                if std::mem::take(&mut keep) {
                    saved = Some(previous);
                } else {
                    free_resident(gpu, previous)?;
                }
            }
            if let Some(skip) = saved {
                free_resident(gpu, skip)?;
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
    #[test]
    fn residual_shortcuts_follow_the_reference_layout_and_match_the_device() {
        let skip = |c: usize, h: usize, w: usize| CpuTensor {
            shape: vec![1, c, h, w],
            data: (0..c * h * w).map(|i| (i as f32 * 0.37).sin()).collect(),
        };
        let run = |shuffle: WanShuffle, input: &CpuTensor| {
            let dims = shuffle.out_dims(&input.shape).unwrap();
            let mut out = CpuTensor::zeros(&dims);
            shuffle.add_into(input, &mut out).unwrap();
            out
        };
        let at = |t: &CpuTensor, c: usize, y: usize, x: usize| {
            t.data[(c * t.shape[2] + y) * t.shape[3] + x]
        };
        // DupUp 3D (ft 2): output channel o reads input channel 2o+1.
        let dup3 = WanShuffle {
            up: true,
            in_c: 4,
            out_c: 2,
            ft: 2,
            fs: 2,
        };
        let x = skip(4, 2, 3);
        let out = run(dup3, &x);
        assert_eq!(out.shape, [1, 2, 4, 6]);
        for (o, y, xx) in [(0, 0, 0), (1, 3, 5), (0, 2, 1)] {
            assert_eq!(at(&out, o, y, xx), at(&x, 2 * o + 1, y / 2, xx / 2));
        }
        // DupUp 2D (ft 1): channel 2o + row parity.
        let dup2 = WanShuffle {
            up: true,
            in_c: 4,
            out_c: 2,
            ft: 1,
            fs: 2,
        };
        let out = run(dup2, &x);
        for (o, y, xx) in [(0, 0, 0), (1, 3, 5), (0, 1, 4)] {
            assert_eq!(at(&out, o, y, xx), at(&x, 2 * o + y % 2, y / 2, xx / 2));
        }
        // AvgDown 3D: even channels are the zero pad frame, odd ones a 2x2 mean.
        let avg3 = WanShuffle {
            up: false,
            in_c: 2,
            out_c: 4,
            ft: 2,
            fs: 2,
        };
        let x = skip(2, 4, 6);
        let out = run(avg3, &x);
        assert_eq!(out.shape, [1, 4, 2, 3]);
        for (o, y, xx) in [(0, 0, 0), (1, 1, 2), (3, 0, 1)] {
            let mean = (0..4)
                .map(|s| at(&x, o / 2, 2 * y + s / 2, 2 * xx + s % 2))
                .sum::<f32>()
                / 4.0;
            let want = if o % 2 == 0 { 0.0 } else { mean };
            assert!((at(&out, o, y, xx) - want).abs() < 1e-6);
        }
        let identity = WanShuffle {
            up: false,
            in_c: 3,
            out_c: 3,
            ft: 1,
            fs: 1,
        };
        let x = skip(3, 2, 2);
        assert_eq!(run(identity, &x).data, x.data);

        let Ok(mut gpu) = hipfire_rdna::Gpu::init_with_device(0) else {
            return;
        };
        let cases = [
            (dup3, skip(4, 3, 5)),
            (dup2, skip(4, 3, 5)),
            (avg3, skip(2, 6, 10)),
            (
                WanShuffle {
                    up: false,
                    in_c: 4,
                    out_c: 4,
                    ft: 1,
                    fs: 2,
                },
                skip(4, 6, 4),
            ),
            (identity, skip(3, 2, 2)),
        ];
        for (shuffle, input) in cases {
            let mut host = CpuTensor::zeros(&shuffle.out_dims(&input.shape).unwrap());
            host.data
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = i as f32 * 0.01);
            let base = host.clone();
            shuffle.add_into(&input, &mut host).unwrap();
            let skip_gpu = gpu.upload_f32(&input.data, &input.shape).unwrap();
            let out_gpu = gpu.upload_f32(&base.data, &base.shape).unwrap();
            shuffle
                .add_into_resident(&mut gpu, &skip_gpu, &out_gpu)
                .unwrap();
            let device = download_resident(&mut gpu, &out_gpu).unwrap();
            for (a, b) in device.data.iter().zip(&host.data) {
                assert!((a - b).abs() < 1e-5, "{shuffle:?}: {a} {b}");
            }
        }
    }
}
