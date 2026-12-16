// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Native VAE encoder/decoder: attention/resnet blocks, moments-to-latents
//! sampling, latent-space (de)normalization, and image<->latent conversion.

use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct VaeAttentionBlock {
    pub norm: GroupNormLayer,
    pub attention: AttentionLayer,
}

impl VaeAttentionBlock {
    pub fn from_hfq(hfq: &HfqFile, prefix: &str, groups: usize, eps: f32) -> DiffusionResult<Self> {
        Ok(Self {
            norm: GroupNormLayer::from_hfq(
                hfq,
                &format!("{prefix}.group_norm.weight"),
                &format!("{prefix}.group_norm.bias"),
                groups,
                eps,
            )?,
            attention: AttentionLayer::from_hfq(hfq, prefix, 1)?,
        })
    }

    pub fn forward(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        self.forward_with_runtime_options(input, DiffusionGenerationRuntimeOptions::default())
    }

    pub(crate) fn forward_with_runtime_options(
        &self,
        input: &CpuTensor,
        runtime_options: DiffusionGenerationRuntimeOptions,
    ) -> DiffusionResult<CpuTensor> {
        let mut runtime_context = DiffusionGenerationRuntimeContext::new(runtime_options);
        self.forward_with_runtime_context(input, &mut runtime_context)
    }

    pub(crate) fn forward_with_runtime_context(
        &self,
        input: &CpuTensor,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        let residual = input.clone();
        let [batch, channels, height, width] = shape4(input)?;
        let hidden = self
            .norm
            .forward_with_runtime_context(input, runtime_context)?;
        let hidden = nchw_to_bsc_with_runtime_context(&hidden, runtime_context)?;
        let hidden = self
            .attention
            .forward_with_runtime_context(&hidden, None, runtime_context)?;
        let hidden = bsc_to_nchw_with_runtime_context(
            &hidden,
            batch,
            channels,
            height,
            width,
            runtime_context,
        )?;
        tensor_add_with_runtime_context(&hidden, &residual, runtime_context)
    }

    /// Phase 1b device-resident VAE self-attention block. Borrows the resident
    /// `input` (the caller owns it) and returns a resident output.
    pub(crate) fn forward_resident(
        &self,
        input: &hipfire_rdna::GpuTensor,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        let (batch, channels, height, width) = match input.shape.as_slice() {
            [b, c, h, w] => (*b, *c, *h, *w),
            other => {
                return Err(DiffusionError::InvalidMetadata(format!(
                    "VAE attention expected a 4D NCHW tensor, got shape {other:?}"
                )))
            }
        };
        let normed = self.norm.forward_resident(input, gpu, cache)?;
        let bsc = nchw_to_bsc_resident(gpu, &normed)?;
        free_resident(gpu, normed)?;
        let attended = self.attention.forward_resident(&bsc, None, gpu, cache)?;
        free_resident(gpu, bsc)?;
        let back = bsc_to_nchw_resident(gpu, &attended, batch, channels, height, width)?;
        free_resident(gpu, attended)?;
        let out = tensor_add_resident(gpu, &back, input)?;
        free_resident(gpu, back)?;
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VaeEncoderDownBlock {
    pub resnets: Vec<ResnetBlock2D>,
    pub downsampler: Option<Conv2dLayer>,
}

impl VaeEncoderDownBlock {
    pub fn from_hfq(hfq: &HfqFile, block_idx: usize, groups: usize) -> DiffusionResult<Self> {
        let prefix = format!("vae/tensors/encoder.down_blocks.{block_idx}");
        let mut resnets = Vec::new();
        for layer_idx in 0.. {
            let resnet_prefix = format!("{prefix}.resnets.{layer_idx}");
            if hfq
                .find_tensor_info(&format!("{resnet_prefix}.norm1.weight"))
                .is_none()
            {
                break;
            }
            resnets.push(ResnetBlock2D::from_hfq(hfq, &resnet_prefix, groups)?);
        }
        if resnets.is_empty() {
            return Err(DiffusionError::InvalidMetadata(format!(
                "VAE encoder down block {block_idx} has no resnets"
            )));
        }
        let down_weight = format!("{prefix}.downsamplers.0.conv.weight");
        let down_bias = format!("{prefix}.downsamplers.0.conv.bias");
        let downsampler = if hfq.find_tensor_info(&down_weight).is_some() {
            Some(Conv2dLayer {
                pad_end: 1,
                ..Conv2dLayer::from_hfq_with_stride(hfq, &down_weight, Some(&down_bias), 0, 2)?
            })
        } else {
            None
        };
        Ok(Self {
            resnets,
            downsampler,
        })
    }

    pub fn forward(&self, hidden: CpuTensor) -> DiffusionResult<CpuTensor> {
        self.forward_with_runtime_options(hidden, DiffusionGenerationRuntimeOptions::default())
    }

    pub(crate) fn forward_with_runtime_options(
        &self,
        hidden: CpuTensor,
        runtime_options: DiffusionGenerationRuntimeOptions,
    ) -> DiffusionResult<CpuTensor> {
        let mut runtime_context = DiffusionGenerationRuntimeContext::new(runtime_options);
        self.forward_with_runtime_context(hidden, &mut runtime_context)
    }

    pub(crate) fn forward_with_runtime_context(
        &self,
        mut hidden: CpuTensor,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        for resnet in &self.resnets {
            hidden = resnet.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        if let Some(downsampler) = &self.downsampler {
            hidden = downsampler.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        Ok(hidden)
    }

    /// Device-resident down block. Takes ownership of `hidden`.
    fn forward_resident(
        &self,
        mut hidden: hipfire_rdna::GpuTensor,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        for resnet in &self.resnets {
            let next = resnet.forward_resident(&hidden, gpu, cache)?;
            free_resident(gpu, std::mem::replace(&mut hidden, next))?;
        }
        if let Some(downsampler) = &self.downsampler {
            let next = downsampler.forward_resident(&hidden, gpu, cache)?;
            free_resident(gpu, std::mem::replace(&mut hidden, next))?;
        }
        Ok(hidden)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeVaeEncoder {
    pub conv_in: Option<Conv2dLayer>,
    pub down_blocks: Vec<VaeEncoderDownBlock>,
    pub mid_resnet_0: Option<ResnetBlock2D>,
    pub mid_attention: Option<VaeAttentionBlock>,
    pub mid_resnet_1: Option<ResnetBlock2D>,
    pub conv_norm_out: Option<GroupNormLayer>,
    pub conv_out: Option<Conv2dLayer>,
    pub quant_conv: Option<Conv2dLayer>,
    // Wan / Qwen-Image (`AutoencoderKLQwenImage`) encoder: 3D causal convs +
    // RMSNorm, a distinct encode path. When present the SD body is unused.
    wan_encoder: Option<WanImageCoder>,
    latent_norm: VaeLatentNorm,
    // FLUX.2 (`AutoencoderKLFlux2`): patchify + BatchNorm the encoder output into
    // the packed latent the DiT consumes. Symmetric to the decoder's patch norm.
    flux2_patch_norm: Option<Flux2VaePatchNorm>,
}

impl NativeVaeEncoder {
    pub fn from_hfq(hfq: &HfqFile, config: &VaeConfig) -> DiffusionResult<Self> {
        let groups = config.norm_num_groups.unwrap_or(32);
        let eps = config.norm_eps.unwrap_or(1e-6);
        // Wan / Qwen-Image encoder takes a distinct path; the SD body is skipped.
        if let Some(wan) = WanImageCoder::encoder(hfq, "vae/tensors/encoder")? {
            return Ok(Self {
                conv_in: None,
                down_blocks: Vec::new(),
                mid_resnet_0: None,
                mid_attention: None,
                mid_resnet_1: None,
                conv_norm_out: None,
                conv_out: None,
                quant_conv: None,
                wan_encoder: Some(wan),
                latent_norm: VaeLatentNorm::from_config(config)?,
                flux2_patch_norm: None,
            });
        }
        let block_count = config
            .down_block_types
            .len()
            .max(config.block_out_channels.len());
        if block_count == 0 {
            return Err(DiffusionError::InvalidMetadata(
                "VAE encoder config has no down blocks".to_string(),
            ));
        }
        let mut down_blocks = Vec::new();
        for block_idx in 0..block_count {
            down_blocks.push(VaeEncoderDownBlock::from_hfq(hfq, block_idx, groups)?);
        }
        let mid_resnet_0_prefix = "vae/tensors/encoder.mid_block.resnets.0";
        let mid_resnet_0 = if hfq
            .find_tensor_info(&format!("{mid_resnet_0_prefix}.norm1.weight"))
            .is_some()
        {
            Some(ResnetBlock2D::from_hfq(hfq, mid_resnet_0_prefix, groups)?)
        } else {
            None
        };
        let mid_attention_prefix = "vae/tensors/encoder.mid_block.attentions.0";
        let mid_attention = if hfq
            .find_tensor_info(&format!("{mid_attention_prefix}.group_norm.weight"))
            .is_some()
        {
            Some(VaeAttentionBlock::from_hfq(
                hfq,
                mid_attention_prefix,
                groups,
                eps,
            )?)
        } else {
            None
        };
        let mid_resnet_1_prefix = "vae/tensors/encoder.mid_block.resnets.1";
        let mid_resnet_1 = if hfq
            .find_tensor_info(&format!("{mid_resnet_1_prefix}.norm1.weight"))
            .is_some()
        {
            Some(ResnetBlock2D::from_hfq(hfq, mid_resnet_1_prefix, groups)?)
        } else {
            None
        };
        let quant_conv = if hfq
            .find_tensor_info("vae/tensors/quant_conv.weight")
            .is_some()
        {
            Some(Conv2dLayer::from_hfq(
                hfq,
                "vae/tensors/quant_conv.weight",
                Some("vae/tensors/quant_conv.bias"),
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv_in: Some(Conv2dLayer::from_hfq(
                hfq,
                "vae/tensors/encoder.conv_in.weight",
                Some("vae/tensors/encoder.conv_in.bias"),
                1,
            )?),
            down_blocks,
            mid_resnet_0,
            mid_attention,
            mid_resnet_1,
            conv_norm_out: Some(GroupNormLayer::from_hfq(
                hfq,
                "vae/tensors/encoder.conv_norm_out.weight",
                "vae/tensors/encoder.conv_norm_out.bias",
                groups,
                eps,
            )?),
            conv_out: Some(Conv2dLayer::from_hfq(
                hfq,
                "vae/tensors/encoder.conv_out.weight",
                Some("vae/tensors/encoder.conv_out.bias"),
                1,
            )?),
            quant_conv,
            wan_encoder: None,
            latent_norm: VaeLatentNorm::from_config(config)?,
            flux2_patch_norm: Flux2VaePatchNorm::from_hfq(hfq, config)?,
        })
    }

    pub fn encode_tensor_moments(&self, image: &CpuTensor) -> DiffusionResult<CpuTensor> {
        self.encode_tensor_moments_with_runtime_options(
            image,
            DiffusionGenerationRuntimeOptions::default(),
        )
    }

    pub(crate) fn encode_tensor_moments_with_runtime_options(
        &self,
        image: &CpuTensor,
        runtime_options: DiffusionGenerationRuntimeOptions,
    ) -> DiffusionResult<CpuTensor> {
        let mut runtime_context = DiffusionGenerationRuntimeContext::new(runtime_options);
        self.encode_tensor_moments_with_runtime_context(image, &mut runtime_context)
    }

    pub(crate) fn encode_tensor_moments_with_runtime_context(
        &self,
        image: &CpuTensor,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        if let Some(wan) = &self.wan_encoder {
            return wan.forward_with_runtime_context(image, runtime_context);
        }
        let conv_in = self.conv_in.as_ref().ok_or_else(|| {
            DiffusionError::InvalidMetadata("VAE encoder conv_in missing".to_string())
        })?;
        let conv_norm_out = self.conv_norm_out.as_ref().ok_or_else(|| {
            DiffusionError::InvalidMetadata("VAE encoder conv_norm_out missing".to_string())
        })?;
        let conv_out = self.conv_out.as_ref().ok_or_else(|| {
            DiffusionError::InvalidMetadata("VAE encoder conv_out missing".to_string())
        })?;
        if runtime_context.rocm_device_id().is_some() {
            return runtime_context.with_rocm_gpu_weighted(|gpu, cache| {
                let input = gpu
                    .upload_f32(&image.data, &image.shape)
                    .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
                let mut hidden = conv_in.forward_resident(&input, gpu, cache)?;
                free_resident(gpu, input)?;
                for block in &self.down_blocks {
                    hidden = block.forward_resident(hidden, gpu, cache)?;
                }
                if let Some(resnet) = &self.mid_resnet_0 {
                    let next = resnet.forward_resident(&hidden, gpu, cache)?;
                    free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                }
                if let Some(attention) = &self.mid_attention {
                    let next = attention.forward_resident(&hidden, gpu, cache)?;
                    free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                }
                if let Some(resnet) = &self.mid_resnet_1 {
                    let next = resnet.forward_resident(&hidden, gpu, cache)?;
                    free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                }
                let next = conv_norm_out.forward_resident(&hidden, gpu, cache)?;
                free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                let next = silu_resident(gpu, &hidden)?;
                free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                let next = conv_out.forward_resident(&hidden, gpu, cache)?;
                free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                if let Some(quant_conv) = &self.quant_conv {
                    let next = quant_conv.forward_resident(&hidden, gpu, cache)?;
                    free_resident(gpu, std::mem::replace(&mut hidden, next))?;
                }
                let output = download_resident(gpu, &hidden)?;
                free_resident(gpu, hidden)?;
                Ok(output)
            });
        }
        let mut hidden = conv_in.forward_with_runtime_context(image, runtime_context)?;
        for block in &self.down_blocks {
            hidden = block.forward_with_runtime_context(hidden, runtime_context)?;
        }
        if let Some(resnet) = &self.mid_resnet_0 {
            hidden = resnet.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        if let Some(attention) = &self.mid_attention {
            hidden = attention.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        if let Some(resnet) = &self.mid_resnet_1 {
            hidden = resnet.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        hidden = conv_norm_out.forward_with_runtime_context(&hidden, runtime_context)?;
        hidden = silu_with_runtime_context(&hidden, runtime_context)?;
        hidden = conv_out.forward_with_runtime_context(&hidden, runtime_context)?;
        if let Some(quant_conv) = &self.quant_conv {
            hidden = quant_conv.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        Ok(hidden)
    }

    /// FLUX.2 encode: take the distribution mode (mean = first half of the moment
    /// channels), patchify + BatchNorm-normalize into the packed latent the DiT
    /// consumes. Mirrors the reference `mean = chunk(moments)[0]; rearrange(...);
    /// bn.normalize`, and is the inverse of the decoder's `inverse_and_unpatchify`.
    /// Returns `None` when this is not a FLUX.2 VAE (caller falls back to SD).
    fn flux2_moments_to_latents(
        &self,
        moments: &CpuTensor,
    ) -> DiffusionResult<Option<LatentBatch>> {
        let Some(patch_norm) = &self.flux2_patch_norm else {
            return Ok(None);
        };
        let [batch, channels, height, width] = shape4(moments)?;
        let z = channels / 2; // mean occupies the first half
        let mut mean = CpuTensor::zeros(&[batch, z, height, width]);
        for b in 0..batch {
            for c in 0..z {
                for y in 0..height {
                    for x in 0..width {
                        mean.data[((b * z + c) * height + y) * width + x] =
                            moments.data[nchw_idx(b, c, y, x, channels, height, width)];
                    }
                }
            }
        }
        let packed = patch_norm.patchify_and_normalize(&mean)?;
        let [pb, pc, ph, pw] = shape4(&packed)?;
        Ok(Some(LatentBatch {
            batch: pb,
            channels: pc,
            height: ph,
            width: pw,
            data: packed.data,
        }))
    }

    pub fn encode_to_latents(&self, image: &RgbImageBatch) -> DiffusionResult<LatentBatch> {
        let image = rgb_batch_to_vae_tensor(image)?;
        let moments = self.encode_tensor_moments(&image)?;
        if let Some(latents) = self.flux2_moments_to_latents(&moments)? {
            return Ok(latents);
        }
        vae_moments_to_latents(&moments, &self.latent_norm)
    }

    #[cfg(test)]
    pub(crate) fn encode_to_latents_with_runtime_options(
        &self,
        image: &RgbImageBatch,
        runtime_options: DiffusionGenerationRuntimeOptions,
    ) -> DiffusionResult<LatentBatch> {
        let mut runtime_context = DiffusionGenerationRuntimeContext::new(runtime_options);
        self.encode_to_latents_with_runtime_context(image, &mut runtime_context)
    }

    pub(crate) fn encode_to_latents_with_runtime_context(
        &self,
        image: &RgbImageBatch,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<LatentBatch> {
        let image_tensor = rgb_batch_to_vae_tensor_with_runtime_context(image, runtime_context)?;
        let moments =
            self.encode_tensor_moments_with_runtime_context(&image_tensor, runtime_context)?;
        if let Some(latents) = self.flux2_moments_to_latents(&moments)? {
            return Ok(latents);
        }
        vae_moments_to_latents_with_runtime_context(&moments, &self.latent_norm, runtime_context)
    }

    /// Stochastic counterpart of [`encode_to_latents_with_runtime_context`]: sample
    /// from the VAE's diagonal Gaussian using the supplied per-batch `seeds`.
    pub(crate) fn encode_to_latents_sampled_with_runtime_context(
        &self,
        image: &RgbImageBatch,
        seeds: &[i64],
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<LatentBatch> {
        let image_tensor = rgb_batch_to_vae_tensor_with_runtime_context(image, runtime_context)?;
        let moments =
            self.encode_tensor_moments_with_runtime_context(&image_tensor, runtime_context)?;
        // FLUX.2 uses the distribution mode (mean) + patch-norm; the stochastic
        // path does not apply to its BatchNorm-packed latent.
        if let Some(latents) = self.flux2_moments_to_latents(&moments)? {
            let _ = seeds;
            return Ok(latents);
        }
        vae_moments_to_latents_sampled(&moments, &self.latent_norm, seeds)
    }
}

pub(crate) fn vae_moments_to_latents(
    moments: &CpuTensor,
    norm: &VaeLatentNorm,
) -> DiffusionResult<LatentBatch> {
    let [batch, channels, height, width] = shape4(moments)?;
    if channels % 2 != 0 {
        return Err(DiffusionError::InvalidMetadata(format!(
            "VAE encoder moments channel count {channels} is not even"
        )));
    }
    let latent_channels = channels / 2;
    let mut data = Vec::with_capacity(batch * latent_channels * height * width);
    for b in 0..batch {
        for c in 0..latent_channels {
            for y in 0..height {
                for x in 0..width {
                    data.push(moments.data[nchw_idx(b, c, y, x, channels, height, width)]);
                }
            }
        }
    }
    norm.apply_encode(&mut data, latent_channels, height * width)?;
    Ok(LatentBatch {
        batch,
        channels: latent_channels,
        height,
        width,
        data,
    })
}

/// Derive decorrelated per-batch RNG seeds for a specific VAE encode site.
pub(crate) fn vae_encode_seeds(seeds: &[i64], salt: u64) -> Vec<i64> {
    seeds
        .iter()
        .map(|seed| ((*seed as u64) ^ salt) as i64)
        .collect()
}

/// Stochastic VAE encode: sample from the diagonal Gaussian `mean + std * eps`
/// (`std = exp(0.5 * clamp(logvar, -30, 20))`) instead of taking the distribution
/// mode, then apply latent-space normalization. The moments tensor packs the mean
/// in the first half of the channel axis and the log-variance in the second half.
/// Sampling is deterministic given `seeds` and always runs on the CPU (the fused
/// HIP kernel only covers the scalar-scaled mode path).
pub(crate) fn vae_moments_to_latents_sampled(
    moments: &CpuTensor,
    norm: &VaeLatentNorm,
    seeds: &[i64],
) -> DiffusionResult<LatentBatch> {
    let [batch, channels, height, width] = shape4(moments)?;
    if channels % 2 != 0 {
        return Err(DiffusionError::InvalidMetadata(format!(
            "VAE encoder moments channel count {channels} is not even"
        )));
    }
    let latent_channels = channels / 2;
    let plane = height * width;
    let mut data = Vec::with_capacity(batch * latent_channels * plane);
    for b in 0..batch {
        let mut rng = SplitMix64::new(seeds.get(b).copied().unwrap_or(-1) as u64);
        let mut spare: Option<f32> = None;
        for c in 0..latent_channels {
            for y in 0..height {
                for x in 0..width {
                    let mean = moments.data[nchw_idx(b, c, y, x, channels, height, width)];
                    let logvar = moments.data
                        [nchw_idx(b, latent_channels + c, y, x, channels, height, width)];
                    let std = (0.5 * logvar.clamp(-30.0, 20.0)).exp();
                    let noise = match spare.take() {
                        Some(value) => value,
                        None => {
                            let (first, second) = box_muller_pair(&mut rng);
                            spare = Some(second);
                            first
                        }
                    };
                    data.push(mean + std * noise);
                }
            }
        }
    }
    norm.apply_encode(&mut data, latent_channels, plane)?;
    Ok(LatentBatch {
        batch,
        channels: latent_channels,
        height,
        width,
        data,
    })
}

fn rgb_batch_to_vae_tensor_with_runtime_context(
    image: &RgbImageBatch,
    runtime_context: &mut DiffusionGenerationRuntimeContext,
) -> DiffusionResult<CpuTensor> {
    let Some(_device_id) = runtime_context.rocm_device_id() else {
        return rgb_batch_to_vae_tensor(image);
    };
    {
        runtime_context.with_rocm_gpu(|gpu| rgb_batch_to_vae_tensor_hip_on_gpu(gpu, image))
    }
}

fn vae_moments_to_latents_with_runtime_context(
    moments: &CpuTensor,
    norm: &VaeLatentNorm,
    runtime_context: &mut DiffusionGenerationRuntimeContext,
) -> DiffusionResult<LatentBatch> {
    let Some(_device_id) = runtime_context.rocm_device_id() else {
        return vae_moments_to_latents(moments, norm);
    };
    // The fused HIP kernel only applies the scalar scaling factor. Per-channel
    // (Qwen-Image) or shifted (Flux/SD3) normalization falls back to the CPU
    // reference, which is cheap on the small latent tensor.
    if !norm.is_scalar_scale_only() {
        return vae_moments_to_latents(moments, norm);
    }
    {
        runtime_context.with_rocm_gpu(|gpu| {
            vae_moments_to_latents_hip_on_gpu(gpu, moments, norm.scaling_factor)
        })
    }
}

/// Map latents (NCHW) back into VAE input space ahead of decoding. The scalar
/// scale-only case routes through the GPU-capable scale kernel; per-channel or
/// shifted normalization is applied on the CPU.
fn denormalize_decode_latents(
    hidden: &CpuTensor,
    norm: &VaeLatentNorm,
    runtime_context: &mut DiffusionGenerationRuntimeContext,
) -> DiffusionResult<CpuTensor> {
    if norm.is_scalar_scale_only() {
        let scale = norm.scaling_factor.max(f32::MIN_POSITIVE);
        return scale_tensor_with_runtime_context(hidden, scale.recip(), runtime_context);
    }
    let [_, channels, height, width] = shape4(hidden)?;
    let mut data = hidden.data.clone();
    norm.apply_decode(&mut data, channels, height * width)?;
    Ok(CpuTensor {
        shape: hidden.shape.clone(),
        data,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct VaeDecoderUpBlock {
    pub resnets: Vec<ResnetBlock2D>,
    pub upsampler: Option<Conv2dLayer>,
}

impl VaeDecoderUpBlock {
    pub fn from_hfq(hfq: &HfqFile, block_idx: usize, groups: usize) -> DiffusionResult<Self> {
        let prefix = format!("vae/tensors/decoder.up_blocks.{block_idx}");
        let mut resnets = Vec::new();
        for layer_idx in 0.. {
            let resnet_prefix = format!("{prefix}.resnets.{layer_idx}");
            if hfq
                .find_tensor_info(&format!("{resnet_prefix}.norm1.weight"))
                .is_none()
            {
                break;
            }
            resnets.push(ResnetBlock2D::from_hfq(hfq, &resnet_prefix, groups)?);
        }
        if resnets.is_empty() {
            return Err(DiffusionError::InvalidMetadata(format!(
                "VAE decoder up block {block_idx} has no resnets"
            )));
        }
        let up_weight = format!("{prefix}.upsamplers.0.conv.weight");
        let up_bias = format!("{prefix}.upsamplers.0.conv.bias");
        let upsampler = if hfq.find_tensor_info(&up_weight).is_some() {
            Some(Conv2dLayer::from_hfq(hfq, &up_weight, Some(&up_bias), 1)?)
        } else {
            None
        };
        Ok(Self { resnets, upsampler })
    }

    pub fn forward(&self, hidden: CpuTensor) -> DiffusionResult<CpuTensor> {
        self.forward_with_runtime_options(hidden, DiffusionGenerationRuntimeOptions::default())
    }

    pub(crate) fn forward_with_runtime_options(
        &self,
        hidden: CpuTensor,
        runtime_options: DiffusionGenerationRuntimeOptions,
    ) -> DiffusionResult<CpuTensor> {
        let mut runtime_context = DiffusionGenerationRuntimeContext::new(runtime_options);
        self.forward_with_runtime_context(hidden, &mut runtime_context)
    }

    pub(crate) fn forward_with_runtime_context(
        &self,
        mut hidden: CpuTensor,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        for resnet in &self.resnets {
            hidden = resnet.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        if let Some(upsampler) = &self.upsampler {
            hidden = upsample_nearest2d_nchw_with_runtime_context(&hidden, 2, runtime_context)?;
            hidden = upsampler.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        Ok(hidden)
    }

    /// Phase 1b device-resident up block. Takes ownership of the resident
    /// `hidden`, freeing each intermediate as the chain advances.
    pub(crate) fn forward_resident(
        &self,
        mut hidden: hipfire_rdna::GpuTensor,
        gpu: &mut hipfire_rdna::Gpu,
        cache: &mut RocmWeightCache,
    ) -> DiffusionResult<hipfire_rdna::GpuTensor> {
        for resnet in &self.resnets {
            let next = resnet.forward_resident(&hidden, gpu, cache)?;
            free_resident(gpu, hidden)?;
            hidden = next;
        }
        if let Some(upsampler) = &self.upsampler {
            let upsampled = upsample_nearest2d_nchw_resident(gpu, &hidden, 2)?;
            free_resident(gpu, hidden)?;
            let convolved = upsampler.forward_resident(&upsampled, gpu, cache)?;
            free_resident(gpu, upsampled)?;
            hidden = convolved;
        }
        Ok(hidden)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NativeVaeDecoder {
    pub post_quant_conv: Option<Conv2dLayer>,
    // SD (`AutoencoderKL`) decoder body. `None` when the artifact is a Wan /
    // Qwen-Image decoder (`wan_decoder` is used instead).
    pub conv_in: Option<Conv2dLayer>,
    pub mid_resnet_0: Option<ResnetBlock2D>,
    pub mid_attention: Option<VaeAttentionBlock>,
    pub mid_resnet_1: Option<ResnetBlock2D>,
    pub up_blocks: Vec<VaeDecoderUpBlock>,
    pub conv_norm_out: Option<GroupNormLayer>,
    pub conv_out: Option<Conv2dLayer>,
    // Wan / Qwen-Image (`AutoencoderKLQwenImage`) decoder; takes over the whole
    // decode when present.
    wan_decoder: Option<WanImageCoder>,
    latent_norm: VaeLatentNorm,
    flux2_patch_norm: Option<Flux2VaePatchNorm>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Flux2VaePatchNorm {
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
    patch_height: usize,
    patch_width: usize,
    eps: f32,
}

impl Flux2VaePatchNorm {
    pub(crate) fn from_hfq(hfq: &HfqFile, config: &VaeConfig) -> DiffusionResult<Option<Self>> {
        if config.class_name != "AutoencoderKLFlux2" {
            return Ok(None);
        }
        let running_mean = cpu_tensor_from_hfq(hfq, "vae/tensors/bn.running_mean")?.data;
        let running_var = cpu_tensor_from_hfq(hfq, "vae/tensors/bn.running_var")?.data;
        if running_mean.len() != running_var.len() {
            return Err(DiffusionError::InvalidMetadata(format!(
                "FLUX.2 VAE BatchNorm mean/var lengths {}/{} disagree",
                running_mean.len(),
                running_var.len()
            )));
        }
        let (patch_height, patch_width) = match config.patch_size.as_slice() {
            [height, width] if *height > 0 && *width > 0 => (*height, *width),
            _ => {
                return Err(DiffusionError::InvalidMetadata(format!(
                    "FLUX.2 VAE patch_size {:?} must be [height, width]",
                    config.patch_size
                )))
            }
        };
        Ok(Some(Self {
            running_mean,
            running_var,
            patch_height,
            patch_width,
            eps: config.batch_norm_eps.unwrap_or(1e-4),
        }))
    }

    /// Forward: patchify the `[b, channels, H, W]` VAE-encoder output into the
    /// `[b, channels*patch_area, H/ph, W/pw]` packed latent, then BatchNorm-
    /// normalize it — the exact inverse of [`Self::inverse_and_unpatchify`], and
    /// the encode-side complement the reference applies as
    /// `rearrange("c (i pi)(j pj) -> (c pi pj) i j")` then `bn.normalize`.
    pub(crate) fn patchify_and_normalize(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let [batch, channels, in_height, in_width] = shape4(input)?;
        let patch_area = self
            .patch_height
            .checked_mul(self.patch_width)
            .ok_or_else(|| DiffusionError::InvalidMetadata("VAE patch area overflow".into()))?;
        if in_height % self.patch_height != 0 || in_width % self.patch_width != 0 {
            return Err(DiffusionError::InvalidMetadata(format!(
                "FLUX.2 encode latent {in_height}x{in_width} not divisible by patch {}x{}",
                self.patch_height, self.patch_width
            )));
        }
        let packed_channels = channels.checked_mul(patch_area).ok_or_else(|| {
            DiffusionError::InvalidMetadata("FLUX.2 packed channel overflow".into())
        })?;
        if packed_channels != self.running_mean.len() {
            return Err(DiffusionError::InvalidMetadata(format!(
                "FLUX.2 packed latent channels {packed_channels} do not match BatchNorm {}",
                self.running_mean.len()
            )));
        }
        let height = in_height / self.patch_height;
        let width = in_width / self.patch_width;
        let mut output = CpuTensor::zeros(&[batch, packed_channels, height, width]);
        for b in 0..batch {
            for channel in 0..channels {
                for patch_y in 0..self.patch_height {
                    for patch_x in 0..self.patch_width {
                        let packed_channel =
                            (channel * self.patch_height + patch_y) * self.patch_width + patch_x;
                        let scale = (self.running_var[packed_channel] + self.eps).sqrt();
                        let mean = self.running_mean[packed_channel];
                        for y in 0..height {
                            for x in 0..width {
                                let in_y = y * self.patch_height + patch_y;
                                let in_x = x * self.patch_width + patch_x;
                                let src =
                                    ((b * channels + channel) * in_height + in_y) * in_width + in_x;
                                let dst = ((b * packed_channels + packed_channel) * height + y)
                                    * width
                                    + x;
                                output.data[dst] = (input.data[src] - mean) / scale;
                            }
                        }
                    }
                }
            }
        }
        Ok(output)
    }

    pub(crate) fn inverse_and_unpatchify(&self, input: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let [batch, packed_channels, height, width] = shape4(input)?;
        let patch_area = self
            .patch_height
            .checked_mul(self.patch_width)
            .ok_or_else(|| DiffusionError::InvalidMetadata("VAE patch area overflow".into()))?;
        if packed_channels != self.running_mean.len() || packed_channels % patch_area != 0 {
            return Err(DiffusionError::InvalidMetadata(format!(
                "FLUX.2 packed latent channels {packed_channels} do not match BatchNorm {} and patch area {patch_area}",
                self.running_mean.len()
            )));
        }
        let channels = packed_channels / patch_area;
        let out_height = height * self.patch_height;
        let out_width = width * self.patch_width;
        let mut output = CpuTensor::zeros(&[batch, channels, out_height, out_width]);
        for b in 0..batch {
            for channel in 0..channels {
                for patch_y in 0..self.patch_height {
                    for patch_x in 0..self.patch_width {
                        let packed_channel =
                            (channel * self.patch_height + patch_y) * self.patch_width + patch_x;
                        let scale = (self.running_var[packed_channel] + self.eps).sqrt();
                        let mean = self.running_mean[packed_channel];
                        for y in 0..height {
                            for x in 0..width {
                                let src = ((b * packed_channels + packed_channel) * height + y)
                                    * width
                                    + x;
                                let out_y = y * self.patch_height + patch_y;
                                let out_x = x * self.patch_width + patch_x;
                                let dst = ((b * channels + channel) * out_height + out_y)
                                    * out_width
                                    + out_x;
                                output.data[dst] = input.data[src] * scale + mean;
                            }
                        }
                    }
                }
            }
        }
        Ok(output)
    }
}

impl NativeVaeDecoder {
    pub fn from_hfq(hfq: &HfqFile, config: &VaeConfig) -> DiffusionResult<Self> {
        let groups = config.norm_num_groups.unwrap_or(32);
        let eps = config.norm_eps.unwrap_or(1e-6);
        // Wan / Qwen-Image (`AutoencoderKLQwenImage`) decoders use 3D causal convs
        // and RMSNorm rather than the SD `AutoencoderKL` Conv2d/GroupNorm layout,
        // so they take a distinct decode path. Detect and load it here; the SD
        // body below is skipped entirely.
        if let Some(wan) = WanImageCoder::decoder(hfq, "vae/tensors/decoder")? {
            return Ok(Self {
                post_quant_conv: None,
                conv_in: None,
                mid_resnet_0: None,
                mid_attention: None,
                mid_resnet_1: None,
                up_blocks: Vec::new(),
                conv_norm_out: None,
                conv_out: None,
                wan_decoder: Some(wan),
                latent_norm: VaeLatentNorm::from_config(config)?,
                flux2_patch_norm: None,
            });
        }
        let post_quant_conv = if hfq
            .find_tensor_info("vae/tensors/post_quant_conv.weight")
            .is_some()
        {
            Some(Conv2dLayer::from_hfq(
                hfq,
                "vae/tensors/post_quant_conv.weight",
                Some("vae/tensors/post_quant_conv.bias"),
                0,
            )?)
        } else {
            None
        };
        let mid_resnet_0_prefix = "vae/tensors/decoder.mid_block.resnets.0";
        let mid_resnet_0 = if hfq
            .find_tensor_info(&format!("{mid_resnet_0_prefix}.norm1.weight"))
            .is_some()
        {
            Some(ResnetBlock2D::from_hfq(hfq, mid_resnet_0_prefix, groups)?)
        } else {
            None
        };
        let mid_attention_prefix = "vae/tensors/decoder.mid_block.attentions.0";
        let mid_attention = if hfq
            .find_tensor_info(&format!("{mid_attention_prefix}.group_norm.weight"))
            .is_some()
        {
            Some(VaeAttentionBlock::from_hfq(
                hfq,
                mid_attention_prefix,
                groups,
                eps,
            )?)
        } else {
            None
        };
        let mid_resnet_1_prefix = "vae/tensors/decoder.mid_block.resnets.1";
        let mid_resnet_1 = if hfq
            .find_tensor_info(&format!("{mid_resnet_1_prefix}.norm1.weight"))
            .is_some()
        {
            Some(ResnetBlock2D::from_hfq(hfq, mid_resnet_1_prefix, groups)?)
        } else {
            None
        };

        let block_count = config
            .up_block_types
            .len()
            .max(config.block_out_channels.len());
        if block_count == 0 {
            return Err(DiffusionError::InvalidMetadata(
                "VAE decoder config has no up blocks".to_string(),
            ));
        }
        let mut up_blocks = Vec::new();
        for block_idx in 0..block_count {
            up_blocks.push(VaeDecoderUpBlock::from_hfq(hfq, block_idx, groups)?);
        }

        Ok(Self {
            post_quant_conv,
            conv_in: Some(Conv2dLayer::from_hfq(
                hfq,
                "vae/tensors/decoder.conv_in.weight",
                Some("vae/tensors/decoder.conv_in.bias"),
                1,
            )?),
            mid_resnet_0,
            mid_attention,
            mid_resnet_1,
            up_blocks,
            conv_norm_out: Some(GroupNormLayer::from_hfq(
                hfq,
                "vae/tensors/decoder.conv_norm_out.weight",
                "vae/tensors/decoder.conv_norm_out.bias",
                groups,
                eps,
            )?),
            conv_out: Some(Conv2dLayer::from_hfq(
                hfq,
                "vae/tensors/decoder.conv_out.weight",
                Some("vae/tensors/decoder.conv_out.bias"),
                1,
            )?),
            wan_decoder: None,
            latent_norm: VaeLatentNorm::from_config(config)?,
            flux2_patch_norm: Flux2VaePatchNorm::from_hfq(hfq, config)?,
        })
    }

    pub fn decode_latents(&self, latents: &LatentBatch) -> DiffusionResult<CpuTensor> {
        self.decode_latents_with_runtime_options(
            latents,
            DiffusionGenerationRuntimeOptions::default(),
        )
    }

    pub(crate) fn decode_latents_with_runtime_options(
        &self,
        latents: &LatentBatch,
        runtime_options: DiffusionGenerationRuntimeOptions,
    ) -> DiffusionResult<CpuTensor> {
        let mut runtime_context = DiffusionGenerationRuntimeContext::new(runtime_options);
        self.decode_latents_with_runtime_context(latents, &mut runtime_context)
    }

    pub(crate) fn decode_latents_with_runtime_context(
        &self,
        latents: &LatentBatch,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        let mut hidden = latents.as_nchw_tensor();
        hidden = if let Some(flux2) = &self.flux2_patch_norm {
            flux2.inverse_and_unpatchify(&hidden)?
        } else {
            denormalize_decode_latents(&hidden, &self.latent_norm, runtime_context)?
        };
        if let Some(wan) = &self.wan_decoder {
            return wan.forward_with_runtime_context(&hidden, runtime_context);
        }
        // Phase 1b: when a GPU is present, keep the whole decode device-resident —
        // upload once here, run the op chain on-device, download once at the end —
        // instead of round-tripping every activation through the host.
        if runtime_context.rocm_device_id().is_some() {
            return self.decode_latents_resident(hidden, runtime_context);
        }
        if let Some(post_quant_conv) = &self.post_quant_conv {
            hidden = post_quant_conv.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        hidden = self
            .conv_in
            .as_ref()
            .ok_or_else(|| {
                DiffusionError::InvalidMetadata("SD VAE decoder conv_in missing".into())
            })?
            .forward_with_runtime_context(&hidden, runtime_context)?;
        if let Some(resnet) = &self.mid_resnet_0 {
            hidden = resnet.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        if let Some(attention) = &self.mid_attention {
            hidden = attention.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        if let Some(resnet) = &self.mid_resnet_1 {
            hidden = resnet.forward_with_runtime_context(&hidden, runtime_context)?;
        }
        for block in &self.up_blocks {
            hidden = block.forward_with_runtime_context(hidden, runtime_context)?;
        }
        hidden = self
            .conv_norm_out
            .as_ref()
            .ok_or_else(|| {
                DiffusionError::InvalidMetadata("SD VAE decoder conv_norm_out missing".into())
            })?
            .forward_with_runtime_context(&hidden, runtime_context)?;
        hidden = silu_with_runtime_context(&hidden, runtime_context)?;
        self.conv_out
            .as_ref()
            .ok_or_else(|| {
                DiffusionError::InvalidMetadata("SD VAE decoder conv_out missing".into())
            })?
            .forward_with_runtime_context(&hidden, runtime_context)
    }

    /// Phase 1b device-resident decode. `hidden_host` is the denormalized latent
    /// (already on host); it is uploaded once, the full decoder runs with every
    /// activation staying on-device, and only the final RGB-space tensor is
    /// downloaded. Every resident intermediate is freed back to the pool.
    fn decode_latents_resident(
        &self,
        hidden_host: CpuTensor,
        runtime_context: &mut DiffusionGenerationRuntimeContext,
    ) -> DiffusionResult<CpuTensor> {
        runtime_context.with_rocm_gpu_weighted(|gpu, cache| {
            gpu.bind_thread()
                .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
            let mut hidden = gpu
                .upload_f32(&hidden_host.data, &hidden_host.shape)
                .map_err(|error| DiffusionError::BackendUnavailable(error.to_string()))?;
            if let Some(post_quant_conv) = &self.post_quant_conv {
                let next = post_quant_conv.forward_resident(&hidden, gpu, cache)?;
                free_resident(gpu, hidden)?;
                hidden = next;
            }
            let next = self
                .conv_in
                .as_ref()
                .ok_or_else(|| {
                    DiffusionError::InvalidMetadata("SD VAE decoder conv_in missing".into())
                })?
                .forward_resident(&hidden, gpu, cache)?;
            free_resident(gpu, hidden)?;
            hidden = next;
            if let Some(resnet) = &self.mid_resnet_0 {
                let next = resnet.forward_resident(&hidden, gpu, cache)?;
                free_resident(gpu, hidden)?;
                hidden = next;
            }
            if let Some(attention) = &self.mid_attention {
                let next = attention.forward_resident(&hidden, gpu, cache)?;
                free_resident(gpu, hidden)?;
                hidden = next;
            }
            if let Some(resnet) = &self.mid_resnet_1 {
                let next = resnet.forward_resident(&hidden, gpu, cache)?;
                free_resident(gpu, hidden)?;
                hidden = next;
            }
            for block in &self.up_blocks {
                hidden = block.forward_resident(hidden, gpu, cache)?;
            }
            let next = self
                .conv_norm_out
                .as_ref()
                .ok_or_else(|| {
                    DiffusionError::InvalidMetadata("SD VAE decoder conv_norm_out missing".into())
                })?
                .forward_resident(&hidden, gpu, cache)?;
            free_resident(gpu, hidden)?;
            hidden = next;
            let next = silu_resident(gpu, &hidden)?;
            free_resident(gpu, hidden)?;
            hidden = next;
            let next = self
                .conv_out
                .as_ref()
                .ok_or_else(|| {
                    DiffusionError::InvalidMetadata("SD VAE decoder conv_out missing".into())
                })?
                .forward_resident(&hidden, gpu, cache)?;
            free_resident(gpu, hidden)?;
            hidden = next;
            let output = download_resident(gpu, &hidden)?;
            free_resident(gpu, hidden)?;
            Ok(output)
        })
    }

    pub fn decode_to_rgb8(&self, latents: &LatentBatch) -> DiffusionResult<RgbImageBatch> {
        let decoded = self.decode_latents(latents)?;
        rgb_tensor_to_u8(&decoded)
    }
}
