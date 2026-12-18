// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! The sound of an LTX-2.3 clip: latents to a mel spectrogram, that to 16 kHz by one
//! vocoder, and that to 48 kHz by a second one which adds the upper band.
//!
//! It runs once per clip and is small, so the kernels are plain and weights are read
//! from the file when a layer needs them.

use super::*;
use std::path::PathBuf;

/// Samples per second of the result.
pub const AUDIO_RATE: u32 = 48_000;
const LATENT_BINS: usize = 16;
const MEL_BINS: usize = 64;
/// Of the second vocoder's spectrogram of the first one's output.
const HOP: usize = 80;
const WINDOW: usize = 512;
/// 16 kHz to 48 kHz.
const RATIO: usize = 3;
const KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];

#[derive(Debug, Clone)]
pub(super) struct AudioDecoder(pub(super) PathBuf);

struct Pass<'a> {
    gpu: &'a mut Gpu,
    cache: &'a mut RocmWeightCache,
    hfq: HfqFile,
}

impl AudioDecoder {
    /// Interleaved stereo at [`AUDIO_RATE`] from `[1, frames, 128]` latents.
    pub(super) fn decode(
        &self,
        gpu: &mut Gpu,
        cache: &mut RocmWeightCache,
        latents: &CpuTensor,
        progress: VideoProgress,
    ) -> DiffusionResult<Vec<f32>> {
        let hfq =
            HfqFile::open_index_only(&self.0).map_err(|e| DiffusionError::Io(e.to_string()))?;
        let mut pass = Pass { gpu, cache, hfq };
        let mel = pass.spectrogram(latents)?;
        let low = pass.vocode(
            "vocoder/tensors/vocoder",
            &mel,
            &[5, 2, 2, 2, 2, 2],
            progress,
        )?;
        let mel = log_mel(
            &low,
            &pass.read("vocoder/tensors/mel_stft.stft_fn.forward_basis")?,
            &pass.read("vocoder/tensors/mel_stft.mel_basis")?,
        );
        let rates = [6, 5, 2, 2, 2];
        let high = pass.vocode("vocoder/tensors/bwe_generator", &mel, &rates, progress)?;
        let base = resample(&low);
        let samples = high.shape[1].min(base.shape[1]);
        Ok((0..samples)
            .flat_map(|t| {
                let at = |ch: usize| {
                    high.data[ch * high.shape[1] + t] + base.data[ch * base.shape[1] + t]
                };
                [at(0).clamp(-1.0, 1.0), at(1).clamp(-1.0, 1.0)]
            })
            .collect())
    }
}

impl Pass<'_> {
    fn read(&self, name: &str) -> DiffusionResult<CpuTensor> {
        cpu_tensor_from_hfq(&self.hfq, name)
    }

    fn upload(&mut self, tensor: &CpuTensor) -> DiffusionResult<GpuTensor> {
        upload(self.gpu, &tensor.data, &tensor.shape)
    }

    /// `[1, in, height, width]` to `[1, out, out_height, width]`, zeros around, same
    /// width. `above` rows of zeros come first. Consumes its input.
    fn conv(
        &mut self,
        name: &str,
        x: GpuTensor,
        [above, out_height]: [usize; 2],
        dilation: usize,
    ) -> DiffusionResult<GpuTensor> {
        let [_, channels, height, width] = resident_dims4(&x.shape, "LTX audio conv")?;
        let mut weight = self.read(&format!("{name}.weight"))?;
        if weight.shape.len() == 3 {
            weight.shape.insert(2, 1);
        }
        let [out, inputs, kh, kw] = weight.shape[..] else {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{name}: {:?}",
                weight.shape
            )));
        };
        if inputs != channels {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{name} takes {inputs} channels, got {channels}"
            )));
        }
        let bias = self
            .read(&format!("{name}.bias"))
            .unwrap_or_else(|_| CpuTensor::zeros(&[out]));
        let (w, b) = (self.upload(&weight)?, self.upload(&bias)?);
        let y = alloc_resident_f32(self.gpu, &[1, out, out_height, width])?;
        launch(
            self.gpu,
            "diffusion_ltx_conv",
            &[&x, &w, &b, &y],
            out * out_height * width,
            &[
                channels,
                height,
                out_height,
                width,
                kh,
                kw,
                dilation,
                above,
                (kw - 1) * dilation / 2,
            ],
        )?;
        for tensor in [x, w, b] {
            free_resident(self.gpu, tensor)?;
        }
        Ok(y)
    }

    /// Looks back in time only: rows are time, columns mel bins.
    fn causal(&mut self, name: &str, x: GpuTensor) -> DiffusionResult<GpuTensor> {
        let rows = x.shape[2];
        self.conv(&format!("{name}.conv"), x, [2, rows], 1)
    }

    fn norm_silu(&mut self, x: &GpuTensor) -> DiffusionResult<GpuTensor> {
        rms_norm_nchw_resident(self.gpu, self.cache, x, &ones(x.shape[1]), 1e-6, true)
    }

    fn residual(&mut self, name: &str, x: GpuTensor) -> DiffusionResult<GpuTensor> {
        let h = self.norm_silu(&x)?;
        let h = self.causal(&format!("{name}.conv1"), h)?;
        let active = self.norm_silu(&h)?;
        free_resident(self.gpu, h)?;
        let h = self.causal(&format!("{name}.conv2"), active)?;
        let rows = x.shape[2];
        let x = if h.shape == x.shape {
            x
        } else {
            self.conv(&format!("{name}.nin_shortcut.conv"), x, [0, rows], 1)?
        };
        add(self.gpu, x, h)
    }

    /// `[128, time]`: the mel bins of the left channel, then the right.
    fn spectrogram(&mut self, latents: &CpuTensor) -> DiffusionResult<CpuTensor> {
        let root = "audio_vae/tensors";
        let mean = self.read(&format!("{root}/per_channel_statistics.mean-of-means"))?;
        let std = self.read(&format!("{root}/per_channel_statistics.std-of-means"))?;
        let [_, frames, width] = latents.shape[..] else {
            return Err(DiffusionError::InvalidMetadata("audio latents".into()));
        };
        let channels = width / LATENT_BINS;
        let mut z = CpuTensor::zeros(&[1, channels, frames, LATENT_BINS]);
        for (i, value) in latents.data.iter().enumerate() {
            let (frame, at) = (i / width, i % width);
            let (channel, bin) = (at / LATENT_BINS, at % LATENT_BINS);
            z.data[(channel * frames + frame) * LATENT_BINS + bin] =
                value * std.data[at] + mean.data[at];
        }
        let root = format!("{root}/decoder");
        let z = self.upload(&z)?;
        let mut x = self.causal(&format!("{root}.conv_in"), z)?;
        for block in 1..=2 {
            x = self.residual(&format!("{root}.mid.block_{block}"), x)?;
        }
        for level in (0..3).rev() {
            for block in 0..3 {
                x = self.residual(&format!("{root}.up.{level}.block.{block}"), x)?;
            }
            if level > 0 {
                let [_, channels, rows, bins] = resident_dims4(&x.shape, "LTX audio")?;
                let shape = [1, channels, rows * 2, bins * 2];
                let wide = alloc_resident_f32(self.gpu, &shape)?;
                launch(
                    self.gpu,
                    "diffusion_ltx_double",
                    &[&x, &wide],
                    shape.iter().product(),
                    &[rows, bins],
                )?;
                free_resident(self.gpu, x)?;
                // One row of zeros, not two, leaves out the first row, which stands for
                // the time before the clip.
                let name = format!("{root}.up.{level}.upsample.conv.conv");
                x = self.conv(&name, wide, [1, rows * 2 - 1], 1)?;
            }
        }
        let active = self.norm_silu(&x)?;
        free_resident(self.gpu, x)?;
        let mel = self.causal(&format!("{root}.conv_out"), active)?;
        let host = download_resident(self.gpu, &mel)?;
        free_resident(self.gpu, mel)?;
        let [_, channels, rows, bins] = host.shape[..] else {
            unreachable!("a convolution has four dimensions")
        };
        let mut out = CpuTensor::zeros(&[channels * bins, rows]);
        for (i, value) in host.data.iter().enumerate() {
            let (bin, row, channel) = (i % bins, i / bins % rows, i / bins / rows);
            out.data[(channel * bins + bin) * rows + row] = *value;
        }
        Ok(out)
    }

    /// `[channels, time]` through `x + sin^2(a x) / b`, at twice the rate so that what it
    /// adds above the band is filtered out again.
    fn snake(&mut self, name: &str, x: &GpuTensor) -> DiffusionResult<GpuTensor> {
        let mut alpha = self.read(&format!("{name}.act.alpha"))?;
        alpha.data.iter_mut().for_each(|a| *a = a.exp());
        let mut beta = self.read(&format!("{name}.act.beta"))?;
        beta.data
            .iter_mut()
            .for_each(|b| *b = 1.0 / (b.exp() + 1e-9));
        let up = self.read(&format!("{name}.upsample.filter"))?;
        let down = self.read(&format!("{name}.downsample.lowpass.filter"))?;
        if [up.data.len(), down.data.len()] != [12, 12] || alpha.data.len() != x.shape[1] {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{name}: unexpected sizes"
            )));
        }
        let tables = [&alpha, &beta, &up, &down]
            .map(|tensor| self.upload(tensor))
            .into_iter()
            .collect::<DiffusionResult<Vec<_>>>()?;
        let y = alloc_resident_f32(self.gpu, &x.shape)?;
        launch(
            self.gpu,
            "diffusion_ltx_snake",
            &[x, &tables[0], &tables[1], &tables[2], &tables[3], &y],
            x.shape.iter().product(),
            &[x.shape[3]],
        )?;
        for table in tables {
            free_resident(self.gpu, table)?;
        }
        Ok(y)
    }

    /// `[128, frames]` to `[2, samples]`.
    fn vocode(
        &mut self,
        root: &str,
        mel: &CpuTensor,
        rates: &[usize],
        progress: VideoProgress,
    ) -> DiffusionResult<CpuTensor> {
        let x = upload(self.gpu, &mel.data, &[1, mel.shape[0], 1, mel.shape[1]])?;
        let mut x = self.conv(&format!("{root}.conv_pre"), x, [0, 1], 1)?;
        for (level, &rate) in rates.iter().enumerate() {
            report(self.gpu, progress, DECODING)?;
            x = self.upsample(&format!("{root}.ups.{level}"), x, rate)?;
            let mut sum: Option<GpuTensor> = None;
            for kernel in 0..KERNELS.len() {
                let block = format!("{root}.resblocks.{}", level * KERNELS.len() + kernel);
                let mut h = None;
                for (i, dilation) in DILATIONS.into_iter().enumerate() {
                    let from = h.as_ref().unwrap_or(&x);
                    let y = self.snake(&format!("{block}.acts1.{i}"), from)?;
                    let y = self.conv(&format!("{block}.convs1.{i}"), y, [0, 1], dilation)?;
                    let active = self.snake(&format!("{block}.acts2.{i}"), &y)?;
                    free_resident(self.gpu, y)?;
                    let y = self.conv(&format!("{block}.convs2.{i}"), active, [0, 1], 1)?;
                    let next = tensor_add_resident(self.gpu, from, &y)?;
                    free_resident(self.gpu, y)?;
                    if let Some(old) = h.replace(next) {
                        free_resident(self.gpu, old)?;
                    }
                }
                let Some(h) = h else {
                    unreachable!("three dilations")
                };
                sum = Some(match sum {
                    Some(sum) => add(self.gpu, sum, h)?,
                    None => h,
                });
            }
            free_resident(self.gpu, x)?;
            let Some(sum) = sum else {
                unreachable!("three kernels")
            };
            let total = sum.shape.iter().product();
            launch(
                self.gpu,
                "diffusion_ltx_divide",
                &[&sum],
                total,
                &[KERNELS.len()],
            )?;
            x = sum;
        }
        let active = self.snake(&format!("{root}.act_post"), &x)?;
        free_resident(self.gpu, x)?;
        let wave = self.conv(&format!("{root}.conv_post"), active, [0, 1], 1)?;
        let mut host = download_resident(self.gpu, &wave)?;
        free_resident(self.gpu, wave)?;
        host.shape = vec![host.shape[1], host.shape[3]];
        Ok(host)
    }

    /// Transposed convolution to `rate` times the samples; consumes its input.
    fn upsample(&mut self, name: &str, x: GpuTensor, rate: usize) -> DiffusionResult<GpuTensor> {
        let [_, channels, _, width] = resident_dims4(&x.shape, "LTX vocoder")?;
        let weight = self.read(&format!("{name}.weight"))?;
        let [inputs, out, kernel] = weight.shape[..] else {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{name}: {:?}",
                weight.shape
            )));
        };
        if inputs != channels || kernel < rate {
            return Err(DiffusionError::InvalidMetadata(format!(
                "{name}: unexpected sizes"
            )));
        }
        let bias = self.read(&format!("{name}.bias"))?;
        let (w, b) = (self.upload(&weight)?, self.upload(&bias)?);
        let y = alloc_resident_f32(self.gpu, &[1, out, 1, width * rate])?;
        launch(
            self.gpu,
            "diffusion_ltx_upsample",
            &[&x, &w, &b, &y],
            out * width * rate,
            &[channels, out, width, kernel, rate, (kernel - rate) / 2],
        )?;
        for tensor in [x, w, b] {
            free_resident(self.gpu, tensor)?;
        }
        Ok(y)
    }
}

/// `[channels, samples]` to `[channels * mels, samples / HOP]`, looking back only.
fn log_mel(wave: &CpuTensor, basis: &CpuTensor, mel: &CpuTensor) -> CpuTensor {
    use rayon::prelude::*;
    let (samples, bins) = (wave.shape[1], WINDOW / 2 + 1);
    let frames = samples / HOP;
    let mut out = CpuTensor::zeros(&[wave.shape[0] * MEL_BINS, frames]);
    let rows: Vec<Vec<f32>> = (0..wave.shape[0] * frames)
        .into_par_iter()
        .map(|i| {
            let wave = &wave.data[i / frames * samples..][..samples];
            let end = (i % frames + 1) * HOP;
            let project = |row: usize| -> f32 {
                let basis = &basis.data[row * WINDOW..][..WINDOW];
                let first = WINDOW.saturating_sub(end);
                let heard = &wave[end + first - WINDOW..end];
                basis[first..].iter().zip(heard).map(|(b, s)| b * s).sum()
            };
            let magnitude: Vec<f32> = (0..bins)
                .map(|f| project(f).hypot(project(bins + f)))
                .collect();
            mel.data
                .chunks(bins)
                .map(|row| {
                    let energy: f32 = row.iter().zip(&magnitude).map(|(a, b)| a * b).sum();
                    energy.max(1e-5).ln()
                })
                .collect()
        })
        .collect();
    for (i, row) in rows.iter().enumerate() {
        for (bin, value) in row.iter().enumerate() {
            out.data[(i / frames * MEL_BINS + bin) * frames + i % frames] = *value;
        }
    }
    out
}

/// `RATIO` times the samples through a Hann-windowed sinc, the ends repeating.
fn resample(wave: &CpuTensor) -> CpuTensor {
    const ROLLOFF: f64 = 0.99;
    const ZEROS: f64 = 6.0;
    let side = (ZEROS / ROLLOFF).ceil() as usize;
    let filter: Vec<f32> = (0..2 * side * RATIO + 1)
        .map(|i| {
            use std::f64::consts::PI;
            let t = (i as f64 / RATIO as f64 - side as f64) * ROLLOFF;
            let window = (t.clamp(-ZEROS, ZEROS) * PI / ZEROS / 2.0).cos().powi(2);
            let sinc = if t == 0.0 {
                1.0
            } else {
                (PI * t).sin() / (PI * t)
            };
            (sinc * window * ROLLOFF) as f32
        })
        .collect();
    let samples = wave.shape[1];
    let mut out = CpuTensor::zeros(&[wave.shape[0], samples * RATIO]);
    for (row, wave) in out
        .data
        .chunks_mut(samples * RATIO)
        .zip(wave.data.chunks(samples))
    {
        for (u, out) in row.iter_mut().enumerate() {
            let at = u + 2 * side * RATIO;
            *out = ((at + 1 - filter.len()).div_ceil(RATIO)..=at / RATIO)
                .map(|s| {
                    let sample = s.saturating_sub(side).min(samples - 1);
                    wave[sample] * filter[at - s * RATIO]
                })
                .sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_a_steady_level_and_a_tone() {
        let steady = resample(&CpuTensor {
            shape: vec![1, 50],
            data: vec![0.5; 50],
        });
        assert_eq!(steady.shape, [1, 150]);
        assert!(steady.data.iter().all(|s| (s - 0.5).abs() < 5e-3));
        let tone = |t: f32| (t * 0.2).sin();
        let wave = resample(&CpuTensor {
            shape: vec![1, 200],
            data: (0..200).map(|t| tone(t as f32)).collect(),
        });
        for u in 60..540 {
            assert!((wave.data[u] - tone(u as f32 / 3.0)).abs() < 0.02, "{u}");
        }
    }
}
