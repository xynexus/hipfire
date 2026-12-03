// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! The gated residual on the GPU — the spine every layer passes through twice.
//!
//! Mirrors [`crate::hc::GatedResidual`], which `tests/reference_oracle.rs` pins
//! against the upstream implementation. `examples/parity_hc_gpu_vs_cpu` differences
//! the two.
//!
//! The read side is six launches rather than one fused kernel. That is deliberate
//! for now: each step already has a differenced kernel behind it, and fusing before
//! the composition is verified would make a mismatch much harder to localise. The
//! shapes here are small (a `[hc*hidden]` norm and two skinny GEMVs), so the launch
//! count — not the arithmetic — is what a later fusion would be buying back.

use crate::config::Qwen4ExpConfig;
use hipfire_rdna::{DType, Gpu, GpuTensor, HipResult};
use hipfire_runtime::weights::{weight_gemv, WeightTensor};

pub struct HcWeights {
    /// `[hc_count * hidden]`
    pub hc_norm: GpuTensor,
    /// `[lowrank, hc_count * hidden]`
    pub mix_down: WeightTensor,
    /// `[hc_count * hidden, lowrank]`
    pub mix_up: WeightTensor,
    /// `[hc_count, hc_count * hidden]`, absent for the model-level mixer.
    pub block_inject: Option<WeightTensor>,
    /// `mix_up` repacked block-major (`[K/32][M][32]` int8, `[K/32][M]` f32) for
    /// the short-K GEMV (`gemv_q8_0_bm_rows`); set by [`HcWeights::repack`].
    pub mix_up_bm: Option<(GpuTensor, GpuTensor)>,
    /// F16 `block_inject` transposed to `[hc_count * hidden][4]` (zero-padded
    /// past hc_count) for the fused prefill read (`hc_norm_read_rows`): one
    /// 8-byte load per element instead of hc scattered ones.
    pub block_inject_t: Option<GpuTensor>,
}

impl HcWeights {
    /// Build the block-major `mix_up` copy when it is Q8_0 with K <= 1024 (the
    /// decode / small-verify GEMV reads it; large prefill chunks keep `mix_up`).
    pub fn repack(mut self, gpu: &mut Gpu) -> HipResult<Self> {
        if let Some(bi) = self.block_inject.as_ref() {
            if bi.gpu_dtype == DType::F16 && bi.m <= 4 {
                let raw = gpu.download_raw(&bi.buf, bi.m * bi.k * 2)?;
                let mut t = vec![0u8; bi.k * 8];
                for j in 0..bi.m {
                    for i in 0..bi.k {
                        let src = (j * bi.k + i) * 2;
                        t[(i * 4 + j) * 2..(i * 4 + j) * 2 + 2].copy_from_slice(&raw[src..src + 2]);
                    }
                }
                self.block_inject_t = Some(gpu.upload_raw(&t, &[t.len()])?);
            }
        }
        let w = &self.mix_up;
        if w.gpu_dtype != DType::Q8_0 || w.k % 32 != 0 || w.k > 1024 {
            return Ok(self);
        }
        let (m, nb) = (w.m, w.k / 32);
        let raw = gpu.download_raw(&w.buf, m * nb * 34)?;
        let mut q = vec![0u8; nb * m * 32];
        let mut sc = vec![0f32; nb * m];
        for r in 0..m {
            for b in 0..nb {
                let blk = &raw[(r * nb + b) * 34..(r * nb + b + 1) * 34];
                sc[b * m + r] =
                    hipfire_runtime::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                q[(b * m + r) * 32..(b * m + r + 1) * 32].copy_from_slice(&blk[2..34]);
            }
        }
        let qt = gpu.upload_raw(&q, &[q.len()])?;
        let st = gpu.upload_f32(&sc, &[sc.len()])?;
        self.mix_up_bm = Some((qt, st));
        Ok(self)
    }

    /// The low-rank gate's tail over `n` rows: `mix = sigmoid(mix_up(silu(lowrank
    /// * inv)))`. One launch on the block-major GEMV (n <= 8), else three. Leaves
    /// `lowrank` raw on the fused path, which nothing reads afterwards.
    pub fn mix_gate_rows(
        &self,
        gpu: &mut Gpu,
        lowrank: &GpuTensor,
        mix: &GpuTensor,
        n: usize,
        inv: f32,
    ) -> HipResult<()> {
        let (m, k) = (self.mix_up.m, self.mix_up.k);
        if let Some((q, s)) = self.mix_up_bm.as_ref() {
            if n <= Gpu::GEMV_ROWS_MAX
                && std::env::var("HIPFIRE_QWEN4EXP_HC_BM").as_deref() != Ok("0")
            {
                return gpu.gemv_q8_0_bm_rows(q, s, lowrank, mix, m, k, n, Some(inv), true);
            }
        }
        if n == 1 {
            gpu.hc_scaled_silu(lowrank, lowrank, k as i32, inv)?;
            weight_gemv(gpu, &self.mix_up, lowrank, mix)?;
        } else {
            self.mix_rows_presigmoid(gpu, lowrank, mix, n, inv)?;
        }
        gpu.hc_sigmoid(mix, mix, (n * m) as i32)
    }

    /// [`Self::mix_gate_rows`] without the final sigmoid, for a consumer that
    /// applies it on read (`hc_input_map_norm_sig`). GEMM path only.
    pub fn mix_rows_presigmoid(
        &self,
        gpu: &mut Gpu,
        lowrank: &GpuTensor,
        mix: &GpuTensor,
        n: usize,
        inv: f32,
    ) -> HipResult<()> {
        gpu.hc_scaled_silu(lowrank, lowrank, (n * self.mix_up.k) as i32, inv)?;
        hipfire_runtime::weights::weight_gemm(gpu, &self.mix_up, lowrank, mix, n)
    }
}

/// Scratch for one residual read. Sized off the config, reused across layers.
pub struct HcScratch {
    pub normed: GpuTensor,
    lowrank: GpuTensor,
    mix: GpuTensor,
    /// `[hc_count]` write gates; empty for the mixer.
    pub inject: GpuTensor,
    /// Set by [`hc_read`] when `inject` holds the RAW projection and
    /// [`hc_write`] applies the gate (with this 1/hc) itself.
    inject_raw_inv: Option<f32>,
}

impl HcScratch {
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig) -> HipResult<Self> {
        let width = cfg.gated_residual.count * cfg.hidden;
        Ok(Self {
            normed: gpu.zeros(&[width], DType::F32)?,
            lowrank: gpu.zeros(&[cfg.gated_residual.lowrank], DType::F32)?,
            mix: gpu.zeros(&[width], DType::F32)?,
            inject: gpu.zeros(&[cfg.gated_residual.count], DType::F32)?,
            inject_raw_inv: None,
        })
    }
}

/// Read: normalise the streams, build the per-channel mix, collapse to `[hidden]`.
///
/// Also leaves `scratch.normed` and (when the layer injects) `scratch.inject`
/// populated — the write side needs both, and recomputing the norm would double
/// the cost of the spine.
pub fn hc_read(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &HcWeights,
    s: &mut HcScratch,
    streams: &GpuTensor,
    mixed_out: &GpuTensor,
) -> HipResult<()> {
    let hc = cfg.gated_residual.count;
    let inv = 1.0 / hc as f32;

    gpu.hc_grouped_rmsnorm(
        streams,
        &w.hc_norm,
        &s.normed,
        cfg.hidden as i32,
        hc as i32,
        cfg.rms_norm_eps,
    )?;
    // Low-rank gate: down -> /hc_count -> silu -> up -> sigmoid. The division is
    // INSIDE the silu, before the expand.
    weight_gemv(gpu, &w.mix_down, &s.normed, &s.lowrank)?;
    w.mix_gate_rows(gpu, &s.lowrank, &s.mix, 1, inv)?;
    // MEAN over streams of the per-channel-gated normed streams.
    gpu.hc_input_map_perchannel(&s.mix, &s.normed, mixed_out, cfg.hidden as i32, hc as i32)?;
    hc_inject(gpu, w, s, inv)
}

fn hc_inject(gpu: &mut Gpu, w: &HcWeights, s: &mut HcScratch, inv: f32) -> HipResult<()> {
    s.inject_raw_inv = None;
    if let Some(bi) = w.block_inject.as_ref() {
        // F16 [hc, hc*hidden]: a handful of very long rows, which the generic F16
        // route runs as a 16-row WMMA tile at ~35 us; the wide GEMV is a few us.
        if bi.gpu_dtype == hipfire_rdna::DType::F16 && bi.m <= 16 && gpu.active_capture.is_none() {
            gpu.gemv_f16_xf32_wide(&bi.buf, &s.normed, &s.inject, bi.m, bi.k)?;
        } else {
            weight_gemv(gpu, bi, &s.normed, &s.inject)?;
        }
        // The write applies the gate (`hc_residual_inject_gate`).
        s.inject_raw_inv = Some(inv);
    }
    Ok(())
}

/// Write: add the block output into every stream, scaled by that stream's gate.
///
/// Operates on the RAW streams, not the normalised ones — the normalisation exists
/// to compute the gates, not to replace the residual.
pub fn hc_write(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    s: &HcScratch,
    streams: &GpuTensor,
    block_out: &GpuTensor,
) -> HipResult<()> {
    if let Some(inv) = s.inject_raw_inv {
        return gpu.hc_residual_inject_gate(
            streams,
            block_out,
            &s.inject,
            cfg.hidden,
            cfg.gated_residual.count,
            inv,
        );
    }
    gpu.hc_residual_inject(
        streams,
        block_out,
        &s.inject,
        cfg.hidden as i32,
        cfg.gated_residual.count as i32,
    )
}

// ── GPU teardown ────────────────────────────────────────────────────────────
//
// Every `free` below DESTRUCTURES its struct exhaustively rather than naming
// fields to free. That is deliberate: a field added later fails to compile until
// someone decides what happens to it, where a `self.a; self.b;` list would just
// silently leak the new tensor. `unload` on a 360 GB model has no test that would
// catch that.

impl HcWeights {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            hc_norm,
            mix_down,
            mix_up,
            block_inject,
            mix_up_bm,
            block_inject_t,
        } = self;
        if let Some(t) = block_inject_t {
            let _ = gpu.free_tensor(t);
        }
        if let Some((q, s)) = mix_up_bm {
            let _ = gpu.free_tensor(q);
            let _ = gpu.free_tensor(s);
        }
        let _ = gpu.free_tensor(hc_norm);
        for t in [Some(mix_down), Some(mix_up), block_inject]
            .into_iter()
            .flatten()
        {
            let _ = gpu.free_tensor(t.buf);
        }
    }
}

impl HcScratch {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            normed,
            lowrank,
            mix,
            inject,
            inject_raw_inv: _,
        } = self;
        for t in [normed, lowrank, mix, inject] {
            let _ = gpu.free_tensor(t);
        }
    }
}
