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
    /// `mix_up_bm` rows are stream-interleaved (hc 4) for [`Self::mix_inj_rows`];
    /// the plain block-major GEMV reads it with `interleave` 4.
    pub mix_up_bm_interleaved: bool,
}

fn mix_inj_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_HC_MIXINJ").as_deref() != Ok("0"))
}

impl HcWeights {
    /// Build the block-major `mix_up` copy when it is Q8_0 with K <= 1024 (the
    /// decode / small-verify GEMV reads it; large prefill chunks keep `mix_up`),
    /// or Oq4G256 (read only by the fused tail, `hc_mixup_inj_bm4`).
    pub fn repack(mut self, gpu: &mut Gpu, hc: usize) -> HipResult<Self> {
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
        if w.gpu_dtype == DType::Oq4G256
            && mix_inj_enabled()
            && hc == 4
            && w.k % 256 == 0
            && w.k <= 1024
            && w.m % 256 == 0
        {
            // Block-major, stream-interleaved nibbles for hc_mixup_inj_bm4:
            // Q [K/32][M][16 B], S [K/256][M] (codes stay in the FWHT frame).
            let (m, k) = (w.m, w.k);
            let raw = gpu.download_raw(&w.buf, m * k / 2 + m * (k / 256) * 4)?;
            let (codes, scales) = raw.split_at(m * k / 2);
            let hidden = m / 4;
            let (nb, ng) = (k / 32, k / 256);
            let mut q = vec![0u8; nb * m * 16];
            let mut sc = vec![0f32; ng * m];
            for r in 0..m {
                let rr = (r % hidden) * 4 + r / hidden;
                for b in 0..nb {
                    let src = r * (k / 2) + b * 16;
                    q[(b * m + rr) * 16..(b * m + rr + 1) * 16]
                        .copy_from_slice(&codes[src..src + 16]);
                }
                for g in 0..ng {
                    let i = (r * ng + g) * 4;
                    sc[g * m + rr] = f32::from_le_bytes(scales[i..i + 4].try_into().unwrap());
                }
            }
            self.mix_up_bm = Some((
                gpu.upload_raw(&q, &[q.len()])?,
                gpu.upload_f32(&sc, &[sc.len()])?,
            ));
            self.mix_up_bm_interleaved = true;
            return Ok(self);
        }
        if w.gpu_dtype != DType::Q8_0 || w.k % 32 != 0 || w.k > 1024 {
            return Ok(self);
        }
        let (m, nb) = (w.m, w.k / 32);
        let raw = gpu.download_raw(&w.buf, m * nb * 34)?;
        // Stream-interleaved (row `d * hc + st` for `st * hidden + d`) when the
        // fused tail can read it: its blocks then take one contiguous run.
        let inter = mix_inj_enabled() && hc == 4 && m % 256 == 0;
        let hidden = m / 4;
        let mut q = vec![0u8; nb * m * 32];
        let mut sc = vec![0f32; nb * m];
        for r in 0..m {
            let rr = if inter {
                (r % hidden) * 4 + r / hidden
            } else {
                r
            };
            for b in 0..nb {
                let blk = &raw[(r * nb + b) * 34..(r * nb + b + 1) * 34];
                sc[b * m + rr] =
                    hipfire_runtime::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                q[(b * m + rr) * 32..(b * m + rr + 1) * 32].copy_from_slice(&blk[2..34]);
            }
        }
        let qt = gpu.upload_raw(&q, &[q.len()])?;
        let st = gpu.upload_f32(&sc, &[sc.len()])?;
        self.mix_up_bm = Some((qt, st));
        self.mix_up_bm_interleaved = inter;
        Ok(self)
    }

    /// The split read's whole tail in one launch ([`Gpu::hc_mixup_inj_bm`]):
    /// the gate GEMV and the input map, the mix kept on chip. False, having
    /// launched nothing, when it does not apply (the caller runs
    /// [`Self::mix_gate_rows`] and `hc_input_map_inj_g`).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_inj_rows(
        &self,
        gpu: &mut Gpu,
        lowrank: &GpuTensor,
        normed: &GpuTensor,
        part: &GpuTensor,
        x_out: &GpuTensor,
        inject: Option<&GpuTensor>,
        n: usize,
        hidden: usize,
        hc: usize,
        inv: f32,
        eps: f32,
    ) -> HipResult<bool> {
        let Some((q, s)) = self.mix_up_bm.as_ref() else {
            return Ok(false);
        };
        if !self.mix_up_bm_interleaved
            || hc != 4
            || n > Gpu::GEMV_ROWS_MAX
            || self.mix_up.m != hc * hidden
        {
            return Ok(false);
        }
        gpu.hc_mixup_inj_bm(
            q,
            s,
            lowrank,
            normed,
            part,
            x_out,
            inject,
            hidden,
            self.mix_up.k,
            n,
            inv,
            eps,
            self.mix_up.gpu_dtype == DType::Oq4G256,
        )?;
        Ok(true)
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
        if let Some((q, s)) = self
            .mix_up_bm
            .as_ref()
            .filter(|_| self.mix_up.gpu_dtype == DType::Q8_0)
        {
            if n <= Gpu::GEMV_ROWS_MAX
                && std::env::var("HIPFIRE_QWEN4EXP_HC_BM").as_deref() != Ok("0")
            {
                let inter = if self.mix_up_bm_interleaved { 4 } else { 0 };
                return gpu.gemv_q8_0_bm_rows(q, s, lowrank, mix, m, k, n, Some(inv), true, inter);
            }
        }
        gpu.hc_scaled_silu(lowrank, lowrank, (n * k) as i32, inv)?;
        if n == 1 {
            weight_gemv(gpu, &self.mix_up, lowrank, mix)?;
        } else {
            hipfire_runtime::weights::weight_gemm(gpu, &self.mix_up, lowrank, mix, n)?;
        }
        gpu.hc_sigmoid(mix, mix, (n * m) as i32)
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
    /// `[hc_count * 4]` inject partial dots of the split read ([`hc_read_owed`]).
    inj_part: GpuTensor,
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
            // hc_read_split_g's group partials; hc_read_split_rows uses hc * 4.
            inj_part: gpu.zeros(
                &[cfg.gated_residual.count * (cfg.hidden / 256).max(1) * 5],
                DType::F32,
            )?,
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

/// [`hc_read`] that may owe the previous block's [`hc_write`] (`block_out`
/// gated by the previous read's `inject`): the split read (decode's twin of the
/// verify path's `hc_read_split_rows`, where it applies) folds that write, the
/// norm, the mix_down rotation and the inject dots into one launch; otherwise
/// the write is applied first and the plain read runs.
#[allow(clippy::too_many_arguments)]
pub fn hc_read_owed(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &HcWeights,
    s: &mut HcScratch,
    streams: &GpuTensor,
    block_out: &GpuTensor,
    mixed_out: &GpuTensor,
    mut owed: bool,
) -> HipResult<()> {
    let (hidden, hc) = (cfg.hidden, cfg.gated_residual.count);
    let inv = 1.0 / hc as f32;
    if !crate::prefill_gpu::hc_read_split_ok(w, 1, hidden, hc) || gpu.active_capture.is_some() {
        if owed {
            hc_write(gpu, cfg, s, streams, block_out)?;
        }
        return hc_read(gpu, cfg, w, s, streams, mixed_out);
    }
    // A raw projection left by a plain read is gated by `hc_write`, not here.
    if owed && s.inject_raw_inv.is_some() {
        hc_write(gpu, cfg, s, streams, block_out)?;
        owed = false;
    }
    let inj = w.block_inject.is_some();
    if crate::prefill_gpu::hc_read_split_g_ok(w, 1) {
        gpu.hc_read_split_g(
            streams,
            owed.then_some((block_out, &s.inject)),
            &w.hc_norm,
            w.block_inject_t.as_ref().filter(|_| inj),
            &s.normed,
            &s.mix,
            &s.inj_part,
            hidden,
            hc,
            1,
        )?;
        let md = &w.mix_down;
        let (w8, ws) = crate::prefill_gpu::md_split(md);
        gpu.gemv_oq4_rows_w4s(
            &md.buf,
            &ws,
            &s.mix,
            &s.lowrank,
            md.m,
            md.k,
            1,
            &s.inj_part,
            hidden,
            cfg.rms_norm_eps,
            w8,
        )?;
        s.inject_raw_inv = None;
        let eps = cfg.rms_norm_eps;
        let inject = inj.then_some(&s.inject);
        if w.mix_inj_rows(
            gpu,
            &s.lowrank,
            &s.normed,
            &s.inj_part,
            mixed_out,
            inject,
            1,
            hidden,
            hc,
            inv,
            eps,
        )? {
            return Ok(());
        }
        w.mix_gate_rows(gpu, &s.lowrank, &s.mix, 1, inv)?;
        return gpu.hc_input_map_inj_g(
            &s.mix,
            &s.normed,
            mixed_out,
            &s.inj_part,
            &s.inject,
            inj,
            hidden,
            hc,
            inv,
            cfg.rms_norm_eps,
            1,
        );
    }
    // The rotated row borrows `mix` (consumed by mix_down before mix_gate_rows
    // writes it).
    gpu.hc_read_split_rows(
        streams,
        owed.then_some((block_out, &s.inject)),
        &w.hc_norm,
        w.block_inject_t.as_ref().filter(|_| inj),
        &s.normed,
        &s.mix,
        &s.inj_part,
        hidden,
        hc,
        cfg.rms_norm_eps,
        1,
    )?;
    let md = &w.mix_down;
    let (w8, ws) = crate::prefill_gpu::md_split(md);
    if w8 {
        gpu.gemv_oq8_grouped(&md.buf, &ws, &s.mix, &s.lowrank, md.m, md.k, 256)?;
    } else {
        gpu.gemv_oq4_grouped(&md.buf, &ws, &s.mix, &s.lowrank, md.m, md.k, 256)?;
    }
    w.mix_gate_rows(gpu, &s.lowrank, &s.mix, 1, inv)?;
    s.inject_raw_inv = None;
    gpu.hc_input_map_inj_rows(
        &s.mix,
        &s.normed,
        mixed_out,
        inj.then_some(&s.inj_part),
        &s.inject,
        hidden,
        hc,
        inv,
        1,
    )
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
            mix_up_bm_interleaved: _,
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
            inj_part,
        } = self;
        for t in [normed, lowrank, mix, inject, inj_part] {
            let _ = gpu.free_tensor(t);
        }
    }
}
