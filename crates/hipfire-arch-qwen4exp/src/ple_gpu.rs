// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! The PLE block on the GPU. Mirrors [`crate::ple::PleLayer`].
//!
//! The n-gram LOOKUP is the caller's job: the table is 102 GB in the shipped model
//! and lives on disk behind [`crate::ngram_store`], so it is not something this
//! step can own. What arrives here is the already-gathered `[embed_dim]` row.

use crate::config::Qwen4ExpConfig;
use hipfire_rdna::{DType, Gpu, GpuTensor, HipResult};
use hipfire_runtime::weights::{weight_gemv, WeightTensor};

pub struct PleWeights {
    /// `[hc_count * hidden, embed_dim]`
    pub key_proj: WeightTensor,
    /// `[hidden, embed_dim]`
    pub value_proj: WeightTensor,
    pub norm_key: GpuTensor,
    pub norm_query: GpuTensor,
    pub norm_conv: GpuTensor,
    /// `[hc_count * hidden, kernel]`, depthwise
    pub conv_weight: GpuTensor,
    /// LoRA deltas on `key_proj` / `value_proj`.
    pub klora: crate::lora::SiteLoras,
    pub vlora: crate::lora::SiteLoras,
}

pub struct PleScratch {
    key: GpuTensor,
    key_normed: GpuTensor,
    value: GpuTensor,
    query: GpuTensor,
    gated: GpuTensor,
    normed: GpuTensor,
    conv: GpuTensor,
    /// `[hc_count * hidden * (kernel - 1) * dilation]` — the dilated tap history.
    pub conv_state: GpuTensor,
}

impl PleScratch {
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig) -> HipResult<Self> {
        let n = cfg
            .ngram
            .as_ref()
            .expect("PLE scratch needs an ngram config");
        let width = cfg.gated_residual.count * cfg.hidden;
        let state_len = (n.conv_kernel - 1) * n.ngram_size;
        let z = |g: &mut Gpu, k: usize| g.zeros(&[k], DType::F32);
        Ok(Self {
            key: z(gpu, width)?,
            key_normed: z(gpu, width)?,
            value: z(gpu, cfg.hidden)?,
            query: z(gpu, width)?,
            gated: z(gpu, width)?,
            normed: z(gpu, width)?,
            conv: z(gpu, width)?,
            conv_state: z(gpu, width * state_len)?,
        })
    }
}

/// One token. `hidden_wide` is `[hc_count * hidden]`, `ngram_embed` is
/// `[embed_dim]`, `out` is `[hc_count * hidden]`.
pub fn ple_step(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &PleWeights,
    s: &mut PleScratch,
    hidden_wide: &GpuTensor,
    ngram_embed: &GpuTensor,
    out: &GpuTensor,
) -> HipResult<()> {
    weight_gemv(gpu, &w.key_proj, ngram_embed, &s.key)?;
    weight_gemv(gpu, &w.value_proj, ngram_embed, &s.value)?;
    w.klora.apply(gpu, ngram_embed, &s.key, 1)?;
    w.vlora.apply(gpu, ngram_embed, &s.value, 1)?;
    ple_tail(gpu, cfg, w, s, hidden_wide, &s.key, &s.value, out)
}

/// Everything in [`ple_step`] after the two projections, for ONE token.
///
/// Split out so the batched prefill can run `key_proj`/`value_proj` as one GEMM
/// over the chunk and then feed each row through here — the dilated conv ring
/// in `s.conv_state` is sequential, so this part stays per token. `key` is
/// `[hc_count * hidden]`, `value` is `[hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn ple_tail(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &PleWeights,
    s: &PleScratch,
    hidden_wide: &GpuTensor,
    key: &GpuTensor,
    value: &GpuTensor,
    out: &GpuTensor,
) -> HipResult<()> {
    let n = cfg.ngram.as_ref().expect("ple_tail needs an ngram config");
    let hc = cfg.gated_residual.count;
    let width = hc * cfg.hidden;
    let (h32, hc32) = (cfg.hidden as i32, hc as i32);

    gpu.hc_grouped_rmsnorm(key, &w.norm_key, &s.key_normed, h32, hc32, cfg.rms_norm_eps)?;
    gpu.hc_grouped_rmsnorm(
        hidden_wide,
        &w.norm_query,
        &s.query,
        h32,
        hc32,
        cfg.rms_norm_eps,
    )?;
    gpu.ple_stream_gate(&s.key_normed, &s.query, value, &s.gated, hc32, h32)?;

    // The conv reads the NORMED gated value; the residual adds the UN-normed one.
    gpu.hc_grouped_rmsnorm(
        &s.gated,
        &w.norm_conv,
        &s.normed,
        h32,
        hc32,
        cfg.rms_norm_eps,
    )?;
    gpu.ple_dilated_conv_silu(
        &s.conv_state,
        &s.normed,
        &w.conv_weight,
        &s.conv,
        width as i32,
        ((n.conv_kernel - 1) * n.ngram_size) as i32,
        n.conv_kernel as i32,
        n.ngram_size as i32,
    )?;
    gpu.add_f32(&s.gated, &s.conv, out)
}

/// [`ple_tail`] over `n` consecutive rows in a fixed number of launches (the
/// batched prefill used to loop it per row: ~7 launches a token). Row inputs
/// `wide`/`key` are `[n, hc*hidden]`, `value` `[n, hidden]`; `out` `[n, hc*hidden]`.
/// `t` is two `[n, hc*hidden]` scratch buffers the caller is not using; `key`
/// is overwritten (it holds the conv output once its norm is taken). `snaps`,
/// when given, receives the conv ring after each row (slot t = after row t,
/// each slot laid out like `s.conv_state`): a verify's rollback points.
#[allow(clippy::too_many_arguments)]
pub fn ple_tail_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &PleWeights,
    s: &PleScratch,
    wide: &GpuTensor,
    key: &GpuTensor,
    value: &GpuTensor,
    out: &GpuTensor,
    n: usize,
    t: [&GpuTensor; 2],
    snaps: Option<&GpuTensor>,
) -> HipResult<()> {
    let ng = cfg
        .ngram
        .as_ref()
        .expect("ple_tail_rows needs an ngram config");
    let hc = cfg.gated_residual.count;
    let width = hc * cfg.hidden;
    let (h32, hc32) = (cfg.hidden as i32, hc as i32);
    // The gate reads a stream's whole key row before writing it, so it can
    // write the gated value over the normed key; the query is dead after it.
    let [key_normed, query] = t;
    let gated = key_normed;
    let normed = query;
    let conv = key;
    let eps = cfg.rms_norm_eps;
    gpu.hc_grouped_rmsnorm_rows(key, &w.norm_key, key_normed, h32, hc32, eps, n)?;
    gpu.hc_grouped_rmsnorm_rows(wide, &w.norm_query, query, h32, hc32, eps, n)?;
    gpu.ple_stream_gate_rows(key_normed, query, value, gated, hc32, h32, n)?;
    gpu.hc_grouped_rmsnorm_rows(gated, &w.norm_conv, normed, h32, hc32, eps, n)?;
    gpu.ple_dilated_conv_silu_rows(
        &s.conv_state,
        normed,
        &w.conv_weight,
        conv,
        width as i32,
        ((ng.conv_kernel - 1) * ng.ngram_size) as i32,
        ng.conv_kernel as i32,
        ng.ngram_size as i32,
        n,
        snaps,
    )?;
    let o = out.sub_offset(0, n * width);
    gpu.add_f32(
        &gated.sub_offset(0, n * width),
        &conv.sub_offset(0, n * width),
        &o,
    )
}

// ── GPU teardown ────────────────────────────────────────────────────────────
//
// Exhaustive destructures, so a field added later fails to compile until someone
// decides whether it needs freeing. See the note in `hc_gpu.rs`.

impl PleWeights {
    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv_weight,
            klora,
            vlora,
        } = self;
        klora.free(gpu);
        vlora.free(gpu);
        for t in [key_proj, value_proj] {
            let _ = gpu.free_tensor(t.buf);
        }
        for t in [norm_key, norm_query, norm_conv, conv_weight] {
            let _ = gpu.free_tensor(t);
        }
    }
}

impl PleScratch {
    /// Copy `src`'s dilated tap history (a session fork); the rest is per-step.
    pub fn copy_from(&self, gpu: &mut Gpu, src: &PleScratch) -> hipfire_rdna::HipResult<()> {
        let n = self.conv_state.buf.size().min(src.conv_state.buf.size());
        gpu.memcpy_dtod_auto(&self.conv_state.buf, &src.conv_state.buf, n)
    }

    /// Clear the dilated tap history. The rest is written before it is read
    /// within a step; `conv_state` is the only thing that crosses positions.
    pub fn reset(&self, gpu: &mut Gpu) -> hipfire_rdna::HipResult<()> {
        let zeros = vec![0u8; self.conv_state.buf.size()];
        gpu.memcpy_htod_auto(&self.conv_state.buf, &zeros)
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            key,
            key_normed,
            value,
            query,
            gated,
            normed,
            conv,
            conv_state,
        } = self;
        for t in [
            key, key_normed, value, query, gated, normed, conv, conv_state,
        ] {
            let _ = gpu.free_tensor(t);
        }
    }
}
