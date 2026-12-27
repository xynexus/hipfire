// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! Batched multi-token forward (prefill) for qwen4_exp.
//!
//! [`decode_step_into`](crate::trunk_gpu::decode_step_into) advances one position
//! and sweeps every weight once per token, so a prompt prefilled through it costs
//! `len` full weight sweeps (~5.8 tok/s on the 180B). This runs a chunk of `n`
//! tokens LAYER-MAJOR instead: every layer sees all `n` rows before the next layer
//! runs, so each linear is one `weight_gemm` and each routed expert is read once
//! for all the rows routed to it.
//!
//! Layer-major is exact, not an approximation: every piece of sequence state
//! (GDN recurrence + conv ring, PLE dilated conv ring, QSA KV cache) belongs to
//! ONE layer and is advanced in token order within that layer, which is all the
//! causal order the model has. The numbers still differ from the per-token path
//! in the last bits — Opus GEMMs quantise activations (W8A8/W4A8) where the GEMV
//! does not, and the expert sum is accumulated in a different order — so the two
//! are compared statistically (argmax, max|Δlogit|, PPL), never by hash.
//!
//! What still runs per row: the hyper-connection norm/collapse/inject, the PLE
//! tail, the QSA projection split and block selection + attention, and top-k
//! routing. None of them read a weight matrix, so they cost launches, not
//! bandwidth. Fuse them if a trace says they matter.

use crate::attn_gpu::{qsa_select_attend, QsaCache, QsaScratch, QsaWeights};
use crate::config::Qwen4ExpConfig;
use crate::gdn::{GdnState, GdnWeights};
use crate::hc_gpu::HcWeights;
use crate::moe_gpu::{capture_routed_input, ExpertStack, MoeWeights, ROUTING_TRACE};
use crate::ngram::NgramHasher;
use crate::ngram_rows::NgramRows;
use crate::ple_gpu::ple_tail;
use crate::trunk_gpu::{TokenMixer, TrunkScratch, TrunkState, TrunkWeights};
use hipfire_rdna::{DType, Gpu, GpuTensor, HipError, HipResult};
use hipfire_runtime::weight_pager::page_timing;
use hipfire_runtime::weights::{
    weight_gemm_oq4_act, weight_gemm_rows_bf16_route, weight_gemm_rows_shared_x,
    weight_gemm_rows_shared_x_routed, weight_gemm_takes_rotated_bf16, weight_gemv, WeightTensor,
};

/// Every batched linear in this module. Oq4G256 runs at f16 ACTIVATIONS rather
/// than `weight_gemm`'s default small-batch int4: on the shipped 180B, held-out
/// PPL (4095 tokens) was 4.0868 at the default, 4.0709 at A8, 4.0550 at A16,
/// against 4.0411 per-token — and A16 was no slower (128 s vs 136 s).
/// The shared expert's gate/up activation width off the bf16 chain: A16, as
/// [`weight_gemm`] runs Oq4 (one rotated bf16 x for both, on hipBLASLt).
/// `HIPFIRE_QWEN4EXP_SHARED_A16=0` = the old A8 (a rotation, an int8 quantize
/// and an mmq GEMM per weight).
fn shared_act_bits() -> Option<u8> {
    (std::env::var("HIPFIRE_QWEN4EXP_SHARED_A16").as_deref() != Ok("0")).then_some(16)
}

fn weight_gemm(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
) -> HipResult<()> {
    weight_gemm_oq4_act(gpu, w, x, y, n, Some(16))
}

/// Row `t` of a row-major `[rows, width]` buffer.
fn row(t: &GpuTensor, r: usize, width: usize) -> GpuTensor {
    t.sub_offset(r * width, width)
}

/// The first `n` rows of a row-major `[rows, width]` buffer.
fn rows(t: &GpuTensor, n: usize, width: usize) -> GpuTensor {
    t.sub_offset(0, n * width)
}

fn bits(v: usize) -> f32 {
    f32::from_bits(v as u32)
}

/// Chunk-wide scratch, `rows` tokens deep. Separate from [`TrunkScratch`] (one
/// row) so the decode path's buffers — and therefore its output — are untouched.
pub struct BatchScratch {
    rows: usize,
    wide: GpuTensor,
    /// The streams as f16, for the fused read (it moves half the bytes).
    /// `wide_half` says which copy is current; [`wide_as`] converts.
    wide16: GpuTensor,
    wide_half: std::cell::Cell<bool>,
    /// The last layer's MLP ran for the last row only, so `wide` is owed the
    /// other rows' ([`finish_last_layer`]).
    tail_due: std::cell::Cell<bool>,
    /// An [`Owed::Routed`] block's seed is `block_out` f32 (the shared expert
    /// off the bf16 chain), not `m_sh` bf16.
    m_seed_f32: std::cell::Cell<bool>,
    mixed: GpuTensor,
    block_out: GpuTensor,
    collapsed: GpuTensor,
    // hyper-connections
    hc_normed: GpuTensor,
    hc_lowrank: GpuTensor,
    hc_mix: GpuTensor,
    hc_inject: GpuTensor,
    /// `[rows, hc]` per-stream RMS scales of the fused read.
    hc_scale: GpuTensor,
    /// `[rows, hc, 4]` per-stream inject dots of the split read.
    hc_inj_part: GpuTensor,
    // PLE
    ple_key: GpuTensor,
    ple_value: GpuTensor,
    ple_out: GpuTensor,
    // Gated DeltaNet
    g_qkv: GpuTensor,
    g_z: GpuTensor,
    g_alpha: GpuTensor,
    g_beta: GpuTensor,
    g_q_raw: GpuTensor,
    g_k_raw: GpuTensor,
    g_v: GpuTensor,
    g_q: GpuTensor,
    g_k: GpuTensor,
    g_attn: GpuTensor,
    g_gated: GpuTensor,
    // sparse attention
    q_qg: GpuTensor,
    q_query: GpuTensor,
    q_gate: GpuTensor,
    q_qn: GpuTensor,
    q_k: GpuTensor,
    q_kn: GpuTensor,
    q_v: GpuTensor,
    q_ix_qk: GpuTensor,
    q_ix_q: GpuTensor,
    q_gated: GpuTensor,
    // MoE
    m_logits: GpuTensor,
    m_idx: GpuTensor,
    m_w: GpuTensor,
    /// Token rows grouped by expert, `[rows * k]` i32-as-f32 — one upload per layer.
    m_rows: GpuTensor,
    m_scale: GpuTensor,
    m_x: GpuTensor,
    m_gu: GpuTensor,
    m_inter: GpuTensor,
    m_eo: GpuTensor,
    m_x16: GpuTensor,
    m_inv: GpuTensor,
    m_tiles_gu: GpuTensor,
    m_tiles_dn: GpuTensor,
    /// The router's picks where the host reads them without draining the
    /// queue: `[rows * k]` ids, then `[rows * k]` weights.
    /// `HIPFIRE_QWEN4EXP_ROUTE_TAP=0` = the synchronous downloads.
    m_route: Option<hipfire_rdna::HostTap>,
    m_sg: GpuTensor,
    m_su: GpuTensor,
    m_sinter: GpuTensor,
    m_sgate: GpuTensor,
    /// `[rows, hidden]`: the shared expert's output on the small-rows path.
    m_sh: GpuTensor,
    /// `[rows, vocab]`, only when a caller asks for every position's logits.
    logits: Option<GpuTensor>,
}

impl BatchScratch {
    pub fn new(gpu: &mut Gpu, cfg: &Qwen4ExpConfig, rows: usize) -> HipResult<Self> {
        let hc = cfg.gated_residual.count;
        let width = hc * cfg.hidden;
        let d = &cfg.deltanet;
        let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let ix = &cfg.indexer;
        let m = &cfg.moe;
        let k_span = d.key_heads * d.key_head_dim;
        let v_span = d.z_dim();
        let z = |g: &mut Gpu, per_row: usize| g.zeros(&[(rows * per_row).max(1)], DType::F32);
        let g_tiles = |g: &mut Gpu, n: usize| g.zeros(&[4 * n.max(1)], DType::F32);
        Ok(Self {
            rows,
            wide: z(gpu, width)?,
            wide16: z(gpu, width.div_ceil(2))?,
            wide_half: std::cell::Cell::new(false),
            tail_due: std::cell::Cell::new(false),
            m_seed_f32: std::cell::Cell::new(false),
            mixed: z(gpu, cfg.hidden)?,
            block_out: z(gpu, cfg.hidden)?,
            collapsed: z(gpu, cfg.hidden)?,
            hc_normed: z(gpu, width)?,
            hc_lowrank: z(gpu, cfg.gated_residual.lowrank)?,
            hc_mix: z(gpu, width)?,
            hc_inject: z(gpu, hc)?,
            hc_scale: z(gpu, hc)?,
            // hc_read_split_g's group partials (hidden / 256 per stream, 5 each);
            // hc_read_split_rows uses the first hc * 4.
            hc_inj_part: z(gpu, hc * (cfg.hidden / 256).max(1) * 5)?,
            ple_key: z(gpu, width)?,
            ple_value: z(gpu, cfg.hidden)?,
            ple_out: z(gpu, width)?,
            g_qkv: z(gpu, d.qkv_dim())?,
            g_z: z(gpu, v_span)?,
            g_alpha: z(gpu, d.value_heads)?,
            g_beta: z(gpu, d.value_heads)?,
            g_q_raw: z(gpu, k_span)?,
            g_k_raw: z(gpu, k_span)?,
            g_v: z(gpu, v_span)?,
            g_q: z(gpu, v_span)?,
            g_k: z(gpu, v_span)?,
            g_attn: z(gpu, v_span)?,
            g_gated: z(gpu, v_span)?,
            q_qg: z(gpu, nh * hd * 2)?,
            q_query: z(gpu, nh * hd)?,
            q_gate: z(gpu, nh * hd)?,
            q_qn: z(gpu, nh * hd)?,
            q_k: z(gpu, nkv * hd)?,
            q_kn: z(gpu, nkv * hd)?,
            q_v: z(gpu, nkv * hd)?,
            q_ix_qk: z(gpu, (ix.n_heads + ix.kv_heads) * ix.head_dim)?,
            q_ix_q: z(gpu, ix.n_heads * ix.head_dim)?,
            q_gated: z(gpu, nh * hd)?,
            // + 1: the shared gate logit under `router_sg`.
            m_logits: z(gpu, m.num_experts + 1)?,
            m_idx: z(gpu, m.experts_per_tok + 1)?,
            m_w: z(gpu, m.experts_per_tok)?,
            m_rows: z(gpu, m.experts_per_tok)?,
            m_scale: z(gpu, m.experts_per_tok)?,
            // Sized for every routed row of the chunk at once (k per token, +1
            // for the small-rows path's shared slot): the grouped path runs all
            // experts in one launch.
            m_x: z(gpu, m.experts_per_tok * cfg.hidden)?,
            m_gu: z(gpu, (m.experts_per_tok + 1) * 2 * m.intermediate)?,
            m_inter: z(gpu, m.experts_per_tok * m.intermediate)?,
            m_eo: z(gpu, (m.experts_per_tok + 1) * cfg.hidden)?,
            m_x16: z(gpu, m.experts_per_tok * cfg.hidden / 2)?,
            m_inv: z(gpu, m.experts_per_tok)?,
            // {ptr, row0|nrows} u64 pairs, at most one tile per routed row plus
            // one partial per expert: 4 f32 slots per tile.
            m_tiles_gu: g_tiles(gpu, rows * m.experts_per_tok + m.num_experts)?,
            m_tiles_dn: g_tiles(gpu, rows * m.experts_per_tok + m.num_experts)?,
            m_route: (std::env::var("HIPFIRE_QWEN4EXP_ROUTE_TAP").as_deref() != Ok("0"))
                // Picks and weights (2 x rows x k), then the grouped path's
                // tables: sorted rows, inverse map, two tile tables.
                .then(|| gpu.host_tap(12 * rows * m.experts_per_tok + 8 * m.num_experts))
                .flatten(),
            m_sg: z(gpu, m.shared_intermediate)?,
            m_su: z(gpu, m.shared_intermediate)?,
            m_sinter: z(gpu, m.shared_intermediate)?,
            m_sgate: z(gpu, 1)?,
            m_sh: z(gpu, cfg.hidden)?,
            logits: None,
        })
    }

    /// Tokens per chunk this scratch holds.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Row `r`'s final WIDE residual from the last [`prefill_chunk_into`] — the
    /// MTP head's trunk input for that position.
    pub fn wide_row(&self, cfg: &Qwen4ExpConfig, r: usize) -> GpuTensor {
        row(&self.wide, r, cfg.gated_residual.count * cfg.hidden)
    }

    /// The first `n` rows of the final WIDE residual (`[n, width]`).
    pub fn wide_rows(&self, cfg: &Qwen4ExpConfig, n: usize) -> GpuTensor {
        rows(&self.wide, n, cfg.gated_residual.count * cfg.hidden)
    }

    /// `[rows, vocab]` logits of the last [`prefill_chunk_into`] that asked for
    /// them; row `t` predicts the token after chunk position `t`.
    pub fn all_logits(&self) -> Option<&GpuTensor> {
        self.logits.as_ref()
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            rows: _,
            m_seed_f32: _,
            wide,
            wide16,
            wide_half: _,
            tail_due: _,
            mixed,
            block_out,
            collapsed,
            hc_normed,
            hc_lowrank,
            hc_mix,
            hc_inject,
            hc_scale,
            hc_inj_part,
            ple_key,
            ple_value,
            ple_out,
            g_qkv,
            g_z,
            g_alpha,
            g_beta,
            g_q_raw,
            g_k_raw,
            g_v,
            g_q,
            g_k,
            g_attn,
            g_gated,
            q_qg,
            q_query,
            q_gate,
            q_qn,
            q_k,
            q_kn,
            q_v,
            q_ix_qk,
            q_ix_q,
            q_gated,
            m_logits,
            m_idx,
            m_w,
            m_rows,
            m_scale,
            m_x,
            m_gu,
            m_inter,
            m_eo,
            m_x16,
            m_inv,
            m_tiles_gu,
            m_tiles_dn,
            m_route,
            m_sg,
            m_su,
            m_sinter,
            m_sgate,
            m_sh,
            logits,
        } = self;
        for t in [
            wide, wide16, mixed, block_out, collapsed, hc_normed, hc_lowrank, hc_mix, hc_inject,
            hc_scale, ple_key, ple_value, ple_out, g_qkv, g_z, g_alpha, g_beta, g_q_raw, g_k_raw,
            g_v, g_q, g_k, g_attn, g_gated, q_qg, q_query, q_gate, q_qn, q_k, q_kn, q_v, q_ix_qk,
            q_ix_q, q_gated, m_logits, m_idx, m_w, m_rows, m_scale, m_x, m_gu, m_inter, m_eo, m_sg,
            m_su, m_sinter, m_sgate, m_sh, m_x16, m_inv, m_tiles_gu, m_tiles_dn,
        ]
        .into_iter()
        .chain([hc_inj_part])
        .chain(logits)
        {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = m_route {
            gpu.free_host_tap(t);
        }
    }
}

/// Bring the first `n` rows of the streams into f32 (`half` false) or f16.
fn wide_as(gpu: &mut Gpu, b: &BatchScratch, n: usize, width: usize, half: bool) -> HipResult<()> {
    if b.wide_half.get() != half {
        let (w, h) = (rows(&b.wide, n, width), &b.wide16);
        if half {
            gpu.hc_streams_cast(&w, h, n * width, true)?;
        } else {
            gpu.hc_streams_cast(h, &w, n * width, false)?;
        }
        b.wide_half.set(half);
    }
    Ok(())
}

/// `HIPFIRE_QWEN4EXP_HC_F16=0`: the fused read keeps f32 streams.
fn hc_f16_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_HC_F16").as_deref() != Ok("0"))
}

/// Whether [`hc_read_rows`] can take the fused read: an unscaled Oq4 mix_down
/// on the bf16 hipBLASLt route, an F16 (transposed, see `block_inject_t`) or
/// absent inject projection, and FWHT
/// groups that tile the row. `HIPFIRE_QWEN4EXP_HC_FUSED=0` is the debug A/B.
fn hc_read_fused_ok(gpu: &mut Gpu, w: &HcWeights, n: usize, hidden: usize, hc: usize) -> bool {
    let width = hc * hidden;
    let md = &w.mix_down;
    std::env::var("HIPFIRE_QWEN4EXP_HC_FUSED").as_deref() != Ok("0")
        && hidden % 256 == 0
        && hidden <= 4096
        && hc <= 4
        && matches!(md.gpu_dtype, DType::Oq4G256 | DType::Oq8G256)
        && md.awq_scale.is_none()
        && md.k == width
        && n > Gpu::GEMV_ROWS_MAX
        && w.block_inject.as_ref().map_or(true, |bi| {
            w.block_inject_t.is_some() && (bi.m, bi.k) == (hc, width)
        })
        && gpu.opus_dense_bf16_route(n, width)
}

/// Whether [`hc_read_rows`] can take the split read (`hc_read_split_rows`):
/// few rows, an unscaled Oq4 mix_down (fed pre-rotated) and an F16
/// (transposed) or absent inject projection. `HIPFIRE_QWEN4EXP_HC_SPLIT=0` is
/// the debug A/B.
/// The split read's per-group form (`hc_read_split_g`: one block per 256-group,
/// the rms scale applied by the mix-down GEMV and the input map). One block per
/// stream ran ~14.6 us in a Flash-Next verify, latency-bound on four CUs.
/// `HIPFIRE_QWEN4EXP_HC_SPLIT_G=0` is the debug A/B.
pub(crate) fn hc_read_split_g_ok(w: &HcWeights, n: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_HC_SPLIT_G").as_deref() != Ok("0"))
        && (1..=4).contains(&n)
        && w.mix_down.k % 1024 == 0
}

/// The split reads' view of `mix_down`: whether its codes are 8-bit (Oq8G256;
/// else Oq4G256, the same FWHT-256 frame) and the f32 scale tail.
pub(crate) fn md_split(md: &hipfire_runtime::weights::WeightTensor) -> (bool, GpuTensor) {
    let w8 = md.gpu_dtype == DType::Oq8G256;
    let codes = md.m * md.k / if w8 { 1 } else { 2 };
    (w8, md.buf.sub_offset(codes, md.m * (md.k / 256) * 4))
}

pub(crate) fn hc_read_split_ok(w: &HcWeights, n: usize, hidden: usize, hc: usize) -> bool {
    let width = hc * hidden;
    let md = &w.mix_down;
    n <= Gpu::GEMV_ROWS_MAX
        && std::env::var("HIPFIRE_QWEN4EXP_HC_SPLIT").as_deref() != Ok("0")
        && hidden % 256 == 0
        && hidden <= 4096
        && hc <= 4
        && matches!(md.gpu_dtype, DType::Oq4G256 | DType::Oq8G256)
        && md.awq_scale.is_none()
        && md.k == width
        && w.block_inject.as_ref().map_or(true, |bi| {
            w.block_inject_t.is_some() && (bi.m, bi.k) == (hc, width)
        })
}

/// What the previous block left for the next read to write into the streams.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Owed {
    No,
    /// `b.block_out`, f32.
    F32,
    /// `b.block_out`'s storage, as the bf16 its GEMM produced.
    Bf16,
    /// An MoE block left uncombined ([`moe_rows`]): the shared expert's bf16
    /// down product in `b.m_sh`, its gate logits in `b.m_sgate`, the sorted
    /// f16 expert rows in `b.m_eo`, and the inverse map and weights in the tap.
    Routed,
}

/// The f32 `b.block_out` of an [`Owed::Routed`] block, for a consumer that
/// cannot take it uncombined.
fn moe_block_materialize(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    b: &BatchScratch,
    n: usize,
) -> HipResult<()> {
    let (hidden, k) = (cfg.hidden, cfg.moe.experts_per_tok);
    let (seed, sgate, eo, inv, wts) = routed_parts(cfg, b, n);
    let out = rows(&b.block_out, n, hidden);
    gpu.moe_shared_gate_rows(&seed, &sgate, &out, hidden as i32, n)?;
    gpu.moe_combine_sorted(&b.block_out, &eo, &inv, &wts, hidden, k, n, true)
}

/// `(seed bf16, shared gate logits, sorted f16 expert rows, inv, weights)` of an
/// [`Owed::Routed`] block.
fn routed_parts(
    cfg: &Qwen4ExpConfig,
    b: &BatchScratch,
    n: usize,
) -> (GpuTensor, GpuTensor, GpuTensor, GpuTensor, GpuTensor) {
    let (hidden, k) = (cfg.hidden, cfg.moe.experts_per_tok);
    let t = b.m_route.as_ref().expect("a routed block needs the tap");
    (
        if b.m_seed_f32.get() {
            rows(&b.block_out, n, hidden)
        } else {
            bf16_view(&b.m_sh, n * hidden)
        },
        rows(&b.m_sgate, n, 1),
        rows(&b.m_eo, n * k, hidden),
        t.tensor(3 * b.rows * k, n * k),
        t.tensor(b.rows * k, n * k),
    )
}

/// How [`hc_read_rows`] will run: `(split, fused, owed_fused, sh)`. `sh`: f16
/// streams for the fused read of the chunk's own streams, when it also applies
/// any owed write and feeds an f16 mix; every other path reads f32. With
/// `owed_fused && sh` the read takes the owed block as bf16.
fn hc_read_mode(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &HcWeights,
    b: &BatchScratch,
    streams: &GpuTensor,
    n: usize,
    owed: bool,
) -> (bool, bool, bool, bool) {
    let (hc, hidden) = (cfg.gated_residual.count, cfg.hidden);
    let split = hc_read_split_ok(w, n, hidden, hc);
    let fused = !split && hc_read_fused_ok(gpu, w, n, hidden, hc);
    let owed_fused = owed
        && fused
        && w.block_inject.is_some()
        && std::env::var("HIPFIRE_QWEN4EXP_HC_OWED_FUSED").as_deref() != Ok("0");
    let sh = fused
        && owed == owed_fused
        && hc_f16_enabled()
        && std::ptr::eq(streams, &b.wide)
        && w.mix_up.gpu_dtype == DType::Q8_0
        && gpu.q8_0_f16out_hipblaslt_ok(hc * hidden, w.mix_up.k, n);
    (split, fused, owed_fused, sh)
}

/// Batched [`crate::hc_gpu::hc_read`] over `n` rows of `streams`. `owed`: the
/// previous block's write (`b.block_out` gated by `b.hc_inject`) has not been
/// applied to `streams` yet; the split read fuses it, other paths apply it first.
#[allow(clippy::too_many_arguments)]
fn hc_read_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &HcWeights,
    b: &BatchScratch,
    streams: &GpuTensor,
    mixed_out: &GpuTensor,
    n: usize,
    owed: Owed,
) -> HipResult<()> {
    let hc = cfg.gated_residual.count;
    let hidden = cfg.hidden;
    let width = hc * hidden;
    let inv = 1.0 / hc as f32;

    let (split, fused, owed_fused, sh) = hc_read_mode(gpu, cfg, w, b, streams, n, owed != Owed::No);
    // Only the fused f16 read takes a block that is not f32.
    let owed_kind = match owed {
        Owed::Routed if !(owed_fused && sh) => {
            moe_block_materialize(gpu, cfg, b, n)?;
            Owed::F32
        }
        Owed::Bf16 if !(owed_fused && sh) => {
            return Err(HipError::new(
                0,
                "hc_read_rows: a bf16 block needs the fused f16 read",
            ));
        }
        o => o,
    };
    let owed = owed_kind != Owed::No;
    wide_as(gpu, b, n, width, sh)?;

    if split && hc_read_split_g_ok(w, n) {
        let (normed, xrot) = (rows(&b.hc_normed, n, width), rows(&b.hc_mix, n, width));
        let inj = w.block_inject.is_some();
        gpu.hc_read_split_g(
            &rows(streams, n, width),
            owed.then_some((&b.block_out, &b.hc_inject)),
            &w.hc_norm,
            w.block_inject_t.as_ref().filter(|_| inj),
            &normed,
            &xrot,
            &b.hc_inj_part,
            hidden,
            hc,
            n,
        )?;
        let md = &w.mix_down;
        let (w8, ws) = md_split(md);
        gpu.gemv_oq4_rows_w4s(
            &md.buf,
            &ws,
            &xrot,
            &b.hc_lowrank,
            md.m,
            md.k,
            n,
            &b.hc_inj_part,
            hidden,
            cfg.rms_norm_eps,
            w8,
        )?;
        let x_out = rows(mixed_out, n, hidden);
        let inject = inj.then_some(&b.hc_inject);
        let eps = cfg.rms_norm_eps;
        if w.mix_inj_rows(
            gpu,
            &b.hc_lowrank,
            &normed,
            &b.hc_inj_part,
            &x_out,
            inject,
            n,
            hidden,
            hc,
            inv,
            eps,
        )? {
            return Ok(());
        }
        w.mix_gate_rows(gpu, &b.hc_lowrank, &b.hc_mix, n, inv)?;
        return gpu.hc_input_map_inj_g(
            &b.hc_mix,
            &normed,
            &rows(mixed_out, n, hidden),
            &b.hc_inj_part,
            &b.hc_inject,
            inj,
            hidden,
            hc,
            inv,
            cfg.rms_norm_eps,
            n,
        );
    }
    if split {
        // Write + norm + rotation + inject dots in one (stream, row)-split
        // pass; the rotated rows borrow `hc_mix` (consumed by mix_down before
        // mix_gate_rows writes it).
        let (normed, xrot) = (rows(&b.hc_normed, n, width), rows(&b.hc_mix, n, width));
        let inj = w
            .block_inject
            .is_some()
            .then(|| rows(&b.hc_inj_part, n, hc * 4));
        gpu.hc_read_split_rows(
            &rows(streams, n, width),
            owed.then_some((&b.block_out, &b.hc_inject)),
            &w.hc_norm,
            w.block_inject_t.as_ref().filter(|_| inj.is_some()),
            &normed,
            &xrot,
            &b.hc_inj_part,
            hidden,
            hc,
            cfg.rms_norm_eps,
            n,
        )?;
        let md = &w.mix_down;
        let (w8, ws) = md_split(md);
        gpu.gemv_rows(
            if w8 { "gemv_oq8_rows" } else { "gemv_oq4_rows" },
            &md.buf,
            Some(&ws),
            &xrot,
            &b.hc_lowrank,
            md.m,
            md.k,
            n,
        )?;
        w.mix_gate_rows(gpu, &b.hc_lowrank, &b.hc_mix, n, inv)?;
        return gpu.hc_input_map_inj_rows(
            &b.hc_mix,
            &normed,
            &rows(mixed_out, n, hidden),
            inj.as_ref(),
            &b.hc_inject,
            hidden,
            hc,
            inv,
            n,
        );
    }
    // The fused read applies an owed write as it loads the streams (it reads
    // the old gates from `hc_inject` before writing its own projections there).
    if owed && !owed_fused {
        hc_write_rows(gpu, cfg, b, streams, &b.block_out, n)?;
    }

    if fused {
        // Norm, inject dots and the rotated bf16 mix_down operand in one pass;
        // the f32 normed row is never written (input_map rebuilds it) and the
        // sigmoid runs on read. The bf16 operand borrows `hc_normed`.
        let x16 = b.hc_normed.sub_offset(0, n * width / 2);
        let block16 = bf16_view(&b.block_out, n * hidden);
        let parts = if owed_kind == Owed::Routed {
            routed_parts(cfg, b, n)
        } else {
            let z = || b.block_out.sub_offset(0, 1);
            (z(), z(), z(), z(), z())
        };
        let st = if sh {
            b.wide16.sub_offset(0, n * width / 2)
        } else {
            rows(streams, n, width)
        };
        gpu.hc_norm_read_rows(
            &st,
            sh,
            &w.hc_norm,
            w.block_inject_t.as_ref(),
            &rows(&b.hc_scale, n, hc),
            &x16,
            &rows(&b.hc_inject, n, hc),
            owed_fused.then_some(match owed_kind {
                Owed::Bf16 => &block16,
                Owed::Routed => &parts.0,
                _ => &b.block_out,
            }),
            (owed_kind == Owed::Routed).then_some((
                &parts.1,
                &parts.2,
                &parts.3,
                &parts.4,
                cfg.moe.experts_per_tok,
            )),
            hidden,
            hc,
            cfg.rms_norm_eps,
            n,
        )?;
        gpu.gemm_oq4_bf16x_hipblaslt(
            &w.mix_down.buf,
            &x16,
            &b.hc_lowrank,
            w.mix_down.m,
            w.mix_down.k,
            n,
            w.mix_down.gpu_dtype == DType::Oq8G256,
        )?;
        // mix_up straight to an f16 pre-sigmoid mix when hipBLASLt has the
        // kernel (Q8_0, short K: ~3x the WMMA GEMM), else the f32 GEMM.
        let lr = w.mix_up.k;
        gpu.hc_scaled_silu(&b.hc_lowrank, &b.hc_lowrank, (n * lr) as i32, inv)?;
        let mix_f16 = w.mix_up.gpu_dtype == DType::Q8_0
            && gpu.gemm_q8_0_f16out_hipblaslt(
                &w.mix_up.buf,
                &rows(&b.hc_lowrank, n, lr),
                &b.hc_mix.sub_offset(0, n * width / 2),
                width,
                lr,
                n,
            )?;
        if !mix_f16 {
            hipfire_runtime::weights::weight_gemm(gpu, &w.mix_up, &b.hc_lowrank, &b.hc_mix, n)?;
        }
        gpu.hc_input_map_norm_sig_rows(
            &rows(&b.hc_mix, n, width),
            mix_f16,
            &st,
            sh,
            &rows(&b.hc_scale, n, hc),
            &w.hc_norm,
            &rows(mixed_out, n, hidden),
            hidden as i32,
            hc as i32,
            n,
        )?;
        if w.block_inject.is_some() {
            gpu.hc_inject_gate(&b.hc_inject, &b.hc_inject, (n * hc) as i32, inv)?;
        }
        return Ok(());
    }

    // The norm weight spans ONE row's hc streams; the row-batched launch reads
    // it per row (grid.y = row), not as n*hc groups.
    gpu.hc_grouped_rmsnorm_rows(
        &rows(streams, n, width),
        &w.hc_norm,
        &rows(&b.hc_normed, n, width),
        hidden as i32,
        hc as i32,
        cfg.rms_norm_eps,
        n,
    )?;
    weight_gemm(gpu, &w.mix_down, &b.hc_normed, &b.hc_lowrank, n)?;
    w.mix_gate_rows(gpu, &b.hc_lowrank, &b.hc_mix, n, inv)?;
    gpu.hc_input_map_perchannel_rows(
        &rows(&b.hc_mix, n, width),
        &rows(&b.hc_normed, n, width),
        &rows(mixed_out, n, hidden),
        hidden as i32,
        hc as i32,
        n,
    )?;
    if let Some(bi) = w.block_inject.as_ref() {
        weight_gemm(gpu, bi, &b.hc_normed, &b.hc_inject, n)?;
        gpu.hc_inject_gate(&b.hc_inject, &b.hc_inject, (n * hc) as i32, inv)?;
    }
    Ok(())
}

/// Batched [`crate::hc_gpu::hc_write`]: needs the inject gates the matching
/// [`hc_read_rows`] left in `b.hc_inject`.
fn hc_write_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    b: &BatchScratch,
    streams: &GpuTensor,
    block_out: &GpuTensor,
    n: usize,
) -> HipResult<()> {
    let hc = cfg.gated_residual.count;
    let width = hc * cfg.hidden;
    gpu.hc_residual_inject_rows(
        &rows(streams, n, width),
        &rows(block_out, n, cfg.hidden),
        &rows(&b.hc_inject, n, hc),
        cfg.hidden as i32,
        hc as i32,
        n,
    )
}

/// [`gdn_rows`]' gates, conv + SiLU split and Q/K norms as separate launches
/// (Q/K left at the key-head count in `g_q_raw` / `g_k_raw`).
#[allow(clippy::too_many_arguments)]
fn gdn_rows_prep_unfused(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &GdnWeights,
    b: &BatchScratch,
    st: &GdnState,
    qkv: &GpuTensor,
    n: usize,
    snap: Option<(&GpuTensor, &GpuTensor, Option<&GpuTensor>)>,
    l2: bool,
) -> HipResult<()> {
    let d = &cfg.deltanet;
    let hd = d.key_head_dim;
    let vh = d.value_heads;
    gpu.fused_sigmoid_alpha_gate_f32_batched(&b.g_beta, &b.g_alpha, &w.dt_bias, &w.a_log, vh, n)?;
    // With `snap`, the per-row state checkpoints land in it (row t's state
    // AFTER token t), which is what speculative rollback restores from.
    gpu.conv1d_silu_split_f32_n_opts(
        &b.g_q_raw,
        &b.g_k_raw,
        &b.g_v,
        qkv,
        &w.conv_weight,
        &st.conv,
        d.key_heads * hd,
        d.z_dim(),
        n,
        snap.map(|(_, conv, _)| conv),
    )?;
    if !l2 {
        return Ok(());
    }
    gpu.fused_qk_l2_norm_scale_f32_batched(
        &b.g_q_raw,
        &b.g_k_raw,
        d.key_heads,
        hd,
        1.0 / (hd as f32).sqrt(),
        cfg.rms_norm_eps,
        n,
    )?;
    Ok(())
}

/// Batched [`crate::gdn::gdn_decode_step`]: the recurrence and the conv ring both
/// advance `n` steps inside one launch, in token order.
#[allow(clippy::too_many_arguments)]
fn gdn_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &GdnWeights,
    b: &BatchScratch,
    st: &GdnState,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
    snap: Option<(&GpuTensor, &GpuTensor, Option<&GpuTensor>)>,
    y_bf16: bool,
) -> HipResult<bool> {
    let d = &cfg.deltanet;
    let hd = d.key_head_dim;
    let vh = d.value_heads;

    let ratio = d.value_per_key();
    // Where the chunked WMMA recurrence below cannot run, the gates, conv,
    // norms and interleave are one launch (bit-identical).
    let wmma_ok = snap.is_none() && n >= 64 && hd == 128 && d.value_head_dim == 128;
    let prep = !wmma_ok && crate::gdn::gdn_prep_ok(cfg);
    // qkv and z as the bf16 hipBLASLt writes, where their readers take it (the
    // gfx1151 conv and the sigmoid gate norm): the f32 copies were a widening
    // pass each, of values that are bf16 anyway. Bit-identical.
    // `HIPFIRE_QWEN4EXP_GDN_BF16=0` = the f32 copies.
    let (qkv16, z16) = (
        bf16_view(&b.g_qkv, n * w.in_proj_qkv.m),
        bf16_view(&b.g_z, n * w.in_proj_z.m),
    );
    let narrow = wmma_ok
        && !prep
        && d.output_gate_sigmoid
        && gpu.arch_caps.is_gfx1151()
        && std::env::var("HIPFIRE_QWEN4EXP_GDN_BF16").as_deref() != Ok("0")
        && weight_gemm_rows_bf16_route(
            gpu,
            x,
            &[
                (&w.in_proj_qkv, &qkv16),
                (&w.in_proj_z, &z16),
                (&w.in_proj_a, &b.g_alpha),
                (&w.in_proj_b, &b.g_beta),
            ],
            n,
            Some(16),
        )?;
    let (qkv, z) = if narrow {
        (&qkv16, &z16)
    } else {
        (&b.g_qkv, &b.g_z)
    };
    if !narrow {
        // One rotation of x for all four; a and b land straight in alpha/beta,
        // which the gate kernel rewrites in place.
        weight_gemm_rows_shared_x(
            gpu,
            x,
            &[
                (&w.in_proj_qkv, &b.g_qkv),
                (&w.in_proj_z, &b.g_z),
                (&w.in_proj_a, &b.g_alpha),
                (&w.in_proj_b, &b.g_beta),
            ],
            &[
                w.in_proj_qkvz.as_ref().map(|c| (0, c)),
                w.in_proj_ab.as_ref().map(|c| (2, c)),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>(),
            n,
            Some(16),
        )?;
    }
    // The chunked recurrence L2-norms q/k as it stages them (a pass over both
    // fewer, 0.4 ms a layer at 2.7K rows); the norm's two multiplies fold, so
    // not bit-identical to the separate kernel. Its fused gate norm is NOT
    // used: measured, the recurrence slows by 0.98 ms where the separate
    // gate norm is 0.54. `HIPFIRE_QWEN4EXP_GDN_L2_IN_KERNEL=0` = the pass.
    let l2_in_kernel = wmma_ok
        && vh % d.key_heads == 0
        && gpu.gdn_chunk_wmma_available()
        && std::env::var("HIPFIRE_QWEN4EXP_GDN_L2_IN_KERNEL").as_deref() != Ok("0");
    // The conv folded into the recurrence's loads: no f32 q/k/v round trip
    // (89 MB a layer at 2.7K rows). Bit-identical.
    // `HIPFIRE_QWEN4EXP_GDN_CONV_FUSED=0` = the separate conv kernel.
    // Only while a workgroup a head all fit at once (see the dispatch).
    let conv_fused = narrow
        && l2_in_kernel
        && std::env::var("HIPFIRE_QWEN4EXP_GDN_CONV_FUSED").as_deref() != Ok("0")
        && gpu.gdn_chunk_wmma_conv_fits(vh)?;
    if conv_fused {
        gpu.fused_sigmoid_alpha_gate_f32_batched(
            &b.g_beta, &b.g_alpha, &w.dt_bias, &w.a_log, vh, n,
        )?;
        if !gpu.gated_delta_net_chunk_wmma_conv_bf16(
            qkv,
            &w.conv_weight,
            &st.conv,
            &b.g_alpha,
            &b.g_beta,
            &st.recurrent,
            &b.g_attn,
            n,
            vh,
            d.key_heads,
            1.0 / (hd as f32).sqrt(),
            cfg.rms_norm_eps,
        )? {
            return Err(HipError::new(
                0,
                "gdn_rows: conv-fused recurrence unavailable",
            ));
        }
    } else {
        if prep {
            gpu.gdn_decode_prep_f32(
                &b.g_q,
                &b.g_k,
                &b.g_v,
                &b.g_qkv,
                &w.conv_weight,
                &st.conv,
                &b.g_beta,
                &b.g_alpha,
                &w.dt_bias,
                &w.a_log,
                d.key_heads,
                vh,
                hd,
                1.0 / (hd as f32).sqrt(),
                cfg.rms_norm_eps,
                n,
                snap.map(|(_, conv, _)| conv),
            )?;
        } else {
            gdn_rows_prep_unfused(gpu, cfg, w, b, st, qkv, n, snap, !l2_in_kernel)?;
        }

        // The chunked WMMA recurrence (the qwen35 prefill kernel, same 48/16-head
        // d=128 geometry) reads the normalized key-head q/k directly, so neither the
        // interleave copy nor the serial per-token kernel runs. Speculative verify
        // (`snap`) keeps the serial kernel's per-token checkpoints.
        let ran_wmma = wmma_ok
            && gpu.gated_delta_net_f32_chunk_wmma(
                &b.g_q_raw,
                &b.g_k_raw,
                &b.g_v,
                &b.g_alpha,
                &b.g_beta,
                &st.recurrent,
                &b.g_attn,
                n,
                vh,
                d.key_heads,
                l2_in_kernel,
                if l2_in_kernel {
                    1.0 / (hd as f32).sqrt()
                } else {
                    1.0
                },
                cfg.rms_norm_eps,
                None,
            )?;
        if l2_in_kernel && !ran_wmma {
            return Err(HipError::new(0, "gdn_rows: chunked recurrence unavailable"));
        }
        if ran_wmma || prep {
        } else if ratio > 1 {
            gpu.repeat_interleave_qk_f32_batched(
                &b.g_q_raw,
                &b.g_k_raw,
                &b.g_q,
                &b.g_k,
                d.key_heads,
                ratio,
                hd,
                n,
            )?;
        } else {
            let bytes = n * d.key_heads * hd * 4;
            gpu.memcpy_dtod_auto(&b.g_q.buf, &b.g_q_raw.buf, bytes)?;
            gpu.memcpy_dtod_auto(&b.g_k.buf, &b.g_k_raw.buf, bytes)?;
        }
        match snap {
            _ if ran_wmma => {}
            None => gpu.gated_delta_net_f32(
                &b.g_q,
                &b.g_k,
                &b.g_v,
                &b.g_alpha,
                &b.g_beta,
                &st.recurrent,
                &b.g_attn,
                n,
                vh,
                d.value_head_dim,
            )?,
            Some((rec, _, pre)) => gpu.gated_delta_net_f32_batch_seq_opts(
                &b.g_q,
                &b.g_k,
                &b.g_v,
                &b.g_alpha,
                &b.g_beta,
                &st.recurrent,
                &b.g_attn,
                n,
                vh,
                d.value_head_dim,
                Some(rec),
                pre,
            )?,
        }
    }
    // The gate norm writes out_proj's activation as the GEMM takes it
    // (rotated, bf16): one launch where there were two and an f32 round trip.
    if narrow
        && d.value_head_dim == 128
        && vh % 2 == 0
        && w.lora.is_empty()
        && weight_gemm_takes_rotated_bf16(gpu, &w.out_proj, y, n, Some(16))
        && std::env::var("HIPFIRE_QWEN4EXP_GATE_ROT").as_deref() != Ok("0")
    {
        let x16 = bf16_view(&b.g_gated, n * d.z_dim());
        gpu.gdn_gate_norm_rotate_bf16(&b.g_attn, z, &w.norm_weight, &x16, vh, n, cfg.rms_norm_eps)?;
        let yb = bf16_view(y, n * cfg.hidden);
        let yo = if y_bf16 { &yb } else { y };
        if weight_gemm_rows_bf16_route(gpu, &x16, &[(&w.out_proj, yo)], n, Some(16))? {
            return Ok(y_bf16);
        }
        return Err(HipError::new(0, "gdn_rows: out_proj left the bf16 route"));
    }
    if d.output_gate_sigmoid {
        gpu.gated_norm_sigmoid_f32(
            &b.g_attn,
            z,
            &w.norm_weight,
            &b.g_gated,
            vh as i32,
            d.value_head_dim as i32,
            n as i32,
            cfg.rms_norm_eps,
        )?;
    } else {
        let span = d.z_dim();
        for t in 0..n {
            gpu.gated_norm_f32(
                &row(&b.g_attn, t, span),
                &row(&b.g_z, t, span),
                &w.norm_weight,
                &row(&b.g_gated, t, span),
                vh,
                d.value_head_dim,
                cfg.rms_norm_eps,
            )?;
        }
    }
    weight_gemm(gpu, &w.out_proj, &b.g_gated, y, n)?;
    w.lora.apply(gpu, &b.g_gated, y, n)?;
    Ok(false)
}

/// Batched [`crate::attn_gpu::qsa_decode_step`]. The whole chunk's K/V/indexer
/// keys are written first; each row then selects over `visible[..=pos]`, which
/// never names a later position, so writing ahead is exact.
#[allow(clippy::too_many_arguments)]
/// The first `len` bf16 of an f32 scratch tensor, typed so a GEMM leaves its
/// bf16 product there unwidened.
fn bf16_view(t: &GpuTensor, len: usize) -> GpuTensor {
    let mut v = t.sub_offset(0, len.div_ceil(2));
    (v.dtype, v.shape) = (DType::BF16, vec![len]);
    v
}

fn qsa_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &QsaWeights,
    b: &BatchScratch,
    s: &QsaScratch,
    cache: &mut QsaCache,
    x: &GpuTensor,
    out: &GpuTensor,
    pos0: usize,
    n: usize,
    visible: &GpuTensor,
    out_bf16: bool,
) -> HipResult<bool> {
    let (qw, ix_qw) = (
        cfg.n_heads * cfg.head_dim,
        cfg.indexer.n_heads * cfg.indexer.head_dim,
    );
    // Every row's QSA attention in ONE launch: a causal WMMA attention over the
    // gathered prefix, with each row's block selection as a bitmask. While a
    // row's visible prefix fits the indexer budget it selects every block (its
    // attention is plain causal); past it, the selection is scored and top-k'd
    // for all rows at once. This replaced a per-row pool + score + top-k +
    // select + host sync + gather + attend.
    let ix = &cfg.indexer;
    let ratio = ix.compress_ratio;
    let l = pos0 + n;
    let nb_total = l / ratio;
    let words = nb_total.div_ceil(32).max(1);
    // Bounded by the selection kernel's LDS (~48K tokens); longer falls back.
    let batched = qsa_dense_enabled()
        && gpu.arch_caps.has_wmma_w32()
        && cfg.head_dim <= 256
        && words <= 512
        && nb_total <= 12_000;
    let dense = if batched { n } else { 0 };
    // `fused`: the query is final in `q_qn` and the gate is still in the bf16
    // `q_qg` row (only where every row takes the batched attention below).
    let fused = qsa_project_write(gpu, cfg, w, b, cache, x, pos0, n, visible, batched)?;
    // The gate writes o_proj's activation as the GEMM takes it (rotated,
    // bf16). `fused` implies every row is batched and head_dim 256.
    let gate_rot = fused
        && w.lora.is_empty()
        && weight_gemm_takes_rotated_bf16(gpu, &w.o_proj, out, n, Some(16))
        && std::env::var("HIPFIRE_QWEN4EXP_GATE_ROT").as_deref() != Ok("0");
    if batched {
        let mask = if nb_total > ix.block_topk() {
            // A pooled, rotated block key depends only on its positions' keys,
            // so blocks wholly below pos0 (committed) are kept across calls;
            // only the rest are pooled. A rollback or a reused prefix lowers
            // pos0, which drops the stale ones.
            let hd = ix.head_dim;
            let cached = qsa_pool_cached();
            let done = if cached {
                cache.pooled_n.min(pos0 / ratio)
            } else {
                0
            };
            let fresh = nb_total - done;
            let keys = if cached { &cache.pooled } else { &s.block_keys };
            if fresh > 0 {
                let out = keys.sub_offset(done * hd, fresh * hd);
                gpu.qsa_pool_norm_blocks(
                    &cache.ix_keys,
                    &visible.sub_offset(done * ratio, l - done * ratio),
                    &w.ix_k_norm,
                    &out,
                    &s.starts,
                    fresh as i32,
                    ratio as i32,
                    hd as i32,
                    cfg.rms_norm_eps,
                )?;
                gpu.rope_partial_interleaved_f32_batched(
                    &out,
                    &out,
                    &s.starts,
                    1,
                    0,
                    hd,
                    cfg.rotary_dim(),
                    cfg.rotary_dim(),
                    cfg.rope_theta,
                    fresh,
                    0,
                )?;
            }
            // Blocks at/after pos0 / ratio hold this call's (draft) rows.
            cache.pooled_n = pos0 / ratio;
            let m = gpu.alloc_tensor(&[n * words], DType::F32)?;
            gpu.qsa_select_rows_mask(
                &rows(&b.q_ix_q, n, ix_qw),
                keys,
                &m,
                n,
                pos0,
                ratio,
                ix.block_topk(),
                ix.n_heads,
                ix.head_dim,
                words,
                nb_total,
            )?;
            Some(m)
        } else {
            None
        };
        let r = (|| -> HipResult<()> {
            let splitk = cfg.head_dim == 256 && n <= Gpu::GEMV_ROWS_MAX && qsa_rows_splitk();
            let vis = visible.sub_offset(0, l);
            match mask.as_ref().filter(|_| splitk && qsa_gather_masked()) {
                // Only the blocks some row selects, and every row's open tail:
                // the split-K rows kernel reads nothing else.
                Some(m) => cache.gather_masked(
                    gpu,
                    cfg,
                    &vis,
                    l,
                    &s.gath_k,
                    &s.gath_v,
                    (m, words, n, ratio, (pos0 + 1) / ratio),
                )?,
                None => cache.gather(gpu, cfg, &vis, l, &s.gath_k, &s.gath_v)?,
            }
            let qn = rows(&b.q_qn, n, qw);
            let q = if cache.k_rotated() && !fused {
                let qr = rows(&b.q_query, n, qw);
                gpu.rotate_x_mq_batched(&qn, &qr, qw, n)?;
                qr
            } else {
                qn
            };
            let ctx = rows(if fused { &b.q_gate } else { &b.q_qg }, n, qw);
            let sel = mask.as_ref().map(|m| (m, words, ratio));
            if splitk {
                // A verify's few rows: the decode split-K kernel over the shared
                // gather, every row in one launch. The 64-row WMMA tile runs one
                // workgroup per head walking the whole prefix (~110 us a layer at
                // 2 rows against ~15 here). Past the indexer budget too, with
                // each row's block mask (bench_attn_splitk_rows, 2 rows: l 2000
                // 684 -> 71 us, l 8000 2860 -> 325; within 8e-5 of the WMMA).
                let part = gpu.alloc_tensor(&[n * cfg.n_heads * 32 * 258], DType::F32)?;
                let r = gpu.attention_slots_splitk_rows(
                    &q,
                    &s.gath_k,
                    &s.gath_v,
                    &ctx,
                    &part,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    l,
                    pos0 + 1,
                    n,
                    1.0 / 16.0,
                    sel,
                );
                gpu.free_tensor(part)?;
                r?;
            } else if cfg.head_dim == 256
                && std::env::var("HIPFIRE_QWEN4EXP_QSA_FA").as_deref() != Ok("0")
            {
                // 64 rows per workgroup, K/V staged once per tile as f16.
                let kv = cfg.n_kv_heads * l * cfg.head_dim;
                let (k16, v16) = (
                    s.gath_k16.sub_offset(0, kv / 2),
                    s.gath_v16
                        .sub_offset(0, cfg.n_kv_heads * l.div_ceil(16) * 16 * cfg.head_dim / 2),
                );
                gpu.convert_f32_to_f16_into(&s.gath_k, &k16, kv)?;
                gpu.qsa_v_tiles_f16(&s.gath_v, &v16, cfg.n_kv_heads, l)?;
                gpu.attention_qsa_prefill_wmma(
                    &q,
                    &k16,
                    &v16,
                    &ctx,
                    n,
                    l,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    pos0,
                    sel,
                )?;
            } else {
                gpu.attention_dflash_wmma_causal_hm(
                    &q,
                    &s.gath_k,
                    &s.gath_v,
                    &ctx,
                    n,
                    l,
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    pos0,
                    sel,
                )?;
            }
            if gate_rot {
                return gpu.qsa_gate_rotate_bf16(
                    &ctx,
                    &b.q_qg,
                    &bf16_view(&b.q_gated, n * qw),
                    cfg.n_heads,
                    n,
                );
            }
            if fused {
                return gpu.qsa_apply_output_gate_qg(
                    &ctx,
                    &b.q_qg,
                    &rows(&b.q_gated, n, qw),
                    cfg.head_dim,
                    n * qw,
                );
            }
            gpu.qsa_apply_output_gate(
                &ctx,
                &rows(&b.q_gate, n, qw),
                &rows(&b.q_gated, n, qw),
                (n * qw) as i32,
            )
        })();
        if let Some(m) = mask {
            gpu.free_tensor(m)?;
        }
        r?;
    }
    for t in dense..n {
        let n_vis = pos0 + t + 1;
        qsa_select_attend(
            gpu,
            cfg,
            w,
            s,
            cache,
            &row(&b.q_qn, t, qw),
            &row(&b.q_ix_q, t, ix_qw),
            &row(&b.q_gate, t, qw),
            &visible.sub_offset(0, n_vis),
            n_vis,
            &row(&b.q_gated, t, qw),
        )?;
    }
    if gate_rot {
        let x16 = bf16_view(&b.q_gated, n * qw);
        let ob = bf16_view(out, n * cfg.hidden);
        let oo = if out_bf16 { &ob } else { out };
        if weight_gemm_rows_bf16_route(gpu, &x16, &[(&w.o_proj, oo)], n, Some(16))? {
            return Ok(out_bf16);
        }
        return Err(HipError::new(0, "qsa_rows: o_proj left the bf16 route"));
    }
    weight_gemm(gpu, &w.o_proj, &b.q_gated, out, n)?;
    w.lora.apply(gpu, &b.q_gated, out, n)?;
    Ok(false)
}

/// `HIPFIRE_QWEN4EXP_QSA_ROWS_SPLITK=0` sends verify rows through the WMMA tile.
/// `HIPFIRE_QWEN4EXP_QSA_POOL_CACHED=0` re-pools every block key each call.
fn qsa_pool_cached() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_QSA_POOL_CACHED").as_deref() != Ok("0"))
}

/// `HIPFIRE_QWEN4EXP_QSA_GATHER_MASKED=0` gathers a masked verify's whole prefix.
fn qsa_gather_masked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_QSA_GATHER_MASKED").as_deref() != Ok("0"))
}

fn qsa_rows_splitk() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_QSA_ROWS_SPLITK").as_deref() != Ok("0"))
}

/// `HIPFIRE_QWEN4EXP_QSA_BATCHED_WRITE=0` writes the QSA caches one row at a time.
fn qsa_batched_write_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_QSA_BATCHED_WRITE")
            .ok()
            .as_deref()
            != Some("0")
    })
}

/// How many leading rows of a chunk at `pos0` see a prefix within the indexer
/// budget, i.e. select every visible position and take the dense attention.
fn qsa_dense_rows(gpu: &Gpu, cfg: &Qwen4ExpConfig, pos0: usize, n: usize) -> usize {
    if qsa_dense_enabled() && gpu.arch_caps.has_wmma_w32() && cfg.head_dim <= 256 {
        cfg.indexer.budget.saturating_sub(pos0).min(n)
    } else {
        0
    }
}

/// `HIPFIRE_QWEN4EXP_QSA_DENSE=0` keeps the per-row QSA select/attend in prefill.
fn qsa_dense_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_QSA_DENSE").ok().as_deref() != Some("0"))
}

/// The projection half of [`qsa_rows`]: every row's query (normed + rotated,
/// left in `b`) and its K/V/indexer key WRITTEN to `cache`. On its own it is
/// what an MTP head needs for positions whose output nobody reads — a later
/// position's attention only ever sees this layer's cache, never its output.
///
/// `fuse` (the caller reads only `q_qn` and gates through
/// `qsa_apply_output_gate_qg`) allows the one-launch query path: `q_proj`'s
/// bf16 product stays in `q_qg`, and `qsa_query_prep` norms, RoPEs and rotates
/// its query half into `q_qn` -- where that was a widening, a split, a norm, a
/// RoPE pass and a rotation. Returns whether it ran.
/// `HIPFIRE_QWEN4EXP_QSA_QPREP=0` = the separate passes.
#[allow(clippy::too_many_arguments)]
fn qsa_project_write(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &QsaWeights,
    b: &BatchScratch,
    cache: &mut QsaCache,
    x: &GpuTensor,
    pos0: usize,
    n: usize,
    visible: &GpuTensor,
    fuse: bool,
) -> HipResult<bool> {
    let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let ix = &cfg.indexer;
    let eps = cfg.rms_norm_eps;
    let ms = cache.max_seq();
    let (qw, kvw) = (nh * hd, nkv * hd);
    let ix_row = (ix.n_heads + ix.kv_heads) * ix.head_dim;
    let ix_qw = ix.n_heads * ix.head_dim;

    let qg16 = bf16_view(&b.q_qg, n * 2 * qw);
    let fused = fuse
        && gpu.qsa_query_prep_ok(nh, hd, cfg.rotary_dim())
        && std::env::var("HIPFIRE_QWEN4EXP_QSA_QPREP").as_deref() != Ok("0")
        && weight_gemm_rows_bf16_route(
            gpu,
            x,
            &[(&w.q_proj, &qg16), (&w.k_proj, &b.q_k), (&w.v_proj, &b.q_v)],
            n,
            Some(16),
        )?;
    if !fused {
        weight_gemm_rows_shared_x(
            gpu,
            x,
            &[
                (&w.q_proj, &b.q_qg),
                (&w.k_proj, &b.q_k),
                (&w.v_proj, &b.q_v),
            ],
            &[],
            n,
            Some(16),
        )?;
        gpu.qsa_split_query_gate_rows(
            &rows(&b.q_qg, n, 2 * qw),
            &rows(&b.q_query, n, qw),
            &rows(&b.q_gate, n, qw),
            nh as i32,
            hd as i32,
            n,
        )?;
        // One shared per-head weight, so n rows of heads are just more heads.
        gpu.rms_norm_heads_shared_w(
            &rows(&b.q_query, n, qw),
            &w.q_norm,
            &rows(&b.q_qn, n, qw),
            hd as i32,
            (n * nh) as i32,
            eps,
        )?;
    }
    gpu.rms_norm_heads_shared_w(
        &rows(&b.q_k, n, kvw),
        &w.k_norm,
        &rows(&b.q_kn, n, kvw),
        hd as i32,
        (n * nkv) as i32,
        eps,
    )?;

    // `visible` is 0..pos0+n in the same i32-as-f32 encoding RoPE reads.
    let pos_buf = visible.sub_offset(pos0, n);
    if fused {
        gpu.qsa_query_prep_rows(
            &qg16,
            &w.q_norm,
            &pos_buf,
            &rows(&b.q_qn, n, qw),
            nh,
            hd,
            cfg.rotary_dim(),
            cfg.rope_theta,
            eps,
            cache.k_rotated(),
            n,
        )?;
    }
    gpu.rope_partial_interleaved_f32_batched(
        &b.q_qn,
        &b.q_kn,
        &pos_buf,
        if fused { 0 } else { nh },
        nkv,
        hd,
        cfg.rotary_dim(),
        cfg.rotary_dim(),
        cfg.rope_theta,
        n,
        0,
    )?;

    // The 640x2560 F16 indexer projection on `weight_gemm`'s small-rows path
    // is a per-row decode GEMV: per row a fill, an f16 conversion and a
    // 16-row WMMA tile, with host gaps between rows. The wide GEMV takes all
    // rows in one launch (the weight stays in cache across them). Only here:
    // it is not the decode GEMV's arithmetic, and other families' drafters
    // compare batched hidden states against decode (tiny-prefill-gate).
    if w.ix_qk_proj.gpu_dtype == DType::F16 && n <= Gpu::GEMV_ROWS_MAX {
        let p = &w.ix_qk_proj;
        gpu.gemv_f16_xf32_wide_rows(&p.buf, x, &b.q_ix_qk, p.m, p.k, n)?;
    } else {
        // F16 at prefill widths: hipBLASLt (the result is RMS-normed next, so
        // its pass through f16 is safe).
        let p = &w.ix_qk_proj;
        if !(p.gpu_dtype == DType::F16
            && gpu.active_capture.is_none()
            && gpu.gemm_f16_f32out_hipblaslt(&p.buf, x, &b.q_ix_qk, p.m, p.k, n)?)
        {
            weight_gemm(gpu, p, x, &b.q_ix_qk, n)?;
        }
    }
    if qsa_batched_write_enabled() {
        cache.write_rows(
            gpu,
            cfg,
            &rows(&b.q_kn, n, kvw),
            &rows(&b.q_v, n, kvw),
            pos0,
            n,
            &pos_buf,
            // Both dead by now: the pre-norm keys and queries.
            (&b.q_k, &b.q_query),
        )?;
        // The indexer key is cached RAW, exactly as the decode step does.
        let ix_keys = b.q_ix_qk.sub_offset(ix_qw, n * ix_row - ix_qw);
        gpu.qsa_cache_write_rows(
            &ix_keys,
            ix_row,
            &cache.ix_keys,
            pos0,
            n,
            1,
            ix.head_dim,
            ms,
        )?;
    }
    // Rows on the dense attention path never read their indexer query.
    let first_ix = if qsa_batched_write_enabled() {
        qsa_dense_rows(gpu, cfg, pos0, n)
    } else {
        0
    };
    for t in first_ix..n {
        let p = (pos0 + t) as i32;
        if !qsa_batched_write_enabled() {
            cache.write(
                gpu,
                cfg,
                &row(&b.q_kn, t, kvw),
                &row(&b.q_v, t, kvw),
                p as usize,
                &visible.sub_offset(p as usize, 1),
            )?;
            // The indexer key is cached RAW, exactly as the decode step does.
            let ix_key = b.q_ix_qk.sub_offset(t * ix_row + ix_qw, ix.head_dim);
            gpu.qsa_cache_write(&ix_key, &cache.ix_keys, p, 1, ix.head_dim as i32, ms as i32)?;
        }
        if !qsa_batched_write_enabled() {
            gpu.rms_norm_heads_shared_w(
                &row(&b.q_ix_qk, t, ix_row),
                &w.ix_q_norm,
                &row(&b.q_ix_q, t, ix_qw),
                ix.head_dim as i32,
                ix.n_heads as i32,
                eps,
            )?;
        }
    }
    if qsa_batched_write_enabled() && first_ix < n {
        gpu.rms_norm_heads_shared_w_rows(
            &b.q_ix_qk
                .sub_offset(first_ix * ix_row, (n - first_ix) * ix_row),
            ix_row,
            &w.ix_q_norm,
            &b.q_ix_q
                .sub_offset(first_ix * ix_qw, (n - first_ix) * ix_qw),
            ix_qw,
            ix.head_dim,
            ix.n_heads,
            eps,
            n - first_ix,
        )?;
    }
    cache.len = cache.len.max(pos0 + n);
    gpu.rope_partial_interleaved_f32_batched(
        &b.q_ix_q,
        &b.q_ix_q,
        &pos_buf,
        ix.n_heads,
        0,
        ix.head_dim,
        cfg.rotary_dim(),
        cfg.rotary_dim(),
        cfg.rope_theta,
        n,
        0,
    )?;
    Ok(fused)
}

/// Batched [`crate::moe_gpu::moe_forward`]. Routing runs per row; the rows are
/// then grouped by expert on the host, so each expert routed to at least once
/// runs ONE gather → gate_up GEMM → SwiGLU → down GEMM → scaled scatter.
#[allow(clippy::too_many_arguments)]
/// `HIPFIRE_QWEN4EXP_DUMP_GDN_IN=<dir>`: append every DeltaNet layer's mixer
/// INPUT rows (f32, `[rows, hidden]`) to `<dir>/L<layer>.f32`, one prefill chunk
/// at a time. Diagnostic capture for block-wise quantization research
/// (docs/plans/2026-12-03-flashnext-gdn-blockwise-qat.md); drive it with
/// `kld_eval build_ref` so each chunk is a fresh sequence.
fn gdn_input_dump_dir() -> Option<&'static std::path::Path> {
    static D: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    D.get_or_init(|| std::env::var_os("HIPFIRE_QWEN4EXP_DUMP_GDN_IN").map(Into::into))
        .as_deref()
}

fn dump_rows(gpu: &mut Gpu, dir: &std::path::Path, layer: usize, t: &GpuTensor) -> HipResult<()> {
    use std::io::Write;
    let v = gpu.download_f32(t)?;
    let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
    let path = dir.join(format!("L{layer:02}.f32"));
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut f| f.write_all(&bytes))
        .map_err(|e| HipError::new(0, &format!("dump {}: {e}", path.display())))
}

/// A verify's (or tiny prompt's) MoE for `n <= MOE_SMALL_ROWS` rows in one
/// pass: routing for all rows, every row's top-k as slots of the decode slot
/// GEMVs (one launch per projection), the shared expert as row GEMVs. False,
/// having launched nothing, while the layer's expert table is not built; the
/// caller then runs decode's MoE per row. `HIPFIRE_QWEN4EXP_MOE_ROWS_SLOTS=0`
/// keeps the per-row path.
#[allow(clippy::too_many_arguments)]
fn moe_small_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    sm: &mut crate::moe_gpu::MoeScratch,
    b: &BatchScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    n: usize,
    layer: usize,
) -> HipResult<bool> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_MOE_ROWS_SLOTS").as_deref() != Ok("0"))
        || !crate::moe_gpu::ensure_moe_table(gpu, cfg, w, sm, Some(layer))?
    {
        return Ok(false);
    }
    let m = &cfg.moe;
    let (hidden, ne, k) = (cfg.hidden, m.num_experts, m.experts_per_tok);
    // The table carries the shared expert: it runs as slot 0 of every row.
    let fold = crate::moe_gpu::table_has_shared(sm, layer);
    // `router_sg`: the shared gate logit rides the router GEMV; the top-k
    // copies it out.
    let (sh, sg) = (rows(&b.m_sh, n, hidden), rows(&b.m_sgate, n, 1));
    let rsg = w.router_sg.as_ref().filter(|_| n <= Gpu::GEMV_ROWS_MAX);
    let lw = rsg.map_or(ne, |r| r.m);
    weight_gemm(
        gpu,
        rsg.unwrap_or(&w.router),
        x,
        &rows(&b.m_logits, n, lw),
        n,
    )?;
    gpu.moe_softmax_topk_renorm_rows(
        &rows(&b.m_logits, n, lw),
        &rows(&b.m_idx, n, k + fold as usize),
        &rows(&b.m_w, n, k),
        ne,
        m.norm_topk_prob,
        k,
        n,
        fold.then_some(ne),
        rsg.map(|_| &sg),
    )?;
    // The shared expert first (m_x is free until the routed rotation), added by
    // the routed combine; folded, only its gate. Unfolded, it runs on the side
    // stream with its own scratch, overlapping the routed launches; the routed
    // call joins before its combine. HIPFIRE_QWEN4EXP_SHARED_PAR=0 keeps it in line.
    let gate = rsg.is_none().then_some(&sg);
    let mut par_bufs = None;
    if !fold {
        if shared_par_enabled() && gpu.aux_fork()? {
            let smi = m.shared_intermediate;
            let t = [
                gpu.alloc_tensor(&[n * hidden], hipfire_rdna::DType::F32)?,
                gpu.alloc_tensor(&[n * 2 * smi], hipfire_rdna::DType::F32)?,
                gpu.alloc_tensor(&[n * smi], hipfire_rdna::DType::F32)?,
            ];
            let bufs = [&t[0], &t[1], &t[2]];
            crate::moe_gpu::shared_expert_rows(gpu, cfg, w, x, n, bufs, &sh, gate)?;
            par_bufs = Some(t);
            // Back to the null stream for the routed work; the join is pending.
            let s = gpu.active_stream.take();
            gpu.aux_park(s);
        } else {
            let bufs = [&b.m_x, &b.m_gu, &b.m_sinter];
            crate::moe_gpu::shared_expert_rows(gpu, cfg, w, x, n, bufs, &sh, gate)?;
        }
    } else if let Some(g) = gate {
        weight_gemm(gpu, &w.shared_expert_gate, x, g, n)?;
    }
    crate::moe_gpu::moe_routed_rows_table(
        gpu,
        cfg,
        sm,
        layer,
        x,
        out,
        n,
        &b.m_idx,
        &b.m_w,
        [&b.m_x, &b.m_gu, &b.m_x16, &b.m_eo],
        Some((&sh, &sg)),
        fold,
        par_bufs.is_some(),
    )?;
    for t in par_bufs.into_iter().flatten() {
        gpu.free_tensor(t)?;
    }
    page_timing::admission(n * k);
    Ok(true)
}

/// `HIPFIRE_QWEN4EXP_SHARED_PAR=0`: the verify's shared expert in line, not on
/// the side stream.
fn shared_par_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_SHARED_PAR").as_deref() != Ok("0"))
}

fn moe_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    b: &BatchScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    n: usize,
    layer: Option<usize>,
) -> HipResult<bool> {
    let m = &cfg.moe;
    let (hidden, mi, ne, k) = (cfg.hidden, m.intermediate, m.num_experts, m.experts_per_tok);
    let smi = m.shared_intermediate;
    // The block may be left uncombined for the next read ([`Owed::Routed`]):
    // the shared expert's gate and the routed sum then run inside that read.
    let defer = b.m_route.is_some()
        && std::ptr::eq(out, &b.block_out)
        && std::env::var("HIPFIRE_QWEN4EXP_COMBINE_FUSED").as_deref() != Ok("0");
    let seed_deferred = std::cell::Cell::new(false);
    // `m_x` holds x rotated (FWHT-256) and narrowed to f16, rows padded for
    // hipBLASLt: the shared gate/up read it, and the routed gate_up after.
    let prerot = std::cell::Cell::new(false);

    // ── shared expert: its output SEEDS `out`, so the routed scatter can
    // accumulate without a separate zero-fill.
    // One rotated copy of x for both; compact G128 pairs take hipBLASLt.
    let shared = |gpu: &mut Gpu, gate: bool| -> HipResult<()> {
        // The chain in bf16 where every link takes it: the gate/up products
        // unwidened, SwiGLU written as the down projection's rotated operand,
        // the down product unwidened into the gate. Same values as below.
        let (sg16, su16) = (bf16_view(&b.m_sg, n * smi), bf16_view(&b.m_su, n * smi));
        if smi % 256 == 0
            && w.lora.is_empty()
            && std::env::var("HIPFIRE_QWEN4EXP_SHARED_BF16").as_deref() != Ok("0")
            && weight_gemm_takes_rotated_bf16(gpu, &w.shared_down, out, n, Some(16))
            && weight_gemm_rows_bf16_route(
                gpu,
                x,
                &[(&w.shared_gate, &sg16), (&w.shared_up, &su16)],
                n,
                None,
            )?
        {
            let (i16, o16) = (
                bf16_view(&b.m_sinter, n * smi),
                bf16_view(&b.m_sh, n * hidden),
            );
            gpu.silu_mul_rotate_bf16(&sg16, &su16, &i16, smi, n)?;
            if !weight_gemm_rows_bf16_route(gpu, &i16, &[(&w.shared_down, &o16)], n, Some(16))? {
                return Err(HipError::new(
                    0,
                    "moe_rows: shared_down left the bf16 route",
                ));
            }
            if gate {
                weight_gemm(gpu, &w.shared_expert_gate, x, &b.m_sgate, n)?;
            }
            if defer {
                b.m_seed_f32.set(false);
                seed_deferred.set(true);
                return Ok(());
            }
            return gpu.moe_shared_gate_rows(
                &o16,
                &rows(&b.m_sgate, n, 1),
                &rows(out, n, hidden),
                hidden as i32,
                n,
            );
        }
        // f16 operands and products (was f32 products: Flash-Next wt2 KLD 0.0887 (A8) -> 0.0872, 2.7K
        // prefill 1760 -> 1735 ms; bf16 products: 0.0909, 1700 ms).
        gpu.opus_f16 = shared_act_bits().is_some();
        let outs = [(&w.shared_gate, &b.m_sg), (&w.shared_up, &b.m_su)];
        // One rotation for these and the routed gate_up (Flash-Next: 0.25 ms a
        // layer). `HIPFIRE_QWEN4EXP_ROT_ONCE=0` = each its own.
        let once = gpu.opus_f16
            && std::env::var("HIPFIRE_QWEN4EXP_ROT_ONCE").as_deref() != Ok("0")
            && weight_gemm_rows_shared_x_routed(gpu, &outs, n, shared_act_bits())
            && outs.iter().all(|(w, _)| {
                w.gpu_dtype == DType::Oq4G256 && gpu.hblt_opus_f16_takes(w.m, hidden, n)
            });
        let r = if once {
            let pad = Gpu::hblt_x_pad(hidden);
            gpu.rotate_x_mq_narrow_pad(x, b.m_x.buf.as_ptr(), hidden, n, 256, true, pad)?;
            let mut x16 = b.m_x.sub_offset(0, (n * (hidden + pad)).div_ceil(2));
            (x16.dtype, x16.shape) = (DType::F16, vec![n * (hidden + pad)]);
            prerot.set(true);
            weight_gemm_rows_shared_x(gpu, &x16, &outs, &[], n, shared_act_bits())
        } else {
            weight_gemm_rows_shared_x(gpu, x, &outs, &[], n, shared_act_bits())
        };
        gpu.opus_f16 = false;
        r?;
        gpu.silu_mul_f32(
            &rows(&b.m_sg, n, smi),
            &rows(&b.m_su, n, smi),
            &rows(&b.m_sinter, n, smi),
        )?;
        weight_gemm(gpu, &w.shared_down, &b.m_sinter, out, n)?;
        w.lora.apply(gpu, &b.m_sinter, out, n)?;
        if gate {
            weight_gemm(gpu, &w.shared_expert_gate, x, &b.m_sgate, n)?;
        }
        // Deferred: the read gates the f32 product and adds the routed rows.
        // `HIPFIRE_QWEN4EXP_COMBINE_F32SEED=0` = A/B.
        if defer && std::env::var("HIPFIRE_QWEN4EXP_COMBINE_F32SEED").as_deref() != Ok("0") {
            b.m_seed_f32.set(true);
            seed_deferred.set(true);
            return Ok(());
        }
        let o = rows(out, n, hidden);
        gpu.moe_shared_gate_rows(&o, &rows(&b.m_sgate, n, 1), &o, hidden as i32, n)
    };

    // ── routing. The host groups rows by expert, so the picks come back to it:
    // through the tap, with the shared expert queued behind the router and
    // running meanwhile, or by a download that drains the queue.
    let tap = b.m_route.as_ref();
    let (idx_t, w_t) = match tap {
        Some(t) => (t.tensor(0, n * k), t.tensor(b.rows * k, n * k)),
        None => (rows(&b.m_idx, n, k), rows(&b.m_w, n, k)),
    };
    // The router with the shared gate as its last row, f16 on hipBLASLt: the
    // bf16 WMMA GEMM runs this shape at a fifth of the rate. Logits round to
    // f16 (2^-11 relative).
    let sg16 = match &w.router_sg16 {
        Some(p) if tap.is_some() && gpu.active_capture.is_none() => {
            gpu.gemm_f16_f32out_hipblaslt(p, x, &rows(&b.m_logits, n, ne + 1), ne + 1, hidden, n)?
        }
        _ => false,
    };
    let lw = ne + sg16 as usize;
    if tap.is_none() {
        shared(gpu, true)?;
    }
    if !sg16 {
        weight_gemm(gpu, &w.router, x, &b.m_logits, n)?;
    }
    gpu.moe_softmax_topk_renorm_rows(
        &rows(&b.m_logits, n, lw),
        &idx_t,
        &w_t,
        ne,
        m.norm_topk_prob,
        k,
        n,
        None,
        sg16.then_some(&rows(&b.m_sgate, n, 1)),
    )?;
    let (idx, wts): (Vec<usize>, Vec<f32>) = match tap {
        Some(t) => {
            gpu.host_tap_mark(t)?;
            shared(gpu, !sg16)?;
            let words = gpu.host_tap_wait(t)?;
            (
                words[..n * k]
                    .iter()
                    .map(|&v| (v as i32).max(0) as usize)
                    .collect(),
                words[b.rows * k..][..n * k]
                    .iter()
                    .map(|&v| f32::from_bits(v))
                    .collect(),
            )
        }
        None => (
            gpu.download_f32(&idx_t)?[..n * k]
                .iter()
                .map(|v| (v.to_bits() as i32).max(0) as usize)
                .collect(),
            gpu.download_f32(&w_t)?[..n * k].to_vec(),
        ),
    };

    use hipfire_runtime::dispatch::moe_telemetry as telemetry;
    if let Some(layer) = layer.filter(|_| telemetry::moe_router_histogram_active()) {
        for t in 0..n {
            let r = t * k..(t + 1) * k;
            telemetry::record_moe_router_selection(layer, t, &idx[r.clone()], &wts[r]);
        }
    }
    // Call order here is layer-major (all rows of layer l, then l+1), where the
    // decode path appends token-major. Probes that index the trace by token must
    // drive decode, not prefill.
    if let Some(tr) = ROUTING_TRACE
        .lock()
        .unwrap()
        .as_mut()
        .filter(|_| layer.is_some())
    {
        tr.ids.extend(idx.iter().map(|&e| e as u16));
        let all = gpu.download_f32(&rows(&b.m_logits, n, lw))?;
        tr.logits
            .extend(all.chunks_exact(lw).flat_map(|r| &r[..ne]));
    }

    // ── group rows by expert: one host pass, one upload of each table.
    let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
    for (slot, (&e, &wt)) in idx.iter().zip(&wts).enumerate() {
        if e >= ne {
            return Err(HipError::new(
                0,
                &format!("qwen4_exp prefill: router picked expert {e} of {ne}"),
            ));
        }
        by_expert[e].push((slot / k, wt));
    }
    let mut row_ids: Vec<f32> = Vec::with_capacity(n * k);
    let mut scales: Vec<f32> = Vec::with_capacity(n * k);
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    for (e, picks) in by_expert.iter().enumerate() {
        if picks.is_empty() {
            continue;
        }
        spans.push((e, row_ids.len(), picks.len()));
        for &(t, wt) in picks {
            row_ids.push(bits(t));
            scales.push(wt);
        }
    }
    let as_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    // With the tap the tables are written where the kernels read them: an
    // upload here would wait out the shared expert queued above, and the
    // device then idled while the host built the rest (0.2 ms a layer).
    let rows_t = match tap {
        Some(t) => {
            t.write(2 * b.rows * k, &as_bytes(&row_ids));
            t.tensor(2 * b.rows * k, n * k)
        }
        None => {
            gpu.memcpy_htod_auto(&b.m_rows.buf, &as_bytes(&row_ids))?;
            b.m_rows.sub_offset(0, n * k)
        }
    };

    let seed = |gpu: &mut Gpu| {
        gpu.moe_shared_gate_rows(
            &routed_parts(cfg, b, n).0,
            &rows(&b.m_sgate, n, 1),
            &rows(out, n, hidden),
            hidden as i32,
            n,
        )
    };
    if let Some(d) = moe_rows_grouped(
        gpu,
        cfg,
        w,
        b,
        x,
        out,
        n,
        &idx,
        &w_t,
        &rows_t,
        &spans,
        layer,
        seed_deferred.get(),
        prerot.get(),
    )? {
        page_timing::admission(n * k);
        return Ok(d);
    }
    // The per-expert path accumulates into `out`: it needs its seed.
    if seed_deferred.get() {
        seed(gpu)?;
    }
    if tap.is_some() {
        gpu.memcpy_htod_auto(&b.m_rows.buf, &as_bytes(&row_ids))?;
    }
    gpu.memcpy_htod_auto(&b.m_scale.buf, &as_bytes(&scales))?;

    for &(e, start, cnt) in &spans {
        let ids = b.m_rows.sub_offset(start, cnt);
        let sc = b.m_scale.sub_offset(start, cnt);
        let xg = rows(&b.m_x, cnt, hidden);
        let gu_out = rows(&b.m_gu, cnt, 2 * mi);
        let inter = rows(&b.m_inter, cnt, mi);
        let eo = rows(&b.m_eo, cnt, hidden);
        gpu.zaya_gather_rows_f32(&xg, x, &ids.buf, hidden, cnt * hidden)?;
        // Ensure residency immediately before use: with a tight budget, paging in
        // a later expert may evict this one.
        let (gu, dn) = ExpertStack::expert_pair(&w.gate_up, &w.down, gpu, e)?;
        // A single routed row is a GEMV; the GEMM tiles would waste 15/16 of
        // their columns on it.
        let lin = |gpu: &mut Gpu, wt: &WeightTensor, x: &GpuTensor, y: &GpuTensor| {
            if cnt == 1 {
                weight_gemv(gpu, wt, x, y)
            } else {
                weight_gemm(gpu, wt, x, y, cnt)
            }
        };
        capture_routed_input(gpu, layer, e, "gate_up_proj", &xg, cnt, hidden);
        page_timing::timed(page_timing::Phase::ExpertGemv, || {
            lin(gpu, &gu, &xg, &gu_out)
        })?;
        w.elora.apply_gate_up(gpu, e, &xg, &gu_out, cnt)?;
        // Contiguous halves per row, gate FIRST — same convention as decode.
        gpu.zaya_silu_mul_gate_up_f32(&inter, &gu_out, mi, cnt * mi)?;
        capture_routed_input(gpu, layer, e, "down_proj", &inter, cnt, mi);
        page_timing::timed(page_timing::Phase::ExpertGemv, || {
            lin(gpu, &dn, &inter, &eo)
        })?;
        w.elora.apply_down(gpu, e, &inter, &eo, cnt)?;
        // Each row appears at most once per expert (top-k picks are distinct),
        // which is the scatter's no-atomics precondition.
        gpu.zaya_scatter_scaled_add_f32(out, &eo, &ids.buf, &sc, hidden, cnt * hidden)?;
    }
    page_timing::admission(n * k);
    Ok(false)
}

/// `HIPFIRE_QWEN4EXP_PLE_ROWS=0`: the PLE tail per row, as before.
fn ple_rows_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_PLE_ROWS").as_deref() != Ok("0"))
}

/// Rows up to which the prefill runs decode's MoE once per row.
const MOE_SMALL_ROWS: usize = 8;

/// `HIPFIRE_QWEN4EXP_MOE_SMALL_ROWS=0`: small chunks take the prefill MoE too.
fn moe_small_rows_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_MOE_SMALL_ROWS").as_deref() != Ok("0"))
}

/// `HIPFIRE_QWEN4EXP_MOE_GROUPED=0` forces the per-expert prefill MoE loop.
fn moe_grouped_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_MOE_GROUPED")
            .ok()
            .as_deref()
            != Some("0")
    })
}

/// Every routed expert of the chunk in a handful of launches: one gather of the
/// expert-sorted rows (already in `b.m_rows`), one rotation, one f16 convert,
/// ONE gate_up WMMA over all experts (`gemm_moe_tiles_f16_wmma`, a per-16-row
/// tile table of expert pointers), SwiGLU, one FWHT-128 rotation, one convert,
/// ONE down WMMA, and a per-token combine. The per-expert loop below ran ~10
/// launches per routed expert.
///
/// Numerics differ from that loop in one place: down_proj's activation is f16
/// here (the loop quantized it to int8 per group), so this is the more precise
/// of the two. Returns false, having launched nothing, for shapes it does not
/// cover (Oq4G256 / compact G128 on either side, no AWQ), off RDNA3, under
/// calibration capture, or when the experts do not all fit resident at once.
#[allow(clippy::too_many_arguments)]
fn moe_rows_grouped(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &MoeWeights,
    b: &BatchScratch,
    x: &GpuTensor,
    out: &GpuTensor,
    n: usize,
    idx: &[usize],
    wts: &GpuTensor,
    m_rows: &GpuTensor,
    spans: &[(usize, usize, usize)],
    layer: Option<usize>,
    defer: bool,
    prerot: bool,
) -> HipResult<Option<bool>> {
    let m = &cfg.moe;
    let (hidden, mi, k) = (cfg.hidden, m.intermediate, m.experts_per_tok);
    if !moe_grouped_enabled()
        || !w.elora.is_empty()
        || !gpu.arch_caps.has_wmma_w32()
        || gpu.active_capture.is_some()
        || hidden % 256 != 0
        || mi % 128 != 0
    {
        return Ok(None);
    }
    let _ = layer;
    // Cold experts page in one blocking read at a time below; hint them all to
    // the kernel first so the device reads them in parallel.
    let wanted: Vec<usize> = spans.iter().map(|s| s.0).collect();
    w.gate_up.prefetch(&wanted)?;
    let mut pairs = Vec::with_capacity(spans.len());
    for &(e, _, _) in spans {
        pairs.push(ExpertStack::expert_pair(&w.gate_up, &w.down, gpu, e)?);
    }
    let experts: Vec<usize> = spans.iter().map(|s| s.0).collect();
    if !w.gate_up.all_resident(&experts)? {
        return Ok(None);
    }
    use crate::moe_gpu::{gu_fmt, slot_fmt, GuFmt};
    let gf = gu_fmt(&pairs[0].0, mi, hidden);
    let df = slot_fmt(&pairs[0].1, hidden, mi);
    // The tile kernels take Oq4G256 / compact G128, either side.
    let tile = |f: Option<GuFmt>| matches!(f, Some(GuFmt::Oq4 | GuFmt::Compact128(_)));
    let fits = tile(gf)
        && tile(df)
        && pairs
            .iter()
            .all(|(gu, dn)| gu_fmt(gu, mi, hidden) == gf && slot_fmt(dn, hidden, mi) == df);
    if !fits {
        return Ok(None);
    }
    let (gf, df) = (gf.unwrap(), df.unwrap());
    let tw = |f: GuFmt| f.tile_weights().expect("rejected by `fits`");
    // The layer's tile-major gate_up copies, and the bytes of each.
    let tm = w.gate_up_tm.as_ref().and_then(|t| {
        Some((
            t,
            hipfire_rdna::moe_tm_bytes(tw(gf), 2 * mi, hidden, df.fwht())?,
        ))
    });
    // The layer's tile-major down copies (Oq4G256 down only), and the bytes of each.
    let tm_dn = w
        .down_tm
        .as_ref()
        .and_then(|t| Some((t, hipfire_rdna::moe_tm_dn_bytes(tw(df), hidden, mi)?)));
    // Tile tables and the (token, slot) -> sorted-row map.
    let total = n * k;
    let mut t_gu: Vec<u64> = Vec::new();
    let mut t_dn: Vec<u64> = Vec::new();
    // One entry per run of an expert's rows, as long as the kernel that will
    // run takes (it reads the weight tiles once for all of them).
    let (gu_rows, dn_rows) = (
        match tm {
            Some(_) => hipfire_rdna::MOE_TM_ROWS,
            None => hipfire_rdna::moe_tile_rows(tw(gf), 2 * mi, hidden),
        },
        match tm_dn {
            Some(_) => hipfire_rdna::MOE_TM_DN_ROWS,
            None => hipfire_rdna::moe_tile_rows(tw(df), hidden, mi),
        },
    );
    for (&(e, start, cnt), (gu, dn)) in spans.iter().zip(&pairs) {
        let gu_at = match tm {
            Some((t, bytes)) => t.buf.as_ptr() as u64 + (e * bytes) as u64,
            None => gu.buf.buf.as_ptr() as u64,
        };
        for r in (0..cnt).step_by(gu_rows) {
            let meta = (start + r) as u64 | (((cnt - r).min(gu_rows) as u64) << 32);
            t_gu.extend([gu_at, meta]);
        }
        let dn_at = match tm_dn {
            Some((t, bytes)) => t.buf.as_ptr() as u64 + (e * bytes) as u64,
            None => dn.buf.buf.as_ptr() as u64,
        };
        for r in (0..cnt).step_by(dn_rows) {
            let meta = (start + r) as u64 | (((cnt - r).min(dn_rows) as u64) << 32);
            t_dn.extend([dn_at, meta]);
        }
    }
    let (n_tiles, n_tiles_dn) = (t_gu.len() / 2, t_dn.len() / 2);
    // The sorted position of every (token, slot), filled expert by expert in the
    // same order the caller built `m_rows`.
    let mut next: Vec<usize> = spans.iter().map(|s| s.1).collect();
    let mut span_of = vec![0u32; m.num_experts];
    for (i, s) in spans.iter().enumerate() {
        span_of[s.0] = i as u32;
    }
    let mut inv = vec![0i32; total];
    for (slot, &e) in inv.iter_mut().zip(&idx[..total]) {
        let si = span_of[e] as usize;
        *slot = next[si] as i32;
        next[si] += 1;
    }
    let u64_bytes = |v: &[u64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let inv_bytes: Vec<u8> = inv.iter().flat_map(|v| v.to_le_bytes()).collect();
    // In the tap after the picks, weights and sorted rows (see `moe_rows`).
    let (m_tiles_gu, m_tiles_dn, m_inv) = match b.m_route.as_ref() {
        Some(t) => {
            let rk = b.rows * k;
            let (o_inv, o_gu) = (3 * rk, 4 * rk);
            let o_dn = o_gu + 4 * (rk + m.num_experts);
            t.write(o_inv, &inv_bytes);
            t.write(o_gu, &u64_bytes(&t_gu));
            t.write(o_dn, &u64_bytes(&t_dn));
            (
                t.tensor(o_gu, 4 * n_tiles),
                t.tensor(o_dn, 4 * n_tiles_dn),
                t.tensor(o_inv, total),
            )
        }
        None => {
            gpu.memcpy_htod_auto(&b.m_tiles_gu.buf, &u64_bytes(&t_gu))?;
            gpu.memcpy_htod_auto(&b.m_tiles_dn.buf, &u64_bytes(&t_dn))?;
            gpu.memcpy_htod_auto(&b.m_inv.buf, &inv_bytes)?;
            (
                b.m_tiles_gu.sub_offset(0, 4 * n_tiles),
                b.m_tiles_dn.sub_offset(0, 4 * n_tiles_dn),
                b.m_inv.sub_offset(0, total),
            )
        }
    };

    gpu.ensure_mq_signs()?;
    gpu.ensure_mq_signs_128()?;
    // Rotate and narrow the n token rows ONCE (one launch), then gather the
    // f16 rows into sorted (token, slot) order: per-row ops commute with the
    // gather, and the other order did both k times over. The f32 gather moves
    // f16 rows as 32-bit words of half the width.
    let xin = x.sub_offset(0, n * hidden);
    // The shared expert's rotation (FWHT-256, padded rows) where the fused
    // tile kernel takes it.
    let pad = Gpu::hblt_x_pad(hidden);
    let reuse = prerot && tm.is_none() && gf.fwht() == 256;
    let xh = b
        .m_x
        .sub_offset(0, n * (hidden + if reuse { pad } else { 0 }) / 2);
    if !reuse {
        gpu.rotate_x_mq_narrow(&xin, xh.buf.as_ptr(), hidden, n, gf.fwht(), true)?;
    }
    let inter = rows(&b.m_inter, total, mi);
    let i16 = b.m_x16.sub_offset(0, total * mi / 2);
    // The fused gate_up writes the down projection's rotated f16 input itself
    // in the down weights' FWHT group (bit-identical, no f32 round trip).
    let rotated = if tm.is_some() {
        gpu.moe_tm_gu_swiglu_rot(
            tw(gf),
            &m_tiles_gu,
            n_tiles,
            &xh,
            m_rows,
            &i16,
            2 * mi,
            hidden,
            df.fwht(),
        )?;
        true
    } else {
        gpu.gemm_moe_tiles_gu_swiglu_rot_f16_wmma(
            tw(gf),
            &m_tiles_gu,
            n_tiles,
            &xh,
            m_rows,
            &i16,
            2 * mi,
            hidden,
            df.fwht(),
            if reuse { pad } else { 0 },
        )?
    };
    // The paths below read packed rows.
    if reuse && !rotated {
        gpu.rotate_x_mq_narrow(&xin, xh.buf.as_ptr(), hidden, n, gf.fwht(), true)?;
    }
    // The gate_up kernel that follows `m_rows` itself and applies SwiGLU in its
    // epilogue; else gather, GEMM and SwiGLU as three launches.
    if !rotated
        && !gpu.gemm_moe_tiles_gu_swiglu_f16_wmma(
            tw(gf),
            &m_tiles_gu,
            n_tiles,
            &xh,
            m_rows,
            &inter,
            2 * mi,
            hidden,
        )?
    {
        let x16 = b.m_x16.sub_offset(0, total * hidden / 2);
        gpu.zaya_gather_rows_f32(&x16, &xh, &m_rows.buf, hidden / 2, total * hidden / 2)?;
        let gu_out = rows(&b.m_gu, total, 2 * mi);
        gpu.gemm_moe_tiles_f16_wmma(tw(gf), &m_tiles_gu, n_tiles, &x16, &gu_out, 2 * mi, hidden)?;
        gpu.zaya_silu_mul_gate_up_f32(&inter, &gu_out, mi, total * mi)?;
    }
    if !rotated {
        gpu.rotate_x_mq_narrow(&inter, i16.buf.as_ptr(), mi, total, df.fwht(), true)?;
    }
    let eo = rows(&b.m_eo, total, hidden);
    // f16 expert outputs where the kernel writes them: the combine sums them
    // in f32.
    let eo_h = if tm_dn.is_some() {
        gpu.moe_tm_dn(&m_tiles_dn, n_tiles_dn, &i16, &eo, hidden, mi)?;
        true
    } else {
        gpu.gemm_moe_tiles_f16_wmma_yh(tw(df), &m_tiles_dn, n_tiles_dn, &i16, &eo, hidden, mi)?
    };
    if !eo_h {
        gpu.gemm_moe_tiles_f16_wmma(tw(df), &m_tiles_dn, n_tiles_dn, &i16, &eo, hidden, mi)?;
    }
    // Left for the next read: it gates the seed and sums these rows itself.
    if defer && eo_h {
        return Ok(Some(true));
    }
    if defer {
        gpu.moe_shared_gate_rows(
            &bf16_view(&b.m_sh, n * hidden),
            &rows(&b.m_sgate, n, 1),
            &rows(out, n, hidden),
            hidden as i32,
            n,
        )?;
    }
    gpu.moe_combine_sorted(out, &eo, &m_inv, wts, hidden, k, n, eo_h)?;
    Ok(Some(false))
}

/// Run positions `pos0 .. history.len()` through the trunk as one chunk.
///
/// `history` is the WHOLE token stream through the end of the chunk (the n-gram
/// window reaches back across chunk boundaries). Leaves, exactly as
/// [`crate::trunk_gpu::decode_step_into`] would after the chunk's last token:
/// `s.logits`, `s.wide`, `s.collapsed`. With `all_logits`, every row's logits
/// also land in [`BatchScratch::all_logits`].
#[allow(clippy::too_many_arguments)]
/// The chunk's PLE n-gram embedding rows (`n * heads * head_dim` f32).
fn ple_ngram_ids(
    ng: &crate::config::NgramConfig,
    vocab: u64,
    eos: u32,
    history: &[u32],
    pos0: usize,
    n: usize,
) -> Vec<u64> {
    let hasher = NgramHasher::from_config(ng, vocab, eos);
    let ctx_len = ng.ngram_size - 1;
    let mut hist: Vec<u32> = vec![eos; ctx_len];
    hist.extend_from_slice(history);
    // The hasher reads only the last ngram_size - 1 predecessors.
    let all_rows: Vec<Vec<u64>> = (0..n)
        .map(|t| {
            let i = ctx_len + pos0 + t;
            let preds: Vec<Option<u32>> = hist[i - ctx_len..i].iter().map(|&v| Some(v)).collect();
            hasher.rows(hist[i], &preds)
        })
        .collect();
    all_rows.concat()
}

pub fn prefill_chunk_into(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &TrunkWeights,
    st: &mut TrunkState,
    s: &mut TrunkScratch,
    b: &mut BatchScratch,
    embed_table: &[f32],
    ngram_rows: Option<&dyn NgramRows>,
    history: &[u32],
    pos0: usize,
    eos: u32,
    all_logits: bool,
    mut ckpt: Option<&mut Row0Checkpoint>,
) -> HipResult<()> {
    let n = history.len().saturating_sub(pos0);
    b.tail_due.set(false);
    if let Some(c) = ckpt.as_deref().filter(|c| n > c.rows) {
        return Err(HipError::new(
            0,
            &format!(
                "qwen4_exp: a {}-row checkpoint cannot cover a {n}-row verify",
                c.rows
            ),
        ));
    }
    if n == 0 || n > b.rows {
        return Err(HipError::new(
            0,
            &format!(
                "qwen4_exp prefill chunk of {n} rows (scratch holds {})",
                b.rows
            ),
        ));
    }
    let (hidden, hc) = (cfg.hidden, cfg.gated_residual.count);
    let width = hc * hidden;

    // The PLE layer's n-gram rows come out of a paged ~100 GB table (19 ms of
    // host time for a 2.7K-token chunk): read on other threads from here on.
    let ids = cfg
        .ngram
        .as_ref()
        .map(|ng| ple_ngram_ids(ng, cfg.vocab as u64, eos, history, pos0, n));
    let mut ple_job = match (&ids, ngram_rows, cfg.ngram.as_ref()) {
        (Some(ids), Some(src), Some(ng)) if n > MOE_SMALL_ROWS => src.start(ids, ng.head_dim()),
        _ => None,
    };

    // Seed every stream with a COPY of the embedding, as decode does.
    // One row a token goes up; the device repeats it per stream.
    let mut seeded: Vec<f32> = Vec::with_capacity(n * hidden);
    for &tok in &history[pos0..] {
        seeded.extend_from_slice(&embed_table[tok as usize * hidden..(tok as usize + 1) * hidden]);
    }
    let up = gpu.upload_f32(&seeded, &[n * hidden])?;
    let idx: Vec<u8> = (0..n * hc)
        .flat_map(|i| ((i / hc) as i32).to_le_bytes())
        .collect();
    let map = gpu.upload_raw(&idx, &[idx.len()])?;
    let r = gpu.zaya_gather_rows_f32(&rows(&b.wide, n, width), &up, &map.buf, hidden, n * width);
    gpu.free_tensor(map)?;
    gpu.free_tensor(up)?;
    r?;
    b.wide_half.set(false);

    // One causal position list for the chunk; row t sees its prefix.
    let vis: Vec<f32> = (0..pos0 + n).map(bits).collect();
    let visible = gpu.upload_f32(&vis, &[vis.len()])?;

    let wide = rows(&b.wide, n, width);
    let result = (|| -> HipResult<()> {
        // Each block's residual write is left to the next read (hc_read_rows
        // applies it); PLE reads the streams, so it flushes first.
        let mut owed = Owed::No;
        for l in 0..cfg.layers {
            let lw = &w.layers[l];
            // Past the last mixer's state only the last row is read (the
            // logits): it goes on alone, and the MTP head, which reads every
            // row's streams, has the rest done later ([`finish_last_layer`]).
            let tail = l + 1 == cfg.layers
                && n > MOE_SMALL_ROWS
                && !all_logits
                && ckpt.is_none()
                && gpu.active_capture.is_none()
                && std::env::var("HIPFIRE_QWEN4EXP_LAST_ROW").as_deref() != Ok("0");
            if lw.ple.is_some() {
                // The PLE tail reads and writes f32 streams.
                wide_as(gpu, b, n, width, false)?;
            }
            if owed == Owed::Routed && lw.ple.is_some() {
                moe_block_materialize(gpu, cfg, b, n)?;
                owed = Owed::F32;
            }
            if owed != Owed::No && lw.ple.is_some() {
                hc_write_rows(gpu, cfg, b, &b.wide, &b.block_out, n)?;
                owed = Owed::No;
            }

            if let (Some(pw), Some(ps), Some(ng), Some(src)) = (
                lw.ple.as_ref(),
                st.ple[l].as_mut(),
                cfg.ngram.as_ref(),
                ngram_rows,
            ) {
                let emb = match ple_job.take() {
                    Some(job) => job
                        .join()
                        .unwrap_or_else(|_| Err("qwen4_exp: n-gram reader panicked".into())),
                    None => src.gather(ids.as_ref().expect("has an n-gram config"), ng.head_dim()),
                }
                .map_err(|e| HipError::new(0, &e))?;
                let g_emb = gpu.upload_f32(&emb, &[emb.len()])?;
                let r = (|| -> HipResult<()> {
                    weight_gemm(gpu, &pw.key_proj, &g_emb, &b.ple_key, n)?;
                    weight_gemm(gpu, &pw.value_proj, &g_emb, &b.ple_value, n)?;
                    pw.klora.apply(gpu, &g_emb, &b.ple_key, n)?;
                    pw.vlora.apply(gpu, &g_emb, &b.ple_value, n)?;
                    let snaps = ckpt.as_deref().map(|c| c.ple[l].as_ref());
                    // A checkpoint without a PLE slot for this layer keeps the per-row loop.
                    let ckpt_rows = snaps.is_none()
                        || std::env::var("HIPFIRE_QWEN4EXP_PLE_CKPT_ROWS").as_deref() != Ok("0");
                    if ple_rows_enabled() && ckpt_rows && !matches!(snaps, Some(None)) {
                        crate::ple_gpu::ple_tail_rows(
                            gpu,
                            cfg,
                            pw,
                            ps,
                            &b.wide,
                            &b.ple_key,
                            &b.ple_value,
                            &b.ple_out,
                            n,
                            [&b.hc_normed, &b.hc_mix],
                            snaps.flatten(),
                        )?;
                        return gpu.add_inplace_f32(&wide, &rows(&b.ple_out, n, width));
                    }
                    for t in 0..n {
                        ple_tail(
                            gpu,
                            cfg,
                            pw,
                            ps,
                            &row(&b.wide, t, width),
                            &row(&b.ple_key, t, width),
                            &row(&b.ple_value, t, hidden),
                            &row(&b.ple_out, t, width),
                        )?;
                        // The dilated ring is per row, so its per-row checkpoint
                        // is a copy taken right here (slot t = after row t).
                        if let Some(c) = ckpt.as_deref().and_then(|c| c.ple[l].as_ref()) {
                            let bytes = ps.conv_state.numel() * 4;
                            gpu.memcpy_dtod_at_auto(
                                &c.buf,
                                t * bytes,
                                &ps.conv_state.buf,
                                0,
                                bytes,
                            )?;
                        }
                    }
                    gpu.add_inplace_f32(&wide, &rows(&b.ple_out, n, width))
                })();
                gpu.free_tensor(g_emb)?;
                r?;
            }

            hc_read_rows(
                gpu,
                cfg,
                &lw.attn_hc,
                b,
                &b.wide,
                &b.mixed,
                n,
                std::mem::replace(&mut owed, Owed::No),
            )?;
            if let Some(t) = s.taps.as_mut() {
                t.write(gpu, l, &b.mixed, pos0, n, cfg.hidden)?;
            }
            // The mixer leaves its output projection bf16 when the read after
            // it takes that (no widening pass between them).
            let bf16_ok = {
                let (_, _, of, sh) = hc_read_mode(gpu, cfg, &lw.mlp_hc, b, &b.wide, n, true);
                !tail
                    && of
                    && sh
                    && std::env::var("HIPFIRE_QWEN4EXP_BLOCK_BF16").as_deref() != Ok("0")
            };
            let block16;
            match &lw.mixer {
                TokenMixer::Gdn(gw) => {
                    let gs = st.gdn[l].as_ref().expect("gdn state on a linear layer");
                    // The verify kernel records a delta TAPE, not per-row states
                    // (#506): the rollback replays it from the state before the
                    // verify. The kernel advances into `pre` and leaves the
                    // state as it was; swapping the two handles after it makes
                    // `pre` the pre-verify state without a copy.
                    let snap = ckpt.as_deref().map(|c| {
                        (
                            c.rec[l].as_ref().expect("gdn checkpoint"),
                            c.conv[l].as_ref().expect("gdn checkpoint"),
                            c.pre[l].as_ref(),
                        )
                    });
                    let swap = snap.is_some_and(|(_, _, p)| p.is_some());
                    if let Some(dir) = gdn_input_dump_dir() {
                        dump_rows(gpu, dir, l, &rows(&b.mixed, n, cfg.hidden))?;
                    }
                    block16 = gdn_rows(
                        gpu,
                        cfg,
                        gw,
                        b,
                        gs,
                        &b.mixed,
                        &b.block_out,
                        n,
                        snap,
                        bf16_ok,
                    )?;
                    if swap {
                        let (c, g) = (ckpt.as_deref_mut().unwrap(), st.gdn[l].as_mut().unwrap());
                        std::mem::swap(&mut g.recurrent, c.pre[l].as_mut().unwrap());
                    }
                }
                TokenMixer::Qsa(qw) => {
                    let cache = st.qsa[l].as_mut().expect("kv cache on a sparse-attn layer");
                    block16 = qsa_rows(
                        gpu,
                        cfg,
                        qw,
                        b,
                        &s.qsa,
                        cache,
                        &b.mixed,
                        &b.block_out,
                        pos0,
                        n,
                        &visible,
                        bf16_ok,
                    )?;
                }
            }
            if tail {
                // The rows' streams, as f32, with the mixer's output: decode's
                // layer tail from here.
                let last = n - 1;
                if b.wide_half.get() {
                    let h = row(&b.wide16, last, width.div_ceil(2));
                    gpu.hc_streams_cast(&h, &s.wide, width, false)?;
                } else {
                    gpu.memcpy_dtod_auto(&s.wide.buf, &row(&b.wide, last, width).buf, width * 4)?;
                }
                gpu.hc_residual_inject_rows(
                    &s.wide,
                    &row(&b.block_out, last, hidden),
                    &row(&b.hc_inject, last, hc),
                    hidden as i32,
                    hc as i32,
                    1,
                )?;
                b.tail_due.set(true);
                let _row = hipfire_runtime::dispatch::moe_telemetry::trace_rows([pos0 + last]);
                return crate::trunk_gpu::last_row_tail(gpu, cfg, w, s);
            }
            let after_mixer = if block16 { Owed::Bf16 } else { Owed::F32 };
            hc_read_rows(gpu, cfg, &lw.mlp_hc, b, &b.wide, &b.mixed, n, after_mixer)?;
            let mut deferred = false;
            if n <= MOE_SMALL_ROWS
                && moe_small_rows_enabled()
                && moe_small_rows(
                    gpu,
                    cfg,
                    &lw.moe,
                    &mut s.moe,
                    b,
                    &b.mixed,
                    &b.block_out,
                    n,
                    l,
                )?
            {
            } else if n <= MOE_SMALL_ROWS && moe_small_rows_enabled() {
                // A speculative verify or tiny prompt: decode's MoE per row (slot
                // GEMVs, router top-k on the GPU, no host round trip). The grouped
                // prefill GEMMs tile 16 rows and download the routing per layer.
                for t in 0..n {
                    crate::moe_gpu::moe_forward(
                        gpu,
                        cfg,
                        &lw.moe,
                        &mut s.moe,
                        &row(&b.mixed, t, cfg.hidden),
                        &row(&b.block_out, t, cfg.hidden),
                        Some(l),
                    )?;
                }
            } else {
                deferred = moe_rows(gpu, cfg, &lw.moe, b, &b.mixed, &b.block_out, n, Some(l))?;
            }
            owed = if deferred { Owed::Routed } else { Owed::F32 };
        }

        hc_read_rows(gpu, cfg, &w.mixer, b, &b.wide, &b.collapsed, n, owed)?;
        wide_as(gpu, b, n, width, false)?;
        let last = n - 1;
        gpu.memcpy_dtod_auto(&s.wide.buf, &row(&b.wide, last, width).buf, width * 4)?;
        gpu.memcpy_dtod_auto(
            &s.collapsed.buf,
            &row(&b.collapsed, last, hidden).buf,
            hidden * 4,
        )?;
        if all_logits {
            if b.logits.is_none() {
                b.logits = Some(gpu.zeros(&[b.rows * cfg.vocab], DType::F32)?);
            }
            let lg = b.logits.as_ref().expect("just allocated");
            crate::trunk_gpu::lm_head_rows(gpu, w, &b.collapsed, lg, n)?;
            gpu.memcpy_dtod_auto(&s.logits.buf, &row(lg, last, cfg.vocab).buf, cfg.vocab * 4)
        } else {
            crate::trunk_gpu::lm_head_rows(gpu, w, &s.collapsed, &s.logits, 1)
        }
    })();
    gpu.free_tensor(visible)?;
    result?;
    // A verify is this path's "token": re-arm the MoE expert-table build (and
    // flush any routing it staged), as the end of a decode step does. Without
    // it a decode that only ever verifies (MTP) never builds the tables, and
    // every verify row's MoE downloads its top-k ids to the host per layer.
    crate::moe_gpu::moe_flush_trace(gpu, cfg, &mut s.moe)
}

/// The last layer's MLP for all `n` rows of the chunk just run, when
/// [`prefill_chunk_into`] ran it for the last row only: leaves `b.wide` f32
/// and complete. The chunk's scratch must not have been used since.
pub fn finish_last_layer(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &TrunkWeights,
    b: &BatchScratch,
    n: usize,
) -> HipResult<()> {
    if !b.tail_due.replace(false) {
        return Ok(());
    }
    let l = cfg.layers - 1;
    let lw = &w.layers[l];
    hc_read_rows(gpu, cfg, &lw.mlp_hc, b, &b.wide, &b.mixed, n, Owed::F32)?;
    if moe_rows(gpu, cfg, &lw.moe, b, &b.mixed, &b.block_out, n, Some(l))? {
        moe_block_materialize(gpu, cfg, b, n)?;
    }
    wide_as(gpu, b, n, cfg.gated_residual.count * cfg.hidden, false)?;
    hc_write_rows(gpu, cfg, b, &b.wide, &b.block_out, n)
}

/// The trunk's sequence state as it stood after ROW 0 of a 2-row verify, so a
/// rejected draft (row 1) can be undone without re-running row 0.
///
/// The GDN recurrence is rebuilt from the state before the verify (`pre`) and the
/// verify kernel's delta tape (`rec`; the DFlash rollback mechanism since #506 --
/// slot 0 is NOT a state), the conv ring comes from the conv kernel's per-row
/// snapshot output, the PLE ring runs per row, so it is
/// copied after row 0; QSA caches only need their length rewound — a position
/// past it is never visible and is overwritten on the next write.
pub struct Row0Checkpoint {
    /// The recurrent state before the verify.
    pre: Vec<Option<GpuTensor>>,
    /// The verify's delta tape (over-allocated at n x state size).
    rec: Vec<Option<GpuTensor>>,
    conv: Vec<Option<GpuTensor>>,
    /// The PLE ring after each row (`rows` slots).
    ple: Vec<Option<GpuTensor>>,
    heads: usize,
    head_dim: usize,
    /// Rows a checkpointed forward may carry: the token and its drafts.
    pub rows: usize,
}

impl Row0Checkpoint {
    pub fn new(
        gpu: &mut Gpu,
        cfg: &Qwen4ExpConfig,
        st: &TrunkState,
        rows: usize,
    ) -> HipResult<Self> {
        let n = rows;
        let (mut pre, mut rec, mut conv, mut ple) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in 0..cfg.layers {
            match st.gdn[l].as_ref() {
                Some(g) => {
                    pre.push(Some(gpu.zeros(&[g.recurrent.numel()], DType::F32)?));
                    rec.push(Some(gpu.zeros(&[n * g.recurrent.numel()], DType::F32)?));
                    conv.push(Some(gpu.zeros(&[n * g.conv.numel()], DType::F32)?));
                }
                None => {
                    pre.push(None);
                    rec.push(None);
                    conv.push(None);
                }
            }
            ple.push(match st.ple[l].as_ref() {
                Some(p) => Some(gpu.zeros(&[n * p.conv_state.numel()], DType::F32)?),
                None => None,
            });
        }
        Ok(Self {
            pre,
            rec,
            conv,
            ple,
            heads: cfg.deltanet.value_heads,
            head_dim: cfg.deltanet.value_head_dim,
            rows,
        })
    }

    /// Put `st` back to its state after the first `keep` rows of an `n`-row
    /// verify; `len` is the sequence length row `keep - 1` ended (its position + 1).
    pub fn restore(
        &self,
        gpu: &mut Gpu,
        st: &mut TrunkState,
        len: usize,
        keep: usize,
        n: usize,
    ) -> HipResult<()> {
        debug_assert!(keep >= 1 && keep <= n && n <= self.rows);
        for l in 0..st.gdn.len() {
            if let (Some(g), Some(p0), Some(r), Some(c)) = (
                st.gdn[l].as_ref(),
                self.pre[l].as_ref(),
                self.rec[l].as_ref(),
                self.conv[l].as_ref(),
            ) {
                // State after row keep-1: the pre-verify state plus `keep` tape steps.
                gpu.gated_delta_net_f32_ckpt_restore(
                    &p0.buf,
                    &g.recurrent,
                    r,
                    n,
                    self.heads,
                    self.head_dim,
                    keep,
                )?;
                // The conv ring's snapshot is per row: slot keep-1.
                let bytes = g.conv.numel() * 4;
                gpu.memcpy_dtod_at_auto(&g.conv.buf, 0, &c.buf, (keep - 1) * bytes, bytes)?;
            }
            if let (Some(p), Some(c)) = (st.ple[l].as_ref(), self.ple[l].as_ref()) {
                let bytes = p.conv_state.numel() * 4;
                gpu.memcpy_dtod_at_auto(&p.conv_state.buf, 0, &c.buf, (keep - 1) * bytes, bytes)?;
            }
            if let Some(q) = st.qsa[l].as_mut() {
                q.len = q.len.min(len);
            }
        }
        Ok(())
    }

    pub fn free(self, gpu: &mut Gpu) {
        let Self {
            pre,
            rec,
            conv,
            ple,
            ..
        } = self;
        for t in pre.into_iter().chain(rec).chain(conv).chain(ple).flatten() {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Write the MTP head's attention cache for positions `pos0 .. pos0+n` WITHOUT
/// running its attention, MoE or mixer.
///
/// The head is one trunk layer over a fused input, and a position's cache entry
/// depends only on that position's fused input — never on an earlier
/// position's OUTPUT. So the prompt (and a speculative step that was accepted
/// without the head drafting from it) only needs fuse → attn read → K/V/indexer
/// write. `trunk_wide` is `[n, width]`, `embeds` the `n` next-token embeddings.
///
/// Runs in pieces of `hb.rows()` rows (entries are per position), so `hb` can
/// be far smaller than a prefill chunk.
#[allow(clippy::too_many_arguments)]
pub fn mtp_cache_rows(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    head: &crate::mtp_gpu::MtpWeightsGpu,
    hb: &BatchScratch,
    cache: &mut QsaCache,
    trunk_wide: &GpuTensor,
    embeds: &[f32],
    pos0: usize,
    n: usize,
    fusion: crate::mtp::Fusion,
) -> HipResult<()> {
    let (hidden, width) = (cfg.hidden, cfg.gated_residual.count * cfg.hidden);
    if n == 0 || embeds.len() < n * hidden {
        return Err(HipError::new(0, "qwen4_exp mtp_cache_rows: bad row count"));
    }
    let mut i = 0;
    while i < n {
        let m = (n - i).min(hb.rows);
        mtp_cache_piece(
            gpu,
            cfg,
            head,
            hb,
            cache,
            &trunk_wide.sub_offset(i * width, m * width),
            &embeds[i * hidden..(i + m) * hidden],
            pos0 + i,
            m,
            fusion,
        )?;
        i += m;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mtp_cache_piece(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    head: &crate::mtp_gpu::MtpWeightsGpu,
    hb: &BatchScratch,
    cache: &mut QsaCache,
    trunk_wide: &GpuTensor,
    embeds: &[f32],
    pos0: usize,
    n: usize,
    fusion: crate::mtp::Fusion,
) -> HipResult<()> {
    let (hidden, hc) = (cfg.hidden, cfg.gated_residual.count);
    let width = hc * hidden;
    let eps = cfg.rms_norm_eps;
    // Same arithmetic as `mtp_gpu::fuse_inputs`, batched: `fc_hidden` runs on
    // each of the n*hc streams (one GEMM over [n*hc, hidden]), `fc_embedding`
    // once per row, and the embedding projection is added per `fusion`.
    // One launch each, not one per row (a 2K prompt paid ~6K launches here).
    gpu.hc_grouped_rmsnorm_rows(
        &rows(trunk_wide, n, width),
        &head.pre_fc_norm_hidden,
        &rows(&hb.ple_out, n, width),
        hidden as i32,
        hc as i32,
        eps,
        n,
    )?;
    let e = gpu.upload_f32(embeds, &[n * hidden])?;
    let r = (|| -> HipResult<()> {
        gpu.hc_grouped_rmsnorm_rows(
            &e,
            &head.pre_fc_norm_embedding,
            &rows(&hb.mixed, n, hidden),
            hidden as i32,
            1,
            eps,
            n,
        )?;
        weight_gemm(gpu, &head.fc_embedding, &hb.mixed, &hb.block_out, n)?;
        hb.wide_half.set(false);
        weight_gemm(gpu, &head.fc_hidden, &hb.ple_out, &hb.wide, n * hc)?;
        // wide[t][st] += block_out[t], every row in one strided launch per stream.
        let streams = match fusion {
            crate::mtp::Fusion::BroadcastAllStreams => hc,
            crate::mtp::Fusion::Stream0Only => 1,
        };
        for st in 0..streams {
            gpu.strided_copy_2d(
                &hb.block_out,
                0,
                hidden,
                &hb.wide,
                st * hidden,
                hc * hidden,
                n,
                hidden,
                true,
            )?;
        }
        Ok(())
    })();
    gpu.free_tensor(e)?;
    r?;
    hc_read_rows(
        gpu,
        cfg,
        &head.attn_hc,
        hb,
        &hb.wide,
        &hb.mixed,
        n,
        Owed::No,
    )?;
    let vis: Vec<f32> = (0..pos0 + n).map(bits).collect();
    let visible = gpu.upload_f32(&vis, &[vis.len()])?;
    let r = qsa_project_write(
        gpu, cfg, &head.qsa, hb, cache, &hb.mixed, pos0, n, &visible, false,
    )
    .map(|_| ());
    gpu.free_tensor(visible)?;
    r
}

// ── Cross-session decode (continuous batching) ──────────────────────────────

/// One decode step for `states.len()` INDEPENDENT sessions in one layer-major
/// forward: row `b` is session `b`'s newest token (the last of `histories[b]`)
/// at its own position, against its own state.
///
/// Everything that reads a weight runs once over all rows: the hyper-connection
/// reads, the DeltaNet projections, the routed experts (grouped across rows by
/// `moe_small_rows`), the PLE key/value projections and the `lm_head`. Only
/// sequence state is per row:
///
/// * DeltaNet conv ring + recurrence: the routed kernels (one launch each, a
///   state pointer per session), bit-identical to the linear ones;
/// * QSA: projection, cache write and attention per session (`qsa_rows` on
///   that row alone);
/// * PLE: the dilated ring per row.
///
/// Leaves `[n, vocab]` logits in `logits`. The rows' streams stay in `b`.
/// No MTP taps and no speculation: the batched path is greedy.
#[allow(clippy::too_many_arguments)]
pub fn decode_rows_multi(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &TrunkWeights,
    states: &mut [&mut TrunkState],
    s: &mut TrunkScratch,
    b: &mut BatchScratch,
    embed_table: &[f32],
    ngram_rows: Option<&dyn NgramRows>,
    histories: &[&[u32]],
    eos: u32,
    logits: &GpuTensor,
) -> HipResult<()> {
    let n = states.len();
    if n == 0 || n != histories.len() || n > b.rows || histories.iter().any(|h| h.is_empty()) {
        return Err(HipError::new(
            0,
            &format!(
                "qwen4_exp batched decode: {n} states, {} histories, scratch holds {}",
                histories.len(),
                b.rows
            ),
        ));
    }
    b.tail_due.set(false);
    let (hidden, hc, layers) = (cfg.hidden, cfg.gated_residual.count, cfg.layers);
    let width = hc * hidden;

    // Seed every stream with a copy of its row's token embedding.
    let mut seeded: Vec<f32> = Vec::with_capacity(n * hidden);
    for h in histories {
        let tok = *h.last().expect("non-empty") as usize;
        seeded.extend_from_slice(&embed_table[tok * hidden..(tok + 1) * hidden]);
    }
    let up = gpu.upload_f32(&seeded, &[n * hidden])?;
    let idx: Vec<u8> = (0..n * hc)
        .flat_map(|i| ((i / hc) as i32).to_le_bytes())
        .collect();
    let map = gpu.upload_raw_pooled(&idx, &[idx.len()])?;
    let r = gpu.zaya_gather_rows_f32(&rows(&b.wide, n, width), &up, &map.buf, hidden, n * width);
    gpu.free_tensor(map)?;
    gpu.free_tensor(up)?;
    r?;
    b.wide_half.set(false);

    // Positions are the identity, so one list serves every session's RoPE and
    // visibility: session b reads `visible[..=pos_b]`.
    let max_len = histories.iter().map(|h| h.len()).max().unwrap_or(1);
    let vis: Vec<f32> = (0..max_len).map(bits).collect();
    let visible = gpu.upload_f32(&vis, &[vis.len()])?;

    // DeltaNet routing: `[session][layer]` device pointers to each session's
    // recurrence and conv ring (0 on a QSA layer, never read there).
    let mut rec = vec![0u64; n * layers];
    let mut conv = vec![0u64; n * layers];
    for (i, st) in states.iter().enumerate() {
        for (l, g) in st.gdn.iter().enumerate() {
            if let Some(g) = g {
                rec[i * layers + l] = g.recurrent.buf.as_ptr() as u64;
                conv[i * layers + l] = g.conv.buf.as_ptr() as u64;
            }
        }
    }
    let bytes = |v: &[u64]| v.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<u8>>();
    let rec_t = gpu.upload_raw_pooled(&bytes(&rec), &[rec.len()])?;
    let conv_t = gpu.upload_raw_pooled(&bytes(&conv), &[conv.len()])?;
    let row_idx: Vec<u8> = (0..n as i32).flat_map(|i| i.to_le_bytes()).collect();
    let row_t = gpu.upload_raw_pooled(&row_idx, &[n])?;

    let ids: Option<Vec<u64>> = cfg.ngram.as_ref().map(|ng| {
        histories
            .iter()
            .flat_map(|h| ple_ngram_ids(ng, cfg.vocab as u64, eos, h, h.len() - 1, 1))
            .collect()
    });

    let wide = rows(&b.wide, n, width);
    let result = (|| -> HipResult<()> {
        let mut owed = Owed::No;
        for l in 0..layers {
            let lw = &w.layers[l];
            if lw.ple.is_some() {
                wide_as(gpu, b, n, width, false)?;
            }
            if owed == Owed::Routed && lw.ple.is_some() {
                moe_block_materialize(gpu, cfg, b, n)?;
                owed = Owed::F32;
            }
            if owed != Owed::No && lw.ple.is_some() {
                hc_write_rows(gpu, cfg, b, &b.wide, &b.block_out, n)?;
                owed = Owed::No;
            }
            if let (Some(pw), Some(ng), Some(src), Some(ids)) = (
                lw.ple.as_ref(),
                cfg.ngram.as_ref(),
                ngram_rows,
                ids.as_ref(),
            ) {
                let emb = src
                    .gather(ids, ng.head_dim())
                    .map_err(|e| HipError::new(0, &e))?;
                let g_emb = gpu.upload_f32(&emb, &[emb.len()])?;
                let r = (|| -> HipResult<()> {
                    weight_gemm(gpu, &pw.key_proj, &g_emb, &b.ple_key, n)?;
                    weight_gemm(gpu, &pw.value_proj, &g_emb, &b.ple_value, n)?;
                    for (t, st) in states.iter().enumerate() {
                        let ps = st.ple[l].as_ref().expect("ple state on the ple layer");
                        ple_tail(
                            gpu,
                            cfg,
                            pw,
                            ps,
                            &row(&b.wide, t, width),
                            &row(&b.ple_key, t, width),
                            &row(&b.ple_value, t, hidden),
                            &row(&b.ple_out, t, width),
                        )?;
                    }
                    gpu.add_inplace_f32(&wide, &rows(&b.ple_out, n, width))
                })();
                gpu.free_tensor(g_emb)?;
                r?;
            }

            hc_read_rows(
                gpu,
                cfg,
                &lw.attn_hc,
                b,
                &b.wide,
                &b.mixed,
                n,
                std::mem::replace(&mut owed, Owed::No),
            )?;
            match &lw.mixer {
                TokenMixer::Gdn(gw) => {
                    gdn_rows_routed(gpu, cfg, gw, b, (&rec_t, &conv_t, &row_t), l, n)?;
                }
                TokenMixer::Qsa(qw) => {
                    // ponytail: one `qsa_rows` per session, so the QSA q/k/v/o
                    // projections are read B times a step. Split projection
                    // (batched over B rows) from per-cache attention if the B>1
                    // step profile shows it.
                    for (t, st) in states.iter_mut().enumerate() {
                        let cache = st.qsa[l].as_mut().expect("kv cache on a sparse-attn layer");
                        let pos = histories[t].len() - 1;
                        qsa_rows(
                            gpu,
                            cfg,
                            qw,
                            b,
                            &s.qsa,
                            cache,
                            &row(&b.mixed, t, hidden),
                            &row(&b.block_out, t, hidden),
                            pos,
                            1,
                            &visible,
                            false,
                        )?;
                    }
                }
            }
            hc_read_rows(gpu, cfg, &lw.mlp_hc, b, &b.wide, &b.mixed, n, Owed::F32)?;
            let mut deferred = false;
            if n <= MOE_SMALL_ROWS
                && moe_small_rows_enabled()
                && moe_small_rows(
                    gpu,
                    cfg,
                    &lw.moe,
                    &mut s.moe,
                    b,
                    &b.mixed,
                    &b.block_out,
                    n,
                    l,
                )?
            {
            } else if n <= MOE_SMALL_ROWS && moe_small_rows_enabled() {
                for t in 0..n {
                    crate::moe_gpu::moe_forward(
                        gpu,
                        cfg,
                        &lw.moe,
                        &mut s.moe,
                        &row(&b.mixed, t, hidden),
                        &row(&b.block_out, t, hidden),
                        Some(l),
                    )?;
                }
            } else {
                deferred = moe_rows(gpu, cfg, &lw.moe, b, &b.mixed, &b.block_out, n, Some(l))?;
            }
            owed = if deferred { Owed::Routed } else { Owed::F32 };
        }
        hc_read_rows(gpu, cfg, &w.mixer, b, &b.wide, &b.collapsed, n, owed)?;
        wide_as(gpu, b, n, width, false)?;
        crate::trunk_gpu::lm_head_rows(gpu, w, &b.collapsed, logits, n)
    })();
    for t in [visible, rec_t, conv_t, row_t] {
        gpu.free_tensor(t)?;
    }
    result?;
    crate::moe_gpu::moe_flush_trace(gpu, cfg, &mut s.moe)
}

/// [`gdn_rows`] for rows that belong to different sessions: the projections,
/// gates, norms and output run over all `n` rows; the conv ring and the
/// recurrence take each row's session state through `tables` = (recurrence
/// pointers, conv pointers, row → session), `[session][layer]` with a stride
/// of `cfg.layers`. f32 out in `b.block_out`.
fn gdn_rows_routed(
    gpu: &mut Gpu,
    cfg: &Qwen4ExpConfig,
    w: &GdnWeights,
    b: &BatchScratch,
    tables: (&GpuTensor, &GpuTensor, &GpuTensor),
    layer: usize,
    n: usize,
) -> HipResult<()> {
    let (rec, conv, row_of) = tables;
    let d = &cfg.deltanet;
    let hd = d.key_head_dim;
    let vh = d.value_heads;
    let ratio = d.value_per_key();
    weight_gemm_rows_shared_x(
        gpu,
        &b.mixed,
        &[
            (&w.in_proj_qkv, &b.g_qkv),
            (&w.in_proj_z, &b.g_z),
            (&w.in_proj_a, &b.g_alpha),
            (&w.in_proj_b, &b.g_beta),
        ],
        &[
            w.in_proj_qkvz.as_ref().map(|c| (0, c)),
            w.in_proj_ab.as_ref().map(|c| (2, c)),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>(),
        n,
        Some(16),
    )?;
    gpu.fused_sigmoid_alpha_gate_f32_batched(&b.g_beta, &b.g_alpha, &w.dt_bias, &w.a_log, vh, n)?;
    gpu.conv1d_silu_split_routed_f32_n(
        &b.g_q_raw,
        &b.g_k_raw,
        &b.g_v,
        &b.g_qkv,
        &w.conv_weight,
        conv,
        row_of,
        cfg.layers,
        layer,
        d.key_heads * hd,
        d.z_dim(),
        n,
        n,
    )?;
    gpu.fused_qk_l2_norm_scale_f32_batched(
        &b.g_q_raw,
        &b.g_k_raw,
        d.key_heads,
        hd,
        1.0 / (hd as f32).sqrt(),
        cfg.rms_norm_eps,
        n,
    )?;
    if ratio > 1 {
        gpu.repeat_interleave_qk_f32_batched(
            &b.g_q_raw,
            &b.g_k_raw,
            &b.g_q,
            &b.g_k,
            d.key_heads,
            ratio,
            hd,
            n,
        )?;
    } else {
        let bytes = n * d.key_heads * hd * 4;
        gpu.memcpy_dtod_auto(&b.g_q.buf, &b.g_q_raw.buf, bytes)?;
        gpu.memcpy_dtod_auto(&b.g_k.buf, &b.g_k_raw.buf, bytes)?;
    }
    gpu.gated_delta_net_f32_routed_batch_seq(
        &b.g_q,
        &b.g_k,
        &b.g_v,
        &b.g_alpha,
        &b.g_beta,
        rec,
        row_of,
        &b.g_attn,
        cfg.layers,
        layer,
        n,
        vh,
        d.value_head_dim,
        n,
    )?;
    if d.output_gate_sigmoid {
        gpu.gated_norm_sigmoid_f32(
            &b.g_attn,
            &b.g_z,
            &w.norm_weight,
            &b.g_gated,
            vh as i32,
            d.value_head_dim as i32,
            n as i32,
            cfg.rms_norm_eps,
        )?;
    } else {
        let span = d.z_dim();
        for t in 0..n {
            gpu.gated_norm_f32(
                &row(&b.g_attn, t, span),
                &row(&b.g_z, t, span),
                &w.norm_weight,
                &row(&b.g_gated, t, span),
                vh,
                d.value_head_dim,
                cfg.rms_norm_eps,
            )?;
        }
    }
    weight_gemm(gpu, &w.out_proj, &b.g_gated, &b.block_out, n)
}
