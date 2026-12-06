// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Generic, arch-neutral two-stage ("coarse shortlist + fine rescore") lm_head
//! decode.
//!
//! The math is arch-agnostic: it operates on a final hidden state (`fnorm`,
//! f32 `[H]`) and the model's bf16 lm_head weight (`[V, H]`) and produces
//! logits `[V]`. Stage 1 scores every vocab row cheaply with a per-row
//! symmetric Q`bits` GEMV; Stage 2 selects a device-side top-`K` shortlist and
//! rescores exactly those rows at bf16, scattering into a `-inf`-masked logit
//! buffer. When the coarse recall@1 at `K` is 100%, the argmax is exact
//! (greedy-lossless).
//!
//! This is the generalized hoist of the private zaya implementation
//! (`crates/hipfire-arch-zaya/src/gpu.rs`). v1 is the MINIMAL path: `bits ∈
//! {2,4}`, no low-rank projection, no residual correction. The zaya-specific
//! `ZayaGpuWeights` / `embed.wt_mk()` plumbing is gone — callers pass the bf16
//! `&GpuTensor` and `(vocab, hidden)` directly.

use super::{DType, Gpu, GpuTensor};

/// Built coarse tier: per-row symmetric Q`bits` codes + per-row f32 scale.
///
/// `q4` holds `vocab * kdim * bits / 8` packed bytes (the name is historical —
/// it carries Q2 packing too when `bits == 2`). `scales[v]` is the row's L2
/// norm folded with the shared unit dequant scale, so `scale * dequant(code) ≈
/// W[v]`. `kdim == hidden` in the minimal (no-projection) path.
pub struct LmheadCoarse {
    pub q4: GpuTensor,
    pub scales: GpuTensor,
    pub kdim: usize,
    pub bits: usize, // 1, 2 or 4
    /// 2-bit tiers: rows stored in the signed-FWHT-128 basis of
    /// `rotate_x_mq_128` (seeds 43/1043), so the scorer rotates x first. The
    /// rotation spreads the hidden state's massive-activation dims (one
    /// Flash-Next dim sits at 35x the row RMS) over 128 dims; unrotated, the
    /// 2-bit error on those few weight columns times the outlier dominated the
    /// score and the true argmax fell outside a 1024-row shortlist.
    pub rot128: bool,
}

/// Build the coarse tier from any source of f32 weight rows.
///
/// `fill_row(v, dst)` writes row `v`'s `hidden` weights into `dst`. Splitting it
/// out this way is what lets a COMPACT-RESIDENT (qt 36) head share this code
/// with the bf16 one — the tier only ever needs each row's L2 norm and the
/// quantized direction, never the source encoding.
pub fn build_lmhead_coarse_rows(
    gpu: &mut Gpu,
    vocab: usize,
    hidden: usize,
    bits: usize,
    mut fill_row: impl FnMut(usize, &mut [f32]),
) -> Result<LmheadCoarse, String> {
    if bits == 1 {
        return build_sign_tier(gpu, vocab, hidden, fill_row);
    }
    if bits != 2 && bits != 4 {
        return Err(format!("lmhead coarse: bits must be 1, 2 or 4, got {bits}"));
    }
    let kdim = hidden; // no low-rank projection in the minimal path.
                       // Global symmetric quant range + packing density for the chosen bit-width.
    let (lo, hi, max_mag, per_byte) = if bits == 2 {
        (-2.0f32, 1.0f32, 2.0f32, 4usize)
    } else {
        (-7.0f32, 7.0f32, 7.0f32, 2usize)
    };
    // The unit direction has L2 norm 1; a 3σ clip over `kdim` roughly Gaussian
    // components lands at ±3/√kdim, so scale so that maps to the code extreme.
    let unit_scale = 3.0f32 / (max_mag * (kdim as f32).sqrt());
    let inv = 1.0 / unit_scale;
    let kb = kdim / per_byte;
    let rot128 = bits == 2 && kdim % 128 == 0;
    let (s1, s2) = (
        hipfire_primitives::fwht::gen_fwht_signs(43, 128),
        hipfire_primitives::fwht::gen_fwht_signs(1043, 128),
    );
    let mut q4 = vec![0u8; vocab * kb];
    let mut scales = vec![0f32; vocab];
    let mut wv = vec![0f32; hidden];
    for v in 0..vocab {
        fill_row(v, &mut wv);
        if rot128 {
            for g in wv.chunks_exact_mut(128) {
                hipfire_primitives::fwht::signed_fwht(g, &s1, &s2);
            }
        }
        let norm = wv.iter().map(|&x| x * x).sum::<f32>().sqrt();
        let q = &mut q4[v * kb..(v + 1) * kb];
        if norm > 0.0 && bits == 2 {
            // Symmetric 4-level grid, the Lloyd-Max quantizer of a Gaussian:
            // levels (2n-3)*step/2 for codes n = 0..3, step ~= sigma (the
            // kernel decodes 2n-3, so the row scale is step/2). The old
            // {-2,-1,0,1} grid at a 1.5 sigma step zeroed most components and
            // clipped positives at +1; its top-1024 shortlist could miss the
            // true argmax of a real Flash-Next row.
            let step = 0.9957 * norm / (kdim as f32).sqrt();
            let qz = |d: usize| ((wv[d] / step).floor() + 2.0).clamp(0.0, 3.0) as u8;
            for i in 0..kb {
                q[i] =
                    qz(4 * i) | (qz(4 * i + 1) << 2) | (qz(4 * i + 2) << 4) | (qz(4 * i + 3) << 6);
            }
            scales[v] = 0.5 * step;
            continue;
        }
        if norm > 0.0 {
            let ni = inv / norm;
            let qz = |d: usize| ((wv[d] * ni).round().clamp(lo, hi) as i32) as u8;
            if bits == 2 {
                for i in 0..kb {
                    q[i] = (qz(4 * i) & 0x3)
                        | ((qz(4 * i + 1) & 0x3) << 2)
                        | ((qz(4 * i + 2) & 0x3) << 4)
                        | ((qz(4 * i + 3) & 0x3) << 6);
                }
            } else {
                for i in 0..kb {
                    q[i] = (qz(2 * i) & 0xF) | ((qz(2 * i + 1) & 0xF) << 4);
                }
            }
        }
        scales[v] = norm * unit_scale;
    }
    let q4buf = gpu
        .upload_raw(&q4, &[q4.len()])
        .map_err(|e| format!("lmhead coarse upload q: {e:?}"))?;
    let scbuf = gpu
        .upload_f32(&scales, &[vocab])
        .map_err(|e| format!("lmhead coarse upload scales: {e:?}"))?;
    Ok(LmheadCoarse {
        q4: q4buf,
        scales: scbuf,
        kdim,
        bits,
        rot128,
    })
}

/// The 1-bit tier: each row's sign in the signed-FWHT-128 basis, scaled by
/// the row's mean |w| (the L1-optimal scale of a sign code), packed for
/// `gemv_q1_f32_xs{4,5}` (see the kernel for the lane-major layout; `hidden`
/// must be 2048 or 2560). Offline on Flash-Next reply rows the exact argmax stays inside a
/// 64-row shortlist 99.9% of the time (100% at 128, and on every row whose top
/// probability is >= 0.5), so it serves a draft head, not an exact consumer.
fn build_sign_tier(
    gpu: &mut Gpu,
    vocab: usize,
    hidden: usize,
    mut fill_row: impl FnMut(usize, &mut [f32]),
) -> Result<LmheadCoarse, String> {
    if hidden != 2560 && hidden != 2048 {
        return Err(format!(
            "lmhead coarse: 1-bit tier needs hidden 2048 or 2560, got {hidden}"
        ));
    }
    let xw = hidden / 512; // 16-dim slices a lane owns; 2 xw words a 4-row group
    let (s1, s2) = (
        hipfire_primitives::fwht::gen_fwht_signs(43, 128),
        hipfire_primitives::fwht::gen_fwht_signs(1043, 128),
    );
    let groups = vocab.div_ceil(4);
    let mut words = vec![0u32; groups * 32 * 2 * xw];
    let mut scales = vec![0f32; groups * 4];
    let mut wv = vec![0f32; hidden];
    for v in 0..vocab {
        fill_row(v, &mut wv);
        for g in wv.chunks_exact_mut(128) {
            hipfire_primitives::fwht::signed_fwht(g, &s1, &s2);
        }
        scales[v] = wv.iter().map(|x| x.abs()).sum::<f32>() / hidden as f32;
        let (g, i) = (v / 4, v % 4);
        for (d, &x) in wv.iter().enumerate() {
            if x >= 0.0 {
                let (c, j) = (d / 16, d % 16);
                let (l, t) = (c % 32, c / 32);
                let b = i * 16 * xw + t * 16 + j;
                words[(g * 32 + l) * 2 * xw + b / 32] |= 1 << (b % 32);
            }
        }
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let q4 = gpu
        .upload_raw(&bytes, &[bytes.len()])
        .map_err(|e| format!("lmhead coarse upload q1: {e:?}"))?;
    let scbuf = gpu
        .upload_f32(&scales, &[scales.len()])
        .map_err(|e| format!("lmhead coarse upload scales: {e:?}"))?;
    Ok(LmheadCoarse {
        q4,
        scales: scbuf,
        kdim: hidden,
        bits: 1,
        rot128: true,
    })
}

/// Build the coarse tier from the model's bf16 lm_head weight `[vocab, hidden]`.
///
/// Downloads the bf16 rows once and hands them to [`build_lmhead_coarse_rows`].
pub fn build_lmhead_coarse_bf16(
    gpu: &mut Gpu,
    lmhead_bf16: &GpuTensor,
    vocab: usize,
    hidden: usize,
    bits: usize,
) -> Result<LmheadCoarse, String> {
    let bytes = gpu
        .download_raw(lmhead_bf16, vocab * hidden * 2)
        .map_err(|e| format!("lmhead coarse download: {e:?}"))?;
    build_lmhead_coarse_rows(gpu, vocab, hidden, bits, |v, dst| {
        let row = &bytes[v * hidden * 2..(v + 1) * hidden * 2];
        for (i, d) in dst.iter_mut().enumerate() {
            let u = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
            // bf16 -> f32: the bf16 bits are the high 16 bits of the f32.
            *d = f32::from_bits((u as u32) << 16);
        }
    })
}

/// Coarse-score every vocab row: `coarse[v] = scale[v] · <dequant(code[v]),
/// fnorm>`. Allocates and returns the `[vocab]` f32 score buffer (caller frees).
/// Minimal path: no projection, no low-rank correction.
pub fn coarse_score(
    gpu: &mut Gpu,
    c: &LmheadCoarse,
    fnorm: &GpuTensor,
    vocab: usize,
    _hidden: usize,
) -> Result<GpuTensor, String> {
    let kdim = c.kdim;
    let coarse = gpu
        .zeros(&[vocab], DType::F32)
        .map_err(|e| format!("lmhead coarse alloc: {e:?}"))?;
    if c.bits == 1 {
        let xr = rotated_rows(gpu, c, fnorm, 1)?;
        let r = gpu
            .gemv_q1_f32(
                &c.q4,
                &c.scales,
                xr.as_ref().unwrap_or(fnorm),
                &coarse,
                vocab,
                kdim,
            )
            .map_err(|e| format!("lmhead coarse gemv q1: {e:?}"));
        if let Some(t) = xr {
            let _ = gpu.free_tensor(t);
        }
        r?;
    } else if c.bits == 2 {
        let xr = rotated_rows(gpu, c, fnorm, 1)?;
        let r = gpu
            .gemv_q2l_f32(
                &c.q4,
                &c.scales,
                xr.as_ref().unwrap_or(fnorm),
                &coarse,
                vocab,
                kdim,
            )
            .map_err(|e| format!("lmhead coarse gemv q2: {e:?}"));
        if let Some(t) = xr {
            let _ = gpu.free_tensor(t);
        }
        r?;
    } else {
        gpu.gemv_q4sym_f32(&c.q4, &c.scales, fnorm, &coarse, vocab, kdim)
            .map_err(|e| format!("lmhead coarse gemv q4: {e:?}"))?;
    }
    Ok(coarse)
}

/// `n` rows of `x` in the tier's basis: a rotated copy (caller frees) when the
/// tier is stored rotated, else `None` (score `x` itself).
fn rotated_rows(
    gpu: &mut Gpu,
    c: &LmheadCoarse,
    x: &GpuTensor,
    n: usize,
) -> Result<Option<GpuTensor>, String> {
    if !c.rot128 {
        return Ok(None);
    }
    let t = gpu
        .alloc_tensor(&[n * c.kdim], DType::F32)
        .map_err(|e| format!("lmhead coarse x_rot alloc: {e:?}"))?;
    gpu.rotate_x_mq_128_batched(x, &t, c.kdim, n)
        .map_err(|e| format!("lmhead coarse rotate: {e:?}"))?;
    Ok(Some(t))
}

/// Buffer slack added on top of the histogram's candidate count. It absorbs the
/// floor-division mismatch between the host's reconstructed `tau` and the
/// kernel's binning; the extra slots are `0xFFFFFFFF` sentinels the fine gather
/// skips, so they are NOT extra candidates. Subtract it to recover the real
/// shortlist size.
pub const TOPK_SLACK: usize = 512;

/// Device top-K over `coarse` [V]: min/max → histogram → threshold scan →
/// compact. Returns `(idx buffer, cap)` where `idx` is `-1`-sentinel-filled
/// (`0xFFFFFFFF`) `cap` slots holding a SUPERSET of the exact top-`kk` rows (the
/// fine bf16 pass rescores exactly, so extra candidates are harmless). Only
/// three tiny scalars (min/max + histogram) cross to the host. Caller frees the
/// returned buffer.
pub fn gpu_topk(
    gpu: &mut Gpu,
    coarse: &GpuTensor,
    vocab: usize,
    kk: usize,
) -> Result<(GpuTensor, usize), String> {
    const NBINS: usize = 4096;
    let kk = kk.min(vocab).max(1);
    // Folded stats buffer: [0..NBINS) histogram bins (zeroed) | [NBINS] min key
    // | [NBINS+1] max key. minmax writes the tail; hist reads lo/hi from it
    // on-device, so the whole top-K needs ONE host download (the histogram).
    let stats = gpu
        .zeros(&[NBINS + 2], DType::F32)
        .map_err(|e| format!("lmhead topk stats: {e:?}"))?;
    // Init the min slot to 0xFFFFFFFF so atomicMin reduces it (max slot stays 0).
    let lo_slot = stats.sub_offset(NBINS, 1);
    gpu.hip
        .memset(&lo_slot.buf, 0xFF, 4)
        .map_err(|e| format!("lmhead topk min-init: {e:?}"))?;
    gpu.lmhead_coarse_minmax(coarse, &stats, vocab, NBINS)
        .map_err(|e| format!("lmhead topk minmax: {e:?}"))?;
    gpu.lmhead_coarse_hist(coarse, &stats, vocab, NBINS)
        .map_err(|e| format!("lmhead topk hist: {e:?}"))?;
    let _ = gpu.hip.device_synchronize();
    let sb = gpu
        .download_raw(&stats, (NBINS + 2) * 4)
        .map_err(|e| format!("lmhead topk stats download: {e:?}"))?;
    let _ = gpu.free_tensor(stats);
    let rd =
        |i: usize| u32::from_le_bytes([sb[i * 4], sb[i * 4 + 1], sb[i * 4 + 2], sb[i * 4 + 3]]);
    let lo = rd(NBINS);
    let hi = rd(NBINS + 1);
    // Scan bins top-down until the cumulative count reaches kk → threshold τ.
    let mut acc = 0usize;
    let mut boundary = 0usize;
    for b in (0..NBINS).rev() {
        acc += rd(b) as usize;
        if acc >= kk {
            boundary = b;
            break;
        }
    }
    let range = (hi as u64) - (lo as u64) + 1;
    let tau = (lo as u64 + (boundary as u64) * range / (NBINS as u64)) as u32;
    let cap = acc + TOPK_SLACK; // count == acc up to integer-division rounding; +slack.
                                // Sentinel-fill idx (0xFFFFFFFF), compact key≥τ rows into it, and let the
                                // fine gather run over all `cap` slots skipping sentinels.
    let idxbuf = gpu
        .zeros(&[cap], DType::F32)
        .map_err(|e| format!("lmhead topk idx alloc: {e:?}"))?;
    gpu.hip
        .memset(&idxbuf.buf, 0xFF, cap * 4)
        .map_err(|e| format!("lmhead topk idx-init: {e:?}"))?;
    let counter = gpu
        .zeros(&[1], DType::F32)
        .map_err(|e| format!("lmhead topk counter: {e:?}"))?; // device write-cursor (not read back)
    gpu.lmhead_coarse_compact(coarse, &idxbuf, &counter, vocab, tau, cap)
        .map_err(|e| format!("lmhead topk compact: {e:?}"))?;
    let _ = gpu.free_tensor(counter);
    Ok((idxbuf, cap))
}

/// Full two-stage serving path. Coarse-score all `vocab` rows with the per-row
/// Q`bits` scorer, device-select the top-`topk` shortlist, cast `fnorm` to
/// bf16, `-inf`-mask `logits_out`, then rescore exactly the shortlisted rows at
/// bf16 and scatter into `logits_out`. Greedy-exact when the coarse recall@1 =
/// 100% at `topk`. Mirrors the GPU-topk default arm of `lmhead_twostage_serve`.
pub fn lmhead_twostage_serve_bf16(
    gpu: &mut Gpu,
    lmhead_bf16: &GpuTensor,
    coarse: &LmheadCoarse,
    fnorm: &GpuTensor,
    logits_out: &GpuTensor,
    vocab: usize,
    hidden: usize,
    topk: usize,
) -> Result<usize, String> {
    let kk = topk.min(vocab).max(1);
    let scores = coarse_score(gpu, coarse, fnorm, vocab, hidden)?;
    let (idxbuf, count) = gpu_topk(gpu, &scores, vocab, kk)?;
    let _ = gpu.free_tensor(scores);
    let xb = gpu
        .alloc_tensor(&[hidden], DType::BF16)
        .map_err(|e| format!("lmhead fine xb: {e:?}"))?;
    gpu.cast_f32_to_bf16(fnorm, &xb)
        .map_err(|e| format!("lmhead fine cast: {e:?}"))?;
    gpu.fill_f32(logits_out, f32::NEG_INFINITY)
        .map_err(|e| format!("lmhead mask: {e:?}"))?;
    gpu.gemv_bf16_gather_f32(lmhead_bf16, &idxbuf, &xb, logits_out, count, hidden)
        .map_err(|e| format!("lmhead fine gather: {e:?}"))?;
    let _ = gpu.free_tensor(idxbuf);
    let _ = gpu.free_tensor(xb);
    Ok(count.saturating_sub(TOPK_SLACK))
}

/// Two-stage serving path for a COMPACT-RESIDENT Opus (qt 36) lm_head.
///
/// Same three steps as [`lmhead_twostage_serve_bf16`] — coarse-score every row,
/// device-select a shortlist, rescore exactly those rows and scatter into a
/// `-inf`-masked logit buffer — but the fine pass reads the OqPlusCompact blocks
/// directly, so there is no expanded fine tier and no bf16 cast.
///
/// `x_rot` must be the FWHT-rotated activation (AWQ-divided first when the head
/// carries an `awq_scale`), because that is the basis the stored compact weights
/// are in. The coarse tier is built from those same weights decoded, so both
/// tiers score the same vector.
///
/// Greedy-exact when the coarse recall@1 is 100% at `topk`; it truncates the
/// tail to the shortlist, so this is a decode/argmax fast path and scoring paths
/// must leave it off.
#[allow(clippy::too_many_arguments)]
pub fn lmhead_twostage_serve_compact(
    gpu: &mut Gpu,
    lmhead_compact: &GpuTensor,
    coarse: &LmheadCoarse,
    x_rot: &GpuTensor,
    logits_out: &GpuTensor,
    vocab: usize,
    hidden: usize,
    block_stride: usize,
    topk: usize,
) -> Result<usize, String> {
    let kk = topk.min(vocab).max(1);
    let scores = coarse_score(gpu, coarse, x_rot, vocab, hidden)?;
    let (idxbuf, count) = gpu_topk(gpu, &scores, vocab, kk)?;
    let _ = gpu.free_tensor(scores);
    gpu.fill_f32(logits_out, f32::NEG_INFINITY)
        .map_err(|e| format!("lmhead mask: {e:?}"))?;
    let res = gpu
        .gemv_oq_compact_gather_f32(
            lmhead_compact,
            &idxbuf,
            x_rot,
            logits_out,
            count,
            vocab,
            hidden,
            block_stride,
        )
        .map_err(|e| format!("lmhead fine compact gather: {e:?}"));
    let _ = gpu.free_tensor(idxbuf);
    res.map(|()| count.saturating_sub(TOPK_SLACK))
}

/// Two-stage lm_head over a Q8_0 head (blocks of [f16 scale][32 x int8]): the
/// coarse tier shortlists `topk` rows, the fine pass rescores them exactly from
/// the Q8_0 weights into a `-inf`-masked `logits_out`. For ARGMAX consumers
/// (a speculative draft head): the tail outside the shortlist is not computed.
#[allow(clippy::too_many_arguments)]
pub fn lmhead_twostage_serve_q8(
    gpu: &mut Gpu,
    lmhead_q8: &GpuTensor,
    coarse: &LmheadCoarse,
    x: &GpuTensor,
    logits_out: &GpuTensor,
    vocab: usize,
    hidden: usize,
    topk: usize,
) -> Result<usize, String> {
    let kk = topk.min(vocab).max(1);
    let scores = coarse_score(gpu, coarse, x, vocab, hidden)?;
    let (idxbuf, count) = gpu_topk(gpu, &scores, vocab, kk)?;
    let _ = gpu.free_tensor(scores);
    gpu.fill_f32(logits_out, f32::NEG_INFINITY)
        .map_err(|e| format!("lmhead mask: {e:?}"))?;
    let r = gpu
        .gemv_q8_0_gather_f32(lmhead_q8, &idxbuf, x, logits_out, count, hidden)
        .map_err(|e| format!("lmhead fine gather: {e:?}"));
    let _ = gpu.free_tensor(idxbuf);
    r.map(|()| count.saturating_sub(TOPK_SLACK))
}

/// [`lmhead_twostage_serve_q8`] for `n` rows: `x` is `[n][hidden]`,
/// `logits_out` `[n][vocab]`. One coarse read for all rows (2-bit tier), then
/// each row's own shortlist rescored exactly from the Q8_0 head. Argmax
/// consumers only: every row's tail outside its shortlist is `-inf`.
#[allow(clippy::too_many_arguments)]
pub fn lmhead_twostage_serve_q8_rows(
    gpu: &mut Gpu,
    lmhead_q8: &GpuTensor,
    coarse: &LmheadCoarse,
    x: &GpuTensor,
    logits_out: &GpuTensor,
    vocab: usize,
    hidden: usize,
    topk: usize,
    n: usize,
) -> Result<(), String> {
    if coarse.bits != 2 || n == 1 {
        for r in 0..n {
            lmhead_twostage_serve_q8(
                gpu,
                lmhead_q8,
                coarse,
                &x.sub_offset(r * hidden, hidden),
                &logits_out.sub_offset(r * vocab, vocab),
                vocab,
                hidden,
                topk,
            )?;
        }
        return Ok(());
    }
    let kk = topk.min(vocab).max(1);
    // The rows' logits buffer doubles as the coarse scores: each row's top-K is
    // taken from its scores before that row is masked and rescored.
    let xr = rotated_rows(gpu, coarse, x, n)?;
    let r = gpu
        .gemv_q2l_f32_rows(
            &coarse.q4,
            &coarse.scales,
            xr.as_ref().unwrap_or(x),
            logits_out,
            vocab,
            coarse.kdim,
            n,
        )
        .map_err(|e| format!("lmhead coarse rows: {e:?}"));
    if let Some(t) = xr {
        let _ = gpu.free_tensor(t);
    }
    r?;
    for r in 0..n {
        let lr = logits_out.sub_offset(r * vocab, vocab);
        let (idxbuf, count) = gpu_topk(gpu, &lr, vocab, kk)?;
        gpu.fill_f32(&lr, f32::NEG_INFINITY)
            .map_err(|e| format!("lmhead mask: {e:?}"))?;
        let res = gpu
            .gemv_q8_0_gather_f32(
                lmhead_q8,
                &idxbuf,
                &x.sub_offset(r * hidden, hidden),
                &lr,
                count,
                hidden,
            )
            .map_err(|e| format!("lmhead fine gather: {e:?}"));
        let _ = gpu.free_tensor(idxbuf);
        res?;
    }
    Ok(())
}
