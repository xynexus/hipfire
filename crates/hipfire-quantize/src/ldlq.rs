// SPDX-License-Identifier: Apache-2.0
// hipfire — QTIP-LDLQ (Phase C1e): output-aware (Hessian) trellis quantization.
//
// Clean-room: the LDLQ algorithm is implemented here; `faer` is only the
// SIMD/parallel Cholesky backend. MSE-optimal QTIP-2 failed PPL (125.6 vs MQ4
// 14.0) because reconstruction-optimal ≠ output-optimal; LDLQ minimizes the
// activation-weighted output error ‖(W−Ŵ)·√H‖ via OBS error feedback.

use std::sync::atomic::{AtomicUsize, Ordering};

use faer::prelude::Solve;
use faer::{Mat, Side};

/// Lower factor `L` with `L·Lᵀ = (H + λI)⁻¹` (H row-major `k×k`, SPD).
///
/// The GPTQ/OBS upper factor `U` (`UᵀU = (H+λI)⁻¹`, used as: divisor
/// `U[step,step]`, propagation weight `U[step,next]`) is exactly `Uᵀ = L`, so
/// `U[step,step] = L[step,step]` and `U[step,next>step] = L[next,step]`. We
/// return `L` and index it transposed in the OBS loop — avoids a second
/// transpose pass. `None` on non-SPD breakdown.
pub fn inv_cholesky_lower(h_rowmajor: &[f32], k: usize, damp: f64) -> Option<Mat<f64>> {
    assert_eq!(h_rowmajor.len(), k * k);
    let hd = Mat::<f64>::from_fn(k, k, |i, j| {
        h_rowmajor[i * k + j] as f64 + if i == j { damp } else { 0.0 }
    });
    let chol = hd.llt(Side::Lower).ok()?;
    let hinv = chol.solve(Mat::<f64>::identity(k, k)); // H⁻¹ via Cholesky solve
    let chol2 = hinv.llt(Side::Lower).ok()?;
    Some(chol2.L().to_owned())
}

/// Per-256-block FWHT similarity transform of the Hessian, in place:
/// `H ← R H Rᵀ` where `R` is the engine's per-256 signed FWHT
/// (`crate::cpu_fwht_256`). Row-pass then column-pass (same R both sides),
/// putting H in the same incoherent domain as the FWHT-rotated weights so the
/// OBS feedback is consistent.
/// Rotate a [k, k] Hessian into the FWHT frame the trellis sees. Exposed so the
/// GPU-resident conditioning path can build L without duplicating this.
pub fn rotate_hessian(h: &mut [f64], k: usize, signs1: &[f32], signs2: &[f32]) {
    use rayon::prelude::*;
    // Rows are independent, so this pass parallelizes directly.
    let rows_pass = |h: &mut [f64]| {
        let nb = k / 256;
        h.par_chunks_mut(k).for_each(|row| {
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = row[b * 256 + c] as f32;
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    row[b * 256 + c] = buf[c] as f64;
                }
            }
        });
    };
    // The column pass is the row pass on the transpose. Transposing twice costs
    // two O(k²) copies but buys the same parallelism, whereas striding down
    // columns of a `&mut [f64]` cannot be split by rayon without unsafe.
    //
    // Measured at 23% of greedy conditioning's wall-time (119.0s of 514s) while
    // fully SERIAL — the single cheapest speedup left in this path.
    let transpose = |src: &[f64], dst: &mut [f64]| {
        dst.par_chunks_mut(k).enumerate().for_each(|(i, drow)| {
            for (j, v) in drow.iter_mut().enumerate() {
                *v = src[j * k + i];
            }
        });
    };
    rows_pass(h);
    let mut t = vec![0.0f64; k * k];
    transpose(h, &mut t);
    rows_pass(&mut t);
    transpose(&t, h);
}

// ── Damping telemetry ────────────────────────────────────────────────────
//
// The Cholesky ladder below retries with lambda x{1,10,100,1000,10000} and, until
// 2026-09-04, `continue`d on failure with nothing recorded. That made two very
// different outcomes indistinguishable: a tensor factorized at the requested
// damping, and one that only factorized at 10000x, where lambda swamps the
// Hessian, H+lambda I is effectively lambda I, and the OBS solution collapses
// toward plain RTN -- while the AWQ scales were still rebased against it.
//
// So "LDLQ success" counted a tensor LDLQ may not have helped, and nothing said
// which. It matters most where the Hessian is least well conditioned: bf16
// on-disk storage forces damping to ~13% of the mean diagonal (measured in
// `88a5b192c`, "Hessian PSD: bf16 STORAGE is the dominant error"), and rank
// deficiency sets the floor, so the largest-K tensors are the exposed ones.

/// Damping rungs, indexed by position in [`DAMP_LADDER`].
pub const DAMP_LADDER: [f64; 5] = [1.0, 10.0, 100.0, 1000.0, 10000.0];

static DAMP_RUNG_HITS: [AtomicUsize; DAMP_LADDER.len()] =
    [const { AtomicUsize::new(0) }; DAMP_LADDER.len()];
static DAMP_LADDER_EXHAUSTED: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Rung the most recent factorization on THIS thread landed on, so the
    /// caller can attribute it to the tensor it just packed. Set by the ladder,
    /// read immediately after the pack call on the same thread.
    static LAST_DAMP_RUNG: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn record_damp_rung(rung: Option<usize>) {
    match rung {
        Some(i) => {
            DAMP_RUNG_HITS[i].fetch_add(1, Ordering::Relaxed);
        }
        None => {
            DAMP_LADDER_EXHAUSTED.fetch_add(1, Ordering::Relaxed);
        }
    }
    LAST_DAMP_RUNG.with(|c| c.set(rung));
}

/// Rung the last factorization on this thread landed on: `Some(0)` means the
/// requested damping worked, `Some(4)` means it took 10000x, `None` means the
/// ladder was exhausted (or nothing has run yet).
pub fn last_damp_rung() -> Option<usize> {
    LAST_DAMP_RUNG.with(|c| c.get())
}

/// Per-rung factorization counts for the run, plus the number that exhausted the
/// ladder entirely. Reported unconditionally alongside the LDLQ counters.
pub fn damp_rung_histogram() -> ([usize; DAMP_LADDER.len()], usize) {
    let mut out = [0usize; DAMP_LADDER.len()];
    for (slot, hits) in out.iter_mut().zip(DAMP_RUNG_HITS.iter()) {
        *slot = hits.load(Ordering::Relaxed);
    }
    (out, DAMP_LADDER_EXHAUSTED.load(Ordering::Relaxed))
}

/// Lower Cholesky of (H_rot + lambda I)^-1. Exposed alongside rotate_hessian.
/// Same contract as [`inv_cholesky_lower_rotated`], without the identity solve.
///
/// The original computes `(H+λI)⁻¹` as `chol.solve(Mat::identity(k, k))`, which
/// materialises a k×k identity — 512 MB at k=8192, allocated per tensor PER
/// damping retry — and costs ~k³ (k triangular solves). `DenseSolveCore::inverse`
/// is the `potri` equivalent: it forms the inverse from the factor in ~k³/3 and
/// allocates only the result. Total drops from ~1.67·k³ to ~k³.
///
/// The second factorization is NOT redundant and must stay: `L·Lᵀ = (H+λI)⁻¹`
/// needs a LOWER factor of the inverse. `C⁻ᵀ` also satisfies `L·Lᵀ = A⁻¹` but is
/// UPPER triangular, and substituting it silently degrades LDLQ to RTN while
/// every residual check still passes — that cost 57 minutes earlier in this
/// project, so the shape is asserted in the test rather than assumed.
pub fn inv_cholesky_lower_rotated_fast(h: &[f64], k: usize, damp: f64) -> Option<Mat<f64>> {
    use faer::linalg::solvers::DenseSolveCore;
    let base = damp.max(1e-12);
    for (rung, mult) in DAMP_LADDER.iter().enumerate() {
        let lambda = base * mult;
        let hd = Mat::<f64>::from_fn(k, k, |i, j| {
            h[i * k + j] + if i == j { lambda } else { 0.0 }
        });
        let Ok(chol) = hd.llt(Side::Lower) else {
            continue;
        };
        let hinv = chol.inverse();
        let Ok(chol2) = hinv.llt(Side::Lower) else {
            continue;
        };
        record_damp_rung(Some(rung));
        return Some(chol2.L().to_owned());
    }
    record_damp_rung(None);
    None
}

/// REFERENCE implementation, kept as the equivalence oracle for
/// [`inv_cholesky_lower_rotated_fast`], which is what callers use. Retained
/// rather than deleted because a rewrite of this routine has already failed
/// silently once — comparing the two outputs directly is the cheapest check that
/// would have caught it.
pub fn inv_cholesky_lower_rotated(h: &[f64], k: usize, damp: f64) -> Option<Mat<f64>> {
    let base = damp.max(1e-12);
    for mult in [1.0, 10.0, 100.0, 1000.0, 10000.0] {
        let lambda = base * mult;
        let hd = Mat::<f64>::from_fn(k, k, |i, j| {
            h[i * k + j] + if i == j { lambda } else { 0.0 }
        });
        let Ok(chol) = hd.llt(Side::Lower) else {
            continue;
        };
        let hinv = chol.solve(Mat::<f64>::identity(k, k));
        let Ok(chol2) = hinv.llt(Side::Lower) else {
            continue;
        };
        return Some(chol2.L().to_owned());
    }
    None
}

/// QTIP-LDLQ: block-sequential **trellis** quantization with OBS error
/// feedback. Returns the dequantized weights in the ORIGINAL (un-rotated)
/// domain — the effective weight a fused QTIP kernel would produce — as
/// row-major `m×k` f32, for the simulated-quant PPL path. `None` on
/// Cholesky breakdown (caller falls back to plain QTIP).
///
/// FWHT-rotate H + W into the incoherent domain → `L` with `LLᵀ=(H_rot+λI)⁻¹`
/// (so OBS divisor `=L[c,c]`, propagation weight `U[c,f]=L[f,c]`) → for each
/// 256-column block in order: per row, trellis-encode the OBS-adjusted
/// `residual`, record dequant, propagate `(w−ŵ)/L[c,c]` to all later columns.
/// Intra-block coupling handled jointly by the trellis; inter-block by OBS.
#[allow(clippy::too_many_arguments)]
/// 2-bit LDLQ wrapper (preserves the original signature / callers).
pub fn qtip2_ldlq_dequant(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    beam_width: usize,
    damp: f64,
) -> Option<Vec<f32>> {
    qtip_ldlq_dequant_bits(
        weights_f32,
        m,
        k,
        h_rowmajor_f32,
        signs1,
        signs2,
        beam_width,
        damp,
        2,
        &crate::qtip::build_codebook(),
    )
}

/// Bit-parametric QTIP-LDLQ: same block-trellis OBS encode for any bit-rate.
/// The bitshift codebook is indexed by the 12-bit trellis *state* (independent
/// of bits-per-weight), so only the per-step symbol count differs — encode /
/// optimal-scale / decode route to the `_bits` variants.
#[allow(clippy::too_many_arguments)]
pub fn qtip_ldlq_dequant_bits(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    beam_width: usize,
    damp: f64,
    bits: u32,
    cb: &[f32],
) -> Option<Vec<f32>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "qtip_ldlq_dequant_bits requires k % 256 == 0");

    // Rotate the Hessian, then L with L·Lᵀ = (H_rot + λI)⁻¹.
    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    // Rotate the weights into the same domain.
    let nb = k / 256;
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    // Codebook threaded from the caller (1MAD or 3INST) — must match the
    // beam_encode / decode the on-device kernel computes.
    let mut dequant = vec![0.0f64; m * k];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        let errs: Vec<Vec<f64>> = dequant
            .par_chunks_mut(k)
            .enumerate()
            .map(|(row, dr)| {
                let rbase = row * k;
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = residual[rbase + c0 + c] as f32;
                }
                let s0 = crate::qtip::group_scale(&grp);
                let sym = crate::qtip::beam_encode_group_bits(&grp, s0, cb, beam_width, bits);
                let s = crate::qtip::optimal_scale_bits(&grp, &sym, cb, bits);
                let deq = crate::qtip::decode_group_bits(&sym, s, cb, bits);
                let mut err = vec![0.0f64; 256];
                for c in 0..256 {
                    dr[c0 + c] = deq[c] as f64;
                    let ucc = l[(c0 + c, c0 + c)];
                    err[c] = if ucc > 0.0 {
                        (residual[rbase + c0 + c] - deq[c] as f64) / ucc
                    } else {
                        0.0
                    };
                }
                err
            })
            .collect();

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(errs.par_iter())
                .for_each(|(rr, err)| {
                    for c in 0..256 {
                        let ec = err[c];
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)]; // U[col,f] = L[f,col]
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    // Un-rotate (FWHT orthogonal → swap sign args).
    let mut out = vec![0.0f32; m * k];
    out.par_chunks_mut(k).enumerate().for_each(|(row, orow)| {
        let mut buf = [0.0f32; 256];
        for b in 0..nb {
            for c in 0..256 {
                buf[c] = dequant[row * k + b * 256 + c] as f32;
            }
            crate::cpu_fwht_256(&mut buf, signs2, signs1);
            orow[b * 256..b * 256 + 256].copy_from_slice(&buf);
        }
    });
    Some(out)
}

#[cfg(feature = "gpu")]
thread_local! {
    /// Lazily-initialised device for the Cholesky, one per thread that asks.
    /// A thread_local rather than a global because `Gpu` is neither Send nor
    /// Sync; the tensor loop that reaches here is sequential, so one handle is
    /// created and reused for the whole model.
    static CHOL_GPU: std::cell::RefCell<Option<hipfire_rdna::Gpu>> =
        const { std::cell::RefCell::new(None) };
}

/// `inv_cholesky_lower_rotated_fast`, or its GPU sibling when
/// `HIPFIRE_GPU_CHOLESKY=1` is set and a device is available.
///
/// Opt-in rather than default: the device factorizations run in f32, and the
/// agreement with the f64 reference degrades as the Hessian gets worse
/// (3.6e-5 relative at k=256/ridge 1e-1, 4.4e-4 at k=512/ridge 1e-2).
///
/// MEASURED 2026-09-05 on halo (gfx1151, 32 cores), and the answer is: leave it
/// off. Both halves of the question are now settled.
///
/// QUALITY is a non-issue. Qwen3.5-0.8B oq4.25++ built each way and scored
/// against its own 32-chunk bf16 references:
///
///   wikitext   f64 kld 0.044851  ppl 15.604  argmax 88.62%
///              f32 kld 0.044752  ppl 15.618  argmax 88.56%
///   multi      f64 kld 0.036012  ppl 13.480  argmax 90.43%
///              f32 kld 0.035990  ppl 13.483  argmax 90.32%
///
/// KLD moves -0.22%/-0.06% (i.e. slightly BETTER), ppl +0.09%/+0.02%, argmax
/// within 0.11 points. The signs disagree across metrics, which is noise rather
/// than degradation.
///
/// SPEED is why it stays off: the device path is SLOWER on an idle box, and the
/// deficit grows with size.
///
///   0.8B oq4.25++   cpu f64  50s   gpu f32  71s   (1.42x slower)
///   4B   oq4.25++   cpu f64 647s   gpu f32 1063s  (1.64x slower)
///
/// An earlier measurement showed the GPU path 1.26x FASTER, and it was an
/// artifact: it was taken while a 27B quantize held all 32 cores, starving
/// faer. Give the CPU its cores back and faer wins. Any future comparison here
/// must state the machine's load, not just its name.
///
/// The trailing SYRK is not the bottleneck — `chol_syrk_trailing_tiled` made
/// that kernel 2.2x faster at k=8192/12288 and the end-to-end numbers above
/// already include it. What costs is the per-block structure: gather, download
/// the panel, factor it on the host in f64, upload, scatter, synchronise, once
/// per 128 columns. Making this win needs the round-trips removed (panel
/// factorization on device, or several panels in flight), not a faster SYRK.
/// Last factorization, keyed by an exact hash of its input: a layer-pooled
/// Hessian is shared by every routed expert of the layer (512 on Flash-Next), so
/// without this the same K=2560 factorization ran once per expert.
type CholCacheEntry = (u64, usize, u64, Option<(Mat<f64>, Option<usize>)>);
static CHOL_CACHE: std::sync::Mutex<Option<CholCacheEntry>> = std::sync::Mutex::new(None);

fn inv_cholesky_dispatch(h: &[f64], k: usize, damp: f64) -> Option<Mat<f64>> {
    let key = h.iter().fold(0xcbf2_9ce4_8422_2325u64, |a, v| {
        (a ^ v.to_bits()).wrapping_mul(0x100_0000_01b3)
    });
    if let Some((hk, kk, dk, hit)) = CHOL_CACHE.lock().unwrap().as_ref() {
        if (*hk, *kk, *dk) == (key, k, damp.to_bits()) {
            return hit.as_ref().map(|(l, rung)| {
                record_damp_rung(*rung);
                l.clone()
            });
        }
    }
    let l = inv_cholesky_factor(h, k, damp);
    let cached = l.as_ref().map(|l| (l.clone(), last_damp_rung()));
    *CHOL_CACHE.lock().unwrap() = Some((key, k, damp.to_bits(), cached));
    l
}

fn inv_cholesky_factor(h: &[f64], k: usize, damp: f64) -> Option<Mat<f64>> {
    #[cfg(feature = "gpu")]
    {
        if hipfire_env::GPU_CHOLESKY.flag() {
            let out = CHOL_GPU.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = hipfire_rdna::Gpu::init().ok();
                }
                slot.as_mut()
                    .and_then(|g| inv_cholesky_lower_rotated_gpu(g, h, k, damp))
            });
            if out.is_some() {
                return out;
            }
            // Device missing or the factorization broke down — fall through to
            // the CPU path rather than failing the quantize.
        }
    }
    inv_cholesky_lower_rotated_fast(h, k, damp)
}

/// Opus W4A4 (oq4) LDLQ: Hessian error-feedback **symmetric int4** weight quant,
/// emitting the SAME packed `[f16 scale][128 signed nibbles]` per-256-group layout
/// as `codecs::quantize_oq4g256` (130 B/group, row-major), but with the GPTQ/OBS
/// error feedback the plain RTN codec lacks.
///
/// Same machinery as `qtip_ldlq_dequant_bits`: FWHT-rotate H + W into the
/// incoherent domain (oq4 stores PRE-rotated weights, so the packed output stays
/// in the rotated domain — no un-rotate), `L` with `LLᵀ=(H_rot+λI)⁻¹`, then for
/// each 256-column block in order, per row: clip-search scale + round the
/// OBS-adjusted residual to signed int4, pack, and propagate `(w−ŵ)/L[c,c]` to
/// all later columns. The inner per-group quant is oq4's symmetric round (the only
/// substitution vs the QTIP trellis encode). `None` on Cholesky breakdown →
/// caller falls back to plain `quantize_oq4g256`.
pub fn oq4_ldlq_pack(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "oq4_ldlq_pack requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    let nb = k / 256;
    // FWHT-rotate weights into the same domain (this is the residual we feed).
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    const BLOCK_BYTES: usize = 130; // 2 (f16 scale) + 128 nibbles
    let mut out = vec![0u8; m * nb * BLOCK_BYTES];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        // Per row: clip-search scale, round to int4, pack, compute OBS error.
        let results: Vec<(Vec<f64>, [u8; BLOCK_BYTES])> = residual
            .par_chunks(k)
            .map(|rr_row| {
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = rr_row[c0 + c] as f32;
                }
                let scale = crate::codecs::symmetric_clipsearch(&grp, 7.0);
                let inv = 1.0 / scale;
                let mut block = [0u8; BLOCK_BYTES];
                let s16 = crate::f32_to_f16(scale);
                block[0] = (s16 & 0xFF) as u8;
                block[1] = (s16 >> 8) as u8;
                let mut err = vec![0.0f64; 256];
                for i in 0..128 {
                    let qlo = (grp[2 * i] * inv).round().clamp(-7.0, 7.0);
                    let qhi = (grp[2 * i + 1] * inv).round().clamp(-7.0, 7.0);
                    block[2 + i] = ((qlo as i8 as u8) & 0xf) | (((qhi as i8 as u8) & 0xf) << 4);
                    let (clo, chi) = (c0 + 2 * i, c0 + 2 * i + 1);
                    let ulo = l[(clo, clo)];
                    let uhi = l[(chi, chi)];
                    err[2 * i] = if ulo > 0.0 {
                        (grp[2 * i] as f64 - (qlo * scale) as f64) / ulo
                    } else {
                        0.0
                    };
                    err[2 * i + 1] = if uhi > 0.0 {
                        (grp[2 * i + 1] as f64 - (qhi * scale) as f64) / uhi
                    } else {
                        0.0
                    };
                }
                (err, block)
            })
            .collect();

        for (row, (_, block)) in results.iter().enumerate() {
            let off = (row * nb + blk) * BLOCK_BYTES;
            out[off..off + BLOCK_BYTES].copy_from_slice(block);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(results.par_iter())
                .for_each(|(rr, (err, _))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)];
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    Some(out)
}

/// Opus W3A4 (oq3) LDLQ: Hessian error-feedback **symmetric int3** weight quant,
/// emitting the SAME bit-plane `[f16 scale][8×(3 u32)]` per-256-group layout as
/// `codecs::quantize_oq3g256` (98 B/group = 3.0625 b/w), but with GPTQ/OBS error
/// feedback the plain RTN codec lacks. At 3 bits the quant grid is coarse (±3), so
/// error feedback matters MORE than at int4 — this is the calibrated `oq3++` packer.
///
/// Same machinery as [`oq4_ldlq_pack`]: FWHT-rotate H + W into the incoherent domain
/// (oq3 stores PRE-rotated weights, so the packed output stays rotated — no
/// un-rotate), `L` with `LLᵀ=(H_rot+λI)⁻¹`, then for each 256-column block in order,
/// per row: clip-search scale + round the OBS-adjusted residual to signed int3
/// `[-3,3]`, bit-plane pack, and propagate `(w−ŵ)/L[c,c]` to all later columns. Only
/// the inner quant range + packing differ from `oq4_ldlq_pack`. `None` on Cholesky
/// breakdown → caller falls back to plain `quantize_oq3g256`.
pub fn oq3_ldlq_pack(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "oq3_ldlq_pack requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    let nb = k / 256;
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    const BLOCK_BYTES: usize = 98; // 2 (f16 scale) + 8×3 u32 bit-planes
    let mut out = vec![0u8; m * nb * BLOCK_BYTES];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        let results: Vec<(Vec<f64>, [u8; BLOCK_BYTES])> = residual
            .par_chunks(k)
            .map(|rr_row| {
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = rr_row[c0 + c] as f32;
                }
                let scale = crate::codecs::symmetric_clipsearch(&grp, 3.0);
                let inv = 1.0 / scale;
                let mut block = [0u8; BLOCK_BYTES];
                let s16 = crate::f32_to_f16(scale);
                block[0] = (s16 & 0xFF) as u8;
                block[1] = (s16 >> 8) as u8;
                let mut err = vec![0.0f64; 256];
                for s in 0..8 {
                    let (mut p0, mut p1, mut p2) = (0u32, 0u32, 0u32);
                    for i in 0..32 {
                        let idx = s * 32 + i;
                        let q = (grp[idx] * inv).round().clamp(-3.0, 3.0);
                        let u = (q as i8 as u8) & 7; // 3-bit two's-complement
                        p0 |= ((u & 1) as u32) << i;
                        p1 |= (((u >> 1) & 1) as u32) << i;
                        p2 |= (((u >> 2) & 1) as u32) << i;
                        let col = c0 + idx;
                        let ucc = l[(col, col)];
                        err[idx] = if ucc > 0.0 {
                            (grp[idx] as f64 - (q * scale) as f64) / ucc
                        } else {
                            0.0
                        };
                    }
                    let bo = 2 + s * 12;
                    block[bo..bo + 4].copy_from_slice(&p0.to_le_bytes());
                    block[bo + 4..bo + 8].copy_from_slice(&p1.to_le_bytes());
                    block[bo + 8..bo + 12].copy_from_slice(&p2.to_le_bytes());
                }
                (err, block)
            })
            .collect();

        for (row, (_, block)) in results.iter().enumerate() {
            let off = (row * nb + blk) * BLOCK_BYTES;
            out[off..off + BLOCK_BYTES].copy_from_slice(block);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(results.par_iter())
                .for_each(|(rr, (err, _))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)];
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    Some(out)
}

/// Opus W2 (oq2) LDLQ: Hessian error-feedback symmetric int2 weight quant,
/// emitting the same `[f16 scale][64 B 2-bit×256]` per-256-group layout as
/// `codecs::quantize_oq2g256`. This is the calibrated `oq2++` packer. The
/// error-feedback machinery is identical to [`oq3_ldlq_pack`]; only the grid
/// (±1, 3 levels) and packing (4 weights/byte) differ. At 2 bits the grid is
/// extremely coarse, so OBS error feedback matters most here — though 2-bit
/// stays quality-marginal (see project_lowbit_quant_findings). Served via the
/// Oq8 upcast loader (`expand_oq2_to_oq8`).
pub fn oq2_ldlq_pack(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "oq2_ldlq_pack requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    let nb = k / 256;
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    const BLOCK_BYTES: usize = 66; // 2 (f16 scale) + 64 (2-bit×256)
    let mut out = vec![0u8; m * nb * BLOCK_BYTES];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        let results: Vec<(Vec<f64>, [u8; BLOCK_BYTES])> = residual
            .par_chunks(k)
            .map(|rr_row| {
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = rr_row[c0 + c] as f32;
                }
                let scale = crate::codecs::symmetric_clipsearch(&grp, 1.0);
                let inv = 1.0 / scale;
                let mut block = [0u8; BLOCK_BYTES];
                let s16 = crate::f32_to_f16(scale);
                block[0] = (s16 & 0xFF) as u8;
                block[1] = (s16 >> 8) as u8;
                let mut err = vec![0.0f64; 256];
                for byte_i in 0..64 {
                    let mut packed = 0u8;
                    for j in 0..4 {
                        let idx = byte_i * 4 + j;
                        let q = (grp[idx] * inv).round().clamp(-1.0, 1.0);
                        packed |= ((q as i8 as u8) & 3) << (2 * j);
                        let col = c0 + idx;
                        let ucc = l[(col, col)];
                        err[idx] = if ucc > 0.0 {
                            (grp[idx] as f64 - (q * scale) as f64) / ucc
                        } else {
                            0.0
                        };
                    }
                    block[2 + byte_i] = packed;
                }
                (err, block)
            })
            .collect();

        for (row, (_, block)) in results.iter().enumerate() {
            let off = (row * nb + blk) * BLOCK_BYTES;
            out[off..off + BLOCK_BYTES].copy_from_slice(block);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(results.par_iter())
                .for_each(|(rr, (err, _))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)];
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    Some(out)
}

/// Opus W8A8 (oq8) LDLQ: Hessian error-feedback symmetric int8 weight quant,
/// emitting the same `[f16 scale][256 signed int8]` per-256-group layout as
/// `codecs::quantize_oq8g256`. This is the calibrated `op8+` packer: FWHT-rotate
/// H and W into the stored OQ8 domain, round the OBS-adjusted residual to int8,
/// and propagate the remaining error to later groups.
pub fn oq8_ldlq_pack(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "oq8_ldlq_pack requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    let nb = k / 256;
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    const BLOCK_BYTES: usize = 258; // 2 (f16 scale) + 256 int8
    let mut out = vec![0u8; m * nb * BLOCK_BYTES];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        let results: Vec<(Vec<f64>, [u8; BLOCK_BYTES])> = residual
            .par_chunks(k)
            .map(|rr_row| {
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = rr_row[c0 + c] as f32;
                }
                let scale = crate::codecs::symmetric_clipsearch(&grp, 127.0);
                let inv = 1.0 / scale;
                let mut block = [0u8; BLOCK_BYTES];
                let s16 = crate::f32_to_f16(scale);
                block[0] = (s16 & 0xFF) as u8;
                block[1] = (s16 >> 8) as u8;
                let mut err = vec![0.0f64; 256];
                for i in 0..256 {
                    let q = (grp[i] * inv).round().clamp(-127.0, 127.0);
                    block[2 + i] = q as i8 as u8;
                    let u = l[(c0 + i, c0 + i)];
                    err[i] = if u > 0.0 {
                        (grp[i] as f64 - (q * scale) as f64) / u
                    } else {
                        0.0
                    };
                }
                (err, block)
            })
            .collect();

        for (row, (_, block)) in results.iter().enumerate() {
            let off = (row * nb + blk) * BLOCK_BYTES;
            out[off..off + BLOCK_BYTES].copy_from_slice(block);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(results.par_iter())
                .for_each(|(rr, (err, _))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)];
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    Some(out)
}

/// LDLQ (GPTQ/OBS error-feedback) packer for the magnitude-tiered OQ+ (Opus
/// Plus) format: bulk int4 + top-`w8_frac` weights per group at int8, emitting the
/// **Oq8 on-disk layout** (`[f16 scale][256 signed int8]`, 258 B/group) so it
/// loads via the existing qt=35 path and the single iu8 W8A8 kernel.
///
/// Same machinery as [`oq4_ldlq_pack`] — FWHT-rotate H + W into the incoherent
/// domain, `L` with `LLᵀ=(H_rot+λI)⁻¹`, then per 256-block (in order) per row:
/// clip-search an INT4-tuned scale, pick the top-`w8_frac` positions by
/// int8-upgrade gain, round those to int8 `[-127,127]` and the bulk to int4
/// `[-7,7]` (same scale), and propagate `(w−ŵ)/L[c,c]` to later blocks. The win
/// vs plain tiering: the int8 outlier positions have ~zero residual, so the OBS
/// feedback spends its budget compensating only the int4 bulk.
#[allow(clippy::too_many_arguments)]
pub fn oqplus_tiered_ldlq_pack(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
    w8_frac: f32,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "oqplus_tiered_ldlq_pack requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    let nb = k / 256;
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    const BLOCK_BYTES: usize = 258; // 2 (f16 scale) + 256 int8
    let n_out = ((w8_frac as f64 * 256.0).round() as usize).clamp(1, 256);
    let mut out = vec![0u8; m * nb * BLOCK_BYTES];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        let results: Vec<(Vec<f64>, [u8; BLOCK_BYTES])> = residual
            .par_chunks(k)
            .map(|rr_row| {
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = rr_row[c0 + c] as f32;
                }
                // Joint (scale, outlier set): outliers are the top n_out by
                // int8-upgrade gain (int4_err² − int8_err²), chosen against the
                // scale they will actually be encoded at.
                let (scale, idx) = crate::codecs::mixed_clipsearch(&grp, n_out);
                let inv = 1.0 / scale;
                let mut is_w8 = [false; 256];
                for &i in &idx[..n_out] {
                    is_w8[i] = true;
                }
                let mut block = [0u8; BLOCK_BYTES];
                let s16 = crate::f32_to_f16(scale);
                block[0] = (s16 & 0xFF) as u8;
                block[1] = (s16 >> 8) as u8;
                let mut err = vec![0.0f64; 256];
                for i in 0..256 {
                    let lim = if is_w8[i] { 127.0 } else { 7.0 };
                    let q = (grp[i] * inv).round().clamp(-lim, lim);
                    block[2 + i] = q as i8 as u8;
                    let u = l[(c0 + i, c0 + i)];
                    err[i] = if u > 0.0 {
                        (grp[i] as f64 - (q * scale) as f64) / u
                    } else {
                        0.0
                    };
                }
                (err, block)
            })
            .collect();

        for (row, (_, block)) in results.iter().enumerate() {
            let off = (row * nb + blk) * BLOCK_BYTES;
            out[off..off + BLOCK_BYTES].copy_from_slice(block);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(results.par_iter())
                .for_each(|(rr, (err, _))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)];
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    Some(out)
}

/// COMPACT (~4 b/w) variant of [`oqplus_tiered_ldlq_pack`]: identical GPTQ/OBS
/// error-feedback and tiered quantization, but emits the compact per-256-group
/// layout `[f16 scale][128 int4 nibbles][N_out × (u8 idx, i8 val)]` (matching
/// `codecs::quantize_oqplus_compact`) instead of the int8 Oq8 layout. The OBS
/// residual uses the actual tiered value (int8 for outliers → ~0 error → little
/// propagation; int4 for the bulk), so the feedback compensates the bulk exactly
/// as in the int8 packer — same dequantized values, ~half the bytes.
#[allow(clippy::too_many_arguments)]
pub fn oqplus_compact_ldlq_pack(
    weights_f32: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
    w8_frac: f32,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    assert_eq!(weights_f32.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "oqplus_compact_ldlq_pack requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);
    let l = inv_cholesky_dispatch(&h, k, damp)?;

    let nb = k / 256;
    let mut residual = vec![0.0f64; m * k];
    residual
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, rr)| {
            let base = row * k;
            let mut buf = [0.0f32; 256];
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = weights_f32[base + b * 256 + c];
                }
                crate::cpu_fwht_256(&mut buf, signs1, signs2);
                for c in 0..256 {
                    rr[b * 256 + c] = buf[c] as f64;
                }
            }
        });

    let n_out = ((w8_frac as f64 * 256.0).round() as usize).clamp(1, 255);
    let block_bytes = 130 + 2 * n_out; // [f16][128 nibbles][n_out×(u8 idx, i8 val)]
    let mut out = vec![0u8; m * nb * block_bytes];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        let results: Vec<(Vec<f64>, Vec<u8>)> = residual
            .par_chunks(k)
            .map(|rr_row| {
                let mut grp = [0.0f32; 256];
                for (c, g) in grp.iter_mut().enumerate() {
                    *g = rr_row[c0 + c] as f32;
                }
                // Joint (scale, outlier set) — same selector as the non-LDLQ
                // compact packer, so the two agree on everything but the OBS
                // error feedback.
                let (scale, idx) = crate::codecs::mixed_clipsearch(&grp, n_out);
                let inv = 1.0 / scale;
                let mut is_w8 = [false; 256];
                for &i in &idx[..n_out] {
                    is_w8[i] = true;
                }
                let mut block = vec![0u8; block_bytes];
                let s16 = crate::f32_to_f16(scale);
                block[0] = (s16 & 0xFF) as u8;
                block[1] = (s16 >> 8) as u8;
                let mut err = vec![0.0f64; 256];
                // Quantize each position to its tier; nibbles store the int4 clamp
                // (outlier slots overridden by the sparse table on load), err uses
                // the ACTUAL tiered value.
                for i in 0..128 {
                    let q4lo = (grp[2 * i] * inv).round().clamp(-7.0, 7.0) as i8;
                    let q4hi = (grp[2 * i + 1] * inv).round().clamp(-7.0, 7.0) as i8;
                    block[2 + i] = ((q4lo as u8) & 0xf) | (((q4hi as u8) & 0xf) << 4);
                }
                for i in 0..256 {
                    let lim = if is_w8[i] { 127.0 } else { 7.0 };
                    let q = (grp[i] * inv).round().clamp(-lim, lim);
                    let u = l[(c0 + i, c0 + i)];
                    err[i] = if u > 0.0 {
                        (grp[i] as f64 - (q * scale) as f64) / u
                    } else {
                        0.0
                    };
                }
                let tbl = 130;
                for (s, &pos) in idx[..n_out].iter().enumerate() {
                    let q8 = (grp[pos] * inv).round().clamp(-127.0, 127.0) as i8;
                    block[tbl + 2 * s] = pos as u8;
                    block[tbl + 2 * s + 1] = q8 as u8;
                }
                (err, block)
            })
            .collect();

        for (row, (_, block)) in results.iter().enumerate() {
            let off = (row * nb + blk) * block_bytes;
            out[off..off + block_bytes].copy_from_slice(block);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(results.par_iter())
                .for_each(|(rr, (err, _))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let usf = l[(f, col)];
                            if usf != 0.0 {
                                rr[f] -= ec * usf;
                            }
                        }
                    }
                });
        }
    }

    Some(out)
}

#[cfg(test)]
mod chol_tests {
    use super::*;

    /// Build an ill-conditioned SPD matrix: a rank-deficient Gram plus a small
    /// ridge, which is what a real Hessian looks like here and what makes the
    /// damping-retry loop matter.
    fn ill_conditioned(k: usize, ridge: f64) -> Vec<f64> {
        let r = k / 4; // rank-deficient by construction
        let mut a = vec![0.0f64; k * r];
        for i in 0..k {
            for j in 0..r {
                a[i * r + j] = ((i * 7 + j * 13) % 23) as f64 / 23.0 - 0.5;
            }
        }
        let mut h = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut acc = 0.0;
                for t in 0..r {
                    acc += a[i * r + t] * a[j * r + t];
                }
                h[i * k + j] = acc + if i == j { ridge } else { 0.0 };
            }
        }
        h
    }

    /// The identity-free variant must reproduce the original EXACTLY in shape and
    /// to tight tolerance in value. Comparing the outputs directly is both
    /// cheaper and stronger than comparing downstream KLD: a subtly wrong L could
    /// move KLD by less than run-to-run noise and pass, whereas any deviation
    /// shows up here.
    #[test]
    fn identity_free_inverse_cholesky_matches_the_original() {
        for (k, ridge, damp) in [(256usize, 1e-3, 1e-2), (256, 1e-8, 1e-6)] {
            let h = ill_conditioned(k, ridge);
            let a = inv_cholesky_lower_rotated(&h, k, damp).expect("original");
            let b = inv_cholesky_lower_rotated_fast(&h, k, damp).expect("fast");

            // Shape first: LOWER triangular. C^-T also satisfies L·Lᵀ = A⁻¹ but is
            // UPPER, and swapping it in degrades LDLQ to RTN with every residual
            // check still passing.
            let mut upper = 0.0f64;
            for i in 0..k {
                for j in (i + 1)..k {
                    upper = upper.max(b[(i, j)].abs());
                }
            }
            assert_eq!(upper, 0.0, "fast variant is not lower-triangular (k={k})");

            let scale = (0..k).map(|i| a[(i, i)].abs()).fold(0.0f64, f64::max);
            let mut worst = 0.0f64;
            for i in 0..k {
                for j in 0..=i {
                    worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
                }
            }
            assert!(
                worst / scale < 1e-9,
                "fast variant differs by {worst} (rel {:.3e}, k={k}, ridge={ridge})",
                worst / scale
            );
        }
    }

    /// Not a correctness test — a throughput probe. The greedy pipeline spends
    /// ~400s of ~600s in this routine. MEASURED: faer already uses all 32 rayon
    /// threads by default (Par::rayon(0) resolves to current_num_threads) and
    /// setting it explicitly changes nothing, so the low rate is NOT a
    /// misconfiguration — Cholesky just scales badly at these sizes, because the
    /// panel factorization serialises. That is the argument for moving the
    /// trailing SYRK to the GPU rather than tuning the CPU path.
    #[test]
    fn cholesky_throughput_probe() {
        let k = 2048usize;
        let h = ill_conditioned(k, 1e-3);
        println!(
            "  rayon threads={}  faer par={:?}",
            rayon::current_num_threads(),
            faer::get_global_parallelism()
        );
        let t = std::time::Instant::now();
        let l = inv_cholesky_lower_rotated_fast(&h, k, 1e-2).expect("factorization");
        let secs = t.elapsed().as_secs_f64();

        // two Cholesky factorizations + one inverse, each ~k^3/3
        let flops = 3.0 * (k as f64).powi(3) / 3.0;
        println!(
            "  k={k}  {:.3}s  {:.1} GFLOP/s  (one AVX-512 core is ~20-50)",
            secs,
            flops / secs / 1e9
        );
        assert_eq!(l.nrows(), k);
    }

    /// The GPU right-looking factorization must reproduce faer's `llt` on the
    /// same matrix. Tolerance is f32-scale, not f64: the trailing update runs in
    /// f32 by design, so exact agreement is not the claim — agreement to within
    /// single precision is, and that is what decides whether this is usable.
    /// The tiled trailing update must agree with the scalar one it replaces,
    /// and be faster. Same f32 arithmetic, so the only expected difference is
    /// reassociation over the BK chunks — bounded by a few ULP times jb, not by
    /// a precision change. A tolerance that passes a garbage kernel would make
    /// this test worthless, so it is tight.
    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_tiled_syrk_matches_scalar_and_is_faster() {
        let Ok(mut gpu) = hipfire_rdna::Gpu::init() else {
            eprintln!("no GPU; skipping");
            return;
        };
        syrk_compare_at(&mut gpu, 512);
    }

    /// The same comparison at sizes that actually rank the tiles: 4096 is a 9B
    /// hidden dim, 12288 a 27B `down_proj`. Separate and `#[ignore]`d because
    /// each size allocates k*k f32 on the device (604 MB at 12288) and the run
    /// is minutes, which does not belong in a routine `cargo test`.
    ///
    ///   cargo test -p hipfire-quantize --features gpu syrk_tile_sweep -- --ignored --nocapture
    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "allocates up to 604 MB of VRAM per size; run deliberately"]
    fn gpu_tiled_syrk_tile_sweep() {
        let Ok(mut gpu) = hipfire_rdna::Gpu::init() else {
            eprintln!("no GPU; skipping");
            return;
        };
        for k in [4096usize, 8192, 12288] {
            eprintln!("k={k}");
            syrk_compare_at(&mut gpu, k);
        }
    }

    /// Run all three trailing-update kernels over the same input, report timings,
    /// and assert both tiled variants match the scalar one.
    ///
    /// At k=512 the trailing region is only 384 wide, so the 64-tile launches
    /// ~18 working blocks and is occupancy-starved — fine for CORRECTNESS,
    /// useless for ranking speed. Use the sweep above for that.
    #[cfg(feature = "gpu")]
    fn syrk_compare_at(gpu: &mut hipfire_rdna::Gpu, k: usize) {
        let (j0, jb) = (0usize, 128usize);
        // Deterministic, well-scaled, and NOT symmetric-trivial: a constant
        // matrix would hide an indexing bug that swaps i and j.
        let mut host = vec![0.0f32; k * k];
        for r in 0..k {
            for c in 0..k {
                host[r * k + c] = (((r * 7 + c * 13) % 97) as f32 - 48.0) / 64.0;
            }
        }
        let mut run = |gpu: &mut hipfire_rdna::Gpu, which: u8| -> Vec<f32> {
            let d = gpu.upload_owned_f32(&host, &[k, k]).expect("upload");
            let t = std::time::Instant::now();
            for _ in 0..8 {
                match which {
                    0 => gpu.chol_syrk_trailing(&d, k, j0, jb).expect("scalar"),
                    1 => gpu.chol_syrk_trailing_tiled(&d, k, j0, jb).expect("t64"),
                    _ => gpu
                        .chol_syrk_trailing_tiled128(&d, k, j0, jb)
                        .expect("t128"),
                }
            }
            gpu.device_synchronize().expect("sync");
            let ms = t.elapsed().as_secs_f64() * 1000.0 / 8.0;
            let lbl = match which {
                0 => "scalar   ",
                1 => "tiled 64 ",
                _ => "tiled 128",
            };
            eprintln!("  {lbl} {ms:.3} ms/call");
            let out = gpu.download_f32(&d).expect("download");
            gpu.reclaim_pending();
            out
        };
        let scalar = run(gpu, 0);
        let tiled = run(gpu, 1);
        let tiled128 = run(gpu, 2);

        let mut worst = 0.0f32;
        for r in (j0 + jb)..k {
            // Lower triangle only: the kernels leave the upper half alone, and
            // comparing it would pass regardless of what either wrote.
            for c in (j0 + jb)..=r {
                let d = (scalar[r * k + c] - tiled[r * k + c]).abs();
                if d > worst {
                    worst = d;
                }
            }
        }
        let mut worst128 = 0.0f32;
        for r in (j0 + jb)..k {
            for c in (j0 + jb)..=r {
                let d = (scalar[r * k + c] - tiled128[r * k + c]).abs();
                if d > worst128 {
                    worst128 = d;
                }
            }
        }
        eprintln!("  worst |scalar - tiled64| = {worst:.3e}  |scalar - tiled128| = {worst128:.3e}");
        assert!(
            worst < 1e-3,
            "tiled64 SYRK diverged from scalar: {worst:.3e}"
        );
        assert!(
            worst128 < 1e-3,
            "tiled128 SYRK diverged from scalar: {worst128:.3e}"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_right_looking_matches_faer_llt() {
        let Ok(mut gpu) = hipfire_rdna::Gpu::init() else {
            eprintln!("no GPU — skipping");
            return;
        };
        let k = 512usize;
        let h = ill_conditioned(k, 1e-1); // well-conditioned enough for a clean compare
        let hd = Mat::<f64>::from_fn(k, k, |i, j| h[i * k + j]);
        let reference = hd.llt(Side::Lower).expect("faer llt").L().to_owned();

        let got = super::llt_lower_right_looking_gpu(&mut gpu, &h, k).expect("gpu llt");

        let scale = (0..k)
            .map(|i| reference[(i, i)].abs())
            .fold(0.0f64, f64::max);
        let mut worst = 0.0f64;
        for i in 0..k {
            for j in 0..=i {
                worst = worst.max((reference[(i, j)] - got[i * k + j]).abs());
            }
        }
        println!(
            "  gpu-vs-faer worst |dL| = {:.3e} (rel {:.3e})",
            worst,
            worst / scale
        );
        assert!(
            worst / scale < 1e-4,
            "GPU factorization differs by rel {:.3e} — f32 trailing update is not \
             accurate enough for this matrix",
            worst / scale
        );
    }

    /// Is the GPU path actually faster? The draft round-trips the whole k×k per
    /// block, so this is not a foregone conclusion — the transfers may cost more
    /// than the trailing update saves.
    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_right_looking_throughput_vs_faer() {
        let Ok(mut gpu) = hipfire_rdna::Gpu::init() else {
            eprintln!("no GPU — skipping");
            return;
        };
        // Warm up: the gather/scatter/syrk kernels are hiprtc-compiled on first
        // use, and that one-off lands entirely in whichever size runs first.
        let warm = ill_conditioned(256, 1e-1);
        let _ = super::llt_lower_right_looking_gpu(&mut gpu, &warm, 256);
        for k in [1024usize, 2048] {
            let h = ill_conditioned(k, 1e-1);
            let hd = Mat::<f64>::from_fn(k, k, |i, j| h[i * k + j]);
            let t = std::time::Instant::now();
            let _ = hd.llt(Side::Lower).expect("faer");
            let cpu = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let _ = super::llt_lower_right_looking_gpu(&mut gpu, &h, k).expect("gpu");
            let gpu_s = t.elapsed().as_secs_f64();
            let f = (k as f64).powi(3) / 3.0;
            println!(
                "  k={k}  faer {:.3}s ({:.1} GF/s)   gpu {:.3}s ({:.1} GF/s)   speedup {:.2}x",
                cpu,
                f / cpu / 1e9,
                gpu_s,
                f / gpu_s / 1e9,
                cpu / gpu_s
            );
        }
    }

    /// The GPU inverse-Cholesky must agree with the CPU reference. Tolerance is
    /// f32-scale because the two factorizations run in f32 on the device; the
    /// inverse between them stays f64, since compounding device precision through
    /// an inverse is where it would actually bite.
    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_inv_cholesky_matches_the_cpu_reference() {
        let Ok(mut gpu) = hipfire_rdna::Gpu::init() else {
            eprintln!("no GPU — skipping");
            return;
        };
        for (k, ridge, damp) in [(256usize, 1e-1, 1e-2), (512, 1e-2, 1e-3)] {
            let h = ill_conditioned(k, ridge);
            let cpu = inv_cholesky_lower_rotated_fast(&h, k, damp).expect("cpu");
            let got = super::inv_cholesky_lower_rotated_gpu(&mut gpu, &h, k, damp).expect("gpu");

            // Lower-triangular by construction — the whole point of the second
            // factorization. C^-T also satisfies L·Lᵀ = A⁻¹ but is UPPER.
            let mut upper = 0.0f64;
            for i in 0..k {
                for j in (i + 1)..k {
                    upper = upper.max(got[(i, j)].abs());
                }
            }
            assert_eq!(upper, 0.0, "gpu result is not lower-triangular (k={k})");

            let scale = (0..k).map(|i| cpu[(i, i)].abs()).fold(0.0f64, f64::max);
            let mut worst = 0.0f64;
            for i in 0..k {
                for j in 0..=i {
                    worst = worst.max((cpu[(i, j)] - got[(i, j)]).abs());
                }
            }
            println!(
                "  k={k} ridge={ridge}: worst |dL| rel = {:.3e}",
                worst / scale
            );
            assert!(
                worst / scale < 5e-3,
                "gpu inv-cholesky differs by rel {:.3e} (k={k})",
                worst / scale
            );
        }
    }

    /// Both variants must agree that a hopeless matrix is hopeless — the retry
    /// loop is where a rewrite most easily diverges, because it picks a different
    /// lambda on each pass.
    #[test]
    fn both_variants_agree_on_breakdown() {
        let k = 64usize;
        let h = vec![f64::NAN; k * k];
        assert!(inv_cholesky_lower_rotated(&h, k, 1e-6).is_none());
        assert!(inv_cholesky_lower_rotated_fast(&h, k, 1e-6).is_none());
    }
}

#[cfg(test)]
mod rotate_tests {
    use super::*;

    /// The parallel rotate_hessian does the column pass as `transpose ->
    /// row-pass -> transpose`. That is only valid if it reproduces the original
    /// serial row-then-column loops EXACTLY — a silently different rotation
    /// would put H in a frame the trellis does not see, and would surface as a
    /// quality regression rather than an error.
    fn rotate_hessian_serial(h: &mut [f64], k: usize, s1: &[f32], s2: &[f32]) {
        let nb = k / 256;
        let mut buf = [0.0f32; 256];
        for r in 0..k {
            for b in 0..nb {
                for c in 0..256 {
                    buf[c] = h[r * k + b * 256 + c] as f32;
                }
                crate::cpu_fwht_256(&mut buf, s1, s2);
                for c in 0..256 {
                    h[r * k + b * 256 + c] = buf[c] as f64;
                }
            }
        }
        for col in 0..k {
            for b in 0..nb {
                for r in 0..256 {
                    buf[r] = h[(b * 256 + r) * k + col] as f32;
                }
                crate::cpu_fwht_256(&mut buf, s1, s2);
                for r in 0..256 {
                    h[(b * 256 + r) * k + col] = buf[r] as f64;
                }
            }
        }
    }

    #[test]
    fn parallel_rotate_hessian_matches_the_serial_loops() {
        let k = 512usize; // two 256-blocks, so both passes cross a block boundary
        let s1 = crate::gen_fwht_signs(42, 256);
        let s2 = crate::gen_fwht_signs(1042, 256);
        // Symmetric, non-trivial, and not separable across blocks.
        let mut h = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                let v = ((i * 31 + j * 17) % 97) as f64 / 97.0 + if i == j { 3.0 } else { 0.0 };
                h[i * k + j] = v;
                h[j * k + i] = v;
            }
        }
        let mut a = h.clone();
        let mut b = h;
        rotate_hessian(&mut a, k, &s1, &s2);
        rotate_hessian_serial(&mut b, k, &s1, &s2);
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(worst == 0.0, "parallel rotation differs by {worst}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Hessian too indefinite to factorize at the requested lambda must be
    /// REPORTED as escalated, not silently accepted. This is the whole point of
    /// the telemetry: before it, `success` counted such a tensor identically to
    /// one that factorized cleanly, so a run could report full LDLQ coverage
    /// while its tensors had been damped into de-facto RTN.
    ///
    /// The matrix is deliberately INDEFINITE rather than merely rank-deficient:
    /// faer factorizes a PSD matrix at lambda=1e-12 without escalating (checked
    /// -- a rank-1 all-ones matrix lands on rung 0), so a semidefinite fixture
    /// would pass this test without ever exercising the ladder. A small negative
    /// eigenvalue is also the real failure: bf16 Hessian storage measured
    /// min eig -5.7e-3 on an exactly-PSD input (`88a5b192c`).
    ///
    /// Asserts on the DELTA it causes -- the histogram is process-global and
    /// other tests share it.
    #[test]
    fn escalated_damping_is_recorded_not_swallowed() {
        let k = 8;
        let damp = 0.1;

        // Diagonal, one eigenvalue at -0.5: lambda=0.1 (rung 0) leaves it
        // indefinite at -0.4, lambda=1.0 (rung 1) makes it PD at +0.5.
        let mut indefinite = vec![0.0f64; k * k];
        for i in 0..k {
            indefinite[i * k + i] = 1.0;
        }
        indefinite[0] = -0.5;

        let (before, _) = damp_rung_histogram();
        let out = inv_cholesky_lower_rotated_fast(&indefinite, k, damp);
        let (after, _) = damp_rung_histogram();

        assert!(
            out.is_some(),
            "the ladder must recover an indefinite Hessian"
        );
        assert_eq!(
            last_damp_rung(),
            Some(1),
            "lambda had to climb to 10x to make this PD"
        );
        assert_eq!(
            after[1] - before[1],
            1,
            "the rung it landed on must be counted"
        );
        assert_eq!(
            after[0], before[0],
            "rung 0 must not be credited for a factorization it did not achieve"
        );

        // A well-conditioned Hessian at the SAME damping lands on rung 0, which
        // is what makes a non-zero rung meaningful rather than ambient.
        let mut spd = vec![0.0f64; k * k];
        for i in 0..k {
            spd[i * k + i] = 1.0;
        }
        let (b2, _) = damp_rung_histogram();
        assert!(inv_cholesky_lower_rotated_fast(&spd, k, damp).is_some());
        let (a2, _) = damp_rung_histogram();
        assert_eq!(last_damp_rung(), Some(0), "a PD Hessian must not escalate");
        assert_eq!(a2[0] - b2[0], 1);
    }

    // Deterministic LCG for a reproducible SPD matrix.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f64 / (1u64 << 31) as f64) - 1.0
        }
    }

    #[test]
    fn inv_cholesky_reconstructs_inverse() {
        let k = 64;
        let mut rng = Lcg(0xABCD);
        // A = random; H = AᵀA (SPD) + ridge.
        let mut a = vec![0.0f64; k * k];
        for v in a.iter_mut() {
            *v = rng.next();
        }
        let mut h = vec![0.0f32; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut s = 0.0;
                for t in 0..k {
                    s += a[t * k + i] * a[t * k + j];
                }
                h[i * k + j] = s as f32;
            }
        }
        let damp = 1e-3;
        for i in 0..k {
            h[i * k + i] += damp as f32;
        }
        let l = inv_cholesky_lower(&h, k, 0.0).expect("SPD"); // ridge already in h

        // Verify (H)·(L·Lᵀ) ≈ I  ⇔  L·Lᵀ = H⁻¹.
        // Compute M = H · (L·Lᵀ), check ≈ identity.
        let llt = |r: usize, c: usize| -> f64 {
            // (L·Lᵀ)[r,c] = Σ_t L[r,t] L[c,t]
            let mut s = 0.0;
            for t in 0..=r.min(c) {
                s += l[(r, t)] * l[(c, t)];
            }
            s
        };
        let mut max_off = 0.0f64;
        let mut max_diag_err = 0.0f64;
        for i in 0..k {
            for j in 0..k {
                let mut m = 0.0;
                for t in 0..k {
                    m += h[i * k + t] as f64 * llt(t, j);
                }
                if i == j {
                    max_diag_err = max_diag_err.max((m - 1.0).abs());
                } else {
                    max_off = max_off.max(m.abs());
                }
            }
        }
        eprintln!("inv-cholesky: max|diag-1|={max_diag_err:.2e} max|offdiag|={max_off:.2e}");
        assert!(max_diag_err < 1e-4, "diag err {max_diag_err}");
        assert!(max_off < 1e-4, "offdiag err {max_off}");
    }

    /// `targets` must be what the symbols were CHOSEN to represent.
    ///
    /// This is the seam three bugs lived in, all invisible to the encoder's own
    /// unit tests. `BeamLdlq` re-aims every column c>0 inside a block at a
    /// residual that already absorbed columns 0..c, so for the FIRST block —
    /// where no cross-block feedback has happened yet — its targets must differ
    /// from the input weights. Returning the unadjusted weights instead meant
    /// the caller refit the per-group scale against the wrong values and the
    /// block loop pushed an already-compensated error forward a second time.
    ///
    /// `Greedy` is the control: it has no within-block feedback by design, so
    /// its first block must be EXACTLY the input. An implementation that
    /// adjusted both, or neither, fails one half of this.
    #[test]
    fn beamldlq_reports_the_targets_it_actually_encoded() {
        let (m, k) = (2usize, 256usize);
        let mut rng = Lcg(0x9e37);
        let mut w = vec![0.0f32; m * k];
        for row in 0..m {
            let mut prev = 0.0f64;
            for c in 0..k {
                prev = 0.8 * prev + rng.next();
                w[row * k + c] = prev as f32;
            }
        }
        // Correlated SPD Hessian: a diagonal one would make L diagonal and the
        // feedback a no-op, so the test would pass on a broken implementation.
        let mut h = vec![0.0f32; k * k];
        for row in 0..m {
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += w[row * k + i] * w[row * k + j];
                }
            }
        }
        for i in 0..k {
            h[i * k + i] += 1e-2;
        }
        let s1 = crate::gen_fwht_signs(42, 256);
        let s2 = crate::gen_fwht_signs(1042, 256);
        let cb = crate::qtip::build_codebook_3inst();

        let run = |mode| {
            qtip_conditioned_encode(
                &w,
                m,
                k,
                &h,
                &s1,
                &s2,
                1e-2,
                &cb,
                8,
                crate::qtip::BITS_PER_WEIGHT,
                mode,
                None,
            )
            .expect("encode")
        };
        let (_, t_beam) = run(QtipCondMode::BeamLdlq);
        let (_, t_greedy) = run(QtipCondMode::Greedy);

        // The encode runs on the ROTATED weights, so compare the two modes to
        // each other rather than to `w`: Greedy's targets are the rotated input
        // untouched, which is the reference BeamLdlq must deviate from.
        let moved = t_beam
            .iter()
            .zip(&t_greedy)
            .filter(|(a, b)| (**a - **b).abs() > 1e-6)
            .count();
        assert!(
            moved > k / 4,
            "BeamLdlq targets barely differ from the unadjusted ones ({moved} of {} positions) \
             — within-block feedback is not reaching `targets`",
            m * k
        );
    }

    /// The LDLQ claim: OBS feedback (real H) reduces the H-weighted *output*
    /// error vs no feedback (identity H) on column-correlated weights — the
    /// fix for the PPL-125 MSE-only QTIP-2.
    #[test]
    fn qtip2_ldlq_obs_beats_no_feedback() {
        let (m, k) = (1024usize, 512usize);
        let mut rng = Lcg(0x1357);
        let mut w = vec![0.0f32; m * k];
        for row in 0..m {
            let mut prev = 0.0f64;
            for c in 0..k {
                prev = 0.85 * prev + rng.next(); // AR(1) across columns
                w[row * k + c] = prev as f32;
            }
        }
        // H = (1/m) Σ w_rowᵀ w_row + ridge.
        let mut h = vec![0.0f32; k * k];
        for row in 0..m {
            let base = row * k;
            for i in 0..k {
                let wi = w[base + i];
                if wi == 0.0 {
                    continue;
                }
                for j in 0..k {
                    h[i * k + j] += wi * w[base + j];
                }
            }
        }
        for v in h.iter_mut() {
            *v /= m as f32;
        }
        for i in 0..k {
            h[i * k + i] += 1e-2;
        }
        let ident: Vec<f32> = (0..k * k)
            .map(|x| if x / k == x % k { 1.0 } else { 0.0 })
            .collect();
        let s1 = crate::gen_fwht_signs(42, 256);
        let s2 = crate::gen_fwht_signs(1042, 256);

        let deq_h = qtip2_ldlq_dequant(&w, m, k, &h, &s1, &s2, 64, 1e-2).expect("ldlq H");
        let deq_i = qtip2_ldlq_dequant(&w, m, k, &ident, &s1, &s2, 64, 1e-2).expect("ldlq I");

        let out_err = |deq: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            for row in 0..m {
                let base = row * k;
                let d: Vec<f64> = (0..k)
                    .map(|c| (w[base + c] - deq[base + c]) as f64)
                    .collect();
                for i in 0..k {
                    if d[i] == 0.0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for j in 0..k {
                        acc += h[i * k + j] as f64 * d[j];
                    }
                    tot += d[i] * acc;
                }
            }
            tot
        };
        let (eh, ei) = (out_err(&deq_h), out_err(&deq_i));
        eprintln!(
            "qtip2-ldlq output-err: H-OBS={eh:.4} no-fb={ei:.4} ratio={:.3}",
            eh / ei
        );
        assert!(eh < ei, "OBS feedback must beat no-feedback: {eh} !< {ei}");
    }

    /// The int3 packer's OBS feedback (real H) must reduce the H-weighted *output*
    /// error vs no feedback (identity H) on column-correlated weights — the same
    /// LDLQ claim as the QTIP path, for the coarse ±3 grid where it matters most.
    /// Round-trips through the codec's `dequant_oq3g256` oracle (bit-plane decode).
    #[test]
    fn oq3_ldlq_obs_beats_no_feedback() {
        let (m, k) = (512usize, 512usize);
        let mut rng = Lcg(0x2468);
        let mut w = vec![0.0f32; m * k];
        for row in 0..m {
            let mut prev = 0.0f64;
            for c in 0..k {
                prev = 0.85 * prev + rng.next(); // AR(1) across columns
                w[row * k + c] = prev as f32;
            }
        }
        // H = (1/m) Σ w_rowᵀ w_row + ridge.
        let mut h = vec![0.0f32; k * k];
        for row in 0..m {
            let base = row * k;
            for i in 0..k {
                let wi = w[base + i];
                if wi == 0.0 {
                    continue;
                }
                for j in 0..k {
                    h[i * k + j] += wi * w[base + j];
                }
            }
        }
        for v in h.iter_mut() {
            *v /= m as f32;
        }
        for i in 0..k {
            h[i * k + i] += 1e-2;
        }
        let ident: Vec<f32> = (0..k * k)
            .map(|x| if x / k == x % k { 1.0 } else { 0.0 })
            .collect();
        let s1 = crate::gen_fwht_signs(42, 256);
        let s2 = crate::gen_fwht_signs(1042, 256);

        let pk_h = oq3_ldlq_pack(&w, m, k, &h, &s1, &s2, 1e-2).expect("oq3 ldlq H");
        let pk_i = oq3_ldlq_pack(&w, m, k, &ident, &s1, &s2, 1e-2).expect("oq3 ldlq I");
        let deq_h = crate::codecs::dequant_oq3g256(&pk_h, m * k, &s1, &s2);
        let deq_i = crate::codecs::dequant_oq3g256(&pk_i, m * k, &s1, &s2);

        let out_err = |deq: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            for row in 0..m {
                let base = row * k;
                let d: Vec<f64> = (0..k)
                    .map(|c| (w[base + c] - deq[base + c]) as f64)
                    .collect();
                for i in 0..k {
                    if d[i] == 0.0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for j in 0..k {
                        acc += h[i * k + j] as f64 * d[j];
                    }
                    tot += d[i] * acc;
                }
            }
            tot
        };
        let (eh, ei) = (out_err(&deq_h), out_err(&deq_i));
        eprintln!(
            "oq3-ldlq output-err: H-OBS={eh:.4} no-fb={ei:.4} ratio={:.3}",
            eh / ei
        );
        assert!(eh < ei, "OBS feedback must beat no-feedback: {eh} !< {ei}");
    }

    #[test]
    fn oq2_ldlq_obs_beats_no_feedback() {
        let (m, k) = (512usize, 512usize);
        let mut rng = Lcg(0x2468);
        let mut w = vec![0.0f32; m * k];
        for row in 0..m {
            let mut prev = 0.0f64;
            for c in 0..k {
                prev = 0.85 * prev + rng.next(); // AR(1) across columns
                w[row * k + c] = prev as f32;
            }
        }
        // H = (1/m) Σ w_rowᵀ w_row + ridge.
        let mut h = vec![0.0f32; k * k];
        for row in 0..m {
            let base = row * k;
            for i in 0..k {
                let wi = w[base + i];
                if wi == 0.0 {
                    continue;
                }
                for j in 0..k {
                    h[i * k + j] += wi * w[base + j];
                }
            }
        }
        for v in h.iter_mut() {
            *v /= m as f32;
        }
        for i in 0..k {
            h[i * k + i] += 1e-2;
        }
        let ident: Vec<f32> = (0..k * k)
            .map(|x| if x / k == x % k { 1.0 } else { 0.0 })
            .collect();
        let s1 = crate::gen_fwht_signs(42, 256);
        let s2 = crate::gen_fwht_signs(1042, 256);

        let pk_h = oq2_ldlq_pack(&w, m, k, &h, &s1, &s2, 1e-2).expect("oq2 ldlq H");
        let pk_i = oq2_ldlq_pack(&w, m, k, &ident, &s1, &s2, 1e-2).expect("oq2 ldlq I");
        let deq_h = crate::codecs::dequant_oq2g256(&pk_h, m * k, &s1, &s2);
        let deq_i = crate::codecs::dequant_oq2g256(&pk_i, m * k, &s1, &s2);

        let out_err = |deq: &[f32]| -> f64 {
            let mut tot = 0.0f64;
            for row in 0..m {
                let base = row * k;
                let d: Vec<f64> = (0..k)
                    .map(|c| (w[base + c] - deq[base + c]) as f64)
                    .collect();
                for i in 0..k {
                    if d[i] == 0.0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for j in 0..k {
                        acc += h[i * k + j] as f64 * d[j];
                    }
                    tot += d[i] * acc;
                }
            }
            tot
        };
        let (eh, ei) = (out_err(&deq_h), out_err(&deq_i));
        eprintln!(
            "oq2-ldlq output-err: H-OBS={eh:.4} no-fb={ei:.4} ratio={:.3}",
            eh / ei
        );
        assert!(eh < ei, "OBS feedback must beat no-feedback: {eh} !< {ei}");
    }
}

// ─────────────────────────────────────────────────────────────────────────
// QTIP-3 conditioning (qtip3++ candidates)
// ─────────────────────────────────────────────────────────────────────────

/// Which conditioning to apply to the QTIP trellis encode. All three answer the
/// same question — how to spend Hessian information on a beam search — and they
/// sit at very different points on the cost curve, so they are measured rather
/// than argued about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QtipCondMode {
    /// Weight each step's squared error by the ROTATED Hessian diagonal.
    /// Cheapest; expected weakest, because the FWHT exists to flatten exactly
    /// that diagonal.
    Weighted,
    /// Plain beam per group, but feed the winning path's error forward to later
    /// groups through L. Captures cross-group error at almost no encode cost;
    /// no feedback within a group.
    Greedy,
    /// Carry a residual per beam candidate, so error feeds forward WITHIN a
    /// group too, and across groups as in `Greedy`. Faithful LDLQ; pays O(n) per
    /// candidate per step, so the caller must narrow the beam to afford it.
    BeamLdlq,
}

/// Conditioned QTIP encode. `rotated` is the already-FWHT-rotated weight matrix
/// [m, k]; the Hessian is rotated here to match that frame.
///
/// Returns `(symbols, targets)`. `targets` is what the symbols were actually
/// chosen to represent — identical to `rotated` for [`QtipCondMode::Weighted`],
/// but the RESIDUAL-adjusted values for the LDLQ modes. The caller must refit
/// the per-group scale against `targets`, not against `rotated`: under error
/// feedback a block encodes its adjusted target and the compensation for its own
/// error is carried by later blocks. Refitting against the original weights
/// would discard that compensation and quietly degrade to plain RTN-with-extra-
/// steps — the same trap that made an earlier LDLQ run silently do nothing.
#[allow(clippy::too_many_arguments)]
pub fn qtip_conditioned_encode(
    rotated: &[f32],
    m: usize,
    k: usize,
    h_rowmajor_f32: &[f32],
    signs1: &[f32],
    signs2: &[f32],
    damp: f64,
    cb: &[f32],
    beam: usize,
    bits: u32,
    mode: QtipCondMode,
    // Optional external encoder for ONE block of `m` groups, laid out
    // contiguously as [m * 256]. `Greedy` needs only the chosen path, so it can
    // delegate to a stronger encoder (the GPU exact Viterbi) and still feed its
    // error forward — that combination is the point of this parameter, because
    // encoder quality was measured to dominate conditioning at small beams.
    // `BeamLdlq` ignores it: its feedback lives INSIDE the beam, so it cannot
    // delegate without the encoder itself carrying per-candidate residuals.
    block_encoder: Option<&dyn Fn(&[f32], usize) -> Vec<u8>>,
) -> Option<(Vec<u8>, Vec<f32>)> {
    use rayon::prelude::*;
    assert_eq!(rotated.len(), m * k);
    assert_eq!(h_rowmajor_f32.len(), k * k);
    assert_eq!(k % 256, 0, "qtip conditioning requires k % 256 == 0");

    let mut h: Vec<f64> = h_rowmajor_f32.iter().map(|&v| v as f64).collect();
    rotate_hessian(&mut h, k, signs1, signs2);

    if mode == QtipCondMode::Weighted {
        // Normalize the rotated diagonal to mean 1 so the cost stays on the same
        // scale as the unweighted encode (only the RELATIVE weighting matters,
        // and an unnormalized H would just rescale every candidate equally).
        let diag: Vec<f64> = (0..k).map(|i| h[i * k + i].max(0.0)).collect();
        let mean = diag.iter().sum::<f64>() / k as f64;
        let diag: Vec<f64> = if mean > 0.0 {
            diag.iter().map(|d| d / mean).collect()
        } else {
            vec![1.0; k]
        };
        let mut symbols = vec![0u8; m * k];
        symbols
            .par_chunks_mut(256)
            .enumerate()
            .zip(rotated.par_chunks(256))
            .for_each(|((gi, srow), grp)| {
                let c0 = (gi * 256) % k;
                let scale0 = crate::qtip::group_scale(grp);
                let sym = crate::qtip::beam_encode_group_bits_weighted(
                    grp,
                    scale0,
                    cb,
                    beam,
                    bits,
                    &diag[c0..c0 + 256],
                );
                srow.copy_from_slice(&sym);
            });
        return Some((symbols, rotated.to_vec()));
    }

    let l = inv_cholesky_dispatch(&h, k, damp)?;
    drop(h);
    let nb = k / 256;
    let mut residual: Vec<f64> = rotated.iter().map(|&w| w as f64).collect();
    let mut symbols = vec![0u8; m * k];
    let mut targets = vec![0.0f32; m * k];

    for blk in 0..nb {
        let c0 = blk * 256;
        let c1 = c0 + 256;
        // The [256, 256] diagonal sub-block of L for this group, row-major.
        let l_block: Vec<f64> = if mode == QtipCondMode::BeamLdlq {
            let mut lb = vec![0.0f64; 256 * 256];
            for f in 0..256 {
                for c in 0..=f {
                    lb[f * 256 + c] = l[(c0 + f, c0 + c)];
                }
            }
            lb
        } else {
            Vec::new()
        };

        // Gather this block from every row into one contiguous [m * 256] buffer so
        // an external encoder sees the same layout it would for a whole tensor.
        let block_flat: Vec<f32> = if block_encoder.is_some() && mode == QtipCondMode::Greedy {
            let mut v = vec![0.0f32; m * 256];
            v.par_chunks_mut(256)
                .zip(residual.par_chunks(k))
                .for_each(|(dst, rr)| {
                    for (d, &sv) in dst.iter_mut().zip(&rr[c0..c1]) {
                        *d = sv as f32;
                    }
                });
            v
        } else {
            Vec::new()
        };
        let ext_syms: Option<Vec<u8>> = if block_flat.is_empty() {
            None
        } else {
            block_encoder.map(|f| f(&block_flat, m))
        };

        let per_row: Vec<(Vec<u8>, Vec<f32>, Vec<f64>)> = residual
            .par_chunks(k)
            .enumerate()
            .map(|(row, rr)| {
                let grp: Vec<f32> = rr[c0..c1].iter().map(|&v| v as f32).collect();
                let scale0 = crate::qtip::group_scale(&grp);
                let sym = match (&ext_syms, mode) {
                    (Some(es), _) => es[row * 256..row * 256 + 256].to_vec(),
                    (None, QtipCondMode::BeamLdlq) => crate::qtip::beam_encode_group_bits_ldlq(
                        &grp, scale0, cb, beam, bits, &l_block,
                    ),
                    (None, _) => crate::qtip::beam_encode_group_bits(&grp, scale0, cb, beam, bits),
                };
                // Refit the scale against what was actually encoded, then measure
                // the error THAT reconstruction leaves behind.
                let scale = crate::qtip::optimal_scale_bits(&grp, &sym, cb, bits);
                let deq = crate::qtip::decode_group_bits(&sym, scale, cb, bits);
                let mut err = vec![0.0f64; 256];
                let mut tgt = grp.clone();
                if mode == QtipCondMode::BeamLdlq {
                    // REPLAY the winning path's within-block feedback, at the
                    // FINAL scale, and read both outputs off it.
                    //
                    // Three things were wrong without this. (a) The encoder
                    // re-aims every column c>0 at a residual that already
                    // absorbed columns 0..c, so `grp[c] - deq[c]` is not the
                    // error this column leaves — pushing it to later blocks
                    // double-counts the compensation this block already made.
                    // (b) `grp` is then also the wrong thing to hand back as
                    // `targets`, which the caller must refit the scale against;
                    // inside a block it is just the unadjusted weights, i.e.
                    // exactly the "quietly degrade to RTN-with-extra-steps"
                    // trap this function's own contract warns about. (c) The
                    // encoder fed error forward against `scale0`, but the
                    // artifact ships `scale` — so every compensation was
                    // computed against a reconstruction that never existed.
                    //
                    // Replaying with `deq` (final scale) fixes all three at
                    // once and costs one O(256^2) pass per group.
                    let mut res: Vec<f64> = grp.iter().map(|&v| v as f64).collect();
                    for c in 0..256 {
                        tgt[c] = res[c] as f32;
                        let d = res[c] - deq[c] as f64;
                        let lcc = l_block[c * 256 + c];
                        err[c] = if lcc > 0.0 { d / lcc } else { 0.0 };
                        if lcc > 0.0 && c + 1 < 256 {
                            let e = d / lcc;
                            for f in (c + 1)..256 {
                                let lfc = l_block[f * 256 + c];
                                if lfc != 0.0 {
                                    res[f] -= e * lfc;
                                }
                            }
                        }
                    }
                } else {
                    for c in 0..256 {
                        let lcc = l[(c0 + c, c0 + c)];
                        err[c] = if lcc > 0.0 {
                            (grp[c] as f64 - deq[c] as f64) / lcc
                        } else {
                            0.0
                        };
                    }
                }
                (sym, tgt, err)
            })
            .collect();

        for (row, (sym, grp, _)) in per_row.iter().enumerate() {
            symbols[row * k + c0..row * k + c1].copy_from_slice(sym);
            targets[row * k + c0..row * k + c1].copy_from_slice(grp);
        }

        if c1 < k {
            residual
                .par_chunks_mut(k)
                .zip(per_row.par_iter())
                .for_each(|(rr, (_, _, err))| {
                    for (c, &ec) in err.iter().enumerate() {
                        if ec == 0.0 {
                            continue;
                        }
                        let col = c0 + c;
                        for f in c1..k {
                            let lfc = l[(f, col)];
                            if lfc != 0.0 {
                                rr[f] -= ec * lfc;
                            }
                        }
                    }
                });
        }
    }
    Some((symbols, targets))
}

// ─────────────────────────────────────────────────────────────────────────
// Right-looking blocked Cholesky, trailing update on GPU
// ─────────────────────────────────────────────────────────────────────────

/// Lower Cholesky `A = L·Lᵀ` by right-looking blocks, with the trailing
/// submatrix update on the GPU.
///
/// MIXED PRECISION BY DESIGN. The panel (diagonal factorization + TRSM) runs on
/// the host in f64: it is O(k·jb²), negligible next to the trailing update, and
/// it is where an ill-conditioned Hessian actually breaks down. The trailing
/// update — the O(k³) — runs in f32 on the GPU, which is the only reason this is
/// worth doing at all: the CPU path measures ~20 GFLOP/s with all 32 threads
/// (verified not a misconfiguration), and Cholesky scales badly at these sizes
/// because the panel serialises.
///
/// Returns `None` on non-positive-definite input, matching faer's `llt`, so the
/// damping-retry loop above behaves identically.
///
/// `a` is `[k, k]` row-major, lower triangle read; the result overwrites the
/// lower triangle. The upper triangle is left untouched (the kernel skips it, and
/// writing it would break the symmetry each panel download assumes).
#[cfg(feature = "gpu")]
pub fn llt_lower_right_looking_gpu(
    gpu: &mut hipfire_rdna::Gpu,
    a: &[f64],
    k: usize,
) -> Option<Vec<f64>> {
    const JB: usize = 128;

    // Device copy in f32. Only the lower triangle is meaningful from here on.
    // The matrix stays DEVICE-RESIDENT; only the k x jb panel crosses the bus
    // each block. The first draft round-tripped the whole [k, k] per block —
    // 256 MB at k=8192 against the ~4 MB actually needed — which is why it
    // plateaued at 27 GF/s.
    //
    // The device copy is authoritative. Factoring a panel read from a stale
    // device buffer factors the ORIGINAL matrix rather than the trailing-updated
    // one: 98% relative error, which is exactly what the first draft did.
    let host0: Vec<f32> = a.iter().map(|&v| v as f32).collect();
    let dev = gpu.upload_owned_f32(&host0, &[k, k]).ok()?;
    drop(host0);
    let panel_dev = gpu.alloc_owned(&[k * JB], hipfire_rdna::DType::F32).ok()?;

    let mut j0 = 0usize;
    while j0 < k {
        let jb = JB.min(k - j0);
        let rows = k - j0;
        gpu.chol_panel_gather(&dev, &panel_dev, k, j0, jb, rows)
            .ok()?;
        gpu.device_synchronize().ok()?;
        let flat = gpu.download_f32(&panel_dev).ok()?;
        let mut panel = vec![0.0f64; rows * jb];
        for r in 0..rows {
            for c in 0..jb {
                panel[r * jb + c] = flat[r * jb + c] as f64;
            }
        }

        // Diagonal block: unblocked Cholesky in f64.
        for c in 0..jb {
            let mut d = panel[c * jb + c];
            for t in 0..c {
                d -= panel[c * jb + t] * panel[c * jb + t];
            }
            if !(d > 0.0) {
                return None; // not positive definite — caller retries with more damping
            }
            let d = d.sqrt();
            panel[c * jb + c] = d;
            for r in (c + 1)..rows {
                let mut v = panel[r * jb + c];
                for t in 0..c {
                    v -= panel[r * jb + t] * panel[c * jb + t];
                }
                panel[r * jb + c] = v / d;
            }
        }

        // Write the factored panel back and let the GPU take the trailing update.
        let back: Vec<f32> = panel.iter().map(|&v| v as f32).collect();
        let back_dev = gpu.upload_owned_f32(&back, &[rows, jb]).ok()?;
        gpu.chol_panel_scatter(&dev, &back_dev, k, j0, jb, rows)
            .ok()?;
        // 64-tile, not the scalar kernel and not the 128-tile. Measured on an
        // idle box: 1.69x / 2.27x / 2.23x over scalar at k = 4096 / 8192 / 12288,
        // where the 128-tile manages 1.35x / 2.41x / 1.95x — it wins only at
        // 8192, by 6%, and loses at the size that matters most (12288 is a 27B
        // down_proj). Its acc[8][8] is 64 accumulator VGPRs against 16, which
        // costs a block per CU; `reference_gfx1151_iu4_gemm_tuning` records the
        // same register-blocking dead end on this part.
        gpu.chol_syrk_trailing_tiled(&dev, k, j0, jb).ok()?;
        gpu.device_synchronize().ok()?;
        j0 += jb;
    }
    let out = gpu.download_f32(&dev).ok()?;
    gpu.reclaim_pending();
    Some(out.iter().map(|&v| v as f64).collect())
}

/// GPU-backed `inv_cholesky_lower_rotated`: both factorizations run on the
/// device, the inverse is formed from the raw factor.
///
/// The blocker on wiring [`llt_lower_right_looking_gpu`] in was that the routine
/// is factor -> invert -> factor and faer's `inverse()` needs its own `Llt`
/// object, which a raw device-produced factor cannot supply. So the inverse is
/// built directly instead: with `H+λI = C·Cᵀ` (C lower),
///
/// ```text
///     (H+λI)⁻¹ = C⁻ᵀ·C⁻¹
/// ```
///
/// via a lower-triangular inverse then one symmetric product — the same O(k³/3)
/// each that faer's `inverse()` costs, with no `Llt` required. That leaves the
/// two Cholesky factorizations (2/3 of the work) on the GPU.
///
/// Returns `None` on non-positive-definite input at every damping multiplier,
/// matching the CPU versions exactly so callers behave identically.
#[cfg(feature = "gpu")]
pub fn inv_cholesky_lower_rotated_gpu(
    gpu: &mut hipfire_rdna::Gpu,
    h: &[f64],
    k: usize,
    damp: f64,
) -> Option<Mat<f64>> {
    let base = damp.max(1e-12);
    for (rung, mult) in DAMP_LADDER.iter().enumerate() {
        let lambda = base * mult;
        let mut hd = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                hd[i * k + j] = h[i * k + j] + if i == j { lambda } else { 0.0 };
            }
        }
        let Some(c) = llt_lower_right_looking_gpu(gpu, &hd, k) else {
            continue;
        };
        // C⁻¹ by forward substitution, column by column. Lower triangular, so
        // this is O(k³/3) and stays in f64 — the factor came back in f32 from the
        // device, and compounding that through an inverse is where precision
        // would actually bite.
        // COLUMN-MAJOR and PARALLEL. Each column of C⁻¹ is an independent forward
        // substitution, and writing column-major keeps that column contiguous.
        // The first version of this was a naive row-major single-threaded triple
        // loop: ~1.8e11 scalar ops on one core at k=8192, which made the whole
        // quantize 34x SLOWER than the CPU path it was meant to accelerate
        // (19026s vs 564s) even though the GPU factorizations themselves were
        // fine. Replacing faer's multithreaded inverse with hand-rolled loops is
        // where the time went, not the device.
        use rayon::prelude::*;
        if (0..k).any(|i| c[i * k + i].abs() < 1e-30) {
            continue;
        }
        let mut cinv_cm = vec![0.0f64; k * k]; // cinv_cm[col*k + row] = C⁻¹[row][col]
        cinv_cm
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(col, out)| {
                out[col] = 1.0 / c[col * k + col];
                for row in (col + 1)..k {
                    let mut acc = 0.0;
                    for t in col..row {
                        acc += c[row * k + t] * out[t];
                    }
                    out[row] = -acc / c[row * k + row];
                }
            });
        // hinv[i][j] = Σ_t C⁻¹[t][i]·C⁻¹[t][j] — with column-major storage both
        // operands are contiguous, so this is a dot product per (i, j).
        let mut hinv = vec![0.0f64; k * k];
        hinv.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
            let ci = &cinv_cm[i * k..i * k + k];
            for j in 0..=i {
                let cj = &cinv_cm[j * k..j * k + k];
                let start = i.max(j);
                let mut acc = 0.0;
                for t in start..k {
                    acc += ci[t] * cj[t];
                }
                row[j] = acc;
            }
        });
        for i in 0..k {
            for j in (i + 1)..k {
                hinv[i * k + j] = hinv[j * k + i];
            }
        }
        let Some(l) = llt_lower_right_looking_gpu(gpu, &hinv, k) else {
            continue;
        };
        record_damp_rung(Some(rung));
        return Some(Mat::<f64>::from_fn(k, k, |i, j| {
            if j <= i {
                l[i * k + j]
            } else {
                0.0
            }
        }));
    }
    record_damp_rung(None);
    None
}
