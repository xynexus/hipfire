// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! A low-rank predictor ahead of [`crate::delta16`] (`LR16`).
//!
//! Many fine-tunes move a weight matrix by a low-rank update: a merged LoRA, a
//! directional ablation. Then `base + U·Vᵀ`, rounded to BF16, lands on the
//! fine-tuned value exactly for most elements, and the residual `delta16`
//! stores against that prediction is mostly zeros. Measured on two
//! Qwen4-35B-A3B fine-tunes: a rank-2 ablation drops from 7.2 bits per weight
//! against the bare base to under 1.
//!
//! The factors are fitted, not recovered: whatever arithmetic produced the
//! fine-tune, this stores the best rank-`r` approximation of the difference
//! and lets the residual absorb the rest. Nothing here can lose data — a poor
//! fit only costs bytes, and [`encode`] returns `None` when it does not pay.
//!
//! A tensor with more than two dimensions is a stack of `rows × cols` matrices
//! over its last two, each with its own factors. BF16 only.
//!
//! # The prediction is part of the format
//!
//! Decode must reproduce the encoder's prediction bit for bit, so it is
//! specified arithmetic, not "a matrix product": for element `(i, j)`, in
//! `f32`, start from `0.0`, add `u_k[i] * v_k[j]` for `k` ascending (multiply
//! then add, no fused multiply-add), add the base value, round to BF16 to
//! nearest-even. Rust guarantees those operations are IEEE-exact, so every
//! target agrees. [`predict_row`] is the one implementation.
//!
//! # Layout
//!
//! ```text
//! [4 B] u32 rows    [4 B] u32 cols    [4 B] u32 rank    [4 B] zero
//! per matrix: `rank` vectors of `rows` f16, then `rank` vectors of `cols` f16
//! a `delta16` stream of the target against the prediction
//! ```

use crate::conv::{bf16_bits_to_f32, f16_to_f32, f32_to_bf16_bits, f32_to_f16};
use crate::delta16;

const HEADER: usize = 16;
/// Extra vectors carried through the fit beyond the rank wanted.
const OVERSAMPLE: usize = 8;
/// Rounds of orthogonal iteration. The difference is low-rank signal over
/// full-rank rounding noise; two rounds put the noise's leakage into the
/// leading vectors well under the BF16 rounding step.
const POWER: usize = 2;
/// Ranks are tried in tiers, and the next tier only when the best so far is
/// the top of this one. Most edits settle in the first.
const CAPS: [usize; 3] = [8, 32, 128];
/// ponytail: a fixed cap, because this box hard-resets under all-core load.
/// Make it a parameter when a caller needs more.
const THREADS: usize = 8;

#[inline(always)]
fn le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

/// Eight running sums, so the reduction vectorizes without reordering leave.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    acc.iter().sum::<f32>() + tail
}

fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (y, &x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}

/// Orthonormalize the `len`-element vectors of `v` in order (modified
/// Gram-Schmidt, twice — once is not enough in `f32`).
fn orthonormalize(v: &mut [f32], len: usize) {
    for _ in 0..2 {
        for k in 0..v.len() / len {
            let (done, rest) = v.split_at_mut(k * len);
            let cur = &mut rest[..len];
            for p in done.chunks_exact(len) {
                axpy(cur, -dot(cur, p), p);
            }
            let norm = dot(cur, cur).sqrt();
            let inv = if norm > 1e-30 { 1.0 / norm } else { 0.0 };
            cur.iter_mut().for_each(|x| *x *= inv);
        }
    }
}

/// `c` left vectors of the `m × n` matrix `d` and their projections, so that
/// the first `r` of each give a rank-`r` approximation for any `r <= c`:
/// orthogonal iteration, which orders the vectors by singular value as far as
/// the spectrum has gaps. Returned as `(u, v)`, `c` vectors of `m` and of `n`,
/// scaled to equal norm and rounded to what f16 holds.
fn fit(d: &[f32], m: usize, n: usize, c: usize) -> (Vec<f32>, Vec<f32>) {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut v: Vec<f32> = (0..c * n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    let mut u = vec![0.0f32; c * m];
    for round in 0..=POWER {
        for (i, row) in d.chunks_exact(n).enumerate() {
            for (uk, vk) in u.chunks_exact_mut(m).zip(v.chunks_exact(n)) {
                uk[i] = dot(row, vk);
            }
        }
        orthonormalize(&mut u, m);
        v.fill(0.0);
        for (i, row) in d.chunks_exact(n).enumerate() {
            for (uk, vk) in u.chunks_exact(m).zip(v.chunks_exact_mut(n)) {
                axpy(vk, uk[i], row);
            }
        }
        if round < POWER {
            orthonormalize(&mut v, n);
        }
    }
    // u is orthonormal and v carries the singular value; split it evenly so
    // neither side underflows f16.
    for (uk, vk) in u.chunks_exact_mut(m).zip(v.chunks_exact_mut(n)) {
        let s = dot(vk, vk).sqrt().sqrt();
        let inv = if s > 1e-30 { 1.0 / s } else { 0.0 };
        uk.iter_mut()
            .for_each(|x| *x = f16_to_f32(f32_to_f16(*x * s)));
        vk.iter_mut()
            .for_each(|x| *x = f16_to_f32(f32_to_f16(*x * inv)));
    }
    (u, v)
}

/// Row `i` of the prediction: see the module docs for why this exact order.
/// `u` and `v` hold the same number of vectors, of `m` and of `acc.len()`.
fn predict_row(
    base_row: &[u8],
    i: usize,
    m: usize,
    u: &[f32],
    v: &[f32],
    acc: &mut [f32],
    out: &mut [u8],
) {
    acc.fill(0.0);
    let n = acc.len();
    for (uk, vk) in u.chunks_exact(m).zip(v.chunks_exact(n)) {
        axpy(acc, uk[i], vk);
    }
    for (j, (a, o)) in acc.iter().zip(out.chunks_exact_mut(2)).enumerate() {
        o.copy_from_slice(&f32_to_bf16_bits(bf16_bits_to_f32(le(base_row, j)) + a).to_le_bytes());
    }
}

/// One whole matrix of the prediction, from its stored factors.
fn predict(base: &[u8], m: usize, n: usize, factors: &[u8], out: &mut [u8]) {
    let f: Vec<f32> = (0..factors.len() / 2)
        .map(|i| f16_to_f32(le(factors, i)))
        .collect();
    let (u, v) = f.split_at(f.len() / (m + n) * m);
    let mut acc = vec![0.0f32; n];
    for (i, (b, o)) in base
        .chunks_exact(2 * n)
        .zip(out.chunks_exact_mut(2 * n))
        .enumerate()
    {
        predict_row(b, i, m, u, v, &mut acc, o);
    }
}

/// `target - base` as `f32`, or `None` if either holds a non-finite value.
fn difference(target: &[u8], base: &[u8]) -> Option<Vec<f32>> {
    let d: Vec<f32> = (0..target.len() / 2)
        .map(|i| bf16_bits_to_f32(le(target, i)) - bf16_bits_to_f32(le(base, i)))
        .collect();
    d.iter().all(|x| x.is_finite()).then_some(d)
}

/// Code `target` against `base` plus a fitted low-rank correction, when that
/// comes out under `budget` bytes — what the caller already has. Both are raw
/// BF16 of a tensor whose last two dimensions are `m × n`.
pub fn encode(target: &[u8], base: &[u8], m: usize, n: usize, budget: usize) -> Option<Vec<u8>> {
    let mat = m.checked_mul(n)?.checked_mul(2)?;
    if mat == 0
        || target.len() != base.len()
        || target.len() % mat != 0
        || m.max(n) > u32::MAX as usize
    {
        return None;
    }
    let slices = target.len() / mat;
    if slices == 0 {
        return None;
    }

    // Pick the rank on a sample: a few rows of the first and the middle
    // matrix, run through the real residual coder so the estimate cannot
    // disagree with it about what is cheap.
    let mut picks = vec![0, slices / 2];
    picks.dedup();
    let rows: Vec<usize> = (0..m).step_by((m / 64).max(1)).collect();
    let sample = |fits: &[(Vec<f32>, Vec<f32>)], r: usize| -> usize {
        let (mut t, mut p) = (Vec::new(), Vec::new());
        let mut acc = vec![0.0f32; n];
        for (&s, (u, v)) in picks.iter().zip(fits) {
            for &i in &rows {
                let at = s * mat + i * 2 * n..s * mat + (i + 1) * 2 * n;
                t.extend_from_slice(&target[at.clone()]);
                let start = p.len();
                p.resize(start + 2 * n, 0);
                predict_row(
                    &base[at],
                    i,
                    m,
                    &u[..r * m],
                    &v[..r * n],
                    &mut acc,
                    &mut p[start..],
                );
            }
        }
        let scale = (slices * m) as f64 / (picks.len() * rows.len()) as f64;
        (delta16::encode(&t, &p).map_or(0, |e| e.len()) as f64 * scale) as usize
            + slices * r * (m + n) * 2
    };
    let diffs: Vec<Vec<f32>> = picks
        .iter()
        .map(|&s| {
            difference(
                &target[s * mat..(s + 1) * mat],
                &base[s * mat..(s + 1) * mat],
            )
        })
        .collect::<Option<_>>()?;
    let mut fits: Vec<(Vec<f32>, Vec<f32>)> =
        picks.iter().map(|_| (Vec::new(), Vec::new())).collect();
    let mut best = (sample(&fits, 0), 0usize);
    let mut prev = 0;
    for cap in CAPS {
        if 4 * cap > m.min(n) {
            break;
        }
        fits = diffs
            .iter()
            .map(|d| fit(d, m, n, cap + OVERSAMPLE))
            .collect();
        for r in [1, 2, 3, 4, 6, 8].map(|x| x * cap / 8) {
            if r > prev {
                best = best.min((sample(&fits, r), r));
            }
        }
        if best.1 < cap {
            break;
        }
        prev = cap;
    }
    let rank = best.1;
    if rank == 0 || best.0 >= budget {
        return None;
    }

    let fl = rank * (m + n) * 2;
    let mut out = Vec::with_capacity(HEADER + slices * fl);
    for x in [m, n, rank, 0] {
        out.extend_from_slice(&(x as u32).to_le_bytes());
    }
    out.resize(HEADER + slices * fl, 0);
    let mut pred = vec![0u8; target.len()];
    // Every matrix is independent: its own fit, its own factors, its own rows.
    let work = std::sync::Mutex::new(
        out[HEADER..]
            .chunks_exact_mut(fl)
            .zip(pred.chunks_exact_mut(mat))
            .enumerate(),
    );
    let finite = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|sc| {
        for _ in 0..THREADS.min(slices) {
            sc.spawn(|| loop {
                let Some((s, (f, p))) = work.lock().unwrap().next() else {
                    break;
                };
                let (t, b) = (
                    &target[s * mat..(s + 1) * mat],
                    &base[s * mat..(s + 1) * mat],
                );
                // A sampled matrix keeps the fit its rank was chosen on.
                let fitted = match picks.iter().position(|&x| x == s) {
                    Some(i) => Some(fits[i].clone()),
                    None => difference(t, b).map(|d| fit(&d, m, n, rank + OVERSAMPLE)),
                };
                let Some((u, v)) = fitted else {
                    finite.store(false, std::sync::atomic::Ordering::Relaxed);
                    break;
                };
                for (o, x) in f
                    .chunks_exact_mut(2)
                    .zip(u[..rank * m].iter().chain(&v[..rank * n]))
                {
                    o.copy_from_slice(&f32_to_f16(*x).to_le_bytes());
                }
                predict(b, m, n, f, p);
            });
        }
    });
    if !finite.into_inner() {
        return None;
    }
    out.extend_from_slice(&delta16::encode(target, &pred)?);
    (out.len() < budget).then_some(out)
}

/// Reconstruct the target from `packed` and the base it was coded against.
/// `None` on any malformed input, never a panic.
pub fn decode(packed: &[u8], base: &[u8]) -> Option<Vec<u8>> {
    let word = |i: usize| {
        Some(u32::from_le_bytes(packed.get(4 * i..4 * i + 4)?.try_into().ok()?) as usize)
    };
    let (m, n, rank) = (word(0)?, word(1)?, word(2)?);
    let mat = m.checked_mul(n)?.checked_mul(2)?;
    if word(3)? != 0 || mat == 0 || base.is_empty() || base.len() % mat != 0 {
        return None;
    }
    let fl = rank.checked_mul(m + n)?.checked_mul(2)?;
    let stream = HEADER.checked_add((base.len() / mat).checked_mul(fl)?)?;
    let factors = packed.get(HEADER..stream)?;
    let mut pred = vec![0u8; base.len()];
    for (s, p) in pred.chunks_exact_mut(mat).enumerate() {
        predict(
            &base[s * mat..(s + 1) * mat],
            m,
            n,
            &factors[s * fl..(s + 1) * fl],
            p,
        );
    }
    delta16::decode(&packed[stream..], &pred)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(s: &mut u64) -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*s >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }

    /// A stack of `slices` base matrices and the same after a rank-`rank`
    /// update computed the way a fine-tune would: in f32, then rounded.
    fn tuned(slices: usize, m: usize, n: usize, rank: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut s = seed;
        let (mut base, mut target) = (Vec::new(), Vec::new());
        for _ in 0..slices {
            let a: Vec<f32> = (0..rank * m).map(|_| rnd(&mut s) * 0.05).collect();
            let b: Vec<f32> = (0..rank * n).map(|_| rnd(&mut s) * 0.05).collect();
            for i in 0..m {
                for j in 0..n {
                    let w = bf16_bits_to_f32(f32_to_bf16_bits(rnd(&mut s) * 0.1));
                    let d: f32 = (0..rank).map(|k| a[k * m + i] * b[k * n + j]).sum();
                    base.extend_from_slice(&f32_to_bf16_bits(w).to_le_bytes());
                    target.extend_from_slice(&f32_to_bf16_bits(w + d).to_le_bytes());
                }
            }
        }
        (target, base)
    }

    #[test]
    fn a_low_rank_edit_costs_about_a_bit_a_weight() {
        // One matrix and a stack, so both the sampled and the threaded fits run.
        for (slices, m, n, rank) in [(1, 96, 160, 2), (5, 64, 128, 3)] {
            let (t, b) = tuned(slices, m, n, rank, 3);
            let plain = delta16::encode(&t, &b).unwrap();
            let p = encode(&t, &b, m, n, plain.len()).expect("low rank should pay");
            assert_eq!(decode(&p, &b).as_deref(), Some(&t[..]));
            assert_eq!(
                u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize,
                rank
            );
            // The residual alone; these matrices are small enough that the
            // factors are a visible share of the payload.
            let residual = p.len() - HEADER - slices * rank * (m + n) * 2;
            assert!(
                residual * 8 < t.len() / 2 * 2,
                "{residual} bytes residual, plain {}",
                plain.len()
            );
            assert!(
                p.len() * 2 < plain.len(),
                "{} vs plain {}",
                p.len(),
                plain.len()
            );
        }
    }

    #[test]
    fn an_edit_with_no_structure_is_left_to_the_plain_delta() {
        // Full-rank noise: no rank is worth its factors.
        let (mut t, b) = tuned(1, 64, 128, 0, 5);
        let mut s = 9u64;
        for i in 0..t.len() / 2 {
            let v = le(&t, i).wrapping_add((rnd(&mut s) * 20.0) as i16 as u16);
            t[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        let plain = delta16::encode(&t, &b).unwrap();
        assert!(encode(&t, &b, 64, 128, plain.len()).is_none());
        // Shapes it cannot use are declined, not mishandled.
        assert!(encode(&t, &b, 64, 100, usize::MAX).is_none());
        assert!(encode(&t, &b, 8, 1024, usize::MAX).is_none());
    }

    #[test]
    fn malformed_input_is_refused_not_panicked_on() {
        let (t, b) = tuned(2, 64, 128, 2, 7);
        let p = encode(&t, &b, 64, 128, usize::MAX).unwrap();
        for cut in (0..p.len()).step_by(p.len() / 300 + 1) {
            assert!(decode(&p[..cut], &b).is_none(), "truncated at {cut}");
        }
        assert!(decode(&p, &b[..b.len() - 2]).is_none(), "wrong base length");
        for (at, v) in [(0, 0u32), (4, 0), (8, u32::MAX), (12, 1)] {
            let mut bad = p.clone();
            bad[at..at + 4].copy_from_slice(&v.to_le_bytes());
            assert!(decode(&bad, &b).is_none(), "header word at {at}");
        }
    }
}
