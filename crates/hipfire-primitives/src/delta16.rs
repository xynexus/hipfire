// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! Lossless coding of a 16-bit tensor payload against a reference (`D16`).
//!
//! A fine-tune's weights sit close to the weights it was tuned from, so the
//! element-wise difference of the two bit patterns is a small integer almost
//! everywhere. Measured on two Qwen4-35B-A3B fine-tunes, that difference has
//! 5.3–6.8 bits of order-0 entropy per weight where the same tensor coded on
//! its own ([`crate::bf16_huff`]) costs 10.7.
//!
//! The difference is a wrapping `u16` subtraction of the raw little-endian
//! elements. That needs no knowledge of the float format — BF16 and F16 both
//! work — and when two values share a sign it equals the difference of their
//! magnitudes, which is the small number we want. A value that crosses zero
//! produces a difference near `0x8000`; those are rare and take the escape.
//!
//! # The reference is a parameter, not "the base tensor"
//!
//! [`decode`] reconstructs `target = reference + residual`. Today the reference
//! is the base model's bytes. A better predictor — the base plus a low-rank
//! correction, say — yields a reference closer to the target and therefore a
//! smaller residual through this same codec. That is the seam for shrinking an
//! existing delta without the fine-tune's original files: base + delta already
//! reproduces them.
//!
//! # Code
//!
//! Zigzag the difference so small magnitudes of either sign become small
//! unsigned values, then Golomb-Rice code them: `u >> k` in unary, the low `k`
//! bits raw. `k` is chosen per [`BLOCK`] elements by exact cost, which lets the
//! code follow a tensor whose rows were edited by very different amounts — a
//! single table for the whole tensor cannot. A quotient of [`ESC`] or more is
//! written as `ESC` ones followed by the raw 16-bit value, bounding the worst
//! case at 40 bits per element.
//!
//! Rice coding cannot spend less than one bit on an element. Once a good
//! predictor makes most differences exactly zero that floor is the whole cost,
//! so a block that is more than half zeros may instead be coded as zero runs:
//! the length of each run of zeros, then the nonzero value that ends it (less
//! one), each Rice-coded with its own parameter. The block's parameter byte
//! says which: `k` (0–15), or `0x80 | k_run << 4 | k_value`.
//!
//! # Layout
//!
//! ```text
//! [4 B] u32 n_elems
//! [1 B] version (0)
//! [3 B] reserved, zero
//! [   ] parameter byte per block: ceil(n_elems / BLOCK)
//! [   ] bitstream, MSB-first, padded so a decoder can always load 8 bytes
//! ```

use crate::bf16_huff::{peek32, BitWriter, TAIL_PAD};

/// Elements sharing one Rice parameter.
pub const BLOCK: usize = 256;
const HEADER: usize = 8;
/// Unary run length that switches to a raw 16-bit literal.
const ESC: u32 = 24;
const MAX_K: u8 = 15;
/// Parameter-byte flag: the block is zero runs, not one code per element.
const RUN: u8 = 0x80;
const MAX_K_RUN: u8 = 7;

#[inline(always)]
fn le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}
#[inline(always)]
fn zigzag(d: u16) -> u16 {
    (d << 1) ^ (((d as i16) >> 15) as u16)
}
#[inline(always)]
fn unzigzag(u: u16) -> u16 {
    (u >> 1) ^ 0u16.wrapping_sub(u & 1)
}

/// The Rice parameter up to `max_k` that codes `u` in the fewest bits, and
/// that cost.
fn best_k(u: &[u16], max_k: u8) -> (u64, u8) {
    let mut best = (u64::MAX, 0u8);
    for k in 0..=max_k {
        let cost: u64 = u
            .iter()
            .map(|&v| {
                let q = (v >> k) as u64;
                if q < ESC as u64 {
                    q + 1 + k as u64
                } else {
                    ESC as u64 + 16
                }
            })
            .sum();
        if cost < best.0 {
            best = (cost, k);
        }
    }
    best
}

#[inline(always)]
fn put(bw: &mut BitWriter, v: u16, k: u8) {
    let q = (v >> k) as u32;
    if q < ESC {
        // q ones, a zero, then the low k bits (push masks to `len`).
        bw.push((1u32 << (q + 1)) - 2, (q + 1) as u8);
        bw.push(v as u32, k);
    } else {
        bw.push((1u32 << ESC) - 1, ESC as u8);
        bw.push(v as u32, 16);
    }
}

/// Code `target` against `reference`. Both are raw little-endian 16-bit
/// elements of the same length; `None` when they are not.
///
/// ponytail: single-threaded, one bitstream. A block-offset table would make
/// decode parallel the way `bf16_huff`'s chunk table does; add it when delta
/// decode shows up in a load profile.
pub fn encode(target: &[u8], reference: &[u8]) -> Option<Vec<u8>> {
    let n = target.len() / 2;
    if target.len() != reference.len() || target.len() % 2 != 0 || n > u32::MAX as usize {
        return None;
    }
    let n_blocks = n.div_ceil(BLOCK);
    let mut out = Vec::with_capacity(HEADER + n_blocks);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    out.resize(HEADER + n_blocks, 0);

    let mut bw = BitWriter::new();
    let mut u = [0u16; BLOCK];
    let (mut runs, mut vals) = ([0u16; BLOCK + 1], [0u16; BLOCK]);
    for (b, (t, r)) in target
        .chunks(2 * BLOCK)
        .zip(reference.chunks(2 * BLOCK))
        .enumerate()
    {
        let m = t.len() / 2;
        for (i, slot) in u[..m].iter_mut().enumerate() {
            *slot = zigzag(le(t, i).wrapping_sub(le(r, i)));
        }
        let (cost, k) = best_k(&u[..m], MAX_K);
        // Zero runs: each nonzero is preceded by the count of zeros before it,
        // and a block ending in zeros closes with one last run.
        let mut run_mode = None;
        if 2 * u[..m].iter().filter(|&&v| v == 0).count() > m {
            let (mut nr, mut nv, mut run) = (0, 0, 0u16);
            for &v in &u[..m] {
                if v == 0 {
                    run += 1;
                } else {
                    (runs[nr], vals[nv], run) = (run, v - 1, 0);
                    (nr, nv) = (nr + 1, nv + 1);
                }
            }
            if run > 0 {
                runs[nr] = run;
                nr += 1;
            }
            let ((cr, kr), (cv, kv)) = (best_k(&runs[..nr], MAX_K_RUN), best_k(&vals[..nv], MAX_K));
            if cr + cv < cost {
                run_mode = Some((kr, kv));
            }
        }
        match run_mode {
            None => {
                out[HEADER + b] = k;
                for &v in &u[..m] {
                    put(&mut bw, v, k);
                }
            }
            Some((kr, kv)) => {
                out[HEADER + b] = RUN | kr << 4 | kv;
                let mut run = 0u16;
                for &v in &u[..m] {
                    if v == 0 {
                        run += 1;
                    } else {
                        put(&mut bw, run, kr);
                        put(&mut bw, v - 1, kv);
                        run = 0;
                    }
                }
                if run > 0 {
                    put(&mut bw, run, kr);
                }
            }
        }
    }
    out.extend_from_slice(&bw.finish());
    Some(out)
}

/// Reconstruct the target from `packed` and the reference it was coded
/// against. `None` on any malformed or truncated input — never a panic, since
/// the caller is reading an archive that may have rotted.
pub fn decode(packed: &[u8], reference: &[u8]) -> Option<Vec<u8>> {
    if packed.len() < HEADER || packed[4] != 0 || reference.len() % 2 != 0 {
        return None;
    }
    let n = u32::from_le_bytes(packed[..4].try_into().ok()?) as usize;
    if n != reference.len() / 2 {
        return None;
    }
    let n_blocks = n.div_ceil(BLOCK);
    let ks = packed.get(HEADER..HEADER + n_blocks)?;
    let bits = &packed[HEADER + n_blocks..];
    // `peek32` loads 8 bytes; a corrupt stream can walk the cursor anywhere.
    let peek = |pos: usize| (pos / 8 + 8 <= bits.len()).then(|| peek32(bits, pos));

    let get = |pos: &mut usize, k: u32| -> Option<u16> {
        let q = (!peek(*pos)?).leading_zeros();
        if q >= ESC {
            *pos += ESC as usize + 16;
            Some((peek(*pos - 16)? >> 16) as u16)
        } else {
            *pos += q as usize + 1 + k as usize;
            let low = if k == 0 {
                0
            } else {
                peek(*pos - k as usize)? >> (32 - k)
            };
            Some(((q << k) | low) as u16)
        }
    };

    let mut out = vec![0u8; reference.len()];
    let mut pos = 0usize;
    for (b, (r, o)) in reference
        .chunks(2 * BLOCK)
        .zip(out.chunks_mut(2 * BLOCK))
        .enumerate()
    {
        let (kb, m) = (ks[b], r.len() / 2);
        let mut set = |i: usize, v: u16| {
            o[2 * i..2 * i + 2].copy_from_slice(&le(r, i).wrapping_add(unzigzag(v)).to_le_bytes())
        };
        if kb & RUN != 0 {
            let (kr, kv) = (((kb >> 4) & MAX_K_RUN) as u32, (kb & MAX_K) as u32);
            let mut i = 0;
            while i < m {
                let end = i + get(&mut pos, kr)? as usize;
                if end > m {
                    return None;
                }
                (i..end).for_each(|z| set(z, 0));
                if end < m {
                    set(end, get(&mut pos, kv)?.checked_add(1)?);
                }
                i = end + 1;
            }
        } else if kb <= MAX_K {
            for i in 0..m {
                set(i, get(&mut pos, kb as u32)?);
            }
        } else {
            return None;
        }
    }
    // Exactly the stream the encoder wrote: a truncation that only clipped the
    // padding would otherwise decode, and trailing bytes mean a wrong length.
    (bits.len() == pos.div_ceil(8) + TAIL_PAD).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s >> 33
    }

    /// `n` reference elements and a target that differs by up to `spread`.
    fn pair(n: usize, spread: u64, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut s = seed;
        let (mut t, mut r) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let base = lcg(&mut s) as u16;
            let d = if spread == 0 {
                0
            } else {
                (lcg(&mut s) % (2 * spread + 1)) as i64 - spread as i64
            };
            r.extend_from_slice(&base.to_le_bytes());
            t.extend_from_slice(&base.wrapping_add(d as u16).to_le_bytes());
        }
        (t, r)
    }

    #[test]
    fn round_trips_every_size_and_spread() {
        for n in [0, 1, 255, 256, 257, 5000] {
            // 0: identical. 20: a fine-tune. 40000: unrelated, all escapes.
            for spread in [0, 1, 20, 300, 40_000] {
                let (t, r) = pair(n, spread, 7 + n as u64 + spread);
                let p = encode(&t, &r).unwrap();
                assert_eq!(
                    decode(&p, &r).as_deref(),
                    Some(&t[..]),
                    "n={n} spread={spread}"
                );
            }
        }
    }

    #[test]
    fn a_small_delta_is_much_smaller_than_the_tensor() {
        let (t, r) = pair(100_000, 20, 1);
        let p = encode(&t, &r).unwrap();
        // Uniform on 41 values is 5.36 bits; raw is 16.
        assert!(
            p.len() * 8 < t.len() / 2 * 7,
            "{} bits/elem",
            p.len() * 16 / t.len()
        );
    }

    #[test]
    fn follows_blocks_edited_by_different_amounts() {
        // Half the blocks untouched, half heavily edited: a per-block k codes
        // the untouched half at ~1 bit, which one global k cannot.
        let (mut t, mut r) = pair(BLOCK * 64, 0, 3);
        let (t2, r2) = pair(BLOCK * 64, 2000, 4);
        t.extend(t2);
        r.extend(r2);
        let p = encode(&t, &r).unwrap();
        assert_eq!(decode(&p, &r).unwrap(), t);
        assert!(p.len() * 8 < t.len() / 2 * 8);
    }

    #[test]
    fn mostly_exact_predictions_cost_under_a_bit() {
        // One element in 20 off by one, the rest exact: 0.34 bits of entropy,
        // where a code per element cannot go below 1.
        for n in [1, 255, 256, 257, 100_000] {
            let (mut t, r) = pair(n, 0, 11);
            let mut s = 5u64;
            for i in 0..n {
                if lcg(&mut s) % 20 == 0 {
                    let d = if lcg(&mut s) % 2 == 0 { 1 } else { 0xffff };
                    let v = le(&t, i).wrapping_add(d);
                    t[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
            let p = encode(&t, &r).unwrap();
            assert_eq!(decode(&p, &r).unwrap(), t, "n={n}");
            assert!(n < 1000 || p.len() * 16 < n, "{} bytes for {n}", p.len());
            for cut in (0..p.len()).step_by(p.len() / 300 + 1) {
                assert!(decode(&p[..cut], &r).is_none(), "truncated at {cut}");
            }
        }
    }

    #[test]
    fn malformed_input_is_refused_not_panicked_on() {
        let (t, r) = pair(700, 300, 9);
        let p = encode(&t, &r).unwrap();
        for cut in 0..p.len() {
            assert!(decode(&p[..cut], &r).is_none(), "truncated at {cut}");
        }
        assert!(
            decode(&p, &r[..r.len() - 2]).is_none(),
            "wrong reference length"
        );
        assert!(encode(&t, &r[..r.len() - 2]).is_none());
        let mut bad = p.clone();
        bad[HEADER] = 99;
        assert!(decode(&bad, &r).is_none(), "k out of range");
    }
}
