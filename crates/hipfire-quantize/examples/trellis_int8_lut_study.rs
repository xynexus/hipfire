// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Can one 4096-entry INT8 lookup table decode a 12-bit bitshift trellis at any
//! k = 3..6 bits/weight? Gaussian groups (the FWHT frame is near-Gaussian),
//! beam-encoded against the f32 1MAD codebook and against the same codebook
//! rounded to int8 (one scale, clip searched). Reports MSE / sigma^2 per k, plus
//! the Gaussian rate-distortion bound 2^-2k.
//!
//!   cargo run --release -p hipfire-quantize --example trellis_int8_lut_study [groups] [beam]
use hipfire_quantize::qtip;

fn main() {
    let mut a = std::env::args().skip(1);
    let groups: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(48);
    let beam: usize = a.next().and_then(|s| s.parse().ok()).unwrap_or(64);
    let mut st = 0x243F6A8885A308D3u64;
    let mut unif = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 11) as f64 / (1u64 << 53) as f64
    };
    let data: Vec<f32> = (0..groups * 256)
        .map(|_| {
            let (u1, u2) = (unif().max(1e-300), unif());
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        })
        .collect();
    let cb = qtip::build_codebook();
    let maxabs = cb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("1MAD codebook max|v| = {maxabs:.3}; {groups} groups x 256, beam {beam}");
    println!(
        "{:>2} {:>12} {:>12} {:>10} {:>12}",
        "k", "f32 LUT", "int8 LUT", "int8 cost", "R-D bound"
    );
    for k in 3..=6u32 {
        let mse_for = |cbk: &[f32]| -> f64 {
            let mut sse = 0.0f64;
            for g in data.chunks_exact(256) {
                let s0 = qtip::group_scale(g);
                let sym = qtip::beam_encode_group_bits(g, s0, cbk, beam, k);
                let s = qtip::optimal_scale_bits(g, &sym, cbk, k);
                let d = qtip::decode_group_bits(&sym, s, cbk, k);
                sse += g
                    .iter()
                    .zip(&d)
                    .map(|(x, y)| ((x - y) as f64).powi(2))
                    .sum::<f64>();
            }
            sse / data.len() as f64
        };
        let m32 = mse_for(&cb);
        // int8 table: best clip in [0.6, 1.0] x max|v|, entries saturate.
        let mut best = f64::MAX;
        for c in [0.6f32, 0.7, 0.8, 0.9, 1.0] {
            let step = c * maxabs / 127.0;
            let q: Vec<f32> = cb
                .iter()
                .map(|v| (v / step).round().clamp(-127.0, 127.0) * step)
                .collect();
            best = best.min(mse_for(&q));
        }
        println!(
            "{k:>2} {m32:>12.6} {best:>12.6} {:>9.1}% {:>12.6}",
            100.0 * (best - m32) / m32,
            2f64.powi(-2 * k as i32)
        );
    }
}
