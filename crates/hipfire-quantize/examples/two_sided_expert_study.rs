// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Does a Hadamard rotation of the OUTPUT side let routed-expert gate_up do
//! without the overlay? Weight SSE of 4-bit at group 128 (clip-searched scale)
//! after the usual input FWHT, with and without an output FWHT over each
//! column's rows (rows divided by their RMS first) and with 0 or 3 overlay
//! entries a group. Reads a source `.hfa`.
//!   cargo run --release -p hipfire-quantize --example two_sided_expert_study -- <model.hfa>

use hipfire_quantize::{cpu_fwht_256, gen_fwht_signs, hfa::HfaArchive};
const G: usize = 128;

fn sse(g: &[f32], n_ov: usize) -> f64 {
    let mut a: Vec<f32> = g.iter().map(|v| v.abs()).collect();
    a.sort_by(|x, y| y.total_cmp(x));
    let mut best = f64::MAX;
    for i in 0..60 {
        let s = a[0] / 7.0 * (1.0 - i as f32 * 0.0125);
        let e: f64 = a
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let lim = if i < n_ov { 127.0 } else { 7.0 };
                ((v - (v / s).round().min(lim) * s) as f64).powi(2)
            })
            .sum();
        best = best.min(e);
    }
    best
}

fn main() {
    let p = std::env::args().nth(1).expect("<model.hfa>");
    let ar = HfaArchive::open(std::path::Path::new(&p)).unwrap();
    let idx = ar.tensor_index().unwrap();
    let (s1, s2) = (gen_fwht_signs(42, 256), gen_fwht_signs(1042, 256));
    let (r1, r2) = (gen_fwht_signs(7, 256), gen_fwht_signs(1007, 256));
    let mut tot = [0f64; 5];
    for (l, e) in [(2, 5), (2, 77), (20, 5), (20, 200), (38, 9), (38, 130)] {
        // [experts, 2 * intermediate, hidden]: gate rows then up rows.
        let n = format!("model.language_model.layers.{l}.mlp.experts.gate_up_proj");
        let (b, dt, sh) = ar.tensor_bytes(&idx[&n], &n).unwrap();
        assert!(dt == "BF16" && sh.len() == 3, "{dt} {sh:?}");
        let k = sh[2];
        let one = sh[1] * k * 2;
        let mut w: Vec<f32> = b[e * one..(e + 1) * one]
            .chunks(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect();
        let m = w.len() / k;
        let energy: Vec<f64> = w
            .chunks(k)
            .map(|r| r.iter().map(|v| (*v as f64).powi(2)).sum())
            .collect();
        for b in w.chunks_mut(256) {
            cpu_fwht_256(b, &s1, &s2);
        }
        // Relative SSE, each row weighted the same.
        let score = |x: &[f32], e: &[f64], ov: usize| -> f64 {
            x.chunks(k)
                .zip(e)
                .map(|(r, e)| r.chunks(G).map(|g| sse(g, ov)).sum::<f64>() / e)
                .sum::<f64>()
                / m as f64
        };
        let mut t = w.clone();
        for (r, e) in t.chunks_mut(k).zip(&energy) {
            let s = (*e / k as f64).sqrt() as f32;
            r.iter_mut().for_each(|v| *v /= s);
        }
        for j in 0..k {
            let mut c: Vec<f32> = (0..m).map(|i| t[i * k + j]).collect();
            for b in c.chunks_mut(256) {
                cpu_fwht_256(b, &r1, &r2);
            }
            for i in 0..m {
                t[i * k + j] = c[i];
            }
        }
        // The output rotation is orthogonal and rows are unit RMS: SSE / k.
        let unit = vec![k as f64; m];
        let v = [
            score(&w, &energy, 0),
            score(&w, &energy, 1),
            score(&w, &energy, 3),
            score(&t, &unit, 0),
            score(&t, &unit, 3),
        ];
        println!("L{l} E{e} M{m} K{k}: {:.6?}", v);
        (0..5).for_each(|i| tot[i] += v[i] / 6.0);
    }
    println!(
        "mean: none {:.6}  o1 {:.6}  o3 {:.6}  two-sided none {:.6}  two-sided o3 {:.6}",
        tot[0], tot[1], tot[2], tot[3], tot[4]
    );
}
