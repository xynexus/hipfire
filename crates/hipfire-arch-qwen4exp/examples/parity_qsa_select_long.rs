// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! `qsa_select_rows_mask` past the LDS limit (`Gpu::QSA_SELECT_LDS_BLOCKS`):
//! scores in global scratch, mask bits in global memory once words > 512, and
//! rows split into groups. Each checked row must keep exactly k blocks, all
//! scoring at least the CPU's k-th best (minus a rounding slack).
//!
//!   cargo run --release -p hipfire-arch-qwen4exp --example parity_qsa_select_long

use hipfire_rdna::Gpu;

fn seeded(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).max(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn main() {
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            println!("parity_qsa_select_long: no GPU ({e}) — skipped");
            return;
        }
    };
    let (heads, hd, ratio, k) = (4usize, 128usize, 4usize, 512usize);
    let lim = Gpu::QSA_SELECT_LDS_BLOCKS;
    // (rows, blocks before row 0): global scores with LDS bits; global bits;
    // a verify's few rows (qsa_score_rows); rows split into groups.
    let cases = [(64, lim + 500), (64, 20_000), (4, 20_000), (1200, 20_000)];
    let mut ok = true;
    for (ci, &(rows, nb0)) in cases.iter().enumerate() {
        let pos0 = nb0 * ratio;
        let nb_total = (pos0 + rows) / ratio;
        let words = nb_total.div_ceil(32);
        let q = seeded(rows * heads * hd, 11 + ci as u32);
        let keys = seeded(nb_total * hd, 101 + ci as u32);
        let g_q = gpu.upload_f32(&q, &[rows * heads * hd]).unwrap();
        let g_k = gpu.upload_f32(&keys, &[nb_total * hd]).unwrap();
        let g_m = gpu
            .upload_f32(&vec![0.0; rows * words], &[rows * words])
            .unwrap();
        gpu.qsa_select_rows_mask(
            &g_q, &g_k, &g_m, rows, pos0, ratio, k, heads, hd, words, nb_total,
        )
        .unwrap();
        let mask: Vec<u32> = gpu
            .download_f32(&g_m)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let mut bad = 0;
        let checked: Vec<usize> = (0..rows).step_by(97).chain([rows - 1]).collect();
        for &r in &checked {
            let nb = (pos0 + r + 1) / ratio;
            let sc: Vec<f64> = (0..nb)
                .map(|b| {
                    (0..heads)
                        .map(|h| {
                            let d: f64 = (0..hd)
                                .map(|i| {
                                    q[(r * heads + h) * hd + i] as f64 * keys[b * hd + i] as f64
                                })
                                .sum();
                            d.max(0.0)
                        })
                        .sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let mut sorted = sc.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let kth = sorted[k - 1] - 1e-4 * sorted[0].abs().max(1.0);
            let row = &mask[r * words..(r + 1) * words];
            let sel: Vec<usize> = (0..nb)
                .filter(|&b| row[b >> 5] >> (b & 31) & 1 == 1)
                .collect();
            let beyond = (nb..words * 32).any(|b| row[b >> 5] >> (b & 31) & 1 == 1);
            let weak = sel.iter().filter(|&&b| sc[b] < kth).count();
            if sel.len() != k || weak > 0 || beyond {
                bad += 1;
                println!(
                    "  row {r}: {} selected, {weak} below the k-th, stray bits {beyond}",
                    sel.len()
                );
            }
        }
        println!(
            "case {ci}: rows {rows} blocks {nb_total} words {words}: {}/{} rows ok",
            checked.len() - bad,
            checked.len()
        );
        ok &= bad == 0;
    }
    println!("parity_qsa_select_long: {}", if ok { "OK" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
