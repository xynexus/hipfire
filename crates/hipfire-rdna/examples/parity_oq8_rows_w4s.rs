// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! `gemv_oq8_rows_w4s_*` (the fused mixer read over an Oq8G256 mix-down)
//! against `gemv_oq4_rows_w4s_*`: the same integer codes stored at 8 bits and
//! at 4 must give the same rows to f32 rounding, at Qwen4's and Flash-Next's
//! shapes.
//!
//!   cargo run --release -p hipfire-rdna --example parity_oq8_rows_w4s
use hipfire_rdna::Gpu;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (m, hidden, hc) in [(256usize, 2048usize, 4usize), (320, 2560, 4)] {
        let k = hidden * hc;
        let ng = m * (k / 256);
        let codes: Vec<i8> = (0..m * k).map(|_| (rnd() % 16) as i8 - 8).collect();
        let scales: Vec<u8> = (0..ng)
            .flat_map(|_| (0.001 + (rnd() % 100) as f32 * 1e-4).to_le_bytes())
            .collect();
        let mut w4: Vec<u8> = codes
            .chunks_exact(2)
            .map(|c| (c[0] as u8 & 15) | ((c[1] as u8 & 15) << 4))
            .collect();
        w4.extend_from_slice(&scales);
        let mut w8: Vec<u8> = codes.iter().map(|&c| c as u8).collect();
        w8.extend_from_slice(&scales);
        let (t4, t8) = (
            gpu.upload_raw(&w4, &[w4.len()]).unwrap(),
            gpu.upload_raw(&w8, &[w8.len()]).unwrap(),
        );
        let (s4, s8) = (
            t4.sub_offset(m * k / 2, ng * 4),
            t8.sub_offset(m * k, ng * 4),
        );
        for nr in 1..=4usize {
            let xv: Vec<f32> = (0..nr * k)
                .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let x = gpu.upload_f32(&xv, &[nr * k]).unwrap();
            // [nr, hc, hidden / 256, 5]; element 0 is the group's sum of squares.
            let pn = nr * hc * (hidden / 256) * 5;
            let pv: Vec<f32> = (0..pn).map(|_| 1.0 + (rnd() % 1000) as f32).collect();
            let part = gpu.upload_f32(&pv, &[pn]).unwrap();
            let mut out = Vec::new();
            for (w, ws, is8) in [(&t4, &s4, false), (&t8, &s8, true)] {
                let y = gpu.upload_f32(&vec![0.0f32; nr * m], &[nr * m]).unwrap();
                gpu.gemv_oq4_rows_w4s(w, ws, &x, &y, m, k, nr, &part, hidden, 1e-6, is8)
                    .unwrap();
                out.push(gpu.download_f32(&y).unwrap());
            }
            assert!(out[0].iter().all(|v| *v != 0.0), "4-bit rows not written");
            // The two decodes contract their multiply-adds differently, so the
            // rows agree to f32 rounding, not bit for bit: judge against the
            // rows' own scale (a near-cancelling sum has no relative error).
            let scale = out[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let diff = out[0]
                .iter()
                .zip(&out[1])
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            println!("mix_down {m}x{k} nr {nr}: max |diff| {diff:.2e} of {scale:.2e}");
            assert!(diff < 1e-5 * scale);
        }
    }
    println!("PASS");
}
