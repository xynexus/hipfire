// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Trellis-4 verify rows past LDS: `gemv_qtip4g256_rows_v2_<nr>` staging x in
//! K chunks vs the LUT rows kernel (HIPFIRE_QTIP4_ROWS_V2=0), cache-cold, at
//! Flash-Next's GDN out_proj (2560 x 6144) plus a whole-K shape. Prints us per
//! call for each and the max |diff| between them (bad > 1e-2 relative).
//!
//!   cargo run --release -p hipfire-rdna --example bench_qtip4_rows_kchunk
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
    let mut bad = 0;
    for &(m, k) in &[(2560usize, 6144usize), (2560, 2560), (6144, 8192)] {
        let ng = k / 256;
        let qb: Vec<u8> = (0..m * ng)
            .flat_map(|_| {
                let mut g = 0.01f32.to_le_bytes().to_vec();
                g.extend((0..128).map(|_| rnd() as u8));
                g
            })
            .collect();
        let qt: Vec<_> = (0..8)
            .map(|_| gpu.upload_raw(&qb, &[qb.len()]).unwrap())
            .collect();
        let xv: Vec<f32> = (0..8 * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[8 * k]).unwrap();
        let y = gpu.upload_f32(&vec![0.0; 8 * m], &[8 * m]).unwrap();
        for nr in 2..=8usize {
            let mut out = Vec::new();
            let mut us = Vec::new();
            for v2 in ["1", "0"] {
                std::env::set_var("HIPFIRE_QTIP4_ROWS_V2", v2);
                gpu.gemv_qtip4g256_rows(&qt[0], &x, &y, m, k, nr).unwrap();
                out.push(gpu.download_f32(&y).unwrap()[..nr * m].to_vec());
                for i in 0..40 {
                    gpu.gemv_qtip4g256_rows(&qt[i % 8], &x, &y, m, k, nr)
                        .unwrap();
                }
                gpu.hip.device_synchronize().unwrap();
                let n = 300;
                let t = std::time::Instant::now();
                for i in 0..n {
                    gpu.gemv_qtip4g256_rows(&qt[i % 8], &x, &y, m, k, nr)
                        .unwrap();
                }
                gpu.hip.device_synchronize().unwrap();
                us.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
            }
            let scale = out[1].iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
            let diff = out[0]
                .iter()
                .zip(&out[1])
                .fold(0f32, |a, (p, q)| a.max((p - q).abs()));
            if diff / scale > 1e-2 {
                bad += 1;
            }
            println!(
                "{m}x{k} nr {nr}: v2 {:6.1} us  lut {:6.1} us  max|diff| {diff:.2e} (scale {scale:.2e})",
                us[0], us[1]
            );
        }
        for t in qt {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(y);
    }
    println!("bad {bad}");
    assert_eq!(bad, 0);
}
