// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! gemv_bf16_xf32: loop kernel (HIPFIRE_BF16_XF32_H=0) vs the load-hoisted
//! one, cache-cold (8 weight copies rotated), with a bit-parity check. The
//! switch is read once per process, so run twice:
//!
//!   HIPFIRE_BF16_XF32_H=0 cargo run --release -p hipfire-rdna --example bench_bf16_xf32
//!   cargo run --release -p hipfire-rdna --example bench_bf16_xf32
use hipfire_rdna::{DType, Gpu};
use std::time::Instant;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (m, k) in [
        (2048usize, 2048usize),
        (256, 2048),
        (4096, 2048),
        (2560, 2560),
        (2048, 4096),
    ] {
        let ws: Vec<_> = (0..8)
            .map(|_| {
                let w: Vec<u8> = (0..m * k * 2)
                    .map(|i| {
                        if i % 2 == 1 {
                            0x3c + (rnd() % 3) as u8
                        } else {
                            rnd() as u8
                        }
                    })
                    .collect();
                gpu.upload_raw(&w, &[w.len()]).unwrap()
            })
            .collect();
        let xv: Vec<f32> = (0..k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[k]).unwrap();
        let y = gpu.alloc_tensor(&[m], DType::F32).unwrap();
        gpu.gemv_bf16_xf32(&ws[0], &x, &y, m, k).unwrap();
        let y0 = gpu.download_f32(&y).unwrap();
        let sum: f64 = y0.iter().map(|v| *v as f64).sum();
        let n = 200;
        let t = Instant::now();
        for i in 0..n {
            gpu.gemv_bf16_xf32(&ws[i % 8], &x, &y, m, k).unwrap();
        }
        let _ = gpu.download_f32(&y).unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!(
            "{m:5} x {k:5}: {us:7.1} us ({:5.0} GB/s)  checksum {sum:.6e}",
            (m * k * 2) as f64 / us / 1e3
        );
        for w in ws {
            gpu.free_tensor(w).unwrap();
        }
    }
}
