// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! gemv_oq4_rows v1 vs v2 (HIPFIRE_OQ4_ROWS_V2, read once per process: run
//! twice), cache-cold over a pool past the last-level cache, 4 activation rows
//! (a 3-draft verify). Shapes: Qwen4-35B-A3B hyper-connection mixes and shared
//! expert. Prints a checksum per shape for parity between the two runs.
//!
//!   HIPFIRE_OQ4_ROWS_V2=0 cargo run --release -p hipfire-rdna --example bench_oq4_rows
use hipfire_rdna::{DType, Gpu, GpuTensor};

fn main() {
    let mut gpu = Gpu::init().unwrap();
    // BENCH_NR rows (default 4); BENCH_DECODE=1 times gemv_oq4_grouped (1 row).
    let decode = std::env::var("BENCH_DECODE").as_deref() == Ok("1");
    let nr: usize = if decode {
        1
    } else {
        std::env::var("BENCH_NR")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
    };
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for &(m, k) in &[
        (8192usize, 256usize),
        (256, 8192),
        (320, 10240),
        (1024, 2048),
        (2048, 512),
    ] {
        let ng = k / 256;
        let wb: Vec<u8> = (0..m * k / 2).map(|_| rnd() as u8).collect();
        let sv: Vec<f32> = (0..m * ng)
            .map(|_| (rnd() % 1000) as f32 / 1e5 + 1e-3)
            .collect();
        let n_pool = (256 << 20) / (m * k / 2) + 4;
        let pool: Vec<(GpuTensor, GpuTensor)> = (0..n_pool)
            .map(|_| {
                (
                    gpu.upload_raw(&wb, &[m * k / 2]).unwrap(),
                    gpu.upload_f32(&sv, &[m * ng]).unwrap(),
                )
            })
            .collect();
        let xv: Vec<f32> = (0..nr * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[nr * k]).unwrap();
        let y = gpu.zeros(&[nr * m], DType::F32).unwrap();
        let run = |g: &mut Gpu, i: usize| {
            let (w, s) = &pool[i % n_pool];
            g.gemv_rows("gemv_oq4_rows", w, Some(s), &x, &y, m, k, nr)
                .unwrap();
        };
        run(&mut gpu, 0);
        gpu.hip.device_synchronize().unwrap();
        let ys = gpu.download_f32(&y).unwrap();
        let cs: f64 = ys.iter().map(|&v| v as f64).sum();
        let ab: f64 = ys.iter().map(|&v| (v as f64).abs()).sum();
        for i in 0..200 {
            run(&mut gpu, i);
        }
        gpu.hip.device_synchronize().unwrap();
        let n = 3000;
        let t = std::time::Instant::now();
        for i in 0..n {
            run(&mut gpu, i * 7);
        }
        gpu.hip.device_synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!(
            "  {m:5}x{k:<5} nr {nr}: {us:6.1} us {:6.1} GB/s  sum {cs:.6e} |sum| {ab:.6e}",
            (m * k / 2 + m * ng * 4) as f64 / us / 1e3
        );
        for (w, s) in pool {
            let _ = gpu.free_tensor(w);
            let _ = gpu.free_tensor(s);
        }
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(y);
    }
}
