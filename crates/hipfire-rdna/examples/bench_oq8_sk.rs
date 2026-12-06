// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Oq8G256 decode GEMV (v2 / v2_sk), cache-cold over a pool past the 32 MB
//! last-level cache, at the trunk shapes of Qwen4-35B-A3B and Flash-Next.
//! Sweep the split with HIPFIRE_OQ8_SK_SPLIT (read once per process).
//!
//!   HIPFIRE_OQ8_SK_SPLIT=4 cargo run --release -p hipfire-rdna --example bench_oq8_sk
use hipfire_rdna::{DType, Gpu, GpuTensor};

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let shapes = [
        (2048usize, 4096usize),
        (4096, 2048),
        (8192, 2048),
        (2560, 6144),
        (10240, 2560),
    ];
    for &(m, k) in &shapes {
        let ng = k / 256;
        let wb: Vec<u8> = (0..m * k).map(|_| (rnd() % 255) as u8).collect();
        let sv: Vec<f32> = (0..m * ng)
            .map(|_| (rnd() % 1000) as f32 / 1e5 + 1e-3)
            .collect();
        let n_pool = (256 << 20) / (m * k) + 4;
        let pool: Vec<(GpuTensor, GpuTensor)> = (0..n_pool)
            .map(|_| {
                (
                    gpu.upload_raw(&wb, &[m * k]).unwrap(),
                    gpu.upload_f32(&sv, &[m * ng]).unwrap(),
                )
            })
            .collect();
        let xv: Vec<f32> = (0..k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[k]).unwrap();
        let y = gpu.zeros(&[m], DType::F32).unwrap();
        for i in 0..200 {
            let (w, s) = &pool[i % n_pool];
            gpu.gemv_oq8_grouped(w, s, &x, &y, m, k, 256).unwrap();
        }
        gpu.hip.device_synchronize().unwrap();
        let n = 3000;
        let t = std::time::Instant::now();
        for i in 0..n {
            let (w, s) = &pool[(i * 7) % n_pool];
            gpu.gemv_oq8_grouped(w, s, &x, &y, m, k, 256).unwrap();
        }
        gpu.hip.device_synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let ys = gpu.download_f32(&y).unwrap();
        let cs: f64 = ys.iter().map(|&v| v as f64).sum();
        println!(
            "  {m:5}x{k:<5} {us:7.1} us {:6.1} GB/s  checksum {cs:.4e}",
            (m * k + m * ng * 4) as f64 / us / 1e3
        );
        for (w, s) in pool {
            let _ = gpu.free_tensor(w);
            let _ = gpu.free_tensor(s);
        }
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(y);
    }
}
