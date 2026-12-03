// SPDX-License-Identifier: Apache-2.0
//! `hc_norm_read_rows` at the Flash-Next shape (hc 4 x hidden 2560).
//!
//!     bench_hc_norm_read [rows] [iters]
use hipfire_rdna::{DType, Gpu};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let n = a.first().copied().unwrap_or(2760);
    let iters = a.get(1).copied().unwrap_or(20);
    let (hc, hidden) = (4usize, 2560usize);
    let width = hc * hidden;
    let mut gpu = Gpu::init().unwrap();
    let mut s = 1u32;
    let mut r = || {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
        (s >> 8) as f32 / (1u32 << 23) as f32 - 0.5
    };
    let x: Vec<f32> = (0..n * width).map(|_| r()).collect();
    let w: Vec<f32> = (0..width).map(|_| 0.1 * r()).collect();
    let x = gpu.upload_f32(&x, &[n * width]).unwrap();
    let w = gpu.upload_f32(&w, &[width]).unwrap();
    let iw = gpu.zeros(&[width * 2], DType::F32).unwrap();
    let scale = gpu.zeros(&[n * hc], DType::F32).unwrap();
    let x16 = gpu.zeros(&[n * width / 2], DType::F32).unwrap();
    let inj = gpu.zeros(&[n * hc], DType::F32).unwrap();
    let noinj = std::env::var("NOINJ").is_ok();
    let run = |gpu: &mut Gpu| {
        gpu.hc_norm_read_rows(
            &x,
            &w,
            (!noinj).then_some(&iw),
            &scale,
            &x16,
            &inj,
            hidden,
            hc,
            1e-6,
            n,
        )
        .unwrap()
    };
    run(&mut gpu);
    gpu.device_synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut gpu);
    }
    gpu.device_synchronize().unwrap();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = (n * width * 6) as f64;
    println!(
        "rows {n}: {:.3} ms  {:.0} GB/s (x read + bf16 write)",
        dt * 1e3,
        bytes / dt / 1e9
    );
}
