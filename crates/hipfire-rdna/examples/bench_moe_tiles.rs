// SPDX-License-Identifier: Apache-2.0
//! Prefill routed-expert tile GEMM (`gemm_moe_tiles_f16_wmma`), Flash-Next
//! gate_up shape: 512 Oq4G256 experts [1280 x 2560], `ROWS` token rows routed
//! across them (default 20480 = a 2048-token chunk at k = 10).
//!
//!     bench_moe_tiles [rows] [iters]
//!
//! Prints time, TFLOPS, weight GB/s and an FNV hash of Y; run once per kernel
//! (`HIPFIRE_MOE_TILES_GU_ROWS=16` selects the 16-row kernel) and compare the
//! hashes for bit-identity.
use hipfire_rdna::{moe_tile_rows_gu, DType, Gpu, MoeTileWeights};
use std::time::Instant;

fn lcg(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
    *s >> 7
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let total = a.first().copied().unwrap_or(20480);
    let iters = a.get(1).copied().unwrap_or(20);
    let (n_exp, m, k) = (512usize, 1280usize, 2560usize);
    let mut gpu = Gpu::init().unwrap();
    let mut s = 7u32;

    // Weights: random nibbles, sane f32 group scales.
    let nib = m * k / 2;
    let mut experts = Vec::new();
    for _ in 0..n_exp {
        let mut blob: Vec<u8> = (0..nib).map(|_| lcg(&mut s) as u8).collect();
        for _ in 0..m * (k / 256) {
            let sc = 0.004 + (lcg(&mut s) % 1000) as f32 * 1e-5;
            blob.extend(sc.to_le_bytes());
        }
        experts.push(gpu.upload_raw(&blob, &[blob.len()]).unwrap());
    }
    // Skewed per-expert row counts summing to `total`.
    let w: Vec<f64> = (0..n_exp)
        .map(|_| (lcg(&mut s) % 1000) as f64 / 1000.0)
        .map(|u| u * u + 0.02)
        .collect();
    let ws: f64 = w.iter().sum();
    let mut cnt: Vec<usize> = w.iter().map(|x| (x / ws * total as f64) as usize).collect();
    let short = total - cnt.iter().sum::<usize>();
    for c in cnt.iter_mut().take(short) {
        *c += 1;
    }
    let step = moe_tile_rows_gu();
    let mut t: Vec<u64> = Vec::new();
    let mut start = 0usize;
    for (e, &c) in cnt.iter().enumerate() {
        for r in (0..c).step_by(step) {
            t.extend([
                experts[e].buf.as_ptr() as u64,
                (start + r) as u64 | (((c - r).min(step) as u64) << 32),
            ]);
        }
        start += c;
    }
    let n_tiles = t.len() / 2;
    let tb: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tiles = gpu.upload_raw(&tb, &[tb.len()]).unwrap();
    let xf: Vec<f32> = (0..total * k)
        .map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let x32 = gpu.upload_f32(&xf, &[total * k]).unwrap();
    let x16 = gpu.zeros(&[total * k / 2], DType::F32).unwrap();
    gpu.convert_f32_to_f16_into(&x32, &x16, total * k).unwrap();
    let y = gpu.zeros(&[total * m], DType::F32).unwrap();

    let run = |gpu: &mut Gpu| {
        gpu.gemm_moe_tiles_f16_wmma(MoeTileWeights::Oq4G256, &tiles, n_tiles, &x16, &y, m, k)
            .unwrap();
    };
    for _ in 0..3 {
        run(&mut gpu);
    }
    gpu.device_synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut gpu);
    }
    gpu.device_synchronize().unwrap();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let yv = gpu.download_f32(&y).unwrap();
    let h = yv.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
    });
    let active = cnt.iter().filter(|&&c| c > 0).count();
    let wbytes = active as f64 * (nib + m * (k / 256) * 4) as f64;
    println!(
        "rows {total} step {step} tiles {n_tiles} active {active}: {:.3} ms  {:.1} TFLOPS  {:.0} GB/s weights  hash {h:016x}",
        dt * 1e3,
        2.0 * (total * m * k) as f64 / dt / 1e12,
        wbytes / dt / 1e9
    );
}
