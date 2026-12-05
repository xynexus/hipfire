// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Q8_0 verify-row GEMV (2-8 rows) at the Flash-Next lm_head shape. Run twice: with
//! `HIPFIRE_GEMV_ROWS4=0` (runtime-`nr` kernels) it writes reference outputs to
//! `$OUT.*`; the default run (the `*_rows4_N` kernels) compares against them.
//!
//!   OUT=/tmp/r4 HIPFIRE_GEMV_ROWS4=0 cargo run --release -p hipfire-rdna --example bench_rows4
//!   OUT=/tmp/r4 cargo run --release -p hipfire-rdna --example bench_rows4
use hipfire_rdna::{DType, Gpu, GpuTensor};
use std::time::Instant;

fn main() {
    let out = std::env::var("OUT").unwrap_or_else(|_| "/tmp/r4".into());
    let write = std::env::var("HIPFIRE_GEMV_ROWS4").as_deref() == Ok("0");
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    // (name, dtype tag, m, k): tag 0 = Q8_0 (the rows4 kernels); 1 = BF16 and
    // 2 = Opus-4 measured the same design and lost or tied (kept as reference).
    let cases = [
        ("lm_head q8_0", 0, 248320usize, 2560usize),
        ("q8_0 2560", 0, 2560, 2560),
        ("shared_down q8_0", 0, 2561, 640), // odd M also keeps its $OUT key apart
        ("q8_0 odd M", 0, 2563, 2560),
    ];
    for &(name, kind, m, k) in &cases {
        let bytes: Vec<u8> = match kind {
            0 => (0..m * k / 32)
                .flat_map(|_| {
                    let mut b = vec![0x00u8, 0x18]; // f16 0.0019
                    b.extend((0..32).map(|_| rnd() as u8));
                    b
                })
                .collect(),
            1 => (0..m * k)
                .flat_map(|_| {
                    let v = ((rnd() % 2001) as f32 / 1000.0 - 1.0) * 0.05;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect(),
            _ => {
                let mut b: Vec<u8> = (0..m * k / 2).map(|_| rnd() as u8).collect();
                for _ in 0..m * (k / 256) {
                    b.extend(0.01f32.to_le_bytes());
                }
                b
            }
        };
        // Enough copies to rotate past the 32 MB last-level cache (cache-cold, as
        // a verify reads each layer's weight once).
        let copies = (96_000_000 / bytes.len()).clamp(1, 64);
        let ws_all: Vec<GpuTensor> = (0..copies)
            .map(|_| gpu.upload_raw(&bytes, &[bytes.len()]).unwrap())
            .collect();
        let wss: Vec<Option<GpuTensor>> = ws_all
            .iter()
            .map(|w| (kind == 2).then(|| w.sub_offset(m * k / 2, m * (k / 256) * 4)))
            .collect();
        let xv: Vec<f32> = (0..8 * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[8 * k]).unwrap();
        let y = gpu.alloc_tensor(&[8 * m], DType::F32).unwrap();
        let run = |g: &mut Gpu, nr: usize, c: usize| {
            let (w, ws) = (&ws_all[c % copies], wss[c % copies].as_ref());
            match kind {
                0 => g
                    .gemv_rows("gemv_q8_0_rows", w, None, &x, &y, m, k, nr)
                    .unwrap(),
                1 => g.gemv_bf16_rows(w, &x, &y, m, k, nr).unwrap(),
                _ => g
                    .gemv_rows("gemv_oq4_rows", w, ws, &x, &y, m, k, nr)
                    .unwrap(),
            }
        };
        for nr in [2usize, 3, 4, 5, 6, 7, 8] {
            run(&mut gpu, nr, 0);
            let v = gpu.download_f32(&y).unwrap()[..nr * m].to_vec();
            // Against the decode GEMV, row by row: the rows4 kernels follow its
            // arithmetic order, so this must be exactly 0.
            let mut dd = 0.0f32;
            if kind == 0 {
                let y1 = gpu.alloc_tensor(&[m], DType::F32).unwrap();
                for r in 0..nr {
                    let xr = x.sub_offset(r * k, k);
                    gpu.gemv_q8_0(&ws_all[0], &xr, &y1, m, k).unwrap();
                    let d = gpu.download_f32(&y1).unwrap();
                    dd = d
                        .iter()
                        .zip(&v[r * m..(r + 1) * m])
                        .map(|(a, b)| (a - b).abs())
                        .fold(dd, f32::max);
                }
                gpu.free_tensor(y1).unwrap();
            }
            let path = format!("{out}.{kind}.{m}.{nr}");
            let md = if write {
                let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
                std::fs::write(&path, b).unwrap();
                0.0
            } else {
                let b = std::fs::read(&path).unwrap();
                b.chunks(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .zip(&v)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max)
            };
            let iters = if m > 100_000 { 20 } else { 400 };
            let t0 = Instant::now();
            for c in 0..iters {
                run(&mut gpu, nr, c);
            }
            let _ = gpu.download_f32(&y).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let mx = v.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            println!(
                "{name:16} [{m}x{k}] rows={nr}: {us:8.1} us ({:4.0} GB/s)  max|diff| {md:.2e} vs decode {dd:.2e} (max |y| {mx:.1})",
                bytes.len() as f64 / us / 1e3
            );
        }
        for t in ws_all.into_iter().chain([x, y]) {
            gpu.free_tensor(t).unwrap();
        }
    }
}
