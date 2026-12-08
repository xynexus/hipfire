// SPDX-License-Identifier: Apache-2.0
//! Qwen3.8-27B prefill shapes on hipfire's bf16 WMMA GEMMs, for the
//! dequant-to-bf16 prefill decision (docs/experiments/2026-12-01-halogen-vs-hipfire.md).
//! Compare against `hipblaslt-bench` at the same M/N/K. All of ours take an f32
//! activation and stage it to bf16, so the timing includes that staging.

use hipfire_rdna::{DType, Gpu};
use std::time::Instant;

fn bf16_bytes(seed: u32, n: usize) -> Vec<u8> {
    let mut s = seed.max(1);
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
        let v = ((s as f32 / 2_147_483_648.0) - 0.5) * 0.2;
        let b = v.to_bits();
        out.extend_from_slice(&(((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes());
    }
    out
}

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let ns: Vec<usize> = std::env::args()
        .nth(1)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![512, 2048, 8192]);
    let iters = 10usize;
    // (label, M = out_features, K = in_features)
    // SHAPES=<m>,<k>[;<m>,<k>...] replaces the Qwen3.8-27B set.
    let shapes: Vec<(String, usize, usize)> = match std::env::var("SHAPES") {
        Ok(v) => v
            .split(';')
            .map(|p| {
                let (m, k) = p.split_once(',').unwrap();
                (p.to_string(), m.parse().unwrap(), k.parse().unwrap())
            })
            .collect(),
        Err(_) => [
            ("gate+up", 34816usize, 5120usize),
            ("down", 5120, 17408),
            ("dn qkvz", 16384, 5120),
            ("attn q+gate", 12288, 5120),
            ("out proj", 5120, 6144),
        ]
        .iter()
        .map(|&(l, m, k)| (l.to_string(), m, k))
        .collect(),
    };
    println!("arch={} iters={iters} (median ms, TFLOP/s)", gpu.arch);
    println!(
        "{:<12} {:>6} {:>16} {:>16} {:>16} {:>16} {:>16}",
        "shape", "N", "x_bf16 (auto)", "tiled 4x4", "tiled lds", "pf 4x4", "n-heavy"
    );
    for (label, m, k) in shapes {
        let label = label.as_str();
        let mut w = gpu.upload_raw(&bf16_bytes(7, m * k), &[m, k]).unwrap();
        w.dtype = DType::BF16;
        for &n in &ns {
            let xs: Vec<f32> = (0..n * k)
                .map(|i| ((i % 97) as f32 - 48.0) * 1e-3)
                .collect();
            let x = gpu.upload_f32(&xs, &[n, k]).unwrap();
            let y = gpu.alloc_tensor(&[n * m], DType::F32).unwrap();
            let gflop = 2.0 * (m * k * n) as f64 / 1e9;
            macro_rules! med {
                ($call:expr) => {{
                    for _ in 0..2 {
                        $call;
                    }
                    gpu.device_synchronize().unwrap();
                    let mut ms = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        let t = Instant::now();
                        $call;
                        gpu.device_synchronize().unwrap();
                        ms.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let t = ms[iters / 2];
                    format!("{t:>8.2} {:>6.1}", gflop / t)
                }};
            }
            let a = med!(gpu.gemm_bf16_x_bf16_wmma(&w, &x, &y, m, k, n).unwrap());
            let b = med!(gpu.gemm_bf16_tiled_wmma(&w, &x, &y, m, k, n, 4, 4).unwrap());
            let c = med!(gpu.gemm_bf16_tiled_wmma_lds(&w, &x, &y, m, k, n).unwrap());
            let d = med!(gpu
                .gemm_bf16_tiled_wmma_pf("gemm_bf16_pf_4x4_both", &w, &x, &y, m, k, n, 4, 4)
                .unwrap());
            let e = med!(gpu
                .gemm_bf16_x_bf16_wmma_gfx1151_nheavy(&w, &x, &y, m, k, n)
                .unwrap());
            println!("{label:<12} {n:>6} {a:>16} {b:>16} {c:>16} {d:>16} {e:>16}");
            gpu.free_tensor(y).ok();
            gpu.free_tensor(x).ok();
        }
        gpu.free_tensor(w).ok();
    }
}
