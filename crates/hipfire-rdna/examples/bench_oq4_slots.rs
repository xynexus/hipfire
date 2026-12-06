// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Oq4G256 routed-expert decode slot GEMVs, cache-cold (8 random experts per
//! call from a pool past the last-level cache): v1 vs v2 at 1/2/4 rows a wave,
//! with parity against v1. Shapes are Qwen4-35B-A3B's experts.
//!
//!   cargo run --release -p hipfire-rdna --example bench_oq4_slots
use hipfire_rdna::{Gpu, GpuTensor, SlotWeights};

const NE: usize = 8;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    println!("oq4 slots on {}", gpu.arch);
    for &(name, m, k) in &[("gate_up", 1024usize, 2048usize), ("down", 2048, 512)] {
        let ng = k / 256;
        let bytes = m * k / 2 + m * ng * 4;
        let mut wb: Vec<u8> = (0..m * k / 2).map(|_| rnd() as u8).collect();
        for _ in 0..m * ng {
            wb.extend_from_slice(&((rnd() % 1000) as f32 / 1e5 + 1e-3).to_le_bytes());
        }
        let n_pool = (384 << 20) / bytes + 8;
        let pool: Vec<GpuTensor> = (0..n_pool)
            .map(|_| gpu.upload_raw(&wb, &[bytes]).unwrap())
            .collect();
        let xv: Vec<f32> = (0..k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[k]).unwrap();
        let y = gpu.upload_f32(&vec![0.0f32; NE * m], &[NE * m]).unwrap();
        let picks: Vec<[usize; NE]> = (0..64)
            .map(|_| std::array::from_fn(|_| (rnd() as usize) % n_pool))
            .collect();
        let mut outs = Vec::new();
        for r in ["0", "1", "2", "4", "x1", "x2", "x4"] {
            std::env::set_var("HIPFIRE_OQ4_SLOTS_R", r);
            let run = |g: &mut Gpu, p: &[usize; NE]| {
                let ws: Vec<&GpuTensor> = p.iter().map(|&i| &pool[i]).collect();
                g.gemv_oq4_grouped_slots(SlotWeights::List(&ws), &x, 0, &y, m, k, 256)
                    .unwrap();
            };
            run(&mut gpu, &std::array::from_fn(|i| i));
            gpu.hip.device_synchronize().unwrap();
            outs.push(gpu.download_f32(&y).unwrap());
            for i in 0..300 {
                run(&mut gpu, &picks[i % 64]);
            }
            gpu.hip.device_synchronize().unwrap();
            let n = 3000;
            let t = std::time::Instant::now();
            for i in 0..n {
                run(&mut gpu, &picks[i % 64]);
            }
            gpu.hip.device_synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            let label = if r == "0" {
                "v1".to_string()
            } else {
                format!("v2 r{r}")
            };
            println!(
                "  {name} {m}x{k} {label:6}: {us:6.1} us  {:6.1} GB/s",
                NE as f64 * bytes as f64 / us / 1e3
            );
        }
        let base = &outs[0];
        let mx = base.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
        for (i, o) in outs.iter().enumerate().skip(1) {
            let d = base
                .iter()
                .zip(o)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("    parity[{i}] max|diff| {d:.2e} (max|y| {mx:.2e})");
        }
        for t in pool {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(y);
    }
}
