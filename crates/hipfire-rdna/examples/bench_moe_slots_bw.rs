// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Routed-expert decode slot GEMVs, cache-cold: NE random experts per call from a
//! pool larger than the 32 MB last-level cache. Compact G128 (1 or 3 overlay
//! entries) s4/generic vs v2, and Oq4G256 gate_up for reference.
//!
//!   cargo run --release -p hipfire-rdna --example bench_moe_slots_bw
use hipfire_rdna::{Gpu, GpuTensor, SlotWeights};

/// Experts per call: Flash-Next routes 10 per token.
const NE: usize = 10;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    println!("moe slots on {}", gpu.arch);
    for &(name, m, k) in &[
        ("gate_up", 1280usize, 2560usize),
        ("gate_up", 1024, 2048),
        ("down", 2560, 640),
    ] {
        for &stride in &[68usize, 72] {
            let ng = k / 128;
            let nout = (stride - 66) / 2;
            let bytes = m * ng * stride;
            let mut wb = vec![0u8; bytes];
            for b in wb[..m * ng * 64].iter_mut() {
                *b = rnd() as u8;
            }
            let sb = stride - 64;
            for gi in 0..m * ng {
                let o = m * ng * 64 + gi * sb;
                wb[o..o + 2].copy_from_slice(&0x2000u16.to_le_bytes()); // f16 0.0078
                for e in 0..nout {
                    // Entry 2 repeats entry 1's index sometimes: exercises "later wins".
                    let idx = if e == 2 && gi % 3 == 0 {
                        wb[o + 4]
                    } else {
                        (rnd() % 128) as u8
                    };
                    wb[o + 2 + 2 * e] = idx;
                    wb[o + 3 + 2 * e] = rnd() as u8;
                }
            }
            // BENCH_POOL_MB: a pool past the GPU TLB's reach shows translation cost.
            let pool_mb: usize = std::env::var("BENCH_POOL_MB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(384);
            let n_pool = (pool_mb << 20) / bytes + 8;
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
            for (label, v2, r, h) in [
                ("old", "0", "2", "0"),
                ("v2 r2", "1", "2", "0"),
                ("v2 r4", "1", "4", "0"),
                ("v2h r2", "1", "2", "1"),
            ] {
                std::env::set_var("HIPFIRE_SLOTS_V2", v2);
                std::env::set_var("HIPFIRE_SLOTS_V2_R", r);
                std::env::set_var("HIPFIRE_SLOTS_V2H", h);
                let run = |g: &mut Gpu, p: &[usize; NE]| {
                    let ws: Vec<&GpuTensor> = p.iter().map(|&i| &pool[i]).collect();
                    g.gemv_oq_compact_grouped_slots(
                        SlotWeights::List(&ws),
                        &x,
                        0,
                        &y,
                        m,
                        k,
                        128,
                        stride,
                    )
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
                println!(
                    "  {name} {m}x{k} stride {stride} {label:6}: {us:7.1} us  {:6.1} GB/s",
                    NE as f64 * bytes as f64 / us / 1e3
                );
            }
            let base = &outs[0];
            for (i, o) in outs.iter().enumerate().skip(1) {
                let d = base
                    .iter()
                    .zip(o)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let mx = base.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
                println!("    parity[{i}] max|diff| {d:.2e} (max|y| {mx:.2e})");
            }
            for t in pool {
                let _ = gpu.free_tensor(t);
            }
            let _ = gpu.free_tensor(x);
            let _ = gpu.free_tensor(y);
        }
    }
}
