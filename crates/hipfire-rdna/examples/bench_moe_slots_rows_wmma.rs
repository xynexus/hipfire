// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Multi-row verify expert slots (compact G128, table mode): the scalar slot
//! kernel vs the expert-grouped WMMA kernel (`gemm_oqc128_slots_wmma_*`).
//! Rows share experts with probability 0.4, so 4 rows touch ~28 distinct
//! experts (Flash-Next measures ~26.5). Parity is against the scalar kernel.
//!
//!   cargo run --release -p hipfire-rdna --example bench_moe_slots_rows_wmma
use hipfire_rdna::{Gpu, GpuTensor, SlotWeights};

const K_TOP: usize = 10;
const POOL: usize = 128;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    println!("moe slots rows (WMMA grouped) on {}", gpu.arch);
    for &(name, m, k, stride) in &[
        ("gate_up", 1280usize, 2560usize, 72usize),
        ("gate_up", 1280, 2560, 68),
        ("down", 2560, 640, 68),
    ] {
        let ng = k / 128;
        let nout = (stride - 66) / 2;
        let bytes = m * ng * stride;
        let sb = stride - 64;
        let pool: Vec<GpuTensor> = (0..POOL)
            .map(|_| {
                let mut wb = vec![0u8; bytes];
                for b in wb[..m * ng * 64].iter_mut() {
                    *b = rnd() as u8;
                }
                for gi in 0..m * ng {
                    let o = m * ng * 64 + gi * sb;
                    let sc = 0x1c00u16 + (rnd() % 0x800) as u16; // f16 ~0.004-0.008
                    wb[o..o + 2].copy_from_slice(&sc.to_le_bytes());
                    for e in 0..nout {
                        let idx = if e == 2 && gi % 3 == 0 {
                            wb[o + 4]
                        } else {
                            (rnd() % 128) as u8
                        };
                        wb[o + 2 + 2 * e] = idx;
                        wb[o + 3 + 2 * e] = rnd() as u8;
                    }
                }
                gpu.upload_raw(&wb, &[bytes]).unwrap()
            })
            .collect();
        let ptrs: Vec<u8> = pool
            .iter()
            .flat_map(|t| (t.buf.as_ptr() as u64).to_le_bytes())
            .collect();
        let table = gpu.upload_raw(&ptrs, &[ptrs.len()]).unwrap();
        for rows in [2usize, 3, 4, 8] {
            let slots = rows * K_TOP;
            // gate_up: one x per row (x_group = k); down: one per slot.
            let (x_group, nx) = if name == "gate_up" {
                (K_TOP, rows)
            } else {
                (1, slots)
            };
            let xv: Vec<f32> = (0..nx * k)
                .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let x = gpu.upload_f32(&xv, &[nx * k]).unwrap();
            let y = gpu
                .upload_f32(&vec![0.0f32; slots * m], &[slots * m])
                .unwrap();
            let mut distinct = 0usize;
            let sets: Vec<GpuTensor> = (0..32)
                .map(|_| {
                    let mut ids: Vec<i32> = Vec::new();
                    for r in 0..rows {
                        let mut row: Vec<i32> = Vec::new();
                        while row.len() < K_TOP {
                            let e = if r > 0 && rnd() % 10 < 4 {
                                ids[(rnd() as usize) % ids.len()]
                            } else {
                                (rnd() as usize % POOL) as i32
                            };
                            if !row.contains(&e) {
                                row.push(e);
                            }
                        }
                        ids.extend(row);
                    }
                    let mut d = ids.clone();
                    d.sort();
                    d.dedup();
                    distinct += d.len();
                    let b: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                    gpu.upload_raw(&b, &[b.len()]).unwrap()
                })
                .collect();
            let distinct = distinct as f64 / 32.0;
            let mut outs = Vec::new();
            for wmma in [false, true] {
                let run = |g: &mut Gpu, ids: &GpuTensor| {
                    let w = SlotWeights::Table {
                        table: &table,
                        ids,
                        n_slots: slots,
                        x_group,
                    };
                    if !(wmma
                        && g.gemm_oqc128_slots_wmma(w, &x, k, &y, m, k, stride, rows)
                            .unwrap())
                    {
                        g.gemv_oq_compact_grouped_slots(w, &x, k, &y, m, k, 128, stride)
                            .unwrap();
                    }
                };
                gpu.hip.memset(&y.buf, 0, slots * m * 4).ok();
                run(&mut gpu, &sets[0]);
                gpu.hip.device_synchronize().unwrap();
                outs.push(gpu.download_f32(&y).unwrap());
                let n = 2000;
                let t = std::time::Instant::now();
                for i in 0..n {
                    run(&mut gpu, &sets[i % 32]);
                }
                gpu.hip.device_synchronize().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
                println!(
                    "  {name} {m}x{k} stride {stride} rows {rows} ({distinct:.1} experts) {}: {us:7.1} us  {:6.1} GB/s distinct",
                    if wmma { "wmma  " } else { "scalar" },
                    distinct * bytes as f64 / us / 1e3
                );
            }
            let d = outs[0]
                .iter()
                .zip(&outs[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mx = outs[0].iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            println!("    parity max|diff| {d:.2e} (max|y| {mx:.2e})");
            for t in sets {
                let _ = gpu.free_tensor(t);
            }
            let _ = gpu.free_tensor(x);
            let _ = gpu.free_tensor(y);
        }
        for t in pool {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(table);
    }
}
