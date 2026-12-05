// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Does a verify's repeated experts cost DRAM? 5 rows x top-10 Oq4G256 gate_up
//! (1280x2560) slots from a pool larger than the 32 MB last-level cache:
//! 50 distinct experts, 30 distinct in verify (row-major) order, the same 50
//! slots sorted by expert, and the 30 distinct alone (the dedup floor).
//!
//!   cargo run --release -p hipfire-rdna --example bench_moe_slots_dup
use hipfire_rdna::{Gpu, GpuTensor, SlotWeights};

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let (m, k, rows, topk) = (1280usize, 2560usize, 5usize, 10usize);
    let bytes = m * k / 2 + m * (k / 256) * 4;
    let mut wb = vec![0u8; bytes];
    for b in wb[..m * k / 2].iter_mut() {
        *b = rnd() as u8;
    }
    for g in 0..m * (k / 256) {
        let o = m * k / 2 + g * 4;
        wb[o..o + 4].copy_from_slice(&0.01f32.to_le_bytes());
    }
    let n_pool = (512 << 20) / bytes;
    let pool: Vec<GpuTensor> = (0..n_pool)
        .map(|_| gpu.upload_raw(&wb, &[bytes]).unwrap())
        .collect();
    let ptrs: Vec<u8> = pool
        .iter()
        .flat_map(|t| (t.buf.as_ptr() as u64).to_le_bytes())
        .collect();
    let table = gpu.upload_raw(&ptrs, &[ptrs.len()]).unwrap();
    let xv: Vec<f32> = (0..rows * k)
        .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let x = gpu.upload_f32(&xv, &[rows * k]).unwrap();
    let y = gpu
        .upload_f32(&vec![0.0f32; rows * topk * m], &[rows * topk * m])
        .unwrap();
    // 64 id sets per case so successive calls touch different experts.
    let mut sets: [Vec<Vec<i32>>; 4] = Default::default();
    for _ in 0..64 {
        let mut u: Vec<i32> = Vec::new();
        while u.len() < 50 {
            let e = (rnd() as usize % n_pool) as i32;
            if !u.contains(&e) {
                u.push(e);
            }
        }
        sets[0].push(u.clone());
        // Row 0 takes 10 fresh experts, each later row 5 fresh + 5 already used.
        let mut v = Vec::new();
        let mut fresh = 0;
        for r in 0..rows {
            let mut row: Vec<i32> = Vec::new();
            while row.len() < topk {
                let reuse = r > 0 && row.len() % 2 == 1;
                let e = if reuse {
                    v[rnd() as usize % v.len()]
                } else {
                    fresh += 1;
                    u[fresh - 1]
                };
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            v.extend(row);
        }
        let mut uniq = v.clone();
        uniq.sort();
        uniq.dedup();
        let mut sorted = v.clone();
        sorted.sort();
        sets[1].push(v);
        sets[2].push(sorted);
        sets[3].push(uniq);
    }
    let ids: Vec<Vec<GpuTensor>> = sets
        .iter()
        .map(|c| {
            c.iter()
                .map(|s| {
                    let b: Vec<u8> = s.iter().flat_map(|i| i.to_le_bytes()).collect();
                    gpu.upload_raw(&b, &[b.len()]).unwrap()
                })
                .collect()
        })
        .collect();
    for (ci, label) in ["50 distinct", "verify order", "sorted", "distinct only"]
        .iter()
        .enumerate()
    {
        let run = |g: &mut Gpu, i: usize| {
            let n_slots = sets[ci][i].len();
            g.gemv_oq4_grouped_slots(
                SlotWeights::Table {
                    table: &table,
                    ids: &ids[ci][i],
                    n_slots,
                    x_group: topk,
                },
                &x,
                k,
                &y,
                m,
                k,
                256,
            )
            .unwrap();
        };
        for i in 0..200 {
            run(&mut gpu, i % 64);
        }
        gpu.hip.device_synchronize().unwrap();
        let n = 2000;
        let t = std::time::Instant::now();
        for i in 0..n {
            run(&mut gpu, i % 64);
        }
        gpu.hip.device_synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let slots: usize = sets[ci].iter().map(|s| s.len()).sum::<usize>() / 64;
        let uniq: usize = sets[ci]
            .iter()
            .map(|s| {
                let mut u = s.clone();
                u.sort();
                u.dedup();
                u.len()
            })
            .sum::<usize>()
            / 64;
        println!(
            "  {label:14} {slots} slots ({uniq} distinct): {us:7.1} us  {:6.1} GB/s distinct",
            uniq as f64 * bytes as f64 / us / 1e3
        );
    }
}
