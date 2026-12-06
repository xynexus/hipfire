// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Oq8 expert slot GEMV (`gemv_oq8_grouped_slots`, 8 experts a launch) against
//! eight single-expert `gemv_oq8_grouped` calls: parity and time, on the MTP
//! heads' expert shapes (Flash-Next 2560/640, Qwen4-35B-A3B 2048/512).
//!
//!   cargo run --release -p hipfire-rdna --example bench_oq8_slots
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
    for &(name, m, k, g) in &[
        ("fn gate_up", 1280usize, 2560usize, 256usize),
        ("fn down", 2560, 640, 128),
        ("q4 gate_up", 1024, 2048, 256),
        ("q4 down", 2048, 512, 256),
    ] {
        let ng = k / g;
        let ws: Vec<GpuTensor> = (0..NE)
            .map(|_| {
                let mut b: Vec<u8> = (0..m * k).map(|_| rnd() as u8).collect();
                for _ in 0..m * ng {
                    b.extend_from_slice(&((rnd() % 1000) as f32 / 1e5 + 1e-3).to_le_bytes());
                }
                gpu.upload_raw(&b, &[b.len()]).unwrap()
            })
            .collect();
        let xv: Vec<f32> = (0..k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[k]).unwrap();
        let y1 = gpu.zeros(&[NE * m], hipfire_rdna::DType::F32).unwrap();
        let y2 = gpu.zeros(&[NE * m], hipfire_rdna::DType::F32).unwrap();
        let single = |gpu: &mut Gpu| {
            for (s, w) in ws.iter().enumerate() {
                let (wi, sc) = (w.sub_offset(0, m * k), w.sub_offset(m * k, m * ng * 4));
                gpu.gemv_oq8_grouped(&wi, &sc, &x, &y1.sub_offset(s * m, m), m, k, g)
                    .unwrap();
            }
        };
        let refs: Vec<&GpuTensor> = ws.iter().collect();
        let slots = |gpu: &mut Gpu| {
            gpu.gemv_oq8_grouped_slots(SlotWeights::List(&refs), &x, 0, &y2, m, k, g)
                .unwrap();
        };
        single(&mut gpu);
        slots(&mut gpu);
        let (a, b) = (
            gpu.download_f32(&y1).unwrap(),
            gpu.download_f32(&y2).unwrap(),
        );
        let mx = a.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = a
            .iter()
            .zip(&b)
            .map(|(p, q)| (p - q).abs())
            .fold(0.0f32, f32::max);
        let mut t = [0.0f64; 2];
        for (i, f) in [&single as &dyn Fn(&mut Gpu), &slots].iter().enumerate() {
            for _ in 0..50 {
                f(&mut gpu);
            }
            gpu.hip.device_synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..500 {
                f(&mut gpu);
            }
            gpu.hip.device_synchronize().unwrap();
            t[i] = t0.elapsed().as_secs_f64() * 1e6 / 500.0;
        }
        println!(
            "{name} {m}x{k} G{g}: 8 x single {:6.1} us, slots {:6.1} us; max|diff| {d:.2e} (max|y| {mx:.2e})",
            t[0], t[1]
        );
        assert!(
            d <= 1e-4 * mx,
            "{name}: slots disagree with gemv_oq8_grouped"
        );
    }
}
