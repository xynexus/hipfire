// SPDX-License-Identifier: Apache-2.0
//! hipBLASLt bf16 GEMM through hip_bridge::HipblasLt: f32 vs bf16 output at
//! the Qwen3.8-27B prefill shapes. Row-major Y[N,M] = X[N,K] . W[M,K]^T.
use hip_bridge::{HipDataType, HipblasLt};
use hipfire_rdna::Gpu;
use std::time::Instant;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let lt = HipblasLt::load().expect("hipblaslt");
    // SHAPES=<m>,<k>[;...] and NS=<n>[,...] replace the 27B table; F16=1 runs
    // f16 operands and output; ALL=1 prints every candidate.
    let nums =
        |v: &str| -> Vec<usize> { v.split(',').map(|t| t.trim().parse().unwrap()).collect() };
    let shapes: Vec<(String, usize, usize)> = match std::env::var("SHAPES") {
        Ok(v) => v
            .split(';')
            .map(|s| (s.to_string(), nums(s)[0], nums(s)[1]))
            .collect(),
        Err(_) => [
            ("gate+up", 34816usize, 5120usize),
            ("down", 5120, 17408),
            ("dn qkvz", 16384, 5120),
            ("out proj", 5120, 6144),
        ]
        .map(|(l, m, k)| (l.to_string(), m, k))
        .to_vec(),
    };
    let ns = std::env::var("NS").map_or(vec![512usize, 2048, 8192], |v| nums(&v));
    let ab = if std::env::var("F16").is_ok() {
        HipDataType::F16
    } else {
        HipDataType::Bf16
    };
    for (label, m, k) in shapes {
        for &n in &ns {
            let w = gpu.hip.malloc(m * k * 2).unwrap();
            let x = gpu.hip.malloc(n * k * 2).unwrap();
            let y = gpu.hip.malloc(n * m * 4).unwrap();
            let rnd = |len: usize, seed: u32| -> Vec<u8> {
                let mut st = seed;
                (0..len)
                    .flat_map(|_| {
                        st = st.wrapping_mul(1_103_515_245).wrapping_add(12345);
                        let v = ((st >> 8) as f32 / 16_777_216.0 - 0.5) * 0.1;
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect()
            };
            gpu.hip.memcpy_htod(&w, &rnd(m * k, 7)).unwrap();
            gpu.hip.memcpy_htod(&x, &rnd(n * k, 9)).unwrap();
            let mut row = format!("{label:<9} N={n:<5}");
            let tuned = unsafe {
                lt.tune(
                    true,
                    false,
                    m,
                    n,
                    k,
                    w.as_ptr(),
                    k,
                    x.as_ptr(),
                    k,
                    ab,
                    y.as_ptr(),
                    m,
                    ab,
                    false,
                    std::ptr::null_mut(),
                    5,
                    || {
                        gpu.hip.device_synchronize().unwrap();
                    },
                )
                .unwrap()
            };
            let fl = 2.0 * (m * n * k) as f64 / 1e9;
            let best = tuned
                .iter()
                .cloned()
                .fold((0, f64::MAX), |a, b| if b.1 < a.1 { b } else { a });
            row += &format!(
                "  cands={} default {:.1} TF best#{} {:.1} TF |",
                tuned.len(),
                fl / tuned[0].1,
                best.0,
                fl / best.1
            );
            if std::env::var("ALL").is_ok() {
                for (i, ms) in &tuned {
                    row += &format!(" #{i} {:.1}", fl / ms);
                }
            }
            for dt in [ab] {
                let run = |gpu: &mut Gpu| unsafe {
                    lt.matmul(
                        true,
                        false,
                        m,
                        n,
                        k,
                        w.as_ptr(),
                        k,
                        x.as_ptr(),
                        k,
                        ab,
                        y.as_ptr(),
                        m,
                        dt,
                        false,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    gpu.device_synchronize().unwrap();
                };
                for _ in 0..3 {
                    run(&mut gpu);
                }
                let mut ts: Vec<f64> = (0..10)
                    .map(|_| {
                        let t = Instant::now();
                        run(&mut gpu);
                        t.elapsed().as_secs_f64() * 1e3
                    })
                    .collect();
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let ms = ts[5];
                row += &format!(
                    "  {:?}: {ms:7.2} ms {:5.1} TF",
                    dt,
                    2.0 * (m * n * k) as f64 / ms / 1e9
                );
            }
            println!("{row}");
        }
    }
}
