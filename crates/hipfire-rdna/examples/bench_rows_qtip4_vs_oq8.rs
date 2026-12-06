// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Verify-width (2-8 rows) trunk GEMVs, cache-cold (8 copies rotate past the
//! 32 MB last-level cache): qtip4 rows (f32 x) vs Opus 8-bit rows at A8.
//!
//!   cargo run --release -p hipfire-rdna --example bench_rows_qtip4_vs_oq8
use hipfire_rdna::DType;
use hipfire_rdna::Gpu;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for &(m, k) in &[
        (12288usize, 2560usize),
        (2560, 6144),
        (12288, 2048),
        (8192, 2048),
    ] {
        let ng = k / 256;
        let qb: Vec<u8> = (0..m * ng)
            .flat_map(|_| {
                let mut g = 0.01f32.to_le_bytes().to_vec();
                g.extend((0..128).map(|_| rnd() as u8));
                g
            })
            .collect();
        let mut ob: Vec<u8> = (0..m * k).map(|_| rnd() as u8).collect();
        for _ in 0..m * ng {
            ob.extend(0.01f32.to_le_bytes());
        }
        let qt: Vec<_> = (0..8)
            .map(|_| gpu.upload_raw(&qb, &[qb.len()]).unwrap())
            .collect();
        let ot: Vec<_> = (0..8)
            .map(|_| gpu.upload_raw(&ob, &[ob.len()]).unwrap())
            .collect();
        let xv: Vec<f32> = (0..8 * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[8 * k]).unwrap();
        let xq = gpu.alloc_tensor(&[8 * k], DType::Raw).unwrap();
        let xs = gpu.alloc_tensor(&[8 * ng], DType::F32).unwrap();
        gpu.quantize_act_oq8(&x, &xq, &xs, 8, k, 256).unwrap();
        let y = gpu.alloc_tensor(&[8 * m], DType::F32).unwrap();
        for nr in [2usize, 3, 5, 8] {
            let mut t_ = [0.0f64; 3];
            let mut outs = Vec::new();
            for (which, tt) in t_.iter_mut().enumerate() {
                std::env::set_var("HIPFIRE_QTIP4_ROWS_V2", if which == 0 { "0" } else { "1" });
                let run = |g: &mut Gpu, i: usize| {
                    if which < 2 {
                        g.gemv_qtip4g256_rows(&qt[i % 8], &x, &y, m, k, nr).unwrap();
                    } else {
                        let ws = ot[i % 8].sub_offset(m * k, m * ng * 4);
                        g.gemv_oq8_rows_a8(&ot[i % 8], &ws, &xq, &xs, &y, m, k, nr)
                            .unwrap();
                    }
                };
                run(&mut gpu, 0);
                gpu.hip.device_synchronize().unwrap();
                outs.push(gpu.download_f32(&y).unwrap()[..nr * m].to_vec());
                for i in 0..50 {
                    run(&mut gpu, i);
                }
                gpu.hip.device_synchronize().unwrap();
                let n = 400;
                let t = std::time::Instant::now();
                for i in 0..n {
                    run(&mut gpu, i);
                }
                gpu.hip.device_synchronize().unwrap();
                *tt = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            }
            let d = outs[0]
                .iter()
                .zip(&outs[1])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mx = outs[0].iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            println!(
                "  {m}x{k} nr {nr}: qtip4 v1 {:6.1} us  v2 {:6.1} us ({:5.1} GB/s, max|diff| {d:.1e} of {mx:.1e})   oq8 a8 {:6.1} us",
                t_[0],
                t_[1],
                qb.len() as f64 / t_[1] / 1e3,
                t_[2]
            );
        }
    }
}
