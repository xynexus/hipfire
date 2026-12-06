// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Trellis-4 verify rows (`gemv_qtip4g256_rows_v2_<nr>`), cache-cold: time per
//! weight rows per block (HIPFIRE_QTIP4_ROWS_RPB) at the Flash-Next trunk
//! shapes. The grid is small (m / rpb blocks) and LDS caps blocks per WGP, so
//! the last round of blocks can run a GPU mostly empty.
//!
//!   cargo run --release -p hipfire-rdna --example bench_qtip4_rows_rpb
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
    let rpbs = [64usize, 96, 128, 160, 192, 224, 256, 320, 384];
    println!("rpb: {rpbs:?}");
    for &(m, k) in &[(12288usize, 2560usize), (10240, 2560), (6144, 2560)] {
        let ng = k / 256;
        let qb: Vec<u8> = (0..m * ng)
            .flat_map(|_| {
                let mut g = 0.01f32.to_le_bytes().to_vec();
                g.extend((0..128).map(|_| rnd() as u8));
                g
            })
            .collect();
        let qt: Vec<_> = (0..8)
            .map(|_| gpu.upload_raw(&qb, &[qb.len()]).unwrap())
            .collect();
        let xv: Vec<f32> = (0..8 * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let x = gpu.upload_f32(&xv, &[8 * k]).unwrap();
        let y = gpu.upload_f32(&vec![0.0; 8 * m], &[8 * m]).unwrap();
        for nr in 2..=8usize {
            let mut line = format!("  {m}x{k} nr {nr}:");
            for &rpb in &rpbs {
                std::env::set_var("HIPFIRE_QTIP4_ROWS_RPB", rpb.to_string());
                for i in 0..40 {
                    gpu.gemv_qtip4g256_rows(&qt[i % 8], &x, &y, m, k, nr)
                        .unwrap();
                }
                gpu.hip.device_synchronize().unwrap();
                let n = 300;
                let t = std::time::Instant::now();
                for i in 0..n {
                    gpu.gemv_qtip4g256_rows(&qt[i % 8], &x, &y, m, k, nr)
                        .unwrap();
                }
                gpu.hip.device_synchronize().unwrap();
                line += &format!(" {:6.1}", t.elapsed().as_secs_f64() * 1e6 / n as f64);
            }
            println!("{line}");
        }
        for t in qt {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(y);
    }
}
