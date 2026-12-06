// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Decode bandwidth of `gemv_qtip4g256` (132 B / 256 weights) at trunk shapes.
//!
//!   cargo run --release -p hipfire-rdna --example bench_gemv_qtip4_bw [M K]...
use hipfire_rdna::Gpu;

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|s| s.parse().ok())
        .collect();
    let shapes: Vec<(usize, usize)> = if args.len() >= 2 {
        args.chunks_exact(2).map(|c| (c[0], c[1])).collect()
    } else {
        vec![(10240, 2560), (6144, 2560), (12288, 2560), (2560, 8192)]
    };
    let mut gpu = Gpu::init().unwrap();
    println!("gemv_qtip4g256 on {}", gpu.arch);
    for (m, k) in shapes {
        let mut outs: Vec<Vec<f32>> = Vec::new();
        let mut keep: Option<(Vec<u8>, Vec<f32>)> = None;
        for lut in ["2", "3", "4"] {
            std::env::set_var("HIPFIRE_QTIP4_LUT", lut);
            let bytes = m * (k / 256) * 132;
            // Pseudo-random symbols, unit scales: exercises the decode for parity.
            let mut st = 0x9E3779B97F4A7C15u64;
            let mut rnd = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                st
            };
            let mut wb: Vec<u8> = (0..bytes).map(|_| rnd() as u8).collect();
            for g in 0..bytes / 132 {
                wb[g * 132..g * 132 + 4].copy_from_slice(&(0.01f32).to_le_bytes());
            }
            // Enough copies to exceed the 32 MB last-level cache, cycled per call,
            // so the number is the cache-cold decode a real token sees.
            let copies = (256 << 20) / bytes + 1;
            let ws: Vec<_> = (0..copies)
                .map(|_| gpu.upload_raw(&wb, &[bytes]).unwrap())
                .collect();
            let w = &ws[0];
            let xv: Vec<f32> = (0..k)
                .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let x = gpu.upload_f32(&xv, &[k]).unwrap();
            let y = gpu.upload_f32(&vec![0.0f32; m], &[m]).unwrap();
            for _ in 0..500 {
                gpu.gemv_qtip4g256(w, &x, &y, m, k).unwrap();
            }
            gpu.hip.device_synchronize().unwrap();
            let n = 3000;
            let t = std::time::Instant::now();
            for i in 0..n {
                gpu.gemv_qtip4g256(&ws[i % copies], &x, &y, m, k).unwrap();
            }
            gpu.hip.device_synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!(
                "  lut={lut} {m}x{k}: {us:8.1} us  {:6.1} GB/s",
                bytes as f64 / us / 1e3
            );

            gpu.gemv_qtip4g256(w, &x, &y, m, k).unwrap();
            outs.push(gpu.download_f32(&y).unwrap());
            keep = Some((wb.clone(), xv.clone()));
            for w in ws {
                let _ = gpu.free_tensor(w);
            }
            let _ = gpu.free_tensor(x);
            let _ = gpu.free_tensor(y);
        }
        // Rows kernel: 3 rows (x, 2x, -x) must equal 3 single GEMVs.
        {
            let (wb, xv) = keep.take().unwrap();
            let bytes = wb.len();
            let w = gpu.upload_raw(&wb, &[bytes]).unwrap();
            let x3v: Vec<f32> = xv
                .iter()
                .copied()
                .chain(xv.iter().map(|v| 2.0 * v))
                .chain(xv.iter().map(|v| -v))
                .collect();
            let x3 = gpu.upload_f32(&x3v, &[3 * k]).unwrap();
            let y3 = gpu.upload_f32(&vec![0.0f32; 3 * m], &[3 * m]).unwrap();
            gpu.gemv_qtip4g256_rows(&w, &x3, &y3, m, k, 3).unwrap();
            let r = gpu.download_f32(&y3).unwrap();
            let b = &outs[1];
            let mut d = 0.0f32;
            for i in 0..m {
                d = d
                    .max((r[i] - b[i]).abs())
                    .max((r[m + i] - 2.0 * b[i]).abs())
                    .max((r[2 * m + i] + b[i]).abs());
            }
            println!("    rows(3) parity: max|diff| {d:.3e}");
            for t in [w, x3, y3] {
                let _ = gpu.free_tensor(t);
            }
        }
        // Reference: the 8-bit trunk's decode GEMV (int8 [M*K] + f32 scales [M*K/256]).
        {
            let bytes8 = m * k + m * (k / 256) * 4;
            let copies = (256 << 20) / bytes8 + 1;
            let ws: Vec<_> = (0..copies)
                .map(|_| gpu.upload_raw(&vec![1u8; bytes8], &[bytes8]).unwrap())
                .collect();
            let x = gpu.upload_f32(&vec![0.5f32; k], &[k]).unwrap();
            let y = gpu.upload_f32(&vec![0.0f32; m], &[m]).unwrap();
            let run = |g: &mut Gpu, w: &hipfire_rdna::GpuTensor| {
                let s = w.sub_offset(m * k, m * (k / 256) * 4);
                g.gemv_oq8_grouped(w, &s, &x, &y, m, k, 256).unwrap();
            };
            for i in 0..500 {
                run(&mut gpu, &ws[i % copies]);
            }
            gpu.hip.device_synchronize().unwrap();
            let n = 3000;
            let t = std::time::Instant::now();
            for i in 0..n {
                run(&mut gpu, &ws[i % copies]);
            }
            gpu.hip.device_synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!(
                "  oq8   {m}x{k}: {us:8.1} us  {:6.1} GB/s  (qtip4 needs < {:.1} us to win)",
                bytes8 as f64 / us / 1e3,
                us
            );
            for w in ws {
                let _ = gpu.free_tensor(w);
            }
            let _ = gpu.free_tensor(x);
            let _ = gpu.free_tensor(y);
        }
        let a = &outs[0];
        let maxa = a.iter().map(|p| p.abs()).fold(0.0f32, f32::max);
        for (i, b) in outs.iter().enumerate().skip(1) {
            let maxd = a
                .iter()
                .zip(b)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            println!(
                "    parity v{} vs v2: max|diff| {maxd:.3e}  (max|y| {maxa:.3e})",
                i + 2
            );
        }
    }
}
