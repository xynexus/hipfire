// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Coarse lm_head scorers on the MTP draft shape [248320 x 2560]: the 2-bit
//! scorer (x-stationary vs one wave per row, HIPFIRE_Q2SYM_XS) against the
//! 4-bit one, for time and 2-bit parity. BENCH_K=2048 for Qwen4-35B-A3B's
//! hidden (the 2-bit sym kernels then both take the one-wave path).
//!
//!   cargo run --release -p hipfire-rdna --example bench_q2sym
use hipfire_rdna::{DType, Gpu};
use std::time::Instant;

fn main() {
    let m = 248320usize;
    let k: usize = std::env::var("BENCH_K").map_or(2560, |v| v.parse().unwrap());
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let w2: Vec<u8> = (0..m * k / 4).map(|_| rnd() as u8).collect();
    let w4: Vec<u8> = (0..m * k / 2).map(|_| rnd() as u8).collect();
    let sc: Vec<f32> = (0..m).map(|_| (rnd() % 1000) as f32 / 1000.0).collect();
    let xv: Vec<f32> = (0..k)
        .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let w2 = gpu.upload_raw(&w2, &[w2.len()]).unwrap();
    let w4 = gpu.upload_raw(&w4, &[w4.len()]).unwrap();
    let sc = gpu.upload_f32(&sc, &[m]).unwrap();
    let x = gpu.upload_f32(&xv, &[k]).unwrap();
    let y = gpu.alloc_tensor(&[m], DType::F32).unwrap();
    let time = |g: &mut Gpu, f: &dyn Fn(&mut Gpu)| {
        f(g);
        let _ = g.download_f32(&y).unwrap();
        let t = Instant::now();
        for _ in 0..50 {
            f(g);
        }
        let _ = g.download_f32(&y).unwrap();
        t.elapsed().as_secs_f64() * 1e6 / 50.0
    };
    let q4 = time(&mut gpu, &|g| {
        g.gemv_q4sym_f32(&w4, &sc, &x, &y, m, k).unwrap()
    });
    std::env::set_var("HIPFIRE_Q2SYM_XS", "0");
    let q2 = time(&mut gpu, &|g| {
        g.gemv_q2sym_f32(&w2, &sc, &x, &y, m, k).unwrap()
    });
    let a = gpu.download_f32(&y).unwrap();
    std::env::set_var("HIPFIRE_Q2SYM_XS", "1");
    let xs = time(&mut gpu, &|g| {
        g.gemv_q2sym_f32(&w2, &sc, &x, &y, m, k).unwrap()
    });
    let b = gpu.download_f32(&y).unwrap();
    let md = a
        .iter()
        .zip(&b)
        .map(|(p, q)| (p - q).abs())
        .fold(0f32, f32::max);
    let mx = a.iter().map(|p| p.abs()).fold(0f32, f32::max);
    let gb = |bytes: usize, us: f64| bytes as f64 / us / 1e3;
    for xs in ["0", "1"] {
        std::env::set_var("HIPFIRE_Q2SYM_XS", xs);
        let us = time(&mut gpu, &|g| {
            g.gemv_q2l_f32(&w2, &sc, &x, &y, m, k).unwrap()
        });
        println!("q2l   XS={xs} {us:8.1} us ({:5.0} GB/s)", gb(m * k / 4, us));
    }
    println!("q4sym      {q4:8.1} us ({:5.0} GB/s)", gb(m * k / 2, q4));
    println!("q2sym      {q2:8.1} us ({:5.0} GB/s)", gb(m * k / 4, q2));
    println!(
        "q2sym xs5  {xs:8.1} us ({:5.0} GB/s)  max|diff| {md:.2e} (max |y| {mx:.1})",
        gb(m * k / 4, xs)
    );
    // Lloyd-grid rows kernel (verify of a speculative chain) against the
    // Lloyd one-row kernel once per row.
    for n in 2..=8usize {
        let xn: Vec<f32> = (0..n * k)
            .map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let xr = gpu.upload_f32(&xn, &[n * k]).unwrap();
        let yr = gpu.alloc_tensor(&[n * m], DType::F32).unwrap();
        let mut md = 0f32;
        for r in 0..n {
            gpu.gemv_q2l_f32(&w2, &sc, &xr.sub_offset(r * k, k), &y, m, k)
                .unwrap();
            let a = gpu.download_f32(&y).unwrap();
            gpu.gemv_q2l_f32_rows(&w2, &sc, &xr, &yr, m, k, n).unwrap();
            let b = gpu.download_f32(&yr).unwrap();
            md = a
                .iter()
                .zip(&b[r * m..(r + 1) * m])
                .map(|(p, q)| (p - q).abs())
                .fold(md, f32::max);
        }
        let us = time(&mut gpu, &|g| {
            g.gemv_q2l_f32_rows(&w2, &sc, &xr, &yr, m, k, n).unwrap()
        });
        println!(
            "q2sym rows={n} {us:8.1} us ({:5.0} GB/s)  max|diff| vs one-row {md:.2e}",
            gb(m * k / 4 * n.div_ceil(4), us)
        );
        gpu.free_tensor(xr).unwrap();
        gpu.free_tensor(yr).unwrap();
    }
}
