// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! hc_read_split_rows (one block per stream) vs hc_read_split_g (one 32-thread
//! block per 256-group, scale left to the consumers) at the Flash-Next shape
//! (hc 4 x 2560), with the previous write applied and inject dots on; parity
//! of the scaled outputs.
//!
//!   cargo run --release -p hipfire-rdna --example bench_hc_read_split
use hipfire_rdna::{DType, Gpu};

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let (hc, group) = (4usize, 2560usize);
    let width = hc * group;
    let ng = group / 256;
    let mut s = 7u32;
    let mut r = || {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
        (s >> 8) as f32 / (1u32 << 23) as f32 - 0.5
    };
    for rows in [1usize, 2, 4] {
        let xv: Vec<f32> = (0..rows * width).map(|_| r()).collect();
        let bov: Vec<f32> = (0..rows * group).map(|_| r()).collect();
        let ipv: Vec<f32> = (0..rows * hc).map(|_| r()).collect();
        let wv: Vec<f32> = (0..width).map(|_| 0.1 * r()).collect();
        let iwv: Vec<u16> = (0..width * 4).map(|_| half_bits(0.05 * r())).collect();
        let iwb: Vec<u8> = iwv.iter().flat_map(|h| h.to_le_bytes()).collect();
        let streams_a = gpu.upload_f32(&xv, &[rows * width]).unwrap();
        let streams_b = gpu.upload_f32(&xv, &[rows * width]).unwrap();
        let bo = gpu.upload_f32(&bov, &[rows * group]).unwrap();
        let ip = gpu.upload_f32(&ipv, &[rows * hc]).unwrap();
        let w = gpu.upload_f32(&wv, &[width]).unwrap();
        let iw = gpu.upload_raw(&iwb, &[iwb.len()]).unwrap();
        let normed = gpu.zeros(&[rows * width], DType::F32).unwrap();
        let xrot = gpu.zeros(&[rows * width], DType::F32).unwrap();
        let inj = gpu.zeros(&[rows * hc * 4], DType::F32).unwrap();
        let normed_g = gpu.zeros(&[rows * width], DType::F32).unwrap();
        let xrot_g = gpu.zeros(&[rows * width], DType::F32).unwrap();
        let part = gpu.zeros(&[rows * hc * ng * 5], DType::F32).unwrap();
        // One application each for parity (the previous write mutates streams).
        gpu.hc_read_split_rows(
            &streams_a,
            Some((&bo, &ip)),
            &w,
            Some(&iw),
            &normed,
            &xrot,
            &inj,
            group,
            hc,
            1e-6,
            rows,
        )
        .unwrap();
        gpu.hc_read_split_g(
            &streams_b,
            Some((&bo, &ip)),
            &w,
            Some(&iw),
            &normed_g,
            &xrot_g,
            &part,
            group,
            hc,
            rows,
        )
        .unwrap();
        gpu.hip.device_synchronize().unwrap();
        let (xa, pg) = (
            gpu.download_f32(&xrot).unwrap(),
            gpu.download_f32(&part).unwrap(),
        );
        let (xg, na, ngd) = (
            gpu.download_f32(&xrot_g).unwrap(),
            gpu.download_f32(&normed).unwrap(),
            gpu.download_f32(&normed_g).unwrap(),
        );
        let mut d = 0.0f32;
        for row in 0..rows {
            for st in 0..hc {
                let ss: f32 = (0..ng).map(|g| pg[((row * hc + st) * ng + g) * 5]).sum();
                let sc = 1.0 / (ss / group as f32 + 1e-6).sqrt();
                for i in 0..group {
                    let o = row * width + st * group + i;
                    d = d
                        .max((xa[o] - xg[o] * sc).abs())
                        .max((na[o] - ngd[o] * sc).abs());
                }
            }
        }
        let n = 2000;
        for (name, g) in [("per-stream", false), ("per-group", true)] {
            let t = std::time::Instant::now();
            for _ in 0..n {
                if g {
                    gpu.hc_read_split_g(
                        &streams_b,
                        None,
                        &w,
                        Some(&iw),
                        &normed_g,
                        &xrot_g,
                        &part,
                        group,
                        hc,
                        rows,
                    )
                    .unwrap();
                } else {
                    gpu.hc_read_split_rows(
                        &streams_a,
                        None,
                        &w,
                        Some(&iw),
                        &normed,
                        &xrot,
                        &inj,
                        group,
                        hc,
                        1e-6,
                        rows,
                    )
                    .unwrap();
                }
            }
            gpu.hip.device_synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!("  rows {rows} {name}: {us:6.2} us");
        }
        println!("    parity max|diff| {d:.2e}");
    }
}

fn half_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}
