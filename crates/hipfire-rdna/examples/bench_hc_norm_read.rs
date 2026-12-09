// SPDX-License-Identifier: Apache-2.0
//! `hc_norm_read_rows` at the Flash-Next shape (hc 4 x hidden 2560);
//! `SHAPE=<hc>,<hidden>` for another (Qwen4-35B-A3B: `4,2048`).
//!
//!     bench_hc_norm_read [rows] [iters]
//!
//! Checks the fused read first, against the unfused kernels (grouped RMS norm,
//! FWHT, bf16 narrowing) and host arithmetic for the scale, the inject dots and
//! the owed residual write, then times it.
use hipfire_rdna::{DType, Gpu};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let n = a.first().copied().unwrap_or(2760);
    let iters = a.get(1).copied().unwrap_or(20);
    let (hc, hidden) = match std::env::var("SHAPE") {
        Ok(v) => {
            let d: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect();
            (d[0], d[1])
        }
        Err(_) => (4usize, 2560usize),
    };
    let width = hc * hidden;
    let eps = 1e-6f32;
    let mut gpu = Gpu::init().unwrap();
    let mut s = 1u32;
    let mut r = || {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
        (s >> 8) as f32 / (1u32 << 23) as f32 - 0.5
    };
    let xh: Vec<f32> = (0..n * width).map(|_| r()).collect();
    let wh: Vec<f32> = (0..width).map(|_| 0.1 * r()).collect();
    // Inject weights [width][4] f16, multiples of 1/64 (exact in f16), zero past hc.
    let iwh: Vec<f32> = (0..width * 4)
        .map(|i| {
            let v = (r() * 64.0).round().clamp(-31.0, 31.0) / 64.0;
            if i % 4 < hc && v != 0.0 {
                v
            } else {
                0.0
            }
        })
        .collect();
    let boh: Vec<f32> = (0..n * hidden).map(|_| r()).collect();
    let gh: Vec<f32> = (0..n * hc).map(|_| 1.0 + r()).collect();
    let iw_bytes: Vec<u8> = iwh
        .iter()
        .flat_map(|&v| f16_bits(v).to_le_bytes())
        .collect();

    let x = gpu.upload_f32(&xh, &[n * width]).unwrap();
    let w = gpu.upload_f32(&wh, &[width]).unwrap();
    let iw = gpu.upload_raw(&iw_bytes, &[iw_bytes.len()]).unwrap();
    let bo = gpu.upload_f32(&boh, &[n * hidden]).unwrap();
    let scale = gpu.zeros(&[n * hc], DType::F32).unwrap();
    let x16 = gpu.zeros(&[n * width / 2], DType::F32).unwrap();
    let inj = gpu.upload_f32(&gh, &[n * hc]).unwrap();

    // ── check: owed write, scale, inject dots, rotated bf16 row
    gpu.hc_norm_read_rows(
        &x,
        false,
        &w,
        Some(&iw),
        &scale,
        &x16,
        &inj,
        Some(&bo),
        None,
        hidden,
        hc,
        eps,
        n,
    )
    .unwrap();
    let got_x = gpu.download_f32(&x).unwrap();
    let want_x: Vec<f32> = (0..n * width)
        .map(|i| {
            let (row, c) = (i / width, i % width);
            gh[row * hc + c / hidden].mul_add(boh[row * hidden + c % hidden], xh[i])
        })
        .collect();
    assert!(
        got_x == want_x,
        "owed residual write is not fmaf(gate, block_out, x)"
    );
    let got_scale = gpu.download_f32(&scale).unwrap();
    for (g, sc) in got_scale.iter().enumerate() {
        let ms: f64 = want_x[g * hidden..(g + 1) * hidden]
            .iter()
            .map(|&v| v as f64 * v as f64)
            .sum::<f64>()
            / hidden as f64;
        let want = 1.0 / (ms + eps as f64).sqrt();
        assert!(
            (*sc as f64 - want).abs() <= 1e-5 * want,
            "scale {g}: {sc} vs {want}"
        );
    }
    // The unfused kernels on the updated streams.
    let normed = gpu.zeros(&[n * width], DType::F32).unwrap();
    gpu.hc_grouped_rmsnorm_rows(&x, &w, &normed, hidden as i32, hc as i32, eps, n)
        .unwrap();
    let ref16 = gpu.zeros(&[n * width / 2], DType::F32).unwrap();
    gpu.rotate_x_mq_narrow(&normed, ref16.buf.as_ptr(), width, n, 256, false)
        .unwrap();
    let bf = |t: &hipfire_rdna::GpuTensor, gpu: &mut Gpu| -> Vec<f32> {
        gpu.download_f32(t)
            .unwrap()
            .iter()
            .flat_map(|v| {
                let b = v.to_bits();
                [
                    f32::from_bits((b & 0xffff) << 16),
                    f32::from_bits(b >> 16 << 16),
                ]
            })
            .collect()
    };
    let (got16, want16) = (bf(&x16, &mut gpu), bf(&ref16, &mut gpu));
    let mut differ = 0usize;
    for (a, b) in got16.iter().zip(&want16) {
        // One bf16 unit at most: the scale's summation order differs.
        assert!(
            (a - b).abs() <= b.abs() / 64.0 + 1e-6,
            "rotated row: {a} vs {b}"
        );
        differ += (a != b) as usize;
    }
    let nh = gpu.download_f32(&normed).unwrap();
    let got_inj = gpu.download_f32(&inj).unwrap();
    for (i, got) in got_inj.iter().enumerate() {
        let (row, j) = (i / hc, i % hc);
        let want: f64 = (0..width)
            .map(|c| nh[row * width + c] as f64 * iwh[c * 4 + j] as f64)
            .sum();
        assert!(
            (*got as f64 - want).abs() <= 1e-3 * want.abs().max(1.0),
            "inject {i}: {got} vs {want}"
        );
    }
    println!(
        "check ok: owed write exact, scale, inject dots; rotated bf16 row differs in {differ} of {} values",
        got16.len()
    );

    // ── the routed variant against the kernels it absorbs: moe_shared_gate
    // over the bf16 seed, moe_combine_sorted over f16 expert rows, then the
    // f16-stream read of the combined f32 block. Everything it writes must be
    // byte-identical.
    {
        let k = 8usize;
        let eo_b: Vec<u8> = (0..n * k * hidden)
            .flat_map(|_| f16_bits(r()).to_le_bytes())
            .collect();
        let seed_b: Vec<u8> = (0..n * hidden)
            .flat_map(|_| ((r().to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        // A permutation of the sorted rows (7919 is prime).
        assert!((n * k) % 7919 != 0);
        let inv_b: Vec<u8> = (0..n * k)
            .flat_map(|i| (((i * 7919) % (n * k)) as i32).to_le_bytes())
            .collect();
        let rw: Vec<f32> = (0..n * k).map(|_| 0.125 + 0.1 * r()).collect();
        let sg: Vec<f32> = (0..n).map(|_| 2.0 * r()).collect();
        let eo = gpu.upload_raw(&eo_b, &[eo_b.len()]).unwrap();
        let mut seed = gpu.upload_raw(&seed_b, &[seed_b.len()]).unwrap();
        seed.dtype = DType::BF16;
        let inv = gpu.upload_raw(&inv_b, &[inv_b.len()]).unwrap();
        let rwt = gpu.upload_f32(&rw, &[n * k]).unwrap();
        let sgt = gpu.upload_f32(&sg, &[n]).unwrap();
        let comb = gpu.zeros(&[n * hidden], DType::F32).unwrap();
        gpu.moe_shared_gate_rows(&seed, &sgt, &comb, hidden as i32, n)
            .unwrap();
        gpu.moe_combine_sorted(&comb, &eo, &inv, &rwt, hidden, k, n, true)
            .unwrap();
        let gates: Vec<u8> = gh.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xs = gpu.zeros(&[n * width / 2], DType::F32).unwrap();
        let mut run = |gpu: &mut Gpu, routed: bool| -> [Vec<u8>; 4] {
            gpu.hc_streams_cast(&x, &xs, n * width, true).unwrap();
            gpu.memcpy_htod_auto(&inj.buf, &gates).unwrap();
            gpu.hc_norm_read_rows(
                &xs,
                true,
                &w,
                Some(&iw),
                &scale,
                &x16,
                &inj,
                Some(if routed { &seed } else { &comb }),
                routed.then_some((&sgt, &eo, &inv, &rwt, k)),
                hidden,
                hc,
                eps,
                n,
            )
            .unwrap();
            gpu.device_synchronize().unwrap();
            [
                gpu.download_raw(&xs, n * width * 2).unwrap(),
                gpu.download_raw(&scale, n * hc * 4).unwrap(),
                gpu.download_raw(&x16, n * width * 2).unwrap(),
                gpu.download_raw(&inj, n * hc * 4).unwrap(),
            ]
        };
        let (want, got) = (run(&mut gpu, false), run(&mut gpu, true));
        assert!(
            want == got,
            "routed read differs from shared gate + combine + read"
        );
        println!("check ok: routed read is byte-identical to shared gate + combine + read");
    }

    // ── time: no owed write (it would compound over the iterations)
    // SH=1: time the f16-stream read (x reinterpreted; values are not checked).
    let sh = std::env::var("SH").is_ok();
    let noinj = std::env::var("NOINJ").is_ok();
    let owed = std::env::var("OWED").is_ok();
    let run = |gpu: &mut Gpu| {
        gpu.hc_norm_read_rows(
            &x,
            sh,
            &w,
            (!noinj).then_some(&iw),
            &scale,
            &x16,
            &inj,
            owed.then_some(&bo),
            None,
            hidden,
            hc,
            eps,
            n,
        )
        .unwrap()
    };
    gpu.memcpy_htod_auto(&inj.buf, &vec![0u8; n * hc * 4])
        .unwrap();
    run(&mut gpu);
    gpu.device_synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut gpu);
    }
    gpu.device_synchronize().unwrap();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let bytes = (n * width * 6) as f64;
    println!(
        "rows {n}: {:.3} ms  {:.0} GB/s (x read + bf16 write)",
        dt * 1e3,
        bytes / dt / 1e9
    );
}

/// f32 -> f16 bits for the values above (zero or a normal f16, exact).
fn f16_bits(v: f32) -> u16 {
    if v == 0.0 {
        return 0;
    }
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    sign | ((exp as u32) << 10 | ((b & 0x7f_ffff) >> 13)) as u16
}
