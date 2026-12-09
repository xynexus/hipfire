// SPDX-License-Identifier: Apache-2.0
//! `qsa_query_prep` (bf16 q_proj rows -> normed, RoPE'd, FWHT-rotated queries
//! in one launch) checked against the separate passes it replaces, then timed.
//!
//!     bench_qsa_query_prep [rows] [iters]      HEADS=16 NROT=64
use hipfire_rdna::{DType, Gpu};
use std::time::Instant;

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let n = a.first().copied().unwrap_or(2714);
    let iters = a.get(1).copied().unwrap_or(20);
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (nh, hd, n_rot) = (env("HEADS", 16), 256usize, env("NROT", 64));
    let qw = nh * hd;
    let (eps, theta) = (1e-6f32, 10000.0f32);
    let mut gpu = Gpu::init().unwrap();
    let mut s = 1u32;
    let mut r = || {
        s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
        (s >> 8) as f32 / (1u32 << 23) as f32 - 0.5
    };
    // bf16-exact values, so both paths start from the same numbers.
    let qg: Vec<f32> = (0..n * 2 * qw)
        .map(|_| f32::from_bits((4.0 * r()).to_bits() & 0xffff_0000))
        .collect();
    let qg16: Vec<u8> = qg
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let wh: Vec<f32> = (0..hd).map(|_| 0.2 * r()).collect();
    let pos: Vec<u8> = (0..n as i32).flat_map(|p| (p + 7).to_le_bytes()).collect();
    let ctxh: Vec<f32> = (0..n * qw).map(|_| r()).collect();

    let qg_f = gpu.upload_f32(&qg, &[n * 2 * qw]).unwrap();
    let qg_b = gpu.upload_raw(&qg16, &[qg16.len()]).unwrap();
    let w = gpu.upload_f32(&wh, &[hd]).unwrap();
    let p = gpu.upload_raw(&pos, &[pos.len()]).unwrap();
    let ctx = gpu.upload_f32(&ctxh, &[n * qw]).unwrap();
    let z = |gpu: &mut Gpu| gpu.zeros(&[n * qw], DType::F32).unwrap();
    let (query, gate, qn, qr, fused, g_ref, g_new) = (
        z(&mut gpu),
        z(&mut gpu),
        z(&mut gpu),
        z(&mut gpu),
        z(&mut gpu),
        z(&mut gpu),
        z(&mut gpu),
    );
    let diff = |a: &[f32], b: &[f32]| {
        let (mut d, mut m) = (0f32, 0f32);
        for (x, y) in a.iter().zip(b) {
            d = d.max((x - y).abs());
            m = m.max(x.abs());
        }
        (d, m)
    };
    for rot in [false, true] {
        gpu.qsa_split_query_gate_rows(&qg_f, &query, &gate, nh as i32, hd as i32, n)
            .unwrap();
        gpu.rms_norm_heads_shared_w(&query, &w, &qn, hd as i32, (n * nh) as i32, eps)
            .unwrap();
        gpu.rope_partial_interleaved_f32_batched(
            &qn, &qn, &p, nh, 0, hd, n_rot, n_rot, theta, n, 0,
        )
        .unwrap();
        let want = if rot {
            gpu.rotate_x_mq_batched(&qn, &qr, qw, n).unwrap();
            &qr
        } else {
            &qn
        };
        gpu.qsa_query_prep_rows(&qg_b, &w, &p, &fused, nh, hd, n_rot, theta, eps, rot, n)
            .unwrap();
        let (d, m) = diff(
            &gpu.download_f32(want).unwrap(),
            &gpu.download_f32(&fused).unwrap(),
        );
        println!("rot={rot}: max |diff| {d:.3e} (max |ref| {m:.3})");
        assert!(d <= 2e-5 * m.max(1.0), "qsa_query_prep differs");
    }
    gpu.qsa_apply_output_gate(&ctx, &gate, &g_ref, (n * qw) as i32)
        .unwrap();
    gpu.qsa_apply_output_gate_qg(&ctx, &qg_b, &g_new, hd, n * qw)
        .unwrap();
    let (d, _) = diff(
        &gpu.download_f32(&g_ref).unwrap(),
        &gpu.download_f32(&g_new).unwrap(),
    );
    println!("gate: max |diff| {d:.3e}");
    assert!(d == 0.0, "qsa_apply_output_gate_qg differs");

    // The gates that also rotate and narrow for the output projection, against
    // the pair of launches each replaces. bf16 words: (differing, max |delta|).
    let words = |gpu: &Gpu, t: &hipfire_rdna::GpuTensor| -> Vec<u16> {
        gpu.download_raw(t, n * qw * 2)
            .unwrap()
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };
    let delta = |a: &[u16], b: &[u16]| {
        let d = a.iter().zip(b).filter(|(x, y)| x != y);
        (
            d.clone().count(),
            d.map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0),
        )
    };
    let bf = |gpu: &mut Gpu| gpu.zeros(&[n * qw], DType::BF16).unwrap();
    let (r16, f16) = (bf(&mut gpu), bf(&mut gpu));
    gpu.rotate_x_mq_narrow(&g_new, r16.buf.as_ptr(), qw, n, 256, false)
        .unwrap();
    gpu.qsa_gate_rotate_bf16(&ctx, &qg_b, &f16, nh, n).unwrap();
    let (cnt, _) = delta(&words(&gpu, &r16), &words(&gpu, &f16));
    println!("gate+rotate: {cnt} bf16 words differ");
    assert!(cnt == 0, "qsa_gate_rotate_bf16 differs");

    let mut zb = qg_b.sub_offset(0, n * qw);
    zb.dtype = DType::BF16;
    let w128 = gpu.upload_f32(&wh[..128], &[128]).unwrap();
    gpu.gated_norm_sigmoid_f32(&ctx, &zb, &w128, &g_ref, 2 * nh as i32, 128, n as i32, eps)
        .unwrap();
    gpu.rotate_x_mq_narrow(&g_ref, r16.buf.as_ptr(), qw, n, 256, false)
        .unwrap();
    gpu.gdn_gate_norm_rotate_bf16(&ctx, &zb, &w128, &f16, 2 * nh, n, eps)
        .unwrap();
    let (cnt, max) = delta(&words(&gpu, &r16), &words(&gpu, &f16));
    println!(
        "gate norm+rotate: {cnt} of {} bf16 words differ, by at most {max}",
        n * qw
    );
    assert!(cnt == 0, "gdn_gate_norm_rotate_bf16 differs");

    let time = |gpu: &mut Gpu, f: &mut dyn FnMut(&mut Gpu)| {
        f(gpu);
        gpu.device_synchronize().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            f(gpu);
        }
        gpu.device_synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    let sep = time(&mut gpu, &mut |gpu| {
        gpu.qsa_split_query_gate_rows(&qg_f, &query, &gate, nh as i32, hd as i32, n)
            .unwrap();
        gpu.rms_norm_heads_shared_w(&query, &w, &qn, hd as i32, (n * nh) as i32, eps)
            .unwrap();
        gpu.rope_partial_interleaved_f32_batched(
            &qn, &qn, &p, nh, 0, hd, n_rot, n_rot, theta, n, 0,
        )
        .unwrap();
        gpu.rotate_x_mq_batched(&qn, &qr, qw, n).unwrap();
    });
    let one = time(&mut gpu, &mut |gpu| {
        gpu.qsa_query_prep_rows(&qg_b, &w, &p, &fused, nh, hd, n_rot, theta, eps, true, n)
            .unwrap();
    });
    println!("rows {n} heads {nh}: separate {sep:.3} ms, fused {one:.3} ms");
}
