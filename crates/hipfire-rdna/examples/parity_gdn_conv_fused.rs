// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! `gated_delta_net_chunk_wmma_conv_bf16` (conv folded into the recurrence)
//! against the two kernels it replaces -- `conv1d_silu_split_f32_n_opts` on
//! the bf16 input, then `gated_delta_net_f32_chunk_wmma` -- at Qwen4-35B-A3B
//! shapes (32 value heads, 16 key heads, d=128). Output and recurrent
//! state must agree and the conv state be identical; then times both.
//!
//! ENV: GDN_TOKENS (default 2723), GDN_ITERS (default 20).

use hipfire_rdna::{DType, Gpu};

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn n(&mut self) -> f32 {
        (-2.0 * self.u().ln()).sqrt() * (std::f32::consts::TAU * self.u()).cos()
    }
}

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

fn main() {
    let mut gpu = Gpu::init().expect("gpu");
    let (nh, kh, hd) = (env("GDN_HEADS", 32), env("GDN_KHEADS", 16), 128usize);
    let (n, iters) = (env("GDN_TOKENS", 2723), env("GDN_ITERS", 20));
    let (kd, vd) = (kh * hd, nh * hd);
    let nc = 2 * kd + vd;
    let (eps, q_scale) = (1e-6f32, 1.0 / (hd as f32).sqrt());
    let mut r = Rng(0x9e3779b97f4a7c15);
    let qkv: Vec<u8> = (0..n * nc)
        .flat_map(|_| ((r.n().to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let cw: Vec<f32> = (0..nc * 4).map(|_| r.n() * 0.5).collect();
    let cs: Vec<f32> = (0..nc * 3).map(|_| r.n()).collect();
    let gate: Vec<f32> = (0..n * nh).map(|_| -(r.u().powi(3) * 3.0 + 1e-3)).collect();
    let beta: Vec<f32> = (0..n * nh).map(|_| r.u()).collect();
    let s0: Vec<f32> = (0..nh * hd * hd).map(|_| r.n() * 0.05).collect();

    let mut x = gpu.upload_raw(&qkv, &[n * nc]).unwrap();
    x.dtype = DType::BF16;
    let up = |g: &mut Gpu, v: &[f32]| g.upload_f32(v, &[v.len()]).unwrap();
    let (dcw, dg, db) = (up(&mut gpu, &cw), up(&mut gpu, &gate), up(&mut gpu, &beta));
    let (cs_a, cs_b, s_a, s_b) = (
        up(&mut gpu, &cs),
        up(&mut gpu, &cs),
        up(&mut gpu, &s0),
        up(&mut gpu, &s0),
    );
    let f32t = |g: &mut Gpu, len: usize| g.alloc_tensor(&[len], DType::F32).unwrap();
    let (q, k, v) = (
        f32t(&mut gpu, n * kd),
        f32t(&mut gpu, n * kd),
        f32t(&mut gpu, n * vd),
    );
    let (o_a, o_b) = (f32t(&mut gpu, n * vd), f32t(&mut gpu, n * vd));

    let two = |gpu: &mut Gpu, cs: &_, s: &_, o: &_| {
        gpu.conv1d_silu_split_f32_n_opts(&q, &k, &v, &x, &dcw, cs, kd, vd, n, None)
            .unwrap();
        assert!(gpu
            .gated_delta_net_f32_chunk_wmma(
                &q, &k, &v, &dg, &db, s, o, n, nh, kh, true, q_scale, eps, None
            )
            .unwrap());
    };
    let fused = |gpu: &mut Gpu, cs: &_, s: &_, o: &_| {
        assert!(gpu
            .gated_delta_net_chunk_wmma_conv_bf16(
                &x, &dcw, cs, &dg, &db, s, o, n, nh, kh, q_scale, eps
            )
            .unwrap());
    };
    two(&mut gpu, &cs_a, &s_a, &o_a);
    fused(&mut gpu, &cs_b, &s_b, &o_b);
    gpu.device_synchronize().unwrap();
    // Largest difference over the reference's rms.
    let diff = |a: &_, b: &_| -> f64 {
        let (a, b) = (gpu.download_f32(a).unwrap(), gpu.download_f32(b).unwrap());
        let rms = (a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        a.iter().zip(&b).fold(0.0, |m: f64, (x, y)| {
            let d = (*x as f64 - *y as f64).abs();
            if d.is_nan() {
                f64::INFINITY
            } else {
                m.max(d)
            }
        }) / rms
    };
    // FNV-1a of the two-kernel output: pins the plain kernel's bits when the
    // shared recurrence code changes.
    let fnv = |v: &[f32]| {
        v.iter().fold(0xcbf29ce484222325u64, |h, x| {
            (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)
        })
    };
    println!(
        "reference fingerprint: out {:016x} state {:016x}",
        fnv(&gpu.download_f32(&o_a).unwrap()),
        fnv(&gpu.download_f32(&s_a).unwrap())
    );
    let (d_o, d_s, d_c) = (diff(&o_a, &o_b), diff(&s_a, &s_b), diff(&cs_a, &cs_b));
    println!("max difference / rms: out {d_o:.2e}  state {d_s:.2e}  conv state {d_c:.2e}");

    let time = |gpu: &mut Gpu, f: &mut dyn FnMut(&mut Gpu)| {
        f(gpu);
        gpu.device_synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            f(gpu);
        }
        gpu.device_synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    let ta = time(&mut gpu, &mut |g| two(g, &cs_a, &s_a, &o_a));
    let tb = time(&mut gpu, &mut |g| fused(g, &cs_b, &s_b, &o_b));
    println!("tokens {n}: conv + recurrence {ta:.3} ms, fused {tb:.3} ms");
    assert!(d_o < 1e-2 && d_s < 1e-2 && d_c == 0.0, "disagree");
}
