// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Chunked WMMA DeltaNet (`gated_delta_net_f32_chunk_wmma`) against the serial
//! f32 kernel at Qwen3.8-27B shapes (48 value heads, 16 key heads, d=128),
//! plus a timing comparison. The WMMA kernel normalizes raw q/k itself; the
//! serial reference gets host-normalized, repeat-interleaved q/k.
//!
//! ENV: GDN_TOKENS (default 2048), GDN_ITERS (default 10).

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

fn rel_l2(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x - *y) as f64;
        num += d * d;
        den += (*y as f64) * (*y as f64);
        mx = mx.max(d.abs());
    }
    ((num / den.max(1e-30)).sqrt(), mx)
}

fn main() {
    let mut gpu = Gpu::init().expect("gpu");
    let (nh, kh, hd) = (48usize, 16usize, 128usize);
    let n: usize = std::env::var("GDN_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048);
    let iters: usize = std::env::var("GDN_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let (eps, q_scale) = (1e-6f32, 1.0 / (hd as f32).sqrt());
    println!(
        "chunked WMMA DeltaNet on {}: tokens={n} heads={nh}/{kh}",
        gpu.arch
    );

    let mut r = Rng(0x9e3779b97f4a7c15);
    let qr: Vec<f32> = (0..n * kh * hd).map(|_| r.n()).collect();
    let kr: Vec<f32> = (0..n * kh * hd).map(|_| r.n()).collect();
    let v: Vec<f32> = (0..n * nh * hd).map(|_| r.n()).collect();
    // log-gate: mostly slow decay with some fast-forgetting heads/tokens.
    let gate: Vec<f32> = (0..n * nh).map(|_| -(r.u().powi(3) * 3.0 + 1e-3)).collect();
    let beta: Vec<f32> = (0..n * nh).map(|_| r.u()).collect();
    let s0: Vec<f32> = (0..nh * hd * hd).map(|_| r.n() * 0.05).collect();

    // Host normalize + interleave for the reference.
    let mut qn = vec![0f32; n * nh * hd];
    let mut kn = vec![0f32; n * nh * hd];
    for t in 0..n {
        for h in 0..kh {
            let b = (t * kh + h) * hd;
            let sq: f32 = qr[b..b + hd].iter().map(|x| x * x).sum();
            let sk: f32 = kr[b..b + hd].iter().map(|x| x * x).sum();
            let (iq, ik) = (1.0 / (sq + eps).sqrt(), 1.0 / (sk + eps).sqrt());
            for rr in 0..nh / kh {
                let o = (t * nh + h * (nh / kh) + rr) * hd;
                for i in 0..hd {
                    qn[o + i] = qr[b + i] * iq * q_scale;
                    kn[o + i] = kr[b + i] * ik;
                }
            }
        }
    }

    let up = |g: &mut Gpu, x: &[f32]| g.upload_f32(x, &[x.len()]).expect("upload");
    let (dqr, dkr, dqn, dkn) = (
        up(&mut gpu, &qr),
        up(&mut gpu, &kr),
        up(&mut gpu, &qn),
        up(&mut gpu, &kn),
    );
    let (dv, dg, db) = (up(&mut gpu, &v), up(&mut gpu, &gate), up(&mut gpu, &beta));
    let s_ref = up(&mut gpu, &s0);
    let s_w = up(&mut gpu, &s0);
    let o_ref = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
    let o_w = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();

    gpu.gated_delta_net_f32(&dqn, &dkn, &dv, &dg, &db, &s_ref, &o_ref, n, nh, hd)
        .unwrap();
    let ran = gpu
        .gated_delta_net_f32_chunk_wmma(
            &dqr, &dkr, &dv, &dg, &db, &s_w, &o_w, n, nh, kh, true, q_scale, eps, None,
        )
        .unwrap();
    assert!(ran, "WMMA kernel not available on this arch");
    gpu.device_synchronize().unwrap();
    let (or_, ow) = (
        gpu.download_f32(&o_ref).unwrap(),
        gpu.download_f32(&o_w).unwrap(),
    );
    let (sr, sw) = (
        gpu.download_f32(&s_ref).unwrap(),
        gpu.download_f32(&s_w).unwrap(),
    );
    let (eo, mo) = rel_l2(&ow, &or_);
    let (es, ms) = rel_l2(&sw, &sr);
    let bad = ow.iter().chain(&sw).any(|x| !x.is_finite());
    println!("  out   rel_l2 {eo:.3e}  max_abs {mo:.3e}");
    println!("  state rel_l2 {es:.3e}  max_abs {ms:.3e}");
    // Prenormalized input path (normalize=false, interleaved heads) must agree too.
    let s_w2 = up(&mut gpu, &s0);
    gpu.gated_delta_net_f32_chunk_wmma(
        &dqn, &dkn, &dv, &dg, &db, &s_w2, &o_w, n, nh, nh, false, 1.0, eps, None,
    )
    .unwrap();
    let (eo2, _) = rel_l2(&gpu.download_f32(&o_w).unwrap(), &or_);
    println!("  prenormalized out rel_l2 {eo2:.3e}");
    // Fused gated norm against gated_norm_f32 over the serial output.
    let z: Vec<f32> = (0..n * nh * hd).map(|_| r.n()).collect();
    let nw: Vec<f32> = (0..hd).map(|_| 1.0 + 0.1 * r.n()).collect();
    let (dz, dnw) = (up(&mut gpu, &z), up(&mut gpu, &nw));
    let n_ref = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
    let n_w = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
    gpu.gated_norm_f32_batched(&o_ref, &dz, &dnw, &n_ref, nh, hd, 1e-6, n)
        .unwrap();
    let s_w3 = up(&mut gpu, &s0);
    gpu.gated_delta_net_f32_chunk_wmma(
        &dqr,
        &dkr,
        &dv,
        &dg,
        &db,
        &s_w3,
        &o_w,
        n,
        nh,
        kh,
        true,
        q_scale,
        eps,
        Some((&dz, &dnw, 1e-6, &n_w)),
    )
    .unwrap();
    let (en, _) = rel_l2(
        &gpu.download_f32(&n_w).unwrap(),
        &gpu.download_f32(&n_ref).unwrap(),
    );
    println!("  fused gated norm rel_l2 {en:.3e}");
    let pass = !bad && eo < 1e-2 && es < 1e-2 && eo2 < 1e-2 && en < 1e-2;
    println!("  {}", if pass { "PASS" } else { "FAIL" });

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
    let ms_ref = time(&mut gpu, &mut |g| {
        g.gated_delta_net_f32(&dqn, &dkn, &dv, &dg, &db, &s_ref, &o_ref, n, nh, hd)
            .unwrap()
    });
    let ms_w = time(&mut gpu, &mut |g| {
        g.gated_delta_net_f32_chunk_wmma(
            &dqr, &dkr, &dv, &dg, &db, &s_w, &o_w, n, nh, kh, true, q_scale, eps, None,
        )
        .unwrap();
    });
    println!(
        "  serial {ms_ref:.3} ms   wmma {ms_w:.3} ms   ({:.1}x)",
        ms_ref / ms_w
    );
    if !pass {
        std::process::exit(1);
    }
}
