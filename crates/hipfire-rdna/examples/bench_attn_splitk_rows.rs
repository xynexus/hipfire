// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! Verify-row QSA attention (head_dim 256): `attention_slots_splitk_rows` (every
//! causal row in one launch) against `attention_slots_splitk` once per row, for
//! parity and time.
//!
//!   cargo run --release -p hipfire-rdna --example bench_attn_splitk_rows
use hipfire_rdna::DType;
use hipfire_rdna::Gpu;
use std::time::Instant;

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let mut st = 0x9E3779B97F4A7C15u64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st % 2001) as f32 / 1000.0 - 1.0
    };
    let (nh, nkv, hd) = (24usize, 4usize, 256usize);
    // SPARSE=<prefix>,<rows>: the last <rows> query rows of a <prefix>-key causal
    // prompt (16/2 heads) under a ratio-4 indexer mask selecting 512 blocks a
    // row (budget 2048), the row-sparse kernel against the 16-row kernel.
    if let Ok(p) = std::env::var("SPARSE") {
        let a: Vec<usize> = p.split(',').map(|v| v.parse().unwrap()).collect();
        let (l, n, nh, nkv) = (a[0], a[1], *a.get(2).unwrap_or(&16), 2usize);
        let kv: Vec<f32> = (0..nkv * l * hd).map(|_| rnd()).collect();
        let vv: Vec<f32> = (0..nkv * l * hd).map(|_| rnd()).collect();
        let qv: Vec<f32> = (0..n * nh * hd).map(|_| 2.0 * rnd()).collect();
        let k = gpu.upload_f32(&kv, &[kv.len()]).unwrap();
        let v = gpu.upload_f32(&vv, &[vv.len()]).unwrap();
        let q = gpu.upload_f32(&qv, &[qv.len()]).unwrap();
        let k16 = gpu.alloc_tensor(&[nkv * l * hd / 2], DType::F32).unwrap();
        let v16 = gpu
            .alloc_tensor(&[nkv * l.div_ceil(16) * 16 * hd / 2], DType::F32)
            .unwrap();
        gpu.convert_f32_to_f16_into(&k, &k16, nkv * l * hd).unwrap();
        gpu.qsa_v_tiles_f16(&v, &v16, nkv, l).unwrap();
        let (ratio, topk) = (4usize, 512usize);
        let words = (l / ratio).div_ceil(32).max(1);
        // Per row: the top-k of a smooth random score over its full blocks
        // (neighbouring rows pick similar blocks, as the indexer does).
        let mut mbits = vec![0u32; n * words];
        let base: Vec<f32> = (0..l / ratio).map(|_| rnd()).collect();
        for r in 0..n {
            let full = (l - n + r + 1) / ratio;
            let mut sc: Vec<(f32, usize)> = (0..full).map(|b| (base[b] + 0.3 * rnd(), b)).collect();
            sc.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
            for &(_, b) in sc.iter().take(topk) {
                mbits[r * words + b / 32] |= 1 << (b % 32);
            }
        }
        let mf: Vec<f32> = mbits.iter().map(|&u| f32::from_bits(u)).collect();
        let mask = gpu.upload_f32(&mf, &[mf.len()]).unwrap();
        let sel = Some((&mask, words, ratio));
        let o_d = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
        let o_s = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
        let mut time = |g: &mut Gpu, o: &hipfire_rdna::GpuTensor, dense: bool| {
            if dense {
                std::env::set_var("HIPFIRE_QSA_PREFILL_DENSE", "1");
            } else {
                std::env::remove_var("HIPFIRE_QSA_PREFILL_DENSE");
            }
            g.attention_qsa_prefill_wmma(&q, &k16, &v16, o, n, l, nh, nkv, l - n, sel)
                .unwrap();
            g.device_synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..10 {
                g.attention_qsa_prefill_wmma(&q, &k16, &v16, o, n, l, nh, nkv, l - n, sel)
                    .unwrap();
            }
            g.device_synchronize().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / 10.0
        };
        let td = time(&mut gpu, &o_d, true);
        let ts = time(&mut gpu, &o_s, false);
        let a = gpu.download_f32(&o_d).unwrap();
        let b = gpu.download_f32(&o_s).unwrap();
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let mx = a.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let nan = b.iter().filter(|x| !x.is_finite()).count();
        println!(
            "sparse l={l} rows={n}: 16-row {td:.3} ms, row-sparse {ts:.3} ms, max |diff| {md:.2e} (max |out| {mx:.2}), non-finite {nan}"
        );
        return;
    }
    // PREFILL=<rows>[,<heads>,<kv heads>]: the 64-row WMMA tile kernel alone on
    // a whole causal prompt (Qwen4-35B-A3B: 32 heads over 2 KV heads).
    if let Ok(p) = std::env::var("PREFILL") {
        let a: Vec<usize> = p.split(',').map(|v| v.parse().unwrap()).collect();
        let (n, nh, nkv) = (a[0], *a.get(1).unwrap_or(&32), *a.get(2).unwrap_or(&2));
        let kv: Vec<f32> = (0..nkv * n * hd).map(|_| rnd()).collect();
        let vv: Vec<f32> = (0..nkv * n * hd).map(|_| rnd()).collect();
        let qv: Vec<f32> = (0..n * nh * hd).map(|_| 2.0 * rnd()).collect();
        let k = gpu.upload_f32(&kv, &[kv.len()]).unwrap();
        let v = gpu.upload_f32(&vv, &[vv.len()]).unwrap();
        let q = gpu.upload_f32(&qv, &[qv.len()]).unwrap();
        let k16 = gpu.alloc_tensor(&[nkv * n * hd / 2], DType::F32).unwrap();
        let v16 = gpu
            .alloc_tensor(&[nkv * n.div_ceil(16) * 16 * hd / 2], DType::F32)
            .unwrap();
        let o = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
        gpu.convert_f32_to_f16_into(&k, &k16, nkv * n * hd).unwrap();
        gpu.qsa_v_tiles_f16(&v, &v16, nkv, n).unwrap();
        let run = |g: &mut Gpu| {
            g.attention_qsa_prefill_wmma(&q, &k16, &v16, &o, n, n, nh, nkv, 0, None)
                .unwrap()
        };
        run(&mut gpu);
        let out = gpu.download_f32(&o).unwrap();
        let t0 = Instant::now();
        for _ in 0..20 {
            run(&mut gpu);
        }
        gpu.device_synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
        let fl = 2.0 * (nh * n * n * hd) as f64; // QK + PV over n^2 / 2 pairs
        let hash = out.iter().fold(0u64, |h, x| {
            (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3)
        });
        println!(
            "prefill n={n} heads {nh}/{nkv}: {ms:.3} ms  {:.1} TFLOPS  hash {hash:016x}",
            fl / ms / 1e9
        );
        return;
    }
    for &(l, n) in &[
        (400usize, 2usize),
        (400, 5),
        (2000, 2),
        (2000, 5),
        (2000, 8),
        (8000, 2),
        (8000, 5),
    ] {
        let kv: Vec<f32> = (0..nkv * l * hd).map(|_| rnd()).collect();
        let vv: Vec<f32> = (0..nkv * l * hd).map(|_| rnd()).collect();
        let qv: Vec<f32> = (0..n * nh * hd).map(|_| 2.0 * rnd()).collect();
        let k = gpu.upload_f32(&kv, &[kv.len()]).unwrap();
        let v = gpu.upload_f32(&vv, &[vv.len()]).unwrap();
        let q = gpu.upload_f32(&qv, &[qv.len()]).unwrap();
        let part = gpu.alloc_tensor(&[n * nh * 32 * 258], DType::F32).unwrap();
        let o_rows = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
        let o_ref = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
        let p0 = l - n + 1;
        // Reference: per row, its own prefix copied to a tight [kv][slots][hd] gather.
        let per_row = |g: &mut Gpu| {
            for t in 0..n {
                let ns = p0 + t;
                let tight = |src: &[f32]| -> Vec<f32> {
                    (0..nkv)
                        .flat_map(|h| src[h * l * hd..h * l * hd + ns * hd].to_vec())
                        .collect()
                };
                let kt = g.upload_f32(&tight(&kv), &[nkv * ns * hd]).unwrap();
                let vt = g.upload_f32(&tight(&vv), &[nkv * ns * hd]).unwrap();
                let qr = q.sub_offset(t * nh * hd, nh * hd);
                let or = o_ref.sub_offset(t * nh * hd, nh * hd);
                g.attention_slots_splitk(&qr, &kt, &vt, &or, &part, nh, nkv, ns, 1.0 / 16.0)
                    .unwrap();
                g.free_tensor(kt).unwrap();
                g.free_tensor(vt).unwrap();
            }
        };
        per_row(&mut gpu);
        let rows = |g: &mut Gpu| {
            g.attention_slots_splitk_rows(
                &q,
                &k,
                &v,
                &o_rows,
                &part,
                nh,
                nkv,
                l,
                p0,
                n,
                1.0 / 16.0,
                None,
            )
            .unwrap()
        };
        rows(&mut gpu);
        let a = gpu.download_f32(&o_ref).unwrap();
        let b = gpu.download_f32(&o_rows).unwrap();
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let mx = a.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let t0 = Instant::now();
        for _ in 0..200 {
            rows(&mut gpu);
        }
        let _ = gpu.download_f32(&o_rows).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / 200.0;
        // The WMMA tile path it replaces: f16 K/V conversion + 64-row tile kernel.
        let k16 = gpu.alloc_tensor(&[nkv * l * hd / 2], DType::F32).unwrap();
        let v16 = gpu
            .alloc_tensor(&[nkv * l.div_ceil(16) * 16 * hd / 2], DType::F32)
            .unwrap();
        let o_w = gpu.alloc_tensor(&[n * nh * hd], DType::F32).unwrap();
        let wmma = |g: &mut Gpu| {
            g.convert_f32_to_f16_into(&k, &k16, nkv * l * hd).unwrap();
            g.qsa_v_tiles_f16(&v, &v16, nkv, l).unwrap();
            g.attention_qsa_prefill_wmma(&q, &k16, &v16, &o_w, n, l, nh, nkv, l - n, None)
                .unwrap();
        };
        wmma(&mut gpu);
        let w = gpu.download_f32(&o_w).unwrap();
        let wd = a
            .iter()
            .zip(&w)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let t1 = Instant::now();
        for _ in 0..200 {
            wmma(&mut gpu);
        }
        let _ = gpu.download_f32(&o_w).unwrap();
        let wus = t1.elapsed().as_secs_f64() * 1e6 / 200.0;
        println!("    wmma path {wus:.1} us/call, max |diff| vs ref {wd:.2e}");
        for t in [k16, v16, o_w] {
            gpu.free_tensor(t).unwrap();
        }
        println!(
            "l={l} rows={n}: max |diff| {md:.2e} (max |out| {mx:.2}), rows kernel {us:.1} us/call"
        );
        // Indexer-masked rows (ratio 4, ~half the blocks): rows kernel vs the WMMA
        // path under the same mask.
        let ratio = 4usize;
        let words = (l / ratio).div_ceil(32).max(1);
        let mut mbits = vec![0u32; n * words];
        for m in mbits.iter_mut() {
            *m = (rnd().to_bits() ^ rnd().to_bits().rotate_left(7)) as u32;
        }
        let mf: Vec<f32> = mbits.iter().map(|&u| f32::from_bits(u)).collect();
        let mask = gpu.upload_f32(&mf, &[mf.len()]).unwrap();
        let sel = Some((&mask, words, ratio));
        gpu.attention_slots_splitk_rows(
            &q,
            &k,
            &v,
            &o_rows,
            &part,
            nh,
            nkv,
            l,
            p0,
            n,
            1.0 / 16.0,
            sel,
        )
        .unwrap();
        let k16 = gpu.alloc_tensor(&[nkv * l * hd / 2], DType::F32).unwrap();
        let v16 = gpu
            .alloc_tensor(&[nkv * l.div_ceil(16) * 16 * hd / 2], DType::F32)
            .unwrap();
        gpu.convert_f32_to_f16_into(&k, &k16, nkv * l * hd).unwrap();
        gpu.qsa_v_tiles_f16(&v, &v16, nkv, l).unwrap();
        gpu.attention_qsa_prefill_wmma(&q, &k16, &v16, &o_ref, n, l, nh, nkv, l - n, sel)
            .unwrap();
        let a = gpu.download_f32(&o_ref).unwrap();
        let b = gpu.download_f32(&o_rows).unwrap();
        let md = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let t2 = Instant::now();
        for _ in 0..100 {
            gpu.attention_slots_splitk_rows(
                &q,
                &k,
                &v,
                &o_rows,
                &part,
                nh,
                nkv,
                l,
                p0,
                n,
                1.0 / 16.0,
                sel,
            )
            .unwrap();
        }
        let _ = gpu.download_f32(&o_rows).unwrap();
        let mus = t2.elapsed().as_secs_f64() * 1e6 / 100.0;
        println!("    masked: rows vs wmma max |diff| {md:.2e}, rows kernel {mus:.1} us/call");
        for t in [k16, v16, mask] {
            gpu.free_tensor(t).unwrap();
        }
        for t in [k, v, q, part, o_rows, o_ref] {
            gpu.free_tensor(t).unwrap();
        }
    }
}
