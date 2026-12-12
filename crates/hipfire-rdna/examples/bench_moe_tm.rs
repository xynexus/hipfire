// SPDX-License-Identifier: Apache-2.0
//! Prototype tile-major routed-expert GEMM (`gemm_tm_moe[_gu]`) against the
//! shipped `gemm_moe_tiles_f16_wmma` on the same Oq4G256 experts.
//!
//!     SHAPE=<experts>,<m>,<k> [GU=1] bench_moe_tm [rows] [iters]
use hipfire_rdna::{moe_tile_rows, DType, Gpu, GpuTensor, MoeTileWeights};
use std::time::Instant;

fn lcg(s: &mut u32) -> u32 {
    *s = s.wrapping_mul(1_103_515_245).wrapping_add(12345) & 0x7fff_ffff;
    *s >> 7
}

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|v| v.parse().ok())
        .collect();
    let total = a.first().copied().unwrap_or(21760);
    let iters = a.get(1).copied().unwrap_or(50);
    let o3 = std::env::var("O3").is_ok();
    let gu = true;
    let env = |n: &str, d: usize| {
        std::env::var(n)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let (tw, tt) = (4, 3);
    let d: Vec<usize> = std::env::var("SHAPE")
        .unwrap_or("256,1024,2048".into())
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    let (n_exp, m, k) = (d[0], d[1], d[2]);
    let mut gpu = Gpu::init().unwrap();
    let mut s = 7u32;
    let (mut rm, mut tm): (Vec<GpuTensor>, Vec<GpuTensor>) = (vec![], vec![]);
    for _ in 0..n_exp {
        // -8 is not a valid Opus code (clamped to +-7).
        let mut blob: Vec<u8> = (0..m * k / 2)
            .map(|_| {
                let b = lcg(&mut s) as u8;
                let b = if b & 15 == 8 { b ^ 1 } else { b };
                if b >> 4 == 8 {
                    b ^ 0x10
                } else {
                    b
                }
            })
            .collect();
        // O3=1: compact Opus G128 with three overlay entries, one at most a
        // 16-column step and exact in three significant bits.
        for i in 0..m * (k / if o3 { 128 } else { 256 }) {
            // f16 bits of a scale near 0.005.
            let h = 0x1c00 + (lcg(&mut s) % 1000) as u16;
            if !o3 {
                blob.extend(half(h).to_le_bytes());
                continue;
            }
            blob.extend(h.to_le_bytes());
            let st = lcg(&mut s) as usize + i;
            for e in 0..3 {
                let v = [8i8, -10, 12, -20, 28, -14][(st + e) % 6];
                blob.extend([
                    (((st + 3 * e) % 8) * 16 + (lcg(&mut s) as usize & 15)) as u8,
                    v as u8,
                ]);
            }
        }
        rm.push(gpu.upload_raw(&blob, &[blob.len()]).unwrap());
        // A little over the nibbles and scales of any variant.
        let t = gpu.zeros(&[m * k * 3 / 16], DType::F32).unwrap();
        tm.push(t);
    }
    let w: Vec<f64> = (0..n_exp)
        .map(|_| (lcg(&mut s) % 1000) as f64 / 1000.0)
        .map(|u| u * u + 0.02)
        .collect();
    let ws: f64 = w.iter().sum();
    let mut cnt: Vec<usize> = w.iter().map(|x| (x / ws * total as f64) as usize).collect();
    let short = total - cnt.iter().sum::<usize>();
    cnt.iter_mut().take(short).for_each(|c| *c += 1);
    // COUNTS=<file>: a real routing's rows per expert (must sum to `rows`).
    if let Ok(f) = std::env::var("COUNTS") {
        cnt = std::fs::read_to_string(f)
            .unwrap()
            .lines()
            .map(|l| l.trim().parse().unwrap())
            .collect();
        assert_eq!(cnt.iter().sum::<usize>(), total);
    }
    let wt = if o3 {
        MoeTileWeights::OqCompactG128 { block_stride: 72 }
    } else {
        MoeTileWeights::Oq4G256
    };
    let src = std::fs::read_to_string("kernels/src/gemm_moe_tm_f16_wmma.hip").unwrap();
    let pack = if o3 {
        "moe_tm_pack_o3"
    } else {
        "moe_tm_pack_oq4"
    };
    gpu.ensure_kernel_public("gemm_moe_tm_f16_wmma", &src, pack)
        .unwrap();
    let t0 = Instant::now();
    for (a, b) in rm.iter().zip(&tm) {
        let mut kb = hip_bridge::KernargBlob::new();
        kb.push_ptr(a.buf.as_ptr());
        kb.push_ptr(b.buf.as_ptr());
        kb.push_i32(m as i32);
        kb.push_i32(k as i32);
        kb.pad_to(16);
        let g = [
            (m / 16 / tw) as u32,
            (k / 32 + k / if o3 { 128 } else { 256 } + 1) as u32,
            1,
        ];
        gpu.launch_kernel_blob(pack, g, [32, 1, 1], 0, kb.as_mut_slice())
            .unwrap();
    }
    gpu.device_synchronize().unwrap();
    println!("pack: {:.2} s", t0.elapsed().as_secs_f64());
    let table = |gpu: &mut Gpu, ex: &[GpuTensor], step: usize| {
        let mut t: Vec<u64> = vec![];
        let mut start = 0;
        for (e, &c) in cnt.iter().enumerate() {
            for r in (0..c).step_by(step) {
                t.extend([
                    ex[e].buf.as_ptr() as u64,
                    (start + r) as u64 | (((c - r).min(step) as u64) << 32),
                ]);
            }
            start += c;
        }
        let tb: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
        (gpu.upload_raw(&tb, &[tb.len()]).unwrap(), t.len() / 2)
    };
    let (t_rm, n_rm) = table(&mut gpu, &rm, moe_tile_rows(wt, m, k));
    let (t_tm, n_tm) = table(&mut gpu, &tm, 16 * tt);
    let xf: Vec<f32> = (0..total * k)
        .map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let x32 = gpu.upload_f32(&xf, &[total * k]).unwrap();
    let x16 = gpu.zeros(&[total * k / 2], DType::F32).unwrap();
    gpu.convert_f32_to_f16_into(&x32, &x16, total * k).unwrap();
    // Each token row is routed to several experts, as in the model.
    let toks = env("TOKENS", 2711);
    let ids: Vec<u8> = (0..total)
        .flat_map(|i| ((i * 7919 % toks) as i32).to_le_bytes())
        .collect();
    let map = gpu.upload_raw(&ids, &[ids.len()]).unwrap();
    let y = gpu.zeros(&[total * m], DType::F32).unwrap();
    let group = if k == 2560 { 128 } else { 256 };
    gpu.ensure_mq_signs().unwrap();
    gpu.ensure_mq_signs_128().unwrap();
    let shipped = |g: &mut Gpu| {
        if gu {
            assert!(g
                .gemm_moe_tiles_gu_swiglu_rot_f16_wmma(
                    wt, &t_rm, n_rm, &x16, &map, &y, m, k, group, 0
                )
                .unwrap());
        } else {
            g.gemm_moe_tiles_f16_wmma(wt, &t_rm, n_rm, &x16, &y, m, k)
                .unwrap();
        }
    };
    shipped(&mut gpu);
    let want = gpu.download_f32(&y).unwrap();
    let func = match (gu, group, o3) {
        (false, ..) => "gemm_tm_moe",
        (_, 256, false) => "gemm_moe_tm_gu_r",
        (_, _, false) => "gemm_moe_tm_gu_r128",
        (_, 256, _) => "gemm_moe_tm_gu_esc_r",
        _ => "gemm_moe_tm_gu_esc_r128",
    };
    let (s1, s2) = if group == 256 {
        (&gpu.mq_signs1, &gpu.mq_signs2)
    } else {
        (&gpu.mq_signs1_128, &gpu.mq_signs2_128)
    };
    let (s1, s2) = (
        s1.as_ref().unwrap().buf.as_ptr() as u64,
        s2.as_ref().unwrap().buf.as_ptr() as u64,
    );
    gpu.ensure_kernel_public("gemm_moe_tm_f16_wmma", &src, func)
        .unwrap();
    let run = |gpu: &mut Gpu| {
        let mut b = hip_bridge::KernargBlob::new();
        for p in [&t_tm, &x16, &map, &y] {
            b.push_ptr(p.buf.as_ptr());
        }
        b.push_i32(m as i32);
        b.push_i32(k as i32);
        if gu {
            b.push_ptr(s1 as *const _);
            b.push_ptr(s2 as *const _);
        }
        b.pad_to(16);
        gpu.launch_kernel_blob(
            func,
            [m.div_ceil(512) as u32, n_tm as u32, 1],
            [1024 / tw as u32, 1, 1],
            0,
            b.as_mut_slice(),
        )
        .unwrap();
    };
    let mut time = |f: &mut dyn FnMut(&mut Gpu)| {
        for _ in 0..3 {
            f(&mut gpu);
        }
        gpu.device_synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            f(&mut gpu);
        }
        gpu.device_synchronize().unwrap();
        t0.elapsed().as_secs_f64() / iters as f64
    };
    let old = time(&mut |g| shipped(g));
    let new = time(&mut |g| run(g));
    let tf = |t: f64| 2.0 * (total * m * k) as f64 / t / 1e12;
    println!(
        "{total} rows x [{m} x {k}], entries {n_rm}/{n_tm}: shipped {:.3} ms {:.1} TF, tile-major {:.3} ms {:.1} TF",
        old * 1e3, tf(old), new * 1e3, tf(new)
    );
    let got = gpu.download_f32(&y).unwrap();
    let (mut md, mut mx) = (0f32, 0f32);
    let n = if gu { total * m / 2 } else { total * m };
    let at = |v: &[f32], i: usize| {
        if gu {
            half((v[i / 2].to_bits() >> (16 * (i & 1))) as u16)
        } else {
            v[i]
        }
    };
    let mut bad = 0;
    for i in 0..n {
        let (p, q) = (at(&want, i), at(&got, i));
        if (p - q).abs() > 0.1 || q.is_nan() {
            bad += 1;
            if bad < 20 {
                println!("row {} col {}: {p} vs {q}", i / (m / 2), i % (m / 2));
            }
        }
        md = md.max((p - q).abs());
        mx = mx.max(p.abs());
    }
    println!("bad {bad}");
    println!("max diff {md:.3e} of {mx:.3e}");
    assert!(md <= 2e-3 * mx, "tile-major kernel disagrees");
}

fn half(b: u16) -> f32 {
    let (s, e, m) = ((b >> 15) as u32, (b >> 10 & 31) as i32, (b & 1023) as f32);
    let v = if e == 0 {
        m * 2f32.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    };
    if s == 1 {
        -v
    } else {
        v
    }
}
