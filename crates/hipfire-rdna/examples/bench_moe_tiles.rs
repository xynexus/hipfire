// SPDX-License-Identifier: Apache-2.0
//! Prefill routed-expert tile GEMM (`gemm_moe_tiles_f16_wmma`), Flash-Next
//! gate_up shape: 512 Oq4G256 experts [1280 x 2560], `ROWS` token rows routed
//! across them (default 20480 = a 2048-token chunk at k = 10).
//!
//!     bench_moe_tiles [rows] [iters]
//!
//! `DOWN=<block_stride>` benches the down projection instead: compact Opus G128
//! experts [2560 x 640] with that block stride (68 = one overlay entry);
//! `GU=<block_stride>` the same format at the gate_up shape.
//!
//! `SHAPE=<experts>,<m>,<k>` sets another model's shape. `CHECK=1` reruns the
//! call through the `_tt` kernels and asserts the two agree; `FUSED=1` (gate_up
//! shapes) checks and times the kernel that gathers and applies SwiGLU itself;
//! `BF16=1` (compact shapes) checks the bf16 hipBLASLt route's G128 dequant.
//!
//! Prints time, TFLOPS, weight GB/s and an FNV hash of Y; run once per kernel
//! (`HIPFIRE_MOE_TILES_GU_ROWS=16` selects the 16-row kernel) and compare the
//! hashes for bit-identity.
use hipfire_rdna::{moe_tile_rows, DType, Gpu, MoeTileWeights};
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
    let total = a.first().copied().unwrap_or(20480);
    let iters = a.get(1).copied().unwrap_or(20);
    let down: Option<usize> = std::env::var("DOWN").ok().and_then(|v| v.parse().ok());
    // GU=<block_stride>: compact Opus G128 at the gate_up shape.
    let gu: Option<usize> = std::env::var("GU").ok().and_then(|v| v.parse().ok());
    let compact = down.or(gu);
    let (n_exp, m, k) = if down.is_some() {
        (512usize, 2560usize, 640usize)
    } else {
        (512usize, 1280usize, 2560usize)
    };
    // SHAPE=<experts>,<m>,<k> overrides the Flash-Next shape (Qwen4-35B-A3B:
    // gate_up `SHAPE=256,1024,2048 GU=72`, down `SHAPE=256,2048,512`).
    let (n_exp, m, k) = match std::env::var("SHAPE") {
        Ok(v) => {
            let d: Vec<usize> = v.split(',').map(|x| x.parse().unwrap()).collect();
            (d[0], d[1], d[2])
        }
        Err(_) => (n_exp, m, k),
    };
    let mut gpu = Gpu::init().unwrap();
    let mut s = 7u32;

    // Weights: random nibbles, sane scales (f32 per 256 for Oq4; f16 per 128
    // plus overlay entries for compact).
    let nib = m * k / 2;
    let mut experts = Vec::new();
    for _ in 0..n_exp {
        let mut blob: Vec<u8> = (0..nib).map(|_| lcg(&mut s) as u8).collect();
        match compact {
            None => {
                for _ in 0..m * (k / 256) {
                    let sc = 0.004 + (lcg(&mut s) % 1000) as f32 * 1e-5;
                    blob.extend(sc.to_le_bytes());
                }
            }
            Some(bs) => {
                for _ in 0..m * (k / 128) {
                    let sc = 0.004 + (lcg(&mut s) % 1000) as f32 * 1e-5;
                    blob.extend(f16_bits(sc).to_le_bytes());
                    for _ in 0..(bs - 66) / 2 {
                        blob.extend([(lcg(&mut s) % 128) as u8, lcg(&mut s) as u8]);
                    }
                }
            }
        }
        experts.push(gpu.upload_raw(&blob, &[blob.len()]).unwrap());
    }
    // Skewed per-expert row counts summing to `total`.
    let w: Vec<f64> = (0..n_exp)
        .map(|_| (lcg(&mut s) % 1000) as f64 / 1000.0)
        .map(|u| u * u + 0.02)
        .collect();
    let ws: f64 = w.iter().sum();
    let mut cnt: Vec<usize> = w.iter().map(|x| (x / ws * total as f64) as usize).collect();
    let short = total - cnt.iter().sum::<usize>();
    for c in cnt.iter_mut().take(short) {
        *c += 1;
    }
    // COUNTS=<file>: per-expert row counts, one a line (a real routing; the
    // rest of the experts get none). Must sum to `total`.
    if let Ok(f) = std::env::var("COUNTS") {
        let c: Vec<usize> = std::fs::read_to_string(f)
            .unwrap()
            .lines()
            .filter_map(|l| l.trim().parse().ok())
            .collect();
        assert_eq!(c.iter().sum::<usize>(), total, "COUNTS must sum to rows");
        cnt.iter_mut().for_each(|x| *x = 0);
        cnt[..c.len()].copy_from_slice(&c);
    }
    let wt = match compact {
        None => MoeTileWeights::Oq4G256,
        Some(bs) => MoeTileWeights::OqCompactG128 { block_stride: bs },
    };
    // The table for the kernel that will run (entries of `moe_tile_rows`).
    let build = |gpu: &mut Gpu| {
        let step = moe_tile_rows(wt, m, k);
        let mut t: Vec<u64> = Vec::new();
        let mut start = 0usize;
        for (e, &c) in cnt.iter().enumerate() {
            for r in (0..c).step_by(step) {
                // ONE_EXPERT=1: every entry reads expert 0 (cache-resident weights).
                let e = if std::env::var("ONE_EXPERT").is_ok() {
                    0
                } else {
                    e
                };
                t.extend([
                    experts[e].buf.as_ptr() as u64,
                    (start + r) as u64 | (((c - r).min(step) as u64) << 32),
                ]);
            }
            start += c;
        }
        let tb: Vec<u8> = t.iter().flat_map(|v| v.to_le_bytes()).collect();
        (gpu.upload_raw(&tb, &[tb.len()]).unwrap(), t.len() / 2, step)
    };
    let (tiles, n_tiles, step) = build(&mut gpu);
    let xf: Vec<f32> = (0..total * k)
        .map(|_| (lcg(&mut s) % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let x32 = gpu.upload_f32(&xf, &[total * k]).unwrap();
    let x16 = gpu.zeros(&[total * k / 2], DType::F32).unwrap();
    gpu.convert_f32_to_f16_into(&x32, &x16, total * k).unwrap();
    let y = gpu.zeros(&[total * m], DType::F32).unwrap();

    let run = |gpu: &mut Gpu| {
        gpu.gemm_moe_tiles_f16_wmma(wt, &tiles, n_tiles, &x16, &y, m, k)
            .unwrap();
    };
    for _ in 0..3 {
        run(&mut gpu);
    }
    gpu.device_synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        run(&mut gpu);
    }
    gpu.device_synchronize().unwrap();
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let yv = gpu.download_f32(&y).unwrap();
    let h = yv.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
    });
    // CHECK=1: the same call through the `_tt` kernels. Those multiply by
    // f16-rounded scaled weights; `_q` applies the scale in f32, so the two
    // differ by that rounding (~2^-12 a weight).
    if std::env::var("CHECK").is_ok() {
        std::env::set_var("HIPFIRE_MOE_TILES_Q", "0");
        let (tt_tiles, tt_n, _) = build(&mut gpu);
        gpu.gemm_moe_tiles_f16_wmma(wt, &tt_tiles, tt_n, &x16, &y, m, k)
            .unwrap();
        std::env::remove_var("HIPFIRE_MOE_TILES_Q");
        let r = gpu.download_f32(&y).unwrap();
        let (mut md, mut mx) = (0f32, 0f32);
        for (a, b) in yv.iter().zip(&r) {
            md = md.max((a - b).abs());
            mx = mx.max(b.abs());
        }
        println!("max |q - tt| {md:.3e} of max |y| {mx:.3e}");
        assert!(md <= 2e-3 * mx, "q kernel disagrees with tt");
    }
    // FUSED=1: the gather + GEMM + SwiGLU kernel, rows reversed, against the
    // gather, the GEMM above and the SwiGLU kernel.
    if std::env::var("FUSED").is_ok() {
        // TOKENS=<n>: the rows come from the first n of X (each token row is
        // routed to several experts, as in the model); else reversed.
        let tokens: Option<usize> = std::env::var("TOKENS").ok().and_then(|v| v.parse().ok());
        let ids: Vec<u8> = (0..total)
            .map(|i| match tokens {
                Some(n) => (i * 7919 % n) as i32,
                None => (total - 1 - i) as i32,
            })
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let map = gpu.upload_raw(&ids, &[ids.len()]).unwrap();
        let xg = gpu.zeros(&[total * k / 2], DType::F32).unwrap();
        gpu.zaya_gather_rows_f32(&xg, &x16, &map.buf, k / 2, total * k / 2)
            .unwrap();
        gpu.gemm_moe_tiles_f16_wmma(wt, &tiles, n_tiles, &xg, &y, m, k)
            .unwrap();
        let want = gpu.zeros(&[total * m / 2], DType::F32).unwrap();
        gpu.zaya_silu_mul_gate_up_f32(&want, &y, m / 2, total * m / 2)
            .unwrap();
        let got = gpu.zeros(&[total * m / 2], DType::F32).unwrap();
        let fused = |gpu: &mut Gpu| {
            assert!(gpu
                .gemm_moe_tiles_gu_swiglu_f16_wmma(wt, &tiles, n_tiles, &x16, &map, &got, m, k)
                .unwrap());
        };
        fused(&mut gpu);
        gpu.device_synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            fused(&mut gpu);
        }
        gpu.device_synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() / iters as f64 * 1e3;
        let (a, b) = (
            gpu.download_f32(&got).unwrap(),
            gpu.download_f32(&want).unwrap(),
        );
        let (mut md, mut mx) = (0f32, 0f32);
        for (x, y) in a.iter().zip(&b) {
            md = md.max((x - y).abs());
            mx = mx.max(y.abs());
        }
        println!("fused gather+GEMM+SwiGLU {ms:.3} ms; max |fused - split| {md:.3e} of {mx:.3e}");
        assert!(md <= 2e-4 * mx, "fused gate_up disagrees");
    }
    // BF16=1 (compact shapes): expert 0 through the bf16 hipBLASLt route (its
    // own dequant and rotation) against the tile kernel on 64 rows. Both are
    // A16; they differ by bf16 rounding of weights and activations.
    if let (Ok(_), Some(bs)) = (std::env::var("BF16"), compact) {
        assert!(gpu.oq_compact_bf16_route(4096, k), "no hipBLASLt route");
        let rows = 64usize;
        let xu = gpu.upload_f32(&xf[..rows * k], &[rows * k]).unwrap();
        let xr = gpu.zeros(&[rows * k / 2], DType::F32).unwrap();
        gpu.rotate_x_mq_narrow(&xu, xr.buf.as_ptr(), k, rows, 128, true)
            .unwrap();
        let one: Vec<u8> = [experts[0].buf.as_ptr() as u64, (rows as u64) << 32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let t1 = gpu.upload_raw(&one, &[one.len()]).unwrap();
        let want = gpu.zeros(&[rows * m], DType::F32).unwrap();
        let wt = MoeTileWeights::OqCompactG128 { block_stride: bs };
        gpu.gemm_moe_tiles_f16_wmma(wt, &t1, 1, &xr, &want, m, k)
            .unwrap();
        let got = gpu.zeros(&[rows * m], DType::F32).unwrap();
        gpu.gemm_opus_bf16_hipblaslt_shared_x(
            &xu,
            &[(&experts[0], DType::OqCompactG128, &got, m)],
            k,
            rows,
        )
        .unwrap();
        let (a, b) = (
            gpu.download_f32(&got).unwrap(),
            gpu.download_f32(&want).unwrap(),
        );
        let (mut md, mut mx, mut se, mut sb) = (0f32, 0f32, 0f64, 0f64);
        for (x, y) in a.iter().zip(&b) {
            md = md.max((x - y).abs());
            mx = mx.max(y.abs());
            se += ((x - y) as f64).powi(2);
            sb += (*y as f64).powi(2);
        }
        println!(
            "bf16 route vs tile kernel: max |d| {md:.3e} of {mx:.3e}, rms rel {:.3e}",
            (se / sb).sqrt()
        );
        assert!(md <= 2e-2 * mx, "compact G128 bf16 route disagrees");
    }
    let active = cnt.iter().filter(|&&c| c > 0).count();
    let per_expert = match compact {
        None => nib + m * (k / 256) * 4,
        Some(bs) => m * (k / 128) * bs,
    };
    let wbytes = active as f64 * per_expert as f64;
    println!(
        "rows {total} step {step} tiles {n_tiles} active {active}: {:.3} ms  {:.1} TFLOPS  {:.0} GB/s weights  hash {h:016x}",
        dt * 1e3,
        2.0 * (total * m * k) as f64 / dt / 1e12,
        wbytes / dt / 1e9
    );
}

/// f32 -> f16 bits (round to nearest even; normal range only, which the
/// scales above stay in).
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    let mut h = (exp as u32) << 10 | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}
