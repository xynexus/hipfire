// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! `argmax_f32_grid` against a host argmax (lowest index on ties), plus timing
//! against the single-block `argmax_f32`, at a 248K vocab.
//!
//!   cargo run --release -p hipfire-rdna --example argmax_grid_check
use hipfire_rdna::Gpu;

fn host(v: &[f32]) -> u32 {
    let (mut b, mut bi) = (-1e30f32, 0u32);
    for (i, &x) in v.iter().enumerate() {
        if x > b {
            (b, bi) = (x, i as u32);
        }
    }
    bi
}

fn main() {
    let mut gpu = Gpu::init().unwrap();
    let n = 248_320usize;
    let mut st = 0x2545F4914F6CDD1Du64;
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let res = gpu.zeros(&[4], hipfire_rdna::DType::F32).unwrap();
    let mut cases: Vec<Vec<f32>> = Vec::new();
    // Peaked rows (a clear top-1) and rows masked to -inf outside a shortlist.
    for _ in 0..4 {
        let mut v: Vec<f32> = (0..n).map(|_| (rnd() % 1000) as f32 / 100.0).collect();
        v[(rnd() as usize) % n] = 25.0;
        cases.push(v);
        let mut m = vec![f32::NEG_INFINITY; n];
        for _ in 0..4096 {
            m[(rnd() as usize) % n] = (rnd() % 1000) as f32 / 100.0;
        }
        cases.push(m);
    }
    for _ in 0..20 {
        cases.push((0..n).map(|_| (rnd() % 100_000) as f32 / 1000.0).collect());
    }
    let mut ties = vec![1.0f32; n];
    ties[n - 1] = 5.0;
    ties[200_000] = 5.0;
    ties[3] = 5.0;
    cases.push(ties);
    cases.push(vec![f32::NEG_INFINITY; n]);
    let mut nanrow = vec![f32::NAN; n];
    nanrow[123_456] = -2.0;
    cases.push(nanrow);
    let mut last = vec![0.0f32; n];
    last[n - 1] = 1.0;
    cases.push(last);
    for (c, v) in cases.iter().enumerate() {
        let d = gpu.upload_f32(v, &[n]).unwrap();
        gpu.argmax_f32_grid(&d, &res, n).unwrap();
        let got = gpu.download_f32(&res).unwrap()[0].to_bits();
        assert_eq!(got, host(v), "case {c}");
        gpu.argmax_prob_f32_grid(&d, &res, n).unwrap();
        let both = gpu.download_f32(&res).unwrap();
        assert_eq!(both[0].to_bits(), host(v), "case {c} (with prob)");
        gpu.softmax_top1_prob(&d, &res.sub_offset(2, 1), n).unwrap();
        let p_ref = gpu.download_f32(&res).unwrap()[2];
        let ok = (both[1] - p_ref).abs() <= 1e-5 * p_ref.abs().max(1e-30)
            || (!both[1].is_finite() && !p_ref.is_finite());
        assert!(
            ok,
            "case {c}: prob {} vs softmax_top1_prob {}",
            both[1], p_ref
        );
        let _ = gpu.free_tensor(d);
    }
    println!("argmax_f32_grid: {} cases match host", cases.len());
    let d = gpu.upload_f32(&cases[0], &[n]).unwrap();
    for (name, grid) in [("argmax_f32 (1 block)", false), ("argmax_f32_grid", true)] {
        let t = std::time::Instant::now();
        for _ in 0..500 {
            if grid {
                gpu.argmax_f32_grid(&d, &res, n).unwrap();
                gpu.hip.device_synchronize().unwrap();
            } else {
                gpu.argmax_f32(&d, n).unwrap();
            }
        }
        println!(
            "  {name}: {:.1} us/call incl. sync",
            t.elapsed().as_secs_f64() * 2e3
        );
    }
}
