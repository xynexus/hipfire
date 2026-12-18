// SPDX-License-Identifier: Apache-2.0
//! `Gpu::lora_rows` against the CPU: `y[row] += scale · B(A·x[row])`, over the
//! fused small-rank kernel, the two-launch path, and an output-side edit
//! (`x` is `y`). Exits non-zero on a mismatch.
use hipfire_primitives::conv::{bf16_bits_to_f32, f32_to_bf16_bits};
use hipfire_rdna::{DType, Gpu};

fn main() {
    let mut gpu = match Gpu::init() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("parity_lora_sites: no GPU ({e}); skipping");
            return;
        }
    };
    let mut seed = 7u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) - 0.5
    };
    let mut bad = 0;
    // (r, d_in, d_out, n, out_side)
    for &(r, d_in, d_out, n, out_side) in &[
        (1, 2560, 2560, 1, false),
        (4, 512, 2560, 5, false),
        (8, 4096, 2560, 3, false),
        (16, 2560, 3000, 4, false),
        (2, 2560, 2560, 3, true),
    ] {
        let d_in = if out_side { d_out } else { d_in };
        let q = |v: f32| bf16_bits_to_f32(f32_to_bf16_bits(v));
        let a: Vec<f32> = (0..r * d_in).map(|_| q(rnd())).collect();
        let b: Vec<f32> = (0..d_out * r).map(|_| q(rnd())).collect();
        let x: Vec<f32> = (0..n * d_in).map(|_| rnd()).collect();
        let y0: Vec<f32> = (0..n * d_out).map(|_| rnd()).collect();
        let scale = 0.75f32;
        let mut want = y0.clone();
        for row in 0..n {
            let src = if out_side {
                &y0[row * d_out..][..d_out]
            } else {
                &x[row * d_in..][..d_in]
            };
            let t: Vec<f32> = (0..r)
                .map(|j| (0..d_in).map(|i| a[j * d_in + i] * src[i]).sum())
                .collect();
            for o in 0..d_out {
                want[row * d_out + o] += scale * (0..r).map(|j| b[o * r + j] * t[j]).sum::<f32>();
            }
        }
        let bytes = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|&f| f32_to_bf16_bits(f).to_le_bytes())
                .collect()
        };
        let ga = gpu.upload_raw(&bytes(&a), &[a.len() * 2]).unwrap();
        let gb = gpu.upload_raw(&bytes(&b), &[b.len() * 2]).unwrap();
        let gx = gpu.upload_f32(&x, &[x.len()]).unwrap();
        let gy = gpu.upload_f32(&y0, &[y0.len()]).unwrap();
        let gt = gpu.zeros(&[n * r], DType::F32).unwrap();
        let src = if out_side { &gy } else { &gx };
        gpu.lora_rows(
            &ga,
            &gb,
            src,
            &gy,
            &gt,
            [r, d_in, d_out],
            n,
            [d_in, d_out],
            scale,
        )
        .unwrap();
        let got = gpu.download_f32(&gy).unwrap();
        let err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs() / (1.0 + w.abs()))
            .fold(0.0f32, f32::max);
        let ok = err < 1e-3;
        bad += !ok as usize;
        println!(
            "r={r} d_in={d_in} d_out={d_out} n={n} out_side={out_side}: max rel err {err:.2e} {}",
            if ok { "ok" } else { "MISMATCH" }
        );
    }
    std::process::exit(bad as i32);
}
