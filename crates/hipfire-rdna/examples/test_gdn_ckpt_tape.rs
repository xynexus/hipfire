// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.
//! DeltaNet checkpoint tape: `gated_delta_net_f32_ckpt_restore` must rebuild,
//! BIT-EXACTLY, the state a plain `gated_delta_net_f32` run of the same first
//! `steps` tokens reaches. DFlash rollback relies on it: an inexact restore
//! commits a state AR decode never reaches and acceptance collapses.
//!
//!   cargo run --release -p hipfire-rdna --features deltanet --example test_gdn_ckpt_tape

#[cfg(not(feature = "deltanet"))]
fn main() {
    eprintln!("test_gdn_ckpt_tape requires --features deltanet");
    std::process::exit(2);
}

#[cfg(feature = "deltanet")]
fn main() {
    use hipfire_rdna::{DType, Gpu};
    const HD: usize = 128;
    const NH: usize = 6;
    const NT: usize = 8;
    let mut gpu = Gpu::init().expect("GPU init");
    let det =
        |i: usize, s: usize| ((i * 2654435761usize.wrapping_add(s)) % 2001) as f32 / 1000.0 - 1.0;
    let n_el = NT * NH * HD;
    let q: Vec<f32> = (0..n_el).map(|i| det(i, 3) * 0.1).collect();
    // L2-normalised-ish keys keep the recurrence in a realistic range.
    let k: Vec<f32> = (0..n_el).map(|i| det(i, 5) * 0.09).collect();
    let v: Vec<f32> = (0..n_el).map(|i| det(i, 7)).collect();
    let gate: Vec<f32> = (0..NT * NH)
        .map(|i| -0.05 - 0.2 * det(i, 11).abs())
        .collect();
    let beta: Vec<f32> = (0..NT * NH).map(|i| 0.3 + 0.5 * det(i, 13).abs()).collect();
    let s0: Vec<f32> = (0..NH * HD * HD).map(|i| det(i, 17) * 0.5).collect();

    let up = |gpu: &mut Gpu, x: &[f32]| gpu.upload_f32(x, &[x.len()]).unwrap();
    let (qd, kd, vd, gd, bd) = (
        up(&mut gpu, &q),
        up(&mut gpu, &k),
        up(&mut gpu, &v),
        up(&mut gpu, &gate),
        up(&mut gpu, &beta),
    );
    let out = gpu.alloc_tensor(&[n_el], DType::F32).unwrap();
    let s0d = up(&mut gpu, &s0);
    let sfull = up(&mut gpu, &s0);
    let snew = up(&mut gpu, &vec![0.0f32; s0.len()]);
    let tape = gpu
        .alloc_tensor(&[NT * NH * (2 * HD + 1)], DType::F32)
        .unwrap();
    gpu.gated_delta_net_f32_batch_seq_opts(
        &qd,
        &kd,
        &vd,
        &gd,
        &bd,
        &sfull,
        &out,
        NT,
        NH,
        HD,
        Some(&tape),
        Some(&snew),
    )
    .unwrap();
    // Out of place: the input state is untouched, the advanced one is in `snew`.
    let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(gpu.download_f32(&sfull).unwrap()),
        bits(s0.clone()),
        "out_state call modified its input state"
    );
    // Kernel fingerprint: outputs, final state and tape. HIPFIRE_GDN_ROWS_REG=0
    // and the default must print the same three hashes.
    let fnv = |v: Vec<f32>| {
        v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
            (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01b3)
        })
    };
    println!(
        "  hashes out {:016x} state {:016x} tape {:016x}",
        fnv(gpu.download_f32(&out).unwrap()),
        fnv(gpu.download_f32(&snew).unwrap()),
        fnv(gpu.download_f32(&tape).unwrap())
    );

    let mut ok = true;
    for steps in 1..=NT {
        let sref = up(&mut gpu, &s0);
        gpu.gated_delta_net_f32_batch_seq(&qd, &kd, &vd, &gd, &bd, &sref, &out, steps, NH, HD)
            .unwrap();
        let srest = gpu.alloc_tensor(&[NH * HD * HD], DType::F32).unwrap();
        gpu.gated_delta_net_f32_ckpt_restore(&s0d.buf, &srest, &tape, NT, NH, HD, steps)
            .unwrap();
        let (a, b) = (
            gpu.download_f32(&sref).unwrap(),
            gpu.download_f32(&srest).unwrap(),
        );
        let diff = a
            .iter()
            .zip(&b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let maxabs = a.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        println!(
            "  steps {steps}: {diff}/{} elements differ (|S| max {maxabs:.3})",
            a.len()
        );
        ok &= diff == 0;
        if steps == NT {
            // ... and equals the in-place call's final state.
            let same = bits(gpu.download_f32(&snew).unwrap()) == bits(a.clone());
            println!("  out_state == in-place final state: {same}");
            ok &= same;
        }
    }
    if !ok {
        println!("test_gdn_ckpt_tape: FAIL");
        std::process::exit(1);
    }
    println!("test_gdn_ckpt_tape: PASS (bit-exact)");
}
