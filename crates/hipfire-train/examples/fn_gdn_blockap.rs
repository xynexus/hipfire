// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Block-wise reconstruction of ONE Qwen3.8-Flash-Next DeltaNet mixer at 4 bits.
//!
//! docs/plans/2026-12-03-flashnext-gdn-blockwise-qat.md. Teacher: the mixer with
//! BF16 weights. Student: latent f32 `in_proj_qkv` / `in_proj_z` through the
//! production OQ4G256 sim-quant (FWHT-256, clip-searched symmetric int4) and
//! `out_proj` through the Oq8G256 sim-quant, trained with straight-through
//! gradients so the mixer's OUTPUT matches the teacher's on captured inputs.
//! `in_proj_a` / `in_proj_b` stay at their deployed 8 bits, frozen.
//!
//! Inputs: `<dir>/L<layer>.f32`, the mixer input rows the runtime dumps with
//! `HIPFIRE_QWEN4EXP_DUMP_GDN_IN` (consecutive `seq`-row blocks = sequences).
//!
//!   fn_gdn_blockap <model.hfa> <layer> <inputs.f32> <out_dir>
//!   env: SEQ (512) TRAIN (48) HELD (16) EPOCHS (4) LR (1e-5) ACCUM (4)
//!        TRAIN_OUT (1) EVAL_ONLY (0)
//!
//! Reports held-out relative output error (||y - y_bf16||^2 / ||y_bf16||^2) for
//! the deployed 8-bit trunk, plain 4-bit (RTN), and the trained student, and
//! writes the trained latents as raw f32 (`<out_dir>/L<layer>.<proj>.f32`).

// Linked for its qwen4_exp architecture registration (the .hfa open checks it).
use hipfire_arch_qwen4exp_spec as _;
use hipfire_rdna::{DType, Gpu, GpuTensor};
use hipfire_runtime::safetensors_source::SafetensorsSource;
use hipfire_train::loader::WeightSource;
use hipfire_train::ops::deltanet::{
    linear_attn_core_backward, linear_attn_core_forward, LinearAttnCore, LinearAttnDims,
};
use hipfire_train::ops::linear::{linear_backward_w, linear_backward_x, linear_forward};
use rayon::prelude::*;

const H: usize = 2560;
const NV: usize = 48; // value heads
const NK: usize = 16; // key heads
const HD: usize = 128;
const QKV: usize = 2 * NK * HD + NV * HD; // 10240
const VZ: usize = NV * HD; // 6144

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

/// `dequant(quantize(w))` of the production Oq4G256 / Oq8G256 codecs
/// (`hipfire-quantize::codecs::quantize_oq{4,8}g256`), exactly: FWHT-256 with the
/// production signs, clip-searched symmetric scale, round to int, dequant with
/// the scale AS STORED (f16), inverse FWHT. Row-major [m, k], k % 256 == 0.
fn simq(w: &[f32], bits: u32) -> Vec<f32> {
    use hipfire_primitives::conv::{f16_to_f32, f32_to_f16};
    use hipfire_primitives::fwht::{cpu_fwht_256, gen_fwht_signs};
    let qmax = if bits == 4 { 7.0f32 } else { 127.0 };
    let s1 = gen_fwht_signs(42, 256);
    let s2 = gen_fwht_signs(1042, 256);
    let mut out = vec![0.0f32; w.len()];
    out.par_chunks_mut(256)
        .zip(w.par_chunks(256))
        .for_each(|(o, g)| {
            let mut x = [0.0f32; 256];
            x.copy_from_slice(g);
            cpu_fwht_256(&mut x, &s1, &s2);
            const CLIP: [f32; 9] = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6];
            let amax = x.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let (mut scale, mut best) = (amax / qmax, f32::INFINITY);
            for &c in &CLIP {
                let sc = (c * amax / qmax).max(1e-12);
                let inv = 1.0 / sc;
                let err: f32 = x
                    .iter()
                    .map(|&v| {
                        let d = v - (v * inv).round().clamp(-qmax, qmax) * sc;
                        d * d
                    })
                    .sum();
                if err < best {
                    best = err;
                    scale = sc;
                }
            }
            let scale = scale.max(1e-12);
            let inv = 1.0 / scale;
            let stored = f16_to_f32(f32_to_f16(scale));
            for v in x.iter_mut() {
                *v = (*v * inv).round().clamp(-qmax, qmax) * stored;
            }
            cpu_fwht_256(&mut x, &s2, &s1);
            o.copy_from_slice(&x);
        });
    out
}

fn up(gpu: &mut Gpu, v: &[f32]) -> GpuTensor {
    gpu.upload_f32(v, &[v.len()]).expect("upload")
}

fn mm(gpu: &mut Gpu, x: &GpuTensor, w: &GpuTensor, m: usize, k: usize, n: usize) -> Vec<f32> {
    let y = gpu.zeros(&[m * n], DType::F32).expect("y");
    linear_forward(gpu, x, w, &y, m, k, n).expect("gemm");
    let v = gpu.download_f32(&y).expect("dl");
    gpu.free_tensor(y).unwrap();
    v
}

struct Mixer {
    qkv: GpuTensor,
    z: GpuTensor,
    a: GpuTensor,
    b: GpuTensor,
    out: GpuTensor,
}

impl Mixer {
    fn new(gpu: &mut Gpu, w: [&[f32]; 5]) -> Self {
        Mixer {
            qkv: up(gpu, w[0]),
            z: up(gpu, w[1]),
            a: up(gpu, w[2]),
            b: up(gpu, w[3]),
            out: up(gpu, w[4]),
        }
    }
    fn free(self, gpu: &mut Gpu) {
        for t in [self.qkv, self.z, self.a, self.b, self.out] {
            gpu.free_tensor(t).unwrap();
        }
    }
}

struct Fwd {
    x: GpuTensor,
    normed: Vec<f32>,
    acts: hipfire_train::ops::deltanet::LinearAttnActs,
    y: Vec<f32>,
}

fn forward(gpu: &mut Gpu, m: &Mixer, core: &LinearAttnCore, d: &LinearAttnDims, xs: &[f32]) -> Fwd {
    let t = d.seq;
    let x = up(gpu, xs);
    let qkv = mm(gpu, &x, &m.qkv, t, H, QKV);
    let z = mm(gpu, &x, &m.z, t, H, VZ);
    let a = mm(gpu, &x, &m.a, t, H, NV);
    let b = mm(gpu, &x, &m.b, t, H, NV);
    let (normed, acts) = linear_attn_core_forward(&qkv, &a, &b, &z, core, d);
    let gn = up(gpu, &normed);
    let y = mm(gpu, &gn, &m.out, t, VZ, H);
    gpu.free_tensor(gn).unwrap();
    Fwd { x, normed, acts, y }
}

fn rel_err(y: &[f32], t: &[f32]) -> (f64, f64) {
    let e: f64 = y.iter().zip(t).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let n: f64 = t.iter().map(|b| (*b as f64).powi(2)).sum();
    (e, n)
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(n: usize) -> Self {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, t: i32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-12f32);
        let c1 = 1.0 - b1.powi(t);
        let c2 = 1.0 - b2.powi(t);
        w.par_iter_mut()
            .zip(self.m.par_iter_mut())
            .zip(self.v.par_iter_mut())
            .zip(g.par_iter())
            .for_each(|(((w, m), v), g)| {
                *m = b1 * *m + (1.0 - b1) * g;
                *v = b2 * *v + (1.0 - b2) * g * g;
                *w -= lr * (*m / c1) / ((*v / c2).sqrt() + eps);
            });
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: fn_gdn_blockap <model.hfa> <layer> <inputs.f32> <out_dir>");
        std::process::exit(2);
    }
    let (hfa, layer, inputs, out_dir) = (&a[1], a[2].parse::<usize>().unwrap(), &a[3], &a[4]);
    let seq: usize = env("SEQ", 512);
    let n_train: usize = env("TRAIN", 48);
    let n_held: usize = env("HELD", 16);
    let epochs: usize = env("EPOCHS", 4);
    let lr: f32 = env("LR", 1e-5);
    let accum: usize = env("ACCUM", 4);
    let train_out = env("TRAIN_OUT", 1) == 1;
    let eval_only = env("EVAL_ONLY", 0) == 1;

    let mut gpu = Gpu::init().expect("gpu");
    let src = SafetensorsSource::open_hfa(std::path::Path::new(hfa)).expect("open hfa");
    let p = format!("model.language_model.layers.{layer}.linear_attn.");
    if std::env::var("LIST").is_ok() {
        for (name, ..) in src.tensor_layout() {
            if name.contains(&format!("layers.{layer}.")) {
                eprintln!("{name}");
            }
        }
        return;
    }
    let get = |n: &str| src.fetch_f32(&format!("{p}{n}")).expect(n).1;
    let (w_qkv, w_z, w_a, w_b, w_out) = (
        get("in_proj_qkv.weight"),
        get("in_proj_z.weight"),
        get("in_proj_a.weight"),
        get("in_proj_b.weight"),
        get("out_proj.weight"),
    );
    let (conv1d, a_log, dt_bias, norm) = (
        get("conv1d.weight"),
        get("A_log"),
        get("dt_bias"),
        get("norm.weight"),
    );
    assert_eq!(
        (w_qkv.len(), w_z.len(), w_out.len()),
        (QKV * H, VZ * H, H * VZ)
    );
    let core = LinearAttnCore {
        conv1d: &conv1d,
        a_log: &a_log,
        dt_bias: &dt_bias,
        norm: &norm,
        gate_sigmoid: true,
    };
    let d = LinearAttnDims {
        seq,
        h: H,
        n_heads: NV,
        n_k_heads: NK,
        hd_k: HD,
        hd_v: HD,
        conv_k: 4,
        eps: 1e-6,
    };

    let raw = std::fs::read(inputs).expect("inputs");
    let xs: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n_seq = xs.len() / (seq * H);
    assert!(
        n_seq >= n_train + n_held,
        "{n_seq} sequences < {n_train} + {n_held}"
    );
    let seq_x = |s: usize| &xs[s * seq * H..(s + 1) * seq * H];
    eprintln!("layer {layer}: {n_seq} sequences of {seq}; train {n_train}, held-out {n_held}");

    // Teacher outputs (BF16 weights).
    let teacher = Mixer::new(&mut gpu, [&w_qkv, &w_z, &w_a, &w_b, &w_out]);
    let t0 = std::time::Instant::now();
    let y_t: Vec<Vec<f32>> = (0..n_train + n_held)
        .map(|s| {
            let f = forward(&mut gpu, &teacher, &core, &d, seq_x(s));
            gpu.free_tensor(f.x).unwrap();
            f.y
        })
        .collect();
    teacher.free(&mut gpu);
    eprintln!("teacher outputs: {:.1}s", t0.elapsed().as_secs_f64());

    let (a8, b8) = (simq(&w_a, 8), simq(&w_b, 8));
    let held = |gpu: &mut Gpu, m: &Mixer| -> f64 {
        let (mut e, mut n) = (0.0, 0.0);
        for s in n_train..n_train + n_held {
            let f = forward(gpu, m, &core, &d, seq_x(s));
            gpu.free_tensor(f.x).unwrap();
            let (de, dn) = rel_err(&f.y, &y_t[s]);
            e += de;
            n += dn;
        }
        e / n
    };
    let eval = |gpu: &mut Gpu, w: [&[f32]; 3]| -> f64 {
        let m = Mixer::new(gpu, [w[0], w[1], &a8, &b8, w[2]]);
        let r = held(gpu, &m);
        m.free(gpu);
        r
    };
    let out8 = simq(&w_out, 8);
    let e8 = eval(&mut gpu, [&simq(&w_qkv, 8), &simq(&w_z, 8), &out8]);
    let e4 = eval(&mut gpu, [&simq(&w_qkv, 4), &simq(&w_z, 4), &out8]);
    eprintln!("held-out rel err: deployed 8-bit {e8:.3e}   qkv+z 4-bit RTN {e4:.3e}");
    if eval_only {
        return;
    }

    // Student latents, initialised from BF16.
    let (mut l_qkv, mut l_z, mut l_out) = (w_qkv.clone(), w_z.clone(), w_out.clone());
    let (mut o_qkv, mut o_z, mut o_out) = (
        Adam::new(l_qkv.len()),
        Adam::new(l_z.len()),
        Adam::new(l_out.len()),
    );
    let mut order: Vec<usize> = (0..n_train).collect();
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut step = 0i32;
    let mut best = (e4, l_qkv.clone(), l_z.clone(), l_out.clone());
    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            order.swap(i, (rng % (i as u64 + 1)) as usize);
        }
        let te = std::time::Instant::now();
        let (mut tr_e, mut tr_n) = (0.0, 0.0);
        for chunk in order.chunks(accum) {
            let m = Mixer::new(
                &mut gpu,
                [&simq(&l_qkv, 4), &simq(&l_z, 4), &a8, &b8, &simq(&l_out, 8)],
            );
            let g_qkv = gpu.zeros(&[QKV * H], DType::F32).unwrap();
            let g_z = gpu.zeros(&[VZ * H], DType::F32).unwrap();
            let g_out = gpu.zeros(&[H * VZ], DType::F32).unwrap();
            for &s in chunk {
                let f = forward(&mut gpu, &m, &core, &d, seq_x(s));
                let (de, dn) = rel_err(&f.y, &y_t[s]);
                tr_e += de;
                tr_n += dn;
                // d(loss)/dy for loss = ||y - y_t||^2 / ||y_t||^2 (scale is
                // irrelevant under Adam; keep it per-sequence normalised).
                let inv = 2.0 / dn as f32;
                let dy: Vec<f32> =
                    f.y.iter()
                        .zip(&y_t[s])
                        .map(|(a, b)| (a - b) * inv)
                        .collect();
                let gdy = up(&mut gpu, &dy);
                let gn = up(&mut gpu, &f.normed);
                if train_out {
                    linear_backward_w(&mut gpu, &gdy, &gn, &g_out, seq, VZ, H, true).unwrap();
                }
                let gdn = gpu.zeros(&[seq * VZ], DType::F32).unwrap();
                linear_backward_x(&mut gpu, &gdy, &m.out, &gdn, seq, VZ, H, false).unwrap();
                let d_normed = gpu.download_f32(&gdn).unwrap();
                let cg = linear_attn_core_backward(&d_normed, &core, &f.acts, &d);
                let gdq = up(&mut gpu, &cg.d_qkv);
                let gdz = up(&mut gpu, &cg.d_z);
                linear_backward_w(&mut gpu, &gdq, &f.x, &g_qkv, seq, H, QKV, true).unwrap();
                linear_backward_w(&mut gpu, &gdz, &f.x, &g_z, seq, H, VZ, true).unwrap();
                for t in [gdy, gn, gdn, gdq, gdz, f.x] {
                    gpu.free_tensor(t).unwrap();
                }
            }
            m.free(&mut gpu);
            step += 1;
            // Cosine decay over the run.
            let total = (epochs * order.len().div_ceil(accum)) as f32;
            let lr = lr * 0.5 * (1.0 + (std::f32::consts::PI * (step - 1) as f32 / total).cos());
            let gq = gpu.download_f32(&g_qkv).unwrap();
            let gz = gpu.download_f32(&g_z).unwrap();
            o_qkv.step(&mut l_qkv, &gq, lr, step);
            o_z.step(&mut l_z, &gz, lr, step);
            if train_out {
                let go = gpu.download_f32(&g_out).unwrap();
                o_out.step(&mut l_out, &go, lr, step);
            }
            for t in [g_qkv, g_z, g_out] {
                gpu.free_tensor(t).unwrap();
            }
        }
        let eh = eval(
            &mut gpu,
            [&simq(&l_qkv, 4), &simq(&l_z, 4), &simq(&l_out, 8)],
        );
        eprintln!(
            "epoch {ep}: train rel err {:.3e}  held-out {eh:.3e}  ({:.0}s)",
            tr_e / tr_n,
            te.elapsed().as_secs_f64()
        );
        if eh < best.0 {
            best = (eh, l_qkv.clone(), l_z.clone(), l_out.clone());
        }
    }
    eprintln!(
        "RESULT layer {layer}: deployed 8-bit {e8:.3e} | 4-bit RTN {e4:.3e} | trained {:.3e} ({:.2}x below RTN, {:.2}x the 8-bit error)",
        best.0,
        e4 / best.0,
        best.0 / e8
    );
    std::fs::create_dir_all(out_dir).unwrap();
    for (name, w) in [("qkv", &best.1), ("z", &best.2), ("out", &best.3)] {
        let bytes: Vec<u8> = w.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(format!("{out_dir}/L{layer:02}.{name}.f32"), bytes).unwrap();
    }
}
