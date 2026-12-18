//! Does an adapter survive requantization in a weight patch?
//!
//!     weight_patch_fidelity <base.hfq> <patch.hfq> <adapter.lora.hfq> [scale]
//!
//! Per weight: `D = dequant(patch) - dequant(base)` against the change the
//! adapter asks for, `I = s·B A·W` (taken from the dequantized base). Prints the
//! share of `I` present in `D`, `<D,I>/<I,I>` (1 = all of it, 0 = rounded away),
//! and the size of `I` against the base's quantization step noise in `D`.
//! Covers Oq8G256 and Qtip4G256 tensors; others are counted as skipped.

use hipfire_primitives::fwht::{cpu_fwht_256, gen_fwht_signs};
use hipfire_quantize::qtip;
use hipfire_runtime::{hfq::HfqFile, quant};
use hipfire_steer::lora::LoraTarget;
use std::{collections::BTreeMap, path::Path};

fn dequant(qt: u8, data: &[u8], n: usize, cb: &[f32]) -> Option<Vec<f32>> {
    match qt {
        35 => Some(quant::dequant_oq8g256(data, n)),
        42 => {
            let (s1, s2) = (gen_fwht_signs(42, 256), gen_fwht_signs(1042, 256));
            let mut out = Vec::with_capacity(n);
            for block in data.chunks_exact(qtip::QTIP4_BLOCK_BYTES) {
                let (sym, scale) = qtip::unpack_qtip4_group(block);
                let mut g = qtip::decode_group_bits(&sym, scale, cb, 4);
                cpu_fwht_256(&mut g, &s2, &s1);
                out.extend_from_slice(&g);
            }
            Some(out)
        }
        _ => None,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base, patch, lora] = [0, 1, 2].map(|i| Path::new(&args[i]));
    let scale: f32 = args.get(3).map_or(1.0, |s| s.parse().expect("scale"));
    let (base, patch) = (HfqFile::open(base).unwrap(), HfqFile::open(patch).unwrap());
    let ad = hipfire_lora_hfq::read_lora_hfq(lora).unwrap();
    let cb = qtip::build_codebook();
    let mut by: BTreeMap<String, Vec<(f64, f64)>> = BTreeMap::new();
    let mut skipped = 0;
    for d in &ad.deltas {
        let (name, out_side) = match &d.target {
            LoraTarget::Weight { tensor } => (tensor, false),
            LoraTarget::WeightOut { tensor } => (tensor, true),
            LoraTarget::Residual { .. } => continue,
        };
        let (info, bb) = base.tensor_data_vec(name).expect("tensor in base");
        let (pi, pb) = patch.tensor_data_vec(name).expect("tensor in patch");
        let (rows, cols) = (info.shape[0] as usize, info.shape[1] as usize);
        let (Some(w0), Some(w1)) = (
            dequant(info.quant_type, &bb, rows * cols, &cb),
            dequant(pi.quant_type, &pb, rows * cols, &cb),
        ) else {
            skipped += 1;
            continue;
        };
        let mut want = vec![0.0f32; rows * cols];
        for (a, b) in d.a.iter().zip(&d.b) {
            let mut v = vec![0.0f32; cols];
            if out_side {
                for (row, &x) in w0.chunks_exact(cols).zip(a) {
                    v.iter_mut().zip(row).for_each(|(v, &w)| *v += x * w);
                }
            } else {
                v.copy_from_slice(a);
            }
            for (row, &x) in want.chunks_exact_mut(cols).zip(b) {
                row.iter_mut()
                    .zip(&v)
                    .for_each(|(w, &v)| *w += scale * x * v);
            }
        }
        let (mut di, mut ii, mut rest) = (0.0f64, 0.0f64, 0.0f64);
        for ((&i, &a), &b) in want.iter().zip(&w0).zip(&w1) {
            let dd = (b - a) as f64;
            di += dd * i as f64;
            ii += (i as f64).powi(2);
            rest += (dd - i as f64).powi(2);
        }
        let class = name.split('.').skip(4).collect::<Vec<_>>().join(".");
        by.entry(class)
            .or_default()
            .push((di / ii, (ii / rest).sqrt()));
    }
    println!(
        "{:40} {:>4} {:>8} {:>8} {:>8} {:>14}",
        "weight", "n", "min", "mean", "max", "change/noise"
    );
    for (c, v) in by {
        let n = v.len() as f64;
        println!(
            "{c:40} {:>4} {:>8.3} {:>8.3} {:>8.3} {:>14.3}",
            v.len(),
            v.iter().map(|x| x.0).fold(f64::MAX, f64::min),
            v.iter().map(|x| x.0).sum::<f64>() / n,
            v.iter().map(|x| x.0).fold(f64::MIN, f64::max),
            v.iter().map(|x| x.1).sum::<f64>() / n,
        );
    }
    println!("skipped (no CPU decoder here): {skipped}");
}
