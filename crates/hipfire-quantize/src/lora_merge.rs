//! Merge a converted `.lora.hfq` adapter into source-precision weights, for
//! `hipfire-quantize --lora`: the merged tensor then goes through the same
//! quantizer recipe as the base's own.
//!
//! The merge must start from the SOURCE weights. Dequantized weights sit exactly
//! on the base's grid, so a delta under half a step rounds straight back to the
//! weight it started from and the adapter vanishes.
//!
//! The container is written by `hipfire-lora-hfq`, which this crate cannot
//! depend on (it depends on the runtime, which depends on this crate), so the v2
//! metadata is read here directly.

use rayon::prelude::*;
use std::collections::HashMap;

/// One low-rank edit of a `[d_out, d_in]` weight, rank `r`.
pub struct Edit {
    /// false: `W += s·B A` (`A` is `[r, d_in]`).
    /// true: `W = (I + s·B A) W` (`A` is `[r, d_out]`).
    pub out_side: bool,
    pub r: usize,
    pub a: Vec<f32>,
    /// `[r, d_out]`: row `i` is column `i` of `B`.
    pub b: Vec<f32>,
}

pub struct Adapter {
    pub id: String,
    pub scale: f32,
    pub edits: HashMap<String, Vec<Edit>>,
}

/// Build the adapter from its container metadata and a `name -> (shape, f32s)`
/// tensor reader.
pub fn parse(
    metadata_json: &str,
    mut tensor: impl FnMut(&str) -> Result<(Vec<u32>, Vec<f32>), String>,
) -> Result<Adapter, String> {
    let m: serde_json::Value =
        serde_json::from_str(metadata_json).map_err(|e| format!("--lora metadata: {e}"))?;
    let targets = m["targets"].as_array().ok_or(
        "--lora: not a weight-site adapter (no `targets`); convert it with `hipfire lora convert`",
    )?;
    let mut edits: HashMap<String, Vec<Edit>> = HashMap::new();
    for (i, t) in targets.iter().enumerate() {
        let (name, out_side) = match (t["kind"].as_str(), t["tensor"].as_str()) {
            (Some("weight"), Some(n)) => (n, false),
            (Some("weight_out"), Some(n)) => (n, true),
            _ => return Err(format!("--lora: target {i} is not a weight ({t})")),
        };
        let (sa, a) = tensor(&format!("{i}.a"))?;
        let (sb, b) = tensor(&format!("{i}.b"))?;
        if sa.len() != 2 || sb.len() != 2 || sa[0] != sb[0] {
            return Err(format!("--lora: {name}: factor shapes {sa:?} / {sb:?}"));
        }
        edits.entry(name.to_string()).or_default().push(Edit {
            out_side,
            r: sa[0] as usize,
            a,
            b,
        });
    }
    Ok(Adapter {
        id: m["id"].as_str().unwrap_or("").to_string(),
        scale: m["scale"].as_f64().unwrap_or(1.0) as f32,
        edits,
    })
}

/// Apply `edits` at `scale` to the row-major `[d_out, d_in]` weight `w`. Every
/// edit reads the ORIGINAL weight, as the runtime sums deltas off one input.
pub fn merge(
    w: &mut [f32],
    d_out: usize,
    d_in: usize,
    edits: &[Edit],
    scale: f32,
) -> Result<(), String> {
    if w.len() != d_out * d_in {
        return Err(format!("{} weights for shape [{d_out}, {d_in}]", w.len()));
    }
    // Each edit as `W += s · Σ_r b_r ⊗ v_r`, with v_r = a_r or a_r·W.
    let mut rows: Vec<(&[f32], Vec<f32>)> = Vec::new();
    for e in edits {
        let wa = if e.out_side { d_out } else { d_in };
        if e.a.len() != e.r * wa || e.b.len() != e.r * d_out {
            return Err(format!(
                "rank-{} factors A {} B {} do not fit [{d_out}, {d_in}] (out_side {})",
                e.r,
                e.a.len(),
                e.b.len(),
                e.out_side
            ));
        }
        for (a, b) in e.a.chunks_exact(wa).zip(e.b.chunks_exact(d_out)) {
            let v = if e.out_side {
                let mut v = vec![0.0f64; d_in];
                for (row, &ao) in w.chunks_exact(d_in).zip(a) {
                    for (v, &x) in v.iter_mut().zip(row) {
                        *v += ao as f64 * x as f64;
                    }
                }
                v.into_iter().map(|x| x as f32).collect()
            } else {
                a.to_vec()
            };
            rows.push((b, v));
        }
    }
    w.par_chunks_exact_mut(d_in)
        .enumerate()
        .for_each(|(o, row)| {
            for (b, v) in &rows {
                let c = scale * b[o];
                for (x, &vi) in row.iter_mut().zip(v) {
                    *x += c * vi;
                }
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_weight_matches_the_runtime_form() {
        let (d_out, d_in) = (3, 4);
        let w0: Vec<f32> = (0..12).map(|i| (i as f32 * 0.7).sin()).collect();
        let x = [0.3f32, -1.0, 0.5, 2.0];
        let mv = |w: &[f32]| -> Vec<f32> {
            w.chunks_exact(d_in)
                .map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum())
                .collect()
        };
        let y0 = mv(&w0);
        for out_side in [false, true] {
            let input: &[f32] = if out_side { &y0 } else { &x };
            let r = 2;
            let e = Edit {
                out_side,
                r,
                a: (0..r * input.len()).map(|i| (i as f32).cos()).collect(),
                b: (0..r * d_out).map(|i| 0.1 * i as f32 - 0.2).collect(),
            };
            // y += s·B(A·input), the form the LoRA kernels compute.
            let mut want = y0.clone();
            for k in 0..r {
                let t: f32 = e.a[k * input.len()..]
                    .iter()
                    .zip(input)
                    .map(|(a, b)| a * b)
                    .sum();
                for o in 0..d_out {
                    want[o] += 0.5 * e.b[k * d_out + o] * t;
                }
            }
            let mut w = w0.clone();
            merge(&mut w, d_out, d_in, &[e], 0.5).unwrap();
            for (g, w) in mv(&w).iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "out_side {out_side}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn factors_that_do_not_fit_are_refused() {
        let e = Edit {
            out_side: true,
            r: 1,
            a: vec![0.0; 4],
            b: vec![0.0; 3],
        };
        assert!(merge(&mut [0.0; 12], 3, 4, &[e], 1.0).is_err());
    }
}
