// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

#![allow(
    clippy::collapsible_if,
    clippy::if_same_then_else,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_map_or
)]

//! dflash_convert: Convert a HuggingFace DFlash draft safetensors + config.json
//! into a hipfire `.hfq` file with a dflash metadata section.
//!
//! Usage:
//!     dflash_convert --input <dir_or_hf_id> --output <file.hfq> [--format <token>]
//!
//! Reads a single-file safetensors dump (the z-lab/Qwen3.5-*-DFlash draft
//! layout — no shards in practice at 1-4B params) and rewrites the tensors
//! into the hipfire HFQ container. BF16 weights are preserved by default.
//! `--format f16` produces the compatibility artifact for older cards, while the
//! runtime can also convert a BF16 artifact to F16 when native BF16 WMMA is
//! unavailable. Pass `--format f32` to expand weights to F32.
//! Per-layer norms (`input_layernorm`, `post_attention_layernorm`,
//! `q_norm`, `k_norm`, `hidden_norm`, `norm`) are always F32.
//!
//! Metadata JSON layout:
//!
//! ```json
//! {
//!   "architecture": "dflash",
//!   "config": {<full HF config.json>},
//!   "dflash": {
//!     "block_size": 16,
//!     "mask_token_id": 248070,
//!     "target_layer_ids": [1, 8, 15, 22, 29],
//!     "num_target_layers": 32,
//!     "draft_dtype": "bf16"
//!   },
//!   "tokenizer": null
//! }
//! ```
//!
//! arch_id for the dflash draft is 20. The hipfire loader distinguishes
//! dflash drafts from Qwen3/Qwen3.5 by both arch_id and the presence of
//! the top-level `dflash` key in metadata.

use hipfire_primitives::conv::{
    f32_slice_to_bf16_bytes, f32_slice_to_f16_bytes, plain_dtype_to_f32 as to_f32,
};
use hipfire_primitives::fwht::{cpu_fwht_256, gen_fwht_signs};
use hipfire_quant_format::QuantType;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

// ─── Safetensors Parser (single-file only) ─────────────────────────────────

#[derive(Debug, Clone, serde::Deserialize)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

struct SafetensorsFile {
    _file: File,
    mmap: Mmap,
    header_size: usize,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let header_json = std::str::from_utf8(&mmap[8..8 + header_len])
            .expect("safetensors header is not valid utf8");
        let raw: serde_json::Value =
            serde_json::from_str(header_json).expect("safetensors header JSON parse failed");
        let mut tensors = HashMap::new();
        if let serde_json::Value::Object(map) = raw {
            for (k, v) in map {
                if k == "__metadata__" {
                    continue;
                }
                let meta: TensorMeta = serde_json::from_value(v)
                    .unwrap_or_else(|e| panic!("tensor meta for {k}: {e}"));
                tensors.insert(k, meta);
            }
        }
        Ok(Self {
            _file: file,
            mmap,
            header_size: 8 + header_len,
            tensors,
        })
    }

    fn tensor_data(&self, name: &str) -> Option<(&TensorMeta, &[u8])> {
        let meta = self.tensors.get(name)?;
        let start = self.header_size + meta.data_offsets[0];
        let end = self.header_size + meta.data_offsets[1];
        Some((meta, &self.mmap[start..end]))
    }

    fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensors.keys().cloned().collect();
        names.sort();
        names
    }
}

fn f32_slice_to_f32_bytes(f32_data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(f32_data.len() * 4);
    for &v in f32_data {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn dflash_block_size(config: &serde_json::Value) -> Result<u32, String> {
    config
        .get("block_size")
        .and_then(|value| value.as_u64())
        .or_else(|| {
            config
                .get("dflash_config")
                .and_then(|value| value.get("block_size"))
                .and_then(|value| value.as_u64())
        })
        .and_then(|value| u32::try_from(value).ok())
        .filter(|value| *value > 0)
        .ok_or_else(|| {
            "config.json missing positive block_size (top-level or dflash_config.block_size)"
                .to_string()
        })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftFormat {
    Bf16,
    F16,
    F32,
    Mq3,
    Mq4,
    Mq6,
    /// Non-rotated (plain-basis) int8 G256 — NPU W8A8/W8A16 projection path.
    Oq8,
    /// Non-rotated PURE int4 G256 (4.0625 b/w) — minimum-bandwidth NPU W4A8.
    Oq4,
    /// Non-rotated int4 bulk + `n` int8 overlays per G256 (mixed precision,
    /// e.g. oq4.25 = 3 overlays). Carries the overlay count.
    Oq4Mixed(usize),
}

impl DraftFormat {
    fn from_token(token: Option<&str>) -> Result<Self, String> {
        let Some(token) = token else {
            return Ok(Self::Bf16);
        };
        match token {
            "bf16" => Ok(Self::Bf16),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            "mq3" => Ok(Self::Mq3),
            "mq4" => Ok(Self::Mq4),
            "mq6" => Ok(Self::Mq6),
            "oq8+" => Ok(Self::Oq8),
            "oq4+" => Ok(Self::Oq4),
            mixed if mixed.starts_with("oq") && mixed.ends_with('+') => {
                let bits = &mixed[2..mixed.len() - 1];
                bits.parse::<f32>()
                    .ok()
                    .and_then(mixed_outliers_for_bits)
                    .map(Self::Oq4Mixed)
                    .ok_or_else(|| {
                        format!(
                            "invalid DFLASH format {mixed}: mixed Opus storage must be \
                             oq<4.0625+n/16>+ for n in 1..=62 (for example oq4.25+)"
                        )
                    })
            }
            other => Err(format!(
                "unsupported DFLASH format {other}; expected one of \
                 bf16, f16, f32, mq3, mq4, mq6, oq4+, oq8+, or oq4.25+-style mixed Opus"
            )),
        }
    }

    fn mixed_outliers(self) -> Option<usize> {
        match self {
            Self::Oq4Mixed(count) => Some(count),
            _ => None,
        }
    }

    fn is_plain_opus(self) -> bool {
        matches!(self, Self::Oq8 | Self::Oq4 | Self::Oq4Mixed(_))
    }

    fn canonical_token(self) -> String {
        match self {
            Self::Bf16 => "bf16".to_string(),
            Self::F16 => "f16".to_string(),
            Self::F32 => "f32".to_string(),
            Self::Mq3 => "mq3".to_string(),
            Self::Mq4 => "mq4".to_string(),
            Self::Mq6 => "mq6".to_string(),
            Self::Oq8 => "oq8+".to_string(),
            Self::Oq4 => "oq4+".to_string(),
            Self::Oq4Mixed(count) => format!("oq{}+", 4.0625 + count as f64 / 16.0),
        }
    }

    fn plain_opus_block_bytes(self) -> Option<usize> {
        match self {
            Self::Oq8 => Some(258),
            Self::Oq4 => Some(130),
            Self::Oq4Mixed(count) => Some(130 + 2 * count),
            _ => None,
        }
    }

    fn metadata_name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Mq3 => "mq3",
            Self::Mq4 => "mq4",
            Self::Mq6 => "mq6",
            Self::Oq8 => "oq8",
            // Base token; the mixed overlay count rides in the artifact filename
            // per the canonical naming (e.g. `--oq4.25+.hfq`). The loader keys on
            // per-tensor QuantType, not this string.
            Self::Oq4 | Self::Oq4Mixed(_) => "oq4",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16 (weights), F32 (norms)",
            Self::F16 => "F16 (weights), F32 (norms)",
            Self::F32 => "F32",
            Self::Mq3 => "MQ3-G256 (weights), F32 (norms)",
            Self::Mq4 => "MQ4-G256 (weights), F32 (norms)",
            Self::Mq6 => "MQ6-G256 (weights), F32 (norms)",
            Self::Oq8 => {
                "OQ8-plain (non-rotated int8 G256 weights), F32 (norms) — NPU int8 W8A8/W8A16"
            }
            Self::Oq4 => {
                "OQ4-plain (non-rotated PURE int4 G256, 130 B/group = 4.0625 b/w), \
                 F32 (norms) — NPU int4 W4A8, minimum bandwidth"
            }
            Self::Oq4Mixed(_) => {
                "OQ4-mixed-plain (non-rotated int4 bulk + int8 overlays per G256), \
                 F32 (norms) — NPU int4 W4A8"
            }
        }
    }
}

#[cfg(test)]
mod config_tests {
    use super::{dflash_block_size, DraftFormat};

    #[test]
    fn reads_current_zlab_nested_block_size() {
        let config = serde_json::json!({
            "block_size": null,
            "dflash_config": {"block_size": 16}
        });
        assert_eq!(dflash_block_size(&config).unwrap(), 16);
    }

    #[test]
    fn preserves_legacy_top_level_block_size() {
        let config = serde_json::json!({
            "block_size": 8,
            "dflash_config": {"block_size": 16}
        });
        assert_eq!(dflash_block_size(&config).unwrap(), 8);
    }

    #[test]
    fn bf16_is_the_default_draft_format() {
        assert_eq!(DraftFormat::from_token(None).unwrap(), DraftFormat::Bf16);
        assert_eq!(DraftFormat::Bf16.metadata_name(), "bf16");
        assert_eq!(super::QuantType::BF16 as u8, 16);
    }

    #[test]
    fn f16_remains_an_explicit_compatibility_format() {
        assert_eq!(
            DraftFormat::from_token(Some("f16")).unwrap(),
            DraftFormat::F16
        );
        assert!(DraftFormat::from_token(Some("--f16")).is_err());
    }

    #[test]
    fn canonical_opus_tokens_include_plus_and_exact_mixed_width() {
        assert_eq!(
            DraftFormat::from_token(Some("oq4+")).unwrap(),
            DraftFormat::Oq4
        );
        assert_eq!(
            DraftFormat::from_token(Some("oq8+")).unwrap(),
            DraftFormat::Oq8
        );
        assert_eq!(
            DraftFormat::from_token(Some("oq4.25+")).unwrap(),
            DraftFormat::Oq4Mixed(3)
        );
        assert!(DraftFormat::from_token(Some("oq4")).is_err());
        assert!(DraftFormat::from_token(Some("oq4.2+")).is_err());
    }
}

// ─── FWHT + MQ quantization ───────────────────────────────────────────────

/// MagnumQuant MQ3-G256: FWHT-rotated 3-bit quantization.
/// 104 bytes per 256 weights (0.406 B/w). Same binary layout as HFQ3-G256.
/// Lifted verbatim from hipfire-quantize/main.rs's `quantize_mq3g256`.
fn quantize_mq3g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 104;
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);
        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);

        cpu_fwht_256(&mut group, signs1, signs2);

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 7.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());

        for chunk in 0..32 {
            let ci = chunk * 8;
            let mut q = [0u8; 8];
            for j in 0..8 {
                q[j] = ((group[ci + j] - min_val) * inv_scale + 0.5).clamp(0.0, 7.0) as u8;
            }
            let b0 = (q[0] & 7) | ((q[1] & 7) << 3) | ((q[2] & 3) << 6);
            let b1 = ((q[2] >> 2) & 1) | ((q[3] & 7) << 1) | ((q[4] & 7) << 4) | ((q[5] & 1) << 7);
            let b2 = ((q[5] >> 1) & 3) | ((q[6] & 7) << 2) | ((q[7] & 7) << 5);

            let bo = out_off + 8 + chunk * 3;
            output[bo] = b0;
            output[bo + 1] = b1;
            output[bo + 2] = b2;
        }
    }
    output
}

/// MagnumQuant MQ4-G256: FWHT-rotated 4-bit quantization.
/// 136 bytes per 256 weights (0.531 B/w). Same binary layout as HFQ4-G256;
/// the rotation is baked into the weights so the GEMM kernel just rotates
/// the input x instead of inverse-rotating W.
fn quantize_mq4g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 136;
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);

        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);

        cpu_fwht_256(&mut group, signs1, signs2);

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 15.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());
        for i in 0..128 {
            let lo_q = ((group[2 * i] - min_val) * inv_scale + 0.5) as u8;
            let hi_q = ((group[2 * i + 1] - min_val) * inv_scale + 0.5) as u8;
            output[out_off + 8 + i] = lo_q.min(15) | (hi_q.min(15) << 4);
        }
    }
    output
}

/// MagnumQuant MQ6-G256: FWHT-rotated 6-bit quantization.
/// 200 bytes per 256 weights (0.781 B/w). Same binary layout as HFQ6-G256.
fn quantize_mq6g256(f32_data: &[f32], signs1: &[f32], signs2: &[f32]) -> Vec<u8> {
    let group_size = 256;
    let block_bytes = 200;
    let n = f32_data.len();
    let n_blocks = (n + group_size - 1) / group_size;
    let mut output = vec![0u8; n_blocks * block_bytes];

    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);

        let mut group = [0.0f32; 256];
        let actual_len = end - start;
        group[..actual_len].copy_from_slice(&f32_data[start..end]);
        cpu_fwht_256(&mut group, signs1, signs2);

        let min_val = group.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_val = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let range = max_val - min_val;
        let scale = if range > 0.0 { range / 63.0 } else { 1.0 };
        let inv_scale = if range > 0.0 { 1.0 / scale } else { 0.0 };

        let out_off = b * block_bytes;
        output[out_off..out_off + 4].copy_from_slice(&scale.to_le_bytes());
        output[out_off + 4..out_off + 8].copy_from_slice(&min_val.to_le_bytes());

        for i in (0..256).step_by(4) {
            let q0 = (((group[i] - min_val) * inv_scale + 0.5) as u8).min(63);
            let q1 = (((group[i + 1] - min_val) * inv_scale + 0.5) as u8).min(63);
            let q2 = (((group[i + 2] - min_val) * inv_scale + 0.5) as u8).min(63);
            let q3 = (((group[i + 3] - min_val) * inv_scale + 0.5) as u8).min(63);

            let byte_off = 8 + (i / 4) * 3;
            output[out_off + byte_off] = q0 | (q1 << 6);
            output[out_off + byte_off + 1] = (q1 >> 2) | (q2 << 4);
            output[out_off + byte_off + 2] = (q2 >> 4) | (q3 << 2);
        }
    }

    output
}

/// Non-rotated (plain-basis) OQ8: per-256-group symmetric signed int8, f16 scale.
/// Block = `[f16 scale][256 int8]` = 258 B/group. NO FWHT — the AIE2 int8 kernel
/// (W8A16/W8A8) reads these codes directly and needs no activation rotation.
///
/// Scale = max_abs / 127 (round-to-nearest-even quantization). At 8-bit,
/// clip-search is a no-op vs max-abs (measured: identical on the z-lab 9B
/// drafter — no outliers to clip at 256 levels), so this matches OQ8+ quality
/// while keeping the runtime activation path a plain per-group int8 quant.
/// The final partial group (if `n % 256 != 0`) is zero-padded; padded lanes are
/// never read by the kernel. Dequant oracle: `dequant_oq8_plain`.
fn quantize_oq8_plain(f32_data: &[f32]) -> Vec<u8> {
    let group_size = 256usize;
    let block_bytes = 2 + 256; // f16 scale + 256 signed int8
    let n = f32_data.len();
    let n_blocks = n.div_ceil(group_size);
    let mut output = vec![0u8; n_blocks * block_bytes];
    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);
        let grp = &f32_data[start..end];
        let max_abs = grp.iter().fold(0.0f32, |a, &w| a.max(w.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        let out_off = b * block_bytes;
        let scale_f16 = hipfire_primitives::conv::f32_to_f16(scale);
        output[out_off] = (scale_f16 & 0xFF) as u8;
        output[out_off + 1] = (scale_f16 >> 8) as u8;
        for (i, &w) in grp.iter().enumerate() {
            // round-to-nearest-even, clamp to symmetric signed int8 [-127, 127].
            let q = (w * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            output[out_off + 2 + i] = q as u8;
        }
        // trailing lanes of a partial final group stay 0 (== quantized zero).
    }
    output
}

/// Symmetric clip-search: pick the per-group scale minimising round-trip SSE over
/// a shrink grid, rather than the naive `amax/qmax`. This is the `+` in `oq4.25+`.
/// Mirrors `codecs::symmetric_clipsearch`, kept local like the other plain codecs.
fn clipsearch_plain(group: &[f32], qmax: f32) -> f32 {
    const CLIP_GRID: [f32; 9] = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6];
    let amax = group.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let (mut best_scale, mut best_err) = (amax / qmax, f32::INFINITY);
    for &c in &CLIP_GRID {
        let scale = (c * amax / qmax).max(1e-12);
        let inv = 1.0 / scale;
        let mut err = 0.0f32;
        for &v in group.iter() {
            let q = (v * inv).round().clamp(-qmax, qmax);
            let d = v - q * scale;
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_scale = scale;
        }
    }
    if best_scale > 0.0 {
        best_scale
    } else {
        1.0
    }
}

/// Number of int8 overlay slots per 256-group for a requested mixed bit-width.
///
/// Base cost is 4.0625 b/w (130 B/group = f16 scale + 128 nibbles); each overlay
/// entry is 2 B = 0.0625 b/w. So `bits = 4.0625 + n_out/16`, and `oq4.25` → 3.
/// Matches `hipfire-quantize::main::parse_opus_mixed_format` exactly so the
/// sidecar and the general HFQ pipeline agree on what a name means.
fn mixed_outliers_for_bits(bits: f32) -> Option<usize> {
    let exact = (bits - 4.0625) * 16.0;
    let n = exact.round() as isize;
    if !(1..=62).contains(&n) || (exact - n as f32).abs() > 1e-4 {
        return None;
    }
    Some(n as usize)
}

/// Non-rotated PURE int4 Opus quant — the minimum-bandwidth weight format.
///
/// Per 256-group: `[f16 scale][128 int4 nibbles]` = **130 B/group = 4.0625 b/w**.
/// This is `quantize_oq4_mixed_plain` with zero overlays, and it is the format the
/// AIE2 W4A8 projection kernel wants: the NPU weight path is bandwidth-bound, so
/// *bytes* are the only remaining lever (eight feed-side knobs measured null).
///
/// Deliberately NOT the mixed format. `Oq4MixedPlain` (qt=46) costs
/// `130 + 2·n_out` B/group and buys ~1 dB of SNR across the whole
/// 4.25 → 8.0 b/w range — second-order, while the bytes are first-order. Use this
/// unless a measured acceptance-rate result says otherwise.
///
/// Non-rotated for the same reason as `Oq8Plain`/`Oq4MixedPlain`: a rotated weight
/// basis requires the *activation* to be rotated per dispatch at runtime, which
/// cannot be baked in at HFQ creation. Distinct from the canonical rotated
/// `Oq4G256 = 34` so a rotated consumer can never mis-handle these bytes.
fn quantize_oq4_plain(f32_data: &[f32]) -> Vec<u8> {
    let group_size = 256usize;
    let block_bytes = 130; // [f16 scale][128 nibbles]
    let n = f32_data.len();
    let n_blocks = n.div_ceil(group_size);
    let mut output = vec![0u8; n_blocks * block_bytes];
    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);
        // Partial final group is zero-padded; padded lanes are never read at
        // inference and zero is exactly representable.
        let mut group = [0.0f32; 256];
        group[..end - start].copy_from_slice(&f32_data[start..end]);

        // Clip-search over the int4 grid (qmax=7) — the `+` in oq4+.
        let scale = clipsearch_plain(&group, 7.0);
        let inv = 1.0 / scale;
        let out_off = b * block_bytes;
        let scale_f16 = hipfire_primitives::conv::f32_to_f16(scale);
        output[out_off] = (scale_f16 & 0xFF) as u8;
        output[out_off + 1] = (scale_f16 >> 8) as u8;
        for i in 0..128 {
            let qlo = (group[2 * i] * inv).round().clamp(-7.0, 7.0) as i8;
            let qhi = (group[2 * i + 1] * inv).round().clamp(-7.0, 7.0) as i8;
            output[out_off + 2 + i] = ((qlo as u8) & 0xf) | (((qhi as u8) & 0xf) << 4);
        }
    }
    output
}

/// Dequant oracle for `quantize_oq4_plain` — for round-trip validation.
#[cfg(test)]
fn dequant_oq4_plain(data: &[u8], n: usize) -> Vec<f32> {
    let group_size = 256usize;
    let block_bytes = 130;
    let n_blocks = n.div_ceil(group_size);
    let mut out = Vec::with_capacity(n_blocks * group_size);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        let scale =
            hipfire_primitives::conv::f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
        for i in 0..128 {
            let byte = data[off + 2 + i];
            // sign-extend each nibble from 4 bits
            out.push(scale * ((((byte & 0xf) as i8) << 4 >> 4) as f32));
            out.push(scale * ((((byte >> 4) as i8) << 4 >> 4) as f32));
        }
    }
    out.truncate(n);
    out
}

/// Non-rotated mixed-precision Opus quant: int4 bulk plus a sparse int8 overlay.
///
/// Per 256-group: `[f16 scale][128 int4 nibbles][n_out × (u8 index, i8 value)]`
/// = `130 + 2·n_out` B. At `n_out = 3` that is 136 B/group = **4.25 b/w**.
///
/// Same layout and values as `codecs::quantize_oqplus_compact` (`OqPlusCompact`,
/// qt=36) but WITHOUT the FWHT rotation, for the same reason `Oq8Plain` exists:
/// a rotated weight basis requires the *activation* to be rotated per dispatch at
/// runtime, which cannot be baked in at HFQ creation. The AIE2 W4A8 projection
/// kernel consumes these bytes directly.
///
/// Nibble slots at outlier positions still carry the int4 clamp, so a consumer
/// that ignores the overlay table degrades gracefully to plain int4 rather than
/// reading garbage.
fn quantize_oq4_mixed_plain(f32_data: &[f32], n_out: usize) -> Vec<u8> {
    assert!(
        (1..=62).contains(&n_out),
        "n_out must be 1..=62, got {n_out}"
    );
    let group_size = 256usize;
    let block_bytes = 130 + 2 * n_out;
    let n = f32_data.len();
    let n_blocks = n.div_ceil(group_size);
    let mut output = vec![0u8; n_blocks * block_bytes];
    for b in 0..n_blocks {
        let start = b * group_size;
        let end = (start + group_size).min(n);
        // Partial final group is zero-padded; padded lanes are never read at
        // inference, and zero is exactly representable.
        let mut group = [0.0f32; 256];
        group[..end - start].copy_from_slice(&f32_data[start..end]);

        let (scale, idx) = hipfire_quantize::codecs::mixed_clipsearch(&group, n_out);
        let inv = 1.0 / scale;
        let out_off = b * block_bytes;
        let scale_f16 = hipfire_primitives::conv::f32_to_f16(scale);
        output[out_off] = (scale_f16 & 0xFF) as u8;
        output[out_off + 1] = (scale_f16 >> 8) as u8;

        // Bulk int4 nibbles at every position (outlier slots overridden on load).
        for i in 0..128 {
            let qlo = (group[2 * i] * inv).round().clamp(-7.0, 7.0) as i8;
            let qhi = (group[2 * i + 1] * inv).round().clamp(-7.0, 7.0) as i8;
            output[out_off + 2 + i] = ((qlo as u8) & 0xf) | (((qhi as u8) & 0xf) << 4);
        }
        // Sparse int8 overlay: (u8 index-in-group, i8 value).
        let tbl = out_off + 130;
        for (s, &pos) in idx[..n_out].iter().enumerate() {
            let q8 = (group[pos] * inv).round().clamp(-127.0, 127.0) as i8;
            output[tbl + 2 * s] = pos as u8;
            output[tbl + 2 * s + 1] = q8 as u8;
        }
    }
    output
}

/// Dequant oracle for `quantize_oq4_mixed_plain` — for round-trip validation.
#[cfg(test)]
fn dequant_oq4_mixed_plain(data: &[u8], n: usize, n_out: usize) -> Vec<f32> {
    let group_size = 256usize;
    let block_bytes = 130 + 2 * n_out;
    let n_blocks = n.div_ceil(group_size);
    let mut out = Vec::with_capacity(n_blocks * group_size);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        let scale =
            hipfire_primitives::conv::f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
        let mut grp = [0.0f32; 256];
        // int4 bulk: sign-extend each nibble from 4 bits.
        for i in 0..128 {
            let byte = data[off + 2 + i];
            let lo = ((byte & 0xf) as i8) << 4 >> 4;
            let hi = ((byte >> 4) as i8) << 4 >> 4;
            grp[2 * i] = scale * lo as f32;
            grp[2 * i + 1] = scale * hi as f32;
        }
        // int8 overlay wins where present.
        let tbl = off + 130;
        for s in 0..n_out {
            let pos = data[tbl + 2 * s] as usize;
            let val = data[tbl + 2 * s + 1] as i8;
            grp[pos] = scale * val as f32;
        }
        out.extend_from_slice(&grp);
    }
    out.truncate(n);
    out
}

/// Dequant oracle for `quantize_oq8_plain` — for the round-trip validation.
#[cfg(test)]
fn dequant_oq8_plain(data: &[u8], n: usize) -> Vec<f32> {
    let group_size = 256usize;
    let block_bytes = 2 + 256;
    let n_blocks = n.div_ceil(group_size);
    let mut out = Vec::with_capacity(n_blocks * group_size);
    for b in 0..n_blocks {
        let off = b * block_bytes;
        let scale =
            hipfire_primitives::conv::f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
        for i in 0..group_size {
            let q = data[off + 2 + i] as i8;
            out.push(q as f32 * scale);
        }
    }
    out.truncate(n);
    out
}

// ─── HFQ File Format ──────────────────────────────────────────────────────

const HFQ_MAGIC: &[u8; 4] = b"HFQM";
const HFQ_VERSION: u32 = 1;
const ARCH_ID_DFLASH_DRAFT: u32 = 20;

struct HfqTensor {
    name: String,
    quant_type: QuantType,
    shape: Vec<u32>,
    group_size: u32,
    data: Vec<u8>,
}

fn write_hfq(
    path: &Path,
    arch: u32,
    metadata_json: &str,
    tensors: &[HfqTensor],
) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    let metadata_bytes = metadata_json.as_bytes();

    let header_size = 32u64;
    let metadata_offset = header_size;
    let metadata_size = metadata_bytes.len() as u64;

    let index_offset = metadata_offset + metadata_size;
    let mut index_bytes = Vec::new();
    index_bytes.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for t in tensors {
        let name_bytes = t.name.as_bytes();
        index_bytes.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        index_bytes.extend_from_slice(name_bytes);
        index_bytes.push(t.quant_type as u8);
        index_bytes.push(t.shape.len() as u8);
        for &d in &t.shape {
            index_bytes.extend_from_slice(&d.to_le_bytes());
        }
        index_bytes.extend_from_slice(&t.group_size.to_le_bytes());
        index_bytes.extend_from_slice(&(t.data.len() as u64).to_le_bytes());
    }

    let data_start_unaligned = index_offset + index_bytes.len() as u64;
    let data_offset = (data_start_unaligned + 4095) & !4095;

    f.write_all(HFQ_MAGIC)?;
    f.write_all(&HFQ_VERSION.to_le_bytes())?;
    f.write_all(&arch.to_le_bytes())?;
    f.write_all(&(tensors.len() as u32).to_le_bytes())?;
    f.write_all(&metadata_offset.to_le_bytes())?;
    f.write_all(&data_offset.to_le_bytes())?;

    f.write_all(metadata_bytes)?;
    f.write_all(&index_bytes)?;

    let pad_size = (data_offset - data_start_unaligned) as usize;
    f.write_all(&vec![0u8; pad_size])?;

    for t in tensors {
        f.write_all(&t.data)?;
    }

    Ok(())
}

// ─── Model discovery ───────────────────────────────────────────────────────

fn find_safetensors(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |ext| ext == "safetensors"))
        .collect();
    files.sort();
    files
}

fn resolve_hf_cache_root(path: &Path) -> Option<PathBuf> {
    let snapshots_dir = path.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let refs_main = path.join("refs").join("main");
    if let Ok(revision) = std::fs::read_to_string(&refs_main) {
        let snapshot = snapshots_dir.join(revision.trim());
        if snapshot.join("config.json").exists() {
            return Some(snapshot);
        }
    }

    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&snapshots_dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir() && path.join("config.json").exists())
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

fn resolve_model_path(input: &str) -> String {
    let path = Path::new(input);
    if path.join("config.json").exists() {
        return input.to_string();
    }

    if let Some(snapshot) = resolve_hf_cache_root(path) {
        return snapshot.to_string_lossy().into_owned();
    }

    if input.contains('/') {
        let parts: Vec<&str> = input.splitn(2, '/').collect();
        if parts.len() == 2 {
            let org = parts[0];
            let name = parts[1];
            let home = hipfire_env::home_dir().unwrap_or_default();
            // Join rather than format: `home` is a PathBuf, and string-building
            // a path breaks on any home directory that is not plain UTF-8.
            let cache_root = home
                .join(".cache/huggingface/hub")
                .join(format!("models--{org}--{name}"));
            if let Some(snapshot) = resolve_hf_cache_root(&cache_root) {
                return snapshot.to_string_lossy().into_owned();
            }
        }
    }
    input.to_string()
}

// ─── Tensor classification ────────────────────────────────────────────────

/// Returns true for tensors that must stay in F32 for numerical fidelity:
/// any RMSNorm weight. The rest (Q/K/V/O/fc/gate/up/down projections) can
/// use the selected draft weight format.
fn is_norm_tensor(name: &str) -> bool {
    name.contains("input_layernorm")
        || name.contains("post_attention_layernorm")
        || name.contains("q_norm")
        || name.contains("k_norm")
        || name == "hidden_norm.weight"
        || name == "norm.weight"
        // DFlash2's static per-channel conv kernel. `[2, kernel_size, hidden]`
        // is 20 K values for the whole layer — quantizing it buys nothing and
        // it multiplies the residual stream directly, like a norm weight does.
        || name.ends_with("_conv.base_kernel")
}

/// DFlash2 tables the runtime needs DENSE, kept BF16 regardless of the chosen
/// draft format.
///
/// * the candidate-selector codebooks are `[vocab, rank]` lookups read
///   `top_k + 1` rows per position — a few KB per draft, so their size never
///   touches bandwidth, while 4-bit rounding lands straight on the rank-256
///   transition score;
/// * `kernel_projection` is split into its `prepare`/`finish` halves at LOAD by
///   slicing rows, which only works on a dense tensor — and its output is a
///   convolution coefficient multiplying the residual stream, not a bulk MLP
///   activation. 65 M values across the drafter, ~131 MiB at BF16.
fn is_dflash2_dense_table(name: &str) -> bool {
    name.ends_with("candidate_selector.predecessor_codebook")
        || name.ends_with("candidate_selector.successor_codebook")
        || name.ends_with("_conv.kernel_projection.weight")
        || name == "candidate_selector.hidden_projection.weight"
}

fn parse_int_array(json: &serde_json::Value) -> Vec<i64> {
    json.as_array()
        .map(|a| a.iter().filter_map(|v| v.as_i64()).collect())
        .unwrap_or_default()
}

// ─── Main ─────────────────────────────────────────────────────────────────

/// Validate a `--format` token against the converter's own vocabulary.
///
/// Callers that BUILD a `dflash_convert` command line (the induction
/// orchestrator) used to keep their own copy of this list. It drifted: the
/// converter moved to `--format <token>` and grew oq4+/oq8+/oq4.25+, while the
/// copy still emitted the retired boolean flags. One authority instead.
pub fn validate_format_token(token: &str) -> Result<(), String> {
    DraftFormat::from_token(Some(token)).map(|_| ())
}

pub fn main() {
    let args: Vec<String> = crate::tools::argv();
    let mut input_dir: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut format_token: Option<String> = None;
    let mut target_layers: Option<u64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" => {
                input_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--output" | "-o" => {
                output_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--target-layers" => {
                target_layers = args.get(i + 1).and_then(|v| v.parse().ok());
                if target_layers.is_none() {
                    eprintln!("--target-layers requires the target model's layer count");
                    std::process::exit(1);
                }
                i += 2;
            }
            "--format" => {
                if format_token.is_some() {
                    eprintln!("--format may be specified only once");
                    std::process::exit(1);
                }
                format_token = args.get(i + 1).cloned();
                if format_token.is_none() {
                    eprintln!("--format requires a quant token");
                    std::process::exit(1);
                }
                i += 2;
            }
            "-h" | "--help" => {
                eprintln!(
                    "Usage: dflash_convert --input <dir_or_hf_id> --output <file.hfq> \
                     [--format <bf16|f16|f32|mq3|mq4|mq6|oq4+|oq8+|oq4.25+>] [--target-layers <N>]"
                );
                eprintln!(
                    "  --target-layers  the TARGET model's layer count, for a drafter \
                     whose config.json leaves num_target_layers null"
                );
                eprintln!(
                    "  oq4.25+  non-rotated mixed int4+int8 (3 int8 \
                     overlays per 256-group, 136 B/group)"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown arg: {other}");
                std::process::exit(1);
            }
        }
    }
    let draft_format = DraftFormat::from_token(format_token.as_deref()).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(1);
    });
    let oq4_mixed_outliers = draft_format.mixed_outliers();

    let input_dir = input_dir.expect("--input required");
    let output_path = output_path.expect("--output required");
    let input_dir = resolve_model_path(&input_dir);
    let input_dir = Path::new(&input_dir);
    let output_path = Path::new(&output_path);

    eprintln!("dflash_convert");
    eprintln!("  input : {}", input_dir.display());
    eprintln!("  output: {}", output_path.display());
    // For mixed OQ4 the exact overlay count / byte cost is dynamic, so print the
    // precise line; all fixed formats use the enum's static description().
    if let DraftFormat::Oq4Mixed(n) = draft_format {
        eprintln!(
            "  dtype : OQ{:.4}-plain (non-rotated int4 bulk + {n} int8 overlays per G256, \
             {} B/group), F32 (norms) — NPU int4 W4A8",
            4.0625 + n as f32 / 16.0,
            130 + 2 * n
        );
    } else {
        eprintln!("  dtype : {}", draft_format.description());
    }

    let config_path = input_dir.join("config.json");
    let config_str = std::fs::read_to_string(&config_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", config_path.display()));
    let config: serde_json::Value =
        serde_json::from_str(&config_str).expect("config.json parse failed");

    let architectures = config
        .get("architectures")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let is_dflash = architectures
        .iter()
        .any(|v| v.as_str() == Some("DFlashDraftModel"));
    // DFlash2 (z-lab's newer drafters) is the same 5-layer body plus per-layer
    // attention_conv/mlp_conv and a low-rank candidate_selector. Its tensors and
    // config convert through this path unchanged — the bytes are all carried —
    // so recognize it rather than warning, and RECORD the distinguishing fields
    // below so the runtime can tell the two apart instead of loading a DFlash2
    // artifact as a DFlash1 one and silently ignoring 23 tensors.
    let is_dflash2 = architectures
        .iter()
        .any(|v| v.as_str() == Some("DFlash2DraftModel"));
    if !is_dflash && !is_dflash2 {
        eprintln!(
            "warning: config.json architectures = {architectures:?}; expected DFlashDraftModel or DFlash2DraftModel"
        );
    }

    let dflash_cfg = config
        .get("dflash_config")
        .expect("config.json missing dflash_config block");
    let block_size = dflash_block_size(&config).unwrap_or_else(|error| panic!("{error}"));
    let mask_token_id = dflash_cfg
        .get("mask_token_id")
        .and_then(|v| v.as_u64())
        .expect("dflash_config missing mask_token_id") as u32;
    let target_layer_ids = parse_int_array(
        dflash_cfg
            .get("target_layer_ids")
            .expect("dflash_config missing target_layer_ids"),
    );
    // Newer exports leave this null (the drafter no longer pins its target's
    // depth); the runtime still checks it against the target it is loaded
    // beside, so the operator states it.
    let num_target_layers = config
        .get("num_target_layers")
        .and_then(|v| v.as_u64())
        .or(target_layers)
        .unwrap_or_else(|| {
            eprintln!(
                "config.json has no num_target_layers; pass --target-layers <N> \
                 (the target model's layer count)"
            );
            std::process::exit(1);
        });

    let num_hidden_layers = config
        .get("num_hidden_layers")
        .and_then(|v| v.as_u64())
        .expect("config.json missing num_hidden_layers") as usize;
    let hidden_size = config
        .get("hidden_size")
        .and_then(|v| v.as_u64())
        .expect("config.json missing hidden_size") as usize;
    let num_attention_heads = config
        .get("num_attention_heads")
        .and_then(|v| v.as_u64())
        .expect("config.json missing num_attention_heads") as usize;
    let num_key_value_heads = config
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .expect("config.json missing num_key_value_heads") as usize;
    let head_dim = config
        .get("head_dim")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(hidden_size / num_attention_heads);
    let intermediate_size = config
        .get("intermediate_size")
        .and_then(|v| v.as_u64())
        .expect("config.json missing intermediate_size") as usize;

    eprintln!(
        "  dflash: block_size={}, mask_token_id={}, target_layers={:?}, hidden_layers={}, hidden={}",
        block_size, mask_token_id, target_layer_ids, num_hidden_layers, hidden_size,
    );

    // Metadata JSON for the HFQ file.
    let draft_dtype = draft_format.metadata_name();
    // FWHT sign tables for MQ rotation. Seeds 42/1042 match the engine's
    // `hipfire_rdna::Gpu::ensure_mq_signs()` so quantized weights here can
    // be dequantized/used correctly on GPU at inference.
    let needs_fwht = matches!(
        draft_format,
        DraftFormat::Mq3 | DraftFormat::Mq4 | DraftFormat::Mq6
    );
    let signs1: Vec<f32> = if needs_fwht {
        gen_fwht_signs(42, 256)
    } else {
        Vec::new()
    };
    let signs2: Vec<f32> = if needs_fwht {
        gen_fwht_signs(1042, 256)
    } else {
        Vec::new()
    };
    let metadata = serde_json::json!({
        "architecture": "dflash",
        "config": config,
        "dflash": {
            "block_size": block_size,
            "mask_token_id": mask_token_id,
            "target_layer_ids": target_layer_ids,
            // DFlash generation + the DFlash2-only geometry. `DflashConfig::
            // from_source` keys off `dflash_version` to refuse a DFlash2 artifact
            // until the conv + candidate-selector runtime exists; without these
            // the metadata describes a perfectly valid DFlash1 drafter and the
            // extra tensors are dropped on the floor at load.
            "dflash_version": if is_dflash2 { 2 } else { 1 },
            "selector_rank": dflash_cfg.get("selector_rank").and_then(|v| v.as_u64()),
            "selector_top_k": dflash_cfg.get("selector_top_k").and_then(|v| v.as_u64()),
            "conv_kernel_size": dflash_cfg.get("conv_kernel_size").and_then(|v| v.as_u64()),
            "conv_group_size": dflash_cfg.get("conv_group_size").and_then(|v| v.as_u64()),
            "num_target_layers": num_target_layers,
            // Causal drafters (Qwen4's DFlash2) let a block row see only the
            // block rows up to its own; absent means the bidirectional block.
            "is_causal": config.get("is_causal").and_then(|v| v.as_bool()).unwrap_or(false),
            "sliding_window": config.get("sliding_window").and_then(|v| v.as_u64()),
            "num_hidden_layers": num_hidden_layers,
            "hidden_size": hidden_size,
            "num_attention_heads": num_attention_heads,
            "num_key_value_heads": num_key_value_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate_size,
            "rms_norm_eps": config.get("rms_norm_eps").cloned().unwrap_or_else(|| serde_json::Value::from(1e-6)),
            "rope_theta": config.get("rope_theta").cloned().unwrap_or_else(|| serde_json::Value::from(10_000_000.0)),
            "vocab_size": config.get("vocab_size").cloned(),
            "draft_dtype": draft_dtype,
            // The -plain codecs (OQ8-plain, OQ4.x-plain) are non-rotated: the AIE2
            // kernel reads codes directly and must NOT rotate activations. Explicit
            // so a rotated consumer (canonical Oq8G256=35 / OqPlusCompact=36) can
            // never mis-handle these bytes.
            "rotated": if draft_format.is_plain_opus() {
                serde_json::Value::Bool(false)
            } else {
                serde_json::Value::Null
            },
            // Mixed-precision descriptors. n_out is also recoverable from the block
            // length (130 + 2*n_out), but carrying it explicitly means a loader never
            // has to infer geometry from byte arithmetic.
            "mixed_outliers_per_group": match oq4_mixed_outliers {
                Some(n) => serde_json::Value::from(n),
                None => serde_json::Value::Null,
            },
            "mixed_storage_bits": match oq4_mixed_outliers {
                Some(n) => serde_json::Value::from(4.0625 + n as f64 / 16.0),
                None => serde_json::Value::Null,
            },
            "quant_token": draft_format.canonical_token(),
            "group_size": if draft_format.is_plain_opus() {
                serde_json::Value::from(256)
            } else {
                serde_json::Value::Null
            },
            "block_bytes": draft_format
                .plain_opus_block_bytes()
                .map(serde_json::Value::from)
                .unwrap_or(serde_json::Value::Null),
            "clip_search_recipe": if draft_format.is_plain_opus() {
                serde_json::Value::from("symmetric_grid_v1")
            } else {
                serde_json::Value::Null
            },
            "producer_fingerprint": format!(
                "dflash_convert:{}:plain-opus-v1",
                env!("CARGO_PKG_VERSION")
            ),
        },
        "tokenizer": serde_json::Value::Null,
    });
    let metadata_json = serde_json::to_string(&metadata).unwrap();

    // Load + convert all safetensors files (draft is typically one file).
    let st_files: Vec<SafetensorsFile> = find_safetensors(input_dir)
        .iter()
        .inspect(|p| eprintln!("  loading: {}", p.display()))
        .map(|p| SafetensorsFile::open(p).expect("safetensors open failed"))
        .collect();
    assert!(
        !st_files.is_empty(),
        "no .safetensors files found in input dir"
    );

    let mut name_to_file: Vec<(String, usize)> = Vec::new();
    for (fi, st) in st_files.iter().enumerate() {
        for name in st.tensor_names() {
            name_to_file.push((name, fi));
        }
    }
    name_to_file.sort_by_key(|(name, _)| name.clone());
    eprintln!("  tensors: {}", name_to_file.len());

    let mut hfq_tensors: Vec<HfqTensor> = Vec::with_capacity(name_to_file.len());
    let mut total_params = 0u64;
    let mut total_bytes_out = 0usize;

    for (name, fi) in &name_to_file {
        let (meta, raw) = st_files[*fi]
            .tensor_data(name)
            .expect("tensor lookup failed");
        let n_elements: usize = meta.shape.iter().product();
        total_params += n_elements as u64;

        let f32_data = to_f32(raw, &meta.dtype);

        // Classification rules:
        //   norms → always F32 (small, precision-critical).
        //   other (projections) → selected draft weight format. BF16 is the
        //                         precision-preserving default; F16 remains an
        //                         explicit compatibility artifact.
        // MQ divisibility: quantizers pad the final partial group with
        // zeros. That's safe for weights since the padded lanes are never read
        // at inference. We still require N ≥ 256 to ensure a full first group
        // (per-group scale/min carries meaning).
        let (quant_type, group_size, bytes) = if is_norm_tensor(name) {
            (QuantType::F32, 0u32, f32_slice_to_f32_bytes(&f32_data))
        } else if is_dflash2_dense_table(name) {
            (QuantType::BF16, 0u32, f32_slice_to_bf16_bytes(&f32_data))
        } else if draft_format == DraftFormat::F32 {
            (QuantType::F32, 0u32, f32_slice_to_f32_bytes(&f32_data))
        } else if draft_format == DraftFormat::Mq4 && n_elements >= 256 {
            let q = quantize_mq4g256(&f32_data, &signs1, &signs2);
            (QuantType::MQ4G256, 256u32, q)
        } else if draft_format == DraftFormat::Mq6 && n_elements >= 256 {
            let q = quantize_mq6g256(&f32_data, &signs1, &signs2);
            (QuantType::MQ6G256, 256u32, q)
        } else if draft_format == DraftFormat::Mq3 && n_elements >= 256 {
            let q = quantize_mq3g256(&f32_data, &signs1, &signs2);
            (QuantType::MQ3G256, 256u32, q)
        } else if draft_format == DraftFormat::Oq8 && n_elements >= 256 {
            let q = quantize_oq8_plain(&f32_data);
            (QuantType::Oq8Plain, 256u32, q)
        } else if draft_format == DraftFormat::Oq4 && n_elements >= 256 {
            let q = quantize_oq4_plain(&f32_data);
            (QuantType::Oq4Plain, 256u32, q)
        } else if let DraftFormat::Oq4Mixed(n_out) = draft_format {
            if n_elements >= 256 {
                let q = quantize_oq4_mixed_plain(&f32_data, n_out);
                (QuantType::Oq4MixedPlain, 256u32, q)
            } else {
                (QuantType::BF16, 0u32, f32_slice_to_bf16_bytes(&f32_data))
            }
        } else if draft_format == DraftFormat::F16 {
            (QuantType::F16, 0u32, f32_slice_to_f16_bytes(&f32_data))
        } else {
            (QuantType::BF16, 0u32, f32_slice_to_bf16_bytes(&f32_data))
        };

        total_bytes_out += bytes.len();
        hfq_tensors.push(HfqTensor {
            name: name.clone(),
            quant_type,
            shape: meta.shape.iter().map(|d| *d as u32).collect(),
            group_size,
            data: bytes,
        });
    }

    eprintln!(
        "  total params: {:.3}B ({} tensors)",
        total_params as f64 / 1e9,
        hfq_tensors.len()
    );
    eprintln!(
        "  total out  : {:.2} MiB",
        total_bytes_out as f64 / (1024.0 * 1024.0)
    );

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("mkdir -p output parent");
        }
    }

    write_hfq(
        output_path,
        ARCH_ID_DFLASH_DRAFT,
        &metadata_json,
        &hfq_tensors,
    )
    .expect("write_hfq failed");

    eprintln!("  wrote: {}", output_path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snr_db(w: &[f32], deq: &[f32]) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (a, b) in w.iter().zip(deq) {
            num += ((*a - *b) as f64).powi(2);
            den += (*a as f64).powi(2);
        }
        10.0 * (den / num.max(1e-30)).log10()
    }

    #[test]
    fn oq8_plain_round_trip_smooth_is_near_lossless() {
        // Realistic (outlier-free) weight distribution: per-group int8 at 256
        // levels should clear ~45 dB. This is the weight-only quant ceiling the
        // W8A16 NPU path inherits (real 9B drafter measured ~33 dB end-to-end,
        // lower because errors compound across 5 layers + activation range).
        let n = 256 * 4;
        let w: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.011).sin()) * 0.06).collect();
        let packed = quantize_oq8_plain(&w);
        assert_eq!(packed.len(), 4 * (2 + 256));
        let deq = dequant_oq8_plain(&packed, n);
        let snr = snr_db(&w, &deq);
        assert!(snr > 44.0, "oq8-plain smooth SNR {snr:.1} dB too low");
    }

    #[test]
    fn oq8_plain_round_trip_with_outlier_is_int8_limited() {
        // A per-group outlier sets the group scale and crushes bulk resolution —
        // the known int8 limitation (not a bug). Documents the ~30 dB floor that
        // clip-search does NOT recover at 8 bits on real weights (measured).
        let n = 256 * 4;
        let w: Vec<f32> = (0..n)
            .map(|i| {
                if i % 256 == 0 {
                    0.9
                } else {
                    (i as f32 * 0.017).sin() * 0.08
                }
            })
            .collect();
        let deq = dequant_oq8_plain(&quantize_oq8_plain(&w), n);
        let snr = snr_db(&w, &deq);
        assert!(
            snr > 30.0,
            "oq8-plain outlier SNR {snr:.1} dB unexpectedly low"
        );
    }

    #[test]
    fn oq8_plain_zero_group_is_stable() {
        let w = vec![0.0f32; 256 * 2];
        let packed = quantize_oq8_plain(&w);
        let deq = dequant_oq8_plain(&packed, w.len());
        assert!(deq.iter().all(|&v| v == 0.0));
    }

    /// Decode the int4 bulk only, ignoring the overlay table. Same bytes, same
    /// scale — so diffing this against the full decode isolates exactly what the
    /// sparse int8 overlay contributes.
    fn dequant_bulk_only(data: &[u8], n: usize, n_out: usize) -> Vec<f32> {
        let block_bytes = 130 + 2 * n_out;
        let mut out = Vec::with_capacity(n);
        for b in 0..n.div_ceil(256) {
            let off = b * block_bytes;
            let scale = hipfire_primitives::conv::f16_to_f32(u16::from_le_bytes([
                data[off],
                data[off + 1],
            ]));
            for i in 0..128 {
                let byte = data[off + 2 + i];
                out.push(scale * ((((byte & 0xf) as i8) << 4 >> 4) as f32));
                out.push(scale * ((((byte >> 4) as i8) << 4 >> 4) as f32));
            }
        }
        out.truncate(n);
        out
    }

    #[test]
    fn mixed_bits_to_outliers_matches_canonical_formula() {
        // bits = 4.0625 + n_out/16. Must agree with
        // hipfire-quantize::main::parse_opus_mixed_format, or a sidecar and the
        // general pipeline would disagree about what "oq4.25" means.
        assert_eq!(mixed_outliers_for_bits(4.25), Some(3));
        assert_eq!(mixed_outliers_for_bits(4.125), Some(1));
        assert_eq!(mixed_outliers_for_bits(4.5), Some(7));
        // Not on the 1/16 lattice, or out of range.
        assert_eq!(mixed_outliers_for_bits(4.3), None);
        assert_eq!(mixed_outliers_for_bits(4.0625), None); // n_out = 0
        assert_eq!(mixed_outliers_for_bits(8.0), None);
    }

    #[test]
    fn oq4_25_block_geometry_is_136_bytes() {
        let n = 256 * 4;
        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.011).sin() * 0.06).collect();
        let packed = quantize_oq4_mixed_plain(&w, 3);
        // 130 + 2*3 = 136 B/group => 4.25 bits/weight.
        assert_eq!(packed.len(), 4 * 136);
        assert!((packed.len() as f32 * 8.0 / n as f32 - 4.25).abs() < 1e-6);
    }

    #[test]
    fn oq4_25_overlay_rescues_outlier_groups() {
        // THE POINT OF THE FORMAT. One large value per group sets the scale and
        // crushes int4 resolution for the other 255. Promoting the top-gain slots
        // to int8 should recover a large amount of SNR for 6 bytes per group.
        let n = 256 * 4;
        let w: Vec<f32> = (0..n)
            .map(|i| {
                if i % 256 == 0 {
                    0.9
                } else {
                    (i as f32 * 0.017).sin() * 0.08
                }
            })
            .collect();
        let packed = quantize_oq4_mixed_plain(&w, 3);
        let bulk = snr_db(&w, &dequant_bulk_only(&packed, n, 3));
        let full = snr_db(&w, &dequant_oq4_mixed_plain(&packed, n, 3));
        assert!(
            full > bulk + 6.0,
            "overlay bought only {:.1} dB (bulk {bulk:.1} -> full {full:.1}); \
             the 4.5% byte premium over pure int4 is not being earned",
            full - bulk
        );
    }

    #[test]
    fn oq4_25_sits_between_int4_and_int8_on_smooth_weights() {
        // Sanity on ordering: mixed must beat its own int4 bulk, and must not
        // beat int8 (it stores strictly less information than 8 bits/weight).
        let n = 256 * 4;
        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.011).sin() * 0.06).collect();
        let packed = quantize_oq4_mixed_plain(&w, 3);
        let bulk = snr_db(&w, &dequant_bulk_only(&packed, n, 3));
        let mixed = snr_db(&w, &dequant_oq4_mixed_plain(&packed, n, 3));
        let int8 = snr_db(&w, &dequant_oq8_plain(&quantize_oq8_plain(&w), n));
        assert!(mixed >= bulk, "mixed {mixed:.1} < its own bulk {bulk:.1}");
        assert!(
            mixed < int8,
            "mixed {mixed:.1} dB >= int8 {int8:.1} dB — implausible at 4.25 vs 8 b/w"
        );
    }

    #[test]
    fn oq4_25_zero_group_is_stable() {
        let w = vec![0.0f32; 256 * 2];
        let packed = quantize_oq4_mixed_plain(&w, 3);
        let deq = dequant_oq4_mixed_plain(&packed, w.len(), 3);
        assert!(deq.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn oq4_plain_block_geometry_is_130_bytes() {
        let n = 256 * 4;
        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.011).sin() * 0.06).collect();
        let packed = quantize_oq4_plain(&w);
        // [f16 scale][128 nibbles] = 130 B/group => 4.0625 bits/weight.
        assert_eq!(packed.len(), 4 * 130);
        assert!((packed.len() as f32 * 8.0 / n as f32 - 4.0625).abs() < 1e-6);
    }

    #[test]
    fn oq4_plain_is_cheaper_than_mixed_and_worse_than_int8() {
        // Documents the tradeoff the NPU cares about: pure W4 is the
        // minimum-BYTES format, and bytes are the binding constraint on the NPU
        // weight path. Quality ordering must be int4 < mixed < int8; byte
        // ordering must be the reverse.
        let n = 256 * 8;
        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.011).sin() * 0.06).collect();

        let p4 = quantize_oq4_plain(&w);
        let p425 = quantize_oq4_mixed_plain(&w, 3);
        let p8 = quantize_oq8_plain(&w);
        assert!(p4.len() < p425.len(), "pure W4 must be smaller than mixed");
        assert!(p425.len() < p8.len(), "mixed must be smaller than int8");

        let s4 = snr_db(&w, &dequant_oq4_plain(&p4, n));
        let s425 = snr_db(&w, &dequant_oq4_mixed_plain(&p425, n, 3));
        let s8 = snr_db(&w, &dequant_oq8_plain(&p8, n));
        assert!(
            s4 <= s425,
            "pure W4 {s4:.1} dB should not beat mixed {s425:.1}"
        );
        assert!(s425 < s8, "mixed {s425:.1} dB should not beat int8 {s8:.1}");
        // Sanity floor only. Weight-level int4 round-trip on smooth data; the
        // ~22 dB int8->int4 gap is textbook (~5.5 dB/bit) and is NOT a defect.
        assert!(s4 > 15.0, "pure W4 SNR {s4:.1} dB implausibly low");
    }

    #[test]
    fn oq4_plain_zero_group_is_stable() {
        let w = vec![0.0f32; 256 * 2];
        let packed = quantize_oq4_plain(&w);
        assert!(dequant_oq4_plain(&packed, w.len())
            .iter()
            .all(|&v| v == 0.0));
    }

    #[test]
    fn oq4_plain_partial_final_group_round_trips() {
        let n = 256 * 2 + 100;
        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.023).cos() * 0.05).collect();
        let packed = quantize_oq4_plain(&w);
        assert_eq!(packed.len(), 3 * 130);
        let deq = dequant_oq4_plain(&packed, n);
        assert_eq!(deq.len(), n);
        assert!(snr_db(&w, &deq) > 12.0);
    }

    #[test]
    fn oq4_25_partial_final_group_round_trips() {
        // 2.5 groups: the tail is zero-padded at encode and must not corrupt the
        // live lanes or panic on decode.
        let n = 256 * 2 + 100;
        let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.023).cos() * 0.05).collect();
        let packed = quantize_oq4_mixed_plain(&w, 3);
        assert_eq!(packed.len(), 3 * 136);
        let deq = dequant_oq4_mixed_plain(&packed, n, 3);
        assert_eq!(deq.len(), n);
        assert!(snr_db(&w, &deq) > 20.0);
    }
}
