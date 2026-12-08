// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! DFlash draft forward pass — native Rust+HIP.
//!
//! Minimal dependency surface: only reads HFQ draft files (arch_id = 20),
//! loads BF16/F16/F32 or supported MQ matrix weights, and runs a bidirectional
//! cross-attention Qwen3-flavored decoder over a block of masked positions.
//!
//! The draft model does not own a vocab head. Its output is the final
//! hidden state per block position; the caller applies the target's
//! `lm_head` to map to logits. This matches the upstream z-lab/dflash
//! reference and lets a single tokenizer / embedding table be shared.
//!
//! Architectural notes:
//! - 5-layer Qwen3 decoder, all full attention, non-causal.
//! - Per-layer cross-attention over `target_hidden` (the projected
//!   concatenation of hidden states from a configured set of target
//!   layers, default `[1, 8, 15, 22, 29]` for a 32-layer target).
//! - Q length = `block_size`, K/V length = `ctx_len + block_size`
//!   (K/V = concat of projected target_hidden and current hidden_states).
//! - MVP simplification: draft has NO persistent KV cache; `k_ctx` /
//!   `v_ctx` are recomputed from the (caller-managed) cumulative
//!   `target_hidden` buffer on every step. This is functionally
//!   equivalent to the reference's cropped draft-KV cache and avoids
//!   one whole layer of persistence bookkeeping.

use crate::hfq::HfqFile;
use crate::weights::WeightTensor;
use hip_bridge::{Graph, GraphExec, HipResult};
use hipfire_primitives::conv::{bf16_bits_to_f32, f32_to_f16_bits};
use hipfire_rdna::{DType, Gpu, GpuTensor};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Narrow borrowed source contract shared by standalone DFLASH HFQM files and
/// namespaced DFLASH components embedded in a compose.v2 bundle.
#[derive(Clone)]
pub struct DflashTensor<'a> {
    pub quant_type: u8,
    pub shape: &'a [u32],
    pub group_size: u32,
    pub data: Cow<'a, [u8]>,
}

pub trait DflashSource {
    fn arch_id(&self) -> u32;
    fn metadata_json(&self) -> &str;
    fn tensor(&self, name: &str) -> Option<DflashTensor<'_>>;
}

impl DflashSource for HfqFile {
    fn arch_id(&self) -> u32 {
        self.arch_id
    }

    fn metadata_json(&self) -> &str {
        &self.metadata_json
    }

    fn tensor(&self, name: &str) -> Option<DflashTensor<'_>> {
        let (info, data) = self.tensor_data_vec(name)?;
        Some(DflashTensor {
            quant_type: info.quant_type,
            shape: &info.shape,
            group_size: info.group_size,
            data: Cow::Owned(data),
        })
    }
}

impl DflashSource for crate::hfq_compose::HfqFileComponentView<'_> {
    fn arch_id(&self) -> u32 {
        self.arch_id()
    }

    fn metadata_json(&self) -> &str {
        self.metadata_json()
    }

    fn tensor(&self, name: &str) -> Option<DflashTensor<'_>> {
        let (info, data) = self.tensor_data_vec(name)?;
        Some(DflashTensor {
            quant_type: info.quant_type,
            shape: &info.shape,
            group_size: info.group_size,
            data: Cow::Owned(data),
        })
    }
}

/// Max rows per call into `gemm_dispatch` for the MQ4/MQ3 (FWHT-rotated)
/// path. The activation rotation scratch (`DflashScratch.mq_x_rot`) is
/// sized to this many rows × `max(inter, q_dim, num_extract * hidden)`,
/// regardless of context length. Calls with `batch > MQ_X_ROT_CHUNK_ROWS`
/// are chunked transparently inside `gemm_dispatch`.
///
/// Sizing rationale: at chunk=1024 and 27B (ne*h = 25600 floats per row),
/// the scratch is `1024 × 25600 × 4 ≈ 100 MB`. The pre-2026-05-15
/// allocator sized this buffer to `max_seq × ne × h`, which at ctx=17K
/// reached 1.74 GB on 27B — a multi-GB waste that scaled with `max_seq`.
/// Chunking adds `ceil(batch / 1024)` extra kernel launches on the
/// first-call `fc` rotation (one-shot per prompt, negligible vs prefill).
const MQ_X_ROT_CHUNK_ROWS: usize = 1024;

// ─── Golden per-op dump (bring-up only) ──────────────────────────────────────
// Gated by `HIPFIRE_DFLASH_GOLDEN_DIR`; writes GPU intermediates as .npy so the
// NPU bring-up (docs/npu/dflash-drafter-npu-plan.md, Phase A/B) can check each
// primitive against the F32 GPU reference. No-op when the env var is unset.
fn dflash_golden_npy(gpu: &mut Gpu, dir: &str, name: &str, t: &GpuTensor, shape: &[usize]) {
    let data = match gpu.download_f32(t) {
        Ok(d) => d,
        Err(e) => {
            tracing::warn!("download {name} failed: {e:?}");
            return;
        }
    };
    let n: usize = shape.iter().product();
    let data = &data[..n.min(data.len())];
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", dims.join(", "))
    };
    let dict = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    let mut header = dict.into_bytes();
    let unpadded = 10 + header.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    header.extend(std::iter::repeat(b' ').take(pad));
    header.push(b'\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1);
    out.push(0);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(&header);
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    let _ = std::fs::create_dir_all(dir);
    if let Err(e) = std::fs::write(format!("{dir}/{name}.npy"), &out) {
        tracing::warn!("write {name} failed: {e}");
    }
}

// ─── Config ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct DflashConfig {
    pub n_layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
    /// DFlash generation: 1 for the classic drafter, 2 for z-lab's DFlash2
    /// (per-layer grouped dynamic causal convs + a candidate selector). Both
    /// DFlash2 GPU kernels exist and are parity-checked against the upstream
    /// reference (`dflash2_grouped_dynamic_conv`, `dflash2_candidate_selector`);
    /// what is still missing is the call sites in `draft_forward_opts` and the
    /// drafting loop, so `from_source` refuses version 2. This geometry is what
    /// those call sites will read once wired.
    pub version: u32,
    /// DFlash2 only: candidate-selector codebook rank, and candidates kept per
    /// position. Zero on DFlash1.
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// DFlash2 only: taps and channel-group width of the dynamic causal conv.
    /// Zero on DFlash1.
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    /// Causal block: row `i` of the draft block attends the whole context and
    /// block rows `0..=i` only (Qwen4's DFlash2). False is the bidirectional
    /// block every earlier drafter uses.
    pub is_causal: bool,
    /// Context keys a block row may attend, counted back from the block; 0 is
    /// unbounded.
    pub sliding_window: usize,
}

impl DflashConfig {
    /// Returns the number of target hidden layers concatenated into fc input.
    pub fn num_extract(&self) -> usize {
        self.target_layer_ids.len()
    }

    /// DFlash2 conv channel groups. One dynamic coefficient per group.
    pub fn conv_groups(&self) -> usize {
        assert!(
            self.conv_group_size > 0 && self.hidden % self.conv_group_size == 0,
            "DFlash2 conv_group_size {} must divide hidden {}",
            self.conv_group_size,
            self.hidden
        );
        self.hidden / self.conv_group_size
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn validate_target_geometry(
        &self,
        target_layers: usize,
        target_hidden: usize,
        target_vocab: usize,
        target_rope_theta: f32,
    ) -> Result<(), String> {
        for (name, draft, target) in [
            ("num_target_layers", self.num_target_layers, target_layers),
            ("hidden_size", self.hidden, target_hidden),
            ("vocab_size", self.vocab_size, target_vocab),
        ] {
            if draft != target {
                return Err(format!(
                    "DFLASH {name} mismatch: draft={draft}, target={target}"
                ));
            }
        }
        if (self.rope_theta - target_rope_theta).abs()
            > 1e-5 * self.rope_theta.abs().max(target_rope_theta.abs()).max(1.0)
        {
            return Err(format!(
                "DFLASH rope_theta mismatch: draft={}, target={target_rope_theta}",
                self.rope_theta
            ));
        }
        if self.block_size == 0 {
            return Err("DFLASH block_size must be non-zero".to_string());
        }
        if self.target_layer_ids.is_empty()
            || self.target_layer_ids.len() > target_layers
            || self
                .target_layer_ids
                .windows(2)
                .any(|pair| pair[0] >= pair[1])
            || self
                .target_layer_ids
                .iter()
                .any(|layer| *layer >= target_layers)
        {
            return Err(format!(
                "DFLASH target_layer_ids {:?} are not a strictly increasing subset of 0..{target_layers}",
                self.target_layer_ids
            ));
        }
        Ok(())
    }

    /// Parse from an HFQ file's metadata JSON. Expects the top-level
    /// `dflash` object written by `dflash_convert`.
    pub fn from_hfq(hfq: &HfqFile) -> Option<Self> {
        Self::from_source(hfq)
    }

    pub fn from_source(source: &(impl DflashSource + ?Sized)) -> Option<Self> {
        if source.arch_id() != 20 {
            return None;
        }
        let meta: serde_json::Value = serde_json::from_str(source.metadata_json()).ok()?;
        let df = meta.get("dflash")?;

        let n_layers = df.get("num_hidden_layers").and_then(|v| v.as_u64())? as usize;
        let hidden = df.get("hidden_size").and_then(|v| v.as_u64())? as usize;
        let intermediate = df.get("intermediate_size").and_then(|v| v.as_u64())? as usize;
        let n_heads = df.get("num_attention_heads").and_then(|v| v.as_u64())? as usize;
        let n_kv_heads = df.get("num_key_value_heads").and_then(|v| v.as_u64())? as usize;
        let head_dim = df
            .get("head_dim")
            .and_then(|v| v.as_u64())
            .unwrap_or((hidden / n_heads) as u64) as usize;
        let vocab_size = df.get("vocab_size").and_then(|v| v.as_u64())? as usize;
        let norm_eps = df
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let rope_theta = df
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000_000.0) as f32;
        // DFlash2 admission. The per-layer attention_conv/mlp_conv are wired
        // into `draft_forward_opts`; the low-rank candidate_selector is NOT yet
        // applied, so the drafter still takes a plain per-position argmax where
        // the reference traces a path through the top-16 candidates. That costs
        // ACCEPTANCE RATE only — spec-decode is lossless by construction, the
        // target verifies every token — but it is not the drafter the checkpoint
        // describes, so say so at load rather than let it look like a bad
        // drafter. Refuse outright if the convs are missing, since without them
        // the body is simply the wrong architecture.
        let version = df
            .get("dflash_version")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let u = |k: &str| df.get(k).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let selector_rank = u("selector_rank");
        let selector_top_k = u("selector_top_k");
        let conv_kernel_size = u("conv_kernel_size");
        let conv_group_size = u("conv_group_size");
        if version >= 2 || selector_rank > 0 {
            if conv_kernel_size == 0 || conv_group_size == 0 {
                tracing::warn!(
                    "DFlash draft REFUSED: DFlash2 drafter without conv geometry \
                     (conv_kernel_size={conv_kernel_size}, conv_group_size={conv_group_size}). \
                     Loading it as DFlash1 would run the wrong architecture."
                );
                return None;
            }
            if source
                .tensor("candidate_selector.hidden_projection.weight")
                .is_some()
            {
                if !dflash2_selector_enabled() {
                    tracing::warn!(
                        "DFlash2 candidate_selector (rank={selector_rank}, \
                         top_k={selector_top_k}) carried by this drafter, NOT applied — \
                         the draft path takes a per-position argmax. Output is correct \
                         either way (the target verifies every token). \
                         HIPFIRE_DFLASH2_SELECTOR=1 applies it, but MEASURED WORSE on \
                         Qwen3.8-27B/DFlash2: tau 2.421 -> 2.25, decode 6.14 -> 5.92."
                    );
                }
            }
        }
        let block_size = df.get("block_size").and_then(|v| v.as_u64())? as usize;
        let mask_token_id = df.get("mask_token_id").and_then(|v| v.as_u64())? as u32;
        let target_layer_ids: Vec<usize> = df
            .get("target_layer_ids")?
            .as_array()?
            .iter()
            .filter_map(|v| v.as_u64().map(|x| x as usize))
            .collect();
        let num_target_layers = df.get("num_target_layers").and_then(|v| v.as_u64())? as usize;
        let is_causal = df
            .get("is_causal")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let sliding_window = u("sliding_window");

        Some(DflashConfig {
            n_layers,
            hidden,
            intermediate,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            norm_eps,
            rope_theta,
            block_size,
            mask_token_id,
            target_layer_ids,
            num_target_layers,
            version,
            selector_rank,
            selector_top_k,
            conv_kernel_size,
            conv_group_size,
            is_causal,
            sliding_window,
        })
    }
}

// ─── Weights ───────────────────────────────────────────────────────────────

/// DFlash2 grouped dynamic causal convolution, one per attention/MLP block.
///
/// The checkpoint stores `base_kernel [2, kernel_size, hidden]` and a single
/// `kernel_projection [2 * kernel_size * groups, hidden]`. The leading 2 is not
/// a tap — it selects `prepare()` (applied to the block's normed input) or
/// `finish()` (applied to the block's output, before the residual add). Both
/// halves are split HERE, at load, so each side is a contiguous `[b, ks*groups]`
/// GEMM result that `dflash2_grouped_dynamic_conv` can read directly; the
/// alternative is one fused GEMM whose two halves interleave per position.
pub struct Dflash2Conv {
    /// `[kernel_size, hidden]` F32 — static per-channel taps for `prepare`.
    pub base_prepare: GpuTensor,
    /// `[kernel_size, hidden]` F32 — static per-channel taps for `finish`.
    pub base_finish: GpuTensor,
    /// `[kernel_size * groups, hidden]` — dynamic coefficients for `prepare`.
    pub proj_prepare: WeightTensor,
    /// `[kernel_size * groups, hidden]` — dynamic coefficients for `finish`.
    pub proj_finish: WeightTensor,
}

/// DFlash2 candidate selector: a rank-`r` triple product that rescores the
/// drafter's top-`k` candidates using the PREVIOUS pick, instead of taking a
/// plain per-position argmax.
///
///   `score[k] = unary[k] + Σ_r predecessor[prev][r] · hidden_proj[r] · successor[cand_k][r]`
///
/// Semantics pinned by [`crate::dflash2::selector_scores`]; the GPU kernel is
/// `dflash2_candidate_selector` and is parity-checked against it.
///
/// Loaded ONLY when the selector is enabled: the two codebooks are
/// `[vocab, rank]` each, which is ~254 MB apiece as f32 on a 248320-token
/// vocab, and paying half a gigabyte for weights nothing reads would be worse
/// than the acceptance they buy.
pub struct Dflash2Selector {
    /// `[rank, hidden]` — projects the drafter hidden state to the codebook
    /// rank. Stays on the GPU: it is a real 256x5120 GEMV per position, and the
    /// only thing that crosses back is `rank` floats.
    pub hidden_projection: WeightTensor,
    /// `[vocab, rank]` F32, HOST-resident — indexed by the PREVIOUS pick.
    ///
    /// Host rather than device on purpose. The selection is a greedy left-to-
    /// right chain (each pick seeds the next predecessor), so it cannot batch
    /// across positions, and the per-position work is 16x256 MACs -- far below
    /// what a kernel launch costs. What the GPU would buy is nothing; what it
    /// would cost is 485 MB of VRAM on a box where the weight pager already
    /// fights for it, plus 17 scattered row copies per position.
    pub predecessor: Vec<f32>,
    /// `[vocab, rank]` F32, HOST-resident — indexed by each candidate token.
    pub successor: Vec<f32>,
    pub rank: usize,
    pub top_k: usize,
}

pub struct DflashLayerWeights {
    pub attn_norm: GpuTensor, // [hidden] — F32, RMSNorm weight
    pub wq: WeightTensor,     // [q_dim, hidden]
    pub wk: WeightTensor,     // [kv_dim, hidden]
    pub wv: WeightTensor,     // [kv_dim, hidden]
    pub wo: WeightTensor,     // [hidden, q_dim]
    pub q_norm: GpuTensor,    // [head_dim] — F32
    pub k_norm: GpuTensor,    // [head_dim] — F32
    pub ffn_norm: GpuTensor,  // [hidden] — F32
    pub w_gate: WeightTensor, // [intermediate, hidden]
    pub w_up: WeightTensor,   // [intermediate, hidden]
    pub w_down: WeightTensor, // [hidden, intermediate]
    /// DFlash2 only. `None` on a DFlash1 drafter.
    pub attn_conv: Option<Dflash2Conv>,
    pub mlp_conv: Option<Dflash2Conv>,
}

pub struct DflashWeights {
    /// `fc`: Linear(num_extract × hidden → hidden). Shape: [hidden, num_extract × hidden].
    pub fc: WeightTensor,
    pub hidden_norm: GpuTensor, // [hidden] — F32
    pub norm: GpuTensor,        // [hidden] — F32, final output norm
    /// Optional vocab-sized additive correction applied by architecture bridges
    /// after the target `lm_head`. This is a training probe sidecar, not part
    /// of the upstream DFlash draft architecture.
    pub logit_bias: Option<GpuTensor>, // [vocab_size] — F32
    pub layers: Vec<DflashLayerWeights>,
    /// True when at least one matrix weight is MQ4G256 or MQ3G256 — drives whether
    /// the draft_forward path needs to allocate FWHT rotation scratches.
    pub has_mq: bool,
    /// DFlash2 candidate selector. `None` on DFlash1, on a checkpoint that does
    /// not carry one, or when it is not enabled.
    pub selector: Option<Dflash2Selector>,
}

/// Load a F32-only tensor (norms, embedding-shaped scalars). Always F32 on GPU.
fn hfq_tensor_f32(
    source: &(impl DflashSource + ?Sized),
    gpu: &mut Gpu,
    name: &str,
    shape: Vec<usize>,
) -> HipResult<GpuTensor> {
    let tensor = source
        .tensor(name)
        .unwrap_or_else(|| panic!("dflash tensor missing: {name}"));
    let f32_data: Vec<f32> = match tensor.quant_type {
        1 => tensor
            .data
            .chunks_exact(2)
            .map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        2 => tensor
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        16 => tensor
            .data
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        q => panic!("dflash: unsupported quant_type {q} for {name}"),
    };
    let expected: usize = shape.iter().product();
    assert_eq!(
        f32_data.len(),
        expected,
        "dflash: shape mismatch for {name}: have {}, expected {}",
        f32_data.len(),
        expected,
    );
    gpu.upload_f32(&f32_data, &shape)
}

/// Load an optional F32-only tensor. Returns `None` when the sidecar does not
/// carry the tensor, preserving compatibility with existing DFlash artifacts.
fn optional_hfq_tensor_f32(
    source: &(impl DflashSource + ?Sized),
    gpu: &mut Gpu,
    name: &str,
    shape: Vec<usize>,
) -> HipResult<Option<GpuTensor>> {
    let Some(tensor) = source.tensor(name) else {
        return Ok(None);
    };
    let f32_data: Vec<f32> = match tensor.quant_type {
        1 => tensor
            .data
            .chunks_exact(2)
            .map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        2 => tensor
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        16 => tensor
            .data
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        q => panic!("dflash: unsupported quant_type {q} for {name}"),
    };
    let expected: usize = shape.iter().product();
    assert_eq!(
        f32_data.len(),
        expected,
        "dflash: shape mismatch for {name}: have {}, expected {}",
        f32_data.len(),
        expected,
    );
    gpu.upload_f32(&f32_data, &shape).map(Some)
}

/// Load a matrix tensor as a `WeightTensor` carrying its native dtype.
/// Supported quant_types:
///   1  (F16)      → native F16, optionally lifted to F32 for legacy A/B.
///   2  (F32)      → uploaded as F32.
///   13 (MQ4-G256) → uploaded raw, kernel dispatch will FWHT-rotate x at use.
///   16 (BF16)     → native BF16 on WMMA arches, host-converted to F16 elsewhere.
///
/// `shape = [m, k]` so m=output_dim and k=input_dim. The HFQ index stores
/// the unaligned byte length; for MQ4 we skip shape verification (the
/// quantized bytes are not a function of m*k alone — group padding can add
/// up to 255 trailing bytes per row group).
fn validate_plain_opus_tensor(
    source: &(impl DflashSource + ?Sized),
    tensor: &DflashTensor<'_>,
    name: &str,
    m: usize,
    k: usize,
) -> usize {
    const GROUP: usize = 256;
    assert_eq!(
        tensor.shape,
        [m as u32, k as u32],
        "dflash {name}: plain Opus logical shape mismatch"
    );
    assert_eq!(
        tensor.group_size, GROUP as u32,
        "dflash {name}: plain Opus group_size must be 256"
    );
    let metadata: serde_json::Value = serde_json::from_str(source.metadata_json())
        .unwrap_or_else(|error| panic!("dflash {name}: invalid metadata JSON: {error}"));
    assert_eq!(
        metadata
            .get("architecture")
            .and_then(|value| value.as_str()),
        Some("dflash"),
        "dflash {name}: plain Opus artifact architecture must be dflash"
    );
    let dflash = metadata
        .get("dflash")
        .unwrap_or_else(|| panic!("dflash {name}: missing dflash metadata block"));
    assert_eq!(
        dflash.get("rotated").and_then(|value| value.as_bool()),
        Some(false),
        "dflash {name}: qt=45/46/47 requires explicit rotated=false"
    );
    let expected_name = if tensor.quant_type == 45 {
        "oq8"
    } else {
        "oq4"
    };
    assert_eq!(
        dflash.get("draft_dtype").and_then(|value| value.as_str()),
        Some(expected_name),
        "dflash {name}: quant_type and draft_dtype disagree"
    );

    let blocks = (m * k).div_ceil(GROUP);
    assert!(blocks > 0, "dflash {name}: zero-sized plain Opus tensor");
    assert_eq!(
        tensor.data.len() % blocks,
        0,
        "dflash {name}: payload length is not an integer number of blocks"
    );
    let block_stride = tensor.data.len() / blocks;
    match tensor.quant_type {
        45 => assert_eq!(block_stride, 258, "dflash {name}: oq8 block must be 258 B"),
        47 => assert_eq!(block_stride, 130, "dflash {name}: oq4 block must be 130 B"),
        46 => {
            assert!(
                block_stride >= 132 && (block_stride - 130) % 2 == 0,
                "dflash {name}: mixed block must be 130 + 2*N bytes"
            );
            let overlays = (block_stride - 130) / 2;
            assert_eq!(
                dflash
                    .get("mixed_outliers_per_group")
                    .and_then(|value| value.as_u64()),
                Some(overlays as u64),
                "dflash {name}: mixed overlay metadata disagrees with payload"
            );
            let expected_bits = 4.0625 + overlays as f64 / 16.0;
            let actual_bits = dflash
                .get("mixed_storage_bits")
                .and_then(|value| value.as_f64())
                .unwrap_or_else(|| panic!("dflash {name}: missing mixed_storage_bits"));
            assert!(
                (actual_bits - expected_bits).abs() <= 1e-6,
                "dflash {name}: mixed_storage_bits={actual_bits} expected {expected_bits}"
            );
        }
        other => panic!("dflash {name}: not a plain Opus quant type: {other}"),
    }
    let expected_token = match tensor.quant_type {
        45 => "oq8+".to_string(),
        47 => "oq4+".to_string(),
        46 => format!("oq{}+", 4.0625 + ((block_stride - 130) / 2) as f64 / 16.0),
        _ => unreachable!(),
    };
    assert_eq!(
        dflash.get("quant_token").and_then(|value| value.as_str()),
        Some(expected_token.as_str()),
        "dflash {name}: quant_token disagrees with payload"
    );
    assert_eq!(
        dflash.get("group_size").and_then(|value| value.as_u64()),
        Some(GROUP as u64),
        "dflash {name}: metadata group_size must be 256"
    );
    assert_eq!(
        dflash.get("block_bytes").and_then(|value| value.as_u64()),
        Some(block_stride as u64),
        "dflash {name}: metadata block_bytes disagrees with payload"
    );
    assert_eq!(
        dflash
            .get("clip_search_recipe")
            .and_then(|value| value.as_str()),
        Some("symmetric_grid_v1"),
        "dflash {name}: unsupported clip-search recipe"
    );
    assert!(
        dflash
            .get("producer_fingerprint")
            .and_then(|value| value.as_str())
            .is_some_and(|value| !value.is_empty()),
        "dflash {name}: missing producer_fingerprint"
    );
    for block in tensor.data.chunks_exact(block_stride) {
        let scale = crate::quant::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        assert!(scale.is_finite(), "dflash {name}: non-finite Opus scale");
    }
    block_stride
}

/// Decode a dense (F16/F32/BF16) tensor to f32 on the host. Only used for the
/// small DFlash2 conv tables, which `dflash_convert` keeps unquantized.
fn dflash_dense_to_f32(name: &str, quant_type: u8, data: &[u8]) -> Vec<f32> {
    match quant_type {
        1 => data
            .chunks_exact(2)
            .map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        2 => data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        16 => data
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        q => panic!("dflash: {name} must be a dense F16/F32/BF16 tensor, got quant_type {q}"),
    }
}

/// Load a contiguous ROW RANGE of a dense `[m_total, k]` tensor as its own
/// `WeightTensor`. `dflash_convert` keeps the DFlash2 conv tables dense, so a
/// row range is a plain byte slice — which is what lets `kernel_projection` be
/// split into its `prepare` and `finish` halves at load instead of at use.
fn hfq_weight_rows(
    source: &(impl DflashSource + ?Sized),
    gpu: &mut Gpu,
    name: &str,
    m_total: usize,
    k: usize,
    row_start: usize,
    row_len: usize,
    use_f16_weights: bool,
) -> HipResult<WeightTensor> {
    let tensor = source
        .tensor(name)
        .unwrap_or_else(|| panic!("dflash tensor missing: {name}"));
    assert!(
        row_start + row_len <= m_total,
        "dflash {name}: rows {row_start}..{} exceed m={m_total}",
        row_start + row_len
    );
    let all = dflash_dense_to_f32(name, tensor.quant_type, tensor.data.as_ref());
    assert_eq!(all.len(), m_total * k, "dflash {name}: size mismatch");
    let slice = &all[row_start * k..(row_start + row_len) * k];
    // These are small (kernel_size × groups × hidden ≈ 3.3 M values); f16 keeps
    // them on the WMMA dispatch rung the rest of the drafter uses.
    if use_f16_weights {
        let bytes: Vec<u8> = slice
            .iter()
            .flat_map(|&v| crate::quant::f32_to_f16(v).to_le_bytes())
            .collect();
        let mut buf = gpu.upload_raw(&bytes, &[slice.len()])?;
        buf.dtype = DType::F16;
        Ok(WeightTensor {
            buf,
            gpu_dtype: DType::F16,
            m: row_len,
            k,
            row_stride: 0,
            paro: None,
            awq_scale: None,
        })
    } else {
        let buf = gpu.upload_f32(slice, &[slice.len()])?;
        Ok(WeightTensor {
            buf,
            gpu_dtype: DType::F32,
            m: row_len,
            k,
            row_stride: 0,
            paro: None,
            awq_scale: None,
        })
    }
}

/// Load one `GroupedDynamicCausalConv`, splitting both of its tables into the
/// `prepare` and `finish` halves. Returns `None` when the layer carries no conv
/// (a DFlash1 drafter).
impl Dflash2Selector {
    /// Pick one draft token: rescore the logits' top-`top_k` candidates against
    /// the PREVIOUS pick and take the best.
    ///
    /// `hidden_proj` is `[rank]`, already projected on the GPU. `prev` is the
    /// token this position follows -- the accepted prefix's last token for
    /// position 0, and the previous PICK thereafter, which is what makes the
    /// chain greedy-sequential and unbatchable across positions.
    ///
    /// Falls back to a plain argmax when `prev` is out of vocab range, so a
    /// bad/absent predecessor degrades to today's behaviour rather than
    /// indexing out of bounds.
    pub fn pick(&self, logits: &[f32], hidden_proj: &[f32], prev: u32) -> u32 {
        crate::dflash2::selector_pick(
            logits,
            hidden_proj,
            prev,
            &self.predecessor,
            &self.successor,
            self.rank,
            self.top_k,
        )
    }
}

/// Whether to load and apply the DFlash2 candidate selector.
///
/// Off by default while its acceptance effect is unmeasured on this family. The
/// drafter's plain argmax is CORRECT either way -- spec decode is lossless by
/// construction because the target verifies every token -- so this trades only
/// acceptance rate, and the codebooks cost ~508 MB.
pub fn dflash2_selector_enabled() -> bool {
    std::env::var("HIPFIRE_DFLASH2_SELECTOR").as_deref() == Ok("1")
}

fn load_dflash2_selector(
    source: &(impl DflashSource + ?Sized),
    gpu: &mut Gpu,
    cfg: &DflashConfig,
    use_f16_weights: bool,
) -> HipResult<Option<Dflash2Selector>> {
    if !dflash2_selector_enabled() || cfg.selector_rank == 0 || cfg.selector_top_k == 0 {
        return Ok(None);
    }
    let hp_name = "candidate_selector.hidden_projection.weight";
    if source.tensor(hp_name).is_none() {
        return Ok(None);
    }
    let (rank, vocab) = (cfg.selector_rank, cfg.vocab_size);
    let codebook = |name: &str| -> Vec<f32> {
        let t = source
            .tensor(name)
            .unwrap_or_else(|| panic!("dflash2 selector: {name} missing"));
        let v = dflash_dense_to_f32(name, t.quant_type, t.data.as_ref());
        assert_eq!(
            v.len(),
            vocab * rank,
            "dflash2 selector {name}: expected [{vocab}, {rank}]"
        );
        v
    };
    let predecessor = codebook("candidate_selector.predecessor_codebook");
    let successor = codebook("candidate_selector.successor_codebook");
    let hidden_projection = hfq_weight_rows(
        source,
        gpu,
        hp_name,
        rank,
        cfg.hidden,
        0,
        rank,
        use_f16_weights,
    )?;
    eprintln!(
        "  DFlash2 candidate selector ENABLED: rank={rank} top_k={} \
         (codebooks {:.0} MB, host)",
        cfg.selector_top_k,
        2.0 * (vocab * rank * 4) as f64 / (1024.0 * 1024.0),
    );
    Ok(Some(Dflash2Selector {
        hidden_projection,
        predecessor,
        successor,
        rank,
        top_k: cfg.selector_top_k,
    }))
}

fn load_dflash2_conv(
    source: &(impl DflashSource + ?Sized),
    gpu: &mut Gpu,
    prefix: &str,
    cfg: &DflashConfig,
    use_f16_weights: bool,
) -> HipResult<Option<Dflash2Conv>> {
    let base_name = format!("{prefix}.base_kernel");
    let Some(base_tensor) = source.tensor(&base_name) else {
        return Ok(None);
    };
    let ks = cfg.conv_kernel_size;
    let groups = cfg.conv_groups();
    let h = cfg.hidden;
    let base = dflash_dense_to_f32(
        &base_name,
        base_tensor.quant_type,
        base_tensor.data.as_ref(),
    );
    assert_eq!(
        base.len(),
        2 * ks * h,
        "dflash {base_name}: expected [2, {ks}, {h}]"
    );
    let proj_name = format!("{prefix}.kernel_projection.weight");
    Ok(Some(Dflash2Conv {
        base_prepare: gpu.upload_f32(&base[..ks * h], &[ks * h])?,
        base_finish: gpu.upload_f32(&base[ks * h..], &[ks * h])?,
        proj_prepare: hfq_weight_rows(
            source,
            gpu,
            &proj_name,
            2 * ks * groups,
            h,
            0,
            ks * groups,
            use_f16_weights,
        )?,
        proj_finish: hfq_weight_rows(
            source,
            gpu,
            &proj_name,
            2 * ks * groups,
            h,
            ks * groups,
            ks * groups,
            use_f16_weights,
        )?,
    }))
}

fn hfq_weight(
    source: &(impl DflashSource + ?Sized),
    gpu: &mut Gpu,
    name: &str,
    m: usize,
    k: usize,
    use_f16_weights: bool,
) -> HipResult<WeightTensor> {
    let tensor = source
        .tensor(name)
        .unwrap_or_else(|| panic!("dflash tensor missing: {name}"));
    let data = tensor.data.as_ref();
    let mut wt = match tensor.quant_type {
        1 => {
            // F16 on disk. Default: upload as F16 (no lift) and dispatch through
            // the mw16 WMMA kernel — 3-5× faster draft at B=16 on gfx1100 than
            // the F32 lift path (which bypassed WMMA entirely via the naive
            // gemm_f32_batched kernel at ~100 GB/s / 10 % peak).
            //
            // HIPFIRE_DRAFT_F16=0 falls back to the legacy F16→F32 lift for
            // A/B comparison.
            if use_f16_weights {
                assert_eq!(
                    data.len(),
                    m * k * 2,
                    "dflash {name} F16 byte-size mismatch"
                );
                let mut buf = gpu.upload_raw(data, &[m * k])?;
                buf.dtype = DType::F16;
                Ok::<WeightTensor, hip_bridge::HipError>(WeightTensor {
                    buf,
                    gpu_dtype: DType::F16,
                    m,
                    k,
                    row_stride: 0,
                    paro: None,
                    awq_scale: None,
                })
            } else {
                let f32_data: Vec<f32> = data
                    .chunks_exact(2)
                    .map(|c| crate::quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect();
                assert_eq!(f32_data.len(), m * k, "dflash {name} F16 size mismatch");
                let buf = gpu.upload_f32(&f32_data, &[m * k])?;
                Ok(WeightTensor {
                    buf,
                    gpu_dtype: DType::F32,
                    m,
                    k,
                    row_stride: 0,
                    paro: None,
                    awq_scale: None,
                })
            }
        }
        2 => {
            let f32_data: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(f32_data.len(), m * k, "dflash {name} F32 size mismatch");
            let buf = gpu.upload_f32(&f32_data, &[m * k])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::F32,
                m,
                k,
                row_stride: 0,
                paro: None,
                awq_scale: None,
            })
        }
        13 => {
            // MQ4-G256: 136 bytes per 256 weights. The buffer is opaque to
            // the engine; the gemm_hfq4g256 kernel reads it directly.
            let buf = gpu.upload_raw(data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ4G256,
                m,
                k,
                row_stride: 0,
                paro: None,
                awq_scale: None,
            })
        }
        16 => {
            assert_eq!(
                data.len(),
                m * k * 2,
                "dflash {name} BF16 byte-size mismatch"
            );
            let gpu_dtype = dflash_bf16_load_dtype(&gpu.arch);
            let mut buf = if gpu_dtype == DType::BF16 {
                gpu.upload_raw(data, &[m * k])?
            } else {
                let f16_data = dflash_bf16_to_f16_bytes(data);
                gpu.upload_raw(&f16_data, &[m * k])?
            };
            buf.dtype = gpu_dtype;
            Ok(WeightTensor {
                buf,
                gpu_dtype,
                m,
                k,
                row_stride: 0,
                paro: None,
                awq_scale: None,
            })
        }
        17 => {
            // MQ3-G256: 104 bytes per 256 weights. Same opaque-buffer pattern
            // as MQ4. Dispatch path (`gemm_dispatch`) routes through
            // `rotate_x_mq_batched` + `gemm_hfq3g256_batched_lmhead`.
            let buf = gpu.upload_raw(data, &[data.len()])?;
            Ok(WeightTensor {
                buf,
                gpu_dtype: DType::MQ3G256,
                m,
                k,
                row_stride: 0,
                paro: None,
                awq_scale: None,
            })
        }
        45 | 46 | 47 => {
            // Plain-basis (non-rotated) NPU sidecar formats. Production keeps
            // the original qt=45/46/47 blocks packed on GPU and dispatches the
            // DFLASH reference HIP kernels directly. The former host-expanded
            // F16 route remains only behind HIPFIRE_DFLASH_OQ_ORACLE=f16.
            const GROUP: usize = 256;
            let n = m * k;
            let n_blocks = n.div_ceil(GROUP);
            let block_bytes = validate_plain_opus_tensor(source, &tensor, name, m, k);
            if !crate::config::get().dflash_oq_f16_oracle {
                let gpu_dtype = match tensor.quant_type {
                    45 => DType::DflashOq8Plain,
                    46 => DType::DflashOq4MixedPlain,
                    47 => DType::DflashOq4Plain,
                    _ => unreachable!(),
                };
                let mut buf = gpu.upload_raw(data, &[data.len()])?;
                buf.dtype = gpu_dtype;
                Ok(WeightTensor {
                    buf,
                    gpu_dtype,
                    m,
                    k,
                    row_stride: block_bytes,
                    paro: None,
                    awq_scale: None,
                })
            } else {
                let mut f32_data = vec![0.0f32; n_blocks * GROUP];
                if tensor.quant_type == 45 {
                    assert_eq!(
                        block_bytes,
                        2 + GROUP,
                        "dflash {name}: oq8-plain block must be 258 B, got {block_bytes}"
                    );
                    for b in 0..n_blocks {
                        let off = b * block_bytes;
                        let scale = crate::quant::f16_to_f32(u16::from_le_bytes([
                            data[off],
                            data[off + 1],
                        ]));
                        for i in 0..GROUP {
                            f32_data[b * GROUP + i] = scale * (data[off + 2 + i] as i8) as f32;
                        }
                    }
                } else if tensor.quant_type == 47 {
                    // PURE int4: block = [f16 scale][128 nibbles] = 130 B/group.
                    // Minimum-bandwidth weight format for the AIE2 W4A8 kernel.
                    assert_eq!(
                        block_bytes, 130,
                        "dflash {name}: oq4-plain block must be 130 B, got {block_bytes}"
                    );
                    for b in 0..n_blocks {
                        let off = b * block_bytes;
                        let scale = crate::quant::f16_to_f32(u16::from_le_bytes([
                            data[off],
                            data[off + 1],
                        ]));
                        let grp = &mut f32_data[b * GROUP..b * GROUP + GROUP];
                        for i in 0..128 {
                            let byte = data[off + 2 + i];
                            grp[2 * i] = scale * (((byte & 0xf) as i8) << 4 >> 4) as f32;
                            grp[2 * i + 1] = scale * (((byte >> 4) as i8) << 4 >> 4) as f32;
                        }
                    }
                } else {
                    // block = [f16 scale][128 nibbles][n_out × (u8 idx, i8 val)]
                    assert!(
                    block_bytes >= 132 && (block_bytes - 130) % 2 == 0,
                    "dflash {name}: oq4-mixed-plain block length {block_bytes} is not 130 + 2·n_out"
                );
                    let n_out = (block_bytes - 130) / 2;
                    for b in 0..n_blocks {
                        let off = b * block_bytes;
                        let scale = crate::quant::f16_to_f32(u16::from_le_bytes([
                            data[off],
                            data[off + 1],
                        ]));
                        let grp = &mut f32_data[b * GROUP..b * GROUP + GROUP];
                        // int4 bulk, nibbles sign-extended from 4 bits.
                        for i in 0..128 {
                            let byte = data[off + 2 + i];
                            grp[2 * i] = scale * (((byte & 0xf) as i8) << 4 >> 4) as f32;
                            grp[2 * i + 1] = scale * (((byte >> 4) as i8) << 4 >> 4) as f32;
                        }
                        // sparse int8 overlay wins wherever present.
                        let tbl = off + 130;
                        for s in 0..n_out {
                            let pos = data[tbl + 2 * s] as usize;
                            grp[pos] = scale * (data[tbl + 2 * s + 1] as i8) as f32;
                        }
                    }
                }
                f32_data.truncate(n);
                // Land in F16, not F32: the F32 draft dispatch goes through
                // gemm_f32_batched, which has a known batch>1 transpose bug (the
                // pure-F32 drafter scores tau=0 for the same reason). F16 is the
                // golden WMMA path, and f16 round-trip is ~-42 dB of headroom
                // below the int8 quantization error being measured here, so it
                // does not perturb the comparison.
                let f16_bytes: Vec<u8> = f32_data
                    .iter()
                    .flat_map(|&v| crate::quant::f32_to_f16(v).to_le_bytes())
                    .collect();
                let buf = gpu.upload_raw(&f16_bytes, &[n])?;
                Ok(WeightTensor {
                    buf,
                    gpu_dtype: DType::F16,
                    m,
                    k,
                    row_stride: 0,
                    paro: None,
                    awq_scale: None,
                })
            }
        }
        q => panic!("dflash: unsupported matrix quant_type {q} for {name}"),
    }?;
    // AWQ sidecar attachment — same pattern as hfq.rs::load_weight_tensor
    // and qwen35.rs::load_weight_tensor. Routed through the centralized
    // `DType::supports_awq_sidecar` allow-list so future widening (MQ6,
    // MQ2, MQ3-Lloyd, MFP4) is a single helper edit. Sidecar absent →
    // `awq_scale` stays None, dispatch path matches the pre-fix behavior.
    if wt.gpu_dtype.supports_awq_sidecar() {
        wt.awq_scale = load_dflash_awq_scale(source, gpu, name, k);
    }
    Ok(wt)
}

fn dflash_bf16_load_dtype(arch: &str) -> DType {
    if hipfire_rdna::arch_caps::gfx_has_wmma(arch) {
        DType::BF16
    } else {
        DType::F16
    }
}

fn dflash_bf16_to_f16_bytes(data: &[u8]) -> Vec<u8> {
    data.chunks_exact(2)
        .flat_map(|chunk| {
            let value = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            f32_to_f16_bits(value).to_le_bytes()
        })
        .collect()
}

fn load_dflash_awq_scale(
    source: &(impl DflashSource + ?Sized),
    gpu: &Gpu,
    weight_name: &str,
    k: usize,
) -> Option<GpuTensor> {
    let sidecar_name = match weight_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.awq_scale.weight"),
        None => format!("{weight_name}.awq_scale.weight"),
    };
    let tensor = source.tensor(&sidecar_name)?;
    if tensor.quant_type != 1 || tensor.shape != [k as u32] {
        tracing::warn!("DFLASH AWQ sidecar {sidecar_name} has incompatible type/shape; skipping");
        return None;
    }
    let f32_bytes: Vec<u8> = tensor
        .data
        .chunks_exact(2)
        .flat_map(|chunk| {
            crate::quant::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])).to_le_bytes()
        })
        .collect();
    gpu.upload_raw(&f32_bytes, &[f32_bytes.len()]).ok()
}

impl DflashWeights {
    pub fn load(gpu: &mut Gpu, hfq: &HfqFile, cfg: &DflashConfig) -> HipResult<Self> {
        Self::load_source(gpu, hfq, cfg)
    }

    pub fn load_source(
        gpu: &mut Gpu,
        source: &(impl DflashSource + ?Sized),
        cfg: &DflashConfig,
    ) -> HipResult<Self> {
        Self::load_source_with_f16(gpu, source, cfg, crate::config::get().draft_f16)
    }

    pub fn load_with_f16(
        gpu: &mut Gpu,
        hfq: &HfqFile,
        cfg: &DflashConfig,
        use_f16_weights: bool,
    ) -> HipResult<Self> {
        Self::load_source_with_f16(gpu, hfq, cfg, use_f16_weights)
    }

    pub fn load_source_with_f16(
        gpu: &mut Gpu,
        hfq: &(impl DflashSource + ?Sized),
        cfg: &DflashConfig,
        use_f16_weights: bool,
    ) -> HipResult<Self> {
        let fc = hfq_weight(
            hfq,
            gpu,
            "fc.weight",
            cfg.hidden,
            cfg.num_extract() * cfg.hidden,
            use_f16_weights,
        )?;
        let hidden_norm = hfq_tensor_f32(hfq, gpu, "hidden_norm.weight", vec![cfg.hidden])?;
        let norm = hfq_tensor_f32(hfq, gpu, "norm.weight", vec![cfg.hidden])?;
        let logit_bias =
            optional_hfq_tensor_f32(hfq, gpu, "logit_bias.weight", vec![cfg.vocab_size])?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("layers.{i}");
            let layer = DflashLayerWeights {
                attn_norm: hfq_tensor_f32(
                    hfq,
                    gpu,
                    &format!("{p}.input_layernorm.weight"),
                    vec![cfg.hidden],
                )?,
                wq: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.self_attn.q_proj.weight"),
                    cfg.q_dim(),
                    cfg.hidden,
                    use_f16_weights,
                )?,
                wk: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.self_attn.k_proj.weight"),
                    cfg.kv_dim(),
                    cfg.hidden,
                    use_f16_weights,
                )?,
                wv: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.self_attn.v_proj.weight"),
                    cfg.kv_dim(),
                    cfg.hidden,
                    use_f16_weights,
                )?,
                wo: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.self_attn.o_proj.weight"),
                    cfg.hidden,
                    cfg.q_dim(),
                    use_f16_weights,
                )?,
                q_norm: hfq_tensor_f32(
                    hfq,
                    gpu,
                    &format!("{p}.self_attn.q_norm.weight"),
                    vec![cfg.head_dim],
                )?,
                k_norm: hfq_tensor_f32(
                    hfq,
                    gpu,
                    &format!("{p}.self_attn.k_norm.weight"),
                    vec![cfg.head_dim],
                )?,
                ffn_norm: hfq_tensor_f32(
                    hfq,
                    gpu,
                    &format!("{p}.post_attention_layernorm.weight"),
                    vec![cfg.hidden],
                )?,
                w_gate: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.mlp.gate_proj.weight"),
                    cfg.intermediate,
                    cfg.hidden,
                    use_f16_weights,
                )?,
                w_up: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.mlp.up_proj.weight"),
                    cfg.intermediate,
                    cfg.hidden,
                    use_f16_weights,
                )?,
                w_down: hfq_weight(
                    hfq,
                    gpu,
                    &format!("{p}.mlp.down_proj.weight"),
                    cfg.hidden,
                    cfg.intermediate,
                    use_f16_weights,
                )?,
                attn_conv: load_dflash2_conv(
                    hfq,
                    gpu,
                    &format!("{p}.attention_conv"),
                    cfg,
                    use_f16_weights,
                )?,
                mlp_conv: load_dflash2_conv(
                    hfq,
                    gpu,
                    &format!("{p}.mlp_conv"),
                    cfg,
                    use_f16_weights,
                )?,
            };
            layers.push(layer);
        }

        let has_mq = std::iter::once(&fc)
            .chain(layers.iter().flat_map(|l| {
                [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].into_iter()
            }))
            .any(|w| matches!(w.gpu_dtype, DType::MQ4G256 | DType::MQ3G256));
        if has_mq {
            // The MQ4 dispatch needs the engine's FWHT sign tables uploaded
            // (matches `gemv_mq4g256_with_rotate`'s setup).
            gpu.ensure_mq_signs()?;
        }

        Ok(DflashWeights {
            fc,
            hidden_norm,
            norm,
            logit_bias,
            layers,
            has_mq,
            selector: load_dflash2_selector(hfq, gpu, cfg, use_f16_weights)?,
        })
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.fc.buf);
        let _ = gpu.free_tensor(self.hidden_norm);
        let _ = gpu.free_tensor(self.norm);
        if let Some(logit_bias) = self.logit_bias {
            let _ = gpu.free_tensor(logit_bias);
        }
        for l in self.layers {
            let _ = gpu.free_tensor(l.attn_norm);
            let _ = gpu.free_tensor(l.wq.buf);
            let _ = gpu.free_tensor(l.wk.buf);
            let _ = gpu.free_tensor(l.wv.buf);
            let _ = gpu.free_tensor(l.wo.buf);
            let _ = gpu.free_tensor(l.q_norm);
            let _ = gpu.free_tensor(l.k_norm);
            let _ = gpu.free_tensor(l.ffn_norm);
            let _ = gpu.free_tensor(l.w_gate.buf);
            let _ = gpu.free_tensor(l.w_up.buf);
            let _ = gpu.free_tensor(l.w_down.buf);
            for conv in [l.attn_conv, l.mlp_conv].into_iter().flatten() {
                let _ = gpu.free_tensor(conv.base_prepare);
                let _ = gpu.free_tensor(conv.base_finish);
                let _ = gpu.free_tensor(conv.proj_prepare.buf);
                let _ = gpu.free_tensor(conv.proj_finish.buf);
            }
        }
    }
}

// ─── Scratch ───────────────────────────────────────────────────────────────

/// Activation buffers for one forward pass. Sized for up to
/// `max_block_size` query positions and up to `max_ctx_len` context
/// positions. A single scratch is reused across all speculative steps.
pub struct DflashScratch {
    pub max_block_size: usize,
    pub max_ctx_len: usize,

    // Block-sized activations (B rows).
    pub x: GpuTensor,             // [B, hidden] — hidden state rolled across layers
    pub x_norm: GpuTensor,        // [B, hidden]
    pub q: GpuTensor,             // [B, q_dim]
    pub k_noise: GpuTensor,       // [B, kv_dim]
    pub v_noise: GpuTensor,       // [B, kv_dim]
    pub gate: GpuTensor,          // [B, intermediate]
    pub up: GpuTensor,            // [B, intermediate]
    pub gate_up: GpuTensor,       // [B, intermediate]
    pub attn_out: GpuTensor,      // [B, q_dim]
    pub attn_proj: GpuTensor,     // [B, hidden]
    pub residual_attn: GpuTensor, // [B, hidden]
    pub residual_ffn: GpuTensor,  // [B, hidden]

    // Context activations (L rows), where L ≤ max_ctx_len.
    pub target_hidden: GpuTensor,      // [L, num_extract × hidden]
    pub target_hidden_proj: GpuTensor, // [L, hidden]
    pub k_ctx: GpuTensor,              // [L, kv_dim]
    pub v_ctx: GpuTensor,              // [L, kv_dim]

    // Concatenated K/V (L + B rows).
    pub k_cat: GpuTensor, // [L + B, kv_dim]
    pub v_cat: GpuTensor, // [L + B, kv_dim]

    // Positions (i32).
    pub positions_q: GpuTensor, // [B]       i32
    pub positions_k: GpuTensor, // [L + B]   i32

    // FWHT rotation scratch for MQ4 weight paths. Sized to the largest
    // single-call requirement: max(max_ctx × num_extract*hidden,
    // max_block × max_layer_K). Allocated only when DflashWeights.has_mq.
    pub mq_x_rot: Option<GpuTensor>,

    // Incremental-upload tracker for `target_hidden`. On each draft_forward
    // call, the caller passes `target_hidden_host` with `l` total rows. If
    // `uploaded_target_hidden_rows` ≤ l and the caller indicates we can
    // stream-append (ctx_slice == None in spec_step_dflash), we upload only
    // the tail [uploaded..l) rows instead of re-sending the full cumulative
    // context. Drops per-cycle H2D from ~90 MB (full ctx at 1100 tokens ×
    // 5 layers × 4096 × 4 B) to (accept+1) × 5 × 4096 × 4 B ≈ 700 KB —
    // saves ~3–5 ms per cycle on mid-length math prompts.
    //
    // Set to 0 by `reset_upload_tracking` (called at new-prompt boundary).
    // draft_forward updates it after each partial upload.
    pub uploaded_target_hidden_rows: usize,

    /// Absolute (pre-compaction) position of every populated row of
    /// `target_hidden` on GPU. Length always equals the number of valid rows.
    /// Used by `spec_step_dflash` to build non-contiguous `positions_k` when
    /// a TriAttention eviction has compacted `target_hidden` out of order.
    /// Seeded during prompt ingestion and updated on every cycle commit and
    /// every eviction mirror. Empty on the ctx_slice=Some path (caller
    /// manages positions explicitly for that diagnostic mode).
    pub target_hidden_abs_positions: Vec<i32>,

    /// Per-layer cache of `k_ctx` and `v_ctx` (post-GEMM-of-target_hidden_proj,
    /// K additionally post-RMSNorm-via-k_norm, both pre-RoPE). Filled
    /// incrementally as draft_forward sees new target_hidden rows.
    ///
    /// The win: without this cache, each `draft_forward` call re-ran 2
    /// big GEMMs per layer over ALL L context rows, even though only the
    /// tail (accept+1 new rows) had changed since the previous cycle. On
    /// 27B at L=512, that cost ~230 ms/cycle. With the cache, only the
    /// delta rows are recomputed and appended — ~5 ms/cycle for typical
    /// τ ≈ 5.
    ///
    /// Lucebox calls the same structure a "rolling target_feat ring" in
    /// its DFlash-on-ggml writeup; this is our equivalent.
    ///
    /// Shapes: each entry is `[max_ctx, kv_dim]` f32.
    pub k_ctx_cached: Vec<GpuTensor>,
    pub v_ctx_cached: Vec<GpuTensor>,

    /// Number of rows valid in `target_hidden_proj`, `k_ctx_cached[*]`, and
    /// `v_ctx_cached[*]`. Rows `[0..draft_ctx_cached_rows)` have finished
    /// all of (a) fc + hidden_norm projection into target_hidden_proj,
    /// (b) per-layer wk/wv GEMMs, (c) per-layer k_norm. They are still
    /// pre-RoPE — RoPE applies to the full concatenated k_cat each cycle
    /// (cheap; memory-bound on tiny kv_dim tensors).
    ///
    /// Reset to 0 on `reset_upload_tracking` (new prompt) and on
    /// eviction via `invalidate_draft_ctx_cache`. Next cycle after a
    /// reset rebuilds the full prefix in one shot — same cost as a
    /// pre-cache cycle, but amortized thereafter.
    pub draft_ctx_cached_rows: usize,

    /// Per-layer, per-B graph cache for the fixed-shape FFN tail inside
    /// `draft_forward_opts`. The attention/context part depends on `ctx_len`;
    /// this FFN subgraph does not, so it can replay across DFlash cycles.
    pub draft_ffn_graphs: Vec<HashMap<usize, (Graph, GraphExec, Vec<Vec<u8>>)>>,
    pub draft_ffn_warmed_up: Vec<HashSet<usize>>,

    /// Synchronize after each draft GEMM without emitting profiler lines.
    /// Experimental arch integrations use this to avoid async kernel hazards
    /// while keeping the generic DFlash fast path unchanged.
    pub sync_gemm: bool,

    /// Optional NPU draft body (Phase 1 reachability seam). When `Some`, and the
    /// context has grown to at least its `l_ctx`, `spec_step_dflash` runs this
    /// serially in place of the GPU `draft_forward_opts`, landing block hidden
    /// into `self.x` rows `1..B`. Off by default; the all-GPU path is unchanged.
    #[cfg(target_os = "linux")]
    pub npu_body: Option<hipfire_xdna::DflashNpuBody>,

    /// Host mirror of the committed-context rows the NPU body needs. Grows by a
    /// targeted D2H of just the newly-scattered tail rows each cycle (the new
    /// "GPU-resident context, host-mirror the tail" feed mode). Layout matches
    /// `target_hidden`: `[rows, num_extract * hidden]` f32. Empty when the NPU
    /// draft is disabled.
    pub npu_target_hidden_host: Vec<f32>,

    /// DFlash2 conv working set. `conv_dyn_*` hold one `[b, kernel_size *
    /// groups]` coefficient block each; both are produced from the SAME input
    /// (the block's normed hidden) before the block runs, because `finish`'s
    /// coefficients are a function of the block's INPUT, not its output.
    /// `conv_tmp` receives the convolution — it cannot be done in place, since
    /// the causal shift reads rows the output would already have overwritten.
    /// `None` on a DFlash1 drafter.
    pub conv_dyn_prepare: Option<GpuTensor>,
    pub conv_dyn_finish: Option<GpuTensor>,
    pub conv_tmp: Option<GpuTensor>,
}

impl DflashScratch {
    pub fn new(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
    ) -> HipResult<Self> {
        Self::new_with_mq(gpu, cfg, max_block_size, max_ctx_len, false)
    }

    /// `with_mq` allocates the FWHT rotation scratch needed when at least
    /// one matrix weight is MQ4-G256. Sized to handle every per-call
    /// rotation in the draft forward.
    pub fn new_with_mq(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
        with_mq: bool,
    ) -> HipResult<Self> {
        Self::new_with_mq_and_sync(gpu, cfg, max_block_size, max_ctx_len, with_mq, false)
    }

    pub fn new_with_mq_and_sync(
        gpu: &mut Gpu,
        cfg: &DflashConfig,
        max_block_size: usize,
        max_ctx_len: usize,
        with_mq: bool,
        sync_gemm: bool,
    ) -> HipResult<Self> {
        let b = max_block_size;
        let l = max_ctx_len;
        let tot = l + b;
        let ne = cfg.num_extract();
        let h = cfg.hidden;
        let inter = cfg.intermediate;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();

        let mq_x_rot = if with_mq {
            // Sized for a CHUNK of the worst-case MQ rotation, not the whole
            // first-call prefix. The rotations called through `gemm_dispatch`
            // are:
            //   - first-call `fc` (target_hidden):  batch up to `l`, w.k = ne*h
            //   - per-cycle wq/wk/wv/gate/up:       batch = b,         w.k = h
            //   - per-cycle wo:                     batch = b,         w.k = q_dim
            //   - per-cycle w_down:                 batch = b,         w.k = intermediate
            //   - first-call wk/wv on prefix:       batch up to `l`,   w.k = h
            //
            // Steady-state cycles only need `b × max(inter, qd, ne*h)`. The
            // first-call rotations against the full prefix used to pin the
            // buffer to `l × ne × h` (1.7 GB at ctx=17K on 27B). That sizing
            // forced VRAM bloat that scales with max_seq.
            //
            // Fix: cap the scratch at `MQ_X_ROT_CHUNK_ROWS × max(inter, qd, ne*h)`
            // floats and chunk any call where `batch × w.k > scratch.size()`
            // inside `gemm_dispatch`. The first-call rotations are split into
            // `ceil(batch / chunk_rows)` smaller GEMMs — adds ~1-2 launches per
            // 1K prefix tokens (negligible vs seconds-scale prefill).
            let widest = MQ_X_ROT_CHUNK_ROWS * std::cmp::max(inter, std::cmp::max(qd, ne * h));
            Some(gpu.alloc_tensor(&[widest], DType::F32)?)
        } else {
            None
        };

        // Per-layer cache buffers for k_ctx/v_ctx (post-norm-for-K, pre-rope).
        // Size each at [max_ctx × kv_dim] f32 = l × kvd × 4 bytes. Memory
        // cost for 16-layer / 4096-ctx / 256-kv_dim draft ≈ 2 × 16 × 4 MB
        // = 128 MB. Trivial vs 24 GB VRAM.
        // DFlash2 conv scratch. Tiny (b × ks × groups is ~10 K floats at B=16)
        // but allocated up front so the captured FFN graph never mallocs.
        let conv_dyn: (Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>) =
            if cfg.version >= 2 && cfg.conv_kernel_size > 0 {
                let coeffs = b * cfg.conv_kernel_size * cfg.conv_groups();
                (
                    Some(gpu.alloc_tensor(&[coeffs], DType::F32)?),
                    Some(gpu.alloc_tensor(&[coeffs], DType::F32)?),
                    Some(gpu.alloc_tensor(&[b * h], DType::F32)?),
                )
            } else {
                (None, None, None)
            };

        let mut k_ctx_cached = Vec::with_capacity(cfg.n_layers);
        let mut v_ctx_cached = Vec::with_capacity(cfg.n_layers);
        let mut draft_ffn_graphs = Vec::with_capacity(cfg.n_layers);
        let mut draft_ffn_warmed_up = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            k_ctx_cached.push(gpu.alloc_tensor(&[l * kvd], DType::F32)?);
            v_ctx_cached.push(gpu.alloc_tensor(&[l * kvd], DType::F32)?);
            draft_ffn_graphs.push(HashMap::new());
            draft_ffn_warmed_up.push(HashSet::new());
        }

        Ok(DflashScratch {
            max_block_size: b,
            max_ctx_len: l,

            x: gpu.alloc_tensor(&[b * h], DType::F32)?,
            x_norm: gpu.alloc_tensor(&[b * h], DType::F32)?,
            q: gpu.alloc_tensor(&[b * qd], DType::F32)?,
            k_noise: gpu.alloc_tensor(&[b * kvd], DType::F32)?,
            v_noise: gpu.alloc_tensor(&[b * kvd], DType::F32)?,
            gate: gpu.alloc_tensor(&[b * inter], DType::F32)?,
            up: gpu.alloc_tensor(&[b * inter], DType::F32)?,
            gate_up: gpu.alloc_tensor(&[b * inter], DType::F32)?,
            attn_out: gpu.alloc_tensor(&[b * qd], DType::F32)?,
            attn_proj: gpu.alloc_tensor(&[b * h], DType::F32)?,
            residual_attn: gpu.alloc_tensor(&[b * h], DType::F32)?,
            residual_ffn: gpu.alloc_tensor(&[b * h], DType::F32)?,

            target_hidden: gpu.alloc_tensor(&[l * ne * h], DType::F32)?,
            target_hidden_proj: gpu.alloc_tensor(&[l * h], DType::F32)?,
            k_ctx: gpu.alloc_tensor(&[l * kvd], DType::F32)?,
            v_ctx: gpu.alloc_tensor(&[l * kvd], DType::F32)?,

            k_cat: gpu.alloc_tensor(&[tot * kvd], DType::F32)?,
            v_cat: gpu.alloc_tensor(&[tot * kvd], DType::F32)?,

            positions_q: gpu.alloc_tensor(&[b], DType::F32)?,
            positions_k: gpu.alloc_tensor(&[tot], DType::F32)?,

            mq_x_rot,
            uploaded_target_hidden_rows: 0,
            target_hidden_abs_positions: Vec::new(),
            k_ctx_cached,
            v_ctx_cached,
            draft_ctx_cached_rows: 0,
            draft_ffn_graphs,
            draft_ffn_warmed_up,
            sync_gemm,
            #[cfg(target_os = "linux")]
            npu_body: None,
            npu_target_hidden_host: Vec::new(),
            conv_dyn_prepare: conv_dyn.0,
            conv_dyn_finish: conv_dyn.1,
            conv_tmp: conv_dyn.2,
        })
    }

    /// Reset the incremental-upload tracker for target_hidden. Call this
    /// at the start of a new prompt / session — otherwise stale tracker
    /// state from a prior prompt would cause the next draft_forward to
    /// skip required rows. Also clears the draft-ctx projection cache so
    /// the first draft_forward after reset does a full rebuild.
    pub fn reset_upload_tracking(&mut self) {
        self.uploaded_target_hidden_rows = 0;
        self.target_hidden_abs_positions.clear();
        self.draft_ctx_cached_rows = 0;
        // New prompt: the NPU host mirror of committed context is stale too.
        self.npu_target_hidden_host.clear();
    }

    /// Enable the Phase-1 serial NPU draft. Loads the DFlash NPU block body from
    /// the on-disk harness artifacts (multicore W4A8 + flash attention + CPU
    /// primitives — the validated body). No-op / error-free on non-Linux.
    ///
    /// `weights_dir` is the `--weights` dir (index.json + w_*.i8/.scale + g_*.f32),
    /// `manifest_path` the flash-attention manifest json, `r14_dir` the packed
    /// r14 array dir. Holds the GPU lock; pins ~3 of npu1's 6 hardware contexts.
    #[cfg(target_os = "linux")]
    pub fn enable_npu_draft(
        &mut self,
        weights_dir: &str,
        manifest_path: &str,
        r14_dir: &str,
    ) -> Result<(), String> {
        let body = hipfire_xdna::DflashNpuBody::load(weights_dir, manifest_path, r14_dir)
            .map_err(|e| format!("load DFlash NPU body: {e:?}"))?;
        self.npu_body = Some(body);
        Ok(())
    }

    /// True when the serial NPU draft is enabled.
    pub fn npu_draft_enabled(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.npu_body.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Run the NPU draft block forward as a serial substitute for
    /// `draft_forward_opts`. Returns `Ok(true)` when the NPU produced the block
    /// (its hidden landed in `self.x` rows `1..B`), or `Ok(false)` when it
    /// declined (disabled, or the context is shorter than the body's fixed
    /// `l_ctx` window) so the caller falls back to the GPU draft.
    ///
    /// Feed: the block's target-embedding rows are already in `self.x[0..B]`
    /// (written by the caller's embedding lookup); this D2Hs them as the seed.
    /// The committed context is host-mirrored incrementally by a targeted D2H of
    /// just the tail rows of `self.target_hidden`, then the last `l_ctx` rows are
    /// windowed and fed to the body. Losslessness holds regardless of the NPU
    /// draft's numeric quality — the target verifies every proposed token.
    pub fn npu_draft_forward(
        &mut self,
        gpu: &mut Gpu,
        position: usize,
        b: usize,
    ) -> HipResult<bool> {
        #[cfg(target_os = "linux")]
        {
            let (l_ctx, h, ne, body_b) = match self.npu_body.as_ref() {
                Some(body) => (
                    body.l_ctx(),
                    body.hidden(),
                    body.num_extract(),
                    body.block_size(),
                ),
                None => return Ok(false),
            };
            // The body bakes a fixed block size (B) and a fixed l_ctx-row context
            // window into its kernels. Decline (fall back to the GPU draft) when
            // this cycle's block size differs — e.g. adaptive-B picked B<16 — or
            // when the context is shorter than the window (early cycles). Both
            // fall back losslessly; the committed digest is unaffected.
            if b != body_b || position < l_ctx {
                return Ok(false);
            }
            let row = ne * h;

            // ── Tail-mirror feed: targeted D2H of the newly-committed rows ─────
            // `target_hidden` on GPU holds `position` committed rows (populated by
            // the seed + per-cycle D2D scatter). Download only rows not yet
            // mirrored. On Phoenix UMA a D2H is a cache-coherent read (cheap).
            let have = self.npu_target_hidden_host.len() / row;
            if have < position {
                let start = have;
                let nrows = position - start;
                let view = self.target_hidden.sub_offset(start * row, nrows * row);
                let tail = gpu.download_f32(&view)?;
                self.npu_target_hidden_host.extend_from_slice(&tail);
            } else if have > position {
                // Rewound/compacted below the mirror — resync the full prefix.
                let view = self.target_hidden.sub_offset(0, position * row);
                let full = gpu.download_f32(&view)?;
                self.npu_target_hidden_host.clear();
                self.npu_target_hidden_host.extend_from_slice(&full);
            }

            // Window: the last l_ctx committed rows.
            let win_start = (position - l_ctx) * row;
            let window = self.npu_target_hidden_host[win_start..win_start + l_ctx * row].to_vec();

            // Seed/noise: the block's target-embedding rows, already in x[0..B].
            let noise = gpu.download_f32(&self.x.sub_offset(0, b * h))?;

            // ── NPU forward ──────────────────────────────────────────────────
            let mut out = vec![0f32; b * h];
            self.npu_body
                .as_mut()
                .expect("npu_body present")
                .forward_block(&window, &noise, &mut out);

            // Land block hidden into x rows 1..B (row 0 is the seed; lm_head
            // reads 1..B). Same buffer layout draft_forward_opts writes.
            let tail_rows = &out[h..b * h];
            let bytes = unsafe {
                std::slice::from_raw_parts(tail_rows.as_ptr() as *const u8, tail_rows.len() * 4)
            };
            let dst = self.x.sub_offset(h, (b - 1) * h);
            gpu.hip.memcpy_htod(&dst.buf, bytes)?;
            if std::env::var("HIPFIRE_DFLASH_NPU_DRAFT_TRACE")
                .ok()
                .as_deref()
                == Some("1")
            {
                tracing::debug!(
                    "cycle: position={position} b={b} l_ctx={l_ctx} (NPU block forward ran)"
                );
            }
            Ok(true)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (gpu, position, b);
            Ok(false)
        }
    }

    /// Invalidate the per-layer k_ctx/v_ctx projection cache. Called from
    /// `apply_eviction_retain_to_draft` (in speculative.rs) when CASK
    /// evicts positions — the cached rows no longer correspond to the
    /// right absolute positions, so the simplest correct thing is to
    /// rebuild on the next cycle. A finer mirror (applying retain_mask
    /// to the cache) could preserve the cache across eviction but adds
    /// complexity; the rebuild cost is bounded by one slow cycle per
    /// eviction which is rare relative to total cycles.
    pub fn invalidate_draft_ctx_cache(&mut self) {
        self.draft_ctx_cached_rows = 0;
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        for per_layer in self.draft_ffn_graphs {
            for (_, (graph, exec, _blobs)) in per_layer {
                let _ = gpu.hip.graph_exec_destroy(exec);
                let _ = gpu.hip.graph_destroy(graph);
            }
        }
        let _ = gpu.free_tensor(self.x);
        let _ = gpu.free_tensor(self.x_norm);
        let _ = gpu.free_tensor(self.q);
        let _ = gpu.free_tensor(self.k_noise);
        let _ = gpu.free_tensor(self.v_noise);
        let _ = gpu.free_tensor(self.gate);
        let _ = gpu.free_tensor(self.up);
        let _ = gpu.free_tensor(self.gate_up);
        let _ = gpu.free_tensor(self.attn_out);
        let _ = gpu.free_tensor(self.attn_proj);
        let _ = gpu.free_tensor(self.residual_attn);
        let _ = gpu.free_tensor(self.residual_ffn);
        let _ = gpu.free_tensor(self.target_hidden);
        let _ = gpu.free_tensor(self.target_hidden_proj);
        let _ = gpu.free_tensor(self.k_ctx);
        let _ = gpu.free_tensor(self.v_ctx);
        let _ = gpu.free_tensor(self.k_cat);
        let _ = gpu.free_tensor(self.v_cat);
        let _ = gpu.free_tensor(self.positions_q);
        let _ = gpu.free_tensor(self.positions_k);
        for t in self.k_ctx_cached {
            let _ = gpu.free_tensor(t);
        }
        for t in self.v_ctx_cached {
            let _ = gpu.free_tensor(t);
        }
        if let Some(t) = self.mq_x_rot {
            let _ = gpu.free_tensor(t);
        }
    }
}

// ─── Forward ───────────────────────────────────────────────────────────────

/// Dispatch a batched GEMM by weight dtype.
///
/// Layout (row-major):
///   x [batch × k]  F32 input activations
///   w.buf [m × k]  weight, format depends on w.gpu_dtype
///   y [batch × m]  F32 output
///
/// For MQ4-G256, the kernel needs the input FWHT-rotated. We do that into
/// `mq_x_rot` (sized to the per-call max in `DflashScratch`), then call the
/// HFQ4-G256 GEMM kernel against the pre-rotated weights.
fn gemm_dispatch(
    gpu: &mut Gpu,
    x: &GpuTensor,
    w: &WeightTensor,
    y: &GpuTensor,
    batch: usize,
    mq_x_rot: Option<&GpuTensor>,
    sync_after: bool,
) -> HipResult<()> {
    // Route HFQ4/MQ4 batched paths through the WMMA lm_head helper — the
    // DFlash draft forward's per-layer projections (wq/wk/wv/wo/gate/up/down)
    // and fc are ALL batched > 1, and share the same "y = A @ x" shape as
    // lm_head. Using the WMMA residual-pre-zeroed path here unlocks ~8-10×
    // on the same matmuls without touching AR-greedy numerics (AR on
    // Qwen3.5 doesn't call `gpu.gemm_hfq4g256` directly — it uses the
    // fused qkvza / gate_up / residual WMMA variants instead).
    // HIPFIRE_DRAFT_GEMM_DUMP=1: per-call (dtype, M, K, B, us, GB/s) dump for
    // draft GEMM triage. Cached via OnceLock so the fast path pays a single
    // atomic load per call rather than an env lookup.
    static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dump = *DUMP.get_or_init(|| crate::config::get().draft_gemm_dump);
    // Calibration tap. No-op unless a `CalibCollector` is armed AND `w.buf`'s
    // address is registered in `gpu.capture_names` — so a drafter-only
    // registration never picks up the target model's projections even though
    // both run on the same `gpu`. Placed BEFORE the dtype dispatch so the
    // captured `x` is the PLAIN-BASIS activation: for MQ3/MQ4 drafters the FWHT
    // rotation happens below, inside the match, and we deliberately do not
    // want the rotated basis in the Hessian (the LDLQ consumer works in the
    // same plain basis as the F16/F32 source weights).
    //
    // The `x` handed in is often a WHOLE scratch tensor sized for
    // `max_block_size` rows while this call only uses `batch ≤ max_block_size`
    // of them (adaptive-B). `CalibCollector::capture` infers the source row
    // stride as `input.numel() / n`, which is only correct when the view's
    // element count is exactly `n × k` — so pass an explicit `batch × w.k`
    // view rather than the oversized scratch, or every row after the first
    // would be copied from the wrong offset.
    if gpu.active_capture.is_some() {
        let x_rows = x.sub_offset(0, batch * w.k);
        gpu.maybe_capture_activation(&w.buf, &x_rows, batch, w.k);
    }
    if dump || sync_after {
        gpu.hip.device_synchronize()?;
    }
    let t0 = if dump {
        Some(std::time::Instant::now())
    } else {
        None
    };
    let result = match w.gpu_dtype {
        DType::F32 => {
            // Naive non-WMMA kernel (~100 GB/s, ~10% of peak) — every other arm
            // here is a WMMA path. An F32 drafter weight means the F16 lift or a
            // quant arm did not apply upstream.
            hipfire_rdna::kernel_trace::record_fallback(
                "dflash gemm: F32 weight -> naive gemm_f32_batched (no WMMA)",
                &format!("m={} k={} batch={batch}", w.m, w.k),
            );
            gpu.gemm_f32_batched(x, &w.buf, y, batch, w.k, w.m)
        }
        DType::F16 => gpu.gemm_f16_batched_lmhead(&w.buf, x, y, w.m, w.k, batch),
        DType::BF16 => gpu.gemm_bf16_x_bf16_wmma(&w.buf, x, y, w.m, w.k, batch),
        DType::HFQ4G256 => gpu.gemm_hfq4g256_batched_lmhead(&w.buf, x, y, w.m, w.k, batch),
        DType::DflashOq8Plain | DType::DflashOq4Plain | DType::DflashOq4MixedPlain => {
            gpu.gemm_dflash_oq_plain(w.gpu_dtype, &w.buf, x, y, w.m, w.k, batch, w.row_stride)
        }
        DType::MQ4G256 => {
            // Chunk on `batch` when the request exceeds the scratch capacity
            // for this w.k. `mq_x_rot` is sized to MQ_X_ROT_CHUNK_ROWS × max(...)
            // — first-call rotations against the full prefix split into
            // `ceil(batch / max_chunk)` GEMMs.
            let scratch = mq_x_rot.expect("MQ4 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                let rot_view = scratch.sub_offset(0, n * w.k);
                // AWQ-aware FWHT rotation. When the drafter weight ships an
                // AWQ sidecar (`w.awq_scale.is_some()`), `_for` dispatches
                // the `x /= awq_scale` + FWHT kernel; otherwise falls
                // through to the plain `rotate_x_mq_batched` and is
                // numerically identical to the prior dispatch.
                if let Err(e) =
                    crate::weights::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                if let Err(e) =
                    gpu.gemm_hfq4g256_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                row += n;
            }
            chunked
        }
        DType::MQ3G256 => {
            // Mirrors the MQ4 path: pre-rotate x via FWHT (same shared signs
            // as MQ4 — rotate_x_mq_batched is dtype-agnostic for the activation
            // side), invalidate the FP16 x cache because the rotated bytes
            // share the same source pointer, then dispatch the HFQ3 batched
            // lm_head WMMA kernel. Chunked symmetrically with MQ4.
            //
            // `fp16_x_source_ptr` is invalidated ONCE before the chunk loop —
            // not per-iteration. The MQ3 dispatch always overwrites the
            // shared rotation scratch from scratch each call (no chunk can
            // re-read FP16 from the previous chunk's output), so the
            // invalidation only needs to fire once per gemm_dispatch entry.
            // Previously the assignment was inside the loop, firing
            // `ceil(batch / max_chunk)` times for no extra correctness.
            let scratch = mq_x_rot.expect("MQ3 dispatch requires mq_x_rot scratch");
            let max_chunk = (scratch.shape[0] / w.k).max(1);
            gpu.fp16_x_source_ptr = std::ptr::null_mut();
            let mut chunked: HipResult<()> = Ok(());
            let mut row = 0;
            while row < batch {
                let n = std::cmp::min(max_chunk, batch - row);
                let x_chunk = x.sub_offset(row * w.k, n * w.k);
                let y_chunk = y.sub_offset(row * w.m, n * w.m);
                let rot_view = scratch.sub_offset(0, n * w.k);
                // Same AWQ-aware FWHT rotation as the MQ4 arm. Drafters
                // that ship MQ3 AWQ sidecars (via the loader fix in
                // `hfq_weight`) now actually receive the `x /= s` divide
                // before the HFQ3 GEMM; pre-fix this silently produced
                // wrong drafts on AWQ-calibrated drafters.
                if let Err(e) =
                    crate::weights::rotate_x_mq_batched_for(gpu, w, &x_chunk, &rot_view, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                if let Err(e) =
                    gpu.gemm_hfq3g256_batched_lmhead(&w.buf, &rot_view, &y_chunk, w.m, w.k, n)
                {
                    chunked = Err(e);
                    break;
                }
                row += n;
            }
            chunked
        }
        other => panic!("dflash gemm_dispatch: unsupported weight dtype {:?}", other),
    };
    if result.is_ok() && (dump || sync_after) {
        gpu.hip.device_synchronize()?;
    }
    if let Some(t) = t0 {
        let us = t.elapsed().as_micros();
        let weight_bytes = match w.gpu_dtype {
            DType::F32 => w.m * w.k * 4,
            DType::F16 | DType::BF16 => w.m * w.k * 2,
            DType::DflashOq8Plain | DType::DflashOq4Plain | DType::DflashOq4MixedPlain => {
                (w.m * w.k).div_ceil(256) * w.row_stride
            }
            // HFQ4/MQ4: 136B per group of 256
            _ => w.m * (w.k / 256).max(1) * 136,
        };
        let bytes = weight_bytes + batch * w.k * 4 + batch * w.m * 4 * 2;
        let gbs = (bytes as f64) / (us.max(1) as f64) / 1000.0;
        tracing::debug!(
            "dtype={:?} M={} K={} B={} us={} bytes={}KB GB/s={:.1}",
            w.gpu_dtype,
            w.m,
            w.k,
            batch,
            us,
            bytes / 1024,
            gbs
        );
    }
    result
}

// ─── DFlash2 grouped dynamic causal conv ───────────────────────────────────

/// `prepare()`: project BOTH coefficient sets from the block's normed input,
/// then convolve that input. `dyn_finish` is left populated for the matching
/// [`dflash2_conv_finish`] call after the block — in the reference, `prepare`
/// returns the finish coefficients and the caller carries them across the
/// attention/MLP body, so they are a function of the block's INPUT.
///
/// `dst` receives the convolution; it must not alias `src`, because tap `k`
/// reads row `t - k`, which an in-place write would already have clobbered.
#[allow(clippy::too_many_arguments)]
fn dflash2_conv_prepare(
    gpu: &mut Gpu,
    conv: &Dflash2Conv,
    kernel_size: usize,
    group_size: usize,
    hidden: usize,
    b: usize,
    src: &GpuTensor,
    dyn_prepare: &GpuTensor,
    dyn_finish: &GpuTensor,
    dst: &GpuTensor,
    mq_x_rot: Option<&GpuTensor>,
    sync_gemm: bool,
) -> HipResult<()> {
    gemm_dispatch(
        gpu,
        src,
        &conv.proj_prepare,
        dyn_prepare,
        b,
        mq_x_rot,
        sync_gemm,
    )?;
    gemm_dispatch(
        gpu,
        src,
        &conv.proj_finish,
        dyn_finish,
        b,
        mq_x_rot,
        sync_gemm,
    )?;
    gpu.dflash2_grouped_dynamic_conv(
        src,
        dyn_prepare,
        &conv.base_prepare,
        dst,
        b,
        hidden,
        kernel_size,
        group_size,
    )
}

/// `finish()`: convolve the block's OUTPUT with the coefficients [`dflash2_conv_prepare`]
/// stashed in `dyn_finish`, plus the second static kernel.
#[allow(clippy::too_many_arguments)]
fn dflash2_conv_finish(
    gpu: &mut Gpu,
    conv: &Dflash2Conv,
    kernel_size: usize,
    group_size: usize,
    hidden: usize,
    b: usize,
    src: &GpuTensor,
    dyn_finish: &GpuTensor,
    dst: &GpuTensor,
) -> HipResult<()> {
    gpu.dflash2_grouped_dynamic_conv(
        src,
        dyn_finish,
        &conv.base_finish,
        dst,
        b,
        hidden,
        kernel_size,
        group_size,
    )
}

/// Copy `src` back over `dst` so the conv stays transparent to every call site
/// downstream (q/k/v projections, residual adds, golden dumps).
fn dflash2_conv_writeback(
    gpu: &mut Gpu,
    dst: &GpuTensor,
    src: &GpuTensor,
    bytes: usize,
    graph_safe: bool,
) -> HipResult<()> {
    if graph_safe {
        gpu.memcpy_dtod_auto(&dst.buf, &src.buf, bytes)
    } else {
        gpu.hip.memcpy_dtod(&dst.buf, &src.buf, bytes)
    }
}

fn begin_draft_ffn_graph_capture(gpu: &mut Gpu) -> HipResult<()> {
    gpu.capture_blobs.clear();
    gpu.capture_mode = true;
    let stream = gpu
        .active_stream
        .as_ref()
        .expect("draft FFN graph capture requires an explicit stream");
    gpu.hip.stream_begin_capture(stream, 0)
}

fn end_draft_ffn_graph_capture(gpu: &mut Gpu) -> HipResult<(Graph, GraphExec, Vec<Vec<u8>>)> {
    gpu.capture_mode = false;
    let stream = gpu.active_stream.as_ref().unwrap();
    let graph = gpu.hip.stream_end_capture(stream)?;
    let exec = gpu.hip.graph_instantiate(&graph)?;
    let blobs = std::mem::take(&mut gpu.capture_blobs);
    Ok((graph, exec, blobs))
}

fn abort_draft_ffn_graph_capture(gpu: &mut Gpu) {
    if gpu.capture_mode {
        if let Some(stream) = gpu.active_stream.as_ref() {
            let _ = gpu.hip.stream_end_capture(stream);
        }
        gpu.capture_mode = false;
    }
    gpu.capture_blobs.clear();
}

#[allow(clippy::too_many_arguments)]
fn draft_ffn_layer(
    gpu: &mut Gpu,
    layer: &DflashLayerWeights,
    scratch: &mut DflashScratch,
    b: usize,
    h: usize,
    eps: f32,
    conv_geom: Option<(usize, usize)>,
    graph_safe: bool,
) -> HipResult<()> {
    if graph_safe {
        gpu.memcpy_dtod_auto(&scratch.residual_ffn.buf, &scratch.x.buf, (b * h) * 4)?;
    } else {
        gpu.hip
            .memcpy_dtod(&scratch.residual_ffn.buf, &scratch.x.buf, (b * h) * 4)?;
    }

    gpu.rmsnorm_batched(&scratch.x, &layer.ffn_norm, &scratch.x_norm, b, h, eps)?;
    // DFlash2 `mlp_conv.prepare` — between post_attention_layernorm and the MLP.
    if let (Some(conv), Some((ks, gs))) = (layer.mlp_conv.as_ref(), conv_geom) {
        let tmp = scratch.conv_tmp.as_ref().expect("dflash2 conv scratch");
        dflash2_conv_prepare(
            gpu,
            conv,
            ks,
            gs,
            h,
            b,
            &scratch.x_norm,
            scratch
                .conv_dyn_prepare
                .as_ref()
                .expect("dflash2 conv scratch"),
            scratch
                .conv_dyn_finish
                .as_ref()
                .expect("dflash2 conv scratch"),
            tmp,
            scratch.mq_x_rot.as_ref(),
            scratch.sync_gemm,
        )?;
        dflash2_conv_writeback(gpu, &scratch.x_norm, tmp, b * h * 4, graph_safe)?;
    }
    gemm_dispatch(
        gpu,
        &scratch.x_norm,
        &layer.w_gate,
        &scratch.gate,
        b,
        scratch.mq_x_rot.as_ref(),
        scratch.sync_gemm,
    )?;
    gemm_dispatch(
        gpu,
        &scratch.x_norm,
        &layer.w_up,
        &scratch.up,
        b,
        scratch.mq_x_rot.as_ref(),
        scratch.sync_gemm,
    )?;
    gpu.silu_mul_f32(&scratch.gate, &scratch.up, &scratch.gate_up)?;
    gemm_dispatch(
        gpu,
        &scratch.gate_up,
        &layer.w_down,
        &scratch.x,
        b,
        scratch.mq_x_rot.as_ref(),
        scratch.sync_gemm,
    )?;
    // DFlash2 `mlp_conv.finish` — on the MLP output, before the residual add.
    if let (Some(conv), Some((ks, gs))) = (layer.mlp_conv.as_ref(), conv_geom) {
        let tmp = scratch.conv_tmp.as_ref().expect("dflash2 conv scratch");
        dflash2_conv_finish(
            gpu,
            conv,
            ks,
            gs,
            h,
            b,
            &scratch.x,
            scratch
                .conv_dyn_finish
                .as_ref()
                .expect("dflash2 conv scratch"),
            tmp,
        )?;
        dflash2_conv_writeback(gpu, &scratch.x, tmp, b * h * 4, graph_safe)?;
    }
    if graph_safe {
        gpu.add_f32_graph_safe(&scratch.residual_ffn, &scratch.x, &scratch.x)
    } else {
        gpu.add_f32(&scratch.residual_ffn, &scratch.x, &scratch.x)
    }
}

#[allow(clippy::too_many_arguments)]
fn draft_ffn_layer_maybe_graph(
    gpu: &mut Gpu,
    layer: &DflashLayerWeights,
    scratch: &mut DflashScratch,
    layer_idx: usize,
    b: usize,
    h: usize,
    eps: f32,
    conv_geom: Option<(usize, usize)>,
    use_graph: bool,
) -> HipResult<()> {
    if !use_graph {
        return draft_ffn_layer(gpu, layer, scratch, b, h, eps, conv_geom, false);
    }

    if gpu.active_stream.is_none() {
        gpu.active_stream = Some(gpu.hip.stream_create()?);
    }

    if scratch.draft_ffn_graphs[layer_idx].contains_key(&b) {
        let stream = gpu.active_stream.as_ref().unwrap();
        let entry = scratch.draft_ffn_graphs[layer_idx]
            .get(&b)
            .unwrap_or_else(|| panic!("missing draft FFN graph for layer={layer_idx} b={b}"));
        return gpu.hip.graph_launch(&entry.1, stream);
    }

    if !scratch.draft_ffn_warmed_up[layer_idx].contains(&b) {
        scratch.draft_ffn_warmed_up[layer_idx].insert(b);
        return draft_ffn_layer(gpu, layer, scratch, b, h, eps, conv_geom, false);
    }

    begin_draft_ffn_graph_capture(gpu)?;
    let r = draft_ffn_layer(gpu, layer, scratch, b, h, eps, conv_geom, true);
    if r.is_ok() {
        let entry = end_draft_ffn_graph_capture(gpu)?;
        scratch.draft_ffn_graphs[layer_idx].insert(b, entry);
        let stream = gpu.active_stream.as_ref().unwrap();
        let entry = scratch.draft_ffn_graphs[layer_idx]
            .get(&b)
            .unwrap_or_else(|| {
                panic!("missing captured draft FFN graph for layer={layer_idx} b={b}")
            });
        gpu.hip.graph_launch(&entry.1, stream)
    } else {
        abort_draft_ffn_graph_capture(gpu);
        r
    }
}

/// Upload f32 slice into a GPU tensor (bytes via memcpy_htod).
fn upload_slice_f32(gpu: &Gpu, dst: &GpuTensor, data: &[f32]) -> HipResult<()> {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    gpu.hip.memcpy_htod(&dst.buf, bytes)
}

/// Upload i32 slice into a GPU tensor (interpreted as i32 by kernels).
fn upload_slice_i32(gpu: &Gpu, dst: &GpuTensor, data: &[i32]) -> HipResult<()> {
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    gpu.hip.memcpy_htod(&dst.buf, bytes)
}

fn dflash_subphase_sync(gpu: &mut Gpu, enabled: bool, layer: usize, label: &str) -> HipResult<()> {
    if enabled {
        tracing::debug!("layer={layer} {label}: sync");
        gpu.hip.device_synchronize()?;
        tracing::debug!("layer={layer} {label}: ok");
    }
    Ok(())
}

/// Run one draft forward. Inputs:
/// - `noise_embedding`: `[block_size × hidden]` f32, row-major. Comes from
///   `target.embed_tokens(block_output_ids)` on the caller side.
/// - `target_hidden`:   `[ctx_len × num_extract × hidden]` f32, row-major
///   (5-way concat of target's chosen-layer hidden states at `ctx_len`
///   accepted positions).
/// - `positions_q`:     `[block_size]` i32 — absolute position index of
///   each block position in the full sequence (used for RoPE on Q).
/// - `positions_k`:     `[ctx_len + block_size]` i32 — absolute position
///   index for every ctx position followed by every block position
///   (used for RoPE on K = concat(ctx, noise)).
///
/// Output: writes final hidden states `[block_size × hidden]` into
/// `scratch.x`. Caller applies target's `lm_head` over the last
/// `block_size - 1` rows to produce logits for the mask slots.
///
/// Precondition: `block_size ≤ scratch.max_block_size`,
/// `ctx_len ≤ scratch.max_ctx_len`.
/// Run one draft forward over `block_size` positions with `ctx_len` cached
/// context rows.
///
/// `noise_embedding`: if `Some`, uploaded into `scratch.x` before the forward.
///     If `None`, the caller must have already filled `scratch.x` with B × hidden
///     F32 embeddings — this avoids the target→host→draft round-trip in the
///     spec-decode hot loop (both target and draft share the same GPU, so
///     D2D copies into `scratch.x` suffice).
/// `target_hidden`: if `Some`, uploaded into `scratch.target_hidden`.
///     If `None`, the caller must have already filled `scratch.target_hidden`
///     with `ctx_len × num_extract × hidden` F32 rows.
#[allow(clippy::too_many_arguments)]
pub fn draft_forward(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
) -> HipResult<()> {
    draft_forward_opts(
        gpu,
        weights,
        cfg,
        noise_embedding,
        target_hidden,
        positions_q,
        positions_k,
        block_size,
        ctx_len,
        scratch,
        false,
    )
}

pub fn draft_forward_opts(
    gpu: &mut Gpu,
    weights: &DflashWeights,
    cfg: &DflashConfig,
    noise_embedding: Option<&[f32]>,
    target_hidden: Option<&[f32]>,
    positions_q: &[i32],
    positions_k: &[i32],
    block_size: usize,
    ctx_len: usize,
    scratch: &mut DflashScratch,
    graph_ffn: bool,
) -> HipResult<()> {
    let b = block_size;
    let l = ctx_len;
    let tot = l + b;
    let h = cfg.hidden;
    let ne = cfg.num_extract();
    let _qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let hd = cfg.head_dim;
    let eps = cfg.norm_eps;
    let theta = cfg.rope_theta;
    // DFlash2 only: `Some((kernel_size, group_size))` when the drafter carries
    // grouped dynamic convs. `None` leaves every call site below at DFlash1.
    let conv_geom = (cfg.version >= 2 && cfg.conv_kernel_size > 0)
        .then(|| (cfg.conv_kernel_size, cfg.conv_group_size));
    let golden_dir = std::env::var("HIPFIRE_DFLASH_GOLDEN_DIR").ok();

    assert!(b <= scratch.max_block_size, "block_size > scratch max");
    assert!(l <= scratch.max_ctx_len, "ctx_len > scratch max");
    if let Some(ne_slice) = noise_embedding {
        assert_eq!(ne_slice.len(), b * h, "noise_embedding size");
    }
    if let Some(th_slice) = target_hidden {
        assert_eq!(th_slice.len(), l * ne * h, "target_hidden size");
    }
    assert_eq!(positions_q.len(), b, "positions_q size");
    assert_eq!(positions_k.len(), tot, "positions_k size");

    // ── 0. Uploads ────────────────────────────────────────────────────────
    if let Some(ne_slice) = noise_embedding {
        upload_slice_f32(gpu, &scratch.x, ne_slice)?;
    }
    if let Some(th_slice) = target_hidden {
        // Incremental-upload fast path: the caller passes a rolling prefix
        // (rows 0..l) of target_hidden. In DFlash's common steady-state
        // (ctx_slice == None), the prefix grows by accept+1 rows per cycle
        // and rows [0..prev_l) are unchanged since the previous call.
        // Upload only the new tail when detected. This cuts the H2D from
        // `l × ne × hidden × 4` (e.g. ~90 MB at l=1100 on 9B) to
        // `(l - uploaded) × ne × hidden × 4` (~700 KB at accept=8).
        //
        // The optimization only fires when `th_slice.len() == l × ne × h`
        // and it matches what the caller told us (matches a non-sliced
        // cumulative buffer). ctx_slice callers pass a DIFFERENT slice
        // every cycle (last N rows shift) — for them, force full upload.
        let row_f32 = ne * h;
        let expected_full_len = l * row_f32;
        let prev = scratch.uploaded_target_hidden_rows;
        // Full-upload conditions: first call, reset flagged, caller shrank
        // the context, or the slice length suggests ctx_slice (unusual l).
        if prev == 0 || prev > l || th_slice.len() != expected_full_len {
            upload_slice_f32(gpu, &scratch.target_hidden, th_slice)?;
            scratch.uploaded_target_hidden_rows = l;
        } else if prev < l {
            // Delta-upload: rows [prev..l) need to land at byte offset
            // prev * row_f32 * 4 of scratch.target_hidden.
            let tail = &th_slice[prev * row_f32..];
            let dst_byte_off = prev * row_f32 * 4;
            let src_bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(tail.as_ptr() as *const u8, tail.len() * 4) };
            gpu.hip
                .memcpy_htod_offset(&scratch.target_hidden.buf, dst_byte_off, src_bytes)?;
            scratch.uploaded_target_hidden_rows = l;
        }
        // prev == l: nothing new to upload (wouldn't happen in practice
        // since caller always appends, but harmless).
    }
    upload_slice_i32(gpu, &scratch.positions_q, positions_q)?;
    upload_slice_i32(gpu, &scratch.positions_k, positions_k)?;

    // ── 1. target_hidden_proj = hidden_norm(fc @ target_hidden) ──────────
    // Incremental-projection fast path (2026-04-20): only compute the
    // delta rows [cached..L) that haven't been projected yet. Rows
    // [0..cached) were projected and cached by a previous draft_forward
    // call and are still valid. After this block, rows [0..L) of
    // target_hidden_proj are usable by the per-layer K/V step below.
    //
    // `draft_ctx_cached_rows` is the scratch-owned invariant: how many
    // prefix rows have been computed end-to-end (fc + hidden_norm +
    // per-layer wk + k_norm + per-layer wv). It resets to 0 at new
    // prompts (reset_upload_tracking) and on eviction
    // (invalidate_draft_ctx_cache).
    //
    // Full-rebuild cases: delta == L (first cycle after reset), or
    // delta > L somehow (shouldn't happen — this would be a bug). Those
    // go through the same code path with delta == L, same cost as before.
    //
    // Dispatch on fc weight dtype: F32 → gemm_f32_batched (legacy),
    // MQ4 → FWHT-rotate target_hidden then gemm_hfq4g256.
    let cached_rows = scratch.draft_ctx_cached_rows;
    let delta = l.saturating_sub(cached_rows);
    if delta > 0 {
        let src_offset_elems = cached_rows * ne * h;
        let dst_offset_elems = cached_rows * h;
        let th_slice = scratch
            .target_hidden
            .sub_offset(src_offset_elems, delta * ne * h);
        let thp_slice = scratch
            .target_hidden_proj
            .sub_offset(dst_offset_elems, delta * h);
        gemm_dispatch(
            gpu,
            &th_slice,
            &weights.fc,
            &thp_slice,
            delta,
            scratch.mq_x_rot.as_ref(),
            scratch.sync_gemm,
        )?;
        gpu.rmsnorm_batched(&thp_slice, &weights.hidden_norm, &thp_slice, delta, h, eps)?;
    }
    if let Some(dir) = &golden_dir {
        dflash_golden_npy(
            gpu,
            dir,
            "rust_target_hidden_proj",
            &scratch.target_hidden_proj,
            &[l, h],
        );
    }

    // HIPFIRE_DRAFT_SUBPHASE=1: per-layer-section timing inside draft_forward.
    // Diagnostic only — device_synchronize at each boundary makes this 2-3×
    // slower than a production run. Printed once per forward.
    //
    // First measurement (2026-04-21, 27B HumanEval, B=16, steady-state):
    //   attn_gemm: 7.4 ms  (wq + wk/v_noise + wk/v_ctx)
    //   concat:    0.4 ms  (K/V cache concat D2Ds)
    //   attn_krn:  0.6 ms  (attention_dflash_f32)
    //   ffn_gemm:  56 ms   (wo + w_gate + w_up + w_down + silu_mul + adds)
    //
    // 87 % of draft_forward lives in the FFN GEMM block. w_gate/w_up/w_down
    // at M=17408/K=5120 should be ~0.5 ms/layer BW-bound but is ~11 ms/layer
    // observed. Next lever: route draft's w_gate/w_up through the fused
    // gemm_gate_up_hfq4g256_wmma kernel (measured 73 µs/call on the same
    // shape in target; vs ksplit's 288 µs/call on a different shape). Or
    // find the real cause of the ksplit slowdown on draft shapes.
    let dbg = crate::config::get().draft_subphase;
    let mut us_attn_gemm: u128 = 0;
    let mut us_attn_kernel: u128 = 0;
    let mut us_ffn_gemm: u128 = 0;
    let mut us_concat: u128 = 0;
    if dbg {
        gpu.hip.device_synchronize()?;
    }

    // ── 2. Per-layer decoder ─────────────────────────────────────────────
    for li in 0..cfg.n_layers {
        let layer = &weights.layers[li];

        // Residual.
        gpu.hip
            .memcpy_dtod(&scratch.residual_attn.buf, &scratch.x.buf, (b * h) * 4)?;

        // attn_norm.
        gpu.rmsnorm_batched(&scratch.x, &layer.attn_norm, &scratch.x_norm, b, h, eps)?;
        // DFlash2 `attention_conv.prepare` — between input_layernorm and the
        // Q/K/V projections. Also stashes the coefficients `finish` needs after
        // the attention body.
        if let (Some(conv), Some((ks, gs))) = (layer.attn_conv.as_ref(), conv_geom) {
            let tmp = scratch.conv_tmp.as_ref().expect("dflash2 conv scratch");
            dflash2_conv_prepare(
                gpu,
                conv,
                ks,
                gs,
                h,
                b,
                &scratch.x_norm,
                scratch
                    .conv_dyn_prepare
                    .as_ref()
                    .expect("dflash2 conv scratch"),
                scratch
                    .conv_dyn_finish
                    .as_ref()
                    .expect("dflash2 conv scratch"),
                tmp,
                scratch.mq_x_rot.as_ref(),
                scratch.sync_gemm,
            )?;
            dflash2_conv_writeback(gpu, &scratch.x_norm, tmp, b * h * 4, false)?;
        }
        if li == 0 {
            if let Some(dir) = &golden_dir {
                dflash_golden_npy(gpu, dir, "rust_l0_input_norm", &scratch.x_norm, &[b, h]);
            }
        }

        let t0 = if dbg {
            gpu.hip.device_synchronize()?;
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Q/K/V projections — dispatched on each weight's dtype.
        // Q and K/V noise (over the B block positions) must be computed
        // every cycle. K_ctx and V_ctx (over the L context positions)
        // are *incrementally* cached — see the per-layer block below.
        gemm_dispatch(
            gpu,
            &scratch.x_norm,
            &layer.wq,
            &scratch.q,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.sync_gemm,
        )?;
        gemm_dispatch(
            gpu,
            &scratch.x_norm,
            &layer.wk,
            &scratch.k_noise,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.sync_gemm,
        )?;
        gemm_dispatch(
            gpu,
            &scratch.x_norm,
            &layer.wv,
            &scratch.v_noise,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.sync_gemm,
        )?;

        // K_ctx / V_ctx — same wk/wv weights but projected over the L
        // accepted-context rows of target_hidden_proj. INCREMENTAL PATH:
        // only rows [cached_rows..L) need projection; rows [0..cached_rows)
        // were projected in a prior call and stored in the per-layer
        // k_ctx_cached / v_ctx_cached buffers (post-k_norm for K).
        //
        // If delta > 0, run wk/wv on the delta slice of target_hidden_proj
        // and write into the tail of the per-layer cache. Then run k_norm
        // on those same delta rows (per-head) in-place on the cache.
        //
        // For correctness note: the per-head K RMSNorm is row-local
        // (normalizes each kv_head row of size hd independently), so
        // applying it to delta rows of the cache is exactly equivalent
        // to applying it to the full k_cat post-concat. V has no
        // draft-level norm so v_ctx_cached stores raw GEMM output.
        let k_cache_layer = &scratch.k_ctx_cached[li];
        let v_cache_layer = &scratch.v_ctx_cached[li];
        if delta > 0 {
            let src_offset_elems = cached_rows * h;
            let dst_offset_elems = cached_rows * kvd;
            let thp_slice = scratch
                .target_hidden_proj
                .sub_offset(src_offset_elems, delta * h);
            let k_pre_norm = scratch.k_ctx.sub_offset(dst_offset_elems, delta * kvd);
            let k_slot = k_cache_layer.sub_offset(dst_offset_elems, delta * kvd);
            let v_slot = v_cache_layer.sub_offset(dst_offset_elems, delta * kvd);
            gemm_dispatch(
                gpu,
                &thp_slice,
                &layer.wk,
                &k_pre_norm,
                delta,
                scratch.mq_x_rot.as_ref(),
                scratch.sync_gemm,
            )?;
            gemm_dispatch(
                gpu,
                &thp_slice,
                &layer.wv,
                &v_slot,
                delta,
                scratch.mq_x_rot.as_ref(),
                scratch.sync_gemm,
            )?;
            // Per-head RMSNorm on K delta rows only. batch = delta × n_kv_heads.
            gpu.rmsnorm_batched(
                &k_pre_norm,
                &layer.k_norm,
                &k_slot,
                delta * cfg.n_kv_heads,
                hd,
                eps,
            )?;
            dflash_subphase_sync(gpu, dbg, li, "ctx_k_norm")?;
        }

        if let Some(t) = t0 {
            gpu.hip.device_synchronize()?;
            us_attn_gemm += t.elapsed().as_micros();
        }
        let t1 = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Concat K = [K_ctx_cached | K_noise] → k_cat [L + B, kv_dim].
        // The cached K prefix is already post-k_norm (applied incrementally
        // above); the noise tail still needs k_norm applied below.
        let ctx_bytes = (l * kvd) * 4;
        let noise_bytes = (b * kvd) * 4;
        gpu.hip
            .memcpy_dtod_at(&scratch.k_cat.buf, 0, &k_cache_layer.buf, 0, ctx_bytes)?;
        gpu.hip.memcpy_dtod_at(
            &scratch.k_cat.buf,
            ctx_bytes,
            &scratch.k_noise.buf,
            0,
            noise_bytes,
        )?;
        dflash_subphase_sync(gpu, dbg, li, "k_cat_copy")?;
        gpu.hip
            .memcpy_dtod_at(&scratch.v_cat.buf, 0, &v_cache_layer.buf, 0, ctx_bytes)?;
        gpu.hip.memcpy_dtod_at(
            &scratch.v_cat.buf,
            ctx_bytes,
            &scratch.v_noise.buf,
            0,
            noise_bytes,
        )?;
        dflash_subphase_sync(gpu, dbg, li, "v_cat_copy")?;

        // Per-head RMSNorm on Q: each of B*n_heads rows, size head_dim,
        // weight [head_dim].
        gpu.rmsnorm_batched(
            &scratch.q,
            &layer.q_norm,
            &scratch.q,
            b * cfg.n_heads,
            hd,
            eps,
        )?;
        dflash_subphase_sync(gpu, dbg, li, "q_norm")?;
        // Per-head RMSNorm on the NOISE tail of K_cat only — the cached
        // prefix was already normed when it was inserted into the layer's
        // k_ctx_cached. batch = B × n_kv_heads, applied to the last B rows
        // of k_cat.
        {
            let noise_slot = scratch.k_cat.sub_offset(l * kvd, b * kvd);
            gpu.rmsnorm_batched(
                &noise_slot,
                &layer.k_norm,
                &noise_slot,
                b * cfg.n_kv_heads,
                hd,
                eps,
            )?;
        }
        dflash_subphase_sync(gpu, dbg, li, "k_noise_norm")?;

        // RoPE. rope_batched_f32 expects q and k at the SAME batch size,
        // rotating at per-row positions. We call it twice with a zero
        // "head count" on the inactive tensor so its loop doesn't execute.
        // Call 1: rotate Q with positions_q. Pass k as a valid buffer
        // (scratch.k_noise is shape-compatible; n_heads_k=0 skips its loop).
        gpu.rope_batched_f32(
            &scratch.q,
            &scratch.k_noise,     // ignored because n_heads_k = 0
            &scratch.positions_q, // [B]
            cfg.n_heads,
            0,
            hd,
            theta,
            b,
        )?;
        dflash_subphase_sync(gpu, dbg, li, "rope_q")?;
        // Call 2: rotate K_cat with positions_k. n_heads_q = 0 skips Q.
        gpu.rope_batched_f32(
            &scratch.q, // ignored because n_heads_q = 0
            &scratch.k_cat,
            &scratch.positions_k, // [L + B]
            0,
            cfg.n_kv_heads,
            hd,
            theta,
            tot,
        )?;
        dflash_subphase_sync(gpu, dbg, li, "rope_k")?;
        if li == 0 {
            if let Some(dir) = &golden_dir {
                dflash_golden_npy(gpu, dir, "rust_l0_q_roped", &scratch.q, &[b, cfg.q_dim()]);
                dflash_golden_npy(gpu, dir, "rust_l0_k_roped", &scratch.k_cat, &[tot, kvd]);
                dflash_golden_npy(gpu, dir, "rust_l0_v", &scratch.v_cat, &[tot, kvd]);
            }
        }

        if let Some(t) = t1 {
            gpu.hip.device_synchronize()?;
            us_concat += t.elapsed().as_micros();
        }
        let t2 = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // Attention: Q [B, n_heads, hd] × K [tot, n_kv_heads, hd]^T → scores
        // (with GQA expansion) → softmax → @V.
        // Dispatched via unified full-attention path (AttnFullF32 → DflashScalar).
        // NOTE: adding a WMMA rung here changes spec-decode numerics → draft logits
        // → acceptance patterns. Any future WMMA draft rung requires a dedicated
        // feedback_attention_precision sweep with acceptance-rate tracking.
        if cfg.is_causal {
            // Causal drafter (Qwen4's DFlash2): block row i sees the context
            // and block rows 0..=i. The scalar kernel carries the offset mask;
            // the dispatched full-attention rungs are bidirectional only.
            gpu.attention_dflash_causal_block_f32(
                &scratch.q,
                &scratch.k_cat,
                &scratch.v_cat,
                &scratch.attn_out,
                b,
                tot,
                cfg.n_heads,
                cfg.n_kv_heads,
                hd,
                cfg.sliding_window,
            )?;
        } else {
            use crate::dispatch::{attention_family, DispatchCtx, FullAttnParams, KernelKey};
            let ctx = DispatchCtx::new(gpu);
            let family = attention_family();
            family
                .run_full_attention(
                    &ctx,
                    gpu,
                    &FullAttnParams {
                        key: KernelKey::AttnFullF32,
                        q: &scratch.q,
                        k: &scratch.k_cat,
                        v: &scratch.v_cat,
                        out: &scratch.attn_out,
                        n: b,
                        seq_len: tot,
                        n_heads: cfg.n_heads,
                        n_kv_heads: cfg.n_kv_heads,
                        head_dim: hd,
                    },
                )
                .map_err(|e| hip_bridge::HipError::new(0, &e.to_string()))?;
        };
        dflash_subphase_sync(gpu, dbg, li, "attention")?;
        if li == 0 {
            if let Some(dir) = &golden_dir {
                dflash_golden_npy(
                    gpu,
                    dir,
                    "rust_l0_attn_out",
                    &scratch.attn_out,
                    &[b, cfg.q_dim()],
                );
            }
        }
        if let Some(t) = t2 {
            gpu.hip.device_synchronize()?;
            us_attn_kernel += t.elapsed().as_micros();
        }
        let t3 = if dbg {
            Some(std::time::Instant::now())
        } else {
            None
        };

        // attn_proj = attn_out @ wo^T → [B, hidden]
        gemm_dispatch(
            gpu,
            &scratch.attn_out,
            &layer.wo,
            &scratch.attn_proj,
            b,
            scratch.mq_x_rot.as_ref(),
            scratch.sync_gemm,
        )?;
        dflash_subphase_sync(gpu, dbg, li, "wo")?;

        // DFlash2 `attention_conv.finish` — on the attention output, before the
        // residual add.
        if let (Some(conv), Some((ks, gs))) = (layer.attn_conv.as_ref(), conv_geom) {
            let tmp = scratch.conv_tmp.as_ref().expect("dflash2 conv scratch");
            dflash2_conv_finish(
                gpu,
                conv,
                ks,
                gs,
                h,
                b,
                &scratch.attn_proj,
                scratch
                    .conv_dyn_finish
                    .as_ref()
                    .expect("dflash2 conv scratch"),
                tmp,
            )?;
            dflash2_conv_writeback(gpu, &scratch.attn_proj, tmp, b * h * 4, false)?;
        }

        // x = residual_attn + attn_proj
        gpu.add_f32(&scratch.residual_attn, &scratch.attn_proj, &scratch.x)?;
        dflash_subphase_sync(gpu, dbg, li, "attn_residual_add")?;
        if li == 0 {
            if let Some(dir) = &golden_dir {
                dflash_golden_npy(gpu, dir, "rust_l0_attn_proj", &scratch.attn_proj, &[b, h]);
                dflash_golden_npy(gpu, dir, "rust_l0_post_attn_residual", &scratch.x, &[b, h]);
            }
        }

        // Fixed-shape FFN tail. MoE DFlash can optionally capture this as a
        // per-layer/per-B hipGraph; the attention/context work above is left
        // direct because `ctx_len` changes every accepted cycle.
        // A captured/replayed hipGraph bypasses the host-side calibration tap
        // in `gemm_dispatch` (and capturing a graph while the collector
        // launches its own reduce kernels would be illegal anyway), so the FFN
        // graph path is disabled whenever a calibration capture is armed.
        let graph_ffn_active = graph_ffn
            && !dbg
            && !crate::config::get().draft_gemm_dump
            && gpu.active_capture.is_none();
        draft_ffn_layer_maybe_graph(
            gpu,
            layer,
            scratch,
            li,
            b,
            h,
            eps,
            conv_geom,
            graph_ffn_active,
        )?;
        // 2026-04-21: tried target's fused gemm_gate_up_hfq4g256 here (shared
        // FP16-X convert + interleaved gate/up GEMMs). Byte-exact A/B neutral
        // on 27B HumanEval (median 76.47 fused vs 76.74 baseline; ±7 % run-to-
        // run variance from ksplit's non-deterministic atomicAdd dominates).
        // Kept per-weight dispatch for clarity. The real draft perf lever is
        // the ~56 ms of ffn_gemm per cycle (see HIPFIRE_DRAFT_SUBPHASE=1);
        // fusion alone doesn't move that number — kernel engineering does.

        if let Some(t) = t3 {
            gpu.hip.device_synchronize()?;
            us_ffn_gemm += t.elapsed().as_micros();
        }
        if let Some(dir) = &golden_dir {
            dflash_golden_npy(gpu, dir, &format!("rust_l{li}_out"), &scratch.x, &[b, h]);
        }
    }

    if dbg {
        gpu.hip.device_synchronize()?;
        tracing::debug!(
            "attn_gemm={}µs concat={}µs attn_kernel={}µs ffn_gemm={}µs (B={} L={})",
            us_attn_gemm,
            us_concat,
            us_attn_kernel,
            us_ffn_gemm,
            b,
            l,
        );
    }

    // ── 3. Final norm ────────────────────────────────────────────────────
    gpu.rmsnorm_batched(&scratch.x, &weights.norm, &scratch.x, b, h, eps)?;
    if let Some(dir) = &golden_dir {
        dflash_golden_npy(gpu, dir, "rust_final_block_hidden", &scratch.x, &[b, h]);
    }

    // ── 4. Advance the draft-ctx projection cache pointer ────────────────
    // All rows [0..l) of target_hidden_proj and every layer's
    // k_ctx_cached / v_ctx_cached now contain finalized per-layer
    // projections. Next call's delta starts from here.
    scratch.draft_ctx_cached_rows = l;

    Ok(())
}

#[cfg(test)]
mod dtype_tests {
    use super::{
        dflash_bf16_load_dtype, dflash_bf16_to_f16_bytes, validate_plain_opus_tensor, DflashConfig,
        DflashSource, DflashTensor,
    };
    use hipfire_rdna::DType;
    use std::borrow::Cow;

    struct MetadataSource(String);

    impl DflashSource for MetadataSource {
        fn arch_id(&self) -> u32 {
            20
        }

        fn metadata_json(&self) -> &str {
            &self.0
        }

        fn tensor(&self, _name: &str) -> Option<DflashTensor<'_>> {
            None
        }
    }

    fn metadata(dtype: &str, rotated: bool, overlays: Option<usize>) -> MetadataSource {
        let block_bytes = if dtype == "oq8" {
            258
        } else {
            130 + 2 * overlays.unwrap_or(0)
        };
        let quant_token = if dtype == "oq8" {
            "oq8+".to_string()
        } else if let Some(count) = overlays {
            format!("oq{}+", 4.0625 + count as f64 / 16.0)
        } else {
            "oq4+".to_string()
        };
        MetadataSource(
            serde_json::json!({
                "architecture": "dflash",
                "dflash": {
                    "draft_dtype": dtype,
                    "rotated": rotated,
                    "mixed_outliers_per_group": overlays,
                    "mixed_storage_bits": overlays.map(|n| 4.0625 + n as f64 / 16.0),
                    "quant_token": quant_token,
                    "group_size": 256,
                    "block_bytes": block_bytes,
                    "clip_search_recipe": "symmetric_grid_v1",
                    "producer_fingerprint": "test-producer",
                }
            })
            .to_string(),
        )
    }

    fn tensor(quant_type: u8, stride: usize, group_size: u32) -> DflashTensor<'static> {
        let mut bytes = vec![0u8; stride * 2]; // shape 2x256 = two groups
        for block in bytes.chunks_exact_mut(stride) {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
        }
        DflashTensor {
            quant_type,
            shape: &[2, 256],
            group_size,
            data: Cow::Owned(bytes),
        }
    }

    #[test]
    fn bf16_draft_weights_stay_native_on_bf16_wmma_arches() {
        for arch in ["gfx1100", "gfx1151", "gfx1201"] {
            assert_eq!(dflash_bf16_load_dtype(arch), DType::BF16, "{arch}");
        }
    }

    #[test]
    fn bf16_draft_weights_fall_back_to_f16_on_older_arches() {
        for arch in ["gfx906", "gfx1030"] {
            assert_eq!(dflash_bf16_load_dtype(arch), DType::F16, "{arch}");
        }
    }

    #[test]
    fn bf16_fallback_conversion_preserves_representable_values() {
        let bf16 = [0x80, 0x3f, 0x00, 0xc0]; // 1.0, -2.0
        assert_eq!(dflash_bf16_to_f16_bytes(&bf16), [0x00, 0x3c, 0x00, 0xc0]);
    }

    #[test]
    fn target_geometry_allows_independent_draft_attention_shape() {
        let draft = DflashConfig {
            n_layers: 5,
            hidden: 4096,
            intermediate: 12288,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            vocab_size: 248320,
            norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            block_size: 16,
            mask_token_id: 248070,
            target_layer_ids: vec![1, 8, 15, 22, 29],
            num_target_layers: 32,
            // DFlash1 fixture: DFlash2 geometry is absent.
            version: 1,
            selector_rank: 0,
            selector_top_k: 0,
            conv_kernel_size: 0,
            conv_group_size: 0,
            is_causal: false,
            sliding_window: 0,
        };
        // Qwen3.5-9B target geometry is 16 Q heads x 256, but those fields are
        // not part of the hidden-state/vocabulary interface to this drafter.
        draft
            .validate_target_geometry(32, 4096, 248320, 10_000_000.0)
            .unwrap();
    }

    #[test]
    fn plain_opus_contract_accepts_exact_qt45_qt46_qt47_layouts() {
        assert_eq!(
            validate_plain_opus_tensor(
                &metadata("oq8", false, None),
                &tensor(45, 258, 256),
                "w",
                2,
                256
            ),
            258
        );
        assert_eq!(
            validate_plain_opus_tensor(
                &metadata("oq4", false, None),
                &tensor(47, 130, 256),
                "w",
                2,
                256
            ),
            130
        );
        assert_eq!(
            validate_plain_opus_tensor(
                &metadata("oq4", false, Some(3)),
                &tensor(46, 136, 256),
                "w",
                2,
                256
            ),
            136
        );
    }

    #[test]
    fn plain_opus_contract_rejects_rotated_or_malformed_payloads() {
        assert!(std::panic::catch_unwind(|| {
            validate_plain_opus_tensor(
                &metadata("oq4", true, None),
                &tensor(47, 130, 256),
                "w",
                2,
                256,
            )
        })
        .is_err());
        assert!(std::panic::catch_unwind(|| {
            validate_plain_opus_tensor(
                &metadata("oq4", false, Some(2)),
                &tensor(46, 136, 256),
                "w",
                2,
                256,
            )
        })
        .is_err());
        assert!(std::panic::catch_unwind(|| {
            validate_plain_opus_tensor(
                &metadata("oq8", false, None),
                &tensor(45, 258, 128),
                "w",
                2,
                256,
            )
        })
        .is_err());
    }

    #[test]
    fn plain_opus_contract_rejects_non_finite_scales() {
        let mut bad = tensor(47, 130, 256);
        bad.data.to_mut()[..2].copy_from_slice(&0x7c00u16.to_le_bytes()); // +inf
        assert!(std::panic::catch_unwind(|| {
            validate_plain_opus_tensor(&metadata("oq4", false, None), &bad, "w", 2, 256)
        })
        .is_err());
    }
}
