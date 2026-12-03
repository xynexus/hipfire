// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5 model: hybrid DeltaNet (linear attention) + standard attention.
//! Feature-gated behind `deltanet`.

use crate::ffn_bf16::{self, Bf16DownShadow, FfnBf16Mode};
use crate::speculative::HiddenStateRingBuffer;
use crate::xdna1_ffi;
use hip_bridge::{HipError, HipResult};
use hipfire_dispatch::context::DispatchCtx;
use hipfire_dispatch::families::attention::AttnParams;
use hipfire_dispatch::families::gemv::{GivensRef, WeightRef};
use hipfire_dispatch::families::kv_tier::{KvTierInputs, KvTierPlan};
use hipfire_dispatch::pipeline::superop::{
    self, ForwardBindings, LayerProgram, OpBinding, OpFlavor, SuperOp, SuperOpKind, WeightSlot,
};
use hipfire_dispatch::pipeline::{execute_steps, GemvInput, Step};
use hipfire_dispatch::types::dtype_rotation_plan;
use hipfire_dispatch::types::{DispatchError, RotationPlan};
use hipfire_model::ModelSource;
use hipfire_rdna::{DType, Gpu, GpuTensor};
use hipfire_runtime::hfq::{HfqFile, HfqTensorInfo};
use hipfire_runtime::hfq_modules::HfqModuleKind;
use hipfire_runtime::kv;
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::quant::{f16_to_f32, f32_to_f16};
use hipfire_runtime::tp_shard::ShardConfig;
use hipfire_runtime::weights::{
    fused_rmsnorm_prepare_bases, fused_rmsnorm_rotate_for_paro,
    fused_rmsnorm_rotate_mq_batched_for, fused_silu_mul_rotate_mq_batched_for,
    fused_silu_mul_rotate_mq_for, rotate_x_mq_batched_for, rotate_x_mq_for, weight_gemv,
    weight_gemv_prerotated, weight_gemv_residual, weight_gemv_swiglu_residual, EmbeddingFormat,
    ParoRotation, WeightTensor,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;

#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};

const GPU_SLAB_ALIGN: usize = 4096;

mod telemetry;
use telemetry::{
    moe_router_histogram_active, record_moe_router_selection, router_index_i32_to_usize,
};
pub use telemetry::{
    reset_moe_router_histogram, take_moe_router_histogram, MoeRouterHistogram,
    MoeRouterLayerHistogram,
};

mod config;
use config::{
    bf16_weight_load_mode_from_env, f16_lm_head_mode_from_env, resolve_bf16_weight_load_mode,
    Bf16WeightLoadMode, F16LmHeadMode,
};
pub use config::{config_from_hfq, config_from_safetensors, LayerType, Qwen35Config};

mod layout;
pub use layout::*;
mod state;
pub use state::*;

mod loading;
pub use loading::*;
use loading::{
    rq_apply_readers, rq_apply_writer, try_npu_attn_gate, try_npu_headnorm_rope,
    weight_gemv_swiglu_residual_bf16_probe,
};

mod moe_decode;
use moe_decode::*;

mod lowered;
use lowered::*;

mod ep;
pub use ep::*;

mod decode_layers;
use decode_layers::*;

mod prefill_chunk;
use prefill_chunk::*;
// The batched-prefill execution counter is the tiny prefill gate's positive
// probe; it has to reach `hipfire-serving-core`'s harness.
pub use prefill_chunk::{batched_prefill_rows, BATCHED_PREFILL_ROWS};

pub mod feature_report;
mod prefill_lowered;
use prefill_lowered::*;

mod prefill_batch;
pub use prefill_batch::*;

/// Optional tree-attention context for `forward_prefill_batch` — activates
/// DDTree batched verify when `Some`.
///
/// Fields:
/// - `positions`: length matches `tokens.len()`. Each slot's logical RoPE
///   position (seed at `start_pos`, node i at `start_pos + depth_i`).
///   Two nodes at the same tree depth share a logical position — they're
///   alternative futures at the same time step, not successive tokens.
/// - `attn_bias`: `[N × N]` f32 additive bias on qk scores (with N = tokens.len()),
///   produced by `hipfire_runtime::ddtree::linearize_tree`. `0.0` on ancestor-or-self
///   entries, `-inf` on non-ancestors. Applied to in-block keys only;
///   prompt keys (positions `[0, start_pos)`) remain unmasked.
///
/// Tree mode requires the batched FA path (`fa_batched_ok`); the per-token
/// FA fallback always uses causal attention and cannot honor a tree mask.
/// `forward_prefill_batch` returns an error if tree mode is requested but
/// any FA layer would take the fallback path.
///
/// GDN (LinearAttention) layers: if `parent_indices` is `Some`, the
/// DeltaNet branch dispatches the tree-aware kernels
/// (`conv1d_silu_split_tree_f32_n` + `gated_delta_net_{f32,f16}_tree_batch_seq`)
/// which walk per-token ancestor chains via `parent_indices` instead of
/// the linear-sequence predecessor. This eliminates sibling-subtree
/// cross-contamination of recurrent state at topk>1. If `parent_indices`
/// is `None`, LA layers fall back to the linear path (byte-exact with
/// DFlash at topk=1; approximation at topk>1 — used by pre-Phase-3
/// callers that haven't been rewritten).

/// Override the embedding for a single batch slot after the embedding-lookup
/// kernel runs but before the layer loop. Used by the Qualcomm-style MTP
/// probe (mtp_probe.rs) to inject mask-token embeddings whose values come
/// from prompt-mean rather than the embedding table.
///
/// Default callers pass `None`; passing `Some(_)` triggers a single
/// host-to-device memcpy into `pbs.x_batch.buf` at byte offset
/// `slot * config.dim * 4` AFTER the embedding-lookup kernel populates
/// the batched-x scratch and BEFORE the first layer reads it.
///
/// Constraints:
///   - `slot < tokens.len()` of the call (asserted)
///   - `embed.len() == config.dim` (asserted)
///   - The override is applied unconditionally to whichever chunk's range
///     contains `slot`. Multi-chunk callers MUST size the prefill batch
///     scratch to keep their target slot in chunk 0, or pass the override
///     only on the chunk where `slot < chunk_n`. (For the MTP probe the
///     entire mask block fits in one chunk by construction.)
#[derive(Clone, Copy)]
pub struct MaskEmbedOverride<'a> {
    pub slot: usize,
    pub embed: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct TreeVerifyCtx<'a> {
    pub positions: &'a [i32],
    pub attn_bias: &'a GpuTensor,
    /// `[N]` i32 — for each linearized slot, the slot index of its parent
    /// in the same linearization (or -1 for the root / seed). Produced by
    /// `hipfire_runtime::ddtree::linearize_tree_with_parents`. When `Some`, LA layers
    /// use tree-aware kernels that read parent state from the per-layer
    /// s_tape scratch in `PrefillBatchScratch`.
    pub parent_indices: Option<&'a GpuTensor>,
    /// Per-FA-layer F32 scratch buffers for capturing K BEFORE RoPE is
    /// applied. Used by Path B slow-path-kill: on the slow path, the
    /// speculative caller gathers accepted K rows out of these scratches,
    /// re-runs RoPE with COMMITTED slot phases (instead of the
    /// linearization phases the in-cache K carries), and re-quants to
    /// the committed kv_cache slots — avoiding a full re-verify forward
    /// while preserving RoPE phase correctness.
    ///
    /// Slice length must equal the number of FullAttention layers in
    /// `config.layer_types`; each entry is a `[max_n × n_kv_heads × head_dim]`
    /// F32 tensor (max_n = 1 + tree budget). When `None`, capture is
    /// skipped (zero overhead). When `Some`, every tree-verify FA layer
    /// memcpy_dtod's its `pbs.fa_k_batch` (post-norm, pre-RoPE) into the
    /// scratch BEFORE the rope kernel mutates it.
    pub pre_rope_k_capture: Option<&'a [GpuTensor]>,
}

pub(crate) fn qwen35_paged_experts_enabled(num_experts: usize) -> bool {
    if num_experts == 0 {
        return false;
    }
    if let Ok(mode) = std::env::var("HIPFIRE_QWEN35_RESIDENCY_MODE") {
        return matches!(
            mode.trim().to_ascii_lowercase().as_str(),
            "qwen_moe_modules" | "qwen35_moe_modules" | "qwen3.5_moe_modules"
        );
    }
    if let Ok(v) = std::env::var("HIPFIRE_QWEN35_PAGED_EXPERTS") {
        return matches!(v.as_str(), "1" | "true" | "on" | "yes");
    }
    hipfire_config::load_config_bundle()
        .config
        .qwen35_paged_experts
}

pub(crate) fn qwen35_expert_cache_budget_bytes() -> u64 {
    if let Some(bytes) = std::env::var("HIPFIRE_QWEN35_EXPERT_CACHE_BYTES")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
    {
        return bytes;
    }
    std::env::var("HIPFIRE_QWEN35_EXPERT_CACHE_MB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| {
            hipfire_config::load_config_bundle()
                .config
                .qwen35_expert_cache_mb
        })
        .saturating_mul(1024 * 1024)
}

pub(crate) fn infer_attn_output_gate_from_hfq(
    hfq: &HfqFile,
    n_layers: usize,
    q_dim: usize,
) -> Option<bool> {
    for i in 0..n_layers {
        let name = format!("model.layers.{i}.self_attn.q_proj.weight");
        let Some(info) = hfq.find_tensor_info(&name) else {
            continue;
        };
        let Some(&rows) = info.shape.first() else {
            continue;
        };
        let rows = rows as usize;
        if rows == q_dim {
            return Some(false);
        }
        if rows == q_dim * 2 {
            return Some(true);
        }
    }
    None
}

fn qwen35_fa_q_dim(config: &Qwen35Config) -> usize {
    config.n_heads * config.head_dim
}

fn qwen35_fa_q_out_dim(config: &Qwen35Config) -> usize {
    qwen35_fa_q_dim(config) * if config.attn_output_gate { 2 } else { 1 }
}

fn qwen35_materialize_fa_q(
    gpu: &mut Gpu,
    config: &Qwen35Config,
    q_full: &GpuTensor,
    q: &GpuTensor,
    gate: &GpuTensor,
    rows: usize,
) -> HipResult<()> {
    if config.attn_output_gate {
        if rows == 1 {
            gpu.deinterleave_f32(q_full, q, gate, config.n_heads, config.head_dim)
        } else {
            gpu.deinterleave_f32_batched(q_full, q, gate, config.n_heads, config.head_dim, rows)
        }
    } else {
        gpu.memcpy_dtod_auto(&q.buf, &q_full.buf, rows * qwen35_fa_q_dim(config) * 4)
    }
}

fn qwen35_apply_fa_gate(
    gpu: &mut Gpu,
    config: &Qwen35Config,
    attn_out: &GpuTensor,
    gate: &GpuTensor,
) -> HipResult<()> {
    if config.attn_output_gate {
        gpu.sigmoid_mul_f32(attn_out, gate)
    } else {
        Ok(())
    }
}

fn qwen35_attention_wo_residual(
    gpu: &mut Gpu,
    config: &Qwen35Config,
    layer_idx: usize,
    wo: &WeightTensor,
    attn_out: &GpuTensor,
    residual: &GpuTensor,
    tmp_out: &GpuTensor,
) -> HipResult<()> {
    let invocation = ffn_bf16::attention_wo_residual_invocation_from_shape(
        layer_idx,
        wo.k,
        wo.m,
        config.attn_output_gate,
        ffn_bf16::DenseFfnBackendPreference::GpuProduction,
        false,
    );
    if config.attn_output_gate {
        let result = weight_gemv_residual(gpu, wo, attn_out, residual);
        if result.is_ok() && ffn_bf16::config().trace {
            let output = ffn_bf16::projection_module_output(&invocation);
            let evidence_json = ffn_bf16::projection_module_output_json(&output);
            eprintln!(
                "[qwen35 projection module] module={} preferred_backend={} selected_backend={} oracle_backend={} fallback_reason={} mutates_residual={} evidence_json={}",
                output.module_id,
                invocation.contract.preferred_backend.as_str(),
                output.selected_backend.as_str(),
                output.oracle_backend.as_str(),
                output.fallback_reason.unwrap_or("none"),
                output.mutates_residual,
                evidence_json,
            );
        }
        result
    } else {
        weight_gemv(gpu, wo, attn_out, tmp_out)?;
        let result = gpu.add_inplace_f32(residual, tmp_out);
        if result.is_ok() && ffn_bf16::config().trace {
            let output = ffn_bf16::projection_module_output(&invocation);
            let evidence_json = ffn_bf16::projection_module_output_json(&output);
            eprintln!(
                "[qwen35 projection module] module={} preferred_backend={} selected_backend={} oracle_backend={} fallback_reason={} mutates_residual={} evidence_json={}",
                output.module_id,
                invocation.contract.preferred_backend.as_str(),
                output.selected_backend.as_str(),
                output.oracle_backend.as_str(),
                output.fallback_reason.unwrap_or("none"),
                output.mutates_residual,
                evidence_json,
            );
        }
        result
    }
}

// ─── Forward pass (decode, one token at a time) ─────────────────────────

/// Run one token through the Qwen3.5 model. Returns logits.
/// For DeltaNet layers, updates state in-place (S matrix + conv ring buffer).
/// For full attention layers, uses KV cache like standard transformer.
pub fn forward(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
) -> HipResult<Vec<f32>> {
    let dim = config.dim;

    // Embedding lookup
    let x = gpu.alloc_tensor(&[dim], DType::F32)?;
    let embed_result = match weights.embd_format {
        EmbeddingFormat::HFQ4G256 => {
            gpu.embedding_lookup_hfq4g256(&weights.token_embd, &x, token, dim)
        }
        EmbeddingFormat::HFQ4G128 => {
            gpu.embedding_lookup_hfq4g128(&weights.token_embd, &x, token, dim)
        }
        EmbeddingFormat::Q8_0 => gpu.embedding_lookup_q8(&weights.token_embd, &x, token, dim),
        EmbeddingFormat::BF16 => gpu.embedding_lookup_bf16(&weights.token_embd, &x, token, dim),
        EmbeddingFormat::F16 => gpu.embedding_lookup_f16(&weights.token_embd, &x, token, dim),
        EmbeddingFormat::F32 => gpu.embedding_lookup(&weights.token_embd, &x, token, dim),
        _ => panic!("unsupported embedding format"),
    };
    if let Err(e) = embed_result {
        let _ = gpu.free_tensor(x);
        return Err(e);
    }

    forward_from_x(gpu, weights, config, x, pos, kv_cache, dn_state)
}

/// Shared forward pass — returns logits as CPU Vec<f32>.
fn forward_from_x(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    x: GpuTensor,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
) -> HipResult<Vec<f32>> {
    let logits_gpu = forward_from_x_gpu(gpu, weights, config, x, pos, kv_cache, dn_state)?;
    let logits_data = match gpu.download_f32(&logits_gpu) {
        Ok(v) => v,
        Err(e) => {
            let _ = gpu.free_tensor(logits_gpu);
            return Err(e);
        }
    };
    gpu.free_tensor(logits_gpu)?;
    Ok(logits_data)
}

/// Shared forward pass — returns logits as GPU tensor (no download).
/// Shared forward pass — returns logits as GPU tensor (no download).
/// Caller must free the returned tensor.
///
/// Delegates to `forward_scratch_layers` via a temporary `Qwen35Scratch`,
/// ensuring test/demo paths exercise the same pipeline code as production.
/// NOT production-representative for benchmarking: allocates and frees a full
/// scratch bundle per call. Use `forward_scratch` with a persistent scratch
/// for perf measurement. Per-layer `DEBUG_LAYERS` trace and `trace_finite`
/// "qkvza" checkpoint are not emitted in this path — they are available
/// via `dump_hidden_localize` in the scratch path under HIPFIRE_DUMP_HIDDEN.
fn forward_from_x_gpu(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    x: GpuTensor,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
) -> HipResult<GpuTensor> {
    let dim = config.dim;

    // Allocate a temporary scratch bundle. repeat_window=1 (unused in this path).
    // kv_max_seq=8192 matches Qwen35Scratch::new default — sufficient for
    // test/demo single-token forward; these callers don't prefill.
    let scratch = Qwen35Scratch::new(gpu, config, 1)?;

    // Copy input embedding into scratch.x
    gpu.hip.memcpy_dtod(&scratch.x.buf, &x.buf, dim * 4)?;
    gpu.free_tensor(x)?;

    // Set position buffer
    let pos_i32 = pos as i32;
    gpu.hip
        .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;

    // DEBUG_LAYERS: dump embedding + per-layer norms (same as old forward_from_x_gpu)
    let debug_layers = std::env::var("DEBUG_LAYERS").is_ok();
    if debug_layers && pos == 0 {
        let hid = gpu.download_f32(&scratch.x)?;
        let norm: f32 = hid.iter().map(|v| v * v).sum::<f32>().sqrt();
        eprintln!(
            "EMB: first4=[{:.6},{:.6},{:.6},{:.6}] norm={norm:.4}",
            hid[0], hid[1], hid[2], hid[3]
        );
    }

    // Run the production pipeline
    forward_scratch_layers(
        gpu, weights, config, pos, kv_cache, dn_state, &scratch, None, true, None,
    )?;

    // DEBUG_LAYERS: dump per-layer residual norms
    if debug_layers && pos == 0 {
        let hid = gpu.download_f32(&scratch.x)?;
        let norm: f32 = hid.iter().map(|v| v * v).sum::<f32>().sqrt();
        eprintln!(
            "POST: first4=[{:.4},{:.4},{:.4},{:.4}] norm={norm:.2}",
            hid[0], hid[1], hid[2], hid[3]
        );
    }

    // Copy logits out of scratch before freeing — the returned tensor must
    // outlive the scratch bundle.
    let logits = gpu.alloc_tensor(&[config.vocab_size], DType::F32)?;
    gpu.hip
        .memcpy_dtod(&logits.buf, &scratch.logits.buf, config.vocab_size * 4)?;

    // Free scratch (all pre-allocated buffers)
    scratch.free_gpu(gpu);

    Ok(logits)
}

/// Pre-allocated scratch buffers for zero-alloc qwen35 forward + GPU sampling.
pub struct Qwen35Scratch {
    // Persistent state
    pub x: GpuTensor,                      // [dim]
    pub tmp: GpuTensor,                    // [dim]
    pub pos_buf: hip_bridge::DeviceBuffer, // 4 bytes

    // DeltaNet temporaries (reused across layers)
    pub dn_qkv: GpuTensor,      // [qkv_dim]
    pub dn_z: GpuTensor,        // [v_dim]
    pub dn_alpha: GpuTensor,    // [n_v_heads]
    pub dn_beta: GpuTensor,     // [n_v_heads]
    pub dn_conv_out: GpuTensor, // [qkv_dim]
    pub dn_q: GpuTensor,        // [v_dim] (after repeat-interleave)
    pub dn_k: GpuTensor,        // [v_dim]
    pub dn_v: GpuTensor,        // [v_dim]
    pub dn_q_raw: GpuTensor,    // [k_dim] (before repeat)
    pub dn_k_raw: GpuTensor,    // [k_dim]
    pub dn_attn_out: GpuTensor, // [v_dim]
    pub dn_normed: GpuTensor,   // [v_dim]

    // FullAttn temporaries (reused across layers)
    pub fa_q_full: GpuTensor,   // [n_heads * head_dim * 2]
    pub fa_q: GpuTensor,        // [n_heads * head_dim]
    pub fa_gate: GpuTensor,     // [n_heads * head_dim]
    pub fa_k: GpuTensor,        // [n_kv_heads * head_dim]
    pub fa_v: GpuTensor,        // [n_kv_heads * head_dim]
    pub fa_attn_out: GpuTensor, // [n_heads * head_dim]

    // Shared (used by both layer types)
    pub o: GpuTensor,          // [dim]
    pub gate_ffn: GpuTensor,   // [hidden_dim]
    pub up: GpuTensor,         // [hidden_dim]
    pub ffn_hidden: GpuTensor, // [hidden_dim]
    pub ffn_out: GpuTensor,    // [dim]

    // Sampling
    pub logits: GpuTensor,     // [vocab_size]
    pub sample_buf: GpuTensor, // [2] — token_id + rng
    pub repeat_buf: GpuTensor, // [repeat_window]

    // MagnumQuant rotation scratch: FWHT(x) shared across Q/K/V (or gate/up, etc).
    // Sized to max(dim, hidden_dim) — one rotation per batch replaces one per GEMV.
    pub x_rot: GpuTensor, // [max(dim, hidden_dim)]

    // Flash attention partials buffer for tile+reduce 2-kernel path.
    // Size: n_heads * max_tiles * (2 + head_dim) floats.
    pub flash_partials: GpuTensor,
    // Flash attention tri-state (applies to Q8 path; asym modes are flash-only):
    //   0 = never      force non-flash at all contexts (except >15K sanity)
    //   1 = auto       (default) flash kicks in at ctx >= 2048
    //   2 = always     force flash at all contexts
    pub flash_mode: u8,

    // MoE scratch (allocated only when config.num_experts > 0). Pre-allocated
    // so moe_ffn_decode can be captured by hipGraph — the per-layer allocs
    // it used to do violated the "no allocator ops while capturing" rule.
    pub moe_router_logits: Option<GpuTensor>, // [num_experts]
    pub moe_scalar_buf: Option<GpuTensor>,    // [1] shared-expert gate scalar
    pub moe_x_rot: Option<GpuTensor>,         // [dim]
    pub moe_gate_up_buf: Option<GpuTensor>,   // [2*max_inter]   fallback path
    pub moe_gate_buf: Option<GpuTensor>,      // [max_inter]     fallback path
    pub moe_up_buf: Option<GpuTensor>,        // [max_inter]     fallback path
    pub moe_ffn_hidden: Option<GpuTensor>,    // [max_inter]     fallback path
    pub moe_ffn_out: Option<GpuTensor>,       // [dim]           fallback path
    pub moe_gate_batch: Option<GpuTensor>,    // [k × mi]
    pub moe_up_batch: Option<GpuTensor>,      // [k × mi]
    pub moe_hidden_batch: Option<GpuTensor>,  // [k × mi], unrotated mixed fallback
    pub moe_rot_batch: Option<GpuTensor>,     // [k × mi]
    /// Phase 2b: GPU-side top-K outputs (kept on-device so moe_ffn_decode
    /// can stay in a graph-capturable stream).
    pub moe_topk_indices: Option<GpuTensor>, // [k] i32 stored as f32 alias
    pub moe_topk_weights: Option<GpuTensor>,  // [k] f32
    // Atomic-free MoE down expansion buffer for decode — [k × dim] f32.
    // Paired with `gemv_hfq4g256_moe_down_k8_indexed_batched_expanded` +
    // `moe_down_combine_k8_batched` (batch_size=1) in `moe_ffn_decode_impl`'s
    // use_gpu_topk path. Replaces the K_TOP-way atomicAdd that introduced
    // non-deterministic wavefront-order-dependent FP rounding under hipGraph
    // replay (task #100).
    pub moe_down_expanded: Option<GpuTensor>,
    // Per-slot rotated gate_up input — [k × dim] f32, the mirror of
    // `moe_down_expanded` on the input side. The indexed OQ gate_up GEMVs read
    // one rotated basis PER (token, krank) because routed experts carry
    // different AWQ scales; `moe_x_rot` holds only the shared single-basis
    // rotation and cannot serve them. Written by
    // `rotate_x_mq_awq_indexed_batched`.
    pub moe_x_rot_expanded: Option<GpuTensor>,
    // Mixed paged-expert decode uses one tile-sized bucket at a time so the
    // launch dtype matches that expert's pointer layout. Persistent scratch
    // keeps the decode path allocation-free and works for K=8 and K=10.
    pub moe_bucket_sorted: Option<GpuTensor>, // [16] i32 bytes
    pub moe_bucket_inverse: Option<GpuTensor>, // [k] i32 bytes
    pub moe_bucket_tile_ids: Option<GpuTensor>, // [1] i32 bytes
    pub moe_bucket_y_gate_up: Option<GpuTensor>, // [16 × 2mi]
    pub moe_bucket_y_down: Option<GpuTensor>, // [16 × dim]

    // Optional long-prefill scratch. Default is None to preserve VRAM
    // footprint; set HIPFIRE_PREFILL_REUSE_PBS=1 to allocate and reuse it.
    pub prefill_batch: Option<PrefillBatchScratch>,
}

impl Qwen35Scratch {
    pub fn new(gpu: &mut Gpu, config: &Qwen35Config, repeat_window: usize) -> HipResult<Self> {
        // Flash partials are sized for up to 8192 ctx. Override via new_with_kv_max.
        Self::new_with_kv_max(gpu, config, repeat_window, 8192)
    }

    pub fn new_with_kv_max(
        gpu: &mut Gpu,
        config: &Qwen35Config,
        repeat_window: usize,
        kv_max_seq: usize,
    ) -> HipResult<Self> {
        let dim = config.dim;
        let k_dim = config.linear_num_key_heads * config.linear_key_head_dim;
        let v_dim = config.linear_num_value_heads * config.linear_value_head_dim;
        let qkv_dim = k_dim * 2 + v_dim;
        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;

        Ok(Self {
            x: gpu.alloc_tensor(&[dim], DType::F32)?,
            tmp: gpu.alloc_tensor(&[dim], DType::F32)?,
            pos_buf: gpu.hip.malloc(4)?,

            dn_qkv: gpu.alloc_tensor(&[qkv_dim], DType::F32)?,
            dn_z: gpu.alloc_tensor(&[v_dim], DType::F32)?,
            dn_alpha: gpu.alloc_tensor(&[config.linear_num_value_heads], DType::F32)?,
            dn_beta: gpu.alloc_tensor(&[config.linear_num_value_heads], DType::F32)?,
            dn_conv_out: gpu.alloc_tensor(&[qkv_dim], DType::F32)?,
            dn_q: gpu.alloc_tensor(&[v_dim], DType::F32)?,
            dn_k: gpu.alloc_tensor(&[v_dim], DType::F32)?,
            dn_v: gpu.alloc_tensor(&[v_dim], DType::F32)?,
            dn_q_raw: gpu.alloc_tensor(&[k_dim], DType::F32)?,
            dn_k_raw: gpu.alloc_tensor(&[k_dim], DType::F32)?,
            dn_attn_out: gpu.alloc_tensor(&[v_dim], DType::F32)?,
            dn_normed: gpu.alloc_tensor(&[v_dim], DType::F32)?,

            fa_q_full: gpu.alloc_tensor(&[q_dim * 2], DType::F32)?,
            fa_q: gpu.alloc_tensor(&[q_dim], DType::F32)?,
            fa_gate: gpu.alloc_tensor(&[q_dim], DType::F32)?,
            fa_k: gpu.alloc_tensor(&[kv_dim], DType::F32)?,
            fa_v: gpu.alloc_tensor(&[kv_dim], DType::F32)?,
            fa_attn_out: gpu.alloc_tensor(&[q_dim], DType::F32)?,

            o: gpu.alloc_tensor(&[dim], DType::F32)?,
            gate_ffn: gpu.alloc_tensor(&[config.hidden_dim], DType::F32)?,
            up: gpu.alloc_tensor(&[config.hidden_dim], DType::F32)?,
            ffn_hidden: gpu.alloc_tensor(&[config.hidden_dim], DType::F32)?,
            ffn_out: gpu.alloc_tensor(&[dim], DType::F32)?,

            logits: gpu.alloc_tensor(&[config.vocab_size], DType::F32)?,
            sample_buf: gpu.alloc_tensor(&[2], DType::F32)?,
            repeat_buf: gpu.alloc_tensor(&[repeat_window], DType::F32)?,
            x_rot: gpu.alloc_tensor(&[dim.max(config.hidden_dim)], DType::F32)?,

            // Flash attention partials: enough for max_seq with tile_size=128.
            // n_heads * max_tiles * (2 + head_dim) floats per batched query
            // position; total buffer = batch_mult × per-position-bytes.
            //
            // batch_mult is the maximum query positions a single FA dispatch
            // can fit; the dispatcher (`launch_asym_flash_batched`) reads the
            // buffer's actual capacity at call time and auto-chunks larger
            // prefill batches into multiple sub-launches. So a lower
            // batch_mult here trades ~linear extra dispatch overhead on
            // prefill (PREFILL_MAX_BATCH=256 → ceil(256/batch_mult) calls per
            // FA layer) for ~linearly less VRAM at long context.
            //
            // The per-position size scales with kv_max_seq (= physical_cap
            // post-eviction), and that scaling is what made #85 visible: at
            // max_seq=170k, no CASK, 27B (n_heads=24, head_dim=256) the old
            // batch_mult=64 → 2.1 GB just for these partials, exceeding VRAM
            // headroom on 24 GB cards. Cutting batch_mult by 4× (16) keeps
            // the prefill chunking moderate while saving 1.6 GB at that
            // worst-case shape; CASK-on workloads (small physical_cap) are
            // unaffected because the buffer is already tiny there.
            //
            // Override with HIPFIRE_FLASH_PARTIALS_BATCH for tuning. Power of
            // two preferred (matches FA dispatcher chunking).
            flash_partials: {
                let tile_size = 128usize;
                let max_tiles = kv_max_seq.div_ceil(tile_size);
                let batch_mult = std::env::var("HIPFIRE_FLASH_PARTIALS_BATCH")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| (1..=PREFILL_MAX_BATCH).contains(&n))
                    .unwrap_or(16);
                gpu.alloc_tensor(
                    &[batch_mult * config.n_heads * max_tiles * (2 + config.head_dim)],
                    DType::F32,
                )?
            },
            // Flash attention tri-state for the Q8 path. Asym modes always
            // flash regardless.
            //   HIPFIRE_ATTN_FLASH=never|0|off    → non-flash at all contexts
            //   HIPFIRE_ATTN_FLASH=auto|1|on      → flash at ctx >= 2048
            //   HIPFIRE_ATTN_FLASH=always|2|force → flash at all contexts
            //
            // Default on gfx11/gfx12 (graph-capable archs): `2` (always
            // flash). On other archs: `1` (auto). The capture path at
            // qwen35.rs:8199 hard-wires `use_flash = capture_mode || ...`
            // because attention_q8_0_kv has variable block_size + variable
            // shared-mem (not capture-safe). Without an always-flash default
            // on capture-capable archs, direct mode at small ctx silently
            // uses attention_q8_0_kv while a captured-and-replayed forward
            // uses attention_flash_q8_0 — same math, different fp32
            // reduction order, observed as ~0.44 logit delta direct-vs-graph
            // on shisa-Qwen3.6-A3B-PARO (see
            // .scratch/hipgraph-moe-drift-audit.md Part A). Aligning the
            // default flips both paths to `attention_flash_q8_0` and makes
            // direct vs graph byte-identical at the cost of moving small-
            // context decode off the non-flash kernel (~few % attention
            // perf hit, small contribution to total MoE decode time).
            // Honors HIPFIRE_ATTN_FLASH=never|0|off as an explicit override
            // for users who prefer the non-flash kernel and don't intend
            // to use graph capture.
            flash_mode: match std::env::var("HIPFIRE_ATTN_FLASH").as_deref() {
                Ok("never") | Ok("0") | Ok("off") => 0,
                Ok("always") | Ok("2") | Ok("force") => 2,
                _ => {
                    let graph_capable_arch =
                        gpu.arch.starts_with("gfx12") || gpu.arch.starts_with("gfx11");
                    if graph_capable_arch {
                        2
                    } else {
                        1
                    }
                }
            },

            moe_router_logits: None,
            moe_scalar_buf: None,
            moe_x_rot: None,
            moe_gate_up_buf: None,
            moe_gate_buf: None,
            moe_up_buf: None,
            moe_ffn_hidden: None,
            moe_ffn_out: None,
            moe_gate_batch: None,
            moe_up_batch: None,
            moe_hidden_batch: None,
            moe_rot_batch: None,
            moe_topk_indices: None,
            moe_topk_weights: None,
            moe_down_expanded: None,
            moe_x_rot_expanded: None,
            moe_bucket_sorted: None,
            moe_bucket_inverse: None,
            moe_bucket_tile_ids: None,
            moe_bucket_y_gate_up: None,
            moe_bucket_y_down: None,
            prefill_batch: None,
        })
        .and_then(|mut s| {
            // Allocate MoE scratch only for MoE configs. Done after the
            // main struct init so these Options start as None for dense
            // models and never cost VRAM there.
            if config.num_experts > 0 {
                let hidden = config.dim;
                let n_exp = config.num_experts;
                let mi = config.moe_intermediate_size;
                let smi = config.shared_expert_intermediate_size;
                let max_inter = mi.max(smi);
                let k = config.num_experts_per_tok;
                s.moe_router_logits = Some(gpu.alloc_tensor(&[n_exp], DType::F32)?);
                s.moe_scalar_buf = Some(gpu.alloc_tensor(&[1], DType::F32)?);
                s.moe_x_rot = Some(gpu.alloc_tensor(&[hidden], DType::F32)?);
                s.moe_gate_up_buf = Some(gpu.alloc_tensor(&[2 * max_inter], DType::F32)?);
                s.moe_gate_buf = Some(gpu.alloc_tensor(&[max_inter], DType::F32)?);
                s.moe_up_buf = Some(gpu.alloc_tensor(&[max_inter], DType::F32)?);
                s.moe_ffn_hidden = Some(gpu.alloc_tensor(&[max_inter], DType::F32)?);
                s.moe_ffn_out = Some(gpu.alloc_tensor(&[hidden], DType::F32)?);
                s.moe_gate_batch = Some(gpu.alloc_tensor(&[k * mi], DType::F32)?);
                s.moe_up_batch = Some(gpu.alloc_tensor(&[k * mi], DType::F32)?);
                s.moe_hidden_batch = Some(gpu.alloc_tensor(&[k * mi], DType::F32)?);
                s.moe_rot_batch = Some(gpu.alloc_tensor(&[k * mi], DType::F32)?);
                // i32 topk_indices stored in an F32 tensor (same byte width).
                // The kernel that writes it casts the buffer to int*, and the
                // indexed MoE GEMV kernels read it as int*.
                s.moe_topk_indices = Some(gpu.alloc_tensor(&[k], DType::F32)?);
                s.moe_topk_weights = Some(gpu.alloc_tensor(&[k], DType::F32)?);
                // Atomic-free decode MoE down output: [k × dim].
                s.moe_down_expanded = Some(gpu.alloc_tensor(&[k * hidden], DType::F32)?);
                s.moe_x_rot_expanded = Some(gpu.alloc_tensor(&[k * hidden], DType::F32)?);
                s.moe_bucket_sorted = Some(gpu.alloc_tensor(&[16 * 4], DType::Raw)?);
                s.moe_bucket_inverse = Some(gpu.alloc_tensor(&[k * 4], DType::Raw)?);
                s.moe_bucket_tile_ids = Some(gpu.alloc_tensor(&[4], DType::Raw)?);
                s.moe_bucket_y_gate_up = Some(gpu.alloc_tensor(&[16 * 2 * mi], DType::F32)?);
                s.moe_bucket_y_down = Some(gpu.alloc_tensor(&[16 * hidden], DType::F32)?);
                // Pre-warm MQ FWHT sign tables (otherwise the lazy init in
                // ensure_mq_signs fires during the first moe_ffn_decode and
                // blows up hipGraph capture with a hipMalloc-in-capture
                // error). Idempotent if already computed.
                gpu.ensure_mq_signs()?;
            }
            // Resident by default: without it every batched prefill allocated
            // (and freed) the whole chunk scratch, ~270 ms of GTT allocation
            // before a short prompt's first kernel on Qwen3.8-27B (TTFT 486 ->
            // 199 ms at 35 tokens). Peak memory is the same either way.
            // HIPFIRE_PREFILL_REUSE_PBS=0 restores per-call allocation.
            if std::env::var("HIPFIRE_PREFILL_REUSE_PBS").ok().as_deref() != Some("0") {
                let max_batch = std::env::var("HIPFIRE_PREFILL_MAX_BATCH")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v >= 2)
                    .unwrap_or(default_prefill_max_batch(config));
                s.prefill_batch = Some(PrefillBatchScratch::new(gpu, config, max_batch)?);
            }
            Ok(s)
        })
    }

    /// Free all GPU tensors. Call before drop to return VRAM.
    pub fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.x);
        let _ = gpu.free_tensor(self.tmp);
        // pos_buf is held as a raw DeviceBuffer and dropped via gpu.hip.free
        // directly (free_tensor would have bound the thread internally).
        // Bind explicitly so HIP affinity doesn't depend on the order of
        // preceding free_tensor calls.
        let _ = gpu.bind_thread();
        let _ = gpu.hip.free(self.pos_buf);
        for t in [
            self.dn_qkv,
            self.dn_z,
            self.dn_alpha,
            self.dn_beta,
            self.dn_conv_out,
            self.dn_q,
            self.dn_k,
            self.dn_v,
            self.dn_q_raw,
            self.dn_k_raw,
            self.dn_attn_out,
            self.dn_normed,
            self.fa_q_full,
            self.fa_q,
            self.fa_gate,
            self.fa_k,
            self.fa_v,
            self.fa_attn_out,
            self.o,
            self.gate_ffn,
            self.up,
            self.ffn_hidden,
            self.ffn_out,
            self.logits,
            self.sample_buf,
            self.repeat_buf,
            self.x_rot,
            self.flash_partials,
        ] {
            let _ = gpu.free_tensor(t);
        }
        // MoE scratch — only present for MoE configs.
        for buf in [
            self.moe_router_logits,
            self.moe_scalar_buf,
            self.moe_x_rot,
            self.moe_gate_up_buf,
            self.moe_gate_buf,
            self.moe_up_buf,
            self.moe_ffn_hidden,
            self.moe_ffn_out,
            self.moe_gate_batch,
            self.moe_up_batch,
            self.moe_hidden_batch,
            self.moe_rot_batch,
            self.moe_topk_indices,
            self.moe_topk_weights,
            self.moe_down_expanded,
            self.moe_x_rot_expanded,
            self.moe_bucket_sorted,
            self.moe_bucket_inverse,
            self.moe_bucket_tile_ids,
            self.moe_bucket_y_gate_up,
            self.moe_bucket_y_down,
        ]
        .into_iter()
        .flatten()
        {
            let _ = gpu.free_tensor(buf);
        }
        if let Some(pbs) = self.prefill_batch {
            pbs.free_gpu(gpu);
        }
    }
}

/// Per-device scratch bundle for the multi-GPU forward path. Each device gets
/// its own `Qwen35Scratch` because the residual stream `s.x` (and `s.logits`)
/// must live on the device executing the current band's layers — cross-band
/// boundaries copy `s.x` between devices via `Gpus::boundary_copy`. `s.logits`
/// is also allocated per-device for simplicity (~600 KB each at vocab=152K)
/// even though only the output device's `s.logits` is consumed post-loop.
pub struct Qwen35ScratchSet {
    pub per_device: Vec<Qwen35Scratch>,
}

impl Qwen35ScratchSet {
    pub fn new_with_kv_max_multi(
        gpus: &mut Gpus,
        config: &Qwen35Config,
        repeat_window: usize,
        kv_max_seq: usize,
    ) -> HipResult<Self> {
        let mut per_device = Vec::with_capacity(gpus.devices.len());
        for dev_idx in 0..gpus.devices.len() {
            let g = &mut gpus.devices[dev_idx];
            per_device.push(Qwen35Scratch::new_with_kv_max(
                g,
                config,
                repeat_window,
                kv_max_seq,
            )?);
        }
        Ok(Self { per_device })
    }

    pub fn free_gpu_multi(self, gpus: &mut Gpus) {
        for (dev_idx, scratch) in self.per_device.into_iter().enumerate() {
            scratch.free_gpu(&mut gpus.devices[dev_idx]);
        }
    }
}

/// Zero-alloc forward pass using pre-allocated scratch buffers.
/// Logits stay on GPU in scratch.logits. Returns nothing — caller uses scratch.logits.
pub fn forward_scratch(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
    scratch: &Qwen35Scratch,
) -> HipResult<()> {
    let _trace_rows = hipfire_dispatch::moe_telemetry::trace_rows([pos]);
    let dim = config.dim;
    // hipGraph capture for MoE was previously gated off-by-default behind
    // HIPFIRE_GRAPH_MOE=1 because of a known drift bug (task #100): under
    // capture, A3B accumulated a per-step ~1-ULP delta that compounded
    // through the KV cache + GDN state and crossed the top-1 margin at
    // step ~7 (q8 KV) or ~114 (asym3 KV), producing visible token-loop
    // attractors by step 30-50 ("- **One**\n- **One**\n…").
    //
    // Root cause (fixed 2026-05-21): `gemv_hfq4g256_moe_down_residual_scaled_k8_indexed`
    // used K_TOP=8 concurrent `atomicAdd` writes per output row. FP32
    // addition is non-associative, so the final bits depend on wavefront
    // scheduling order. Under hipGraph replay that order differs from
    // direct execution (graph scheduling pipelines kernels differently),
    // introducing the systematic per-step delta. The kernel's own header
    // (`kernels/src/gemv_hfq4g256_moe_down.hip:14-19`) had already flagged
    // this non-determinism but rated it negligible based on the
    // direct-only smoke test — capture amplifies the effect.
    //
    // Fix: the MoE FFN decode path now uses the atomic-free expand+combine
    // pattern already used in prefill (`forward_prefill_batch_with_pbs`
    // L5217-5232): `gemv_hfq4g256_moe_down_k8_indexed_batched_expanded`
    // writes one row per (expert-rank, m), then `moe_down_combine_k8_batched`
    // sums K_TOP slots into x_residual in a fixed iteration order. The
    // resulting MoE FFN output is byte-deterministic under both direct
    // execution and hipGraph replay.
    //
    // HIPFIRE_GRAPH_MOE remains opt-in (set to "1" to enable). The atomic
    // fix is necessary but not sufficient — the CPU-topK fallback path
    // (when not all gate-side MoE weights are MQ4G256, e.g. router=Q8 per
    // the post-2026-04 router-attractor fix) calls `download_f32(router_logits)`,
    // a sync D2H that fails under graph capture with hipError 906. Until
    // that D2H is migrated to a capture-safe equivalent, opting in only
    // works for models where the runtime takes the use_gpu_topk path.
    //
    // Reproducer used to characterize the fix:
    //   HIPFIRE_GRAPH=1 HIPFIRE_GRAPH_MOE=1 HIPFIRE_SMOKE_KV=q8 \
    //   HIPFIRE_SMOKE_MODE=chat HIPFIRE_SMOKE_STEPS=200 \
    //   HIPFIRE_SMOKE_PROMPT="Count from one to twenty in English." \
    //   ./target/release/examples/a3b_smoke_forward <uniform-mq4-a3b>
    //
    // Per-forward env var lookups cached via OnceLock — these used to fire
    // ~16-46 std::env::var() syscalls per cycle on 27B decode, allocating a
    // String and walking the env table each time. Process env can't legitimately
    // change between forward calls; cache once and read atomically.
    static ALLOW_MOE_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static GRAPH_OVERRIDE_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    // Opt-in: set HIPFIRE_GRAPH_MOE=1 to enable graph capture for the MoE
    // forward path. Default-off until a follow-up makes the CPU-topK
    // fallback's `download_f32(router_logits)` D2H sync capture-safe —
    // mixed-kmap A3B (post-PR #199) routes through that fallback and crashes
    // with hipError 906 under graph capture. The atomicAdd-determinism fix in
    // this commit removes the use_gpu_topk path's drift, which is the necessary
    // first step, but is not sufficient to enable MoE+graph by default.
    let allow_moe = *ALLOW_MOE_ENV
        .get_or_init(|| std::env::var("HIPFIRE_GRAPH_MOE").ok().as_deref() == Some("1"));
    // hipGraph per-forward-pass capture/replay default policy:
    //   - gfx12 (RDNA4): default-ON. +2.4-2.7% decode on 9B Qwen 3.5
    //     MFP4G32 (5-run mean, all positive, tight variance, 2026-05-11).
    //   - gfx11 (RDNA3 / 3.5): default-ON. +0.6-0.7% decode on 9B and
    //     0.8B HFP4G32 on 7900 XTX (5-run mean per model, all positive,
    //     variance 1.001-1.010×, 2026-05-11). Smaller win than gfx12 —
    //     gfx11 has less per-launch overhead to amortize — but real
    //     and consistent across model sizes.
    //   - other archs (RDNA1/2, CDNA): default-OFF (opt-in via
    //     HIPFIRE_GRAPH=1) since not yet A/B'd on those.
    //   - MoE configs: opt-in via HIPFIRE_GRAPH_MOE=1. The ~30-50-token
    //     attractor drift in the use_gpu_topk MoE down step was fixed
    //     2026-05-21 (task #100 — atomicAdd → expand+combine), but the
    //     CPU-topK fallback's `download_f32(router_logits)` D2H sync
    //     remains capture-incompatible, so mixed-kmap A3B (post-PR #199)
    //     can crash under graph capture even with the fix. Once that
    //     D2H is migrated to a capture-safe path, the MoE default can
    //     be flipped to follow the arch defaults.
    // Explicit HIPFIRE_GRAPH=0 always wins (kill switch).
    let graph_override =
        *GRAPH_OVERRIDE_ENV.get_or_init(|| match std::env::var("HIPFIRE_GRAPH").ok().as_deref() {
            Some("0") => Some(false),
            Some("1") => Some(true),
            _ => None,
        });
    let graph_arch_default = gpu.arch.starts_with("gfx12") || gpu.arch.starts_with("gfx11");
    let graph_enabled = graph_override.unwrap_or(graph_arch_default);
    // AR-forward hipGraph DISABLED (2026-05-15) — this disable SUPERSEDES the
    // arch-default re-enable merged from master (`graph_enabled` above is kept
    // live so the HIPFIRE_GRAPH parse and kill switch stay wired for when the
    // path is flipped back on). Empirically on ROCm 7.2.2 + gfx11 +
    // Qwen3.5-27B mq4, both replay AND capture+launch produce a token-0
    // attractor outside very narrow conditions:
    //   - Capture+launch at position 2 (after 1 direct warmup) → `!!!!!`
    //   - Capture+launch at position 4 (after 3 direct warmups) → correct
    //   - Replay of a working capture (any position) → `!!!!!` from pos+1 on
    // The kernarg-snapshot bug isn't fixable by warmup tuning OR caller-driven
    // commit gating (`end_decode_turn()`); both fail empirically. Master's
    // task-#100 fix targets MoE drift, NOT this AR-forward attractor, so the
    // merge does not clear the disable. Until the capture/replay attractor is
    // re-verified gone on current ROCm (7.13) via the coherence gate, AR
    // forward is direct-only. Policy infra (`ar_forward_kernel_dirty`,
    // `ar_forward_replay_enabled`, `end_decode_turn()`, `drop_captured_graph()`)
    // is preserved on Gpu so the path can be flipped on once the bug is fixed.
    // AR-forward hipGraph stays OFF. Tested 2026-06-21: with persistent Opus
    // scratch the capture/replay attractor is GONE (replay is coherent), but
    // replay gives NO speedup — decode is kernel-execution-bound, not
    // launch-overhead-bound, so eliminating per-launch cost nets ~0 (40.6 vs
    // 41.5 tok/s). Not worth the capture complexity. See
    // project_gfx1103_decode_memcpy_bound memory.
    // AR-forward hipGraph remains hard-disabled. A 2026-06-25 chaingun merge
    // smoke on gfx1151 showed HIPFIRE_GRAPH=1 regressed qwen3.5-4b mq4 decode
    // from the 65.5 tok/s floor to ~54-56 tok/s, while direct mode still passes
    // the speed gate. Keep the env parser/reporting wired above, but do not use
    // it to enable AR graph execution until capture/replay is re-qualified.
    let use_graph = false;
    let _ = (graph_enabled, allow_moe, gpu.ar_forward_replay_enabled); // suppress unused warnings

    // Embedding lookup into scratch.x (always direct, changes per token)
    match weights.embd_format {
        EmbeddingFormat::HFQ4G256 => {
            gpu.embedding_lookup_hfq4g256(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::HFQ4G128 => {
            gpu.embedding_lookup_hfq4g128(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::Q8_0 => {
            gpu.embedding_lookup_q8(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::BF16 => {
            gpu.embedding_lookup_bf16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F16 => {
            gpu.embedding_lookup_f16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F32 => {
            gpu.embedding_lookup(&weights.token_embd, &scratch.x, token, dim)?
        }
        _ => panic!("unsupported embedding format"),
    }
    trace_stage_if_enabled("forward_scratch embedding done");

    let pos_i32 = pos as i32;
    if use_graph && gpu.ar_forward_replay_enabled && gpu.graph_exec.is_some() {
        // ── Replay path: caller has signalled end_decode_turn() since the
        // last capture AND kernels are not dirty. Cheapest path. ──
        gpu.hip
            .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;
        gpu.graph_launch()?;
    } else if use_graph && gpu.ar_forward_kernel_dirty {
        // ── Direct path (kernel-dirty): kernels are dirty (init or post-
        // model-load). Capture would trip "hipMalloc not permitted under
        // stream capture" on the first inline JIT. Mark clean after a
        // successful direct dispatch so subsequent calls can capture. ──
        gpu.hip
            .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;
        forward_scratch_layers(
            gpu, weights, config, pos, kv_cache, dn_state, scratch, None, true, None,
        )?;
        gpu.ar_forward_kernel_dirty = false;
    } else if use_graph {
        // ── Capture + launch: kernels are clean but caller has not committed
        // a replay yet (or graph_exec is None). Drop any prior captured graph,
        // record a fresh one, and launch it for this forward's output. After
        // the caller signals end_decode_turn(), the most recent capture is
        // promoted to the replay graph for the next decode turn. ──
        if gpu.active_stream.is_none() {
            gpu.active_stream = Some(gpu.hip.stream_create()?);
        }
        gpu.hip
            .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;
        gpu.drop_captured_graph();
        gpu.begin_graph_capture()?;
        forward_scratch_layers(
            gpu, weights, config, pos, kv_cache, dn_state, scratch, None, true, None,
        )?;
        gpu.end_graph_capture()?;
        gpu.graph_launch()?;
    } else {
        // ── Direct path (graph not eligible: arch / MoE config) ──
        gpu.hip
            .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;
        forward_scratch_layers(
            gpu, weights, config, pos, kv_cache, dn_state, scratch, None, true, None,
        )?;
    }
    Ok(())
}

/// Debug-only companion to `forward_scratch` that records each LinearAttention
/// layer's raw replay inputs into `gdn_tape` at `tape_row`.
pub fn forward_scratch_capture_gdn_tape(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
    scratch: &Qwen35Scratch,
    gdn_tape: &mut crate::speculative::GdnTape,
    tape_row: usize,
) -> HipResult<()> {
    let dim = config.dim;
    let pos_i32 = pos as i32;
    gpu.hip
        .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;

    match weights.embd_format {
        EmbeddingFormat::HFQ4G256 => {
            gpu.embedding_lookup_hfq4g256(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::HFQ4G128 => {
            gpu.embedding_lookup_hfq4g128(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::Q8_0 => {
            gpu.embedding_lookup_q8(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::BF16 => {
            gpu.embedding_lookup_bf16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F16 => {
            gpu.embedding_lookup_f16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F32 => {
            gpu.embedding_lookup(&weights.token_embd, &scratch.x, token, dim)?
        }
        _ => panic!("unsupported embedding format"),
    }

    forward_scratch_layers(
        gpu,
        weights,
        config,
        pos,
        kv_cache,
        dn_state,
        scratch,
        None,
        true,
        Some((gdn_tape, tape_row)),
    )
}

/// Accepts the dtypes the batched prefill path can handle (shared by the
/// eligibility check in `forward_prefill_batch` and the per-layer dtype
/// branches in `forward_prefill_chunk`).
#[inline]
// IMPORTANT: This allowlist is paired with the `is_mq*` matchers in
// forward_prefill_chunk (lines 4063+, 4360+, 4768, 4919) and with the
// MoE FFN gate `moe_ffn_batched_admissible`. They MUST be updated together when
// adding a new batchable dtype. Updating one without the others either
// produces dead code (safe but useless) or silent prefill corruption
// (HFQ4-stride GEMM reading a different-stride weight block). See
// docs/plans/mq-lloyd-batched-prefill-followup.md for the full
// checklist + rationale.
//
// As of this PR (issue #116 Phase 5): MQ3G256Lloyd is wired through
// the gemm_*_mq3g256_lloyd_wmma family on gfx11 (always-on) and on
// gfx12 (opt-in via HIPFIRE_LLOYD_GFX12=1). MQ4G256Lloyd is wired
// through the gemm_*_mq4g256_lloyd_wmma family on gfx11 (always-on)
// and gfx12 (opt-in via HIPFIRE_LLOYD_GFX12=1). MQ2G256Lloyd remains
// unwired — MQ2-Lloyd lands separately.
fn is_batchable_la(dt: DType, arch: &str, allow_compact: bool) -> bool {
    // A false here sends a whole layer class down a per-token path with no
    // outward sign but a GEMV-heavy histogram. Name the dtype that declined.
    fn decline(dt: DType, allow_compact: bool) -> bool {
        hipfire_rdna::kernel_trace::record_fallback(
            "is_batchable_la DECLINED -> per-token layer path",
            &format!("{dt:?} (allow_compact={allow_compact})"),
        );
        false
    }
    let always_ok = matches!(
        dt,
        DType::MQ4G256 | DType::HFQ4G256
        | DType::MQ6G256 | DType::HFQ6G256
        | DType::Q8_0
        // Phase 1.5 (PARO): wqkv/wz/wo are ParoQ4G128, w_alpha/w_beta are F32
        // on shisa-Qwen3.6-A3B-PARO. Dispatch in the DeltaNetMoe LA matcher
        // routes these through gemm_hfq4g128 (with per-weight Givens
        // rotation pre-pass) and gemm_f32_batched respectively. Eligibility
        // is gated downstream by the env-keyed moe_ffn_batched_admissible
        // (HIPFIRE_PARO_BATCHED=1) — admitting them here keeps non-PARO
        // models unaffected because no production checkpoint sets
        // wqkv.gpu_dtype = ParoQ4G128 outside the shisa-PARO codepath.
        | DType::ParoQ4G128 | DType::F32 | DType::F16
        // Qtip3G256: batched arms exist (gemm_qtip3g256 + the FA QKV arm in
        // prefill_lowered). Without this line those arms are unreachable — this
        // predicate is the FOURTH admission list a dtype must appear in
        // (is_batchable_la -> pbs_eligible -> the rotation list -> the branch
        // chain), and being absent from any one of them is silent. Measured
        // before it: a qtip3 body prefilled at 234 tok/s against 2128 for an
        // oq4.25++ body of the same model, with the correctly-wired arms below
        // never called. See docs/todo/2026-09-02-prefill-lowered-dispatch-table.md.
        | DType::Qtip3G256
        // BF16 was excluded on gfx1151 by the BUG-001 guard: the batched
        // FullAttention BF16 q/k/v projection was reported to inflate `fa_q`
        // ~9x there, so BF16 prefill was routed through the per-token
        // `forward_scratch` loop and described as "slightly slower".
        //
        // That failure no longer reproduces, and "slightly" was off by a factor
        // of 28. Re-tested on gfx1151 / qwen3.5-0.8b bf16, 2048-token chunk:
        // prefill 58.5 -> 1646.3 tok/s, PPL 24.0318 -> 24.0551, top-1 argmax
        // agreeing at 99.36%. Nothing resembling layer-0 garbage. The llama
        // analogue (BUGS.md, "Batched prefill garbage for bf16/f16 llama
        // models") was root-caused to missing BF16 projection arms rather than
        // an attention-kernel fault and fixed; this reads as the same defect,
        // and the guard outlived it.
        //
        // CAVEAT, deliberately accepted: the batched path is not numerically
        // identical to per-token. Typical |delta logit| is ~6e-2 (max 2.4e-1)
        // against ~4e-6 for pure reordering, and only 15% of positions keep the
        // same top-256 set. The deltas are flat across position (5.99e-2 first
        // half vs 6.60e-2 second), so this is a per-position path difference —
        // most likely q8 KV scales taken per-tile in the batched attention
        // versus per-token in the fallback — not accumulating drift. Anything
        // that needs the two to agree bit-for-bit must pin the path explicitly.
        | DType::BF16
    );
    if always_ok {
        return true;
    }
    // Compact-resident Opus. The caller decides via `allow_compact`; this arm
    // only honours it.
    //
    // HISTORY, because the superseded version of this comment is still quoted:
    // until 2026-08-25 this said the GDN tape and the small-B spec-decode VERIFY
    // had no compact arms, so compact had to be refused for anything but a
    // tape-less seed prefill, citing accept_rate 0.468 -> 0.000 and decode
    // 5.10 -> 1.39 tok/s "with the draft emitting random vocab ids" on
    // Qwen3.8-27B oq4.25++ / DFlash2.
    //
    // That is NO LONGER TRUE and the number does not reproduce. `890d350c0`
    // made `allow_compact = !tape_in_play || compact_tape_batching_allowed()`,
    // and `compact_tape_batching_allowed()` is default ON, so compact batches
    // the verify under a tape on the DEFAULT path — 27.7 -> 57.9 tok/s. Measured
    // on that path today: tape_in_play=true, allow_compact=true, n=17,
    // accept_rate 0.819-0.837. Not 0.000.
    //
    // Left as history rather than deleted because the old text points AWAY from
    // what is now the main remaining lever: verify is batched and still costs
    // ~8ms per token at n=8..32, which is arithmetic intensity, not a
    // correctness wall.
    if dt == DType::OqCompactG256 {
        return if allow_compact {
            true
        } else {
            decline(dt, allow_compact)
        };
    }
    // MQ3 (uniform / HFQ3 family) is batchable on archs with a WMMA
    // family ported. As of this commit:
    //   - gfx11 (gfx1100/1101/1102/1150/1151): wave32 WMMA via the
    //     `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` builtin.
    //   - gfx12 (gfx1200/1201): wave32 WMMA via the `_w32_gfx12` builtin
    //     with K4 unroll + half8_t lane-split, runtime-validated through
    //     the existing HFQ3 dispatch fork (gemm_*_hfq3g256_wmma_gfx12).
    // gfx906 GCN5 / gfx94x CDNA3 lack a ported MQ3 WMMA kernel; they
    // stay on the per-token forward_scratch fallback (correct, just
    // slower). gfx10 RDNA1/2 gains batched-prefill support via the
    // scalar HFQ3 GEMM family below (Phase 1 of
    // docs/plans/gfx10_mq3_prefill.md).
    let mq3_uniform_with_wmma = matches!(dt, DType::MQ3G256)
        && matches!(
            arch,
            "gfx1100"
                | "gfx1101"
                | "gfx1102"
                | "gfx1103"
                | "gfx1150"
                | "gfx1151"
                | "gfx1152"
                | "gfx1200"
                | "gfx1201"
        );

    // gfx10 RDNA1/2 scalar HFQ3 batched-prefill family (Phase 1).
    // Routes the four LA + FA matchers below to the new non-WMMA kernels
    // (gemm_qkv_hfq3g256, gemm_qkvza_hfq3g256, gemm_gate_up_hfq3g256,
    // gemm_hfq3g256_residual). Lloyd-MQ3 stays gated on gfx11+ — no
    // gfx10 Lloyd port (separate larger project).
    let mq3_uniform_with_gfx10_scalar = matches!(dt, DType::MQ3G256)
        && matches!(
            arch,
            "gfx1010" | "gfx1011" | "gfx1012" | "gfx1013" | "gfx1030" | "gfx1031" | "gfx1032"
        );

    // HFP4G32 / MFP4G32 (v2 #2 batched WMMA prefill): same arch gate as
    // MQ3. The 4 fused kernels (gemm_qkv/qkvza/gate_up/residual_hfp4g32_wmma)
    // ship in pairs for gfx11 + gfx12; identical eligibility to llama.rs
    // (see hipfire_runtime::dispatch::is_batchable_la).
    let fp4_with_wmma = matches!(dt, DType::HFP4G32 | DType::MFP4G32)
        && matches!(
            arch,
            "gfx1100"
                | "gfx1101"
                | "gfx1102"
                | "gfx1103"
                | "gfx1150"
                | "gfx1151"
                | "gfx1152"
                | "gfx1200"
                | "gfx1201"
        );

    // Opus W4A4 (Oq4G256): batched-prefill via the grouped/fused WMMA family
    // (gemm_oq4_grouped_wmma / fused_qkvza_oq4_wmma / fused_gate_up_oq4_wmma).
    // These kernels are wave32 WMMA with NO scalar fallback, so the arch gate is
    // the same WMMA set as fp4 (gfx11 + gfx12). The dispatch arms for these
    // layers live in forward_prefill_chunk (LA QKVZA/gate_up/wo/w_down + FA
    // QKV/wo/FFN) and the FusedQkvFamily Oq4 arms — landed in the SAME change, so
    // enabling this gate never routes oq4 to an unhandled batched path.
    //
    // OPT-IN (default OFF) — `HIPFIRE_OQ4_BATCHED_PREFILL=1`. The fused/grouped
    // oq4 kernels are each parity-validated bit-exact in isolation, but the
    // END-TO-END batched prefill diverges from the per-token reference by a
    // measurable margin (≈0.63 mean / 3.95 max logit abs-diff on 0.8b vs the
    // ≈0.018 mq4 W4A16 baseline; enough to flip greedy argmax and, on plain oq4,
    // switch output language). Root cause is most likely that the batched
    // rmsnorm+FWHT activation rotation is not bit-identical to the per-token
    // RmsnormAutomatic rotation, and W4A4's int4 ACTIVATION quantization (a step
    // nonlinearity) amplifies that small pre-quant delta. Per the project's
    // coherence-first rule we do NOT enable a path that degrades output by
    // default; the wiring ships behind this flag for continued root-causing.
    // Decode is unaffected (always per-token oq4, known-good).
    // OQ4+ batched prefill is now the divergence-free W4A16 path (dequant 4-bit
    // weight to f16, f16×f16 WMMA, no int4 act-quant) — coherent like mq4, so it
    // is ON BY DEFAULT for gfx11+ (no longer gated behind HIPFIRE_OQ4_BATCHED_
    // PREFILL). The old gate existed because the W4A4 int4-act batched path
    // diverged (flipped greedy argmax); that path is retired for OQ4+ prefill.
    // Opt OUT with HIPFIRE_OQ4_BATCHED_PREFILL=0 (falls back to per-token prefill).
    let oq4_with_wmma = matches!(dt, DType::Oq4G256)
        && matches!(
            arch,
            "gfx1100"
                | "gfx1101"
                | "gfx1102"
                | "gfx1103"
                | "gfx1150"
                | "gfx1151"
                | "gfx1152"
                | "gfx1200"
                | "gfx1201"
        )
        && std::env::var("HIPFIRE_OQ4_BATCHED_PREFILL").as_deref() != Ok("0");

    // Opus W8A8 (Oq8G256): batched prefill via `gemm_oq8_grouped_act_batched`
    // (quantize_act_oq8 + gemm_oq8_grouped_wmma) at every LA/FA site —
    // qkvza, wo, gate+up, w_down — wired in forward_prefill_chunk alongside this
    // gate, so admitting the dtype never routes oq8 to an unhandled path. Same
    // wave32-WMMA arch set as oq4; there is no scalar fallback.
    //
    // Before this, `is_batchable_la` had no Oq8G256 arm at all, so EVERY oq8
    // model silently dropped to the per-token decode loop for prefill — measured
    // at 86 tok/s vs 1046 for oq4 on the 0.8b (12x). That was an admission gap,
    // not a property of 8-bit weights (plan §13j).
    //
    // Opt out with HIPFIRE_OQ8_BATCHED_PREFILL=0 (falls back to per-token).
    let oq8_with_wmma = matches!(dt, DType::Oq8G256)
        && matches!(
            arch,
            "gfx1100"
                | "gfx1101"
                | "gfx1102"
                | "gfx1103"
                | "gfx1150"
                | "gfx1151"
                | "gfx1152"
                | "gfx1200"
                | "gfx1201"
        )
        && std::env::var("HIPFIRE_OQ8_BATCHED_PREFILL").as_deref() != Ok("0");

    // Lloyd-MQ3 (MQ3G256Lloyd) on gfx11: Phase 5 of issue #116 ships the
    // gemm_*_mq3g256_lloyd_wmma family alongside the existing HFQ3 WMMA
    // path; group stride differs (112 B Lloyd vs 104 B HFQ3) so dispatch
    // must route to the Lloyd-specific arms (handled by the LA/FA
    // matchers downstream — see followup-checklist condition 3).
    let lloyd_mq3_with_gfx11_wmma = matches!(dt, DType::MQ3G256Lloyd)
        && matches!(
            arch,
            "gfx1100" | "gfx1101" | "gfx1102" | "gfx1150" | "gfx1151"
        );

    // Lloyd-MQ3 on gfx12 (RDNA4): the gemm_*_mq3g256_lloyd_wmma.gfx12.hip
    // kernels are code-complete but runtime-unvalidated locally — bench
    // host is gfx1100/1151 — so they ship behind an opt-in env gate.
    // With HIPFIRE_LLOYD_GFX12 unset (default), Lloyd-MQ3 on gfx1200/1201
    // falls through to per-token forward_scratch (correct, ~14× slower;
    // matches pre-Phase-B2 behaviour for that arch class). With
    // HIPFIRE_LLOYD_GFX12=1, the WMMA path is exercised — this is the
    // path RDNA4 reviewers should set when running the parity tests /
    // coherence-gate to validate the gfx12 sibling kernels. Once external
    // CI confirms gfx12 parity, the gate can be dropped (or default
    // flipped) in a follow-up commit.
    let lloyd_mq3_with_gfx12_wmma = matches!(dt, DType::MQ3G256Lloyd)
        && matches!(arch, "gfx1200" | "gfx1201")
        && std::env::var("HIPFIRE_LLOYD_GFX12").ok().as_deref() == Some("1");

    // Lloyd-MQ4 (MQ4G256Lloyd) is NOT admitted. It was, on gfx11 (and gfx12 by
    // opt-in), citing Lloyd-specific arms in forward_prefill_chunk -- but its
    // kernels exist only in the per-token decode layers; the batched prefill has
    // no MQ4-Lloyd arm, so an admitted layer fell into the HFQ4G256 kernels and
    // read 160-byte Lloyd groups as 136-byte HFQ4 ones. Declined, it takes the
    // per-token path, whose Lloyd arms are real. Admit it again together with a
    // batched arm (the all-together rule, docs/plans/mq-lloyd-batched-prefill-followup.md).

    let batchable = mq3_uniform_with_wmma
        || mq3_uniform_with_gfx10_scalar
        || lloyd_mq3_with_gfx11_wmma
        || lloyd_mq3_with_gfx12_wmma
        || fp4_with_wmma
        || oq4_with_wmma
        || oq8_with_wmma;
    // Instrumentation only. The `always_ok` and compact arms above returned
    // already, so reaching here with a false means NO batched arm exists for
    // this (dtype, arch) pair — the exact shape of defect that hid four ~2x
    // wins: a ladder that stopped at the MQ/HFQ families.
    if !batchable {
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 is_batchable_la NO dtype/arch arm -> per-token layer path",
            &format!("{dt:?} arch={arch} allow_compact={allow_compact}"),
        );
    }
    batchable
}

pub(crate) fn trace_finite_if_enabled(gpu: &Gpu, label: &str, tensor: &GpuTensor) -> HipResult<()> {
    if std::env::var_os("HIPFIRE_QWEN35_FINITE_TRACE").is_none() {
        return Ok(());
    }
    let vals = gpu.download_f32(tensor)?;
    let mut n_nan = 0usize;
    let mut n_inf = 0usize;
    let mut n_finite = 0usize;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &vals {
        if v.is_nan() {
            n_nan += 1;
        } else if v.is_infinite() {
            n_inf += 1;
        } else {
            n_finite += 1;
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    eprintln!(
        "[qwen35 finite] {label}: finite={n_finite}/{} nan={n_nan} inf={n_inf} range=[{min_v:.6e}, {max_v:.6e}]",
        vals.len(),
    );
    Ok(())
}

fn trace_stage_if_enabled(label: &str) {
    if std::env::var_os("HIPFIRE_QWEN35_STAGE_TRACE").is_some() {
        eprintln!("[qwen35 stage] {label}");
    }
}

fn trace_stage_sync_if_enabled(gpu: &Gpu, label: &str) -> HipResult<()> {
    if std::env::var_os("HIPFIRE_QWEN35_STAGE_SYNC").is_some() {
        eprintln!("[qwen35 stage-sync] {label}");
        gpu.hip.device_synchronize()?;
    } else {
        trace_stage_if_enabled(label);
    }
    Ok(())
}

fn dflash_serial_qkvza_self_compare_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HIPFIRE_DFLASH_SERIAL_QKVZA_SELF_COMPARE").is_some())
}

fn dflash_serial_tape_x_in_compare_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("HIPFIRE_DFLASH_SERIAL_TAPE_X_IN_COMPARE").is_some())
}

fn log_dflash_serial_qkvza_self_diff(
    family: &str,
    layer_idx: usize,
    pos: usize,
    probe: &[f32],
    serial: &[f32],
) {
    let len = probe.len().min(serial.len());
    let first_mismatch = probe
        .iter()
        .zip(serial.iter())
        .take(len)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    let Some(first) = first_mismatch else {
        eprintln!(
            "[dflash-serial-qkvza-self-compare] layer={layer_idx} pos={pos} family={family} match len={len}"
        );
        return;
    };

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut bit_diff = 0usize;
    for (a, b) in probe.iter().zip(serial.iter()).take(len) {
        if a.to_bits() != b.to_bits() {
            bit_diff += 1;
        }
        let abs = (*a - *b).abs();
        max_abs = max_abs.max(abs);
        sum_abs += abs as f64;
    }
    let mean_abs = if len == 0 { 0.0 } else { sum_abs / len as f64 };
    eprintln!(
        "[dflash-serial-qkvza-self-compare] layer={layer_idx} pos={pos} family={family} mismatch len={len} bit_diff={bit_diff} first={first} probe_f32={:.9e} serial_f32={:.9e} max_abs={:.9e} mean_abs={:.9e}",
        probe[first],
        serial[first],
        max_abs,
        mean_abs,
    );
}

fn log_dflash_serial_tape_x_in_diff(
    layer_idx: usize,
    pos: usize,
    tape_row: usize,
    source: &[f32],
    captured: &[f32],
) {
    let len = source.len().min(captured.len());
    let first_mismatch = source
        .iter()
        .zip(captured.iter())
        .take(len)
        .position(|(a, b)| a.to_bits() != b.to_bits());
    let Some(first) = first_mismatch else {
        eprintln!(
            "[dflash-serial-tape-x-in-compare] layer={layer_idx} pos={pos} tape_row={tape_row} match len={len}"
        );
        return;
    };

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut bit_diff = 0usize;
    for (a, b) in source.iter().zip(captured.iter()).take(len) {
        if a.to_bits() != b.to_bits() {
            bit_diff += 1;
        }
        let abs = (*a - *b).abs();
        max_abs = max_abs.max(abs);
        sum_abs += abs as f64;
    }
    let mean_abs = if len == 0 { 0.0 } else { sum_abs / len as f64 };
    eprintln!(
        "[dflash-serial-tape-x-in-compare] layer={layer_idx} pos={pos} tape_row={tape_row} mismatch len={len} bit_diff={bit_diff} first={first} source_f32={:.9e} captured_f32={:.9e} max_abs={:.9e} mean_abs={:.9e}",
        source[first],
        captured[first],
        max_abs,
        mean_abs,
    );
}

/// Process one chunk of up to `pbs.max_batch` tokens through the batched
/// prefill path. All LA layers go through batched kernels; all FA layers
/// go through a per-token gather/scatter loop with the inline FA body.
///
/// `hidden_rb`: if `Some`, post-layer residual hidden states for configured
/// extract layers get written into the ring buffer at its current head. The
/// caller (forward_prefill_batch) advances the head by N after this chunk
/// completes so writes from the next chunk don't overwrite.
///
/// `per_token_hidden_out`: if `Some((dst, offset_rows))`, writes post-output
/// RMSNorm hidden for each of the N tokens into `dst[offset_rows..offset_rows+N]`
/// in row-major order. Required for DFlash verify to compute per-position
/// logits via B sequential `weight_gemv` calls on the caller side.
///
/// `gdn_tape` + `tape_offset`: if `Some`, captures the post-processed
/// `(q, k, v, α, β)` tensors per DN layer at rows
/// `[tape_offset .. tape_offset+N]` right before the batched GDN kernel
/// runs. Used by the DFlash rollback path.
/// Does the MoE FFN admit the batched prefill fast path?
///
/// Router + shared_expert_gate may be Q8_0 (the engine's default — these
/// small tensors are never quantized to MQ4 to preserve routing
/// accuracy). They get a separate `gemm_q8_0_batched_chunked` dispatch
/// against the *un-rotated* `x_norm_batch` inside
/// `prefill_moe_ffn_body_batched`. Other MoE weights are admitted only when
/// their concrete dtype has matching shared-expert and routed-expert dispatch
/// branches below.
///
/// Pre-fix this required ALL weights to be MQ4G256, which made every
/// A3B model fall back to per-token prefill because router is universally
/// Q8_0. Widening to accept Q8 router + Q8 shared_expert_gate unlocks
/// uniform-MQ4 A3B variants (Qwen3.5-A3B, qwen3.6-35b-a3b-uniform-mq4.hfq).
/// Mixed-precision Qwen3.6-A3B uses the MQ6 branches when its MoE weights are
/// quantized to MQ6G256.
/// MoE FFN admit predicate for the batched prefill body
/// `prefill_moe_ffn_body_batched`. Per-projection MQ4 OR MQ6 admit:
///
/// - router, shared_expert_gate: MQ4 or Q8 (small scalars; dispatched
///   inline below).
/// - shared_expert.gate AND .up: same dtype; the fused gate+up kernel
///   handles one storage layout per call.
/// - shared_expert.down: independently dispatchable; it may differ from
///   shared gate/up as long as its dtype is supported.
/// - experts.gate_up: uniform across all experts in this layer.
/// - experts.down: same dtype as experts.gate_up and uniform across experts.
///
/// AWQ A3B dtype dump 2026-05-19 confirms experts are uniform per
/// projection per layer. The 4 grouped/fused dispatch sites in
/// `prefill_moe_ffn_body_batched` branch on the actual dtype, so a
/// layer admitted here is dispatchable end-to-end.
///
fn paro_batched_admit_enabled_from_env(value: Option<&str>) -> bool {
    // Default OFF (opt-in via HIPFIRE_PARO_BATCHED=1). The PARO batched prefill
    // path (ParoQ4G128 wqkv/wz/wo → gemm_hfq4g128 + per-weight Givens) was
    // only validated for finite logits, not coherence. Per-token fallback
    // (forward_scratch) is correct and avoids the echo bug. Set =1 to re-enable
    // for eval/benchmarking, understanding that output may differ from decode.
    value == Some("1")
}

fn paro_moe_i8_enabled_for_arch_from_env(arch: &str, value: Option<&str>) -> bool {
    arch.starts_with("gfx1151") && value != Some("0")
}

fn paro_moe_i8_k8_enabled_from_env(i8_enabled: bool, value: Option<&str>) -> bool {
    i8_enabled && value != Some("0")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoutedExpertDtypeProfile {
    /// Every expert has the same paired gate-up/down dtype.
    Uniform(DType),
    /// A calibrated low-bit layer with undercovered experts preserved in the
    /// source full-precision compute dtype.  Each expert must use the same
    /// dtype for gate-up and down; only the expert identity varies.
    QuantWithFullPrecisionFallback {
        quant: DType,
        full: DType,
    },
    Invalid,
}

impl RoutedExpertDtypeProfile {
    fn is_mixed(self) -> bool {
        matches!(self, Self::QuantWithFullPrecisionFallback { .. })
    }
}

fn mixed_routed_quant_dtype_supported(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::MQ4G256 | DType::MQ6G256 | DType::MQ3G256 | DType::MQ2G256Lloyd | DType::Oq4G256
    )
}

fn classify_routed_expert_dtypes(gate_up: &[DType], down: &[DType]) -> RoutedExpertDtypeProfile {
    if gate_up.is_empty() || gate_up.len() != down.len() {
        return RoutedExpertDtypeProfile::Invalid;
    }
    if gate_up
        .iter()
        .zip(down)
        .any(|(gate_up, down)| gate_up != down)
    {
        return RoutedExpertDtypeProfile::Invalid;
    }

    let first = gate_up[0];
    let mut second = None;
    for &dtype in &gate_up[1..] {
        if dtype == first {
            continue;
        }
        if second.is_some_and(|other| other != dtype) {
            return RoutedExpertDtypeProfile::Invalid;
        }
        second = Some(dtype);
    }
    let Some(second) = second else {
        return RoutedExpertDtypeProfile::Uniform(first);
    };

    let (quant, full) = if mixed_routed_quant_dtype_supported(first)
        && matches!(second, DType::F16 | DType::BF16)
    {
        (first, second)
    } else if mixed_routed_quant_dtype_supported(second)
        && matches!(first, DType::F16 | DType::BF16)
    {
        (second, first)
    } else {
        return RoutedExpertDtypeProfile::Invalid;
    };
    RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback { quant, full }
}

#[derive(Debug, Clone, Copy)]
struct MoePrefillDtypes {
    router: DType,
    shared_expert_scalar_gate: DType,
    shared_expert_gate: DType,
    shared_expert_up: DType,
    shared_expert_down: DType,
    expert_gate_up: DType,
    expert_down: DType,
    expert_gate_up_uniform: bool,
    expert_down_uniform: bool,
    /// Every routed expert is `OqCompactG256` or `Oq8G256`, and at least one is
    /// compact -- so the layer must go through the compact GEMVs, which take a
    /// per-expert stride table and serve both layouts in one launch.
    ///
    /// Not the same as uniformity, and that is the point: mixed-precision
    /// promotion puts both dtypes in one layer (the 122B, 37 of 48 layers), and
    /// before the stride table existed the only way to dispatch such a layer was
    /// to expand the compact experts at load until it was uniform.
    routed_oq_mixed_compact: bool,
    routed_profile: RoutedExpertDtypeProfile,
}

impl MoePrefillDtypes {
    #[cfg(test)]
    fn uniform(dtype: DType) -> Self {
        Self {
            router: dtype,
            shared_expert_scalar_gate: dtype,
            shared_expert_gate: dtype,
            shared_expert_up: dtype,
            shared_expert_down: dtype,
            expert_gate_up: dtype,
            expert_down: dtype,
            expert_gate_up_uniform: true,
            expert_down_uniform: true,
            routed_oq_mixed_compact: dtype == DType::OqCompactG256,
            routed_profile: RoutedExpertDtypeProfile::Uniform(dtype),
        }
    }

    fn from_ffn(ffn: &MoeFfnWeights) -> Option<Self> {
        let (gate_up_dtypes, down_dtypes) =
            if !ffn.expert_gate_up_dtypes.is_empty() || !ffn.expert_down_dtypes.is_empty() {
                if ffn.expert_gate_up_dtypes.len() != ffn.expert_down_dtypes.len() {
                    return None;
                }
                (
                    ffn.expert_gate_up_dtypes.as_slice(),
                    ffn.expert_down_dtypes.as_slice(),
                )
            } else if ffn.experts.is_empty() {
                // Compatibility for older in-memory constructors. New loaders
                // populate the per-expert vectors, including paged layers.
                return Some(Self {
                    router: ffn.router.gpu_dtype,
                    shared_expert_scalar_gate: ffn.shared_expert_gate.gpu_dtype,
                    shared_expert_gate: ffn.shared_expert.gate.gpu_dtype,
                    shared_expert_up: ffn.shared_expert.up.gpu_dtype,
                    shared_expert_down: ffn.shared_expert.down.gpu_dtype,
                    expert_gate_up: ffn.expert_gate_up_dtype?,
                    expert_down: ffn.expert_down_dtype?,
                    expert_gate_up_uniform: true,
                    expert_down_uniform: true,
                    routed_oq_mixed_compact: ffn.expert_gate_up_dtype? == DType::OqCompactG256,
                    routed_profile: RoutedExpertDtypeProfile::Uniform(ffn.expert_gate_up_dtype?),
                });
            } else {
                return None;
            };
        let (&first_gate_up, &first_down) = gate_up_dtypes.first().zip(down_dtypes.first())?;
        let routed_profile = classify_routed_expert_dtypes(gate_up_dtypes, down_dtypes);
        // Mixed execution uses the low-bit dtype as its representative so the
        // existing rotation/admission helpers describe the quantized basis,
        // independent of whether expert zero happens to be a raw fallback.
        let servable_by_stride_table =
            |&d: &DType| matches!(d, DType::OqCompactG256 | DType::Oq8G256);
        let oq_mixed_compact = gate_up_dtypes.iter().all(servable_by_stride_table)
            && down_dtypes.iter().all(servable_by_stride_table)
            && gate_up_dtypes
                .iter()
                .chain(down_dtypes.iter())
                .any(|&d| d == DType::OqCompactG256);
        let (expert_gate_up, expert_down) = match routed_profile {
            RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback { quant, .. } => {
                (quant, quant)
            }
            // A layer mixing compact and promoted experts reports COMPACT as its
            // representative, because that is the kernel family able to serve it
            // -- the compact GEMVs read a per-expert stride table, the Oq8 ones
            // take the layout as a launch-wide constant.
            //
            // Same reasoning as the fallback arm above: the representative names
            // the execution path, not whichever dtype expert zero happens to
            // carry. Getting this wrong is not a slow path, it is a GPU memory
            // fault -- a mixed layer whose expert 0 was Oq8 reported Oq8, and
            // prefill (which matches on this dtype rather than on the dispatch
            // flags) fed compact bytes to a 260-byte-stride read.
            _ if oq_mixed_compact => (DType::OqCompactG256, DType::OqCompactG256),
            _ => (first_gate_up, first_down),
        };
        Some(Self {
            router: ffn.router.gpu_dtype,
            shared_expert_scalar_gate: ffn.shared_expert_gate.gpu_dtype,
            shared_expert_gate: ffn.shared_expert.gate.gpu_dtype,
            shared_expert_up: ffn.shared_expert.up.gpu_dtype,
            shared_expert_down: ffn.shared_expert.down.gpu_dtype,
            expert_gate_up,
            expert_down,
            expert_gate_up_uniform: gate_up_dtypes.iter().all(|&dtype| dtype == first_gate_up),
            expert_down_uniform: down_dtypes.iter().all(|&dtype| dtype == first_down),
            routed_oq_mixed_compact: oq_mixed_compact,
            routed_profile,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoeDecodeIndexedRoutedPath {
    None,
    Mq4,
    Mq6,
    Mq2Lloyd,
    ParoQ4G128,
    Oq4,
    Oq8,
    /// Routed experts kept at ~4.25 bits/weight resident, read by the
    /// `gemv_oq_compact_moe_*` GEMVs. Distinct from `Oq8` because that path is
    /// the SAME weights unpacked to one int8 each at load -- 1.80x more bytes,
    /// compounding with the driver's 2 MiB GTT rounding into 3.5x.
    OqCompact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MoeDecodeDispatchFlags {
    gate_side_mq4: bool,
    shared_gate_up_mq4: bool,
    routed_mq4: bool,
    routed_mq6: bool,
    routed_mq2_lloyd: bool,
    routed_paro: bool,
    routed_gate_up_mq4: bool,
    routed_gate_up_mq6: bool,
    routed_gate_up_mq2_lloyd: bool,
    routed_gate_up_paro: bool,
    routed_dtype_indexable_mq4: bool,
    routed_dtype_indexable_mq6: bool,
    routed_dtype_indexable_mq2_lloyd: bool,
    routed_dtype_indexable_paro: bool,
    routed_dtype_indexable_oq4: bool,
    routed_dtype_indexable_oq8: bool,
    routed_dtype_indexable_oq_compact: bool,
    routed_path: MoeDecodeIndexedRoutedPath,
    use_gpu_topk: bool,
    needs_x_rot_local: bool,
}

fn moe_decode_dispatch_flags_for_dtypes(
    dtypes: &MoePrefillDtypes,
    k_top: usize,
    paro_shared_present: bool,
    hidden: usize,
    mi: usize,
) -> MoeDecodeDispatchFlags {
    let oq_indexed_decode = qwen35_moe_oq_indexed_decode_active(hidden, mi, k_top);
    let gate_side_mq4 = dtypes.router == DType::MQ4G256
        && dtypes.shared_expert_scalar_gate == DType::MQ4G256
        && dtypes.shared_expert_gate == DType::MQ4G256
        && dtypes.shared_expert_up == DType::MQ4G256
        && dtypes.expert_gate_up == DType::MQ4G256
        && dtypes.expert_gate_up_uniform;
    let shared_gate_up_mq4 =
        dtypes.shared_expert_gate == DType::MQ4G256 && dtypes.shared_expert_up == DType::MQ4G256;
    let routed_mq4 = dtypes.expert_down == DType::MQ4G256 && dtypes.expert_down_uniform;
    let routed_gate_up_mq4 =
        dtypes.expert_gate_up == DType::MQ4G256 && dtypes.expert_gate_up_uniform;
    let routed_mq6 = dtypes.expert_down == DType::MQ6G256 && dtypes.expert_down_uniform;
    let routed_gate_up_mq6 =
        dtypes.expert_gate_up == DType::MQ6G256 && dtypes.expert_gate_up_uniform;
    let routed_mq2_lloyd = dtypes.expert_down == DType::MQ2G256Lloyd && dtypes.expert_down_uniform;
    let routed_gate_up_mq2_lloyd =
        dtypes.expert_gate_up == DType::MQ2G256Lloyd && dtypes.expert_gate_up_uniform;
    let routed_paro = dtypes.expert_down == DType::ParoQ4G128
        && dtypes.expert_down_uniform
        && paro_shared_present;
    let routed_gate_up_paro = dtypes.expert_gate_up == DType::ParoQ4G128
        && dtypes.expert_gate_up_uniform
        && paro_shared_present;
    // Opus-quant routed experts feed the indexed gemv_oq{4,8}g256_moe_* kernels
    // (same shape as the MQ path). gate_up and down must share the OQ dtype within
    // a layer, like the MQ arms — the quantizer emits them uniform.
    let routed_oq4 = dtypes.expert_down == DType::Oq4G256 && dtypes.expert_down_uniform;
    let routed_gate_up_oq4 =
        dtypes.expert_gate_up == DType::Oq4G256 && dtypes.expert_gate_up_uniform;
    let routed_oq8 = dtypes.expert_down == DType::Oq8G256 && dtypes.expert_down_uniform;
    let routed_gate_up_oq8 =
        dtypes.expert_gate_up == DType::Oq8G256 && dtypes.expert_gate_up_uniform;
    // Compact-resident routed experts. Deliberately NOT a uniformity test like
    // the OQ4/OQ8 arms above: the compact GEMVs take a per-expert stride table,
    // so one launch serves a layer that mixes compact and Oq8 experts. That is
    // the common case in a promoted artifact, not an edge case.
    let routed_oq_compact = dtypes.routed_oq_mixed_compact;
    let routed_gate_up_oq_compact = dtypes.routed_oq_mixed_compact;
    let routed_dtype_indexable_mq4 = routed_mq4 && routed_gate_up_mq4;
    let routed_dtype_indexable_mq6 = routed_mq6 && routed_gate_up_mq6;
    let routed_dtype_indexable_mq2_lloyd = routed_mq2_lloyd && routed_gate_up_mq2_lloyd;
    let routed_dtype_indexable_paro = routed_paro && routed_gate_up_paro;
    let routed_dtype_indexable_oq4 = oq_indexed_decode && routed_oq4 && routed_gate_up_oq4;
    let routed_dtype_indexable_oq8 = oq_indexed_decode && routed_oq8 && routed_gate_up_oq8;
    let routed_dtype_indexable_oq_compact =
        oq_indexed_decode && routed_oq_compact && routed_gate_up_oq_compact;
    let routed_path = if routed_dtype_indexable_mq4 {
        MoeDecodeIndexedRoutedPath::Mq4
    } else if routed_dtype_indexable_mq6 {
        MoeDecodeIndexedRoutedPath::Mq6
    } else if routed_dtype_indexable_mq2_lloyd {
        MoeDecodeIndexedRoutedPath::Mq2Lloyd
    } else if routed_dtype_indexable_paro {
        MoeDecodeIndexedRoutedPath::ParoQ4G128
    } else if routed_dtype_indexable_oq4 {
        MoeDecodeIndexedRoutedPath::Oq4
    } else if routed_dtype_indexable_oq8 {
        MoeDecodeIndexedRoutedPath::Oq8
    } else if routed_dtype_indexable_oq_compact {
        MoeDecodeIndexedRoutedPath::OqCompact
    } else {
        // Instrumentation only. No indexed routed arm => the layer decodes its
        // experts one at a time instead of through a single indexed GEMV.
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 moe decode NO indexed routed path -> per-expert MoE decode",
            &format!(
                "gate_up={:?} down={:?} gu_uniform={} down_uniform={} oq_indexed={oq_indexed_decode} k_top={k_top}",
                dtypes.expert_gate_up,
                dtypes.expert_down,
                dtypes.expert_gate_up_uniform,
                dtypes.expert_down_uniform,
            ),
        );
        MoeDecodeIndexedRoutedPath::None
    };
    let routed_dtype_indexable = routed_path != MoeDecodeIndexedRoutedPath::None;
    let use_gpu_topk = k_top == INDEXED_MOE_K_TOP && routed_dtype_indexable;
    let needs_x_rot_local = gate_side_mq4
        || routed_gate_up_mq4
        || routed_gate_up_mq6
        || routed_gate_up_mq2_lloyd
        || routed_gate_up_paro
        || routed_dtype_indexable_oq4
        || routed_dtype_indexable_oq8
        || routed_dtype_indexable_oq_compact
        || dtypes.routed_profile.is_mixed();
    MoeDecodeDispatchFlags {
        gate_side_mq4,
        shared_gate_up_mq4,
        routed_mq4,
        routed_mq6,
        routed_mq2_lloyd,
        routed_paro,
        routed_gate_up_mq4,
        routed_gate_up_mq6,
        routed_gate_up_mq2_lloyd,
        routed_gate_up_paro,
        routed_dtype_indexable_mq4,
        routed_dtype_indexable_mq6,
        routed_dtype_indexable_mq2_lloyd,
        routed_dtype_indexable_paro,
        routed_dtype_indexable_oq4,
        routed_dtype_indexable_oq8,
        routed_dtype_indexable_oq_compact,
        routed_path,
        use_gpu_topk,
        needs_x_rot_local,
    }
}

/// K_TOP the indexed MoE kernels are built for. Every `*_k8_indexed*` kernel
/// hard-codes an 8-deep top-k (the dispatchers launch `grid.y = 8`), so a model
/// routing a different top-k cannot use them.
///
/// This constant exists because the value was previously written out twice, in
/// two crates' worth of apart decisions that had to agree and did not: the
/// dispatcher gated the indexed kernels on `k_top == 8`, while the loader
/// repacked experts into those kernels' block layout on the env flag ALONE. A
/// top-2 model therefore got kernel-layout weights that no kernel ever read,
/// and the non-indexed fallback decoded them as canonical blocks — silent
/// garbage. Both sites now read this.
/// Re-bound from `hipfire_dispatch`, NOT redeclared: this comment's own point is
/// that the value existed in two places that had to agree and did not. It now has
/// one definition, next to the admission predicate that enforces it.
pub(crate) const INDEXED_MOE_K_TOP: usize = hipfire_dispatch::families::moe::INDEXED_MOE_K_TOP;

/// Admits KVarN KV to the fused grouped-MoE session batch, which used to
/// hard-require Q8.
///
/// **Default ON since 2026-08-11**; `HIPFIRE_QWEN35_KVARN_FUSED_BATCH=0` (or
/// `off`) is the kill switch. Opt-out rather than opt-in mirrors
/// `HIPFIRE_FORWARD_LOWERED`.
///
/// This is what makes batched MoE decode reachable at all. Q8 is on
/// `DEPRECATED_KV_MODES`, so while this defaulted off there was no supported KV
/// mode that could fuse: below 4 sessions the auto path is serial by policy, and
/// at 4+ it errored. Batching was effectively dead for every default deployment.
///
/// It defaulted off through bring-up because the failure mode is a corrupted K
/// window — plausible output, no error. Flipped only after the checks that could
/// have caught that all came back clean on `Qwen3.6-35B-A3B--oq4`:
///
/// - the routed window kernel is exact and touches nothing else, including under
///   segmented writes (`parity_kvarn_window_routed`);
/// - the block-flush path is actually exercised — 163-token generations cross the
///   128-token boundary, so gather+quantize runs rather than being skipped;
/// - fused-vs-serial divergence lands at byte-identical positions under KVarN and
///   under Q8 (580 / 17 / 31 chars on 3 of 4 prompts), so the difference belongs
///   to the shared fused machinery, not to this K format;
/// - sessions are independent: a probe's output is byte-identical whether batched
///   with one set of companions or a completely different set. No state leaks
///   across rows.
///
/// What is still NOT established is absolute numerical correctness, because no
/// logit-level oracle exists in this tree (`HIPFIRE_FORWARD_ORACLE` is advertised
/// in `superop.rs` and implemented nowhere). The claim this default rests on is
/// equivalence to the shipped Q8 path, not perfection.
///
/// **The kill switch does not restore working batching — it restores the pre-port
/// FAILURE.** Verified: with `=0` and KVarN KV (the default mode), batch >= 4
/// requests die with "must use Q8 KV state for the MQ4 control path" instead of
/// degrading to `SerialReference` the way batch 1-3 does. That is the
/// refuse-at-execution-instead-of-selection defect filed in BUGS.md, and it is
/// what makes this switch sharp: setting it to 0 without also moving off KVarN
/// turns working batching into failing requests. Fixing that fallback is what
/// would make this a safe escape hatch.
pub fn qwen35_kvarn_fused_batch_enabled() -> bool {
    !matches!(
        std::env::var("HIPFIRE_QWEN35_KVARN_FUSED_BATCH")
            .ok()
            .as_deref(),
        Some("0") | Some("off") | Some("false") | Some("no")
    )
}

pub(crate) fn qwen35_moe_oq_indexed_decode_active(hidden: usize, mi: usize, k_top: usize) -> bool {
    // Indexed routed-OQ decode: ON by default, HIPFIRE_QWEN35_MOE_OQ_INDEXED=0
    // opts out, AND the shape must admit the G256 FWHT rotates on both sides.
    // One shared predicate — this must agree with the loader's MoE-block repack
    // or the dispatch runs against un-repacked weights.
    // `pub(crate)` because loading.rs calls it for the MoE-block repack. The
    // k_top half lives INSIDE the shared predicate rather than being ANDed by
    // each caller — same reasoning this branch gave for consolidating it, taken
    // one step further so a caller cannot omit it.
    hipfire_dispatch::families::moe::oq_indexed_decode_active(hidden, mi, k_top)
}

fn moe_prefill_topk_shape_supported(k_top: usize, num_experts: usize) -> bool {
    matches!(k_top, 8 | 10) && num_experts <= 1024
}

fn moe_prefill_side_gate_dtype_supported(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::MQ4G256 | DType::Q8_0 | DType::F32 | DType::F16 | DType::BF16
    )
}

fn moe_prefill_full_precision_shared_dtype_supported(dtype: DType, arch: &str) -> bool {
    matches!(dtype, DType::F16 | DType::BF16) && arch.starts_with("gfx")
}

fn moe_prefill_full_precision_routed_dtype_supported(dtype: DType, arch: &str) -> bool {
    matches!(dtype, DType::F16 | DType::BF16) && arch.starts_with("gfx")
}

fn moe_ffn_batched_admissible_for_dtypes(
    dtypes: &MoePrefillDtypes,
    admit_paro: bool,
    arch: &str,
) -> bool {
    // Instrumentation only: a false here sends the whole MoE FFN down the
    // per-token path, and the conjunction below cannot say which term declined.
    fn decline(site: &str, detail: String) -> bool {
        hipfire_rdna::kernel_trace::record_fallback(site, &detail);
        false
    }
    let router_ok = moe_prefill_side_gate_dtype_supported(dtypes.router);
    let shared_gate_ok = moe_prefill_side_gate_dtype_supported(dtypes.shared_expert_scalar_gate);
    // Unit-level callers historically construct a uniform profile and then
    // replace both representative dtypes. Derive the uniform profile from the
    // authoritative fields; non-uniform profiles come only from the loader's
    // full per-expert classification.
    let routed_profile = if dtypes.expert_gate_up_uniform && dtypes.expert_down_uniform {
        if dtypes.expert_gate_up == dtypes.expert_down {
            RoutedExpertDtypeProfile::Uniform(dtypes.expert_gate_up)
        } else {
            RoutedExpertDtypeProfile::Invalid
        }
    } else {
        dtypes.routed_profile
    };
    if !(router_ok && shared_gate_ok) || routed_profile == RoutedExpertDtypeProfile::Invalid {
        return decline(
            "qwen35 moe_ffn_batched DECLINED (router/shared-gate dtype or routed profile) -> per-token MoE FFN",
            format!(
                "router={:?} shared_scalar_gate={:?} profile={routed_profile:?} arch={arch}",
                dtypes.router, dtypes.shared_expert_scalar_gate
            ),
        );
    }
    // ⚠️ Uniform Oq4G256 is DECLINED by default, and the default is the
    // slow-but-verified per-token route — matching how the OqCompact sibling is
    // gated in `moe_grouped_gemm_supported_for_dtype`.
    //
    // The batched indexed path (path 1) runs and is deterministic, but its output
    // DIFFERS from the per-token reference (96-token greedy: divergence after 255
    // chars, run-to-run identical, so accumulation order rather than instability).
    // That is unverified, not known-good.
    //
    // CORRECTED 2026-08-27: an earlier version of this comment said
    // "tiny-prefill-gate SKIPS qwen3_5_moe, so batched MoE prefill has NO parity
    // coverage". Wrong twice over. That SKIP is DELIBERATE regression cover for the
    // admission guard — the preset is top-2-of-8 while
    // `moe_prefill_topk_shape_supported` wants k_top in {8,10} — and
    // `qwen3_5_moe_indexed` DOES cover batched MoE prefill, and passes.
    //
    // The real gap is narrower: every gate cell is `--format fp16`, so none
    // exercises `Oq4G256` routed experts. An oq4 cell cannot simply be added —
    // `is_batchable_la` rejects the Opus dtypes for the ATTENTION projections, so
    // an all-Opus fixture declines batching before MoE is reached (measured: oq4,
    // oq4.25 and oq8 all report "batched prefill did not execute"). Real coverage
    // needs a fixture with a BATCHABLE attention dtype and Oq4G256 experts, the
    // shape mixed-precision artifacts actually have.
    // See docs/todo/2026-08-27-oq4-moe-prefill-coverage.md.
    //
    // The Oq8 precedent is still the reason this matters: that grouped kernel
    // "ran 1.8x faster and emitted garbage".
    //
    // HIPFIRE_MOE_OQ4_UNIFORM_PATH1=1 opts into the speed. Drop the gate once
    // tiny-prefill-gate covers batched MoE prefill and it passes.
    if matches!(
        routed_profile,
        RoutedExpertDtypeProfile::Uniform(DType::Oq4G256)
    ) && std::env::var("HIPFIRE_MOE_OQ4_UNIFORM_PATH1").as_deref() != Ok("1")
    {
        return decline(
            "qwen35 moe_ffn_batched DECLINED (uniform Oq4G256: path-1 parity unverified) -> per-token MoE FFN",
            format!("gate_up={:?} arch={arch} (set HIPFIRE_MOE_OQ4_UNIFORM_PATH1=1 to opt in)", dtypes.expert_gate_up),
        );
    }
    let profile_metadata_consistent = match routed_profile {
        RoutedExpertDtypeProfile::Uniform(_) => true,
        RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback { quant, .. } => {
            !dtypes.expert_gate_up_uniform
                && !dtypes.expert_down_uniform
                && dtypes.expert_gate_up == quant
                && dtypes.expert_down == quant
        }
        RoutedExpertDtypeProfile::Invalid => false,
    };
    if !profile_metadata_consistent {
        return decline(
            "qwen35 moe_ffn_batched DECLINED (routed profile metadata inconsistent) -> per-token MoE FFN",
            format!(
                "profile={routed_profile:?} gate_up={:?} down={:?} gu_uniform={} down_uniform={} arch={arch}",
                dtypes.expert_gate_up,
                dtypes.expert_down,
                dtypes.expert_gate_up_uniform,
                dtypes.expert_down_uniform
            ),
        );
    }

    if admit_paro
        && dtypes.shared_expert_gate == DType::ParoQ4G128
        && dtypes.shared_expert_up == DType::ParoQ4G128
        && dtypes.shared_expert_down == DType::ParoQ4G128
        && dtypes.expert_gate_up == DType::ParoQ4G128
        && dtypes.expert_down == DType::ParoQ4G128
    {
        return true;
    }

    let shared_gu_one_dtype = dtypes.shared_expert_up == dtypes.shared_expert_gate;
    if !shared_gu_one_dtype {
        return decline(
            "qwen35 moe_ffn_batched DECLINED (shared gate/up dtypes differ) -> per-token MoE FFN",
            format!(
                "shared_gate={:?} shared_up={:?} arch={arch}",
                dtypes.shared_expert_gate, dtypes.shared_expert_up
            ),
        );
    }

    let shared_gate_up_supported =
        moe_prefill_quant_family_supported_for_arch(dtypes.shared_expert_gate, arch)
            || moe_prefill_full_precision_shared_dtype_supported(dtypes.shared_expert_gate, arch);
    let shared_down_supported =
        moe_prefill_quant_family_supported_for_arch(dtypes.shared_expert_down, arch)
            || moe_prefill_full_precision_shared_dtype_supported(dtypes.shared_expert_down, arch);
    let routed_supported = match routed_profile {
        RoutedExpertDtypeProfile::Uniform(dtype) => {
            moe_prefill_quant_family_supported_for_arch(dtype, arch)
                || moe_prefill_full_precision_routed_dtype_supported(dtype, arch)
        }
        RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback { quant, full } => {
            // First production admission is the target gfx1151 path. Both
            // layouts are dispatched as independent routed buckets while the
            // teacher routing and combine remain one logical microbatch.
            arch == "gfx1151"
                && moe_grouped_gemm_supported_for_dtype(quant, arch)
                && moe_grouped_gemm_supported_for_dtype(full, arch)
        }
        RoutedExpertDtypeProfile::Invalid => false,
    };
    if !shared_gate_up_supported || !shared_down_supported || !routed_supported {
        return decline(
            "qwen35 moe_ffn_batched DECLINED (dtype unsupported on this arch) -> per-token MoE FFN",
            format!(
                "shared_gate_up={:?}/{shared_gate_up_supported} shared_down={:?}/{shared_down_supported} routed={routed_profile:?}/{routed_supported} arch={arch}",
                dtypes.shared_expert_gate, dtypes.shared_expert_down
            ),
        );
    }

    if routed_profile.is_mixed() {
        return moe_grouped_gemm_supported_for_dtype(dtypes.expert_gate_up, arch)
            || decline(
                "qwen35 moe_ffn_batched DECLINED (mixed routed profile has no grouped GEMM) -> per-token MoE FFN",
                format!("{:?} arch={arch}", dtypes.expert_gate_up),
            );
    }

    let shared_matches_routed = dtypes.shared_expert_gate == dtypes.expert_gate_up
        && dtypes.shared_expert_down == dtypes.expert_down;

    shared_matches_routed
        || moe_routed_dispatch_supported_for_dtype(dtypes.expert_gate_up, arch)
        || decline(
            "qwen35 moe_ffn_batched DECLINED (routed dtype not independently dispatchable) -> per-token MoE FFN",
            format!(
                "routed_gate_up={:?} shared_gate={:?} routed_down={:?} shared_down={:?} arch={arch}",
                dtypes.expert_gate_up,
                dtypes.shared_expert_gate,
                dtypes.expert_down,
                dtypes.shared_expert_down
            ),
        )
}

/// Threshold below which batching overhead isn't worth the alloc + per-layer
/// dispatch — single-token prefill must not take the batched path.
const MIN_BATCH: usize = 2;

/// Whether compact-resident Opus may batch a forward that has a GdnTape in play.
///
/// This is consulted from TWO places — `prefill_batch_pbs_eligible` (does the
/// batched path run at all) and `prefill_chunk`'s FA admission (do FullAttn
/// layers batch inside it). They must agree: opening only the first lets the
/// forward take the batched path while every FA layer still runs per-token,
/// which is a full weight sweep per token with no outward sign except a
/// GEMV-dominated histogram.
///
/// The guard existed because the lowered qkvza ladder tested `gdn_tape.is_some()`
/// ABOVE its compact arm and so read compact blocks as HFQ4G256 (fixed in
/// 61c300992). The tape WRITE itself is a dtype-independent memcpy, so with the
/// ladder fixed the capture is valid. `HIPFIRE_COMPACT_GDN_TAPE=0` opts out.
pub fn compact_tape_batching_allowed() -> bool {
    std::env::var("HIPFIRE_COMPACT_GDN_TAPE").as_deref() != Ok("0")
}

/// Whether `forward_prefill_batch_with_pbs` will take the tape-capturing
/// batched (PBS) path for an `n`-token call — equivalently, whether a `GdnTape`
/// handed to that forward will actually be populated. When this is false the
/// forward silently drops to a tape-less per-token loop, so spec-decode callers
/// that later replay the GDN tape MUST gate that cheap replay on this predicate;
/// otherwise they replay a stale/zero tape and corrupt DeltaNet state. This is
/// the single source of truth for the eligibility decision — called by the
/// forward itself and by those callers, so the two can never drift. (The
/// tree-verify forward keeps its own, deliberately simpler, eligibility check.)
///
/// `tape_in_play` is true when a `GdnTape` is being captured or replayed. It
/// exists because compact-resident Opus can batch the FORWARD but does NOT yet
/// populate the tape, and the two uses of this predicate must not disagree: a
/// spec-decode caller that sees `true` replays the tape, so returning `true`
/// for a compact model whose tape was never written replays a zero tape and
/// corrupts DeltaNet state. Measured, on Qwen3.8-27B oq4.25++ with the DFlash2
/// drafter: accept_rate 0.468 -> 0.000 and decode 5.10 -> 1.39 tok/s, with the
/// draft emitting random vocab ids. Compact therefore batches ordinary prefill
/// and declines the moment a tape is involved.
pub fn prefill_batch_pbs_eligible(
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    dn_state: &DeltaNetState,
    n: usize,
    arch: &str,
    moe_router_logits_present: bool,
    tape_in_play: bool,
) -> bool {
    // HIPFIRE_PREFILL_BATCHED=0 forces the per-token fallback — an escape hatch
    // for the LARGE seed prefill (gfx11 24GB OOM + a batched-seed correctness bug
    // that collapses MTP τ→1.0). But the small-B MTP verify (n = K+1, ≤ ~32) is
    // cheap and its BATCHED path is the dominant RDNA3 decode lever. Decouple:
    // let the small-B verify batch even when the flag forces the seed per-token.
    // DEFAULT-ON for RDNA3 dGPU (gfx110x) — the arch origin/master validated
    // (bc5d005d / W3x: byte-identical output vs per-token at 240-tok ctx, +20%
    // mq4). Opt-out HIPFIRE_MTP_VERIFY_DECOUPLE=0. Other archs are opt-in (=1)
    // until validated in-arch. NB master gated on `starts_with("gfx11")`, which
    // wrongly matched gfx1151 (RDNA3.5) despite its prose excluding it; we narrow
    // to `gfx110` (gfx1100/01/02) so gfx1151 stays opt-in. The seed stays
    // per-token for LONG prompts (n>32 → force_fallback under PREFILL_BATCHED=0).
    let decouple_env = std::env::var("HIPFIRE_MTP_VERIFY_DECOUPLE").ok();
    let is_rdna3_dgpu = arch.starts_with("gfx110");
    let verify_decouple = n <= 32
        && decouple_env.as_deref() != Some("0")
        && (is_rdna3_dgpu || decouple_env.as_deref() == Some("1"));
    let force_fallback =
        !verify_decouple && std::env::var("HIPFIRE_PREFILL_BATCHED").ok().as_deref() == Some("0");
    // The grouped/indexed routing kernels take runtime K_TOP. K=8 uses the GPU
    // top-K reducer; K=10 uses the deterministic host merge/upload fallback in
    // prefill_chunk. Keep the explicit admitted set narrow until another K is
    // channel-tested. The scatter workspace supports at most 1024 experts.
    let moe_topk_ok =
        moe_prefill_topk_shape_supported(config.num_experts_per_tok, config.num_experts);
    // Compact-resident Opus batches any forward that EXPORTS NOTHING.
    //
    // `tape_in_play` is the real guard: it is true whenever the caller asked for
    // a GDN tape, a hidden ring-buffer, a per-token hidden dump, or a tree
    // verify — i.e. exactly the forwards whose captures a drafter consumes, and
    // which are known to cost acceptance when they batch (0.482 -> 0.286 on
    // Qwen3.8-27B/DFlash2, via the KV-quantization prefill-path fork).
    //
    // This used to ALSO require `n > 32`, as a proxy for "is this a seed prefill
    // rather than a small-B verify". That proxy was redundant — every
    // drafter-facing verify already sets `tape_in_play` — and it silently
    // blocked the one caller it was never aimed at: the spec-decode ROLLBACK
    // replay, which re-runs the target over `accept_len + 1` accepted tokens and
    // passes None for all four capture slots. With n ~ 3 it failed `n > 32`, so
    // compact fell back to PER-TOKEN and paid accept_len+1 whole weight sweeps
    // per rejection — measured at ~122 ms/cycle, the single largest term in the
    // spec-decode budget (draft 64 + verify 48 + rollback 122).
    //
    // Compact has no GDN-tape writer, so `gdn_tape_opt` is always None for it
    // and the cheap `SpecRollbackReplayKind::GdnTape` replay can never engage
    // (`replay_gdn_tape=0` in every run). Batching the FullPrefill replay is the
    // available lever; a compact tape writer would be the other one.
    // HIPFIRE_COMPACT_GDN_TAPE=1 lets compact batch a tape-capturing forward.
    //
    // `!tape_in_play` was the right guard while the lowered qkvza ladder tested
    // `gdn_tape.is_some()` ABOVE its compact arm: a compact model that asked for
    // a tape was routed into the hard-coded HFQ4G256 "exact" qkvza and read its
    // blocks under the wrong layout. The tape it produced was garbage, so the
    // eligibility gate had to keep compact out of tape-capturing forwards
    // entirely — and that is what blocked DDTree on every oq4.25++ target,
    // since both tree paths require a tape.
    //
    // The tape WRITE was never the problem: it is a dtype-independent memcpy out
    // of x_rot_batch / dn_alpha_batch / dn_beta_batch. With compact routed to its
    // own projection arm the capture is valid, so the gate can open.
    // DEFAULT ON since the ladder fix; HIPFIRE_COMPACT_GDN_TAPE=0 opts out.
    // Measured on Qwen3.8-27B oq4.25++ / DFlash2 over three prompts at 80-96
    // tokens, decode tok/s: 11.67 -> 15.69, 9.41 -> 12.05, 8.87 -> 11.46
    // (+34/28/29%). The win is not in the forward at all — it is the ROLLBACK:
    // with compact locked out of tape capture, every rejection replayed a whole
    // prefill (replay_full_prefill=11, ~79ms of a 219ms cycle). With the tape it
    // is replay_gdn_tape=17 and ~40ms.
    //
    // Acceptance is NOT bit-identical prompt to prompt (tau 2.636 -> 2.478 on
    // one, 2.333 -> 2.417 on another): the batched forward exports measurably
    // different hidden states than per-token and a drafter is sensitive to which
    // it gets, which is the same +-22% effect documented for
    // HIPFIRE_COMPACT_BATCHED_CAPTURE. Throughput wins well past that drift.
    let allow_compact = !tape_in_play || compact_tape_batching_allowed();
    // Why the batched prefill was declined. Without this the only outward sign
    // is a per-token kernel histogram — measured 1279 dispatches/token on
    // Qwen3.6-35B-A3B against the 1B's 128 — and the gate is a conjunction of
    // eight conditions, so the histogram cannot say which one.
    //
    // `all_layers_dense_la` is reported for context only -- it is NO LONGER a
    // condition. It used to be, and it vetoed every MoE model before the
    // per-layer MoE arms could be consulted.
    // Name the FIRST layer that fails the per-layer term, and why. The
    // aggregate below cannot: it is one `all(..)` over a match with five arms,
    // so a false verdict says nothing about which arm or which dtype.
    if hipfire_rdna::kernel_trace::enabled() {
        for (i, lw) in weights.layers.iter().enumerate() {
            let (kind, ok, detail) = match lw {
                LayerWeights::DeltaNet(l) => ("DeltaNet", true, format!("{:?}", l.wqkv.gpu_dtype)),
                LayerWeights::FullAttn(_) => ("FullAttn", true, String::new()),
                LayerWeights::DeltaNetMoe(l) => (
                    "DeltaNetMoe",
                    moe_ffn_batched_admissible(&l.ffn, arch),
                    format!(
                        "wqkv={:?} ffn_admissible={}",
                        l.wqkv.gpu_dtype,
                        moe_ffn_batched_admissible(&l.ffn, arch)
                    ),
                ),
                LayerWeights::FullAttnMoe(l) => (
                    "FullAttnMoe",
                    moe_ffn_batched_admissible(&l.ffn, arch),
                    format!(
                        "wq={:?} ffn_admissible={}",
                        l.wq.gpu_dtype,
                        moe_ffn_batched_admissible(&l.ffn, arch)
                    ),
                ),
            };
            if !ok {
                eprintln!("[kernel-trace] per-layer DECLINE at layer {i} ({kind}): {detail}");
                let ffn = match lw {
                    LayerWeights::DeltaNetMoe(l) => Some(&l.ffn),
                    LayerWeights::FullAttnMoe(l) => Some(&l.ffn),
                    _ => None,
                };
                if let Some(ffn) = ffn {
                    if let Some(d) = MoePrefillDtypes::from_ffn(ffn) {
                        eprintln!(
                            "[kernel-trace]   dtypes router={:?} shared_gate={:?} shared_up={:?} shared_down={:?} expert_gate_up={:?} expert_down={:?} gu_uniform={} down_uniform={}",
                            d.router, d.shared_expert_gate, d.shared_expert_up,
                            d.shared_expert_down, d.expert_gate_up, d.expert_down,
                            d.expert_gate_up_uniform, d.expert_down_uniform
                        );
                    } else {
                        eprintln!("[kernel-trace]   MoePrefillDtypes::from_ffn returned None");
                    }
                }
                break;
            }
        }
        let all_dense_la = weights
            .layers
            .iter()
            .all(|lw| matches!(lw, LayerWeights::DeltaNet(_) | LayerWeights::FullAttn(_)));
        eprintln!(
            "[kernel-trace] pbs_eligible inputs: force_fallback={force_fallback} n={n}              dn_quant={:?} all_layers_dense_la={all_dense_la} moe_topk_ok={moe_topk_ok}              (K={}, E={}) router_logits={moe_router_logits_present} arch={arch}",
            dn_state.quant, config.num_experts_per_tok, config.num_experts
        );
    }
    let verdict = !force_fallback
        && n >= MIN_BATCH
        && matches!(dn_state.quant, StateQuant::FP32 | StateQuant::FP16)
        // NOTE: there used to be an `all(DeltaNet | FullAttn)` term here, which
        // rejected every MoE model outright -- and therefore made the
        // DeltaNetMoe / FullAttnMoe arms of the per-layer `all(..)` below DEAD
        // CODE, permanently. Those arms are complete: they check moe_topk_ok,
        // moe_router_logits_present, the projection dtypes, and
        // moe_ffn_batched_admissible. prefill_chunk.rs has the matching
        // `(LayerWeights::DeltaNetMoe(..), LinearAttention)` and
        // `(LayerWeights::FullAttnMoe(..), FullAttention)` bodies.
        //
        // Measured on Qwen3.6-35B-A3B before removal: every MoE-specific input
        // passed -- moe_topk_ok=true (K=8, E=256), router_logits=true,
        // dn_quant=FP32, n=720 -- and only all_layers_dense_la=false declined it.
        // The per-layer term below is the real gate; this one was a blanket veto
        // sitting in front of it.
        && weights.layers.iter().any(|lw| matches!(
            lw,
            LayerWeights::DeltaNet(_) | LayerWeights::DeltaNetMoe(_),
        ))
        // LA/FA/MoE projection + MoE-FFN weight dtypes must all be batchable;
        // A3B engine policy quantizes attention as Q8 (admitted alongside MQ4).
        && weights.layers.iter().all(|lw| match lw {
            LayerWeights::DeltaNet(l) =>
                is_batchable_la(l.wqkv.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wz.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_beta.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_alpha.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wo.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_gate.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_up.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_down.gpu_dtype, arch, allow_compact),
            LayerWeights::FullAttn(_) => true,
            LayerWeights::DeltaNetMoe(l) =>
                moe_topk_ok
                    && moe_router_logits_present
                    && is_batchable_la(l.wqkv.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wz.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_beta.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.w_alpha.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wo.gpu_dtype, arch, allow_compact)
                    && moe_ffn_batched_admissible(&l.ffn, arch),
            LayerWeights::FullAttnMoe(l) =>
                moe_topk_ok
                    && moe_router_logits_present
                    && is_batchable_la(l.wq.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wk.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wv.gpu_dtype, arch, allow_compact)
                    && is_batchable_la(l.wo.gpu_dtype, arch, allow_compact)
                    && moe_ffn_batched_admissible(&l.ffn, arch),
        });
    // Per-TERM verdict. The aggregate `verdict` is a conjunction of eight
    // conditions and a false says nothing about which one — that ambiguity cost
    // real time this session (the tree-verify assert blames "kv quant + FA
    // weight dtypes" when the declining term is actually `gdn_tape.is_some()`
    // via `allow_compact`). Name every term.
    if hipfire_rdna::kernel_trace::enabled() {
        let dn_ok = matches!(dn_state.quant, StateQuant::FP32 | StateQuant::FP16);
        let any_dn = weights
            .layers
            .iter()
            .any(|lw| matches!(lw, LayerWeights::DeltaNet(_) | LayerWeights::DeltaNetMoe(_)));
        let per_layer = weights.layers.iter().all(|lw| match lw {
            LayerWeights::DeltaNet(l) => is_batchable_la(l.wqkv.gpu_dtype, arch, allow_compact),
            LayerWeights::FullAttn(_) => true,
            LayerWeights::DeltaNetMoe(l) => is_batchable_la(l.wqkv.gpu_dtype, arch, allow_compact),
            LayerWeights::FullAttnMoe(l) => is_batchable_la(l.wq.gpu_dtype, arch, allow_compact),
        });
        eprintln!(
            "[pbs-gate] verdict={verdict} | !force_fallback={} n>=MIN_BATCH={} dn_quant_ok={dn_ok} \
             any_deltanet={any_dn} moe_topk_ok={moe_topk_ok} \
             router_logits={moe_router_logits_present} per_layer_dtypes~={per_layer} \
             || tape_in_play={tape_in_play} allow_compact={allow_compact} n={n} arch={arch}",
            !force_fallback,
            n >= MIN_BATCH,
        );
        if !verdict {
            eprintln!(
                "[pbs-gate] DECLINED -> the forward will drop to the PER-TOKEN loop \
                 (one full weight sweep per token, and any passed GdnTape stays stale)"
            );
        }
    }
    // Report the DECISION plus the first condition that would explain a false,
    // so a "per-token" line never needs a kernel trace to interpret.
    feature_report::note(
        "prefill",
        if verdict {
            format!("batched (n={n}, dn_quant={:?})", dn_state.quant)
        } else if force_fallback {
            "per-token (caller forced fallback)".to_string()
        } else if n < MIN_BATCH {
            format!("per-token (n={n} < MIN_BATCH={MIN_BATCH})")
        } else if !matches!(dn_state.quant, StateQuant::FP32 | StateQuant::FP16) {
            format!(
                "per-token (dn_state.quant={:?}, needs FP32|FP16)",
                dn_state.quant
            )
        } else {
            "per-token (a per-layer dtype/MoE condition declined — HIPFIRE_KERNEL_TRACE=1 names the layer)".to_string()
        },
    );
    // Instrumentation only. A false here is one full weight sweep PER TOKEN for
    // the whole prefill; the eprintln above only fires with the trace on, this
    // lands in the fallback histogram.
    if !verdict {
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 prefill_batch_pbs_eligible DECLINED -> per-token prefill loop",
            &format!(
                "n={n} arch={arch} force_fallback={force_fallback} tape_in_play={tape_in_play} \
                 allow_compact={allow_compact} moe_topk_ok={moe_topk_ok} \
                 router_logits={moe_router_logits_present} dn_quant={:?}",
                dn_state.quant
            ),
        );
    }
    verdict
}

fn moe_ffn_batched_admissible(ffn: &MoeFfnWeights, arch: &str) -> bool {
    let Some(dtypes) = MoePrefillDtypes::from_ffn(ffn) else {
        // Instrumentation only.
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 moe_ffn_batched DECLINED (MoePrefillDtypes::from_ffn = None) -> per-token MoE FFN",
            &format!(
                "n_experts={} gate_up_dtypes={} down_dtypes={} arch={arch}",
                ffn.experts.len(),
                ffn.expert_gate_up_dtypes.len(),
                ffn.expert_down_dtypes.len()
            ),
        );
        return false;
    };

    // PARO admit is default-on. Set HIPFIRE_PARO_BATCHED=0 to force the old
    // fallback path while bisecting or debugging.
    // for shisa-Qwen3.6-A3B-PARO and similar ParoQuant checkpoints where the
    // routed-expert + shared-expert weights are ParoQ4G128 (HFQ4G128 +
    // per-weight Givens rotation metadata). The downstream dispatch arms for
    // ParoQ4G128 are implemented on this branch. See roadmap at
    // .claude/plans/magical-marinating-hippo.md.
    static PARO_ADMIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let admit_paro = *PARO_ADMIT.get_or_init(|| {
        paro_batched_admit_enabled_from_env(std::env::var("HIPFIRE_PARO_BATCHED").ok().as_deref())
    });

    if !moe_ffn_batched_admissible_for_dtypes(&dtypes, admit_paro, arch) {
        return false;
    }

    // Mixed shared/routed MQ-family layers need to rotate the normalized input
    // a second time using an actual routed gate_up tensor as representative.
    // Paged expert mode has dtype metadata only here, so keep it on the
    // established fallback until page-level AWQ representatives are exposed.
    let paged_needs_reprojection =
        ffn.experts.is_empty() && moe_prefill_needs_routed_gate_up_reprojection(&dtypes);
    if paged_needs_reprojection {
        // Instrumentation only.
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 moe_ffn_batched DECLINED (paged experts need routed gate_up reprojection) -> per-token MoE FFN",
            &format!(
                "routed_gate_up={:?} shared_gate={:?} arch={arch}",
                dtypes.expert_gate_up, dtypes.shared_expert_gate
            ),
        );
    }
    !paged_needs_reprojection
}

fn moe_prefill_quant_family_supported_for_arch(dtype: DType, arch: &str) -> bool {
    match dtype {
        DType::MQ4G256 => true,
        // MQ6 has indexed batched gate_up/down on RDNA and grouped GEMM on
        // gfx1151/gfx12. The CDNA/gfx9 atomic fallback is still MQ4-only.
        DType::MQ6G256 => !arch.starts_with("gfx9"),
        // MQ3 currently has the shared-expert kernels plus grouped-WMMA
        // routed experts. There is no indexed fallback, so only admit where
        // grouped-WMMA is guaranteed.
        DType::MQ3G256 => arch == "gfx1151" || arch.starts_with("gfx12"),
        // Scalar batched/indexed bring-up kernels exist for gfx1151 only.
        DType::MQ2G256 | DType::MQ8G256 | DType::MQ2G256Lloyd | DType::MQ3G256Lloyd => {
            arch == "gfx1151"
        }
        // Opus Quant routed experts use the indexed gemv_oq{4,8}g256_moe_* kernels
        // (RDNA-generic, like MQ4/MQ6); the dense shared expert uses the OQ
        // grouped-WMMA path + gemv_oq*_residual_sigmoid_scaled down. Admit on RDNA
        // (exclude CDNA/gfx9, unvalidated).
        // OqCompactG256 joins its Opus siblings now that the MoE body can run it:
        // both attention arms rotate for it (the `is_mq`/`qkv_is_mq` predicates)
        // and the shared expert has gate_up + down arms. Admitting it WITHOUT
        // those would feed an unrotated activation to an Opus GEMM.
        DType::Oq4G256 | DType::Oq8G256 | DType::OqCompactG256 => !arch.starts_with("gfx9"),
        // Instrumentation only. This is the classic ladder-stops-at-MQ/HFQ arm.
        other => {
            hipfire_rdna::kernel_trace::record_fallback(
                "qwen35 moe_prefill_quant_family ladder `_` arm -> dtype not batched-admissible",
                &format!("{other:?} arch={arch}"),
            );
            false
        }
    }
}

/// Can this routed-expert dtype be dispatched INDEPENDENTLY of the shared-expert
/// dtype? That is what the `shared_matches_routed || ...` admission fallback is
/// asking, and it is a weaker question than "has a grouped-WMMA kernel".
///
/// The path-1 indexed GEMV route handles these per (token, expert), so a layer
/// whose shared and routed experts differ is still dispatchable. Kept separate
/// from `moe_grouped_gemm_supported_for_dtype` because that one also gates
/// path-2 selection, whose fallthrough is a panic.
fn moe_routed_dispatch_supported_for_dtype(dtype: DType, arch: &str) -> bool {
    if moe_grouped_gemm_supported_for_dtype(dtype, arch) {
        return true;
    }
    // Path-1 indexed GEMV arms that exist for routed experts.
    matches!(dtype, DType::Oq8G256) && !arch.starts_with("gfx9")
}

fn moe_grouped_gemm_supported_for_dtype(dtype: DType, arch: &str) -> bool {
    match dtype {
        DType::MQ4G256 => arch.starts_with("gfx11") || arch.starts_with("gfx12"),
        DType::MQ6G256 => arch == "gfx1151" || arch.starts_with("gfx12"),
        DType::MQ3G256 => arch == "gfx1151" || arch.starts_with("gfx12"),
        DType::MQ2G256Lloyd => arch == "gfx1151",
        // gfx1151 resolves to the tuned WMMA implementation; every other HIP
        // target retains the same grouped routing through the portable raw
        // active-expert kernel.
        DType::F16 | DType::BF16 => arch.starts_with("gfx"),
        DType::ParoQ4G128 => arch.starts_with("gfx11") || arch.starts_with("gfx12"),
        // OQ4 mixed-precision routing uses the indexed-block W4A16 grouped kernel
        // on gfx11. Uniform OQ can still use the existing indexed Path 1 kernels.
        //
        // Do NOT add a dtype here just to satisfy an admission check. This
        // predicate ALSO gates path-2 eligibility, and path 2's dtype match ends
        // in `other => panic!`. A dtype declared here without a grouped-WMMA arm
        // is a latent panic. For "can the routed dtype dispatch independently of
        // the shared dtype", use `moe_routed_dispatch_supported_for_dtype`.
        // Oq8G256 is here legitimately as of the grouped-MoE wiring: path 2 has
        // real `DType::Oq8G256` arms for gate_up and down backed by
        // gemm_oq8g256_moe_grouped_wmma, so declaring it can no longer reach the
        // `other => panic!` fallthrough. It was briefly added here to satisfy an
        // ADMISSION check while no such arm existed -- that is what
        // moe_routed_dispatch_supported_for_dtype is for; keep the two distinct.
        DType::Oq4G256 => arch.starts_with("gfx11"),
        // Compact routed experts: gemm_oq_compact_moe_grouped_wmma backs both
        // path-2 arms, so this cannot reach the `other => panic!` fallthrough.
        //
        // ⚠️ OPT-IN, like the Oq8 sibling below and for the same reason: the
        // kernel has never been checked against a reference. It was committed
        // that way deliberately (see its own commit message) and enabling it by
        // default was an oversight -- compiling and routing is not evidence, and
        // the Oq8 grouped kernel proved exactly that by running 1.8x faster and
        // emitting garbage.
        //
        // The decode GEMVs it sits beside ARE verified (parity_gemv_oq_compact_moe,
        // 24 synthetic cases plus 106 real-weight checks), so compact residency
        // and its 2.83x memory win do not depend on this flag. Validate the
        // grouped GEMM against gemm_oq8_grouped_wmma on expanded blocks -- the
        // shape `parity_gemm_oq_compact` already uses for the dense twin -- before
        // flipping it on.
        // ON by default on gfx11 since 43653ea3d (+31.6% prefill, output identical);
        // HIPFIRE_MOE_COMPACT_GROUPED=0 opts out. tests/serving-shape-gate.sh checks
        // the grouped f32 GEMM at the 35B-A3B shapes on every change to its route.
        // The notes below are the history of that decision.
        //
        // Path 2 was moved onto
        // `gemm_oq_compact_moe_grouped_f32`, which is BIT-EXACT against the
        // decode GEMV -- 0 mismatches of up to 2,097,152 values across every
        // shape in `parity_gemm_oq_compact_moe_grouped`, both lane arms -- and
        // 1.4-3.3x faster than the indexed GEMV it replaces.
        //
        // The opt-in gate here was for the WMMA sibling, which had never been
        // checked against a reference. It has been now (0624cbc50): it is
        // numerically fine but only to the f16-activation floor (~3e-4), and it
        // is SLOWER in practice. f16 is why it can never back DFlash verify --
        // verify has to commit what AR decode would, and AR decode runs the
        // f32 GEMV.
        //
        // ⚠️ Path 2 produces a DIFFERENT token stream than path 1, but there is
        // no evidence it is WRONG, and an earlier revision of this comment
        // asserting a pipeline "defect" was overstated. What is actually known:
        //
        //   * the GEMM is bit-exact vs the decode GEMV (0 mismatches, both lane
        //     arms, every shape in parity_gemm_oq_compact_moe_grouped),
        //   * `moe_scatter_offsets_k8` pads each expert's count up to block_m,
        //     so a tile never spans two experts -- the layout both grouped
        //     kernels assume is the layout produced,
        //   * `moe_gate_up_unscatter_k8` restores FLAT (token, krank) order
        //     before the shared AWQ silu+rotate, so per-expert AWQ is keyed on
        //     topk_indices exactly as on path 1,
        //   * output under path 2 is coherent: humaneval_0 yields a valid
        //     docstring-then-body continuation, the prose prompt loops the same
        //     way path 1 loops on it.
        //
        // The token split is at a genuine near-tie (docstring vs function body),
        // and this model flips such ties under ANY small perturbation -- the
        // remaining candidate is summation ORDER in the down combine, which is
        // a legitimate difference, not a bug.
        //
        // It stayed opt-in until then, because "coherent and probably rounding"
        // is not the bar for changing what every prefill computes, and no
        // quantitative gate covers this path today: `hipfire-eval --battery
        // perplexity` does not route through `forward_prefill_batch` at all
        // (verified by hardcoding the fallback -- elapsed unchanged). Building
        // one is the prerequisite for turning this on.
        //
        // The prize for fixing it is large and measured, with the flag forced on:
        //     prefill        248.76 -> 342.28 tok/s  (+37.6%)
        //     DFlash decode   56.16 ->  73.60 tok/s  (+31%), tau 3.47 -> 5.19
        // which puts spec-decode AHEAD of AR decode (64.15) for the first time.
        // So this is worth chasing -- but not worth shipping wrong.
        DType::OqCompactG256 => {
            arch.starts_with("gfx11")
                && std::env::var("HIPFIRE_MOE_COMPACT_GROUPED").as_deref() != Ok("0")
        }
        // ⚠️ Oq8G256 grouped is OPT-IN and OFF by default: the kernel is FAST and
        // WRONG. gemm_oq8g256_moe_grouped_wmma + its path-2 arms exist and route
        // (Qwen3.6-35B-A3B 215.0 -> 391.0 tok/s, 1.8x), but the output degenerates
        // into echoing the prompt, while the same model on path-1 answers 4/4.
        // So the grouped DISPATCH is right and the OQ8 decode is not -- most
        // likely the weight_byte_offset: the Oq4 sibling documents a nonzero
        // offset for the combined layout resident qt=34/37 experts load into, and
        // this passes 0 on the strength of the path-1 kernel addressing blocks
        // directly. Verify against a known-good reference before flipping.
        DType::Oq8G256 => {
            arch.starts_with("gfx11")
                && std::env::var("HIPFIRE_MOE_OQ8_GROUPED").as_deref() == Ok("1")
        }
        // Instrumentation only. No grouped-GEMM arm for this dtype/arch, so the
        // caller falls back to path-1 indexed GEMVs or declines batching outright.
        other => {
            hipfire_rdna::kernel_trace::record_fallback(
                "qwen35 moe_grouped_gemm ladder `_` arm -> no grouped GEMM for dtype",
                &format!("{other:?} arch={arch}"),
            );
            false
        }
    }
}

fn moe_grouped_gemm_path2_enabled_from_env(value: Option<&str>) -> bool {
    match value {
        Some("0") | Some("off") => false,
        Some("1") | Some("on") => true,
        _ => true,
    }
}

fn mq2_lloyd_n32_gfx1151_enabled_from_env(
    arch: &str,
    total_slots: usize,
    value: Option<&str>,
) -> bool {
    if arch != "gfx1151" {
        return false;
    }
    match value {
        Some("0") | Some("off") => false,
        Some("1") | Some("on") => true,
        _ => total_slots >= 1024,
    }
}

fn mq2_lloyd_n32_gfx1151_enabled(arch: &str, total_slots: usize) -> bool {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    mq2_lloyd_n32_gfx1151_enabled_from_env(
        arch,
        total_slots,
        MODE.get_or_init(|| std::env::var("HIPFIRE_MOE_MQ2L_N32_GFX1151").ok())
            .as_deref(),
    )
}

fn moe_grouped_gemm_path2_required_for_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::MQ3G256 | DType::F16 | DType::BF16)
}

fn moe_grouped_gemm_path2_eligible_for_dtype(dtype: DType, arch: &str, use_path2: bool) -> bool {
    (use_path2 || moe_grouped_gemm_path2_required_for_dtype(dtype))
        && moe_grouped_gemm_supported_for_dtype(dtype, arch)
}

fn moe_prefill_mq_family_uses_prerotation(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::MQ2G256
            | DType::MQ3G256
            | DType::MQ4G256
            | DType::MQ6G256
            | DType::MQ8G256
            | DType::MQ2G256Lloyd
            | DType::MQ3G256Lloyd
    )
}

fn moe_prefill_needs_routed_gate_up_reprojection(dtypes: &MoePrefillDtypes) -> bool {
    dtypes.expert_gate_up != dtypes.shared_expert_gate
        && moe_prefill_mq_family_uses_prerotation(dtypes.expert_gate_up)
}

fn moe_expert_gate_up_dtype(ffn: &MoeFfnWeights, expert: usize) -> Option<DType> {
    ffn.expert_gate_up_dtypes
        .get(expert)
        .copied()
        .or_else(|| {
            ffn.experts
                .get(expert)
                .map(|weights| weights.gate_up.gpu_dtype)
        })
        .or(ffn.expert_gate_up_dtype)
}

fn moe_expert_down_dtype(ffn: &MoeFfnWeights, expert: usize) -> Option<DType> {
    ffn.expert_down_dtypes
        .get(expert)
        .copied()
        .or_else(|| {
            ffn.experts
                .get(expert)
                .map(|weights| weights.down.gpu_dtype)
        })
        .or(ffn.expert_down_dtype)
}

fn moe_prefill_prepare_routed_gate_up_input(
    gpu: &mut Gpu,
    ffn: &MoeFfnWeights,
    dtypes: &MoePrefillDtypes,
    x_norm_batch: &GpuTensor,
    x_rot_batch: &GpuTensor,
    dim: usize,
    n: usize,
) -> HipResult<()> {
    if !moe_prefill_needs_routed_gate_up_reprojection(dtypes) {
        return Ok(());
    }

    let Some(representative) = ffn
        .experts
        .iter()
        .find(|expert| expert.gate_up.gpu_dtype == dtypes.expert_gate_up)
        .map(|expert| &expert.gate_up)
    else {
        return Err(HipError::new(
            0,
            "mixed-dtype paged MoE prefill needs a routed gate_up representative",
        ));
    };
    rotate_x_mq_batched_for(gpu, representative, x_norm_batch, x_rot_batch, dim, n)
}

/// #397 Ship 5.2 slice 1: route a single PLAIN-batched prefill GEMM through
/// [`GemmFamily::run_key`] against an *explicit* dispatcher-entry [`KernelKey`].
///
/// This is the behavior-preserving migration primitive proved by the Ship 5.2
/// pilot (028ac9f3): passing the dispatcher-entry key (e.g.
/// `GemmQ8_0BatchedChunked`, `GemmHfq4G256`, `GemmHfq4G128`, `GemmF32Batched`)
/// makes `run_key` dispatch to the IDENTICAL `gpu.gemm_*` method the direct
/// call used, so each method's own internal arch routing (RDNA4-WMMA /
/// gfx906-dp4a / CDNA-rocBLAS / …) is preserved byte-for-byte on every
/// (dtype × arch × shape). `resolve()` is deliberately NOT used here — it
/// front-runs the kernel's internal dispatch with a dtype-keyed WMMA preference
/// and can diverge from a direct dispatcher-entry call on some arches.
///
/// Only the four PLAIN-batched dispatcher-entry keys with existing table
/// entries are valid here. Residual-fused kernels (`gemm_*_residual*`) and the
/// fused QKVZA / gate+up kernels are NOT plain GEMMs and are migrated in later
/// slices (they need new table entries).
#[inline]
fn run_plain_gemm_key(
    gpu: &mut Gpu,
    key: hipfire_dispatch::types::KernelKey,
    w_buf: &GpuTensor,
    w_dtype: DType,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    n: usize,
) -> HipResult<()> {
    // OqCompactG256 must never arrive here. Every dtype that is genuinely wired
    // for batched prefill is driven by a direct `gpu.gemm_*` call at the call
    // site (oq8 uses `gemm_oq8_grouped_*`, and a wired compact arm would use
    // `gemm_oq_compact_*`), so a compact tensor reaching this KernelKey helper
    // is always a fallthrough from a dtype chain with no compact arm. The
    // fallthrough key is an HFQ4 one, which would decode the compact blocks as
    // a different format — and the same missing arm means the rotation-
    // admission list never rotated the activation either. Silent corruption on
    // both counts, so refuse loudly instead.
    // See docs/plans/2026-08-05-opus-across-model-families.md.
    if w_dtype == DType::OqCompactG256 {
        return Err(HipError::new(
            0,
            "compact-resident Opus (OqCompactG256) reached a KernelKey GEMM \
             fallthrough with no compact arm; it would be decoded as another \
             format on an unrotated activation. Unset HIPFIRE_OQ_COMPACT_RESIDENT \
             for this model, or wire the compact arm at the call site.",
        ));
    }
    // Qtip3G256 has exactly the same exposure and no arm here either: its 100 B
    // trellis blocks would be decoded as HFQ4/Q8 by the fallthrough key, and a
    // dtype absent from a call site's chain is also absent from that site's
    // rotation-admission list, so the activation arrives unrotated too. Today it
    // is routed away from the lowered prefill entirely (which is why a qtip3
    // body prefills per-token at ~233 tok/s but scores correctly), so this is
    // latent rather than live -- and it is precisely the trap waiting for the
    // next person who wires the lowered path halfway.
    if w_dtype == DType::Qtip3G256
        && !matches!(
            key,
            hipfire_dispatch::types::KernelKey::GemmQtip3G256
                | hipfire_dispatch::types::KernelKey::GemmQtip3G256Residual
        )
    {
        return Err(HipError::new(
            0,
            &format!(
                "Qtip3G256 reached a KernelKey GEMM fallthrough with no qtip3 arm \
                 (key={key:?} m={m} k={k} n={n}); its trellis blocks would be \
                 decoded as another format on an unrotated activation. Wire the \
                 qtip3 arm at the call site (the batched kernel is \
                 gemm_qtip3g256) rather than relying on the fallthrough key."
            ),
        ));
    }

    use hipfire_dispatch::families::gemm::GemmParams;
    let ctx = DispatchCtx::new(gpu);
    let w = WeightRef {
        buf: w_buf,
        dtype: w_dtype,
        m,
        k,
        row_stride: k,
        rotation: None,
        awq_scale: None,
    };
    let params = GemmParams {
        w: &w,
        x,
        y,
        batch_size: n,
    };
    hipfire_runtime::dispatch::gemm_family()
        .run_key(key, &ctx, gpu, &params)
        .map_err(HipError::from)
}

/// #397 Ship 5.2 FINAL: route a single BATCHED-prefill RESIDUAL-fused GEMM
/// (`y += W·x`) through [`GemmFamily::run_key`] against an explicit
/// `Gemm*Residual` [`KernelKey`].
///
/// Residual analogue of [`run_plain_gemm_key`]. The residual op writes its
/// output IN-PLACE into the residual stream `y` (which carries the pre-add
/// value); the `gpu.gemm_*_residual` kernels perform the add internally and
/// NEVER reuse `y` as GEMV scratch, so the migration cannot reintroduce the
/// a9e8dfda aliasing bug — `y`, the residual/input `x`, and the weight buffer
/// are passed in the IDENTICAL order the direct call used. Each residual key
/// routes to the same `gpu.gemm_*_residual` method (which keeps its own internal
/// arch routing: WMMA/gfx12-WMMA / dp4a / fp16 / scalar) byte-for-byte. For
/// HFQ3 the run-arm replicates the call-site WMMA-vs-base arch split internally
/// via `gpu.arch_caps`; `resolve()` only confirms the entry's ArchPredicate
/// admits the current arch (it is NOT used to front-run the kernel's dispatch).
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_residual_gemm_key(
    gpu: &mut Gpu,
    key: hipfire_dispatch::types::KernelKey,
    w_buf: &GpuTensor,
    w_dtype: DType,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    n: usize,
) -> HipResult<()> {
    // OqCompactG256 must never arrive here. Every dtype that is genuinely wired
    // for batched prefill is driven by a direct `gpu.gemm_*` call at the call
    // site (oq8 uses `gemm_oq8_grouped_*`, and a wired compact arm would use
    // `gemm_oq_compact_*`), so a compact tensor reaching this KernelKey helper
    // is always a fallthrough from a dtype chain with no compact arm. The
    // fallthrough key is an HFQ4 one, which would decode the compact blocks as
    // a different format — and the same missing arm means the rotation-
    // admission list never rotated the activation either. Silent corruption on
    // both counts, so refuse loudly instead.
    // See docs/plans/2026-08-05-opus-across-model-families.md.
    if w_dtype == DType::OqCompactG256 {
        return Err(HipError::new(
            0,
            "compact-resident Opus (OqCompactG256) reached a KernelKey GEMM \
             fallthrough with no compact arm; it would be decoded as another \
             format on an unrotated activation. Unset HIPFIRE_OQ_COMPACT_RESIDENT \
             for this model, or wire the compact arm at the call site.",
        ));
    }

    use hipfire_dispatch::families::gemm::GemmParams;
    let ctx = DispatchCtx::new(gpu);
    let w = WeightRef {
        buf: w_buf,
        dtype: w_dtype,
        m,
        k,
        row_stride: k,
        rotation: None,
        awq_scale: None,
    };
    // The residual stream `y` is BOTH the residual and the output (`y += W·x`).
    let params = GemmParams {
        w: &w,
        x,
        y,
        batch_size: n,
    };
    hipfire_runtime::dispatch::gemm_family()
        .run_key(key, &ctx, gpu, &params)
        .map_err(HipError::from)
}

/// #397 Ship 5.2 slice 2: route a single BATCHED-prefill FUSED gate+up GEMM
/// through [`FusedQkvFamily`] against an explicit `FusedGateUp*` [`KernelKey`].
///
/// This is the gate+up analogue of [`run_plain_gemm_key`]. Unlike a plain GEMM,
/// gate+up carries TWO weights (gate, up) and writes TWO outputs in one fused
/// launch, so it goes through `FusedQkvFamily` (the gate+up variant) rather than
/// `GemmFamily`. Passing `batch_size: Some(n)` makes the family's gate+up run-arm
/// dispatch to the IDENTICAL batched `gpu.gemm_gate_up_*(.., n)` method the direct
/// prefill call used — each method keeps its own internal arch routing
/// (RDNA4-WMMA / gfx906-dp4a / MMQ / fp16 / scalar) byte-for-byte. The weights,
/// activation `x` (already rmsnorm-rotated by the caller), outputs and m/k/n args
/// are unchanged at every migrated site.
///
/// The `FusedGateUp*` key carries the dtype; the run-arm replicates any
/// call-site arch split (e.g. HFQ3 WMMA-vs-base) internally via `gpu.arch_caps`,
/// so the same kernel runs. `resolve()` only confirms the entry's ArchPredicate
/// admits the current arch — it does NOT front-run the kernel's internal dispatch.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_fused_gate_up_key(
    gpu: &mut Gpu,
    key: hipfire_dispatch::types::KernelKey,
    w_gate: &GpuTensor,
    w_up: &GpuTensor,
    x: &GpuTensor,
    y_gate: &GpuTensor,
    y_up: &GpuTensor,
    gate_m: usize,
    up_m: usize,
    k: usize,
    n: usize,
) -> HipResult<()> {
    use hipfire_dispatch::families::fused_qkv::FusedQkvParams;
    let ctx = DispatchCtx::new(gpu);
    let params = FusedQkvParams {
        kind: key,
        weights: &[w_gate, w_up],
        x,
        outputs: &[y_gate, y_up],
        m: &[gate_m, up_m],
        k,
        rot_scratch: &[],
        batch_size: Some(n),
    };
    hipfire_runtime::dispatch::fused_qkv_family()
        .run(&ctx, gpu, &params)
        .map_err(HipError::from)
}

/// Dispatch a batched-prefill **3-way fused QKV** projection (wq+wk+wv) through
/// [`FusedQkvFamily`] against an explicit `FusedQkv*` [`KernelKey`]
/// (`#397 Ship 5.2 slice 3`).
///
/// QKV analogue of [`run_fused_gate_up_key`]: three weights (wq, wk, wv), three
/// outputs (q, k, v), three row-counts. Passing `batch_size: Some(n)` routes the
/// family's QKV run-arm to the IDENTICAL batched `gpu.gemm_qkv_*(.., n)` method
/// the direct prefill call used — each method keeps its own internal arch routing
/// (RDNA4-WMMA / gfx906-dp4a / MMQ / fp16 / scalar) byte-for-byte. The weights,
/// activation `x` (already rmsnorm[-rotated] by the caller), outputs and m/k/n
/// args are unchanged at every migrated site. The `FusedQkv*` key carries the
/// dtype; for HFQ3 the run-arm replicates the call-site WMMA-vs-base arch split
/// internally via `gpu.arch_caps`. `resolve()` only confirms the entry's
/// ArchPredicate admits the current arch.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_fused_qkv_key(
    gpu: &mut Gpu,
    key: hipfire_dispatch::types::KernelKey,
    wq: &GpuTensor,
    wk: &GpuTensor,
    wv: &GpuTensor,
    x: &GpuTensor,
    y_q: &GpuTensor,
    y_k: &GpuTensor,
    y_v: &GpuTensor,
    q_m: usize,
    k_m: usize,
    v_m: usize,
    k: usize,
    n: usize,
) -> HipResult<()> {
    use hipfire_dispatch::families::fused_qkv::FusedQkvParams;
    let ctx = DispatchCtx::new(gpu);
    let params = FusedQkvParams {
        kind: key,
        weights: &[wq, wk, wv],
        x,
        outputs: &[y_q, y_k, y_v],
        m: &[q_m, k_m, v_m],
        k,
        rot_scratch: &[],
        batch_size: Some(n),
    };
    hipfire_runtime::dispatch::fused_qkv_family()
        .run(&ctx, gpu, &params)
        .map_err(HipError::from)
}

/// Dispatch a batched-prefill **4-way fused QKVZA** projection (DeltaNet linear
/// attention: wqkv + wz + w_beta + w_alpha) through [`FusedQkvFamily`] against an
/// explicit `FusedQkvza*` [`KernelKey`] (`#397 Ship 5.2 slice 3`).
///
/// QKVZA analogue of [`run_fused_qkv_key`]: four weights, four outputs, four
/// row-counts. `batch_size: Some(n)` routes the family's QKVZA run-arm to the
/// IDENTICAL batched `gpu.gemm_qkvza_*(.., n)` method the direct prefill call
/// used. All operands are passed unchanged; for HFQ3 the run-arm replicates the
/// call-site WMMA-vs-base arch split internally.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_fused_qkvza_key(
    gpu: &mut Gpu,
    key: hipfire_dispatch::types::KernelKey,
    w_qkv: &GpuTensor,
    w_z: &GpuTensor,
    w_beta: &GpuTensor,
    w_alpha: &GpuTensor,
    x: &GpuTensor,
    y_qkv: &GpuTensor,
    y_z: &GpuTensor,
    y_beta: &GpuTensor,
    y_alpha: &GpuTensor,
    qkv_m: usize,
    z_m: usize,
    beta_m: usize,
    alpha_m: usize,
    k: usize,
    n: usize,
) -> HipResult<()> {
    use hipfire_dispatch::families::fused_qkv::FusedQkvParams;
    let ctx = DispatchCtx::new(gpu);
    let params = FusedQkvParams {
        kind: key,
        weights: &[w_qkv, w_z, w_beta, w_alpha],
        x,
        outputs: &[y_qkv, y_z, y_beta, y_alpha],
        m: &[qkv_m, z_m, beta_m, alpha_m],
        k,
        rot_scratch: &[],
        batch_size: Some(n),
    };
    hipfire_runtime::dispatch::fused_qkv_family()
        .run(&ctx, gpu, &params)
        .map_err(HipError::from)
}

/// Same as `forward_scratch` but also extracts hidden states from the
/// configured target layers into `hidden_rb`. Used by the DFlash draft path
/// during target verification. `hidden_rb.advance_head()` is called once
/// automatically at the end of the forward pass.
pub fn forward_scratch_with_hidden(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
    scratch: &Qwen35Scratch,
    hidden_rb: &mut HiddenStateRingBuffer,
) -> HipResult<()> {
    forward_scratch_with_hidden_opts(
        gpu, weights, config, token, pos, kv_cache, dn_state, scratch, hidden_rb, true,
    )
}

/// `forward_scratch_with_hidden`, but the caller says whether it wants logits.
///
/// The lm_head is vocab-wide and costs ~1.2 ms/token on Qwen3.5-35B-A3B
/// (`gemv_oq_compact_grouped_v3`, grid 524288 — measured with rocprofv3). A
/// caller that only wants the hidden states, and computes its own logits from
/// them afterwards, was paying for it and throwing the result away: DFlash
/// verify did exactly that, computing the lm_head twice per verified token.
#[allow(clippy::too_many_arguments)]
pub fn forward_scratch_with_hidden_opts(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
    scratch: &Qwen35Scratch,
    hidden_rb: &mut HiddenStateRingBuffer,
    want_logits: bool,
) -> HipResult<()> {
    let dim = config.dim;
    let pos_i32 = pos as i32;
    gpu.hip
        .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;

    match weights.embd_format {
        EmbeddingFormat::HFQ4G256 => {
            gpu.embedding_lookup_hfq4g256(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::HFQ4G128 => {
            gpu.embedding_lookup_hfq4g128(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::Q8_0 => {
            gpu.embedding_lookup_q8(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::BF16 => {
            gpu.embedding_lookup_bf16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F16 => {
            gpu.embedding_lookup_f16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F32 => {
            gpu.embedding_lookup(&weights.token_embd, &scratch.x, token, dim)?
        }
        _ => panic!("unsupported embedding format"),
    }

    forward_scratch_layers(
        gpu,
        weights,
        config,
        pos,
        kv_cache,
        dn_state,
        scratch,
        Some(hidden_rb),
        want_logits,
        None,
    )?;
    hidden_rb.advance_head();
    Ok(())
}

/// `forward_scratch` without the lm_head. The head is 675 MB at oq4.25 on
/// Qwen3.8-27B (vocab 248320 x 5120) — ~2.9 ms per call, measured — and its
/// logits are DISCARDED for every prompt token except the last, so a prefill
/// loop that calls the logits-producing variant per token burns that per token.
pub fn forward_scratch_no_logits(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
    scratch: &Qwen35Scratch,
) -> HipResult<()> {
    let dim = config.dim;
    let pos_i32 = pos as i32;
    gpu.hip
        .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;

    match weights.embd_format {
        EmbeddingFormat::HFQ4G256 => {
            gpu.embedding_lookup_hfq4g256(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::HFQ4G128 => {
            gpu.embedding_lookup_hfq4g128(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::Q8_0 => {
            gpu.embedding_lookup_q8(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::BF16 => {
            gpu.embedding_lookup_bf16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F16 => {
            gpu.embedding_lookup_f16(&weights.token_embd, &scratch.x, token, dim)?
        }
        EmbeddingFormat::F32 => {
            gpu.embedding_lookup(&weights.token_embd, &scratch.x, token, dim)?
        }
        _ => panic!("unsupported embedding format"),
    }

    forward_scratch_layers(
        gpu, weights, config, pos, kv_cache, dn_state, scratch, None, false, None,
    )
}

/// Zero-alloc forward from pre-computed embedding in scratch.x.
pub fn forward_scratch_embed(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    embedding_data: &[f32],
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
    scratch: &Qwen35Scratch,
) -> HipResult<()> {
    let pos_i32 = pos as i32;
    gpu.hip
        .memcpy_htod(&scratch.pos_buf, &pos_i32.to_ne_bytes())?;
    // Upload embedding directly into scratch.x
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            embedding_data.as_ptr() as *const u8,
            embedding_data.len() * 4,
        )
    };
    gpu.hip.memcpy_htod(&scratch.x.buf, bytes)?;
    forward_scratch_layers(
        gpu, weights, config, pos, kv_cache, dn_state, scratch, None, true, None,
    )
}

/// Batched single-weight GEMM used by the mixed-format fallback in
/// `forward_prefill_chunk`'s FA QKV path. The fused `gemm_qkv_hfq*` kernels
/// require wq/wk/wv to share a bit-width — they index all three weight
/// buffers with the same stride. When `--kmap-dense --kmap-mode 2` promotes
/// only `v_proj` to MQ6 (issue #249), the fused HFQ4 kernel reads `wv`'s
/// MQ6 buffer with HFQ4's 136-B stride (true stride: 200 B), producing
/// silent NaN. Callers gate the fused path on a same-dtype check and route
/// here per-weight when they disagree.
///
/// Covers same-rotation-family bit-width mixes: MQ4+MQ6 (both
/// FWHT-baked, what kmap mode 2 produces) and HFQ4+HFQ6 (both
/// unrotated). Cross-family mixes (e.g. HFQ4+MQ6) would corrupt the
/// shared rmsnorm+rotate output; no quantizer config produces them
/// today, but extend the dispatch caller's invariants here if that
/// changes.
fn batched_gemm_single_weight(
    gpu: &mut Gpu,
    w: &WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
) -> HipResult<()> {
    match w.gpu_dtype {
        DType::MQ4G256 | DType::HFQ4G256 => run_plain_gemm_key(
            gpu,
            hipfire_dispatch::types::KernelKey::GemmHfq4G256,
            &w.buf,
            w.gpu_dtype,
            x,
            y,
            w.m,
            w.k,
            n,
        ),
        DType::MQ6G256 | DType::HFQ6G256 => {
            // No non-residual batched MQ6/HFQ6 GEMM exists. Zero Y then
            // accumulate. The zero MUST be ordered on the same stream as
            // the GEMM that consumes it — using sync `hipMemset` on the
            // null stream while subsequent kernels enqueue on a non-null
            // active stream leaves a race that produces silent NaN in the
            // residual stream (logits stay NaN on eval until a stray host
            // sync masks the order bug).
            let bytes = w.m * n * 4;
            if let Some(stream) = gpu.active_stream.as_ref() {
                gpu.hip.memset_async(&y.buf, 0, bytes, stream)?;
            } else {
                gpu.hip.memset(&y.buf, 0, bytes)?;
            }
            run_residual_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256Residual,
                &w.buf,
                w.gpu_dtype,
                x,
                y,
                w.m,
                w.k,
                n,
            )
        }
        DType::MQ3G256 => {
            // Same pattern as MQ6: no non-residual batched HFQ3 GEMM
            // exists in the scalar gfx10 family — `gemm_hfq3g256_residual`
            // is the only single-weight batched dispatch. Zero Y on the
            // active stream (same race-free contract as the HFQ6 arm)
            // then accumulate.
            let bytes = w.m * n * 4;
            if let Some(stream) = gpu.active_stream.as_ref() {
                gpu.hip.memset_async(&y.buf, 0, bytes, stream)?;
            } else {
                gpu.hip.memset(&y.buf, 0, bytes)?;
            }
            run_residual_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq3G256Residual,
                &w.buf,
                w.gpu_dtype,
                x,
                y,
                w.m,
                w.k,
                n,
            )
        }
        DType::Q8_0 => {
            // Q8 weights consume the un-rotated rmsnorm output. Callers
            // routing here must pass `pbs.x_rot_batch` containing
            // `rmsnorm(x_batch)` *without* FWHT — the existing pattern is
            // to gate the `fused_rmsnorm_rotate_*_for(...)` call on
            // `is_mq` and fall through to `gpu.rmsnorm_batched(...)` for
            // Q8 (see DNMoe LA preamble for a representative).
            run_plain_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmQ8_0BatchedChunked,
                &w.buf,
                w.gpu_dtype,
                x,
                y,
                w.m,
                w.k,
                n,
            )
        }
        other => Err(hip_bridge::HipError::new(
            0,
            &format!(
                "mixed-format batched prefill: weight dtype {other:?} has no \
             single-weight batched dispatch yet. Currently MQ3/HFQ3, \
             MQ4/HFQ4, MQ6/HFQ6, and Q8_0 mixes are wired. Re-quantize with \
             uniform format or extend `batched_gemm_single_weight` to cover this format."
            ),
        )),
    }
}

// ── Dispatch helpers ─────────────────────────────────────────────────────

/// Helper: convert `WeightTensor.paro` (if present) to `GivensRef`.
fn paro_to_givens(p: &ParoRotation) -> GivensRef<'_> {
    GivensRef {
        pairs: &p.pairs,
        theta: &p.theta,
        scales: &p.channel_scales,
        krot: p.krot as usize,
    }
}

/// Unified QKVZA (4-way) projection via execute_steps for DeltaNet layers.
/// Covers all dtypes — the interpreter selects fused QKVZA kernels for eligible
/// dtypes via FUSED_TABLE guards; everything else falls through to per-op
/// dispatch (including ParoQ4G128 which does individual Givens-rotated GEMV calls).
/// Replaces rmsnorm_rotate_dispatch + fused_qkvza_dispatch.
#[allow(clippy::too_many_arguments)]
/// Rotation plan for a projection GROUP that will share ONE activation basis.
///
/// The `*_via_execute_steps` pipelines emit a single `Step::RmsnormAutomatic`
/// and hand its output to every `Step::Gemv` in the group. That is only sound
/// while the members agree on the basis, so this requires agreement instead of
/// sampling one member — which is what the callers used to do
/// (`dtype_rotation_plan(wqkv.gpu_dtype)` deciding for wqkv, wz, w_beta and
/// w_alpha alike).
///
/// A mixed group cannot be served at all today: `RotationVariant::WithRmsnorm`
/// accepts an `x_plain` buffer and never writes it — every one of its kernels
/// emits only `x_rot` — so there is no second basis for the unrotated members to
/// read. Feeding them the rotated one is silent corruption, and it is
/// measurable: on a 2-layer fixture, one DeltaNet input projection at Q8F16
/// beside OQ4 siblings scored 0.848 mean KLD against 0.206 for the uniform
/// group, while the whole group at Q8 scored 0.061. The error tracks group
/// agreement, not bit width.
///
/// So this refuses. Serving mixed groups needs the rotated path to also produce
/// the plain basis (`fused_rmsnorm_rotate_mq_plain` already does, for the
/// non-AWQ case) and each `Gemv` to select by its own dtype. Every artifact in
/// the tree today is uniform within these groups, including the tiny MoE
/// fixtures whose DeltaNet projections are all Q8F16 fallbacks.
fn group_rotation_plan(group: &[&WeightTensor], what: &str) -> HipResult<RotationPlan> {
    let plan = dtype_rotation_plan(group[0].gpu_dtype);
    for w in &group[1..] {
        let other = dtype_rotation_plan(w.gpu_dtype);
        if other != plan {
            return Err(HipError::new(
                0,
                &format!(
                    "{what}: projections in one group need different activation bases \
                     ({:?} wants {plan:?}, {:?} wants {other:?}), and they share a single \
                     rmsnorm output. Requantize so the group agrees — a mixed group is \
                     silently wrong, not merely slower.",
                    group[0].gpu_dtype, w.gpu_dtype
                ),
            ));
        }
    }
    Ok(plan)
}

fn qkvza_via_execute_steps(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    wqkv: &WeightTensor,
    wz: &WeightTensor,
    w_beta: &WeightTensor,
    w_alpha: &WeightTensor,
    attn_norm: &GpuTensor,
    x: &GpuTensor,
    tmp: &GpuTensor,   // rmsnorm intermediate scratch (x_plain)
    x_rot: &GpuTensor, // rotation output scratch; doubles as rmsnorm output for non-MQ
    dn_qkv: &GpuTensor,
    dn_z: &GpuTensor,
    dn_beta: &GpuTensor,
    dn_alpha: &GpuTensor,
    eps: f32,
) -> HipResult<()> {
    let rotation = group_rotation_plan(&[wqkv, wz, w_beta, w_alpha], "DeltaNet in_proj group")?;
    if rotation == RotationPlan::Givens {
        // ParoQ4G128: plain rmsnorm, then per-weight Givens rotation inside run_auto.
        let wr_qkv = WeightRef {
            buf: &wqkv.buf,
            dtype: wqkv.gpu_dtype,
            m: wqkv.m,
            k: wqkv.k,
            row_stride: 0,
            rotation: wqkv.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let wr_z = WeightRef {
            buf: &wz.buf,
            dtype: wz.gpu_dtype,
            m: wz.m,
            k: wz.k,
            row_stride: 0,
            rotation: wz.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let wr_beta = WeightRef {
            buf: &w_beta.buf,
            dtype: w_beta.gpu_dtype,
            m: w_beta.m,
            k: w_beta.k,
            row_stride: 0,
            rotation: w_beta.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let wr_alpha = WeightRef {
            buf: &w_alpha.buf,
            dtype: w_alpha.gpu_dtype,
            m: w_alpha.m,
            k: w_alpha.k,
            row_stride: 0,
            rotation: w_alpha.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let steps = [
            Step::RmsnormAutomatic {
                x,
                norm_weight: attn_norm,
                x_plain: tmp,
                out: x_rot,
                awq_scale: wqkv.awq_scale.as_ref(),
                k: wqkv.k,
                eps,
                rotation: RotationPlan::None,
            },
            Step::Gemv {
                w: &wr_qkv,
                input: GemvInput::Raw(x_rot),
                out: dn_qkv,
            },
            Step::Gemv {
                w: &wr_z,
                input: GemvInput::Raw(x_rot),
                out: dn_z,
            },
            Step::Gemv {
                w: &wr_beta,
                input: GemvInput::Raw(x_rot),
                out: dn_beta,
            },
            Step::Gemv {
                w: &wr_alpha,
                input: GemvInput::Raw(x_rot),
                out: dn_alpha,
            },
        ];
        execute_steps(gpu, ctx, &steps).map_err(|e| HipError::new(0, &e.to_string()))
    } else {
        // FWHT-rotated (MQ family) or non-rotated (HFQ, Q8, etc.) dtypes.
        // RmsnormAutomatic handles FWHT when rotation != None;
        // downstream Gemv steps use Prerotated to avoid double-FWHT.
        let wr_qkv = WeightRef {
            buf: &wqkv.buf,
            dtype: wqkv.gpu_dtype,
            m: wqkv.m,
            k: wqkv.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let wr_z = WeightRef {
            buf: &wz.buf,
            dtype: wz.gpu_dtype,
            m: wz.m,
            k: wz.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let wr_beta = WeightRef {
            buf: &w_beta.buf,
            dtype: w_beta.gpu_dtype,
            m: w_beta.m,
            k: w_beta.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let wr_alpha = WeightRef {
            buf: &w_alpha.buf,
            dtype: w_alpha.gpu_dtype,
            m: w_alpha.m,
            k: w_alpha.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let steps = [
            Step::RmsnormAutomatic {
                x,
                norm_weight: attn_norm,
                x_plain: tmp,
                out: x_rot,
                awq_scale: wqkv.awq_scale.as_ref(),
                k: wqkv.k,
                eps,
                rotation,
            },
            Step::Gemv {
                w: &wr_qkv,
                input: GemvInput::Prerotated(x_rot),
                out: dn_qkv,
            },
            Step::Gemv {
                w: &wr_z,
                input: GemvInput::Prerotated(x_rot),
                out: dn_z,
            },
            Step::Gemv {
                w: &wr_beta,
                input: GemvInput::Prerotated(x_rot),
                out: dn_beta,
            },
            Step::Gemv {
                w: &wr_alpha,
                input: GemvInput::Prerotated(x_rot),
                out: dn_alpha,
            },
        ];
        execute_steps(gpu, ctx, &steps).map_err(|e| HipError::new(0, &e.to_string()))
    }
}

/// Unified QKV projection via execute_steps. Covers all dtypes — the interpreter
/// selects fused kernels for eligible dtypes via FUSED_TABLE guards; everything
/// else falls through to per-op dispatch. Replaces qkv_interpret_mq +
/// fused_qkv_dispatch + their preceding rmsnorm_rotate_dispatch call.
#[allow(clippy::too_many_arguments)]
fn qkv_via_execute_steps(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    wq: &WeightTensor,
    wk: &WeightTensor,
    wv: &WeightTensor,
    attn_norm: &GpuTensor,
    x: &GpuTensor,
    tmp: &GpuTensor,   // rmsnorm intermediate scratch (x_plain)
    x_rot: &GpuTensor, // rotation output scratch; doubles as rmsnorm output for non-MQ
    fa_q: &GpuTensor,
    fa_k: &GpuTensor,
    fa_v: &GpuTensor,
    eps: f32,
) -> HipResult<()> {
    let rotation = group_rotation_plan(&[wq, wk, wv], "attention qkv group")?;
    if rotation == RotationPlan::Givens {
        let wrq = WeightRef {
            buf: &wq.buf,
            dtype: wq.gpu_dtype,
            m: wq.m,
            k: wq.k,
            row_stride: 0,
            rotation: wq.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let wrk = WeightRef {
            buf: &wk.buf,
            dtype: wk.gpu_dtype,
            m: wk.m,
            k: wk.k,
            row_stride: 0,
            rotation: wk.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let wrv = WeightRef {
            buf: &wv.buf,
            dtype: wv.gpu_dtype,
            m: wv.m,
            k: wv.k,
            row_stride: 0,
            rotation: wv.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let steps = [
            Step::RmsnormAutomatic {
                x,
                norm_weight: attn_norm,
                x_plain: tmp,
                out: x_rot,
                awq_scale: wq.awq_scale.as_ref(),
                k: wq.k,
                eps,
                rotation: RotationPlan::None,
            },
            Step::Gemv {
                w: &wrq,
                input: GemvInput::Raw(x_rot),
                out: fa_q,
            },
            Step::Gemv {
                w: &wrk,
                input: GemvInput::Raw(x_rot),
                out: fa_k,
            },
            Step::Gemv {
                w: &wrv,
                input: GemvInput::Raw(x_rot),
                out: fa_v,
            },
        ];
        execute_steps(gpu, ctx, &steps).map_err(|e| HipError::new(0, &e.to_string()))
    } else {
        let wrq = WeightRef {
            buf: &wq.buf,
            dtype: wq.gpu_dtype,
            m: wq.m,
            k: wq.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let wrk = WeightRef {
            buf: &wk.buf,
            dtype: wk.gpu_dtype,
            m: wk.m,
            k: wk.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let wrv = WeightRef {
            buf: &wv.buf,
            dtype: wv.gpu_dtype,
            m: wv.m,
            k: wv.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let steps = [
            Step::RmsnormAutomatic {
                x,
                norm_weight: attn_norm,
                x_plain: tmp,
                out: x_rot,
                awq_scale: wq.awq_scale.as_ref(),
                k: wq.k,
                eps,
                rotation,
            },
            Step::Gemv {
                w: &wrq,
                input: GemvInput::Prerotated(x_rot),
                out: fa_q,
            },
            Step::Gemv {
                w: &wrk,
                input: GemvInput::Prerotated(x_rot),
                out: fa_k,
            },
            Step::Gemv {
                w: &wrv,
                input: GemvInput::Prerotated(x_rot),
                out: fa_v,
            },
        ];
        execute_steps(gpu, ctx, &steps).map_err(|e| HipError::new(0, &e.to_string()))
    }
}

/// Unified gate+up (FFN) projection via execute_steps. Covers all dtypes.
/// Replaces fused_gate_up_dispatch + its preceding rmsnorm_rotate_dispatch call.
#[allow(clippy::too_many_arguments)]
fn gate_up_via_execute_steps(
    gpu: &mut Gpu,
    ctx: &DispatchCtx,
    w_gate: &WeightTensor,
    w_up: &WeightTensor,
    ffn_norm: &GpuTensor,
    x: &GpuTensor,
    tmp: &GpuTensor,
    x_rot: &GpuTensor,
    gate_out: &GpuTensor,
    up_out: &GpuTensor,
    eps: f32,
) -> HipResult<()> {
    let rotation = group_rotation_plan(&[w_gate, w_up], "dense FFN gate/up group")?;
    if rotation == RotationPlan::Givens {
        let wrg = WeightRef {
            buf: &w_gate.buf,
            dtype: w_gate.gpu_dtype,
            m: w_gate.m,
            k: w_gate.k,
            row_stride: 0,
            rotation: w_gate.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let wru = WeightRef {
            buf: &w_up.buf,
            dtype: w_up.gpu_dtype,
            m: w_up.m,
            k: w_up.k,
            row_stride: 0,
            rotation: w_up.paro.as_ref().map(paro_to_givens),
            awq_scale: None,
        };
        let steps = [
            Step::RmsnormAutomatic {
                x,
                norm_weight: ffn_norm,
                x_plain: tmp,
                out: x_rot,
                awq_scale: w_gate.awq_scale.as_ref(),
                k: w_gate.k,
                eps,
                rotation: RotationPlan::None,
            },
            Step::Gemv {
                w: &wrg,
                input: GemvInput::Raw(x_rot),
                out: gate_out,
            },
            Step::Gemv {
                w: &wru,
                input: GemvInput::Raw(x_rot),
                out: up_out,
            },
        ];
        execute_steps(gpu, ctx, &steps).map_err(|e| HipError::new(0, &e.to_string()))
    } else {
        let wrg = WeightRef {
            buf: &w_gate.buf,
            dtype: w_gate.gpu_dtype,
            m: w_gate.m,
            k: w_gate.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let wru = WeightRef {
            buf: &w_up.buf,
            dtype: w_up.gpu_dtype,
            m: w_up.m,
            k: w_up.k,
            row_stride: 0,
            rotation: None,
            awq_scale: None,
        };
        let steps = [
            Step::RmsnormAutomatic {
                x,
                norm_weight: ffn_norm,
                x_plain: tmp,
                out: x_rot,
                awq_scale: w_gate.awq_scale.as_ref(),
                k: w_gate.k,
                eps,
                rotation,
            },
            Step::Gemv {
                w: &wrg,
                input: GemvInput::Prerotated(x_rot),
                out: gate_out,
            },
            Step::Gemv {
                w: &wru,
                input: GemvInput::Prerotated(x_rot),
                out: up_out,
            },
        ];
        execute_steps(gpu, ctx, &steps).map_err(|e| HipError::new(0, &e.to_string()))
    }
}

/// MoE FFN dispatch — mirrors the two-path logic from the original.
fn moe_ffn_dispatch(
    gpu: &mut Gpu,
    ffn: &MoeFfnWeights,
    x: &GpuTensor,
    ffn_norm: &GpuTensor,
    config: &Qwen35Config,
    s: &Qwen35Scratch,
    layer_idx: usize,
    // Threaded through rather than hardcoded `None`, which is what kept the
    // lowered path from ever paging: `moe_ffn_decode_impl` builds its residency
    // provider from this, so a `None` here means the paged configuration is
    // refused no matter what the pager and the pointer tables are doing.
    pager: Option<&std::cell::RefCell<hipfire_runtime::weight_pager::WeightPager>>,
) -> HipResult<()> {
    let r = if ffn_all_mq4_for_moe(ffn) {
        gpu.fused_rmsnorm_rotate_mq(
            x,
            ffn_norm,
            s.moe_x_rot.as_ref().expect("MoE scratch"),
            config.dim,
            config.norm_eps,
        )?;
        moe_ffn_decode_with_scratch_prerotated(gpu, pager, ffn, x, x, config, s, layer_idx)
    } else {
        // Instrumentation only: not all-MQ4 => separate rmsnorm + the
        // non-prerotated MoE decode instead of the fused rmsnorm+rotate.
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 moe_ffn_dispatch not all-MQ4 -> unfused rmsnorm + non-prerotated MoE decode",
            &format!(
                "layer={layer_idx} router={:?} expert_gate_up={:?} shared_gate={:?}",
                ffn.router.gpu_dtype,
                moe_expert_gate_up_dtype(ffn, 0),
                ffn.shared_expert.gate.gpu_dtype
            ),
        );
        gpu.rmsnorm_f32(x, ffn_norm, &s.tmp, config.norm_eps)?;
        moe_ffn_decode_with_scratch(gpu, pager, ffn, &s.tmp, x, config, s, layer_idx)
    };
    r?;
    trace_finite_if_enabled(gpu, "moe_ffn", x)?;
    Ok(())
}

/// EP (Ship 6 substrate-EP) variant of `moe_ffn_dispatch`: same rmsnorm/rotate +
/// MoE decode, but the routed combine + shared-down accumulate into `routed_out`
/// (a zeroed per-rank partial the EP executor all-reduces), and `skip_shared`
/// gates the shared-expert down to rank 0. Calls `moe_ffn_decode_impl` directly
/// (the `with_scratch` wrappers don't carry EP params). The residual `x` is left
/// untouched — the executor adds the all-reduced partial into it afterward.
fn moe_ffn_dispatch_ep(
    gpu: &mut Gpu,
    ffn: &MoeFfnWeights,
    x: &GpuTensor,
    ffn_norm: &GpuTensor,
    config: &Qwen35Config,
    s: &Qwen35Scratch,
    layer_idx: usize,
    routed_out: &GpuTensor,
    skip_shared: bool,
) -> HipResult<()> {
    let refs = MoeScratchRef::from_scratch(s);
    if ffn_all_mq4_for_moe(ffn) {
        gpu.fused_rmsnorm_rotate_mq(
            x,
            ffn_norm,
            s.moe_x_rot.as_ref().expect("MoE scratch"),
            config.dim,
            config.norm_eps,
        )?;
        moe_ffn_decode_impl(
            gpu,
            None,
            ffn,
            x,
            x,
            config,
            &refs,
            true,
            layer_idx,
            Some(routed_out),
            skip_shared,
        )
    } else {
        // Instrumentation only — same fork as `moe_ffn_dispatch`, EP variant.
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 moe_ffn_dispatch_ep not all-MQ4 -> unfused rmsnorm + non-prerotated MoE decode",
            &format!(
                "layer={layer_idx} router={:?} expert_gate_up={:?} shared_gate={:?}",
                ffn.router.gpu_dtype,
                moe_expert_gate_up_dtype(ffn, 0),
                ffn.shared_expert.gate.gpu_dtype
            ),
        );
        gpu.rmsnorm_f32(x, ffn_norm, &s.tmp, config.norm_eps)?;
        moe_ffn_decode_impl(
            gpu,
            None,
            ffn,
            &s.tmp,
            x,
            config,
            &refs,
            false,
            layer_idx,
            Some(routed_out),
            skip_shared,
        )
    }
}

/// EP (Ship 6 substrate-EP, ported from tp-mtp-prototype Stage 3e): shard a MoE
/// layer's routed experts to `rank`. Frees the non-owned experts (the memory
/// win), compacts owned to the front of `ffn.experts` (so `experts[0]` stays a
/// valid shared-AWQ representative for the batched silu/rotate helpers), and
/// rebuilds the `[2·n_exp]` device pointer tables: owned global id → its
/// (compacted) buffer ptr; **non-owned → a shared ZEROED gate_up buffer**.
/// Zeroed quant bytes dequant to +0.0 → the non-owned expert's gate_up output
/// is 0 → silu·mul = 0 → rot = 0 → down output 0, so it contributes nothing
/// through `moe_down_combine` WITHOUT any masking kernel. (The non-owned down
/// ptr is irrelevant — its input rot is already 0 — so it reuses
/// `experts[0].down`.) Router / shared expert / attention stay full (replicated
/// in EP v1). The zero buffer is leaked for v1 (lives until teardown) to avoid
/// threading a lifetime field through `Qwen35Weights`.
pub fn shard_moe_experts(
    gpu: &mut Gpu,
    ffn: &mut MoeFfnWeights,
    shard: &ShardConfig,
    rank: usize,
    n_exp: usize,
    // The model's slab storage, or `None` when it was not slab-loaded.
    // Required, not optional-for-convenience: without it this function cannot
    // tell an owned expert buffer from a non-owning alias into a slab, and
    // freeing the latter corrupts live weights. Callers holding a
    // `Qwen35Weights` pass `weights.slab_storage.as_ref()`.
    slabs: Option<&layout::ModelGpuStorage>,
) -> HipResult<()> {
    debug_assert_eq!(
        ffn.experts.len(),
        n_exp,
        "shard_moe_experts expects a full-loaded expert Vec (paged EP is unsupported in v1)",
    );
    // Free non-owned experts; compact owned to the front, recording global→local.
    // Both aliasing cases must be checked, exactly as `free_moe_ffn_maybe_slab`
    // does: `raw_expert_storage` (interior slices of a stacked allocation) and
    // slab-backed tensors (interior slices of a weight slab).
    let raw_expert_storage = ffn.raw_expert_storage.is_some();
    let old = std::mem::take(&mut ffn.experts);
    let mut compacted: Vec<ExpertWeights> = Vec::with_capacity(shard.experts_per_rank(n_exp));
    let mut local_of_global = vec![usize::MAX; n_exp];
    for (e, ew) in old.into_iter().enumerate() {
        if shard.owns_expert(rank, e) {
            local_of_global[e] = compacted.len();
            compacted.push(ew);
        } else if raw_expert_storage {
            // These buffers are interior slices of one owning stacked
            // allocation, so freeing them individually would hand `GpuPool` a
            // pointer into the middle of a live block. The owner frees the
            // whole thing later. Mirrors `free_moe_ffn_maybe_slab`.
            std::mem::forget(ew.gate_up.buf);
            std::mem::forget(ew.down.buf);
        } else {
            // `_maybe_slab`, NOT `free_tensor`: with slab loading on (the
            // default when `gpu.integrated`, i.e. this box and halo) an expert
            // tensor can be a NON-OWNING alias into a weight slab —
            // `alias_raw_tensor` -> `DeviceBuffer::from_raw(slab_ptr + rel)`.
            // Freeing one puts a mid-slab pointer on the pool's free list, and
            // the next `pool.alloc` in that bucket hands it out as scratch: the
            // write lands on another layer's live weights. Silent corruption,
            // not a leak.
            //
            // The guard already existed — `free_gpu` has routed through these
            // helpers all along. This site predates it and never picked it up.
            layout::free_weight_tensor_maybe_slab(gpu, slabs, ew.gate_up);
            layout::free_weight_tensor_maybe_slab(gpu, slabs, ew.down);
        }
    }
    assert!(
        !compacted.is_empty(),
        "shard_moe_experts: rank {rank} owns no experts (n_exp={n_exp}, tp={})",
        shard.tp_size,
    );

    // Shared zeroed gate_up buffer for non-owned slots (same byte size as a real
    // expert's gate_up). LEAKED (mem::forget) so the ptr stays valid for the
    // model's lifetime without a Qwen35Weights field — v1 TODO: own it properly.
    let gu_bytes = compacted[0].gate_up.buf.buf.size();
    let zero_gu = gpu.zeros(&[gu_bytes / 4], DType::F32)?;
    let dummy_gu = zero_gu.buf.as_ptr() as u64;
    let dummy_dn = compacted[0].down.buf.buf.as_ptr() as u64; // rot=0 ⇒ output 0 regardless
    std::mem::forget(zero_gu);

    // Rebuild the [2·n_exp] u64 pointer tables (8 B/ptr = 2 F32 slots).
    let mut gu = vec![0u64; n_exp];
    let mut dn = vec![0u64; n_exp];
    for e in 0..n_exp {
        if shard.owns_expert(rank, e) {
            let li = local_of_global[e];
            gu[e] = compacted[li].gate_up.buf.buf.as_ptr() as u64;
            dn[e] = compacted[li].down.buf.buf.as_ptr() as u64;
        } else {
            gu[e] = dummy_gu;
            dn[e] = dummy_dn;
        }
    }
    let gu_b: Vec<u8> = gu.iter().flat_map(|p| p.to_ne_bytes()).collect();
    let dn_b: Vec<u8> = dn.iter().flat_map(|p| p.to_ne_bytes()).collect();
    gpu.hip.memcpy_htod(&ffn.expert_gate_up_ptrs.buf, &gu_b)?;
    gpu.hip.memcpy_htod(&ffn.expert_down_ptrs.buf, &dn_b)?;
    ffn.experts = compacted;
    Ok(())
}

/// Shard every MoE layer of a replicated `Qwen35Weights` to `rank`, calling
/// [`shard_moe_experts`] on each `DeltaNetMoe` / `FullAttnMoe` layer's FFN.
/// Dense / attention-only layers are untouched. Convenience wrapper for the EP
/// load path so callers (the `forward_ep` driver / examples) never reach into
/// `LayerWeights` internals. `n_exp` is the model's routed expert count
/// (`config.num_experts`).
pub fn shard_all_moe_layers(
    gpu: &mut Gpu,
    weights: &mut Qwen35Weights,
    shard: &ShardConfig,
    rank: usize,
    n_exp: usize,
) -> HipResult<()> {
    // Split-borrow so the slab reference and the layer iterator coexist: the
    // fields are disjoint, but `&mut weights` plus `weights.slab_storage` is not
    // provable to the borrow checker without destructuring.
    let Qwen35Weights {
        layers,
        slab_storage,
        ..
    } = weights;
    let slabs = slab_storage.as_ref();
    for layer in layers.iter_mut() {
        match layer {
            LayerWeights::DeltaNetMoe(l) => {
                shard_moe_experts(gpu, &mut l.ffn, shard, rank, n_exp, slabs)?
            }
            LayerWeights::FullAttnMoe(l) => {
                shard_moe_experts(gpu, &mut l.ffn, shard, rank, n_exp, slabs)?
            }
            _ => {}
        }
    }
    Ok(())
}

/// TriAttention tap helper (inline from original forward).
fn triattn_tap(
    gpu: &mut Gpu,
    layer_idx: usize,
    s: &Qwen35Scratch,
    config: &Qwen35Config,
) -> HipResult<()> {
    let gpu_handled = hipfire_runtime::triattn::record_prerope_q_batch_gpu_if_applicable(
        gpu,
        layer_idx,
        &s.fa_q.buf,
        1,
        config.n_heads,
        config.head_dim,
    )?;
    if !gpu_handled {
        // Instrumentation only: the GPU tap declined, so this layer pays a
        // synchronous D2H download of fa_q (and fa_k) every token.
        hipfire_rdna::kernel_trace::record_fallback(
            "qwen35 triattn_tap GPU tap declined -> per-layer D2H download",
            &format!(
                "layer={layer_idx} needs_k={}",
                hipfire_runtime::triattn::tap_needs_k()
            ),
        );
        let n_q = config.n_heads * config.head_dim;
        let q_cpu = gpu.download_f32(&s.fa_q)?;
        if hipfire_runtime::triattn::tap_needs_k() {
            let n_k = config.n_kv_heads * config.head_dim;
            let k_cpu = gpu.download_f32(&s.fa_k)?;
            hipfire_runtime::triattn::record_prerope_qk(
                layer_idx,
                &q_cpu[..n_q],
                Some(&k_cpu[..n_k]),
            );
        } else {
            hipfire_runtime::triattn::record_prerope_q(layer_idx, &q_cpu[..n_q]);
        }
    }
    Ok(())
}

/// KV cache write + attention dispatch. Inline from original.
fn kv_cache_attention_dispatch(
    ctx: &DispatchCtx,
    gpu: &mut Gpu,
    kv_cache: &mut kv::KvCache,
    s: &Qwen35Scratch,
    config: &Qwen35Config,
    layer_idx: usize,
    pos: usize,
) -> HipResult<()> {
    // KVarN decode: single-token KV write (window append + block flush) + read
    // (build f16 shadow K) + f16/Q8 flash, handled outside the dispatch substrate.
    if kv_cache.quant_kvarn {
        // ── Deferred-hierarchical two-tier KV (flag-gated HIPFIRE_KV_HIERARCHICAL=1).
        // Lazily built on first dispatch (needs n_heads from the config). Replaces
        // the single-tier KVarN read with hot-ring ⊕ 4-bit cold-segment two-tier
        // attention, and RETURNS below — so the single-tier KVarN rotate + attend
        // path is MUTUALLY EXCLUSIVE with it (no double-rotation of fa_k).
        // Rotation frame: with the int8 hot tier (default HIPFIRE_KV_HOT_BITS=8) or
        // HIPFIRE_KV_HOT_ROTATE=1, HierKvState FWHT-rotates K on write and the query
        // on read *internally, into its own scratch* — fa_k/fa_q are NOT mutated here
        // — and the cold tier inherits that frame via migrate; f16 hot (HOT_BITS=16)
        // keeps the raw un-rotated (RoPE-baked) basis for both tiers. This is the
        // ONLY KVarN attention entry point (prefill is per-token here too, n=1), so
        // one hook covers prompt + decode.
        if kv_cache.hier.is_none() {
            // KV-layer mask (full-attention layers only) so hybrid arches allocate
            // hot rings just for KV-bearing layers — mirrors the base cache's
            // `alloc_k_v_filtered`. Same source as loading.rs's is_kv_layer.
            let is_kv: Vec<bool> = config
                .layer_types
                .iter()
                .map(|t| *t == LayerType::FullAttention)
                .collect();
            kv_cache.hier = Some(hipfire_runtime::kv_hier::HierKvState::from_env(
                gpu,
                &is_kv,
                config.n_heads,
                config.n_kv_heads,
                config.head_dim,
            )?);
        }
        if kv_cache.hier.as_ref().map(|h| h.enabled).unwrap_or(false) {
            let h = kv_cache.hier.as_mut().unwrap();
            // pos==0 at layer 0 = a new sequence (prompt start) → reset both tiers.
            // In serve this fires only at session start; mid-session/decode never
            // hits pos==0, so continued context is preserved.
            if pos == 0 && layer_idx == 0 {
                h.reset(gpu)?;
            }
            h.append_token(gpu, layer_idx, &s.fa_k, &s.fa_v)?;
            return h.two_tier_read(gpu, layer_idx, &s.fa_q, &s.fa_attn_out);
        }
        // ── KVarN Hadamard-incoherence rotation (paper §method: "Hadamard
        // rotation FOLLOWED BY dual-scaling variance normalization"). The Sinkhorn
        // dual-scaling already runs in `kvarn_quantize_tile`; the missing half is
        // the rotation that Gaussianizes the per-channel K distribution so the
        // 4-bit quant has less error (the codec's own self-test: un-rotated core
        // cos-sim 0.995 → 0.999 with the FWHT). We rotate K *and* Q by the SAME
        // orthonormal per-head FWHT-256 (mq signs); since the rotation is
        // orthonormal, (RQ)·(RK)ᵀ = Q·Kᵀ exactly, so scores are preserved with NO
        // flash/dequant changes and NO Q-side un-rotation. K is written to the
        // cache rotated (window + records both derive from the rotated fa_k), so
        // the whole KVarN frame is self-consistent. V (Q8) is left un-rotated, so
        // the attention output stays in the original basis and o_proj is unchanged.
        // Requires head_dim == 256 (the FWHT-256 group). Opt out with
        // HIPFIRE_KVARN_ROTATE=0 for A/B.
        static KVARN_ROTATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let kvarn_rotate = *KVARN_ROTATE
            .get_or_init(|| std::env::var("HIPFIRE_KVARN_ROTATE").ok().as_deref() != Some("0"));
        if kvarn_rotate && config.head_dim == 256 {
            // In-place: mq_rotate_x loads each 256-group into registers (ds_swizzle
            // butterfly, zero LDS) before storing, so x_in == x_out is safe. n=1
            // (single-token decode / oq4 per-token prefill).
            gpu.rotate_x_mq_batched(&s.fa_k, &s.fa_k, config.n_kv_heads * config.head_dim, 1)?;
            gpu.rotate_x_mq_batched(&s.fa_q, &s.fa_q, config.n_heads * config.head_dim, 1)?;
        }
        // Lazily allocate the reusable gather-tile scratch (once per cache — never
        // per call: GpuTensor has no pool-return Drop, so per-call alloc leaks).
        // The fused KVarN flash (Phase D2) reads records in place, so no f16
        // shadow K buffer is needed anymore.
        if kv_cache.kvarn_tiles.is_none() {
            let tiles = gpu.alloc_tensor(
                &[config.n_kv_heads * config.head_dim * 128],
                hipfire_rdna::DType::F32,
            )?;
            kv_cache.kvarn_tiles = Some(tiles);
        }
        // The KV-write/flash kernels read positions from a GpuTensor; `s.pos_buf`
        // is a raw 4-byte i32 DeviceBuffer (positions use F32 as a 4-byte i32
        // container, see PrefillBatchScratch). Wrap a non-owning [1] view.
        let pos_view = hipfire_rdna::GpuTensor {
            buf: unsafe { hip_bridge::DeviceBuffer::from_raw(s.pos_buf.as_ptr(), 4) },
            shape: vec![1],
            dtype: hipfire_rdna::DType::F32,
        };
        return gpu.kvarn_attend(
            &kv_cache.k_gpu[layer_idx],
            &kv_cache.k_window[layer_idx],
            &kv_cache.v_gpu[layer_idx],
            &s.fa_q,
            &s.fa_k,
            &s.fa_v,
            &pos_view,
            &s.fa_attn_out,
            &s.flash_partials,
            kv_cache.kvarn_tiles.as_ref().unwrap(),
            1,
            pos,
            config.n_heads,
            config.n_kv_heads,
            config.head_dim,
            kv_cache.physical_cap,
            None,
            0,
            0,
            kv_cache.kvarn_bits,
        );
    }
    let plan = KvTierPlan::derive(KvTierInputs {
        quant_asym4: kv_cache.quant_asym4,
        quant_asym3: kv_cache.quant_asym3,
        quant_asym2: kv_cache.quant_asym2,
        quant_q8: kv_cache.quant_q8,
        quant_fwht: kv_cache.quant_fwht,
        quant_hfq4: false,
        quant_q4: false,
        v_mode_bits: 0,
        pos,
        flash_mode: s.flash_mode as usize,
        capture_mode: gpu.capture_mode,
        batch_size: 1,
        is_tree: false,
        is_boundary: false, // TODO: boundary producer not yet populated
    })
    .map_err(|e| HipError::new(0, &e.to_string()))?;
    let io = AttnParams {
        q: &s.fa_q,
        k: &s.fa_k,
        v: &s.fa_v,
        k_cache: &kv_cache.k_gpu[layer_idx],
        v_cache: &kv_cache.v_gpu[layer_idx],
        k_scales: None,
        v_scales: None,
        pos_buf: &s.pos_buf,
        pos,
        positions: None,
        n_heads: config.n_heads,
        n_kv_heads: config.n_kv_heads,
        head_dim: config.head_dim,
        physical_cap: kv_cache.physical_cap,
        batch_size: 1,
        max_ctx_len: 0,
        flash_partials: Some(&s.flash_partials),
        givens_cos: kv_cache.givens_cos.as_ref(),
        givens_sin: kv_cache.givens_sin.as_ref(),
        tree_bias: None,
        block_start: 0,
        block_cols: 0,
        output: &s.fa_attn_out,
    };
    execute_steps(gpu, ctx, &[Step::Attend { plan, io }])
        .map_err(|e| HipError::new(0, &e.to_string()))
}

/// Forward pass returning logits ON GPU (no download). Caller must free the tensor.
/// Use with gpu.sample_top_p() after applying CPU-side n-gram blocking via download/modify/upload.
pub fn forward_gpu(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    token: u32,
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
) -> HipResult<GpuTensor> {
    let dim = config.dim;
    let x = gpu.alloc_tensor(&[dim], DType::F32)?;
    match weights.embd_format {
        EmbeddingFormat::HFQ4G256 => {
            gpu.embedding_lookup_hfq4g256(&weights.token_embd, &x, token, dim)?
        }
        EmbeddingFormat::HFQ4G128 => {
            gpu.embedding_lookup_hfq4g128(&weights.token_embd, &x, token, dim)?
        }
        EmbeddingFormat::Q8_0 => gpu.embedding_lookup_q8(&weights.token_embd, &x, token, dim)?,
        EmbeddingFormat::BF16 => gpu.embedding_lookup_bf16(&weights.token_embd, &x, token, dim)?,
        EmbeddingFormat::F16 => gpu.embedding_lookup_f16(&weights.token_embd, &x, token, dim)?,
        EmbeddingFormat::F32 => gpu.embedding_lookup(&weights.token_embd, &x, token, dim)?,
        _ => panic!("unsupported embedding format"),
    }
    forward_from_x_gpu(gpu, weights, config, x, pos, kv_cache, dn_state)
}

/// Run one step with a pre-computed embedding vector (for VL visual token injection).
/// embedding_data: [dim] F32 values on CPU — uploaded to GPU as the initial hidden state.
pub fn forward_with_embedding(
    gpu: &mut Gpu,
    weights: &Qwen35Weights,
    config: &Qwen35Config,
    embedding_data: &[f32],
    pos: usize,
    kv_cache: &mut kv::KvCache,
    dn_state: &mut DeltaNetState,
) -> HipResult<Vec<f32>> {
    let x = gpu.upload_f32(embedding_data, &[config.dim])?;
    forward_from_x(gpu, weights, config, x, pos, kv_cache, dn_state)
}

#[cfg(test)]
mod tests {
    use super::config::{parse_bf16_weight_load_mode, parse_f16_lm_head_mode};
    use super::prefill_batch::{
        align_up_usize, moe_grouped_m_total_max, scatter_dense_post_layer_rows,
    };
    use super::*;

    fn test_qwen35_config_with_layers(layer_types: Vec<LayerType>) -> Qwen35Config {
        Qwen35Config {
            dim: 16,
            n_layers: layer_types.len(),
            vocab_size: 32,
            norm_eps: 1e-6,
            eos_token: 0,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 8,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            attn_output_gate: true,
            is_vl_text: false,
            mrope_interleaved: false,
            mrope_section: [0, 0, 0],
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            conv_kernel_dim: 4,
            hidden_dim: 32,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            has_shared_expert: false,
            norm_topk_prob: false,
            layer_types,
            paged_experts: false,
            vram_budget_bytes: u64::MAX,
        }
    }

    fn fake_tensor(ptr: usize) -> GpuTensor {
        GpuTensor {
            buf: unsafe { hip_bridge::DeviceBuffer::from_raw(ptr as *mut std::ffi::c_void, 4) },
            shape: vec![1],
            dtype: DType::F32,
        }
    }

    #[test]
    fn deltanet_state_defaults_to_fp32_and_fp16_is_opt_in() {
        let cfg = test_qwen35_config_with_layers(vec![LayerType::LinearAttention]);
        // Redundancy is still reported — it names WHERE to validate a precision
        // change (small models first; that is where quantized state broke) — but
        // it no longer SELECTS anything. The threshold that once chose Q8 above a
        // cutoff went with Q8 itself.
        assert_eq!(deltanet_state_redundancy(&cfg), 8);
        // This fixture's redundancy is 8 — far below `deltanet_state_fp32_below`
        // (3000) — so the restored guard forces FP32 no matter what the config
        // or the env asks for. That is the entire point of the guard: the
        // low-redundancy end is where narrow state breaks first.
        //
        // This previously asserted FP16, encoding the window in which the guard
        // had no caller: `default_state_quant` opened with `let _ = config;`, so
        // the size check could not fire and `deltanet_state_precision` (which
        // ships `fp16`) decided alone. The expectation moved because the
        // behaviour was restored, not because the test was wrong about the
        // config default.
        assert!(deltanet_state_redundancy(&cfg) < deltanet_state_fp32_below());
        assert_eq!(default_state_quant(&cfg), StateQuant::FP32);
    }

    #[test]
    fn resident_calibration_geometry_requires_the_frozen_native_batch_shape() {
        let mut options = hipfire_runtime::calibration::contracts::CalibrationOptions::default();
        options.sequence_batch = Some(8);
        options.time_tile = Some(32);
        options.max_rows = 256;
        let geometry = resident_calibration_geometry(&options).expect("explicit native geometry");
        assert_eq!(geometry.sequence_batch, 8);
        assert_eq!(geometry.time_tile, 32);
        assert_eq!(geometry.row_budget, 256);

        options.sequence_batch = None;
        let error = resident_calibration_geometry(&options).unwrap_err();
        assert!(error
            .to_string()
            .contains("requires resolved sequence_batch and time_tile"));

        options.sequence_batch = Some(9);
        options.time_tile = Some(32);
        let error = resident_calibration_geometry(&options).unwrap_err();
        assert!(error.to_string().contains("above row budget"));
    }

    #[test]
    fn resident_calibration_row_match_includes_sample_identity() {
        let resident = [DensePrefillSessionBatchPrefixRowSlot {
            round_index: 0,
            round_row_index: 0,
            session_index: 1,
            token_index: 0,
            token: 7,
            position: 0,
        }];
        let correct = [hipfire_runtime::calibration::contracts::SampleRow {
            sample_index: 5,
            position: 0,
            token: 7,
            reset_state: true,
        }];
        assert!(resident_calibration_rows_match_frozen_schedule(
            4, &resident, &correct
        ));

        let wrong_sample = [hipfire_runtime::calibration::contracts::SampleRow {
            sample_index: 4,
            ..correct[0]
        }];
        assert!(!resident_calibration_rows_match_frozen_schedule(
            4,
            &resident,
            &wrong_sample,
        ));
    }

    #[test]
    fn resident_post_layer_probe_scatters_only_canonical_rows() {
        let downloaded = [
            10.0, 11.0, // batch row 0
            20.0, 21.0, // batch row 1
            30.0, 31.0, // batch row 2
        ];
        let mut canonical = vec![f32::NAN; 8];
        scatter_dense_post_layer_rows(&downloaded, 3, 2, &mut canonical, &[(2, 1), (0, 3)])
            .expect("scatter selected resident rows");
        assert_eq!(canonical[2..4], [30.0, 31.0]);
        assert_eq!(canonical[6..8], [10.0, 11.0]);
        assert!(canonical[..2].iter().all(|value| value.is_nan()));
        assert!(canonical[4..6].iter().all(|value| value.is_nan()));
    }

    #[test]
    fn moe_router_histogram_records_top1_topk_weights_and_drops() {
        reset_moe_router_histogram(4, 2);

        record_moe_router_selection(3, 0, &[1, 2, 3], &[0.75, 0.25, 0.0]);
        record_moe_router_selection(3, 0, &[8, 2], &[0.6, 0.4]);

        let hist = take_moe_router_histogram().expect("histogram should be collected");
        assert_eq!(hist.num_experts, 4);
        assert_eq!(hist.k_top, 2);
        assert_eq!(hist.routed_tokens, 2);
        assert_eq!(hist.routed_slots, 3);
        assert_eq!(hist.top1_histogram, vec![0, 1, 0, 0]);
        assert_eq!(hist.topk_histogram, vec![0, 1, 2, 0]);
        assert!((hist.weight_sums[1] - 0.75).abs() < f64::EPSILON);
        assert!((hist.weight_sums[2] - 0.65).abs() < 1e-6);
        assert_eq!(hist.dropped_indices, 1);
        assert_eq!(hist.per_layer.len(), 4);
        let layer = &hist.per_layer[3];
        assert_eq!(layer.layer_idx, 3);
        assert_eq!(layer.routed_tokens, 2);
        assert_eq!(layer.routed_slots, 3);
        assert_eq!(layer.top1_histogram, vec![0, 1, 0, 0]);
        assert_eq!(layer.topk_histogram, vec![0, 1, 2, 0]);
        assert!((layer.weight_sums[1] - 0.75).abs() < f64::EPSILON);
        assert!((layer.weight_sums[2] - 0.65).abs() < 1e-6);
        assert_eq!(layer.dropped_indices, 1);
        assert_eq!(
            layer.cooccurrence.get(&((hist.num_experts as u64) + 2)),
            Some(&1)
        );
        assert!(take_moe_router_histogram().is_none());
    }

    // ── #397 Ship 6 — lowered decode super-op program shapes ──────────────
    // The lowered LayerProgram per variant must mirror the hand-arm op sequence
    // in forward_scratch_layers exactly. These are CPU-pure (no GPU/GpuTensor).
    #[test]
    fn lowered_fullattn_program_shape() {
        use SuperOpKind::{Attend, Proj, ResidualGemv};
        let p = lower_variant(Q35Variant::FullAttn);
        let kinds: Vec<_> = p.iter().map(|o| o.kind).collect();
        assert_eq!(kinds, vec![Proj, Attend, ResidualGemv, Proj, ResidualGemv]);
        assert_eq!(p[0].binding.weights[0].0, q35_op::PROJ_QKV);
        assert_eq!(p[1].binding.weights[0].0, q35_op::ATTEND_FULL);
        assert_eq!(p[2].binding.weights[0].0, q35_op::RESID_WO);
        assert_eq!(p[3].binding.weights[0].0, q35_op::PROJ_GATE_UP);
        assert_eq!(p[4].binding.weights[0].0, q35_op::RESID_DOWN_SWIGLU);
    }

    #[test]
    fn lowered_deltanet_program_shape() {
        use SuperOpKind::{Attend, Norm, Proj, Recurrent, ResidualGemv};
        let p = lower_variant(Q35Variant::DeltaNet);
        let kinds: Vec<_> = p.iter().map(|o| o.kind).collect();
        assert_eq!(
            kinds,
            vec![
                Proj,
                Attend,
                Recurrent,
                Norm,
                ResidualGemv,
                Proj,
                ResidualGemv
            ]
        );
        assert_eq!(p[0].binding.weights[0].0, q35_op::PROJ_QKVZA);
        assert_eq!(p[1].binding.weights[0].0, q35_op::ATTEND_DN_PREP);
    }

    #[test]
    fn lowered_moe_variants_replace_dense_ffn_with_one_moe_op() {
        use SuperOpKind::Moe;
        let dn = lower_variant(Q35Variant::DeltaNetMoe);
        let fa = lower_variant(Q35Variant::FullAttnMoe);
        // MoE variants end in a single Moe super-op (no dense gate_up/down).
        assert_eq!(dn.last().unwrap().kind, Moe);
        assert_eq!(fa.last().unwrap().kind, Moe);
        assert!(
            dn.iter()
                .all(|o| o.binding.weights[0].0 != q35_op::PROJ_GATE_UP
                    || o.kind != SuperOpKind::Proj)
        );
        // FullAttnMoe is the shortest: Proj, Attend, ResidualGemv(wo), Moe.
        assert_eq!(fa.len(), 4);
        assert_eq!(dn.len(), 6);
    }

    #[test]
    fn lowered_variant_of_maps_layer_discriminant() {
        // variant_of is a thin discriminant map; assert the program lengths it
        // would produce per the documented layer shapes.
        assert_eq!(lower_variant(Q35Variant::FullAttn).len(), 5);
        assert_eq!(lower_variant(Q35Variant::DeltaNet).len(), 7);
        assert_eq!(lower_variant(Q35Variant::DeltaNetMoe).len(), 6);
        assert_eq!(lower_variant(Q35Variant::FullAttnMoe).len(), 4);
    }

    #[test]
    fn hand_decode_does_not_reenter_lowered_stage_bridges() {
        let source = include_str!("decode_layers.rs");
        let hand_layers = source
            .split_once("// Final norm into scratch.tmp")
            .expect("hand decode final-norm boundary")
            .0;

        for bridge in [
            "qkvza_via_execute_steps(",
            "qkv_via_execute_steps(",
            "gate_up_via_execute_steps(",
            "kv_cache_attention_dispatch(",
        ] {
            assert!(
                !hand_layers.contains(bridge),
                "hand decode must not execute lowered bridge {bridge} in addition to its manual stage"
            );
        }

        assert_eq!(
            hand_layers.matches("Step::GemvResidual {").count(),
            1,
            "only the DeltaNet-MoE output projection uses direct dispatch in the hand path"
        );
    }

    #[test]
    fn f16_lm_head_mode_defaults_to_native() {
        assert_eq!(parse_f16_lm_head_mode(None), F16LmHeadMode::Native);
        assert_eq!(parse_f16_lm_head_mode(Some("auto")), F16LmHeadMode::Native);
        assert_eq!(parse_f16_lm_head_mode(Some("1")), F16LmHeadMode::Native);
        assert_eq!(
            parse_f16_lm_head_mode(Some("native")),
            F16LmHeadMode::Native
        );
        assert_eq!(parse_f16_lm_head_mode(Some("f16")), F16LmHeadMode::Native);
    }

    #[test]
    fn f16_lm_head_mode_allows_legacy_f32() {
        assert_eq!(parse_f16_lm_head_mode(Some("0")), F16LmHeadMode::F32);
        assert_eq!(parse_f16_lm_head_mode(Some("f32")), F16LmHeadMode::F32);
        assert_eq!(parse_f16_lm_head_mode(Some("fp32")), F16LmHeadMode::F32);
        assert_eq!(parse_f16_lm_head_mode(Some("legacy")), F16LmHeadMode::F32);
    }

    #[test]
    fn f16_lm_head_mode_unknown_falls_back_to_native() {
        assert_eq!(
            parse_f16_lm_head_mode(Some("surprise")),
            F16LmHeadMode::Native
        );
    }

    #[test]
    fn bf16_weight_load_mode_defaults_to_auto() {
        assert_eq!(parse_bf16_weight_load_mode(None), Bf16WeightLoadMode::Auto);
        assert_eq!(
            parse_bf16_weight_load_mode(Some("native")),
            Bf16WeightLoadMode::Native
        );
        assert_eq!(
            parse_bf16_weight_load_mode(Some("bf16")),
            Bf16WeightLoadMode::Native
        );
        assert_eq!(
            parse_bf16_weight_load_mode(Some("surprise")),
            Bf16WeightLoadMode::Auto
        );
    }

    #[test]
    fn bf16_weight_load_mode_auto_is_arch_aware() {
        assert_eq!(
            resolve_bf16_weight_load_mode(Bf16WeightLoadMode::Auto, "gfx1151"),
            Bf16WeightLoadMode::Native
        );
        assert_eq!(
            resolve_bf16_weight_load_mode(Bf16WeightLoadMode::Auto, "gfx1201"),
            Bf16WeightLoadMode::Native
        );
        assert_eq!(
            resolve_bf16_weight_load_mode(Bf16WeightLoadMode::Auto, "gfx906"),
            Bf16WeightLoadMode::F16
        );
        assert_eq!(
            resolve_bf16_weight_load_mode(Bf16WeightLoadMode::Auto, "gfx1030"),
            Bf16WeightLoadMode::F16
        );
    }

    #[test]
    fn bf16_weight_load_mode_allows_f16_downgrade_override() {
        assert_eq!(
            parse_bf16_weight_load_mode(Some("f16")),
            Bf16WeightLoadMode::F16
        );
        assert_eq!(
            parse_bf16_weight_load_mode(Some("fp16")),
            Bf16WeightLoadMode::F16
        );
        assert_eq!(
            resolve_bf16_weight_load_mode(Bf16WeightLoadMode::F16, "gfx1151"),
            Bf16WeightLoadMode::F16
        );
    }

    #[test]
    fn bf16_to_f16_downgrade_preserves_byte_width() {
        let bf16 = [0x80, 0x3f, 0x00, 0x40]; // 1.0, 2.0 in BF16 LE
        let f16 = bf16_bytes_to_f16_bytes(&bf16);
        assert_eq!(f16.len(), bf16.len());
        assert_eq!(f16, vec![0x00, 0x3c, 0x00, 0x40]);
    }

    #[test]
    fn bf16_weight_load_mode_allows_debug_f32_expansion() {
        assert_eq!(
            parse_bf16_weight_load_mode(Some("0")),
            Bf16WeightLoadMode::F32
        );
        assert_eq!(
            parse_bf16_weight_load_mode(Some("f32")),
            Bf16WeightLoadMode::F32
        );
        assert_eq!(
            parse_bf16_weight_load_mode(Some("fp32")),
            Bf16WeightLoadMode::F32
        );
        assert_eq!(
            parse_bf16_weight_load_mode(Some("legacy")),
            Bf16WeightLoadMode::F32
        );
    }

    #[test]
    fn paro_batched_admit_defaults_off_and_allows_opt_in() {
        // PARO batched prefill is default-OFF (the path has a coherence/echo bug;
        // per-token fallback is correct) — opt in via HIPFIRE_PARO_BATCHED=1.
        // `paro_batched_admit_enabled_from_env` is `value == Some("1")`, so only
        // the exact string "1" enables it; everything else (incl. None) is off.
        assert!(!paro_batched_admit_enabled_from_env(None));
        assert!(paro_batched_admit_enabled_from_env(Some("1")));
        assert!(!paro_batched_admit_enabled_from_env(Some("surprise")));
        assert!(!paro_batched_admit_enabled_from_env(Some("0")));
    }

    // ── Qwen3.5 dispatch: is_batchable_la ────────────────────────

    /// The Qwen3.5-specific copy admits more dtypes than the runtime copy
    /// (ParoQ4G128, F32, Lloyd variants).

    const BATCHABLE_ARCHS: &[&str] = &[
        "gfx900", "gfx906", "gfx908", "gfx940", "gfx941", "gfx942", "gfx1010", "gfx1011",
        "gfx1012", "gfx1013", "gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102",
        "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201",
    ];

    const WMMA_ARCHS: &[&str] = &[
        "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200",
        "gfx1201",
    ];

    const GFX10_SCALAR_ARCHS: &[&str] = &[
        "gfx1010", "gfx1011", "gfx1012", "gfx1013", "gfx1030", "gfx1031", "gfx1032",
    ];

    const NO_WMMA_ARCHS: &[&str] = &["gfx900", "gfx906", "gfx908", "gfx940", "gfx941", "gfx942"];

    /// Compact-resident Opus is the one dtype whose admission is the CALLER's
    /// decision. It has GEMM arms in the dense prefill chain but no writer for
    /// the per-position state a spec-decode forward also exports (GDN tape,
    /// hidden ring buffer), and answering "yes" to both questions at once took
    /// DFlash2's accept_rate to 0.000.
    #[test]
    fn qwen35_compact_batches_only_when_the_caller_allows_it() {
        for &arch in BATCHABLE_ARCHS {
            assert!(
                is_batchable_la(DType::OqCompactG256, arch, true),
                "compact should batch an ordinary prefill on {arch}"
            );
            assert!(
                !is_batchable_la(DType::OqCompactG256, arch, false),
                "compact must decline when the forward exports state on {arch}"
            );
            // Every other admitted dtype is unconditional — the flag must not
            // accidentally gate them.
            assert!(
                is_batchable_la(DType::MQ4G256, arch, false),
                "MQ4G256 must stay unconditional on {arch}"
            );
        }
    }

    #[test]
    fn qwen35_is_batchable_la_always_ok() {
        for &arch in BATCHABLE_ARCHS {
            assert!(
                is_batchable_la(DType::MQ4G256, arch, false),
                "MQ4G256 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::HFQ4G256, arch, false),
                "HFQ4G256 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::MQ6G256, arch, false),
                "MQ6G256 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::HFQ6G256, arch, false),
                "HFQ6G256 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::Q8_0, arch, false),
                "Q8_0 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::ParoQ4G128, arch, false),
                "ParoQ4G128 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::F32, arch, false),
                "F32 should batch on {arch}"
            );
        }
    }

    #[test]
    fn qwen35_is_batchable_la_mq3_wmma_and_gfx10_scalar() {
        for &arch in WMMA_ARCHS {
            assert!(
                is_batchable_la(DType::MQ3G256, arch, false),
                "MQ3G256 should batch on {arch} (WMMA)"
            );
        }
        for &arch in GFX10_SCALAR_ARCHS {
            assert!(
                is_batchable_la(DType::MQ3G256, arch, false),
                "MQ3G256 should batch on {arch} (scalar)"
            );
        }
        for &arch in NO_WMMA_ARCHS {
            assert!(
                !is_batchable_la(DType::MQ3G256, arch, false),
                "MQ3G256 must fall back on {arch}"
            );
        }
    }

    #[test]
    fn qwen35_is_batchable_la_fp4_only_on_wmma() {
        for &arch in WMMA_ARCHS {
            assert!(
                is_batchable_la(DType::HFP4G32, arch, false),
                "HFP4G32 should batch on {arch}"
            );
            assert!(
                is_batchable_la(DType::MFP4G32, arch, false),
                "MFP4G32 should batch on {arch}"
            );
        }
        for &arch in NO_WMMA_ARCHS {
            assert!(
                !is_batchable_la(DType::HFP4G32, arch, false),
                "HFP4G32 must fall back on {arch}"
            );
            assert!(
                !is_batchable_la(DType::MFP4G32, arch, false),
                "MFP4G32 must fall back on {arch}"
            );
        }
    }

    #[test]
    fn qwen35_is_batchable_la_lloyd_mq3_only_on_gfx11_with_opt_in_gfx12() {
        // gfx11 always admits Lloyd MQ3
        for &arch in &["gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151"] {
            assert!(
                is_batchable_la(DType::MQ3G256Lloyd, arch, false),
                "MQ3G256Lloyd should batch on {arch}"
            );
            // Lloyd MQ4 has no batched prefill arm: never admitted.
            assert!(
                !is_batchable_la(DType::MQ4G256Lloyd, arch, false),
                "MQ4G256Lloyd must not batch on {arch}"
            );
        }
        // gfx1152 not in admit list
        assert!(
            !is_batchable_la(DType::MQ3G256Lloyd, "gfx1152", false),
            "gfx1152 should NOT admit Lloyd MQ3"
        );
        assert!(
            !is_batchable_la(DType::MQ4G256Lloyd, "gfx1152", false),
            "gfx1152 should NOT admit Lloyd MQ4"
        );
        // gfx12 requires env gate
        assert!(
            !is_batchable_la(DType::MQ3G256Lloyd, "gfx1200", false),
            "gfx1200 without HIPFIRE_LLOYD_GFX12=1"
        );
        assert!(
            !is_batchable_la(DType::MQ4G256Lloyd, "gfx1200", false),
            "gfx1200 without HIPFIRE_LLOYD_GFX12=1"
        );
    }

    #[test]
    fn qwen35_is_batchable_la_unsupported_dtypes() {
        for &arch in WMMA_ARCHS {
            assert!(
                !is_batchable_la(DType::Q4K, arch, false),
                "Q4K must fall back"
            );
            assert!(
                !is_batchable_la(DType::Q6K, arch, false),
                "Q6K must fall back"
            );
            assert!(
                !is_batchable_la(DType::Q4F16G64, arch, false),
                "Q4F16G64 must fall back"
            );
            assert!(
                !is_batchable_la(DType::Q4F16G32, arch, false),
                "Q4F16G32 must fall back"
            );
            assert!(
                !is_batchable_la(DType::MQ2G256, arch, false),
                "MQ2G256 must fall back"
            );
            assert!(
                !is_batchable_la(DType::MQ8G256, arch, false),
                "MQ8G256 must fall back"
            );
            assert!(
                !is_batchable_la(DType::HFQ2G256, arch, false),
                "HFQ2G256 must fall back"
            );
        }
    }

    // ── Qwen3.5 MoE dispatch predicates ──────────────────────────

    #[test]
    fn moe_ffn_has_mq3_detects_mq3_in_experts() {
        // Build a minimal MoeFfnWeights with MQ3 dtypes
        let _mq3_dt = DType::MQ3G256;
        let _batchable_dt = DType::MQ4G256;
        // Use default F32 as fallback
        // MoeFfnWeights requires GPU-backed tensors; predicate is tested at DType level.
    }

    #[test]
    fn dense_prefill_mq6_and_hfq6_are_batchable_in_qwen35() {
        for arch in [
            "gfx900", "gfx906", "gfx1010", "gfx1030", "gfx1100", "gfx1151", "gfx1200", "gfx1201",
            "gfx942",
        ] {
            assert!(
                is_batchable_la(DType::MQ6G256, arch, false),
                "MQ6 dense prefill should route through the HFQ6 batched family on {arch}"
            );
            assert!(
                is_batchable_la(DType::HFQ6G256, arch, false),
                "HFQ6 dense prefill should stay batchable on {arch}"
            );
        }
    }

    /// gfx1151 is in this list now, not excluded from it.
    ///
    /// The BUG-001 guard that kept BF16 dense prefill off gfx1151's batched
    /// projection path was retired in `22d0d2825`, with the measurement in the
    /// comment on `is_batchable_la`: prefill 58.5 -> 1646.3 tok/s, PPL 24.0318
    /// -> 24.0551, top-1 argmax agreeing at 99.36%, no layer-0 garbage. The
    /// assertion that gfx1151 must NOT be batchable outlived the guard it was
    /// written to protect and had been failing CI ever since.
    #[test]
    fn dense_prefill_bf16_is_batchable_in_qwen35() {
        // gfx1151 is in this list deliberately. The BUG-001 guard that used to
        // exclude it was removed with measured justification (see the BF16 arm of
        // `is_batchable_la`): prefill 58.5 -> 1646.3 tok/s, PPL 24.0318 -> 24.0551,
        // top-1 argmax agreeing at 99.36%. This test still asserted the old guard
        // and so was red on every arch after that change landed.
        for arch in [
            "gfx900", "gfx906", "gfx1010", "gfx1030", "gfx1100", "gfx1151", "gfx1200", "gfx1201",
            "gfx942",
        ] {
            assert!(
                is_batchable_la(DType::BF16, arch, false),
                "BF16 dense prefill must stay on the batched BF16 WMMA-capable path on {arch}"
            );
        }
    }

    #[test]
    fn dense_session_prefill_batch_shape_accepts_independent_rows() {
        let shape = validate_dense_prefill_session_batch_shape(
            &[
                DensePrefillSessionBatchRowShape {
                    tokens: 3,
                    logits_numel: 151_936,
                },
                DensePrefillSessionBatchRowShape {
                    tokens: 5,
                    logits_numel: 151_936,
                },
            ],
            8,
        )
        .expect("valid dense session batch shape");
        assert_eq!(
            shape,
            DensePrefillSessionBatchShape {
                sessions: 2,
                total_tokens: 8,
                max_tokens_per_session: 5,
            }
        );
    }

    #[test]
    fn dense_session_prefill_batch_shape_rejects_non_batchable_shapes() {
        let one_row = validate_dense_prefill_session_batch_shape(
            &[DensePrefillSessionBatchRowShape {
                tokens: 3,
                logits_numel: 151_936,
            }],
            8,
        )
        .unwrap_err();
        assert!(one_row.contains("at least two independent sessions"));

        let empty_tokens = validate_dense_prefill_session_batch_shape(
            &[
                DensePrefillSessionBatchRowShape {
                    tokens: 0,
                    logits_numel: 151_936,
                },
                DensePrefillSessionBatchRowShape {
                    tokens: 1,
                    logits_numel: 151_936,
                },
            ],
            8,
        )
        .unwrap_err();
        assert!(empty_tokens.contains("empty token slice"));

        let too_wide = validate_dense_prefill_session_batch_shape(
            &[
                DensePrefillSessionBatchRowShape {
                    tokens: 9,
                    logits_numel: 151_936,
                },
                DensePrefillSessionBatchRowShape {
                    tokens: 1,
                    logits_numel: 151_936,
                },
            ],
            8,
        )
        .unwrap_err();
        assert!(too_wide.contains("exceeding PrefillBatchScratch max_batch=8"));

        let empty_logits = validate_dense_prefill_session_batch_shape(
            &[
                DensePrefillSessionBatchRowShape {
                    tokens: 3,
                    logits_numel: 0,
                },
                DensePrefillSessionBatchRowShape {
                    tokens: 1,
                    logits_numel: 151_936,
                },
            ],
            8,
        )
        .unwrap_err();
        assert!(empty_logits.contains("empty logits tensor"));
    }

    #[test]
    fn dense_session_prefill_state_signatures_must_match() {
        let q8 = DensePrefillSessionBatchStateSignature {
            kv_physical_cap: 512,
            kv_compact_offset: 0,
            kv_quantized: true,
            kv_quant_q8: true,
            kv_quant_kvarn: false,
            kv_quant_asym2: false,
            kv_quant_asym3: false,
            kv_quant_asym4: false,
            kv_quant_fwht: false,
            dn_quant: StateQuant::FP32,
        };
        validate_dense_prefill_session_batch_state_signatures(&[q8, q8])
            .expect("matching signatures are batchable");

        // Sessions sized to their own prompt + max_tokens still batch together.
        let mut different_cap = q8;
        different_cap.kv_physical_cap = 1152;
        validate_dense_prefill_session_batch_state_signatures(&[q8, different_cap])
            .expect("capacity is per session, not a batch property");

        let mut different_compact_offset = q8;
        different_compact_offset.kv_compact_offset = 16;
        let err =
            validate_dense_prefill_session_batch_state_signatures(&[q8, different_compact_offset])
                .unwrap_err();
        assert!(err.contains("incompatible KV/DeltaNet state signature"));

        let mut different_dn_quant = q8;
        // A genuinely different precision. Was Q8-vs-FP32; with Q8 removed the
        // mismatch has to be expressed as FP32-vs-FP16, or the two halves are
        // identical and the test asserts nothing.
        different_dn_quant.dn_quant = StateQuant::FP16;
        let err = validate_dense_prefill_session_batch_state_signatures(&[q8, different_dn_quant])
            .unwrap_err();
        assert!(err.contains("incompatible KV/DeltaNet state signature"));
    }

    #[test]
    fn dense_session_prefill_state_route_shapes_must_match() {
        let shape = DensePrefillSessionStateRouteShape {
            kv_k_layers: 12,
            kv_v_layers: 12,
            dn_s_layers: 16,
            dn_scale_layers: 16,
            dn_conv_layers: 16,
        };
        validate_dense_prefill_session_state_route_shapes(&[shape, shape], 2)
            .expect("matching route shapes are batchable");

        let wrong_count =
            validate_dense_prefill_session_state_route_shapes(&[shape, shape], 3).unwrap_err();
        assert!(wrong_count.contains("expected 3"));

        let mut missing_kv = shape;
        missing_kv.kv_k_layers = 0;
        let err = validate_dense_prefill_session_state_route_shapes(&[missing_kv, missing_kv], 2)
            .unwrap_err();
        assert!(err.contains("incomplete KV/DeltaNet route shape"));

        let mut mismatched_kv = shape;
        mismatched_kv.kv_v_layers = 11;
        let err =
            validate_dense_prefill_session_state_route_shapes(&[mismatched_kv, mismatched_kv], 2)
                .unwrap_err();
        assert!(err.contains("mismatched KV K/V layers"));

        let mut mismatched_delta = shape;
        mismatched_delta.dn_conv_layers = 15;
        let err = validate_dense_prefill_session_state_route_shapes(
            &[mismatched_delta, mismatched_delta],
            2,
        )
        .unwrap_err();
        assert!(err.contains("mismatched DeltaNet S/conv layers"));

        let mut incompatible = shape;
        incompatible.dn_s_layers = 15;
        incompatible.dn_scale_layers = 15;
        incompatible.dn_conv_layers = 15;
        let err = validate_dense_prefill_session_state_route_shapes(&[shape, incompatible], 2)
            .unwrap_err();
        assert!(err.contains("incompatible state route shape"));
    }

    #[test]
    fn dense_session_prefill_state_route_shape_matches_qwen35_config() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let expected = expected_dense_prefill_session_state_route_shape(&config);
        assert_eq!(
            expected,
            DensePrefillSessionStateRouteShape {
                kv_k_layers: 4,
                kv_v_layers: 4,
                dn_s_layers: 2,
                dn_scale_layers: 2,
                dn_conv_layers: 2,
            }
        );
        validate_dense_prefill_session_state_route_shapes_for_config(
            &[expected, expected],
            &config,
        )
        .expect("matching model route shapes are valid");

        let mut wrong = expected;
        wrong.kv_k_layers = 2;
        let err = validate_dense_prefill_session_state_route_shapes_for_config(
            &[expected, wrong],
            &config,
        )
        .unwrap_err();
        assert!(err.contains("incompatible state route shape"));

        let mut matching_but_wrong_for_model = expected;
        matching_but_wrong_for_model.dn_s_layers = 1;
        matching_but_wrong_for_model.dn_scale_layers = 1;
        matching_but_wrong_for_model.dn_conv_layers = 1;
        let err = validate_dense_prefill_session_state_route_shapes_for_config(
            &[matching_but_wrong_for_model, matching_but_wrong_for_model],
            &config,
        )
        .unwrap_err();
        assert!(err.contains("expected model shape"));
    }

    #[test]
    fn dense_session_prefill_rounds_are_round_major_with_independent_positions() {
        let rounds = build_dense_prefill_session_batch_rounds(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11, 12],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[30, 31],
                    start_pos: 2,
                },
            ],
            8,
        )
        .expect("valid dense session rounds");

        assert_eq!(rounds.len(), 3);
        assert_eq!(
            rounds[0].rows,
            vec![
                DensePrefillSessionBatchRoundRow {
                    session_index: 0,
                    token_index: 0,
                    token: 10,
                    position: 4,
                },
                DensePrefillSessionBatchRoundRow {
                    session_index: 1,
                    token_index: 0,
                    token: 20,
                    position: 9,
                },
                DensePrefillSessionBatchRoundRow {
                    session_index: 2,
                    token_index: 0,
                    token: 30,
                    position: 2,
                },
            ]
        );
        assert_eq!(
            rounds[1].rows,
            vec![
                DensePrefillSessionBatchRoundRow {
                    session_index: 0,
                    token_index: 1,
                    token: 11,
                    position: 5,
                },
                DensePrefillSessionBatchRoundRow {
                    session_index: 2,
                    token_index: 1,
                    token: 31,
                    position: 3,
                },
            ]
        );
        assert_eq!(
            rounds[2].rows,
            vec![DensePrefillSessionBatchRoundRow {
                session_index: 0,
                token_index: 2,
                token: 12,
                position: 6,
            }]
        );
    }

    #[test]
    fn dense_session_prefill_rounds_reject_non_batchable_inputs() {
        let one_row = build_dense_prefill_session_batch_rounds(
            &[DensePrefillSessionBatchInput {
                tokens: &[10],
                start_pos: 0,
            }],
            8,
        )
        .unwrap_err();
        assert!(one_row.contains("at least two independent sessions"));

        let too_many = build_dense_prefill_session_batch_rounds(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[1],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[2],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[3],
                    start_pos: 0,
                },
            ],
            2,
        )
        .unwrap_err();
        assert!(too_many.contains("exceeding PrefillBatchScratch max_batch=2"));

        let empty = build_dense_prefill_session_batch_rounds(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[2],
                    start_pos: 0,
                },
            ],
            8,
        )
        .unwrap_err();
        assert!(empty.contains("empty token slice"));
    }

    #[test]
    fn dense_session_prefill_execution_plan_marks_multi_state_rounds() {
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11, 12],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[30, 31],
                    start_pos: 2,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");

        assert_eq!(plan.total_rows, 6);
        assert_eq!(plan.max_rows_per_round, 3);
        assert_eq!(plan.multi_state_rounds, 2);
        // The ragged tail (round 2: session 0 alone) runs fused with the rest.
        assert_eq!(plan.multi_state_prefix_rounds, 3);
        assert_eq!(plan.multi_state_prefix_rows, 6);
        assert_eq!(plan.rounds.len(), 3);
        assert_eq!(plan.rounds[0].rows.len(), 3);
        assert_eq!(plan.rounds[1].rows.len(), 2);
        assert_eq!(plan.rounds[2].rows.len(), 1);
        assert_eq!(
            plan.state_routes,
            vec![
                DensePrefillSessionBatchRoundStateRoute::MultiSession {
                    session_indices: vec![0, 1, 2],
                },
                DensePrefillSessionBatchRoundStateRoute::MultiSession {
                    session_indices: vec![0, 2],
                },
                DensePrefillSessionBatchRoundStateRoute::SingleSession { session_index: 0 },
            ]
        );
    }

    #[test]
    fn dense_session_prefill_execution_plan_has_no_tail_for_equal_lengths() {
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20, 21],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");

        assert_eq!(plan.total_rows, 4);
        assert_eq!(plan.max_rows_per_round, 2);
        assert_eq!(plan.multi_state_rounds, 2);
        assert_eq!(plan.multi_state_prefix_rounds, 2);
        assert_eq!(plan.multi_state_prefix_rows, 4);
        assert_eq!(
            plan.state_routes,
            vec![
                DensePrefillSessionBatchRoundStateRoute::MultiSession {
                    session_indices: vec![0, 1],
                },
                DensePrefillSessionBatchRoundStateRoute::MultiSession {
                    session_indices: vec![0, 1],
                },
            ]
        );
    }

    #[test]
    fn calibration_session_plan_keeps_singletons_and_ragged_tail_in_row_order() {
        let single = build_calibration_session_batch_execution_plan(
            &[DensePrefillSessionBatchInput {
                tokens: &[10, 11],
                start_pos: 4,
            }],
            8,
        )
        .expect("single calibration session is a valid microbatch");
        assert_eq!(single.total_rows, 2);
        assert_eq!(single.multi_state_prefix_rounds, 2);
        assert_eq!(single.multi_state_prefix_rows, 2);

        let ragged = build_calibration_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11, 12],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[30, 31],
                    start_pos: 2,
                },
            ],
            8,
        )
        .expect("ragged calibration sessions are valid");
        assert_eq!(ragged.total_rows, 6);
        assert_eq!(ragged.multi_state_prefix_rounds, 3);
        assert_eq!(ragged.multi_state_prefix_rows, 6);
        let route_shape = DensePrefillSessionStateRouteShape {
            kv_k_layers: 1,
            kv_v_layers: 1,
            dn_s_layers: 0,
            dn_scale_layers: 0,
            dn_conv_layers: 0,
        };
        let tables = dense_prefill_session_batch_pointer_table_plan(&ragged, route_shape, 3, 0);
        assert_eq!(
            tables
                .prefix_rows
                .iter()
                .map(|row| (row.session_index, row.position))
                .collect::<Vec<_>>(),
            vec![(0, 4), (1, 9), (2, 2), (0, 5), (2, 3), (0, 6)]
        );
    }

    #[test]
    fn dense_session_fused_prefix_contract_accepts_dense_fp32_state() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 0,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let signatures = vec![
            DensePrefillSessionBatchStateSignature {
                kv_physical_cap: 512,
                kv_compact_offset: 0,
                kv_quantized: false,
                kv_quant_q8: false,
                kv_quant_kvarn: false,
                kv_quant_asym2: false,
                kv_quant_asym3: false,
                kv_quant_asym4: false,
                kv_quant_fwht: false,
                dn_quant: StateQuant::FP32,
            },
            DensePrefillSessionBatchStateSignature {
                kv_physical_cap: 512,
                kv_compact_offset: 0,
                kv_quantized: false,
                kv_quant_q8: false,
                kv_quant_kvarn: false,
                kv_quant_asym2: false,
                kv_quant_asym3: false,
                kv_quant_asym4: false,
                kv_quant_fwht: false,
                dn_quant: StateQuant::FP32,
            },
        ];

        validate_dense_prefill_session_batch_fused_prefix_full_precision_contract(
            &config,
            &signatures,
            &plan,
            false,
        )
        .expect("dense FP32-state prefix should be eligible");
    }

    #[test]
    fn dense_session_fused_prefix_contract_rejects_moe_and_quantized_state() {
        let mut moe_config = test_qwen35_config_with_layers(vec![LayerType::LinearAttention]);
        moe_config.num_experts = 128;
        moe_config.has_shared_expert = true;
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 0,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let fp32_sig = DensePrefillSessionBatchStateSignature {
            kv_physical_cap: 512,
            kv_compact_offset: 0,
            kv_quantized: false,
            kv_quant_q8: false,
            kv_quant_kvarn: false,
            kv_quant_asym2: false,
            kv_quant_asym3: false,
            kv_quant_asym4: false,
            kv_quant_fwht: false,
            dn_quant: StateQuant::FP32,
        };

        let moe_err = validate_dense_prefill_session_batch_fused_prefix_full_precision_contract(
            &moe_config,
            &[fp32_sig, fp32_sig],
            &plan,
            false,
        )
        .unwrap_err();
        assert!(moe_err.contains("dense Qwen35 only"));

        let compacted = DensePrefillSessionBatchStateSignature {
            kv_compact_offset: 8,
            ..fp32_sig
        };
        let compact_err =
            validate_dense_prefill_session_batch_fused_prefix_full_precision_contract(
                &test_qwen35_config_with_layers(vec![LayerType::LinearAttention]),
                &[compacted, compacted],
                &plan,
                false,
            )
            .unwrap_err();
        assert!(compact_err.contains("compacted KV offset"));

        // The "quantized DeltaNet state is rejected" case is GONE, and not
        // because the check was dropped: Q8/Q4 no longer exist as StateQuant
        // variants, so an invalid state cannot be constructed to test with.
        // The type system now enforces what this runtime check used to — a
        // strictly stronger guarantee, and the reason there is nothing left to
        // assert here.
    }

    #[test]
    fn grouped_moe_session_fused_prefix_contract_accepts_q8_and_fp32_delta_state() {
        let mut config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        config.num_experts = 256;
        config.num_experts_per_tok = 8;
        config.has_shared_expert = true;
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 0,
                },
            ],
            8,
        )
        .expect("valid session execution plan");
        let q8_sig = DensePrefillSessionBatchStateSignature {
            kv_physical_cap: 512,
            kv_compact_offset: 0,
            kv_quantized: true,
            kv_quant_q8: true,
            kv_quant_kvarn: false,
            kv_quant_asym2: false,
            kv_quant_asym3: false,
            kv_quant_asym4: false,
            kv_quant_fwht: false,
            dn_quant: StateQuant::FP32,
        };

        validate_grouped_moe_prefill_session_batch_state_contract(
            &config,
            &[q8_sig, q8_sig],
            &plan,
            "gfx1151",
            false,
        )
        .expect("A3B MQ4 control path uses grouped MoE with Q8 state");

        let fp32_sig = DensePrefillSessionBatchStateSignature {
            dn_quant: StateQuant::FP32,
            ..q8_sig
        };
        validate_grouped_moe_prefill_session_batch_state_contract(
            &config,
            &[fp32_sig, fp32_sig],
            &plan,
            "gfx1151",
            false,
        )
        .expect("grouped MoE uses its routed FP32 DeltaNet branch when sessions require it");

        // KVarN is admitted ONLY when the caller opts in. Both directions matter:
        // rejecting it while the port is gated off is what keeps KVarN KV out of
        // the Q8 kernel, and that mis-route is silent corruption rather than an
        // error, so it is asserted rather than assumed.
        let kvarn_sig = DensePrefillSessionBatchStateSignature {
            kv_quant_q8: false,
            kv_quant_kvarn: true,
            ..q8_sig
        };
        let err = validate_grouped_moe_prefill_session_batch_state_contract(
            &config,
            &[kvarn_sig, kvarn_sig],
            &plan,
            "gfx1151",
            false,
        )
        .expect_err("KVarN must be refused while the fused KVarN batch is gated off");
        assert!(err.contains("must use Q8"), "unexpected error: {err}");

        validate_grouped_moe_prefill_session_batch_state_contract(
            &config,
            &[kvarn_sig, kvarn_sig],
            &plan,
            "gfx1151",
            true,
        )
        .expect("KVarN is admitted once the caller opts in");

        // Opting in must not smuggle in the modes that were never supported —
        // the asym/fwht rejection is independent of the KVarN widening.
        let asym_sig = DensePrefillSessionBatchStateSignature {
            kv_quant_q8: false,
            kv_quant_kvarn: false,
            kv_quant_asym3: true,
            ..q8_sig
        };
        validate_grouped_moe_prefill_session_batch_state_contract(
            &config,
            &[asym_sig, asym_sig],
            &plan,
            "gfx1151",
            true,
        )
        .expect_err("allow_kvarn must not admit asym3");
    }

    #[test]
    fn grouped_moe_session_fused_prefix_contract_rejects_wrong_model_or_state() {
        let mut moe_config = test_qwen35_config_with_layers(vec![LayerType::LinearAttention]);
        moe_config.num_experts = 256;
        moe_config.num_experts_per_tok = 8;
        moe_config.has_shared_expert = true;
        let dense_config = test_qwen35_config_with_layers(vec![LayerType::LinearAttention]);
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10],
                    start_pos: 0,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 0,
                },
            ],
            8,
        )
        .expect("valid session execution plan");
        let q8_sig = DensePrefillSessionBatchStateSignature {
            kv_physical_cap: 512,
            kv_compact_offset: 0,
            kv_quantized: true,
            kv_quant_q8: true,
            kv_quant_kvarn: false,
            kv_quant_asym2: false,
            kv_quant_asym3: false,
            kv_quant_asym4: false,
            kv_quant_fwht: false,
            dn_quant: StateQuant::FP32,
        };

        let dense_err = validate_grouped_moe_prefill_session_batch_state_contract(
            &dense_config,
            &[q8_sig, q8_sig],
            &plan,
            "gfx1151",
            false,
        )
        .unwrap_err();
        assert!(dense_err.contains("requires Qwen35 MoE/A3B weights"));

        let fp32_kv = DensePrefillSessionBatchStateSignature {
            kv_quantized: false,
            kv_quant_q8: false,
            kv_quant_kvarn: false,
            dn_quant: StateQuant::FP32,
            ..q8_sig
        };
        let fp32_err = validate_grouped_moe_prefill_session_batch_state_contract(
            &moe_config,
            &[fp32_kv, fp32_kv],
            &plan,
            "gfx1151",
            false,
        )
        .unwrap_err();
        assert!(fp32_err.contains("must use Q8 KV state"));

        // Likewise: a quantized DeltaNet state is no longer representable,
        // so the arm that rejected it has nothing to reject. The KV-state
        // contract above still carries this test's weight.

        let asym_kv = DensePrefillSessionBatchStateSignature {
            kv_quant_asym3: true,
            ..q8_sig
        };
        let asym_err = validate_grouped_moe_prefill_session_batch_state_contract(
            &moe_config,
            &[asym_kv, asym_kv],
            &plan,
            "gfx1151",
            false,
        )
        .unwrap_err();
        assert!(asym_err.contains("unsupported KV quantization flags"));

        let arch_err = validate_grouped_moe_prefill_session_batch_state_contract(
            &moe_config,
            &[q8_sig, q8_sig],
            &plan,
            "gfx942",
            false,
        )
        .unwrap_err();
        assert!(arch_err.contains("requires an RDNA grouped-MoE target"));
    }

    #[test]
    fn dense_session_prefill_pointer_table_shape_sizes_prefix_tables() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11, 12],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[30, 31],
                    start_pos: 2,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");

        assert_eq!(
            dense_prefill_session_batch_pointer_table_shape(&plan, route_shape, 3, 0),
            DensePrefillSessionBatchPointerTableShape {
                sessions: 3,
                multi_state_prefix_rounds: 3,
                multi_state_prefix_rows: 6,
                max_rows_per_round: 3,
                kv_k_ptrs: 12,
                kv_v_ptrs: 12,
                kv_win_ptrs: 0,
                dn_s_ptrs: 6,
                dn_scale_ptrs: 6,
                dn_conv_ptrs: 6,
                logits_ptrs: 3,
                session_last_row_indices: 3,
                row_session_indices: 6,
                row_tokens: 6,
                row_positions: 6,
            }
        );
    }

    #[test]
    fn dense_session_prefill_pointer_table_plan_maps_slots_to_sessions_and_rows() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11, 12],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[30, 31],
                    start_pos: 2,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let tables = dense_prefill_session_batch_pointer_table_plan(&plan, route_shape, 3, 0);

        assert_eq!(tables.kv_layer_slots.len(), 12);
        assert_eq!(
            tables.kv_layer_slots[7],
            DensePrefillSessionBatchLayerPointerSlot {
                session_index: 1,
                layer_index: 3,
            }
        );
        assert_eq!(tables.dn_layer_slots.len(), 6);
        assert_eq!(
            tables.dn_layer_slots[4],
            DensePrefillSessionBatchDeltaPointerSlot {
                session_index: 2,
                delta_layer_index: 0,
            }
        );
        assert_eq!(tables.logits_slots, vec![0, 1, 2]);
        assert_eq!(
            tables.prefix_rows,
            vec![
                DensePrefillSessionBatchPrefixRowSlot {
                    round_index: 0,
                    round_row_index: 0,
                    session_index: 0,
                    token_index: 0,
                    token: 10,
                    position: 4,
                },
                DensePrefillSessionBatchPrefixRowSlot {
                    round_index: 0,
                    round_row_index: 1,
                    session_index: 1,
                    token_index: 0,
                    token: 20,
                    position: 9,
                },
                DensePrefillSessionBatchPrefixRowSlot {
                    round_index: 0,
                    round_row_index: 2,
                    session_index: 2,
                    token_index: 0,
                    token: 30,
                    position: 2,
                },
                DensePrefillSessionBatchPrefixRowSlot {
                    round_index: 1,
                    round_row_index: 0,
                    session_index: 0,
                    token_index: 1,
                    token: 11,
                    position: 5,
                },
                DensePrefillSessionBatchPrefixRowSlot {
                    round_index: 1,
                    round_row_index: 1,
                    session_index: 2,
                    token_index: 1,
                    token: 31,
                    position: 3,
                },
                // The ragged tail: session 0 alone in round 2.
                DensePrefillSessionBatchPrefixRowSlot {
                    round_index: 2,
                    round_row_index: 0,
                    session_index: 0,
                    token_index: 2,
                    token: 12,
                    position: 6,
                },
            ]
        );
        // Session 0 ends on its tail row (5), not on token 11 (3).
        assert_eq!(tables.session_last_row_indices, vec![5, 1, 4]);
        let (tokens, positions) =
            dense_prefill_session_batch_prefix_tokens_positions(&tables).unwrap();
        assert_eq!(tokens, vec![10, 20, 30, 11, 31, 12]);
        assert_eq!(positions, vec![4, 9, 2, 5, 3, 6]);
    }

    #[test]
    fn dense_session_prefill_prefix_metadata_rejects_bad_last_row() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let mut tables = dense_prefill_session_batch_pointer_table_plan(&plan, route_shape, 2, 0);

        tables.session_last_row_indices[0] = 1;
        let err = dense_prefill_session_batch_prefix_tokens_positions(&tables).unwrap_err();
        assert!(err.contains("last row 1 belongs to session 1"));

        tables.session_last_row_indices[0] = 9;
        let err = dense_prefill_session_batch_prefix_tokens_positions(&tables).unwrap_err();
        assert!(err.contains("last row 9 out of range"));
    }

    #[test]
    fn dense_session_prefill_host_pointer_tables_materialize_real_route_order() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let execution_plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10, 11],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let table_plan =
            dense_prefill_session_batch_pointer_table_plan(&execution_plan, route_shape, 2, 0);

        let s0_k = vec![
            fake_tensor(0x1000),
            fake_tensor(0x1001),
            fake_tensor(0x1002),
            fake_tensor(0x1003),
        ];
        let s0_v = vec![
            fake_tensor(0x2000),
            fake_tensor(0x2001),
            fake_tensor(0x2002),
            fake_tensor(0x2003),
        ];
        let s0_dn_s = vec![fake_tensor(0x3000), fake_tensor(0x3001)];
        let s0_dn_sc = vec![fake_tensor(0x4000), fake_tensor(0x4001)];
        let s0_dn_conv = vec![fake_tensor(0x5000), fake_tensor(0x5001)];
        let s0_logits = fake_tensor(0x6000);

        let s1_k = vec![
            fake_tensor(0x7000),
            fake_tensor(0x7001),
            fake_tensor(0x7002),
            fake_tensor(0x7003),
        ];
        let s1_v = vec![
            fake_tensor(0x8000),
            fake_tensor(0x8001),
            fake_tensor(0x8002),
            fake_tensor(0x8003),
        ];
        let s1_dn_s = vec![fake_tensor(0x9000), fake_tensor(0x9001)];
        let s1_dn_sc = vec![fake_tensor(0xA000), fake_tensor(0xA001)];
        let s1_dn_conv = vec![fake_tensor(0xB000), fake_tensor(0xB001)];
        let s1_logits = fake_tensor(0xC000);

        let routes = vec![
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s0_k,
                    v_gpu: &s0_v,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s0_dn_s,
                    s_scales: &s0_dn_sc,
                    conv_states: &s0_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s0_logits,
            },
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s1_k,
                    v_gpu: &s1_v,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s1_dn_s,
                    s_scales: &s1_dn_sc,
                    conv_states: &s1_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s1_logits,
            },
        ];

        let tables = dense_prefill_session_batch_host_pointer_tables(&table_plan, &routes)
            .expect("host pointer tables");

        assert_eq!(
            tables.kv_k_ptrs,
            vec![0x1000, 0x1001, 0x1002, 0x1003, 0x7000, 0x7001, 0x7002, 0x7003,]
        );
        assert_eq!(
            tables.kv_v_ptrs,
            vec![0x2000, 0x2001, 0x2002, 0x2003, 0x8000, 0x8001, 0x8002, 0x8003,]
        );
        assert_eq!(tables.dn_s_ptrs, vec![0x3000, 0x3001, 0x9000, 0x9001]);
        assert_eq!(tables.dn_scale_ptrs, vec![0x4000, 0x4001, 0xA000, 0xA001]);
        assert_eq!(tables.dn_conv_ptrs, vec![0x5000, 0x5001, 0xB000, 0xB001]);
        assert_eq!(tables.logits_ptrs, vec![0x6000, 0xC000]);
        // Session 0's ragged tail (token 11) is a row too, and its logits come
        // from it — the old plan dropped the row and read session 0's logits
        // off its FIRST prompt token (last-row index 0).
        assert_eq!(tables.session_last_row_indices, vec![2, 1]);
        assert_eq!(tables.row_session_indices, vec![0, 1, 0]);
        assert_eq!(tables.row_tokens, vec![10, 20, 11]);
        assert_eq!(tables.row_positions, vec![4, 9, 5]);
    }

    #[test]
    fn dense_session_prefill_host_pointer_tables_reject_missing_scale_route() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let execution_plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let table_plan =
            dense_prefill_session_batch_pointer_table_plan(&execution_plan, route_shape, 2, 0);

        let s0_k = vec![fake_tensor(0x1000), fake_tensor(0x1001)];
        let s0_v = vec![fake_tensor(0x2000), fake_tensor(0x2001)];
        let s0_dn_s = vec![fake_tensor(0x3000)];
        let s0_dn_conv = vec![fake_tensor(0x5000)];
        let s0_logits = fake_tensor(0x6000);

        let s1_k = vec![fake_tensor(0x7000), fake_tensor(0x7001)];
        let s1_v = vec![fake_tensor(0x8000), fake_tensor(0x8001)];
        let s1_dn_s = vec![fake_tensor(0x9000)];
        let s1_dn_sc = vec![fake_tensor(0xA000)];
        let s1_dn_conv = vec![fake_tensor(0xB000)];
        let s1_logits = fake_tensor(0xC000);

        let routes = vec![
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s0_k,
                    v_gpu: &s0_v,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s0_dn_s,
                    s_scales: &[],
                    conv_states: &s0_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s0_logits,
            },
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s1_k,
                    v_gpu: &s1_v,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s1_dn_s,
                    s_scales: &s1_dn_sc,
                    conv_states: &s1_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s1_logits,
            },
        ];

        let err =
            dense_prefill_session_batch_host_pointer_tables(&table_plan, &routes).unwrap_err();
        assert!(err.contains("DeltaNet scale slot references missing layer 0"));
    }

    /// A KVarN route that forgets its windows must fail loudly at table build.
    ///
    /// This is why the builder gates on `shape.kv_win_ptrs != 0` rather than on
    /// `k_window_gpu` being non-empty: gating on the slice would silently emit a
    /// SHORT table, and `kv_cache_write_kvarn_window_routed_batched` indexes it
    /// as `session * ptr_layer_stride + layer` with no bound to check against —
    /// so a short table is an out-of-bounds device read, not an error.
    #[test]
    fn dense_session_prefill_host_pointer_tables_reject_missing_kvarn_window_route() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let execution_plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        // kv_window_layers = n_layers → KVarN.
        let table_plan = dense_prefill_session_batch_pointer_table_plan(
            &execution_plan,
            route_shape,
            2,
            config.n_layers,
        );

        let s0_k = vec![fake_tensor(0x1000), fake_tensor(0x1001)];
        let s0_v = vec![fake_tensor(0x2000), fake_tensor(0x2001)];
        let s0_dn_s = vec![fake_tensor(0x3000)];
        let s0_dn_sc = vec![fake_tensor(0x4000)];
        let s0_dn_conv = vec![fake_tensor(0x5000)];
        let s0_logits = fake_tensor(0x6000);

        let s1_k = vec![fake_tensor(0x7000), fake_tensor(0x7001)];
        let s1_v = vec![fake_tensor(0x8000), fake_tensor(0x8001)];
        let s1_w = vec![fake_tensor(0xE000), fake_tensor(0xE001)];
        let s1_dn_s = vec![fake_tensor(0x9000)];
        let s1_dn_sc = vec![fake_tensor(0xA000)];
        let s1_dn_conv = vec![fake_tensor(0xB000)];
        let s1_logits = fake_tensor(0xC000);

        // Session 1 is complete; only session 0 is missing its windows, so the
        // error must name the window slot rather than the session count.
        let routes = vec![
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s0_k,
                    v_gpu: &s0_v,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s0_dn_s,
                    s_scales: &s0_dn_sc,
                    conv_states: &s0_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s0_logits,
            },
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s1_k,
                    v_gpu: &s1_v,
                    k_window_gpu: &s1_w,
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s1_dn_s,
                    s_scales: &s1_dn_sc,
                    conv_states: &s1_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s1_logits,
            },
        ];

        let err =
            dense_prefill_session_batch_host_pointer_tables(&table_plan, &routes).unwrap_err();
        assert!(
            err.contains("KVarN K-window slot references missing layer 0"),
            "unexpected error: {err}"
        );
    }

    /// The window table must be session-major and layer-ordered exactly like
    /// `kv_k_ptrs`, because both are indexed by the same
    /// `session * ptr_layer_stride + layer_index` expression in the kernels.
    /// A transposed table reads a real pointer belonging to the wrong layer,
    /// which produces plausible attention rather than a fault.
    #[test]
    fn dense_session_prefill_kvarn_window_table_is_session_major_like_k() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let execution_plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let table_plan = dense_prefill_session_batch_pointer_table_plan(
            &execution_plan,
            route_shape,
            2,
            config.n_layers,
        );

        let s0_k = vec![fake_tensor(0x1000), fake_tensor(0x1001)];
        let s0_v = vec![fake_tensor(0x2000), fake_tensor(0x2001)];
        let s0_w = vec![fake_tensor(0xD000), fake_tensor(0xD001)];
        let s0_dn_s = vec![fake_tensor(0x3000)];
        let s0_dn_sc = vec![fake_tensor(0x4000)];
        let s0_dn_conv = vec![fake_tensor(0x5000)];
        let s0_logits = fake_tensor(0x6000);

        let s1_k = vec![fake_tensor(0x7000), fake_tensor(0x7001)];
        let s1_v = vec![fake_tensor(0x8000), fake_tensor(0x8001)];
        let s1_w = vec![fake_tensor(0xE000), fake_tensor(0xE001)];
        let s1_dn_s = vec![fake_tensor(0x9000)];
        let s1_dn_sc = vec![fake_tensor(0xA000)];
        let s1_dn_conv = vec![fake_tensor(0xB000)];
        let s1_logits = fake_tensor(0xC000);

        let routes = vec![
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s0_k,
                    v_gpu: &s0_v,
                    k_window_gpu: &s0_w,
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s0_dn_s,
                    s_scales: &s0_dn_sc,
                    conv_states: &s0_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s0_logits,
            },
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &s1_k,
                    v_gpu: &s1_v,
                    k_window_gpu: &s1_w,
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &s1_dn_s,
                    s_scales: &s1_dn_sc,
                    conv_states: &s1_dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &s1_logits,
            },
        ];

        let tables = dense_prefill_session_batch_host_pointer_tables(&table_plan, &routes)
            .expect("KVarN window table builds when windows are supplied");
        assert_eq!(tables.kv_win_ptrs.len(), tables.kv_k_ptrs.len());
        assert_eq!(
            tables.kv_win_ptrs,
            vec![0xD000u64, 0xD001, 0xE000, 0xE001],
            "window table must be session-major, layer-ordered, like kv_k_ptrs"
        );
    }

    /// Non-KVarN modes keep the table absent, not zero-filled — a zero-filled
    /// table would be a null-pointer deref if anything ever dispatched against
    /// it, whereas an empty one fails the shape check first.
    #[test]
    fn dense_session_prefill_non_kvarn_leaves_the_window_table_empty() {
        let config = test_qwen35_config_with_layers(vec![
            LayerType::LinearAttention,
            LayerType::FullAttention,
        ]);
        let route_shape = expected_dense_prefill_session_state_route_shape(&config);
        let execution_plan = build_dense_prefill_session_batch_execution_plan(
            &[
                DensePrefillSessionBatchInput {
                    tokens: &[10],
                    start_pos: 4,
                },
                DensePrefillSessionBatchInput {
                    tokens: &[20],
                    start_pos: 9,
                },
            ],
            8,
        )
        .expect("valid dense session execution plan");
        let table_plan =
            dense_prefill_session_batch_pointer_table_plan(&execution_plan, route_shape, 2, 0);
        assert_eq!(table_plan.shape.kv_win_ptrs, 0);

        let k = vec![fake_tensor(0x1000), fake_tensor(0x1001)];
        let v = vec![fake_tensor(0x2000), fake_tensor(0x2001)];
        let dn_s = vec![fake_tensor(0x3000)];
        let dn_sc = vec![fake_tensor(0x4000)];
        let dn_conv = vec![fake_tensor(0x5000)];
        let logits = fake_tensor(0x6000);
        let k1 = vec![fake_tensor(0x7000), fake_tensor(0x7001)];
        let v1 = vec![fake_tensor(0x8000), fake_tensor(0x8001)];
        let dn_s1 = vec![fake_tensor(0x9000)];
        let dn_sc1 = vec![fake_tensor(0xA000)];
        let dn_conv1 = vec![fake_tensor(0xB000)];
        let logits1 = fake_tensor(0xC000);
        let routes = vec![
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &k,
                    v_gpu: &v,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &dn_s,
                    s_scales: &dn_sc,
                    conv_states: &dn_conv,
                    quant: StateQuant::FP32,
                },
                logits: &logits,
            },
            DensePrefillSessionStateRoute {
                kv: DensePrefillSessionKvStateRoute {
                    k_gpu: &k1,
                    v_gpu: &v1,
                    k_window_gpu: &[],
                    physical_cap: 512,
                    compact_offset: 0,
                },
                delta: DensePrefillSessionDeltaStateRoute {
                    s_matrices: &dn_s1,
                    s_scales: &dn_sc1,
                    conv_states: &dn_conv1,
                    quant: StateQuant::FP32,
                },
                logits: &logits1,
            },
        ];

        let tables = dense_prefill_session_batch_host_pointer_tables(&table_plan, &routes)
            .expect("non-KVarN table builds");
        assert!(tables.kv_win_ptrs.is_empty());
    }

    fn kvarn_row(session_index: usize, position: usize) -> DensePrefillSessionBatchPrefixRowSlot {
        DensePrefillSessionBatchPrefixRowSlot {
            round_index: 0,
            round_row_index: 0,
            session_index,
            token_index: 0,
            token: 1,
            position,
        }
    }

    /// No completed block → one segment covering everything, nothing to flush.
    #[test]
    fn kvarn_block_flushes_are_empty_when_no_block_completes() {
        let rows = vec![
            kvarn_row(0, 0),
            kvarn_row(1, 5),
            kvarn_row(0, 1),
            kvarn_row(1, 6),
        ];
        let (splits, flushes) = grouped_moe_prefill_session_batch_kvarn_block_flushes(&rows, 128);
        assert_eq!(splits, vec![4]);
        assert_eq!(flushes.len(), 1);
        assert!(flushes[0].is_empty());
    }

    /// A row landing on the last slot of a block must cut the launch right after
    /// itself, so the window is drained before that session writes slot 0 again.
    #[test]
    fn kvarn_block_flush_splits_immediately_after_a_completing_row() {
        let group = 128;
        let rows = vec![
            kvarn_row(0, 126),
            kvarn_row(1, 10),
            kvarn_row(0, 127), // completes session 0 block 0
            kvarn_row(0, 128), // would land in slot 0 — must be in a later segment
            kvarn_row(1, 11),
        ];
        let (splits, flushes) = grouped_moe_prefill_session_batch_kvarn_block_flushes(&rows, group);
        assert_eq!(splits, vec![3, 5]);
        assert_eq!(
            flushes[0],
            vec![KvarnBlockFlush {
                session_index: 0,
                block_index: 0
            }]
        );
        assert!(flushes[1].is_empty());
        // The wrapping row is strictly after the split that drains the window.
        assert!(
            splits[0] <= 3,
            "row at position 128 must not share a segment"
        );
    }

    /// Block index is the session's own ordinal, not a row ordinal — the flush
    /// writes `records[block_index]`, so an off-by-one here silently quantizes
    /// into the wrong block and corrupts history rather than failing.
    #[test]
    fn kvarn_block_flush_reports_the_session_block_ordinal() {
        let group = 128;
        let rows = vec![
            kvarn_row(2, 255),  // session 2, block 1
            kvarn_row(1, 1023), // session 1, block 7
        ];
        let (splits, flushes) = grouped_moe_prefill_session_batch_kvarn_block_flushes(&rows, group);
        assert_eq!(splits, vec![1, 2]);
        assert_eq!(flushes[0][0].block_index, 1);
        assert_eq!(flushes[0][0].session_index, 2);
        assert_eq!(flushes[1][0].block_index, 7);
        assert_eq!(flushes[1][0].session_index, 1);
    }

    /// Every row must belong to exactly one segment, for any group size — this
    /// is the property that makes the split list safe to drive a write loop.
    #[test]
    fn kvarn_block_flush_segments_partition_every_row() {
        for group in [4usize, 8, 128] {
            let rows: Vec<_> = (0..40)
                .map(|i| kvarn_row(i % 3, (i / 3) + (i % 3) * 7))
                .collect();
            let (splits, flushes) =
                grouped_moe_prefill_session_batch_kvarn_block_flushes(&rows, group);
            assert_eq!(splits.len(), flushes.len(), "group={group}");
            assert_eq!(*splits.last().unwrap(), rows.len(), "group={group}");
            let mut prev = 0usize;
            for &s in &splits {
                assert!(
                    s > prev,
                    "group={group}: split {s} must advance past {prev}"
                );
                prev = s;
            }
        }
    }

    /// Walk the splits exactly as the layer body does and assert the segments
    /// tile `[0, rows)` — contiguous, non-overlapping, nothing dropped. The loop
    /// writes `[seg_start, split)` per segment, so a gap silently skips a K row
    /// (attention then reads a stale window slot) and an overlap rewrites one.
    #[test]
    fn kvarn_segment_walk_tiles_the_batch_exactly() {
        for group in [4usize, 16, 128] {
            let rows: Vec<_> = (0..37)
                .map(|i| kvarn_row(i % 4, (i / 4) + (i % 4) * 5))
                .collect();
            let (splits, flushes) =
                grouped_moe_prefill_session_batch_kvarn_block_flushes(&rows, group);
            assert_eq!(splits.len(), flushes.len());

            let mut covered = vec![0usize; rows.len()];
            let mut seg_start = 0usize;
            for &split in &splits {
                assert!(split >= seg_start, "group={group}: splits must not regress");
                for slot in covered.iter_mut().take(split).skip(seg_start) {
                    *slot += 1;
                }
                seg_start = split;
            }
            assert_eq!(
                seg_start,
                rows.len(),
                "group={group}: last split must end the batch"
            );
            assert!(
                covered.iter().all(|&c| c == 1),
                "group={group}: every row must be written exactly once, got {covered:?}"
            );
        }
    }

    #[test]
    fn dense_session_prefill_pointer_table_indices_are_deterministic() {
        let shape = DensePrefillSessionBatchPointerTableShape {
            sessions: 3,
            multi_state_prefix_rounds: 2,
            multi_state_prefix_rows: 5,
            max_rows_per_round: 3,
            kv_k_ptrs: 12,
            kv_v_ptrs: 12,
            kv_win_ptrs: 0,
            dn_s_ptrs: 6,
            dn_scale_ptrs: 6,
            dn_conv_ptrs: 6,
            logits_ptrs: 3,
            session_last_row_indices: 3,
            row_session_indices: 5,
            row_tokens: 5,
            row_positions: 5,
        };

        assert_eq!(
            shape.index_for_session_layer(2, 3, 1).unwrap(),
            DensePrefillSessionBatchPointerTableIndex {
                kv_k_offset: 11,
                kv_v_offset: 11,
                dn_s_offset: 5,
                dn_scale_offset: 5,
                dn_conv_offset: 5,
                logits_offset: 2,
            }
        );
        assert_eq!(shape.index_for_prefix_row(4).unwrap(), (4, 4, 4));

        assert!(shape
            .index_for_session_layer(3, 0, 0)
            .unwrap_err()
            .contains("session_index 3 out of range"));
        assert!(shape
            .index_for_session_layer(0, 4, 0)
            .unwrap_err()
            .contains("kv_layer_index 4 out of range"));
        assert!(shape
            .index_for_session_layer(0, 0, 2)
            .unwrap_err()
            .contains("dn_layer_index 2 out of range"));
        assert!(shape
            .index_for_prefix_row(5)
            .unwrap_err()
            .contains("prefix_row_index 5 out of range"));
    }

    #[test]
    fn moe_prefill_paro_i8_env_policy_is_gfx1151_default_on_with_opt_out() {
        assert!(paro_moe_i8_enabled_for_arch_from_env("gfx1151", None));
        assert!(paro_moe_i8_enabled_for_arch_from_env("gfx1151", Some("1")));
        assert!(paro_moe_i8_enabled_for_arch_from_env(
            "gfx1151",
            Some("surprise")
        ));
        assert!(!paro_moe_i8_enabled_for_arch_from_env("gfx1151", Some("0")));
        assert!(!paro_moe_i8_enabled_for_arch_from_env("gfx1201", None));
        assert!(!paro_moe_i8_enabled_for_arch_from_env("gfx1100", Some("1")));
    }

    #[test]
    fn moe_prefill_paro_i8_k8_env_policy_follows_i8_gate_and_allows_opt_out() {
        assert!(paro_moe_i8_k8_enabled_from_env(true, None));
        assert!(paro_moe_i8_k8_enabled_from_env(true, Some("1")));
        assert!(paro_moe_i8_k8_enabled_from_env(true, Some("surprise")));
        assert!(!paro_moe_i8_k8_enabled_from_env(true, Some("0")));
        assert!(!paro_moe_i8_k8_enabled_from_env(false, None));
        assert!(!paro_moe_i8_k8_enabled_from_env(false, Some("1")));
    }

    #[test]
    fn moe_prefill_topk_shape_admits_k8_k10_and_bounded_experts() {
        assert!(moe_prefill_topk_shape_supported(8, 256));
        assert!(moe_prefill_topk_shape_supported(8, 1024));
        assert!(moe_prefill_topk_shape_supported(10, 512));
        assert!(!moe_prefill_topk_shape_supported(4, 256));
        assert!(!moe_prefill_topk_shape_supported(9, 512));
        assert!(!moe_prefill_topk_shape_supported(10, 1025));
        assert!(!moe_prefill_topk_shape_supported(8, 1025));
    }

    #[test]
    fn routed_expert_dtype_profile_accepts_one_quant_family_plus_raw_fallback() {
        assert_eq!(
            classify_routed_expert_dtypes(
                &[DType::BF16, DType::MQ6G256, DType::MQ6G256],
                &[DType::BF16, DType::MQ6G256, DType::MQ6G256],
            ),
            RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback {
                quant: DType::MQ6G256,
                full: DType::BF16,
            }
        );
        assert_eq!(
            classify_routed_expert_dtypes(
                &[DType::MQ4G256, DType::F16],
                &[DType::MQ4G256, DType::F16],
            ),
            RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback {
                quant: DType::MQ4G256,
                full: DType::F16,
            }
        );
        assert_eq!(
            classify_routed_expert_dtypes(
                &[DType::Oq4G256, DType::BF16],
                &[DType::Oq4G256, DType::BF16],
            ),
            RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback {
                quant: DType::Oq4G256,
                full: DType::BF16,
            }
        );
    }

    #[test]
    fn paged_moe_dtype_maps_canonical_oq_storage_to_indexed_runtime_dtypes() {
        assert_eq!(
            loading::paged_moe_dtype_for_quant(OQ4_CANONICAL_QT, 256),
            Some(DType::Oq4G256)
        );
        assert_eq!(
            loading::paged_moe_dtype_for_quant(hipfire_runtime::oq_moe::OQ8_CANONICAL_QT, 256),
            Some(DType::Oq8G256)
        );
        assert_eq!(
            loading::paged_moe_dtype_for_quant(hipfire_runtime::oq_moe::OQPLUS_COMPACT_QT, 256),
            Some(DType::Oq8G256)
        );
    }

    #[test]
    fn routed_expert_dtype_profile_rejects_unpaired_or_multi_family_layouts() {
        assert_eq!(
            classify_routed_expert_dtypes(
                &[DType::MQ6G256, DType::BF16],
                &[DType::MQ6G256, DType::F16],
            ),
            RoutedExpertDtypeProfile::Invalid
        );
        assert_eq!(
            classify_routed_expert_dtypes(
                &[DType::MQ4G256, DType::MQ6G256, DType::BF16],
                &[DType::MQ4G256, DType::MQ6G256, DType::BF16],
            ),
            RoutedExpertDtypeProfile::Invalid
        );
        assert_eq!(
            classify_routed_expert_dtypes(
                &[DType::ParoQ4G128, DType::BF16],
                &[DType::ParoQ4G128, DType::BF16],
            ),
            RoutedExpertDtypeProfile::Invalid
        );
    }

    #[test]
    fn moe_prefill_mixed_fallback_is_admitted_only_on_proven_gfx1151_path() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ6G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.expert_gate_up_uniform = false;
        dtypes.expert_down_uniform = false;
        dtypes.routed_profile = RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback {
            quant: DType::MQ6G256,
            full: DType::BF16,
        };
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1100"
        ));

        let decode = moe_decode_dispatch_flags_for_dtypes(&dtypes, 10, false, 2048, 768);
        assert_eq!(decode.routed_path, MoeDecodeIndexedRoutedPath::None);
        assert!(!decode.use_gpu_topk);
        assert!(
            decode.needs_x_rot_local,
            "mixed decode must materialize both raw and quantized input bases"
        );

        dtypes.expert_gate_up = DType::Oq4G256;
        dtypes.expert_down = DType::Oq4G256;
        dtypes.routed_profile = RoutedExpertDtypeProfile::QuantWithFullPrecisionFallback {
            quant: DType::Oq4G256,
            full: DType::BF16,
        };
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
    }

    #[test]
    fn moe_prefill_admits_mq4_as_known_good_control() {
        let dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx906"
        ));
    }

    #[test]
    fn moe_prefill_quant_matrix_documents_mq2_mq3_mq4_mq6_mq8() {
        fn moe_body_with_q8_router(dtype: DType) -> MoePrefillDtypes {
            let mut dtypes = MoePrefillDtypes::uniform(dtype);
            dtypes.router = DType::Q8_0;
            dtypes.shared_expert_scalar_gate = DType::Q8_0;
            dtypes
        }

        let cases = [
            ("mq2", DType::MQ2G256, false),
            ("mq3", DType::MQ3G256, true),
            ("mq4", DType::MQ4G256, true),
            ("mq6", DType::MQ6G256, true),
            ("mq8", DType::MQ8G256, false),
        ];

        for (label, dtype, expected) in cases {
            let dtypes = moe_body_with_q8_router(dtype);
            assert_eq!(
                moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1201"),
                expected,
                "{label} gfx12 MoE prefill admission"
            );
        }
    }

    #[test]
    fn moe_prefill_admits_gfx1151_scalar_bringup_families() {
        for dtype in [DType::MQ2G256, DType::MQ8G256, DType::MQ3G256Lloyd] {
            let mut dtypes = MoePrefillDtypes::uniform(dtype);
            dtypes.router = DType::Q8_0;
            dtypes.shared_expert_scalar_gate = DType::Q8_0;
            assert!(
                moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1151"),
                "{dtype:?} should be admitted for gfx1151 scalar MoE bring-up"
            );
            assert!(
                !moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1201"),
                "{dtype:?} should remain gfx1151-scoped until arch-specific kernels land"
            );
        }
    }

    #[test]
    fn moe_prefill_admits_mq3_only_where_grouped_wmma_exists() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ3G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
    }

    #[test]
    fn moe_prefill_admits_full_precision_routed_body_via_portable_grouped_fallback() {
        let dtypes = MoePrefillDtypes::uniform(DType::F16);
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));

        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.router = DType::F16;
        dtypes.shared_expert_scalar_gate = DType::F16;
        dtypes.shared_expert_gate = DType::F16;
        dtypes.shared_expert_up = DType::F16;
        dtypes.shared_expert_down = DType::F16;
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));

        dtypes.router = DType::BF16;
        dtypes.shared_expert_scalar_gate = DType::BF16;
        dtypes.shared_expert_gate = DType::BF16;
        dtypes.shared_expert_up = DType::BF16;
        dtypes.shared_expert_down = DType::BF16;
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
    }

    #[test]
    fn moe_prefill_admits_mq6_by_default() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.shared_expert_gate = DType::MQ6G256;
        dtypes.shared_expert_up = DType::MQ6G256;
        dtypes.shared_expert_down = DType::MQ6G256;
        dtypes.expert_gate_up = DType::MQ6G256;
        dtypes.expert_down = DType::MQ6G256;
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx906"
        ));
    }

    #[test]
    fn moe_prefill_admits_a10b_shared_mq4_down_and_routed_mq6_on_gfx1151() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.shared_expert_gate = DType::MQ4G256;
        dtypes.shared_expert_up = DType::MQ4G256;
        dtypes.shared_expert_down = DType::MQ6G256;
        dtypes.expert_gate_up = DType::MQ6G256;
        dtypes.expert_down = DType::MQ6G256;

        assert!(
            moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1151"),
            "Qwen3.5-122B-A10B mixed MQ4 shared gate/up plus MQ6 routed layers should admit on gfx1151"
        );
        assert!(
            moe_prefill_needs_routed_gate_up_reprojection(&dtypes),
            "mixed shared/routed MQ-family layers must refresh x_rot_batch before routed gate_up"
        );
        assert!(
            !moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1100"),
            "MQ6 routed grouped GEMM is not wired on gfx1100"
        );
    }

    #[test]
    fn moe_decode_routes_mq6_indexed_path_for_k8() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ6G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;

        let flags = moe_decode_dispatch_flags_for_dtypes(&dtypes, 8, false, 2048, 768);

        assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::Mq6);
        assert!(flags.routed_dtype_indexable_mq6);
        assert!(!flags.routed_dtype_indexable_mq4);
        assert!(flags.use_gpu_topk);
        assert!(flags.needs_x_rot_local);
        assert!(!flags.gate_side_mq4);
    }

    #[test]
    fn moe_decode_keeps_mq4_control_on_indexed_path() {
        let dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);

        let flags = moe_decode_dispatch_flags_for_dtypes(&dtypes, 8, false, 2048, 768);

        assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::Mq4);
        assert!(flags.gate_side_mq4);
        assert!(flags.shared_gate_up_mq4);
        assert!(flags.routed_dtype_indexable_mq4);
        assert!(flags.use_gpu_topk);
        assert!(flags.needs_x_rot_local);
    }

    /// Inverted 2026-08-12 to follow the default. `0714f618e` made indexed
    /// routed-OQ decode ON by default but left this test asserting the old
    /// fallback, so it was RED on origin/master — verified by running it in a
    /// worktree at pristine master, not inferred from the rebase.
    ///
    /// `moe_decode_dispatch_flags_for_dtypes` reads the env itself (its third
    /// argument is `paro_shared_present`, not the indexed flag), so this asserts
    /// the DEFAULT. The env-free half of the contract is
    /// `oq_indexed_decode_enabled_from`, covered below.
    #[test]
    fn moe_decode_takes_the_indexed_oq_path_by_default() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::Oq4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;

        let flags = moe_decode_dispatch_flags_for_dtypes(&dtypes, 8, false, 2048, 768);

        // Guarded: the env is process-wide and this test cannot own it, so an
        // operator running with the opt-out exported must not see a false
        // failure.
        if hipfire_dispatch::families::moe::oq_indexed_decode_enabled() {
            assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::Oq4);
            assert!(flags.routed_dtype_indexable_oq4);
        } else {
            assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::None);
            assert!(!flags.routed_dtype_indexable_oq4);
        }
    }

    /// The parse, without touching process-global env. Pins both directions of
    /// the 2026-08-12 inversion: unset means ENABLED now.
    #[test]
    fn oq_indexed_decode_default_is_on_and_zero_opts_out() {
        use hipfire_dispatch::families::moe::oq_indexed_decode_enabled_from as parse;
        assert!(parse(None), "unset must mean enabled since 2026-08-12");
        assert!(parse(Some("1")));
        assert!(parse(Some("on")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
    }

    /// The loader repacks routed OQ experts into the indexed kernels' block
    /// layout, and the dispatcher decides whether those kernels run. Both must
    /// key on the SAME top-k, or the repack lands on a model that never reaches
    /// the kernels and the non-indexed fallback decodes kernel-layout blocks as
    /// canonical ones — silent garbage (non-finite KLD on every Opus cell).
    ///
    /// This pins the shared constant and the dispatch side of that contract. The
    /// loader side reads `INDEXED_MOE_K_TOP` directly (`load_moe_ffn`), which is
    /// what keeps the two from drifting apart again.
    #[test]
    fn indexed_moe_k_top_gates_oq_repack_and_dispatch_together() {
        // Every indexed MoE kernel is `*_k8_indexed*` and is launched with
        // grid.y = 8; this constant is that 8.
        assert_eq!(INDEXED_MOE_K_TOP, 8);

        let mut dtypes = MoePrefillDtypes::uniform(DType::Oq4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;

        // (hidden, mi) = the 35B-A3B's, which `oq_indexed_shape_supported`
        // admits (both % 256 == 0). Pinned to a PASSING shape on purpose: this
        // test is about the k_top half of the predicate, so the shape half must
        // not be what fails it — otherwise it would still pass with the k_top
        // check deleted.
        const OK_HIDDEN: usize = 2048;
        const OK_MI: usize = 768;

        // A top-k the kernels are not built for must NOT take the indexed path.
        for k_top in [1usize, 2, 4, 6, 10] {
            let flags =
                moe_decode_dispatch_flags_for_dtypes(&dtypes, k_top, false, OK_HIDDEN, OK_MI);
            assert!(
                !flags.use_gpu_topk,
                "k_top={k_top} != INDEXED_MOE_K_TOP must not admit the k8 kernels"
            );
        }

        // And the constant is the only value that does.
        let flags = moe_decode_dispatch_flags_for_dtypes(
            &dtypes,
            INDEXED_MOE_K_TOP,
            false,
            OK_HIDDEN,
            OK_MI,
        );
        assert_eq!(flags.use_gpu_topk, flags.routed_dtype_indexable_oq4);

        // The shape half is a real second gate, not decoration: the same dtypes
        // and the admitted k_top must still be refused on the arch-6 toy MoE's
        // `mi = 128`, which is what turned seven qwen3_5_moe OQ cells non-finite.
        let flags =
            moe_decode_dispatch_flags_for_dtypes(&dtypes, INDEXED_MOE_K_TOP, false, 768, 128);
        assert!(
            !flags.use_gpu_topk,
            "mi=128 cannot be FWHT-rotated; the indexed k8 kernels must not be admitted"
        );
    }

    #[test]
    fn moe_decode_rejects_mismatched_mq6_gate_up_and_down_from_indexed_path() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ6G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.expert_down = DType::MQ4G256;

        let flags = moe_decode_dispatch_flags_for_dtypes(&dtypes, 8, false, 2048, 768);

        assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::None);
        assert!(flags.routed_gate_up_mq6);
        assert!(!flags.routed_dtype_indexable_mq6);
        assert!(!flags.use_gpu_topk);
        assert!(flags.needs_x_rot_local);
    }

    #[test]
    fn moe_decode_k8_shape_required_for_gpu_topk() {
        let dtypes = MoePrefillDtypes::uniform(DType::MQ6G256);

        let flags = moe_decode_dispatch_flags_for_dtypes(&dtypes, 4, false, 2048, 768);

        assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::Mq6);
        assert!(flags.routed_dtype_indexable_mq6);
        assert!(!flags.use_gpu_topk);
    }

    #[test]
    fn mq3_a3b_prefill_path2_but_moe_decode_lacks_indexed_route() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ3G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;

        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(moe_grouped_gemm_path2_required_for_dtype(DType::MQ3G256));
        assert!(moe_grouped_gemm_path2_eligible_for_dtype(
            DType::MQ3G256,
            "gfx1151",
            false
        ));

        let flags = moe_decode_dispatch_flags_for_dtypes(&dtypes, 8, false, 2048, 768);

        assert_eq!(flags.routed_path, MoeDecodeIndexedRoutedPath::None);
        assert!(!flags.routed_dtype_indexable_mq4);
        assert!(!flags.routed_dtype_indexable_mq6);
        assert!(!flags.routed_dtype_indexable_mq2_lloyd);
        assert!(!flags.routed_dtype_indexable_paro);
        assert!(!flags.use_gpu_topk);
        assert!(!flags.needs_x_rot_local);
    }

    #[test]
    fn moe_prefill_admits_gfx1151_mq2_lloyd_routed_with_mq4_shared() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.expert_gate_up = DType::MQ2G256Lloyd;
        dtypes.expert_down = DType::MQ2G256Lloyd;

        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
    }

    #[test]
    fn moe_prefill_rejects_mixed_routed_family_without_grouped_gemm() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.expert_gate_up = DType::MQ8G256;
        dtypes.expert_down = DType::MQ8G256;

        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
    }

    #[test]
    fn moe_prefill_grouped_gemm_routes_quant_and_portable_raw_paths() {
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ4G256,
            "gfx1151"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ4G256,
            "gfx1201"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ6G256,
            "gfx1151"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ6G256,
            "gfx1201"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ3G256,
            "gfx1201"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ3G256,
            "gfx1151"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::Oq4G256,
            "gfx1151"
        ));
        assert!(!moe_grouped_gemm_supported_for_dtype(
            DType::Oq4G256,
            "gfx1201"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(
            DType::MQ2G256Lloyd,
            "gfx1151"
        ));
        assert!(!moe_grouped_gemm_supported_for_dtype(
            DType::MQ2G256Lloyd,
            "gfx1201"
        ));
        assert!(moe_grouped_gemm_supported_for_dtype(DType::F16, "gfx1151"));
        assert!(moe_grouped_gemm_supported_for_dtype(DType::BF16, "gfx1151"));
        for arch in ["gfx1100", "gfx1201", "gfx9"] {
            assert!(
                moe_grouped_gemm_supported_for_dtype(DType::F16, arch),
                "F16 routed MoE grouped GEMM should use the portable fallback on {arch}"
            );
            assert!(
                moe_grouped_gemm_supported_for_dtype(DType::BF16, arch),
                "BF16 routed MoE grouped GEMM should use the portable fallback on {arch}"
            );
        }
    }

    #[test]
    fn moe_prefill_path2_env_policy_defaults_on_and_allows_opt_out() {
        assert!(moe_grouped_gemm_path2_enabled_from_env(None));
        assert!(moe_grouped_gemm_path2_enabled_from_env(Some("1")));
        assert!(moe_grouped_gemm_path2_enabled_from_env(Some("on")));
        assert!(moe_grouped_gemm_path2_enabled_from_env(Some("surprise")));
        assert!(!moe_grouped_gemm_path2_enabled_from_env(Some("0")));
        assert!(!moe_grouped_gemm_path2_enabled_from_env(Some("off")));
    }

    #[test]
    fn moe_prefill_mq2_lloyd_n32_policy_is_gfx1151_large_slots_only() {
        assert!(!mq2_lloyd_n32_gfx1151_enabled_from_env(
            "gfx1100", 4096, None
        ));
        assert!(!mq2_lloyd_n32_gfx1151_enabled_from_env(
            "gfx1151", 768, None
        ));
        assert!(mq2_lloyd_n32_gfx1151_enabled_from_env(
            "gfx1151", 1024, None
        ));
        assert!(!mq2_lloyd_n32_gfx1151_enabled_from_env(
            "gfx1151",
            4096,
            Some("0")
        ));
        assert!(mq2_lloyd_n32_gfx1151_enabled_from_env(
            "gfx1151",
            128,
            Some("1")
        ));
    }

    #[test]
    fn moe_prefill_path2_routes_mq6_on_gfx1151_and_gfx12() {
        for arch in ["gfx1151", "gfx1200", "gfx1201"] {
            assert!(
                moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ6G256, arch, true),
                "MQ6 should use grouped MoE GEMM when enabled on {arch}"
            );
            assert!(
                !moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ6G256, arch, false),
                "MQ6 should honor grouped MoE GEMM opt-out on {arch}"
            );
        }

        assert!(
            !moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ6G256, "gfx1100", true),
            "MQ6 should stay on indexed fallback where no grouped kernel is wired"
        );
    }

    #[test]
    fn moe_prefill_path2_forces_mq3_because_no_indexed_fallback_exists() {
        assert!(moe_grouped_gemm_path2_required_for_dtype(DType::MQ3G256));
        assert!(moe_grouped_gemm_path2_eligible_for_dtype(
            DType::MQ3G256,
            "gfx1151",
            false
        ));
        assert!(moe_grouped_gemm_path2_eligible_for_dtype(
            DType::MQ3G256,
            "gfx1201",
            false
        ));
        assert!(
            !moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ3G256, "gfx1100", false),
            "MQ3 cannot force path2 on archs without a grouped MoE kernel"
        );
    }

    #[test]
    fn moe_prefill_full_precision_routed_uses_fast_or_portable_grouped_path() {
        for dtype in [DType::F16, DType::BF16] {
            let mut dtypes = MoePrefillDtypes::uniform(dtype);
            dtypes.router = DType::Q8_0;
            dtypes.shared_expert_scalar_gate = DType::Q8_0;

            assert!(
                moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1151"),
                "{dtype:?} routed MoE prefill should be admitted on gfx1151"
            );
            assert!(
                moe_grouped_gemm_path2_required_for_dtype(dtype),
                "{dtype:?} routed MoE has no indexed fallback"
            );
            assert!(
                moe_grouped_gemm_path2_eligible_for_dtype(dtype, "gfx1151", false),
                "{dtype:?} routed MoE should force Path 2 even when env disables grouped GEMM"
            );

            for arch in ["gfx906", "gfx1030", "gfx1100", "gfx1201", "gfx942"] {
                assert!(
                    moe_ffn_batched_admissible_for_dtypes(&dtypes, false, arch),
                    "{dtype:?} routed MoE prefill should use the portable grouped fallback on {arch}"
                );
                assert!(
                    moe_grouped_gemm_path2_eligible_for_dtype(dtype, arch, true),
                    "{dtype:?} grouped MoE dispatch should remain mandatory on {arch}"
                );
            }
        }
    }

    #[test]
    fn moe_prefill_mq3_long_prefill_path2_shape_is_production_shaped() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ3G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        assert!(
            moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1151"),
            "MQ3 A3B prefill must stay admitted on gfx1151"
        );
        assert!(
            moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ3G256, "gfx1151", false),
            "MQ3 has no indexed fallback, so path2 remains required even when the env gate is off"
        );

        let shape = moe_grouped_path2_shape(256, 8, 256);
        assert_eq!(shape.total_slots, 2048);
        assert_eq!(shape.m_total_bound, 5888);
        assert_eq!(shape.gate_up_x_row_div, 8);
        assert_eq!(shape.gate_up_source_rows, 256);
        assert_eq!(shape.down_x_row_div, 1);
        assert_eq!(shape.down_source_rows, 2048);
        assert_eq!(shape.m_total_bound % MOE_GROUPED_BLOCK_M, 0);
    }

    #[test]
    fn moe_prefill_mq6_path2_shape_is_production_shaped_when_enabled() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ6G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        assert!(
            moe_ffn_batched_admissible_for_dtypes(&dtypes, false, "gfx1151"),
            "MQ6 A3B prefill must stay admitted on gfx1151"
        );
        assert!(
            moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ6G256, "gfx1151", true),
            "MQ6 should use path2 on gfx1151 when grouped MoE GEMM is enabled"
        );
        assert!(
            !moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ6G256, "gfx1151", false),
            "MQ6 should keep the indexed fallback available when path2 is opted out"
        );

        let shape = moe_grouped_path2_shape(256, 8, 256);
        assert_eq!(shape.total_slots, 2048);
        assert_eq!(shape.m_total_bound, 5888);
        assert_eq!(shape.gate_up_x_row_div, 8);
        assert_eq!(shape.gate_up_source_rows, 256);
        assert_eq!(shape.down_x_row_div, 1);
        assert_eq!(shape.down_source_rows, 2048);
        assert_eq!(shape.m_total_bound % MOE_GROUPED_BLOCK_M, 0);
    }

    #[test]
    fn moe_prefill_a3b_mq4_path2_is_default_on_supported_rdna() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;

        for arch in ["gfx1100", "gfx1151", "gfx1200", "gfx1201"] {
            assert!(
                moe_ffn_batched_admissible_for_dtypes(&dtypes, false, arch),
                "A3B MQ4 prefill should stay admitted on {arch}"
            );
            assert!(
                moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ4G256, arch, true),
                "A3B MQ4 should use grouped MoE GEMM by default on {arch}"
            );
            assert!(
                !moe_grouped_gemm_path2_eligible_for_dtype(DType::MQ4G256, arch, false),
                "A3B MQ4 should preserve HIPFIRE_MOE_GROUPED_GEMM=0 opt-out on {arch}"
            );
        }
    }

    #[test]
    fn moe_grouped_path2_shape_covers_server_microbatch_sizes() {
        for n in [1, 2, 8, 64, 256] {
            let shape = moe_grouped_path2_shape(n, 8, 256);
            let total_slots = n * 8;
            let live_experts = total_slots.min(256);
            let expected_bound = align_up_usize(
                total_slots + live_experts * (MOE_GROUPED_BLOCK_M - 1),
                MOE_GROUPED_BLOCK_M,
            );

            assert_eq!(shape.total_slots, total_slots, "N={n}");
            assert_eq!(shape.m_total_bound, expected_bound, "N={n}");
            assert_eq!(shape.m_total_bound % MOE_GROUPED_BLOCK_M, 0, "N={n}");
            assert!(
                shape.m_total_bound <= moe_grouped_m_total_max(256, 8, 256),
                "N={n} live bound must fit the scratch allocation"
            );
            assert_eq!(shape.gate_up_x_row_div, 8, "N={n}");
            assert_eq!(shape.gate_up_source_rows, n, "N={n}");
            assert_eq!(shape.down_x_row_div, 1, "N={n}");
            assert_eq!(shape.down_source_rows, total_slots, "N={n}");
        }
    }

    #[test]
    fn moe_prefill_rejects_mismatched_routed_gate_up_and_down() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.expert_gate_up = DType::MQ6G256;
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
    }

    #[test]
    fn moe_prefill_shared_gate_up_must_be_one_dtype() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.shared_expert_up = DType::MQ6G256;
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1201"
        ));
    }

    #[test]
    fn moe_prefill_shared_down_may_differ_when_routed_grouped_gemm_exists() {
        let mut dtypes = MoePrefillDtypes::uniform(DType::MQ4G256);
        dtypes.router = DType::Q8_0;
        dtypes.shared_expert_scalar_gate = DType::Q8_0;
        dtypes.shared_expert_down = DType::MQ6G256;
        dtypes.expert_gate_up = DType::MQ6G256;
        dtypes.expert_down = DType::MQ6G256;

        assert!(moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1151"
        ));
        assert!(!moe_ffn_batched_admissible_for_dtypes(
            &dtypes, false, "gfx1100"
        ));
    }

    #[test]
    fn prefill_last_token_logits_policy_requires_explicit_opt_out() {
        assert!(prefill_should_emit_last_token_logits(false, true));
        assert!(prefill_should_emit_last_token_logits(true, true));
        assert!(prefill_should_emit_last_token_logits(false, false));
        assert!(!prefill_should_emit_last_token_logits(true, false));
    }

    #[test]
    fn moe_grouped_m_total_max_is_tile_aligned() {
        let small_verify = moe_grouped_m_total_max(3, 8, 256);
        assert_eq!(small_verify % MOE_GROUPED_BLOCK_M, 0);
        assert_eq!(small_verify, 3872);

        let prompt_prefill = moe_grouped_m_total_max(27, 8, 256);
        assert_eq!(prompt_prefill % MOE_GROUPED_BLOCK_M, 0);
        assert_eq!(prompt_prefill, 4064);

        let full_chunk = moe_grouped_m_total_max(256, 8, 256);
        assert_eq!(full_chunk, 5888);
    }

    #[test]
    fn moe_grouped_m_total_bound_is_tight_for_small_batches() {
        let small_verify = moe_grouped_m_total_bound(24, 256);
        assert_eq!(small_verify % MOE_GROUPED_BLOCK_M, 0);
        assert_eq!(small_verify, 384);

        let prompt_prefill = moe_grouped_m_total_bound(216, 256);
        assert_eq!(prompt_prefill % MOE_GROUPED_BLOCK_M, 0);
        assert_eq!(prompt_prefill, 3456);

        let full_chunk = moe_grouped_m_total_bound(2048, 256);
        assert_eq!(full_chunk, 5888);
    }
}
