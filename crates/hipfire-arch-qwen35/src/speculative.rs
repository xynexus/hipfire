// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// Copyright (c) 2026 Kevin Read
// hipfire — see LICENSE and NOTICE in the project root.

//! Speculative decoding infrastructure for hipfire.
//!
//! Phase 1: holds target + draft model slots side-by-side on a single shared
//! `Gpu`. The actual speculative decode loop (draft → verify → accept) lives
//! in `spec_loop` once Phase 2 lands. For now, each slot just supports
//! independent forward passes so we can validate that loading two models at
//! once works and that both produce coherent output.
//!
//! Both slots share the same `Gpu` instance — HIP kernels run serialized on
//! the default stream, and the MQ rotation scratch buffers on `Gpu` are reused
//! across calls. This is correct as long as we never have two in-flight GEMVs
//! on different models sharing the same MQ scratch (which we won't, since
//! speculative decode serializes draft-generate then target-verify).

use crate::qwen35::{self, DeltaNetState, Qwen35Config, Qwen35Scratch, Qwen35Weights};

// Seam types relocated to the arch-agnostic `hipfire-specdecode` core (P1);
// re-exported so internal references and the dflash/mtp demo examples resolve
// unchanged.
use hip_bridge::{DeviceBuffer, HipResult, Stream};
use hipfire_model::tokenizer::{Tokenizer, TokenizerError};
use hipfire_rdna::{DType, Gpu, GpuTensor};
use hipfire_runtime::dflash::{self, DflashConfig, DflashScratch, DflashWeights};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::kv::{self, KvCache};
use hipfire_runtime::multi_gpu::Gpus;
use hipfire_runtime::{sampler, weights};
use hipfire_specdecode::VerifyGraphPolicy;
use hipfire_specdecode::{
    argmax_u32, f32_diff_stats, first_mismatched_f32, logit_diff_stats, sample_residual,
    softmax_temp_into, F32DiffStats,
};
pub use hipfire_specdecode::{
    read_ddtree_meta_stats, record_ddtree_meta_nodes, reset_ddtree_meta_stats,
    spec_rollback_parity_decision, spec_rollback_parity_decision_for_step, DdtreeMetaStats, KvMode,
    SpecRollbackParityDecision, SpecRollbackReplayKind, SpecStats, SpecStepResult,
    SpecVerifyGraphMode,
};
use std::path::Path;
// (Seed-oracle counters migrated from process-global AtomicU64 statics to a
// thread-local per-request accumulator; see `SEED_ORACLE` below.)

/// #397 Ship 5.3: route a single spec-decode (DFlash) batched GEMM through
/// [`GemmFamily::run_key`](hipfire_dispatch::families::gemm::GemmFamily::run_key)
/// against an *explicit* dispatcher-entry [`KernelKey`].
///
/// Behavior-preserving migration primitive for the draft/verify lm_head GEMM
/// call sites in this module — the spec-decode analogue of qwen35.rs's
/// `run_plain_gemm_key`. Passing the dispatcher-entry key
/// (`GemmQ8_0BatchedChunked`, `GemmQ8_0Batched`, `GemmHfq4G256`,
/// `GemmHfq4G256BatchedLmhead`, `GemmHfq3G256BatchedLmhead`,
/// `GemmHfq6G256BatchedLmhead`) makes `run_key` dispatch to the IDENTICAL
/// `gpu.gemm_*` method the direct call used, so each method's own internal arch
/// routing (WMMA for batch>1 on gfx11/gfx12, dp4a on gfx906, fp16/scalar
/// fallback otherwise) is preserved byte-for-byte on every (dtype × arch ×
/// shape). All keys used here are registered `ArchPredicate::Always`, so
/// `run_key`'s registry check never rejects on a supported build. `resolve()`
/// is deliberately NOT used (it would front-run the kernel's internal dispatch
/// with a dtype-keyed WMMA preference and could diverge on some arches). The
/// weight buffer, `x`, output `y`, and m/k/n are passed in the IDENTICAL order
/// the prior direct call used.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_spec_gemm_key(
    gpu: &mut Gpu,
    key: hipfire_dispatch::types::KernelKey,
    w_buf: &GpuTensor,
    w_dtype: hipfire_rdna::DType,
    x: &GpuTensor,
    y: &GpuTensor,
    m: usize,
    k: usize,
    n: usize,
) -> HipResult<()> {
    use hipfire_dispatch::context::DispatchCtx;
    use hipfire_dispatch::families::gemm::GemmParams;
    use hipfire_dispatch::families::gemv::WeightRef;
    use std::cell::RefCell;
    // Cache the DispatchCtx per thread instead of rebuilding it on every call.
    // `DispatchCtx::new` runs `FeatureFlags::from_env` (41 `env::var` reads under
    // the process-global env lock) + ArchCaps + ResourceManager, and its own doc
    // says it is "resolved once ... and shared immutably across all dispatch
    // calls". This helper is hit ~170×/generation by the DFlash verify+draft
    // lm_head loop, so reconstructing the ctx per call cost ~9 tok/s at constant
    // τ (gfx1201, 27B AWQ DFlash). `gemm_family()` is already a OnceLock
    // singleton; this brings the ctx in line. Keyed on `gpu.arch` so a thread
    // that drives a different arch (multi-GPU) rebuilds rather than reusing stale.
    thread_local! {
        static SPEC_CTX: RefCell<Option<(String, DispatchCtx)>> = const { RefCell::new(None) };
    }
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
    SPEC_CTX.with(|cell| {
        let needs_rebuild = {
            let slot = cell.borrow();
            slot.as_ref().map_or(true, |(arch, _)| arch != &gpu.arch)
        };
        if needs_rebuild {
            let fresh = DispatchCtx::new(gpu);
            *cell.borrow_mut() = Some((gpu.arch.clone(), fresh));
        }
        let slot = cell.borrow();
        let ctx = &slot.as_ref().unwrap().1;
        hipfire_runtime::dispatch::gemm_family()
            .run_key(key, ctx, gpu, &params)
            .map_err(hip_bridge::HipError::from)
    })
}

fn dflash_q8_lmhead_wmma_enabled_from_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("HIPFIRE_DFLASH_Q8_LMHEAD_WMMA") {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            !(v == "0" || v == "false" || v == "off" || v == "no")
        }
        Err(_) => true,
    })
}

/// Batched lm_head for the Opus family (Oq8G256 and the compact-resident
/// OqCompactG256/128), for DDTree's draft top-K extraction.
///
/// WHY THIS EXISTS: `dflash_enqueue_verify_lm_head` has had these arms all
/// along, but the two DDTree draft helpers carry their own dtype ladder and
/// it stopped at the MQ/HFQ families. On an Opus target that made DDTree
/// unreachable — `spec_step_ddtree_batched` died at the first cycle with
/// "unsupported target.output dtype", so tree verification had never actually
/// run on an `oq4.25++` model. Chain mode was not chosen over tree mode on
/// this family; tree mode was never reachable to be measured.
///
/// The math is `dflash_enqueue_verify_lm_head`'s, term for term, so a token's
/// draft logits agree with the verify pass that re-scores it. The difference
/// is only where the staging buffers come from: verify has `VerifyScratch`,
/// and the draft helpers allocate per call like the MQ arms beside them.
fn dflash_gemm_opus_lmhead(
    gpu: &mut Gpu,
    w_out: &weights::WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
) -> HipResult<()> {
    let group = match w_out.gpu_dtype {
        hipfire_rdna::DType::OqCompactG128 => 128usize,
        _ => 256usize,
    };
    if w_out.k % group != 0 {
        return Err(hip_bridge::HipError::new(
            0,
            "ddtree opus lm_head: K must be a whole number of groups",
        ));
    }
    let ng = w_out.k / group;

    // Compact carries its overlay records inline, so the per-block stride is a
    // property of the buffer (130 + 2*N_out), not a constant. Derive it the
    // way the GEMV dispatch arm does.
    let block_stride = if matches!(
        w_out.gpu_dtype,
        hipfire_rdna::DType::OqCompactG256 | hipfire_rdna::DType::OqCompactG128
    ) {
        let blocks = w_out.m * ng;
        if blocks == 0 || w_out.buf.byte_size() % blocks != 0 {
            return Err(hip_bridge::HipError::new(
                0,
                "ddtree opus lm_head: buffer length is not a whole number of blocks",
            ));
        }
        Some(w_out.buf.byte_size() / blocks)
    } else {
        None
    };

    // The weights' rotation order must match the activation's. `group` above is
    // 128 for OqCompactG128, but `ensure_mq_signs` / `rotate_x_mq_batched` below
    // are the 256-point FWHT (seeds 42/1042) while G128 weights carry the
    // 128-point one (43/1043) — the two do not cancel, so the GEMM sees an
    // activation in the wrong basis. There is no BATCHED 128-point rotation
    // (`rotate_x_mq_128` is single-row), and this helper also backs
    // `dflash_enqueue_verify_lm_head`, so the error is output-affecting rather
    // than merely a worse draft. Refuse instead of computing it wrongly.
    //
    // Upgrade path: add a batched `rotate_x_mq_128` (or loop the single-row one
    // over the n rows) and select the transform by `group` here.
    if matches!(w_out.gpu_dtype, hipfire_rdna::DType::OqCompactG128) {
        return Err(hip_bridge::HipError::new(
            0,
            "opus lm_head: OqCompactG128 needs the 128-point FWHT for its              activation, but only the 256-point batched rotation exists. The two              rotations do not cancel, so this would silently compute in the wrong              basis. Use an OqCompactG256 lm_head, or add a batched 128-point              rotation and select it by group.",
        ));
    }
    gpu.ensure_mq_signs()?;
    let rot = gpu.alloc_owned(&[n * w_out.k], hipfire_rdna::DType::F32)?;
    let xq = gpu.alloc_owned(&[n * w_out.k], hipfire_rdna::DType::Raw)?;
    let xs = gpu.alloc_owned(&[n * ng], hipfire_rdna::DType::F32)?;

    let run = |gpu: &mut Gpu| -> HipResult<()> {
        weights::rotate_x_mq_batched_for(gpu, w_out, x, &rot, w_out.k, n)?;
        gpu.quantize_act_oq8(&rot, &xq, &xs, n, w_out.k, group)?;
        match block_stride {
            Some(stride) => gpu.gemm_oq_compact_grouped_wmma(
                &w_out.buf, &xq, &xs, y, w_out.m, w_out.k, n, group, stride,
            ),
            None => {
                let ws = w_out.buf.sub_offset(w_out.m * w_out.k, w_out.m * ng * 4);
                gpu.gemm_oq8_grouped_wmma(&w_out.buf, &ws, &xq, &xs, y, w_out.m, w_out.k, n, group)
            }
        }
    };
    run(gpu)
}

fn dflash_gemm_q8_lmhead(
    gpu: &mut Gpu,
    w_out: &weights::WeightTensor,
    x: &GpuTensor,
    y: &GpuTensor,
    n: usize,
) -> HipResult<()> {
    if dflash_q8_lmhead_wmma_enabled_from_env() {
        // #397 Ship 5.3: GemmQ8_0BatchedChunked routes to the identical
        // gpu.gemm_q8_0_batched_chunked the prior direct call used.
        return run_spec_gemm_key(
            gpu,
            hipfire_dispatch::types::KernelKey::GemmQ8_0BatchedChunked,
            &w_out.buf,
            w_out.gpu_dtype,
            x,
            y,
            w_out.m,
            w_out.k,
            n,
        );
    }

    const Q8_LM_MAX: usize = 64;
    let mut chunk_start = 0usize;
    while chunk_start < n {
        let chunk_end = (chunk_start + Q8_LM_MAX).min(n);
        let chunk_n = chunk_end - chunk_start;
        let x_chunk = x.sub_offset(chunk_start * w_out.k, chunk_n * w_out.k);
        let y_chunk = y.sub_offset(chunk_start * w_out.m, chunk_n * w_out.m);
        // #397 Ship 5.3: GemmQ8_0Batched routes to the identical
        // gpu.gemm_q8_0_batched the prior direct call used.
        run_spec_gemm_key(
            gpu,
            hipfire_dispatch::types::KernelKey::GemmQ8_0Batched,
            &w_out.buf,
            w_out.gpu_dtype,
            &x_chunk,
            &y_chunk,
            w_out.m,
            w_out.k,
            chunk_n,
        )?;
        chunk_start = chunk_end;
    }
    Ok(())
}

fn dflash_moe_verify_graph_lmhead_enabled_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(v) => {
            let v = v.trim().to_ascii_lowercase();
            !(v == "0" || v == "false" || v == "off" || v == "no")
        }
        None => true,
    }
}

fn dflash_verify_graph_enabled_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(v) => {
            let v = v.trim().to_ascii_lowercase();
            !(v == "0" || v == "false" || v == "off" || v == "no")
        }
        None => true,
    }
}

fn ddtree_path_c_verify_graph_enabled_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(v) => {
            let v = v.trim().to_ascii_lowercase();
            v == "1" || v == "true" || v == "on" || v == "yes"
        }
        None => false,
    }
}

fn ddtree_path_c_verify_graph_enabled_from_env() -> bool {
    ddtree_path_c_verify_graph_enabled_from_env_value(
        std::env::var("HIPFIRE_DDTREE_PATH_C_VERIFY_GRAPH")
            .ok()
            .as_deref(),
    )
}

fn dflash_moe_verify_graph_lmhead_eligible(
    num_experts: usize,
    want_full_logits: bool,
    tree_verify_present: bool,
    env_value: Option<&str>,
) -> bool {
    // MoE-only: dense DFlash keeps the old forward-only verify graph. The
    // extended graph is also greedy-only because sampling needs full logits.
    num_experts > 0
        && !want_full_logits
        && !tree_verify_present
        && dflash_moe_verify_graph_lmhead_enabled_from_env_value(env_value)
}

fn dflash_moe_draft_ffn_graph_eligible(
    num_experts: usize,
    ctx_slice_present: bool,
    pld_present: bool,
    use_temp_sampling: bool,
    env_value: Option<&str>,
) -> bool {
    // The draft FFN graph captures fixed-B per-layer work. Keep it off for
    // dense, PLD, ctx-slice diagnostics, and sampling until each path is
    // separately benched/coherence-gated.
    num_experts > 0
        && !ctx_slice_present
        && !pld_present
        && !use_temp_sampling
        && dflash_moe_verify_graph_lmhead_enabled_from_env_value(env_value)
}

fn dflash_batched_lm_head_supported(dtype: hipfire_rdna::DType) -> bool {
    // Bisection hook: force the non-batched lm_head route to separate a bad
    // batched-lm_head arm from a bad batched verify BODY.
    if std::env::var("HIPFIRE_DFLASH_NO_BATCHED_LMHEAD").as_deref() == Ok("1") {
        return false;
    }
    matches!(
        dtype,
        hipfire_rdna::DType::Q8_0
            | hipfire_rdna::DType::HFQ4G256
            | hipfire_rdna::DType::MQ4G256
            | hipfire_rdna::DType::MQ3G256
            | hipfire_rdna::DType::HFQ6G256
            | hipfire_rdna::DType::MQ6G256
            // Opus Quant: every oq* artifact resolves to one of these three
            // after `oq8_arch_load`, and `dflash_enqueue_verify_lm_head` now
            // has arms for all of them.
            | hipfire_rdna::DType::Oq8G256
            | hipfire_rdna::DType::OqCompactG256
            | hipfire_rdna::DType::OqCompactG128
            // Unquantized targets. These are the reference dtype for the
            // verify body, which makes a bf16 dense target the control that
            // separates "dense" from "Opus" in the dense-Opus miscompute
            // (docs/experiments/2026-08-20-dense-opus-dflash-miscompute.md).
            | hipfire_rdna::DType::BF16
            | hipfire_rdna::DType::Bf16L3
    )
}

fn dflash_enqueue_verify_lm_head(
    gpu: &mut Gpu,
    w_out: &weights::WeightTensor,
    final_hidden: &GpuTensor,
    verify_scratch: &VerifyScratch,
    b: usize,
    vocab: usize,
) -> HipResult<()> {
    let logits_batch = verify_scratch.logits.sub_offset(0, b * vocab);
    match w_out.gpu_dtype {
        hipfire_rdna::DType::Q8_0 => {
            dflash_gemm_q8_lmhead(gpu, w_out, final_hidden, &logits_batch, b)?;
        }
        hipfire_rdna::DType::HFQ4G256 => {
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq4G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                final_hidden,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
            )?;
        }
        hipfire_rdna::DType::MQ4G256 => {
            assert!(
                b * w_out.k <= verify_scratch.max_n * verify_scratch.hidden_k,
                "verify_scratch.rot undersized: b*k={} > max_n*hidden_k={}",
                b * w_out.k,
                verify_scratch.max_n * verify_scratch.hidden_k
            );
            let rot = verify_scratch.rot.sub_offset(0, b * w_out.k);
            weights::rotate_x_mq_batched_for(gpu, w_out, final_hidden, &rot, w_out.k, b)?;
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq4G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rot,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
            )?;
        }
        hipfire_rdna::DType::MQ3G256 => {
            assert!(
                b * w_out.k <= verify_scratch.max_n * verify_scratch.hidden_k,
                "verify_scratch.rot undersized for MQ3 lm_head: b*k={} > max_n*hidden_k={}",
                b * w_out.k,
                verify_scratch.max_n * verify_scratch.hidden_k
            );
            let rot = verify_scratch.rot.sub_offset(0, b * w_out.k);
            weights::rotate_x_mq_batched_for(gpu, w_out, final_hidden, &rot, w_out.k, b)?;
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq3G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rot,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
            )?;
        }
        hipfire_rdna::DType::HFQ6G256 => {
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                final_hidden,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
            )?;
        }
        hipfire_rdna::DType::MQ6G256 => {
            assert!(
                b * w_out.k <= verify_scratch.max_n * verify_scratch.hidden_k,
                "verify_scratch.rot undersized for MQ6 lm_head: b*k={} > max_n*hidden_k={}",
                b * w_out.k,
                verify_scratch.max_n * verify_scratch.hidden_k
            );
            let rot = verify_scratch.rot.sub_offset(0, b * w_out.k);
            weights::rotate_x_mq_batched_for(gpu, w_out, final_hidden, &rot, w_out.k, b)?;
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rot,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
            )?;
        }
        // Opus Quant W8A8 lm_head. Same three steps `weight_gemm` runs for
        // these dtypes — AWQ-aware FWHT rotate, int8 activation quantize,
        // grouped-iu8 WMMA — but against VerifyScratch buffers, because this
        // enqueues into a CAPTURED graph and `weight_gemm` allocates xq/xs per
        // call. Every Opus artifact (oq4/oq4.25/oq8, ++ variants) lands on one
        // of these two dtypes after `oq8_arch_load`, so this is what unblocks
        // DFlash on the whole family; before it they fell to the per-row GEMV
        // that hangs verify.
        hipfire_rdna::DType::Oq8G256 => {
            const GROUP: usize = 256;
            assert_eq!(
                w_out.k % GROUP,
                0,
                "Oq8G256 verify lm_head: K must be % 256"
            );
            assert!(
                b * w_out.k <= verify_scratch.max_n * verify_scratch.hidden_k,
                "verify_scratch undersized for Opus lm_head: b*k={} > max_n*hidden_k={}",
                b * w_out.k,
                verify_scratch.max_n * verify_scratch.hidden_k
            );
            let ng = w_out.k / GROUP;
            gpu.ensure_mq_signs()?;
            let rot = verify_scratch.rot.sub_offset(0, b * w_out.k);
            let xq = verify_scratch.act_q.sub_offset(0, b * w_out.k);
            let xs = verify_scratch.act_s.sub_offset(0, b * ng);
            weights::rotate_x_mq_batched_for(gpu, w_out, final_hidden, &rot, w_out.k, b)?;
            gpu.quantize_act_oq8(&rot, &xq, &xs, b, w_out.k, GROUP)?;
            let ws = w_out.buf.sub_offset(w_out.m * w_out.k, w_out.m * ng * 4);
            gpu.gemm_oq8_grouped_wmma(
                &w_out.buf,
                &ws,
                &xq,
                &xs,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
                GROUP,
            )?;
        }
        // Compact-resident Opus: identical math, but the weight stays in
        // OqPlusCompact blocks and the kernel decodes nibbles + sparse overlay
        // per tile. `block_stride` is derived from the buffer, as in the GEMV
        // dispatch arm.
        hipfire_rdna::DType::OqCompactG256 | hipfire_rdna::DType::OqCompactG128 => {
            let group = if w_out.gpu_dtype == hipfire_rdna::DType::OqCompactG256 {
                256usize
            } else {
                128usize
            };
            assert_eq!(
                w_out.k % group,
                0,
                "compact verify lm_head: K must be % group"
            );
            assert!(
                b * w_out.k <= verify_scratch.max_n * verify_scratch.hidden_k,
                "verify_scratch undersized for compact Opus lm_head: b*k={} > max_n*hidden_k={}",
                b * w_out.k,
                verify_scratch.max_n * verify_scratch.hidden_k
            );
            let ng = w_out.k / group;
            let blocks = w_out.m * ng;
            if blocks == 0 || w_out.buf.byte_size() % blocks != 0 {
                return Err(hip_bridge::HipError::new(
                    0,
                    "compact verify lm_head: buffer length is not a whole number of blocks",
                ));
            }
            let block_stride = w_out.buf.byte_size() / blocks;
            gpu.ensure_mq_signs()?;
            let rot = verify_scratch.rot.sub_offset(0, b * w_out.k);
            let xq = verify_scratch.act_q.sub_offset(0, b * w_out.k);
            let xs = verify_scratch.act_s.sub_offset(0, b * ng);
            weights::rotate_x_mq_batched_for(gpu, w_out, final_hidden, &rot, w_out.k, b)?;
            gpu.quantize_act_oq8(&rot, &xq, &xs, b, w_out.k, group)?;
            gpu.gemm_oq_compact_grouped_wmma(
                &w_out.buf,
                &xq,
                &xs,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
                group,
                block_stride,
            )?;
        }
        // BF16 / Bf16L3 lm_head. No rotation, no activation quantize — the
        // same two calls `weight_gemm` makes, and the f32->bf16 staging buffer
        // they share is scratch-resident (grown, never freed under a live
        // graph), so this stays capture-safe.
        hipfire_rdna::DType::BF16 => {
            gpu.gemm_bf16_x_bf16_wmma(
                &w_out.buf,
                final_hidden,
                &logits_batch,
                w_out.m,
                w_out.k,
                b,
            )?;
        }
        hipfire_rdna::DType::Bf16L3 => {
            if b >= 16 {
                gpu.gemm_bf16l3_wmma_coop(
                    &w_out.buf,
                    final_hidden,
                    &logits_batch,
                    w_out.m,
                    w_out.k,
                    b,
                )?;
            } else {
                gpu.gemm_bf16l3_xf32(&w_out.buf, final_hidden, &logits_batch, w_out.m, w_out.k, b)?;
            }
        }
        other => {
            return Err(hip_bridge::HipError::new(
                0,
                &format!("DFlash verify graph lm_head unsupported dtype {other:?}"),
            ));
        }
    }

    Ok(())
}

fn dflash_enqueue_verify_lm_head_argmax(
    gpu: &mut Gpu,
    w_out: &weights::WeightTensor,
    final_hidden: &GpuTensor,
    verify_scratch: &VerifyScratch,
    b: usize,
    vocab: usize,
) -> HipResult<()> {
    dflash_enqueue_verify_lm_head(gpu, w_out, final_hidden, verify_scratch, b, vocab)?;
    let logits_batch = verify_scratch.logits.sub_offset(0, b * vocab);
    let argmax_buf = verify_scratch.argmax.sub_offset(0, b);
    gpu.argmax_f32_batched(&logits_batch, &argmax_buf, vocab, b)
}

fn dflash_download_verify_argmax(
    gpu: &Gpu,
    verify_scratch: &VerifyScratch,
    b: usize,
) -> HipResult<Vec<u32>> {
    let argmax_buf = verify_scratch.argmax.sub_offset(0, b);
    let mut host_idx = vec![0i32; b];
    {
        let bytes: &mut [u8] =
            unsafe { std::slice::from_raw_parts_mut(host_idx.as_mut_ptr() as *mut u8, b * 4) };
        gpu.hip.memcpy_dtoh(bytes, &argmax_buf.buf)?;
    }
    Ok(host_idx.into_iter().map(|idx| idx as u32).collect())
}

/// Task #93 Phase B seed-prediction oracle counters.
///
/// Three proxies, all derived from data the draft already computes (zero
/// extra device work). For each cycle:
///   - REJ_BOUNDARY: `drafted[accept_len + 1] == bonus_token` (PRD's "naive"
///     proxy — argmax at rejection position). Zero-by-construction when
///     `accept_len < b - 1` because the accept loop broke precisely because
///     those didn't match. Reported anyway to document the dead-end.
///   - TAIL: `drafted[b - 1] == bonus_token`. Draft's final-position argmax.
///     Gives a non-zero signal. If the usual case is "target's bonus happens
///     at position b-1 because accept_len = b-2", this proxy catches those.
///   - ANYPOS: `bonus_token ∈ drafted[1..b]`. Upper bound of any position-
///     based single-guess proxy. Useful as a ceiling.
///
/// FULLACCEPT counts cycles where `accept_len == b - 1` (full acceptance —
/// draft has no native prediction at position `b`, so REJ_BOUNDARY is
/// undefined and TAIL/ANYPOS are the only candidates there).
///
/// Per-request seed-oracle accumulator (P6): previously process-global
/// `AtomicU64` statics, now a thread-local tuple
/// `(total, rej, tail, anypos, fullacc, accept_len_sum)`. The daemon spec loop
/// is synchronous (one request per worker thread), so `reset` at request start
/// + `read`/`to_json` at the `done` event yields per-request seed-oracle stats,
/// drained into the unified spec-decode `done` block. `record_seed_oracle`
/// writes here; the deep DFlash accept site keeps its call unchanged.
type SeedOracleTuple = (u64, u64, u64, u64, u64, u64);
thread_local! {
    static SEED_ORACLE: std::cell::Cell<SeedOracleTuple> =
        const { std::cell::Cell::new((0, 0, 0, 0, 0, 0)) };
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SeedOracleStats {
    pub total: u64,
    pub rej_match: u64,
    pub tail_match: u64,
    pub anypos_match: u64,
    pub full_accept: u64,
    pub accept_len_sum: u64,
}

impl SeedOracleStats {
    /// Specialized ext block for the unified spec-decode `done` event. `None`
    /// when this request observed no seed-oracle cycle (nothing to report).
    pub fn to_json(&self) -> Option<serde_json::Value> {
        if self.total == 0 {
            return None;
        }
        let r3 = |x: f32| (x as f64 * 1000.0).round() / 1000.0;
        let denom = self.total as f32;
        Some(serde_json::json!({
            "total": self.total,
            "rej_match": self.rej_match,
            "tail_match": self.tail_match,
            "anypos_match": self.anypos_match,
            "full_accept": self.full_accept,
            "accept_len_sum": self.accept_len_sum,
            "rej_rate": r3(self.rej_match as f32 / denom),
            "tail_rate": r3(self.tail_match as f32 / denom),
            "anypos_rate": r3(self.anypos_match as f32 / denom),
            "mean_accept_len": r3(self.accept_len_sum as f32 / denom),
        }))
    }
}

/// Record one seed-oracle cycle into the current thread's per-request
/// accumulator. `rej_hit`/`tail_hit`/`anypos_hit` are the position-proxy hits;
/// `full_accept` is true when the cycle fully accepted the draft.
fn record_seed_oracle(
    accept_len: usize,
    rej_hit: bool,
    tail_hit: bool,
    anypos_hit: bool,
    full_accept: bool,
) {
    SEED_ORACLE.with(|c| {
        let (total, rej, tail, anypos, fullacc, len_sum) = c.get();
        c.set((
            total + 1,
            rej + rej_hit as u64,
            tail + tail_hit as u64,
            anypos + anypos_hit as u64,
            fullacc + full_accept as u64,
            len_sum + accept_len as u64,
        ));
    });
}

/// Snapshot the current thread's per-request seed-oracle counters.
pub fn read_seed_oracle_stats() -> SeedOracleStats {
    let (total, rej_match, tail_match, anypos_match, full_accept, accept_len_sum) =
        SEED_ORACLE.with(|c| c.get());
    SeedOracleStats {
        total,
        rej_match,
        tail_match,
        anypos_match,
        full_accept,
        accept_len_sum,
    }
}

/// Zero the current thread's seed-oracle counters. Call before a fresh
/// generation run / at the start of each spec-decode request.
pub fn reset_seed_oracle_stats() {
    SEED_ORACLE.with(|c| c.set((0, 0, 0, 0, 0, 0)));
}

/// Parse HIPFIRE_DDTREE_LOGW_CUTOFF. Positive value X means "stop tree
/// expansion when next candidate's cumulative logw < -X". 0.0 / unset /
/// unparseable disables (= expand all the way to `budget`).
fn ddtree_logw_cutoff() -> f32 {
    match std::env::var("HIPFIRE_DDTREE_LOGW_CUTOFF")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
    {
        Some(x) if x > 0.0 => -x,
        _ => f32::NEG_INFINITY,
    }
}

/// Configuration for loading a single model slot.
#[derive(Debug, Clone)]
pub struct ModelSlotConfig {
    pub max_seq: usize,
    pub kv_mode: KvMode,
    pub repeat_window: usize,
    /// DeltaNet recurrent-state precision. `None` = **auto**, resolved at load
    /// through the redundancy gate (`qwen35::default_state_quant`), which yields
    /// FP32 for all current models.
    ///
    /// This was `StateQuant::Q8` hardcoded, which bypassed the gate entirely —
    /// every `ModelSlot` (including every spec-decode harness) silently ran Q8
    /// recurrent state despite the gate being configured to select FP32.
    /// Quantized DeltaNet state is deprecated; see the policy note on
    /// `qwen35::deltanet_state_fp32_below`.
    pub state_quant: Option<qwen35::StateQuant>,
}

impl Default for ModelSlotConfig {
    fn default() -> Self {
        Self {
            max_seq: 2048,
            kv_mode: KvMode::Q8,
            repeat_window: 128,
            state_quant: None, // auto -> redundancy gate (FP32 today)
        }
    }
}

/// A single loaded Qwen3.5 model with its own KV cache, DeltaNet state, and
/// forward-pass scratch. The `Gpu` is borrowed, not owned — multiple slots
/// share one `Gpu` instance.
pub struct ModelSlot {
    pub name: String,
    pub hfq: HfqFile,
    pub config: Qwen35Config,
    pub weights: Qwen35Weights,
    pub kv_cache: KvCache,
    pub dn_state: DeltaNetState,
    pub scratch: Qwen35Scratch,
    pub slot_config: ModelSlotConfig,
}

impl ModelSlot {
    /// Load a model from `path` into a slot. The caller-supplied `gpu` is used
    /// for all allocations. `name` is a human-readable label used in logs.
    pub fn load(
        gpu: &mut Gpu,
        path: &Path,
        name: impl Into<String>,
        slot_config: ModelSlotConfig,
    ) -> HipResult<Self> {
        let name = name.into();
        let mut hfq = HfqFile::open(path).map_err(|e| {
            hip_bridge::HipError::new(0, &format!("open {} ({}): {}", path.display(), name, e))
        })?;
        let config = qwen35::config_from_hfq(&hfq).ok_or_else(|| {
            hip_bridge::HipError::new(
                0,
                &format!("invalid Qwen3.5 config in {} ({})", path.display(), name),
            )
        })?;
        let weights = qwen35::load_weights(&mut hfq, &config, gpu)?;

        // For hybrid arches (Qwen 3.5 = 48 DeltaNet LinearAttention + 16
        // FullAttention out of 64 total), only the FullAttention layers need
        // a KV cache slot. The LinearAttention layers carry their own state
        // via DeltaNetState (`new_with_quant` below) and never write to
        // kv_cache.k_gpu / .v_gpu. Pre-2026-05-15 the KV constructor
        // allocated full K/V slots for ALL layers regardless of type — at
        // ctx=64K that's ~5 GB of dead allocation on 27B. The `_filtered`
        // constructors take a `is_kv_layer` slice and substitute a
        // 1-element placeholder for non-KV layers. Indexing by absolute
        // layer_idx is preserved.
        let is_kv_layer: Vec<bool> = config
            .layer_types
            .iter()
            .map(|t| *t == qwen35::LayerType::FullAttention)
            .collect();

        // Honor the caller's requested KV cache mode. Default is Q8 for
        // backwards-compat, but DFlash verify is KV-bandwidth sensitive at
        // longer contexts — asym3/asym4 cut the verify attention cost.
        let kv_cache = match slot_config.kv_mode {
            KvMode::Fp32 => KvCache::new_gpu_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Q8 => KvCache::new_gpu_q8_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Asym4 => KvCache::new_gpu_asym4_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Asym3 => KvCache::new_gpu_asym3_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Asym2 => KvCache::new_gpu_asym2_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Fwht4 => KvCache::new_gpu_fwht4_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Fwht3 => KvCache::new_gpu_fwht3_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            KvMode::Fwht2 => KvCache::new_gpu_fwht2_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
            )?,
            // KVarN 4-bit K + Q8 V. The two-tier hot/cold hierarchical cache
            // (HIPFIRE_KV_HIERARCHICAL=1) layers on top of this base tier.
            KvMode::Kvarn => KvCache::new_gpu_kvarn_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                slot_config.max_seq,
                KvCache::kvarn_bits_from_env(),
            )?,
        };

        let dn_quant = slot_config
            .state_quant
            .unwrap_or_else(|| qwen35::default_state_quant(&config));
        let dn_state = DeltaNetState::new_with_quant(gpu, &config, dn_quant)?;
        let scratch = Qwen35Scratch::new(gpu, &config, slot_config.repeat_window)?;

        Ok(Self {
            name,
            hfq,
            config,
            weights,
            kv_cache,
            dn_state,
            scratch,
            slot_config,
        })
    }

    /// Load the tokenizer from this slot's HFQ metadata. Each slot technically
    /// carries its own tokenizer; callers should validate that two slots'
    /// tokenizers are compatible via `Tokenizer::is_compatible_with` before
    /// sharing. Returns the underlying `TokenizerError` on failure so callers
    /// can surface specific diagnostics (e.g. `MissingMergeResult` from a
    /// truncated quantizer output) rather than a generic "no tokenizer"
    /// message — see #203.
    pub fn load_tokenizer(&self) -> Result<Tokenizer, TokenizerError> {
        Tokenizer::from_hfq_metadata(&self.hfq.metadata_json)
    }

    /// Single-token forward pass. Writes logits into `self.scratch.logits`.
    pub fn forward(&mut self, gpu: &mut Gpu, token: u32, pos: usize) -> HipResult<()> {
        qwen35::forward_scratch(
            gpu,
            &self.weights,
            &self.config,
            token,
            pos,
            &mut self.kv_cache,
            &mut self.dn_state,
            &self.scratch,
        )
    }

    /// Reset the DeltaNet recurrent state and zero the KV write head.
    /// Does NOT shrink the KV allocation — callers track `seq_pos` separately.
    pub fn reset_state(&mut self, gpu: &mut Gpu) {
        self.kv_cache.compact_offset = 0;
        // Use stream-ordered memset when an active_stream is set (hot path
        // inside spec_step_dflash) to avoid null-stream host stalls. ~48
        // memsets/cycle on 27B when draft rollback triggers a reset.
        match gpu.active_stream.as_ref() {
            Some(stream) => {
                for s in &self.dn_state.s_matrices {
                    let _ = gpu.hip.memset_async(&s.buf, 0, s.buf.size(), stream);
                }
                for s in &self.dn_state.s_scales {
                    let _ = gpu.hip.memset_async(&s.buf, 0, s.buf.size(), stream);
                }
                for s in &self.dn_state.conv_states {
                    let _ = gpu.hip.memset_async(&s.buf, 0, s.buf.size(), stream);
                }
            }
            None => {
                for s in &self.dn_state.s_matrices {
                    let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
                }
                for s in &self.dn_state.s_scales {
                    let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
                }
                for s in &self.dn_state.conv_states {
                    let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
                }
            }
        }
    }
}

/// Qwen3.5 is the reference implementation of the arch-agnostic
/// [`SpecDecodeTarget`](hipfire_specdecode::SpecDecodeTarget) boundary: the
/// strategy crates (dflash / ddtree / mtp) drive draft→verify→accept through
/// this trait and never name a concrete arch. Methods that overlap with
/// `ModelSlot`'s inherent API delegate to it (fully-qualified so existing call
/// sites — including the demo examples — keep resolving to the inherent method).
impl hipfire_specdecode::SpecDecodeTarget for ModelSlot {
    fn name(&self) -> &str {
        &self.name
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn num_layers(&self) -> usize {
        self.config.layer_types.len()
    }

    fn kv_geometry(&self) -> (usize, usize) {
        (self.config.n_kv_heads, self.config.head_dim)
    }

    fn lm_head_weight(&self) -> &weights::WeightTensor {
        &self.weights.output
    }

    fn logits(&self) -> &GpuTensor {
        &self.scratch.logits
    }

    fn forward(&mut self, gpu: &mut Gpu, token: u32, pos: usize) -> HipResult<()> {
        ModelSlot::forward(self, gpu, token, pos)
    }

    fn reset_state(&mut self, gpu: &mut Gpu) {
        ModelSlot::reset_state(self, gpu)
    }

    fn load_tokenizer(&self) -> Result<Tokenizer, TokenizerError> {
        ModelSlot::load_tokenizer(self)
    }
}

/// Load + validate that two spec-decode slots expose compatible tokenizers
/// (identical vocab size and merge rules), returning the shared tokenizer.
///
/// Generic over [`SpecDecodeTarget`](hipfire_specdecode::SpecDecodeTarget) — the
/// check is arch-agnostic, so it works for any arch's slot, not just qwen35's
/// `ModelSlot`. Speculative decode requires the target and draft to tokenize
/// identically; a vocab-size match with divergent BPE merges is caught by the
/// round-trip probe.
fn load_compatible_tokenizer<T: hipfire_specdecode::SpecDecodeTarget>(
    target: &T,
    draft: &T,
) -> HipResult<Tokenizer> {
    let target_tok = target
        .load_tokenizer()
        .map_err(|e| hip_bridge::HipError::new(0, &format!("target tokenizer load failed: {e}")))?;
    let draft_tok = draft
        .load_tokenizer()
        .map_err(|e| hip_bridge::HipError::new(0, &format!("draft tokenizer load failed: {e}")))?;

    if target_tok.vocab_size() != draft_tok.vocab_size() {
        return Err(hip_bridge::HipError::new(
            0,
            &format!(
                "tokenizer mismatch: target vocab={}, draft vocab={}. \
                 Speculative decode requires identical vocabularies.",
                target_tok.vocab_size(),
                draft_tok.vocab_size()
            ),
        ));
    }

    // Sanity-check a round-trip on a common string — catches vocab-size match
    // but token-ID mismatch (different BPE merges producing same vocab count).
    let probe = "<|im_start|>user\nHello world\n<|im_end|>";
    let a = target_tok.encode(probe);
    let b = draft_tok.encode(probe);
    if a != b {
        return Err(hip_bridge::HipError::new(
            0,
            &format!(
                "tokenizer merge rules diverge: target={:?}, draft={:?}. \
                 Speculative decode requires identical tokenization.",
                &a, &b
            ),
        ));
    }

    Ok(target_tok)
}

/// A pair of target + draft slots sharing one `Gpu` and one tokenizer.
///
/// Phase 1 just carries both slots. Phase 2+ adds the `spec_decode_step`
/// method for the verify-and-accept loop.
pub struct SpecPair {
    pub target: ModelSlot,
    pub draft: ModelSlot,
    pub tokenizer: Tokenizer,
}

impl SpecPair {
    /// Load target and draft from separate HFQ files on the same `Gpu`.
    /// Validates that the two models share a compatible tokenizer before
    /// returning — speculative decode requires identical vocab + token IDs.
    pub fn load(
        gpu: &mut Gpu,
        target_path: &Path,
        draft_path: &Path,
        target_cfg: ModelSlotConfig,
        draft_cfg: ModelSlotConfig,
    ) -> HipResult<Self> {
        let target = ModelSlot::load(gpu, target_path, "target", target_cfg)?;
        let draft = ModelSlot::load(gpu, draft_path, "draft", draft_cfg)?;
        // Validated generically over `SpecDecodeTarget` — the compat check is
        // arch-agnostic and consumes the trait boundary (P2).
        let tokenizer = load_compatible_tokenizer(&target, &draft)?;
        Ok(Self {
            target,
            draft,
            tokenizer,
        })
    }

    /// Run a minimal smoke test: 8 forward passes on each slot with a dummy
    /// token sequence, ensuring neither model crashes and the logits buffers
    /// contain finite values. Returns `(target_ok, draft_ok)`.
    pub fn smoke_test(&mut self, gpu: &mut Gpu) -> HipResult<(bool, bool)> {
        // Token ID 1 is a safe placeholder for both Qwen3 and Qwen3.5; the
        // smoke test only checks that the forward pass runs without crashing
        // and produces finite logits.
        let probe_token: u32 = 1;
        for pos in 0..8 {
            self.target.forward(gpu, probe_token, pos)?;
        }
        for pos in 0..8 {
            self.draft.forward(gpu, probe_token, pos)?;
        }
        let target_logits = gpu.download_f32(&self.target.scratch.logits)?;
        let draft_logits = gpu.download_f32(&self.draft.scratch.logits)?;
        let target_ok = target_logits.iter().take(1024).all(|x| x.is_finite());
        let draft_ok = draft_logits.iter().take(1024).all(|x| x.is_finite());

        // Reset both after the smoke test so the caller starts from a clean
        // state at seq_pos=0.
        self.target.reset_state(gpu);
        self.draft.reset_state(gpu);

        Ok((target_ok, draft_ok))
    }
}

fn dflash_trace_position_from_env() -> Option<usize> {
    std::env::var("HIPFIRE_DFLASH_TRACE_POSITION")
        .ok()
        .and_then(|s| s.parse().ok())
}

fn dflash_trace_expected_token_from_env() -> Option<usize> {
    std::env::var("HIPFIRE_DFLASH_TRACE_EXPECTED_TOKEN")
        .ok()
        .and_then(|s| s.parse().ok())
}

fn dflash_force_serial_rollback_replay_from_env() -> bool {
    !matches!(
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_REPLAY")
            .ok()
            .as_deref(),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    )
}

/// `HIPFIRE_DFLASH_ROLLBACK_BATCHED_PREFILL=1` — replay a rejected block by
/// re-running the target over the committed prefix as ONE batched prefill,
/// instead of `accept_len + 1` sequential AR decodes.
///
/// This exists because the tape-free batched replay was UNREACHABLE. The serial
/// default is forced by `env_force_serial || !gdn_tape_available`, and
/// compact-resident Opus has no GDN-tape writer, so `!gdn_tape_available` is
/// permanently true for it — pinning every compact rollback to the serial path
/// even with the env override off. But "no tape" does not imply "must be
/// serial": the branch below it replays through `forward_prefill_batch`, which
/// needs no tape. Each serial step is a whole weight sweep, so at tau 2.6 the
/// rollback costs ~2.6 sweeps where the batched replay costs one.
///
/// DEFAULT-ON since 2026-08-24, and the reason is correctness before speed. The
/// serial path was the "conservative default while proving rollback parity";
/// measured against plain AR decode on Qwen3.8-27B/DFlash2 over a five-prompt
/// mix, greedy, it is the serial path that DIVERGES and the batched one that is
/// exact:
///
/// ```text
///     serial  (this off)  -> differs from plain AR
///     batched (this on)   -> BYTE-IDENTICAL to plain AR
/// ```
///
/// Deterministic across repeated runs both ways. Spec decode's whole guarantee
/// is that it cannot change the output, so a rollback that diverges from AR is
/// not the conservative choice — it is the incorrect one, and it had been the
/// default the entire time.
///
/// It is also faster, which is the smaller point: replay 470ms -> ~one sweep on
/// a partially-accepted cycle, decode 16.4 -> 18.8 tok/s on the code prompt.
///
/// `HIPFIRE_DFLASH_ROLLBACK_BATCHED_PREFILL=0` restores the serial replay.
fn dflash_rollback_batched_prefill_from_env() -> bool {
    !matches!(
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_BATCHED_PREFILL")
            .ok()
            .as_deref(),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    )
}

fn dflash_force_serial_rollback_replay(
    env_force_serial: bool,
    gdn_tape_available: bool,
    batched_prefill_replay: bool,
) -> bool {
    !batched_prefill_replay && (env_force_serial || !gdn_tape_available)
}

/// `HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY=1` — opt in to replacing serial
/// DFlash partial/reject rollback with committed-prefix verify plus GDN-tape
/// replay. Experimental until it passes the AR-parity gate.
fn dflash_prefix_verify_rollback_replay_from_env() -> bool {
    matches!(
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY")
            .ok()
            .as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

/// `HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES=1` — diagnostic-only: replay a
/// verify-captured GDN tape using the same Q8 stochastic requant frame sequence
/// that populated the tape, then restore the global frame counter. This tests
/// whether rollback drift is frame-source inconsistency rather than tape data.
fn dflash_verify_frame_rollback_replay_from_env() -> bool {
    matches!(
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES")
            .ok()
            .as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

/// `HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE=1` opts IN to the serial-source tape
/// rollback path: capture the committed prefix through the serial target path,
/// then commit DN state through token-major GDN tape replay instead of trusting
/// the serial/full-prefill DN result directly.
///
/// **Default-off as of 2026-07-19 — this path breaks spec-decode losslessness
/// (bug #21).** It was default-on as a "conservative" DN-commit, but the tape it
/// replays is the *batched verify* tape over the drafted block, so the hidden
/// states it feeds the replay depend on the drafted tokens. Committed output
/// therefore followed the drafter. Measured on qwen3.5-9b-mq4 + the engine
/// prompt, `HIPFIRE_DFLASH_ROLLBACK_COMPARE=1` at the most trivial possible
/// rollback (`pos=18 accepted=0 replay_steps=1` — zero accepted tokens, so no
/// speculative logic is involved at all):
///
/// * `serial-tape-state-compare` → **match** (the DN S/conv state is fine), but
/// * `input-compare` → mismatch `wo_residual_in[0]`, mean_abs 1.30e-2, max_abs 6.59
/// * `x-in-compare`  → mismatch `x_in[1]`, mean_abs 4.75e-2
/// * `wo-delta-compare` → 6 of 4096 words, max_abs 9.3e-10 (pure rounding, fine)
///
/// So the replay's *inputs* are wrong, not its arithmetic or the DN state it
/// produces. Turning it off makes all four drafters (f16, npu.oq8, npu.oq4.25+,
/// mq4) commit byte-identical tokens matching `--ar-baseline` while genuinely
/// differing in acceptance (30/31/33/30 cycles, τ 2.200/2.097/1.879/2.200), and
/// is also ~30% FASTER (≈6.1 vs ≈4.5 tok/s) since it skips the replay entirely.
fn dflash_serial_tape_rollback_replay_from_env() -> bool {
    matches!(
        // HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE: default-OFF; set 1/true/on/yes to
        // opt in to the (lossy) serial-source GDN tape rollback.
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE")
            .ok()
            .as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

fn dflash_compare_rollback_replay_from_env() -> bool {
    matches!(
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_COMPARE")
            .ok()
            .as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

fn dflash_rollback_fa_raw_atol_from_env() -> f32 {
    std::env::var("HIPFIRE_DFLASH_ROLLBACK_FA_RAW_ATOL")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn dflash_rollback_x_in_atol_from_env() -> f32 {
    std::env::var("HIPFIRE_DFLASH_ROLLBACK_X_IN_ATOL")
        .ok()
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.0)
}

fn dflash_rollback_logit_compare_steps_from_env() -> usize {
    std::env::var("HIPFIRE_DFLASH_ROLLBACK_LOGIT_COMPARE_STEPS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&steps| steps > 0)
        .map(|steps| steps.min(8))
        .unwrap_or(1)
}

/// Backing storage for a DeltaNetState snapshot. Holds device buffers sized
/// to match the source state's tensors. Allocate once per slot, reuse across
/// all speculative cycles.
pub struct DeltaNetSnapshot {
    s_matrix_bufs: Vec<DeviceBuffer>,
    s_scale_bufs: Vec<DeviceBuffer>,
    conv_state_bufs: Vec<DeviceBuffer>,
}

struct KvCacheRowsSnapshot {
    start_pos: usize,
    rows: usize,
    k_bufs: Vec<DeviceBuffer>,
    v_bufs: Vec<DeviceBuffer>,
    k_scale_bufs: Vec<DeviceBuffer>,
    v_scale_bufs: Vec<DeviceBuffer>,
}

impl KvCacheRowsSnapshot {
    fn new_for(
        gpu: &mut Gpu,
        kv_cache: &kv::KvCache,
        start_pos: usize,
        rows: usize,
    ) -> HipResult<Self> {
        let rows = if start_pos >= kv_cache.physical_cap {
            0
        } else {
            rows.min(kv_cache.physical_cap - start_pos)
        };
        Ok(Self {
            start_pos,
            rows,
            k_bufs: Self::save_tensor_rows(
                gpu,
                &kv_cache.k_gpu,
                kv_cache.physical_cap,
                start_pos,
                rows,
            )?,
            v_bufs: Self::save_tensor_rows(
                gpu,
                &kv_cache.v_gpu,
                kv_cache.physical_cap,
                start_pos,
                rows,
            )?,
            k_scale_bufs: Self::save_tensor_rows(
                gpu,
                &kv_cache.k_scales,
                kv_cache.physical_cap,
                start_pos,
                rows,
            )?,
            v_scale_bufs: Self::save_tensor_rows(
                gpu,
                &kv_cache.v_scales,
                kv_cache.physical_cap,
                start_pos,
                rows,
            )?,
        })
    }

    fn save_tensor_rows(
        gpu: &mut Gpu,
        tensors: &[GpuTensor],
        physical_cap: usize,
        start_pos: usize,
        rows: usize,
    ) -> HipResult<Vec<DeviceBuffer>> {
        if rows == 0 || physical_cap == 0 {
            return Ok(Vec::new());
        }
        let mut bufs = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let row_bytes = tensor.buf.size() / physical_cap;
            let bytes = row_bytes.saturating_mul(rows);
            let buf = gpu.hip.malloc(bytes)?;
            if let Err(e) =
                gpu.hip
                    .memcpy_dtod_at(&buf, 0, &tensor.buf, start_pos * row_bytes, bytes)
            {
                let _ = gpu.hip.free(buf);
                for b in bufs.drain(..) {
                    let _ = gpu.hip.free(b);
                }
                return Err(e);
            }
            bufs.push(buf);
        }
        Ok(bufs)
    }

    fn restore_to(&self, kv_cache: &mut kv::KvCache, gpu: &mut Gpu) -> HipResult<()> {
        Self::restore_tensor_rows(
            gpu,
            &self.k_bufs,
            &kv_cache.k_gpu,
            kv_cache.physical_cap,
            self.start_pos,
            self.rows,
        )?;
        Self::restore_tensor_rows(
            gpu,
            &self.v_bufs,
            &kv_cache.v_gpu,
            kv_cache.physical_cap,
            self.start_pos,
            self.rows,
        )?;
        Self::restore_tensor_rows(
            gpu,
            &self.k_scale_bufs,
            &kv_cache.k_scales,
            kv_cache.physical_cap,
            self.start_pos,
            self.rows,
        )?;
        Self::restore_tensor_rows(
            gpu,
            &self.v_scale_bufs,
            &kv_cache.v_scales,
            kv_cache.physical_cap,
            self.start_pos,
            self.rows,
        )
    }

    fn restore_tensor_rows(
        gpu: &mut Gpu,
        snapshots: &[DeviceBuffer],
        tensors: &[GpuTensor],
        physical_cap: usize,
        start_pos: usize,
        rows: usize,
    ) -> HipResult<()> {
        if rows == 0 || physical_cap == 0 {
            return Ok(());
        }
        for (snapshot, tensor) in snapshots.iter().zip(tensors.iter()) {
            let row_bytes = tensor.buf.size() / physical_cap;
            gpu.hip.memcpy_dtod_at(
                &tensor.buf,
                start_pos * row_bytes,
                snapshot,
                0,
                row_bytes.saturating_mul(rows),
            )?;
        }
        Ok(())
    }

    fn free_gpu(self, gpu: &mut Gpu) {
        for buf in self
            .k_bufs
            .into_iter()
            .chain(self.v_bufs.into_iter())
            .chain(self.k_scale_bufs.into_iter())
            .chain(self.v_scale_bufs.into_iter())
        {
            let _ = gpu.hip.free(buf);
        }
    }
}

impl DeltaNetSnapshot {
    /// Allocate backup buffers matching `state`'s shapes.
    ///
    /// A failed allocation frees the buffers already made: the snapshot has no `Drop`
    /// (freeing needs the GPU), so returning early used to leak them.
    pub fn new_for(gpu: &mut Gpu, state: &DeltaNetState) -> HipResult<Self> {
        let mut snap = Self {
            s_matrix_bufs: Vec::with_capacity(state.s_matrices.len()),
            s_scale_bufs: Vec::with_capacity(state.s_scales.len()),
            conv_state_bufs: Vec::with_capacity(state.conv_states.len()),
        };
        match snap.alloc_like(gpu, state) {
            Ok(()) => Ok(snap),
            Err(e) => {
                snap.free_gpu(gpu);
                Err(e)
            }
        }
    }

    /// Sized by each tensor's `byte_size()`, never its buffer's: the pool hands
    /// out buffers rounded up to a size bucket, so two states built from one
    /// config can carry different capacities. Copying `buf.size()` made a
    /// snapshot sized from the load-time state overrun when a later session's
    /// state drew a bigger bucket (`size <= dst.size` panic on the second
    /// DFlash request).
    fn alloc_like(&mut self, gpu: &mut Gpu, state: &DeltaNetState) -> HipResult<()> {
        for t in &state.s_matrices {
            self.s_matrix_bufs.push(gpu.hip.malloc(t.byte_size())?);
        }
        for t in &state.s_scales {
            self.s_scale_bufs.push(gpu.hip.malloc(t.byte_size())?);
        }
        for t in &state.conv_states {
            self.conv_state_bufs.push(gpu.hip.malloc(t.byte_size())?);
        }
        Ok(())
    }

    /// Copy live state → backup.
    pub fn save_from(&mut self, state: &DeltaNetState, gpu: &mut Gpu) -> HipResult<()> {
        for (dst, src) in self.s_matrix_bufs.iter().zip(state.s_matrices.iter()) {
            gpu.hip.memcpy_dtod(dst, &src.buf, src.byte_size())?;
        }
        for (dst, src) in self.s_scale_bufs.iter().zip(state.s_scales.iter()) {
            gpu.hip.memcpy_dtod(dst, &src.buf, src.byte_size())?;
        }
        for (dst, src) in self.conv_state_bufs.iter().zip(state.conv_states.iter()) {
            gpu.hip.memcpy_dtod(dst, &src.buf, src.byte_size())?;
        }
        Ok(())
    }

    /// Async copy live state → backup on `stream`.
    ///
    /// Caller owns cross-stream ordering. MTP trunk-spine uses this as an
    /// opt-in experiment to overlap DN snapshot copy with proposal work.
    pub fn save_from_async_on(
        &mut self,
        state: &DeltaNetState,
        gpu: &Gpu,
        stream: &Stream,
    ) -> HipResult<()> {
        for (dst, src) in self.s_matrix_bufs.iter().zip(state.s_matrices.iter()) {
            gpu.hip
                .memcpy_dtod_async_at(dst, 0, &src.buf, 0, src.byte_size(), stream)?;
        }
        for (dst, src) in self.s_scale_bufs.iter().zip(state.s_scales.iter()) {
            gpu.hip
                .memcpy_dtod_async_at(dst, 0, &src.buf, 0, src.byte_size(), stream)?;
        }
        for (dst, src) in self.conv_state_bufs.iter().zip(state.conv_states.iter()) {
            gpu.hip
                .memcpy_dtod_async_at(dst, 0, &src.buf, 0, src.byte_size(), stream)?;
        }
        Ok(())
    }

    /// Copy backup → live state (rewinds the recurrent state to the snapshot point).
    pub fn restore_to(&self, state: &mut DeltaNetState, gpu: &mut Gpu) -> HipResult<()> {
        for (src, dst) in self.s_matrix_bufs.iter().zip(state.s_matrices.iter()) {
            gpu.hip.memcpy_dtod(&dst.buf, src, src.size())?;
        }
        for (src, dst) in self.s_scale_bufs.iter().zip(state.s_scales.iter()) {
            gpu.hip.memcpy_dtod(&dst.buf, src, src.size())?;
        }
        for (src, dst) in self.conv_state_bufs.iter().zip(state.conv_states.iter()) {
            gpu.hip.memcpy_dtod(&dst.buf, src, src.size())?;
        }
        Ok(())
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        for buf in self
            .s_matrix_bufs
            .into_iter()
            .chain(self.s_scale_bufs.into_iter())
            .chain(self.conv_state_bufs.into_iter())
        {
            let _ = gpu.hip.free(buf);
        }
    }
}

#[derive(Debug)]
struct DeltaNetSnapshotDiff {
    family: &'static str,
    index: usize,
    bytes: usize,
    differing_bytes: usize,
    first_offset: usize,
    expected_byte: u8,
    actual_byte: u8,
    expected_f32: Option<f32>,
    actual_f32: Option<f32>,
    f32_stats: Option<F32DiffStats>,
}

enum QkvzaRouteCompare {
    Match,
    Mismatch(DeltaNetSnapshotDiff),
    Unsupported(&'static str),
}

#[allow(clippy::too_many_arguments)]
fn compare_batched_qkvza_dispatch(
    gpu: &mut Gpu,
    wqkv: &weights::WeightTensor,
    wz: &weights::WeightTensor,
    w_beta: &weights::WeightTensor,
    w_alpha: &weights::WeightTensor,
    x: &GpuTensor,
    qkv: &GpuTensor,
    z: &GpuTensor,
    beta: &GpuTensor,
    alpha: &GpuTensor,
    n_positions: usize,
) -> HipResult<QkvzaRouteCompare> {
    let same_dtype = wz.gpu_dtype == wqkv.gpu_dtype
        && w_beta.gpu_dtype == wqkv.gpu_dtype
        && w_alpha.gpu_dtype == wqkv.gpu_dtype;
    if !same_dtype {
        return Ok(QkvzaRouteCompare::Unsupported("mixed_qkvza_dtype"));
    }
    match wqkv.gpu_dtype {
        DType::Q8_0 => {
            if gpu.arch_caps.has_wmma() {
                gpu.gemm_qkvza_q8_0_wmma(
                    &wqkv.buf,
                    &wz.buf,
                    &w_beta.buf,
                    &w_alpha.buf,
                    x,
                    qkv,
                    z,
                    beta,
                    alpha,
                    wqkv.m,
                    wz.m,
                    w_beta.m,
                    w_alpha.m,
                    wqkv.k,
                    n_positions,
                )?;
            } else {
                gpu.gemm_q8_0_batched_chunked(&wqkv.buf, x, qkv, wqkv.m, wqkv.k, n_positions)?;
                gpu.gemm_q8_0_batched_chunked(&wz.buf, x, z, wz.m, wz.k, n_positions)?;
                gpu.gemm_q8_0_batched_chunked(
                    &w_beta.buf,
                    x,
                    beta,
                    w_beta.m,
                    w_beta.k,
                    n_positions,
                )?;
                gpu.gemm_q8_0_batched_chunked(
                    &w_alpha.buf,
                    x,
                    alpha,
                    w_alpha.m,
                    w_alpha.k,
                    n_positions,
                )?;
            }
        }
        DType::F32 => {
            gpu.gemm_f32_register_tiled(&wqkv.buf, x, qkv, wqkv.m, wqkv.k, n_positions)?;
            gpu.gemm_f32_register_tiled(&wz.buf, x, z, wz.m, wz.k, n_positions)?;
            gpu.gemm_f32_register_tiled(&w_beta.buf, x, beta, w_beta.m, w_beta.k, n_positions)?;
            gpu.gemm_f32_register_tiled(&w_alpha.buf, x, alpha, w_alpha.m, w_alpha.k, n_positions)?;
        }
        DType::F16 | DType::BF16 => {
            gpu.fused_qkvza_f16_xf32_batched(
                &wqkv.buf,
                &wz.buf,
                &w_beta.buf,
                &w_alpha.buf,
                x,
                qkv,
                z,
                beta,
                alpha,
                wqkv.m,
                wz.m,
                w_beta.m,
                w_alpha.m,
                wqkv.k,
                n_positions,
            )?;
        }
        DType::MQ4G256 | DType::HFQ4G256 => {
            gpu.gemm_qkvza_hfq4g256_exact(
                &wqkv.buf,
                &wz.buf,
                &w_beta.buf,
                &w_alpha.buf,
                x,
                qkv,
                z,
                beta,
                alpha,
                wqkv.m,
                wz.m,
                w_beta.m,
                w_alpha.m,
                wqkv.k,
                n_positions,
            )?;
        }
        DType::MQ6G256 | DType::HFQ6G256 => {
            gpu.gemm_qkvza_hfq6g256(
                &wqkv.buf,
                &wz.buf,
                &w_beta.buf,
                &w_alpha.buf,
                x,
                qkv,
                z,
                beta,
                alpha,
                wqkv.m,
                wz.m,
                w_beta.m,
                w_alpha.m,
                wqkv.k,
                n_positions,
            )?;
        }
        DType::MQ3G256Lloyd => {
            gpu.gemm_qkvza_mq3g256_lloyd_wmma(
                &wqkv.buf,
                &wz.buf,
                &w_beta.buf,
                &w_alpha.buf,
                x,
                qkv,
                z,
                beta,
                alpha,
                wqkv.m,
                wz.m,
                w_beta.m,
                w_alpha.m,
                wqkv.k,
                n_positions,
            )?;
        }
        DType::MQ4G256Lloyd => {
            gpu.gemm_qkvza_mq4g256_lloyd_wmma(
                &wqkv.buf,
                &wz.buf,
                &w_beta.buf,
                &w_alpha.buf,
                x,
                qkv,
                z,
                beta,
                alpha,
                wqkv.m,
                wz.m,
                w_beta.m,
                w_alpha.m,
                wqkv.k,
                n_positions,
            )?;
        }
        DType::MQ3G256 | DType::HFQ3G256 => {
            if gpu.arch_caps.has_wmma() {
                gpu.gemm_qkvza_hfq3g256_wmma(
                    &wqkv.buf,
                    &wz.buf,
                    &w_beta.buf,
                    &w_alpha.buf,
                    x,
                    qkv,
                    z,
                    beta,
                    alpha,
                    wqkv.m,
                    wz.m,
                    w_beta.m,
                    w_alpha.m,
                    wqkv.k,
                    n_positions,
                )?;
            } else {
                gpu.gemm_qkvza_hfq3g256(
                    &wqkv.buf,
                    &wz.buf,
                    &w_beta.buf,
                    &w_alpha.buf,
                    x,
                    qkv,
                    z,
                    beta,
                    alpha,
                    wqkv.m,
                    wz.m,
                    w_beta.m,
                    w_alpha.m,
                    wqkv.k,
                    n_positions,
                )?;
            }
        }
        DType::HFP4G32 | DType::MFP4G32 => {
            gpu.gemm_qkvza_hfp4g32(
                &wqkv.buf,
                &wz.buf,
                &w_beta.buf,
                &w_alpha.buf,
                x,
                qkv,
                z,
                beta,
                alpha,
                wqkv.m,
                wz.m,
                w_beta.m,
                w_alpha.m,
                wqkv.k,
                n_positions,
            )?;
        }
        _ => return Ok(QkvzaRouteCompare::Unsupported("unsupported_qkvza_dtype")),
    }
    Ok(QkvzaRouteCompare::Match)
}

fn compare_device_buffer_to_snapshot(
    gpu: &Gpu,
    family: &'static str,
    index: usize,
    actual: &DeviceBuffer,
    expected: &DeviceBuffer,
) -> HipResult<Option<DeltaNetSnapshotDiff>> {
    let bytes = actual.size();
    if bytes != expected.size() {
        return Ok(Some(DeltaNetSnapshotDiff {
            family,
            index,
            bytes,
            differing_bytes: bytes.max(expected.size()),
            first_offset: 0,
            expected_byte: 0,
            actual_byte: 0,
            expected_f32: None,
            actual_f32: None,
            f32_stats: None,
        }));
    }
    let mut actual_host = vec![0u8; bytes];
    let mut expected_host = vec![0u8; bytes];
    gpu.hip.memcpy_dtoh(&mut actual_host, actual)?;
    gpu.hip.memcpy_dtoh(&mut expected_host, expected)?;
    let mut first: Option<usize> = None;
    let mut differing = 0usize;
    for (i, (a, e)) in actual_host.iter().zip(expected_host.iter()).enumerate() {
        if a != e {
            differing += 1;
            first.get_or_insert(i);
        }
    }
    Ok(first.map(|first_offset| DeltaNetSnapshotDiff {
        family,
        index,
        bytes,
        differing_bytes: differing,
        first_offset,
        expected_byte: expected_host[first_offset],
        actual_byte: actual_host[first_offset],
        expected_f32: first_mismatched_f32(&expected_host, first_offset),
        actual_f32: first_mismatched_f32(&actual_host, first_offset),
        f32_stats: f32_diff_stats(&actual_host, &expected_host),
    }))
}

fn compare_device_buffer_prefix_to_snapshot(
    gpu: &Gpu,
    family: &'static str,
    index: usize,
    actual: &DeviceBuffer,
    expected: &DeviceBuffer,
    bytes: usize,
) -> HipResult<Option<DeltaNetSnapshotDiff>> {
    if bytes > actual.size() || bytes > expected.size() {
        return Ok(Some(DeltaNetSnapshotDiff {
            family,
            index,
            bytes,
            differing_bytes: bytes,
            first_offset: 0,
            expected_byte: 0,
            actual_byte: 0,
            expected_f32: None,
            actual_f32: None,
            f32_stats: None,
        }));
    }
    let mut actual_host = vec![0u8; bytes];
    let mut expected_host = vec![0u8; bytes];
    gpu.hip.memcpy_dtoh(&mut actual_host, actual)?;
    gpu.hip.memcpy_dtoh(&mut expected_host, expected)?;
    let mut first: Option<usize> = None;
    let mut differing = 0usize;
    for (i, (a, e)) in actual_host.iter().zip(expected_host.iter()).enumerate() {
        if a != e {
            differing += 1;
            first.get_or_insert(i);
        }
    }
    Ok(first.map(|first_offset| DeltaNetSnapshotDiff {
        family,
        index,
        bytes,
        differing_bytes: differing,
        first_offset,
        expected_byte: expected_host[first_offset],
        actual_byte: actual_host[first_offset],
        expected_f32: first_mismatched_f32(&expected_host, first_offset),
        actual_f32: first_mismatched_f32(&actual_host, first_offset),
        f32_stats: f32_diff_stats(&actual_host, &expected_host),
    }))
}

fn compare_projection_delta_prefix_to_snapshot(
    gpu: &Gpu,
    family: &'static str,
    index: usize,
    actual_total: &DeviceBuffer,
    actual_residual: &DeviceBuffer,
    expected_total: &DeviceBuffer,
    expected_residual: &DeviceBuffer,
    bytes: usize,
) -> HipResult<Option<DeltaNetSnapshotDiff>> {
    if bytes > actual_total.size()
        || bytes > actual_residual.size()
        || bytes > expected_total.size()
        || bytes > expected_residual.size()
        || bytes % 4 != 0
    {
        return Ok(Some(DeltaNetSnapshotDiff {
            family,
            index,
            bytes,
            differing_bytes: bytes,
            first_offset: 0,
            expected_byte: 0,
            actual_byte: 0,
            expected_f32: None,
            actual_f32: None,
            f32_stats: None,
        }));
    }
    let mut actual_total_host = vec![0u8; bytes];
    let mut actual_residual_host = vec![0u8; bytes];
    let mut expected_total_host = vec![0u8; bytes];
    let mut expected_residual_host = vec![0u8; bytes];
    gpu.hip.memcpy_dtoh(&mut actual_total_host, actual_total)?;
    gpu.hip
        .memcpy_dtoh(&mut actual_residual_host, actual_residual)?;
    gpu.hip
        .memcpy_dtoh(&mut expected_total_host, expected_total)?;
    gpu.hip
        .memcpy_dtoh(&mut expected_residual_host, expected_residual)?;

    let mut actual_delta = Vec::with_capacity(bytes);
    let mut expected_delta = Vec::with_capacity(bytes);
    for (
        ((actual_total_word, actual_residual_word), expected_total_word),
        expected_residual_word,
    ) in actual_total_host
        .chunks_exact(4)
        .zip(actual_residual_host.chunks_exact(4))
        .zip(expected_total_host.chunks_exact(4))
        .zip(expected_residual_host.chunks_exact(4))
    {
        let actual_total_value = f32::from_ne_bytes([
            actual_total_word[0],
            actual_total_word[1],
            actual_total_word[2],
            actual_total_word[3],
        ]);
        let actual_residual_value = f32::from_ne_bytes([
            actual_residual_word[0],
            actual_residual_word[1],
            actual_residual_word[2],
            actual_residual_word[3],
        ]);
        let expected_total_value = f32::from_ne_bytes([
            expected_total_word[0],
            expected_total_word[1],
            expected_total_word[2],
            expected_total_word[3],
        ]);
        let expected_residual_value = f32::from_ne_bytes([
            expected_residual_word[0],
            expected_residual_word[1],
            expected_residual_word[2],
            expected_residual_word[3],
        ]);
        actual_delta.extend_from_slice(&(actual_total_value - actual_residual_value).to_ne_bytes());
        expected_delta
            .extend_from_slice(&(expected_total_value - expected_residual_value).to_ne_bytes());
    }

    let mut first: Option<usize> = None;
    let mut differing = 0usize;
    for (i, (a, e)) in actual_delta.iter().zip(expected_delta.iter()).enumerate() {
        if a != e {
            differing += 1;
            first.get_or_insert(i);
        }
    }
    Ok(first.map(|first_offset| DeltaNetSnapshotDiff {
        family,
        index,
        bytes,
        differing_bytes: differing,
        first_offset,
        expected_byte: expected_delta[first_offset],
        actual_byte: actual_delta[first_offset],
        expected_f32: first_mismatched_f32(&expected_delta, first_offset),
        actual_f32: first_mismatched_f32(&actual_delta, first_offset),
        f32_stats: f32_diff_stats(&actual_delta, &expected_delta),
    }))
}

fn compare_delta_net_state_to_snapshot(
    gpu: &Gpu,
    actual: &DeltaNetState,
    expected: &DeltaNetSnapshot,
) -> HipResult<Option<DeltaNetSnapshotDiff>> {
    for (i, (actual, expected)) in actual
        .s_matrices
        .iter()
        .zip(expected.s_matrix_bufs.iter())
        .enumerate()
    {
        if let Some(diff) =
            compare_device_buffer_to_snapshot(gpu, "s_matrix", i, &actual.buf, expected)?
        {
            return Ok(Some(diff));
        }
    }
    for (i, (actual, expected)) in actual
        .s_scales
        .iter()
        .zip(expected.s_scale_bufs.iter())
        .enumerate()
    {
        if let Some(diff) =
            compare_device_buffer_to_snapshot(gpu, "s_scale", i, &actual.buf, expected)?
        {
            return Ok(Some(diff));
        }
    }
    for (i, (actual, expected)) in actual
        .conv_states
        .iter()
        .zip(expected.conv_state_bufs.iter())
        .enumerate()
    {
        if let Some(diff) =
            compare_device_buffer_to_snapshot(gpu, "conv_state", i, &actual.buf, expected)?
        {
            return Ok(Some(diff));
        }
    }
    Ok(None)
}

fn compare_delta_net_layer_to_snapshot(
    gpu: &Gpu,
    actual: &DeltaNetState,
    expected: &DeltaNetSnapshot,
    index: usize,
) -> HipResult<Option<DeltaNetSnapshotDiff>> {
    if let (Some(actual), Some(expected)) = (
        actual.s_matrices.get(index),
        expected.s_matrix_bufs.get(index),
    ) {
        if let Some(diff) =
            compare_device_buffer_to_snapshot(gpu, "s_matrix", index, &actual.buf, expected)?
        {
            return Ok(Some(diff));
        }
    }
    if let (Some(actual), Some(expected)) =
        (actual.s_scales.get(index), expected.s_scale_bufs.get(index))
    {
        if let Some(diff) =
            compare_device_buffer_to_snapshot(gpu, "s_scale", index, &actual.buf, expected)?
        {
            return Ok(Some(diff));
        }
    }
    if let (Some(actual), Some(expected)) = (
        actual.conv_states.get(index),
        expected.conv_state_bufs.get(index),
    ) {
        if let Some(diff) =
            compare_device_buffer_to_snapshot(gpu, "conv_state", index, &actual.buf, expected)?
        {
            return Ok(Some(diff));
        }
    }
    Ok(None)
}

fn rollback_input_diff_context(
    config: &qwen35::Qwen35Config,
    tape: &GdnTape,
    diff: &DeltaNetSnapshotDiff,
    base_position: usize,
) -> String {
    let float_index = diff.first_offset / 4;
    let byte_in_float = diff.first_offset % 4;
    let value_context = match (diff.actual_f32, diff.expected_f32) {
        (Some(actual), Some(expected)) => {
            format!(" actual_f32={actual:.8e} expected_f32={expected:.8e}")
        }
        _ => String::new(),
    };
    let stats_context = diff
        .f32_stats
        .as_ref()
        .map(|stats| {
            format!(
                " f32_words={} f32_bit_diff_words={} max_abs={:.8e} mean_abs={:.8e} max_rel={:.8e}",
                stats.words,
                stats.bit_different_words,
                stats.max_abs,
                stats.mean_abs,
                stats.max_rel
            )
        })
        .unwrap_or_default();
    let row_context = |row_stride: usize| {
        if row_stride == 0 {
            return None;
        }
        let row = float_index / row_stride;
        let elem = float_index % row_stride;
        Some((row, base_position + row, elem))
    };
    match diff.family {
        "fa_bridge_q" | "fa_bridge_q_norm" | "fa_bridge_attn_raw" | "fa_bridge_attn_out" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.fa_q_dim) {
                let head = elem / config.head_dim;
                let dim = elem % config.head_dim;
                format!(
                    " row={} logical_pos={} elem={} head={} head_dim={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, head, dim, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        "fa_bridge_q_full" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.fa_q_full_dim) {
                let gate_split = if elem >= tape.fa_q_dim { "gate" } else { "q" };
                let split_elem = elem % tape.fa_q_dim;
                let head = split_elem / config.head_dim;
                let dim = split_elem % config.head_dim;
                format!(
                    " row={} logical_pos={} elem={} split={} split_elem={} head={} head_dim={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, gate_split, split_elem, head, dim, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        "fa_bridge_k" | "fa_bridge_v" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.fa_kv_dim) {
                let head = elem / config.head_dim;
                let dim = elem % config.head_dim;
                format!(
                    " row={} logical_pos={} elem={} kv_head={} head_dim={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, head, dim, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        "fa_bridge_input" | "fa_bridge_x" | "fa_bridge_wo_residual" | "fa_bridge_layer_out" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.x_in_dim) {
                format!(
                    " row={} logical_pos={} hidden_elem={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        "x_in"
        | "wo_residual_in"
        | "attn_residual"
        | "wo_projection_delta"
        | "ffn_input"
        | "w_down_residual_in"
        | "layer_out" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.x_in_dim) {
                format!(
                    " row={} logical_pos={} hidden_elem={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        "qkv" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.qkv_dim) {
                format!(
                    " row={} logical_pos={} qkv_elem={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        "ffn_gate" | "ffn_up" | "w_down_input" => {
            if let Some((row, logical_pos, elem)) = row_context(tape.ffn_dim) {
                format!(
                    " row={} logical_pos={} ffn_elem={} byte_in_f32={}{}{}",
                    row, logical_pos, elem, byte_in_float, value_context, stats_context
                )
            } else {
                format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}")
            }
        }
        _ => format!(" byte_in_f32={byte_in_float}{value_context}{stats_context}"),
    }
}

fn rollback_frame_order_context(
    tape: &GdnTape,
    diff: &DeltaNetSnapshotDiff,
    serial_frame_start: u32,
    replay_steps: usize,
) -> String {
    let row_dim = match diff.family {
        "qkv" => Some(tape.qkv_dim),
        "alpha" | "beta" | "gdn_alpha" | "gdn_beta" | "gdn_alpha_raw" | "gdn_beta_raw" => {
            Some(tape.n_v_heads)
        }
        "q_raw" | "k_raw" | "fused_q_raw" | "fused_k_raw" => Some(tape.k_dim),
        "v" | "q" | "k" | "attn_out" | "normed" | "wo_input" | "gdn_q" | "gdn_k" | "gdn_v"
        | "fused_v" | "fused_alpha" | "fused_beta" => Some(tape.v_dim),
        "x_in"
        | "wo_residual_in"
        | "attn_residual"
        | "wo_projection_delta"
        | "ffn_input"
        | "w_down_residual_in"
        | "layer_out"
        | "next_x_in" => Some(tape.x_in_dim),
        "ffn_gate" | "ffn_up" | "w_down_input" => Some(tape.ffn_dim),
        _ => None,
    };
    let Some(row_dim) = row_dim.filter(|dim| *dim > 0) else {
        return String::new();
    };
    let row = diff.first_offset / (row_dim * 4);
    let n_la_layers = tape.x_in_bufs.len();
    if row >= replay_steps || diff.index >= n_la_layers {
        return String::new();
    }
    let serial_frame = serial_frame_start.wrapping_add((row * n_la_layers + diff.index) as u32);
    let layer_major_frame =
        serial_frame_start.wrapping_add((diff.index * replay_steps + row) as u32);
    format!(
        " serial_frame={} layer_major_frame={} frame_delta={}",
        serial_frame,
        layer_major_frame,
        (layer_major_frame as i64) - (serial_frame as i64),
    )
}

fn rollback_snapshot_diff_context(diff: &DeltaNetSnapshotDiff) -> String {
    let value_context = match (diff.actual_f32, diff.expected_f32) {
        (Some(actual), Some(expected)) => {
            format!(" actual_f32={actual:.8e} expected_f32={expected:.8e}")
        }
        _ => String::new(),
    };
    let stats_context = diff
        .f32_stats
        .as_ref()
        .map(|stats| {
            format!(
                " f32_words={} f32_bit_diff_words={} max_abs={:.8e} mean_abs={:.8e} max_rel={:.8e}",
                stats.words,
                stats.bit_different_words,
                stats.max_abs,
                stats.mean_abs,
                stats.max_rel
            )
        })
        .unwrap_or_default();
    format!("{value_context}{stats_context}")
}

/// A series of `n_slots` `DeltaNetSnapshot` slots, used by the tape-replay
/// rollback path. After each verify forward step writes its post-state into
/// the next slot, `restore_from(accept_len + 1)` jumps the live DN state
/// to exactly `start + accept_len + 1` positions of advance — no replay
/// loop needed.
///
/// VRAM cost: `n_slots × (one DeltaNetSnapshot)`. For Qwen3.5-4B and
/// `n_slots = B + 1 = 17`, that's roughly 100 MB; for 9B it scales with
/// the hybrid layer count.
pub struct DeltaNetTape {
    pub slots: Vec<DeltaNetSnapshot>,
}

/// Innovation tape for the GatedDeltaNet recurrence. During a batched verify
/// forward we capture the per-LA-layer pre-conv1d `qkv` projection, the raw
/// `(alpha,beta)` projections, and the post-sigmoid `(α, β)` for every block
/// position, plus post fused-gate+conv outputs for rollback diagnostics. On
/// rollback we replay conv1d + QK-norm + repeat-interleave + GDN for
/// `accept_len + 1` steps against the pre-verify DN snapshot — advancing both
/// S-state AND conv_state correctly, no full target re-run needed.
///
/// Why pre-conv1d qkv instead of post-conv1d (q, k, v): conv_state is a
/// recurrent buffer advanced by conv1d_silu_split. If we skipped conv1d on
/// replay the next verify would see a stale conv_state reflecting the
/// previous full-B aborted trajectory rather than the accepted prefix —
/// small numerical drift that empirically halves τ on our 4B hybrid target.
/// Running conv1d from the captured qkv advances conv_state to the right
/// place.
pub struct GdnTape {
    pub max_n: usize,
    pub x_in_dim: usize,
    pub qkv_dim: usize,
    pub ffn_dim: usize,
    pub fa_q_full_dim: usize,
    pub fa_q_dim: usize,
    pub fa_kv_dim: usize,
    pub v_dim: usize,
    pub k_dim: usize,
    pub n_v_heads: usize,
    pub n_key_heads: usize,
    pub value_head_dim: usize,
    pub key_head_dim: usize,
    /// `fa_bridge_valid[i]` means tape slot `i` is the first LinearAttention
    /// slot after a FullAttention layer, so the FA bridge diagnostic buffers
    /// below are populated at index `i`.
    pub fa_bridge_valid: Vec<bool>,
    /// Per-LA-layer [max_n x hidden_dim] F32 — normalized/rotated activation
    /// fed to the layer's qkv projection. Diagnostic-only; lets rollback
    /// compare distinguish projection-input drift from qkv kernel drift.
    pub x_in_bufs: Vec<GpuTensor>,
    /// FullAttention bridge input keyed by the following LA slot.
    pub fa_bridge_input_bufs: Vec<GpuTensor>,
    /// FullAttention normalized/rotated QKV input keyed by the following LA slot.
    pub fa_bridge_x_bufs: Vec<GpuTensor>,
    /// FullAttention raw/full Q projection keyed by the following LA slot.
    pub fa_bridge_q_full_bufs: Vec<GpuTensor>,
    /// FullAttention Q after per-head q_norm, before RoPE.
    pub fa_bridge_q_norm_bufs: Vec<GpuTensor>,
    /// FullAttention post-RoPE Q keyed by the following LA slot.
    pub fa_bridge_q_bufs: Vec<GpuTensor>,
    /// FullAttention post-RoPE K keyed by the following LA slot.
    pub fa_bridge_k_bufs: Vec<GpuTensor>,
    /// FullAttention V keyed by the following LA slot.
    pub fa_bridge_v_bufs: Vec<GpuTensor>,
    /// FullAttention raw attention output before the optional output gate.
    pub fa_bridge_attn_raw_bufs: Vec<GpuTensor>,
    /// FullAttention post-attention output keyed by the following LA slot.
    pub fa_bridge_attn_out_bufs: Vec<GpuTensor>,
    /// FullAttention hidden state after `wo` residual, before the FFN.
    pub fa_bridge_wo_residual_bufs: Vec<GpuTensor>,
    /// FullAttention hidden state after its FFN residual.
    pub fa_bridge_layer_out_bufs: Vec<GpuTensor>,
    /// Per-LA-layer [max_n × qkv_dim] F32 — raw qkvza projection output.
    pub qkv_bufs: Vec<GpuTensor>,
    /// Per-LA-layer [max_n × n_v_heads] F32 — post-sigmoid_alpha_gate.
    pub alpha_bufs: Vec<GpuTensor>,
    pub beta_bufs: Vec<GpuTensor>,
    /// Per-LA-layer [max_n × n_v_heads] F32 — raw gate projections before
    /// sigmoid/alpha-gate. Used by the rollback diagnostic that replays the
    /// same fused gate+conv kernel shape as serial decode.
    pub alpha_raw_bufs: Vec<GpuTensor>,
    pub beta_raw_bufs: Vec<GpuTensor>,
    /// Per-LA-layer post fused-gate+conv outputs. These diagnostic captures let
    /// rollback compare stop before QK norm and GDN.
    pub q_raw_bufs: Vec<GpuTensor>,
    pub k_raw_bufs: Vec<GpuTensor>,
    pub v_bufs: Vec<GpuTensor>,
    /// Per-LA-layer post QK-norm/repeat outputs fed into GDN.
    pub q_bufs: Vec<GpuTensor>,
    pub k_bufs: Vec<GpuTensor>,
    /// Per-LA-layer post-GDN output, before gated output norm.
    pub attn_out_bufs: Vec<GpuTensor>,
    /// Per-LA-layer gated output norm result, before `wo`.
    pub normed_bufs: Vec<GpuTensor>,
    /// Per-LA-layer input passed to LA `wo` after any MQ rotation.
    pub wo_input_bufs: Vec<GpuTensor>,
    /// Per-LA-layer hidden state used as the LA `wo` residual input.
    pub wo_residual_in_bufs: Vec<GpuTensor>,
    /// Per-LA-layer hidden state after LA `wo` residual, before the FFN.
    pub attn_residual_bufs: Vec<GpuTensor>,
    /// Per-LA-layer normalized/rotated input fed to the FFN gate/up projections.
    pub ffn_input_bufs: Vec<GpuTensor>,
    /// Per-LA-layer FFN gate projection output.
    pub ffn_gate_bufs: Vec<GpuTensor>,
    /// Per-LA-layer FFN up projection output.
    pub ffn_up_bufs: Vec<GpuTensor>,
    /// Per-LA-layer hidden state used as the FFN `w_down` residual input.
    pub w_down_residual_in_bufs: Vec<GpuTensor>,
    /// Per-LA-layer SwiGLU output passed to FFN `w_down`.
    pub w_down_input_bufs: Vec<GpuTensor>,
    /// Per-LA-layer hidden state after the layer FFN residual.
    pub layer_out_bufs: Vec<GpuTensor>,
    /// Replay scratch (shared across layers — serial replay is fine).
    pub q_raw_scratch: GpuTensor, // [max_n × k_dim]
    pub k_raw_scratch: GpuTensor, // [max_n × k_dim]
    pub v_scratch: GpuTensor,     // [max_n × v_dim]
    pub q_scratch: GpuTensor,     // [max_n × v_dim] (post repeat-interleave)
    pub k_scratch: GpuTensor,     // [max_n × v_dim]
    pub alpha_scratch: GpuTensor, // [max_n × n_v_heads]
    pub beta_scratch: GpuTensor,  // [max_n × n_v_heads]
    pub attn_scratch: GpuTensor,  // [max_n × v_dim]
    /// Diagnostic metadata for Q8 GDN verify captures that force per-token,
    /// token-major stochastic requant frames.
    pub q8_requant_frame_base: Option<u32>,
    pub q8_requant_frame_layers: usize,
    /// Absolute sequence position of tape row 0. Every replay derives the Q8
    /// requant seed from `base_position + step`, so replayed rounding matches
    /// what an AR run at those same positions would produce (issue #17).
    ///
    /// Set at capture time — see [`GdnTape::set_base_position`], called from
    /// `verify_dflash_block_inner` with the verify block's `start_pos` and
    /// from every diagnostic capture that fills a fresh tape.
    pub base_position: usize,
}

#[derive(Clone, Copy)]
enum GdnReplayFrameOrder {
    Natural,
    LayerMajor { base: u32 },
}

impl GdnReplayFrameOrder {
    fn set_before_gdn(self, gpu: &mut Gpu, la_idx: usize, step: usize, replay_steps: usize) {
        if let Self::LayerMajor { base } = self {
            gpu.debug_set_gdn_requant_frame(
                base.wrapping_add((la_idx * replay_steps + step) as u32),
            );
        }
    }
}

fn fa_bridge_valid_slots(config: &qwen35::Qwen35Config) -> Vec<bool> {
    let n_la_layers = config
        .layer_types
        .iter()
        .filter(|t| **t == qwen35::LayerType::LinearAttention)
        .count();
    let mut valid = vec![false; n_la_layers];
    let mut next_la_slot = 0usize;
    let mut pending_fa_bridge = false;
    for layer_type in &config.layer_types {
        match layer_type {
            qwen35::LayerType::FullAttention => pending_fa_bridge = true,
            qwen35::LayerType::LinearAttention => {
                if next_la_slot < n_la_layers {
                    valid[next_la_slot] = pending_fa_bridge;
                }
                next_la_slot += 1;
                pending_fa_bridge = false;
            }
        }
    }
    valid
}

impl GdnTape {
    pub fn new_for_config(
        gpu: &mut Gpu,
        config: &qwen35::Qwen35Config,
        max_n: usize,
    ) -> HipResult<Self> {
        let k_dim = config.linear_num_key_heads * config.linear_key_head_dim;
        let v_dim = config.linear_num_value_heads * config.linear_value_head_dim;
        let x_in_dim = config.dim;
        let qkv_dim = k_dim * 2 + v_dim;
        let ffn_dim = config.hidden_dim;
        let fa_q_dim = config.n_heads * config.head_dim;
        let fa_q_full_dim = fa_q_dim * if config.attn_output_gate { 2 } else { 1 };
        let fa_kv_dim = config.n_kv_heads * config.head_dim;
        let n_v_heads = config.linear_num_value_heads;
        let n_key_heads = config.linear_num_key_heads;
        let n_la_layers = config
            .layer_types
            .iter()
            .filter(|t| **t == qwen35::LayerType::LinearAttention)
            .count();
        let fa_bridge_valid = fa_bridge_valid_slots(config);

        let mut x_in_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_input_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_x_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_q_full_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_q_norm_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_q_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_k_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_v_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_attn_raw_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_attn_out_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_wo_residual_bufs = Vec::with_capacity(n_la_layers);
        let mut fa_bridge_layer_out_bufs = Vec::with_capacity(n_la_layers);
        let mut qkv_bufs = Vec::with_capacity(n_la_layers);
        let mut alpha_bufs = Vec::with_capacity(n_la_layers);
        let mut beta_bufs = Vec::with_capacity(n_la_layers);
        let mut alpha_raw_bufs = Vec::with_capacity(n_la_layers);
        let mut beta_raw_bufs = Vec::with_capacity(n_la_layers);
        let mut q_raw_bufs = Vec::with_capacity(n_la_layers);
        let mut k_raw_bufs = Vec::with_capacity(n_la_layers);
        let mut v_bufs = Vec::with_capacity(n_la_layers);
        let mut q_bufs = Vec::with_capacity(n_la_layers);
        let mut k_bufs = Vec::with_capacity(n_la_layers);
        let mut attn_out_bufs = Vec::with_capacity(n_la_layers);
        let mut normed_bufs = Vec::with_capacity(n_la_layers);
        let mut wo_input_bufs = Vec::with_capacity(n_la_layers);
        let mut wo_residual_in_bufs = Vec::with_capacity(n_la_layers);
        let mut attn_residual_bufs = Vec::with_capacity(n_la_layers);
        let mut ffn_input_bufs = Vec::with_capacity(n_la_layers);
        let mut ffn_gate_bufs = Vec::with_capacity(n_la_layers);
        let mut ffn_up_bufs = Vec::with_capacity(n_la_layers);
        let mut w_down_residual_in_bufs = Vec::with_capacity(n_la_layers);
        let mut w_down_input_bufs = Vec::with_capacity(n_la_layers);
        let mut layer_out_bufs = Vec::with_capacity(n_la_layers);
        for _ in 0..n_la_layers {
            x_in_bufs.push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_input_bufs
                .push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_x_bufs.push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_q_full_bufs
                .push(gpu.alloc_tensor(&[max_n * fa_q_full_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_q_norm_bufs
                .push(gpu.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_q_bufs.push(gpu.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_k_bufs
                .push(gpu.alloc_tensor(&[max_n * fa_kv_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_v_bufs
                .push(gpu.alloc_tensor(&[max_n * fa_kv_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_attn_raw_bufs
                .push(gpu.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_attn_out_bufs
                .push(gpu.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_wo_residual_bufs
                .push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            fa_bridge_layer_out_bufs
                .push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            qkv_bufs.push(gpu.alloc_tensor(&[max_n * qkv_dim], hipfire_rdna::DType::F32)?);
            alpha_bufs.push(gpu.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
            beta_bufs.push(gpu.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
            alpha_raw_bufs.push(gpu.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
            beta_raw_bufs.push(gpu.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
            q_raw_bufs.push(gpu.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?);
            k_raw_bufs.push(gpu.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?);
            v_bufs.push(gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
            q_bufs.push(gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
            k_bufs.push(gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
            attn_out_bufs.push(gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
            normed_bufs.push(gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
            wo_input_bufs.push(gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
            wo_residual_in_bufs
                .push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            attn_residual_bufs
                .push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            ffn_input_bufs.push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            ffn_gate_bufs.push(gpu.alloc_tensor(&[max_n * ffn_dim], hipfire_rdna::DType::F32)?);
            ffn_up_bufs.push(gpu.alloc_tensor(&[max_n * ffn_dim], hipfire_rdna::DType::F32)?);
            w_down_residual_in_bufs
                .push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
            w_down_input_bufs.push(gpu.alloc_tensor(&[max_n * ffn_dim], hipfire_rdna::DType::F32)?);
            layer_out_bufs.push(gpu.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
        }

        Ok(Self {
            max_n,
            x_in_dim,
            qkv_dim,
            ffn_dim,
            fa_q_full_dim,
            fa_q_dim,
            fa_kv_dim,
            v_dim,
            k_dim,
            n_v_heads,
            n_key_heads,
            value_head_dim: config.linear_value_head_dim,
            key_head_dim: config.linear_key_head_dim,
            fa_bridge_valid,
            x_in_bufs,
            fa_bridge_input_bufs,
            fa_bridge_x_bufs,
            fa_bridge_q_full_bufs,
            fa_bridge_q_norm_bufs,
            fa_bridge_q_bufs,
            fa_bridge_k_bufs,
            fa_bridge_v_bufs,
            fa_bridge_attn_raw_bufs,
            fa_bridge_attn_out_bufs,
            fa_bridge_wo_residual_bufs,
            fa_bridge_layer_out_bufs,
            qkv_bufs,
            alpha_bufs,
            beta_bufs,
            alpha_raw_bufs,
            beta_raw_bufs,
            q_raw_bufs,
            k_raw_bufs,
            v_bufs,
            q_bufs,
            k_bufs,
            attn_out_bufs,
            normed_bufs,
            wo_input_bufs,
            wo_residual_in_bufs,
            attn_residual_bufs,
            ffn_input_bufs,
            ffn_gate_bufs,
            ffn_up_bufs,
            w_down_residual_in_bufs,
            w_down_input_bufs,
            layer_out_bufs,
            q_raw_scratch: gpu.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?,
            k_raw_scratch: gpu.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?,
            v_scratch: gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
            q_scratch: gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
            k_scratch: gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
            alpha_scratch: gpu.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?,
            beta_scratch: gpu.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?,
            attn_scratch: gpu.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
            q8_requant_frame_base: None,
            q8_requant_frame_layers: n_la_layers,
            base_position: 0,
        })
    }

    /// Record the absolute sequence position of tape row 0. Must be called by
    /// whatever fills the tape, before any replay: the Q8 requant seed for
    /// replay step `s` is `base_position + s` (issue #17).
    pub fn set_base_position(&mut self, base_position: usize) {
        self.base_position = base_position;
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        for t in self
            .x_in_bufs
            .into_iter()
            .chain(self.fa_bridge_input_bufs.into_iter())
            .chain(self.fa_bridge_x_bufs.into_iter())
            .chain(self.fa_bridge_q_full_bufs.into_iter())
            .chain(self.fa_bridge_q_norm_bufs.into_iter())
            .chain(self.fa_bridge_q_bufs.into_iter())
            .chain(self.fa_bridge_k_bufs.into_iter())
            .chain(self.fa_bridge_v_bufs.into_iter())
            .chain(self.fa_bridge_attn_raw_bufs.into_iter())
            .chain(self.fa_bridge_attn_out_bufs.into_iter())
            .chain(self.fa_bridge_wo_residual_bufs.into_iter())
            .chain(self.fa_bridge_layer_out_bufs.into_iter())
            .chain(self.qkv_bufs.into_iter())
            .chain(self.alpha_bufs.into_iter())
            .chain(self.beta_bufs.into_iter())
            .chain(self.alpha_raw_bufs.into_iter())
            .chain(self.beta_raw_bufs.into_iter())
            .chain(self.q_raw_bufs.into_iter())
            .chain(self.k_raw_bufs.into_iter())
            .chain(self.v_bufs.into_iter())
            .chain(self.q_bufs.into_iter())
            .chain(self.k_bufs.into_iter())
            .chain(self.attn_out_bufs.into_iter())
            .chain(self.normed_bufs.into_iter())
            .chain(self.wo_input_bufs.into_iter())
            .chain(self.wo_residual_in_bufs.into_iter())
            .chain(self.attn_residual_bufs.into_iter())
            .chain(self.ffn_input_bufs.into_iter())
            .chain(self.ffn_gate_bufs.into_iter())
            .chain(self.ffn_up_bufs.into_iter())
            .chain(self.w_down_residual_in_bufs.into_iter())
            .chain(self.w_down_input_bufs.into_iter())
            .chain(self.layer_out_bufs.into_iter())
        {
            let _ = gpu.free_tensor(t);
        }
        let _ = gpu.free_tensor(self.q_raw_scratch);
        let _ = gpu.free_tensor(self.k_raw_scratch);
        let _ = gpu.free_tensor(self.v_scratch);
        let _ = gpu.free_tensor(self.q_scratch);
        let _ = gpu.free_tensor(self.k_scratch);
        let _ = gpu.free_tensor(self.alpha_scratch);
        let _ = gpu.free_tensor(self.beta_scratch);
        let _ = gpu.free_tensor(self.attn_scratch);
    }
}

/// Multi-band tape sharding for Stage 2b PP+MTP. The single-gpu `GdnTape`
/// allocates one tensor per LinearAttention layer, all on one device.
/// Under pipeline parallelism, LA layers are spread across bands; each
/// band's prefill chunk needs to capture into tape slots that live on
/// the band's OWN device (kernels can't write across devices).
///
/// `GdnTapeShards` holds one [`GdnTape`] per band. Each shard's
/// qkv / alpha / beta tape vectors are `Vec`s of length
/// `n_la_total` (the global LA layer count); entries at indices
/// corresponding to LA layers in THAT band are real allocations on
/// the band's device, all other entries are 1-byte placeholders on
/// the same device. This means the chunk dispatch code (which uses
/// the global `delta_layer_idx`) can index `shard.qkv_bufs[delta_layer_idx]`
/// unchanged — only the slots that match actually get written.
///
/// After the prefill chunk completes, [`GdnTapeShards::assemble_into`]
/// peer-copies each shard's real-allocated slots into a target
/// [`GdnTape`] on the consumer's device (typically `output_device`
/// in PP+MTP). The target tape's [`GdnTape::replay_gdn`] then runs
/// on the consumer device with all per-layer data co-resident.
pub struct GdnTapeShards {
    pub shards: Vec<GdnTape>,
    /// Global LA layer count. `shards[b].qkv_bufs.len() == n_la_total`
    /// for every band; entries with `shard_owns[b][i] == true` are
    /// real allocations.
    pub n_la_total: usize,
    /// `shard_owns[band][global_la_idx] == true` when band `band`
    /// owns the LA layer at global delta index `global_la_idx`.
    /// Used by [`assemble_into`] to pick the right source shard.
    pub shard_owns: Vec<Vec<bool>>,
}

impl GdnTapeShards {
    /// Allocate per-band tape shards. Mirrors single-gpu [`GdnTape::new_for_config`]
    /// but distributes per-layer tape tensors across bands according
    /// to `gpus.layer_to_device`. Each band's `qkv_bufs` etc. have
    /// length `n_la_total`; real allocations only at indices owned by
    /// that band, 1-byte placeholders elsewhere. Replay scratch
    /// (q_raw / k_raw / v / q / k / attn) is full-size on every band
    /// since the consumer device's tape needs its own scratch — these
    /// shards are write-only (capture path); the target `GdnTape` does
    /// the read-side replay.
    pub fn new(gpus: &mut Gpus, config: &Qwen35Config, max_n: usize) -> HipResult<Self> {
        let n_bands = gpus.devices.len();
        let k_dim = config.linear_num_key_heads * config.linear_key_head_dim;
        let v_dim = config.linear_num_value_heads * config.linear_value_head_dim;
        let x_in_dim = config.dim;
        let qkv_dim = k_dim * 2 + v_dim;
        let ffn_dim = config.hidden_dim;
        let fa_q_dim = config.n_heads * config.head_dim;
        let fa_q_full_dim = fa_q_dim * if config.attn_output_gate { 2 } else { 1 };
        let fa_kv_dim = config.n_kv_heads * config.head_dim;
        let n_v_heads = config.linear_num_value_heads;
        let n_key_heads = config.linear_num_key_heads;

        // Build per-band ownership maps + total LA count.
        let n_la_total = config
            .layer_types
            .iter()
            .filter(|t| **t == qwen35::LayerType::LinearAttention)
            .count();
        let fa_bridge_valid = fa_bridge_valid_slots(config);
        let mut shard_owns: Vec<Vec<bool>> = vec![vec![false; n_la_total]; n_bands];
        {
            let mut delta_idx = 0usize;
            for (li, lt) in config.layer_types.iter().enumerate() {
                if *lt == qwen35::LayerType::LinearAttention {
                    let band = gpus.device_for_layer(li);
                    shard_owns[band][delta_idx] = true;
                    delta_idx += 1;
                }
            }
            debug_assert_eq!(delta_idx, n_la_total);
        }

        // Allocate each shard on its band's device.
        let mut shards: Vec<GdnTape> = Vec::with_capacity(n_bands);
        for band in 0..n_bands {
            let g = &mut gpus.devices[band];
            g.bind_thread()?;
            let mut x_in_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_input_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_x_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_q_full_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_q_norm_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_q_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_k_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_v_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_attn_raw_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_attn_out_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_wo_residual_bufs = Vec::with_capacity(n_la_total);
            let mut fa_bridge_layer_out_bufs = Vec::with_capacity(n_la_total);
            let mut qkv_bufs = Vec::with_capacity(n_la_total);
            let mut alpha_bufs = Vec::with_capacity(n_la_total);
            let mut beta_bufs = Vec::with_capacity(n_la_total);
            let mut alpha_raw_bufs = Vec::with_capacity(n_la_total);
            let mut beta_raw_bufs = Vec::with_capacity(n_la_total);
            let mut q_raw_bufs = Vec::with_capacity(n_la_total);
            let mut k_raw_bufs = Vec::with_capacity(n_la_total);
            let mut v_bufs = Vec::with_capacity(n_la_total);
            let mut q_bufs = Vec::with_capacity(n_la_total);
            let mut k_bufs = Vec::with_capacity(n_la_total);
            let mut attn_out_bufs = Vec::with_capacity(n_la_total);
            let mut normed_bufs = Vec::with_capacity(n_la_total);
            let mut wo_input_bufs = Vec::with_capacity(n_la_total);
            let mut wo_residual_in_bufs = Vec::with_capacity(n_la_total);
            let mut attn_residual_bufs = Vec::with_capacity(n_la_total);
            let mut ffn_input_bufs = Vec::with_capacity(n_la_total);
            let mut ffn_gate_bufs = Vec::with_capacity(n_la_total);
            let mut ffn_up_bufs = Vec::with_capacity(n_la_total);
            let mut w_down_residual_in_bufs = Vec::with_capacity(n_la_total);
            let mut w_down_input_bufs = Vec::with_capacity(n_la_total);
            let mut layer_out_bufs = Vec::with_capacity(n_la_total);
            for global_la_idx in 0..n_la_total {
                if shard_owns[band][global_la_idx] {
                    x_in_bufs.push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_input_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_x_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_q_full_bufs
                        .push(g.alloc_tensor(&[max_n * fa_q_full_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_q_norm_bufs
                        .push(g.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_q_bufs
                        .push(g.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_k_bufs
                        .push(g.alloc_tensor(&[max_n * fa_kv_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_v_bufs
                        .push(g.alloc_tensor(&[max_n * fa_kv_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_attn_raw_bufs
                        .push(g.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_attn_out_bufs
                        .push(g.alloc_tensor(&[max_n * fa_q_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_wo_residual_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    fa_bridge_layer_out_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    qkv_bufs.push(g.alloc_tensor(&[max_n * qkv_dim], hipfire_rdna::DType::F32)?);
                    alpha_bufs
                        .push(g.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
                    beta_bufs.push(g.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
                    alpha_raw_bufs
                        .push(g.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
                    beta_raw_bufs
                        .push(g.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?);
                    q_raw_bufs.push(g.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?);
                    k_raw_bufs.push(g.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?);
                    v_bufs.push(g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
                    q_bufs.push(g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
                    k_bufs.push(g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
                    attn_out_bufs.push(g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
                    normed_bufs.push(g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
                    wo_input_bufs.push(g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?);
                    wo_residual_in_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    attn_residual_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    ffn_input_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    ffn_gate_bufs
                        .push(g.alloc_tensor(&[max_n * ffn_dim], hipfire_rdna::DType::F32)?);
                    ffn_up_bufs.push(g.alloc_tensor(&[max_n * ffn_dim], hipfire_rdna::DType::F32)?);
                    w_down_residual_in_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                    w_down_input_bufs
                        .push(g.alloc_tensor(&[max_n * ffn_dim], hipfire_rdna::DType::F32)?);
                    layer_out_bufs
                        .push(g.alloc_tensor(&[max_n * x_in_dim], hipfire_rdna::DType::F32)?);
                } else {
                    // Placeholder: 1 F32 element. Lets the chunk dispatch
                    // index `qkv_bufs[delta_layer_idx]` without bounds-
                    // checking the band ownership at every call site.
                    // These entries are never written under correct
                    // dispatch (the chunk loop only iterates layers in
                    // this band).
                    x_in_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_input_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_x_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_q_full_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_q_norm_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_q_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_k_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_v_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_attn_raw_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_attn_out_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_wo_residual_bufs
                        .push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    fa_bridge_layer_out_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    qkv_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    alpha_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    beta_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    alpha_raw_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    beta_raw_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    q_raw_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    k_raw_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    v_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    q_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    k_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    attn_out_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    normed_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    wo_input_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    wo_residual_in_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    attn_residual_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    ffn_input_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    ffn_gate_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    ffn_up_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    w_down_residual_in_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    w_down_input_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                    layer_out_bufs.push(g.alloc_tensor(&[1], hipfire_rdna::DType::F32)?);
                }
            }
            shards.push(GdnTape {
                max_n,
                x_in_dim,
                qkv_dim,
                ffn_dim,
                fa_q_full_dim,
                fa_q_dim,
                fa_kv_dim,
                v_dim,
                k_dim,
                n_v_heads,
                n_key_heads,
                value_head_dim: config.linear_value_head_dim,
                key_head_dim: config.linear_key_head_dim,
                fa_bridge_valid: fa_bridge_valid.clone(),
                x_in_bufs,
                fa_bridge_input_bufs,
                fa_bridge_x_bufs,
                fa_bridge_q_full_bufs,
                fa_bridge_q_norm_bufs,
                fa_bridge_q_bufs,
                fa_bridge_k_bufs,
                fa_bridge_v_bufs,
                fa_bridge_attn_raw_bufs,
                fa_bridge_attn_out_bufs,
                fa_bridge_wo_residual_bufs,
                fa_bridge_layer_out_bufs,
                qkv_bufs,
                alpha_bufs,
                beta_bufs,
                alpha_raw_bufs,
                beta_raw_bufs,
                q_raw_bufs,
                k_raw_bufs,
                v_bufs,
                q_bufs,
                k_bufs,
                attn_out_bufs,
                normed_bufs,
                wo_input_bufs,
                wo_residual_in_bufs,
                attn_residual_bufs,
                ffn_input_bufs,
                ffn_gate_bufs,
                ffn_up_bufs,
                w_down_residual_in_bufs,
                w_down_input_bufs,
                layer_out_bufs,
                // Replay scratch: each band gets its own (cheap) so the
                // chunk dispatch can call replay-related helpers on the
                // band-local scratch. PP+MTP consumer's replay runs on
                // the target tape, not the shards, but allocating these
                // keeps the GdnTape struct invariant.
                q_raw_scratch: g.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?,
                k_raw_scratch: g.alloc_tensor(&[max_n * k_dim], hipfire_rdna::DType::F32)?,
                v_scratch: g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
                q_scratch: g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
                k_scratch: g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
                alpha_scratch: g.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?,
                beta_scratch: g.alloc_tensor(&[max_n * n_v_heads], hipfire_rdna::DType::F32)?,
                attn_scratch: g.alloc_tensor(&[max_n * v_dim], hipfire_rdna::DType::F32)?,
                q8_requant_frame_base: None,
                q8_requant_frame_layers: n_la_total,
                base_position: 0,
            });
        }

        Ok(Self {
            shards,
            n_la_total,
            shard_owns,
        })
    }

    /// Mutable access to a single band's shard. Used by the multi-gpu
    /// prefill chunk loop to pass `Option<&mut GdnTape>` for that band.
    pub fn shard_mut(&mut self, band: usize) -> &mut GdnTape {
        &mut self.shards[band]
    }

    /// Peer-copy each shard's real-allocated tape slots into the
    /// `target` tape's matching global-indexed slots. Target must have
    /// `n_la_total` entries; its home device receives all the data.
    ///
    /// Bytes per LA layer: `max_n * (2 * qkv_dim + 2 * v_dim + 4 * n_v_heads) * 4`.
    /// Diagnostic captures increase this versus the production tape, but the
    /// copy still stays sub-cycle relative to DFlash verify on current 27B/35B
    /// targets.
    pub fn assemble_into(&self, gpus: &mut Gpus, target: &mut GdnTape) -> HipResult<()> {
        // Find target's home device by checking which gpu owns its first
        // real allocation. (All target buffers live on the same gpu;
        // we just need to pick the right peer-copy direction per shard.)
        // Target was allocated via GdnTape::new_for_config on ONE Gpu,
        // so all its buffers share that device. The caller passes the
        // gpu index implicitly via gpus.output_device convention; we
        // verify shapes match.
        assert_eq!(
            target.qkv_bufs.len(),
            self.n_la_total,
            "assemble_into: target tape has {} layers, shards have {}",
            target.qkv_bufs.len(),
            self.n_la_total
        );
        assert_eq!(
            target.max_n, self.shards[0].max_n,
            "assemble_into: max_n mismatch (target={}, shards={})",
            target.max_n, self.shards[0].max_n
        );

        // For each LA layer, find the owning band and peer-copy its
        // tape data to the target. We use the conservative same-device
        // detection: target's home is the device that owns the layer's
        // dst buffer in the target — but since target is a single-gpu
        // GdnTape, all buffers are on one device. We need to know
        // which one.
        //
        // The cheapest correct way: ask the caller. But the caller
        // (MtpSpecState in PP+MTP) has output_device available. We
        // wire it via the convention that target's home == output_device.
        let target_dev = gpus.output_device;

        for global_la_idx in 0..self.n_la_total {
            // Identify owning band.
            let owning_band: usize = (0..self.shards.len())
                .find(|&b| self.shard_owns[b][global_la_idx])
                .expect("every LA layer must be owned by exactly one band");
            // Compute bytes per layer slot.
            let x_in_bytes = target.max_n * target.x_in_dim * 4;
            let qkv_bytes = target.max_n * target.qkv_dim * 4;
            let alpha_bytes = target.max_n * target.n_v_heads * 4;
            let beta_bytes = alpha_bytes;
            let q_raw_bytes = target.max_n * target.k_dim * 4;
            let k_raw_bytes = q_raw_bytes;
            let v_bytes = target.max_n * target.v_dim * 4;
            let q_bytes = target.max_n * target.v_dim * 4;
            let k_bytes = q_bytes;
            let attn_out_bytes = target.max_n * target.v_dim * 4;
            let hidden_bytes = target.max_n * target.x_in_dim * 4;
            let ffn_bytes = target.max_n * target.ffn_dim * 4;
            let fa_q_full_bytes = target.max_n * target.fa_q_full_dim * 4;
            let fa_q_bytes = target.max_n * target.fa_q_dim * 4;
            let fa_kv_bytes = target.max_n * target.fa_kv_dim * 4;

            if owning_band == target_dev {
                // Same-device: D2D memcpy from shard to target on
                // target_dev. Free; no peer copy.
                let g = &mut gpus.devices[target_dev];
                g.bind_thread()?;
                g.hip.memcpy_dtod_at(
                    &target.x_in_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].x_in_bufs[global_la_idx].buf,
                    0,
                    x_in_bytes,
                )?;
                if target.fa_bridge_valid[global_la_idx] {
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_input_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_input_bufs[global_la_idx].buf,
                        0,
                        hidden_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_x_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_x_bufs[global_la_idx].buf,
                        0,
                        hidden_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_q_full_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_q_full_bufs[global_la_idx].buf,
                        0,
                        fa_q_full_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_q_norm_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_q_norm_bufs[global_la_idx].buf,
                        0,
                        fa_q_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_q_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_q_bufs[global_la_idx].buf,
                        0,
                        fa_q_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_k_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_k_bufs[global_la_idx].buf,
                        0,
                        fa_kv_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_v_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_v_bufs[global_la_idx].buf,
                        0,
                        fa_kv_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_attn_raw_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_attn_raw_bufs[global_la_idx].buf,
                        0,
                        fa_q_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_attn_out_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_attn_out_bufs[global_la_idx].buf,
                        0,
                        fa_q_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_wo_residual_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_wo_residual_bufs[global_la_idx].buf,
                        0,
                        hidden_bytes,
                    )?;
                    g.hip.memcpy_dtod_at(
                        &target.fa_bridge_layer_out_bufs[global_la_idx].buf,
                        0,
                        &self.shards[owning_band].fa_bridge_layer_out_bufs[global_la_idx].buf,
                        0,
                        hidden_bytes,
                    )?;
                }
                g.hip.memcpy_dtod_at(
                    &target.qkv_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].qkv_bufs[global_la_idx].buf,
                    0,
                    qkv_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.alpha_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].alpha_bufs[global_la_idx].buf,
                    0,
                    alpha_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.beta_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].beta_bufs[global_la_idx].buf,
                    0,
                    beta_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.alpha_raw_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].alpha_raw_bufs[global_la_idx].buf,
                    0,
                    alpha_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.beta_raw_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].beta_raw_bufs[global_la_idx].buf,
                    0,
                    beta_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.q_raw_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].q_raw_bufs[global_la_idx].buf,
                    0,
                    q_raw_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.k_raw_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].k_raw_bufs[global_la_idx].buf,
                    0,
                    k_raw_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.v_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].v_bufs[global_la_idx].buf,
                    0,
                    v_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.q_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].q_bufs[global_la_idx].buf,
                    0,
                    q_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.k_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].k_bufs[global_la_idx].buf,
                    0,
                    k_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.attn_out_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].attn_out_bufs[global_la_idx].buf,
                    0,
                    attn_out_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.normed_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].normed_bufs[global_la_idx].buf,
                    0,
                    attn_out_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.wo_input_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].wo_input_bufs[global_la_idx].buf,
                    0,
                    attn_out_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.wo_residual_in_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].wo_residual_in_bufs[global_la_idx].buf,
                    0,
                    hidden_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.attn_residual_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].attn_residual_bufs[global_la_idx].buf,
                    0,
                    hidden_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.ffn_input_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].ffn_input_bufs[global_la_idx].buf,
                    0,
                    hidden_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.ffn_gate_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].ffn_gate_bufs[global_la_idx].buf,
                    0,
                    ffn_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.ffn_up_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].ffn_up_bufs[global_la_idx].buf,
                    0,
                    ffn_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.w_down_residual_in_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].w_down_residual_in_bufs[global_la_idx].buf,
                    0,
                    hidden_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.w_down_input_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].w_down_input_bufs[global_la_idx].buf,
                    0,
                    ffn_bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &target.layer_out_bufs[global_la_idx].buf,
                    0,
                    &self.shards[owning_band].layer_out_bufs[global_la_idx].buf,
                    0,
                    hidden_bytes,
                )?;
            } else {
                // Cross-device: hipMemcpyPeer from owning_band's
                // device to target_dev. Use split_pair_mut to get
                // both handles without aliasing.
                let (src_g, dst_g) = gpus.split_pair_mut(owning_band, target_dev);
                let src_dev_id = src_g.device_id;
                let dst_dev_id = dst_g.device_id;
                let runtime = &dst_g.hip;
                runtime.memcpy_peer(
                    &target.x_in_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].x_in_bufs[global_la_idx].buf,
                    src_dev_id,
                    x_in_bytes,
                )?;
                if target.fa_bridge_valid[global_la_idx] {
                    runtime.memcpy_peer(
                        &target.fa_bridge_input_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_input_bufs[global_la_idx].buf,
                        src_dev_id,
                        hidden_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_x_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_x_bufs[global_la_idx].buf,
                        src_dev_id,
                        hidden_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_q_full_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_q_full_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_q_full_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_q_norm_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_q_norm_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_q_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_q_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_q_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_q_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_k_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_k_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_kv_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_v_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_v_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_kv_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_attn_raw_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_attn_raw_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_q_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_attn_out_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_attn_out_bufs[global_la_idx].buf,
                        src_dev_id,
                        fa_q_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_wo_residual_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_wo_residual_bufs[global_la_idx].buf,
                        src_dev_id,
                        hidden_bytes,
                    )?;
                    runtime.memcpy_peer(
                        &target.fa_bridge_layer_out_bufs[global_la_idx].buf,
                        dst_dev_id,
                        &self.shards[owning_band].fa_bridge_layer_out_bufs[global_la_idx].buf,
                        src_dev_id,
                        hidden_bytes,
                    )?;
                }
                runtime.memcpy_peer(
                    &target.qkv_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].qkv_bufs[global_la_idx].buf,
                    src_dev_id,
                    qkv_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.alpha_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].alpha_bufs[global_la_idx].buf,
                    src_dev_id,
                    alpha_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.beta_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].beta_bufs[global_la_idx].buf,
                    src_dev_id,
                    beta_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.alpha_raw_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].alpha_raw_bufs[global_la_idx].buf,
                    src_dev_id,
                    alpha_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.beta_raw_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].beta_raw_bufs[global_la_idx].buf,
                    src_dev_id,
                    beta_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.q_raw_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].q_raw_bufs[global_la_idx].buf,
                    src_dev_id,
                    q_raw_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.k_raw_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].k_raw_bufs[global_la_idx].buf,
                    src_dev_id,
                    k_raw_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.v_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].v_bufs[global_la_idx].buf,
                    src_dev_id,
                    v_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.q_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].q_bufs[global_la_idx].buf,
                    src_dev_id,
                    q_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.k_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].k_bufs[global_la_idx].buf,
                    src_dev_id,
                    k_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.attn_out_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].attn_out_bufs[global_la_idx].buf,
                    src_dev_id,
                    attn_out_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.normed_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].normed_bufs[global_la_idx].buf,
                    src_dev_id,
                    attn_out_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.wo_input_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].wo_input_bufs[global_la_idx].buf,
                    src_dev_id,
                    attn_out_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.wo_residual_in_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].wo_residual_in_bufs[global_la_idx].buf,
                    src_dev_id,
                    hidden_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.attn_residual_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].attn_residual_bufs[global_la_idx].buf,
                    src_dev_id,
                    hidden_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.ffn_input_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].ffn_input_bufs[global_la_idx].buf,
                    src_dev_id,
                    hidden_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.ffn_gate_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].ffn_gate_bufs[global_la_idx].buf,
                    src_dev_id,
                    ffn_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.ffn_up_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].ffn_up_bufs[global_la_idx].buf,
                    src_dev_id,
                    ffn_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.w_down_residual_in_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].w_down_residual_in_bufs[global_la_idx].buf,
                    src_dev_id,
                    hidden_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.w_down_input_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].w_down_input_bufs[global_la_idx].buf,
                    src_dev_id,
                    ffn_bytes,
                )?;
                runtime.memcpy_peer(
                    &target.layer_out_bufs[global_la_idx].buf,
                    dst_dev_id,
                    &self.shards[owning_band].layer_out_bufs[global_la_idx].buf,
                    src_dev_id,
                    hidden_bytes,
                )?;
            }
        }
        Ok(())
    }

    /// Multi-GPU GDN replay: iterate each band, replay only the LA layers
    /// owned by that band using the shard's captured data + local conv weights
    /// + local DN state. Avoids the full trunk forward on partial-accept cycles.
    ///
    /// Each band's shard already has replay scratch (q_raw, k_raw, etc.)
    /// allocated on its own device. The shard's `qkv_bufs[la_idx]`,
    /// `alpha_bufs[la_idx]`, `beta_bufs[la_idx]` hold the captured LA
    /// projections for layers this band owns (other indices are 1-byte
    /// placeholders). The conv weights and DN state for each layer also
    /// live on the owning band's device — so everything is local, no
    /// peer copies needed.
    ///
    /// Caller must have restored the DN snapshot to the pre-verify point
    /// before calling this.
    /// Record the absolute sequence position of tape row 0 on every band.
    /// Mirrors [`GdnTape::set_base_position`]; see issue #17.
    pub fn set_base_position(&mut self, base_position: usize) {
        for shard in &mut self.shards {
            shard.base_position = base_position;
        }
    }

    pub fn replay_gdn_multi(
        &self,
        gpus: &mut Gpus,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
    ) -> HipResult<()> {
        assert!(
            n_steps <= self.shards[0].max_n,
            "replay_gdn_multi: n_steps {n_steps} > max_n {}",
            self.shards[0].max_n
        );

        let n_v_heads = config.linear_num_value_heads;
        let n_key_heads = config.linear_num_key_heads;
        let hd = config.linear_key_head_dim;
        let v_dim = config.linear_num_value_heads * config.linear_value_head_dim;
        let k_dim = config.linear_num_key_heads * config.linear_key_head_dim;

        // Iterate bands. For each band, iterate its owned LA layers.
        // We need the global LA index counter to index into dn_state
        // (s_matrices, s_scales, conv_states), and the per-band local
        // counter for the shard's owned-layer entries.
        let mut global_la_idx = 0usize;
        for (band_idx, lt) in config.layer_types.iter().enumerate() {
            if *lt != qwen35::LayerType::LinearAttention {
                continue;
            }
            let owning_band = gpus.device_for_layer(band_idx);
            let shard = &self.shards[owning_band];
            let g = &mut gpus.devices[owning_band];
            g.bind_thread()?;

            // Find this layer's position among the shard's owned layers.
            // shard_owns[band][global_la_idx] == true for the owning band.
            let _local_la_idx = {
                let mut count = 0usize;
                for gi in 0..global_la_idx {
                    if self.shard_owns[owning_band][gi] {
                        count += 1;
                    }
                }
                count
            };

            let conv_weight = match &weights.layers[band_idx] {
                qwen35::LayerWeights::DeltaNet(l) => &l.conv_weight,
                qwen35::LayerWeights::DeltaNetMoe(l) => &l.conv_weight,
                _ => unreachable!("LA layer type mismatch in replay_gdn_multi"),
            };

            // 1. conv1d + SiLU + split — advances conv_state, writes
            //    (q_raw, k_raw, v) into scratch.
            g.conv1d_silu_split_f32_n(
                &shard.q_raw_scratch,
                &shard.k_raw_scratch,
                &shard.v_scratch,
                &shard.qkv_bufs[global_la_idx],
                conv_weight,
                &dn_state.conv_states[global_la_idx],
                k_dim,
                v_dim,
                n_steps,
            )?;

            // 2. L2 norm(Q) + L2 norm(K) + scale(Q).
            g.fused_qk_l2_norm_scale_f32_batched(
                &shard.q_raw_scratch,
                &shard.k_raw_scratch,
                n_key_heads,
                hd,
                1.0 / (hd as f32).sqrt(),
                config.norm_eps,
                n_steps,
            )?;

            // 3. Repeat-interleave if GQA.
            if n_key_heads < n_v_heads {
                let ratio = n_v_heads / n_key_heads;
                g.repeat_interleave_qk_f32_batched(
                    &shard.q_raw_scratch,
                    &shard.k_raw_scratch,
                    &shard.q_scratch,
                    &shard.k_scratch,
                    n_key_heads,
                    ratio,
                    hd,
                    n_steps,
                )?;
            } else {
                let bytes = n_steps * k_dim * 4;
                g.hip.memcpy_dtod_at(
                    &shard.q_scratch.buf,
                    0,
                    &shard.q_raw_scratch.buf,
                    0,
                    bytes,
                )?;
                g.hip.memcpy_dtod_at(
                    &shard.k_scratch.buf,
                    0,
                    &shard.k_raw_scratch.buf,
                    0,
                    bytes,
                )?;
            }

            // 4. GDN recurrence — advances S_state. Same FP32-batched /
            //    FP16-per-token split as `replay_gdn_inner`, and for the same
            //    reason: f16 narrows the state once per launch, so replaying an
            //    accepted prefix must step token by token to match decode.
            match dn_state.quant {
                qwen35::StateQuant::FP32 => g.gated_delta_net_f32_batch_seq(
                    &shard.q_scratch,
                    &shard.k_scratch,
                    &shard.v_scratch,
                    &shard.alpha_bufs[global_la_idx],
                    &shard.beta_bufs[global_la_idx],
                    &dn_state.s_matrices[global_la_idx],
                    &shard.attn_scratch,
                    n_steps,
                    n_v_heads,
                    config.linear_value_head_dim,
                )?,
                qwen35::StateQuant::FP16 => {
                    for step in 0..n_steps {
                        let q = shard.q_scratch.sub_offset(step * v_dim, v_dim);
                        let k = shard.k_scratch.sub_offset(step * v_dim, v_dim);
                        let v = shard.v_scratch.sub_offset(step * v_dim, v_dim);
                        let alpha =
                            shard.alpha_bufs[global_la_idx].sub_offset(step * n_v_heads, n_v_heads);
                        let beta =
                            shard.beta_bufs[global_la_idx].sub_offset(step * n_v_heads, n_v_heads);
                        let out = shard.attn_scratch.sub_offset(step * v_dim, v_dim);
                        g.gated_delta_net_f16_batch_seq(
                            &q,
                            &k,
                            &v,
                            &alpha,
                            &beta,
                            &dn_state.s_matrices[global_la_idx],
                            &out,
                            1,
                            n_v_heads,
                            config.linear_value_head_dim,
                        )?;
                    }
                }
            }

            global_la_idx += 1;
        }
        Ok(())
    }

    pub fn free_gpu(self, gpus: &mut Gpus) {
        for (band, shard) in self.shards.into_iter().enumerate() {
            shard.free_gpu(&mut gpus.devices[band]);
        }
    }
}

// ─── (continuing GdnTape impl below — `replay_gdn` and friends were
//      originally part of `impl GdnTape`. After splitting out
//      GdnTapeShards above, this block reopens `impl GdnTape` so the
//      replay-side methods stay where they were. No behavior change
//      vs pre-Stage-2b.) ──────────────────────────────────────────────
impl GdnTape {
    fn repair_qkvza_from_captured_x_single_row(
        &mut self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        source: &GdnTape,
        n_positions: usize,
    ) -> HipResult<QkvzaRouteCompare> {
        if n_positions > self.max_n || n_positions > source.max_n {
            return Ok(QkvzaRouteCompare::Unsupported(
                "repair_positions_exceed_tape",
            ));
        }
        if self.x_in_dim != source.x_in_dim
            || self.qkv_dim != source.qkv_dim
            || self.v_dim != source.v_dim
            || self.n_v_heads != source.n_v_heads
        {
            return Ok(QkvzaRouteCompare::Unsupported("repair_tape_shape_mismatch"));
        }

        let z = gpu.alloc_tensor(&[self.v_dim], DType::F32)?;
        let beta_raw = gpu.alloc_tensor(&[self.n_v_heads], DType::F32)?;
        let alpha_raw = gpu.alloc_tensor(&[self.n_v_heads], DType::F32)?;
        let mut la_idx = 0usize;
        for layer in &weights.layers {
            let (wqkv, wz, w_beta, w_alpha, dt_bias, a_log) = match layer {
                qwen35::LayerWeights::DeltaNet(l) => {
                    (&l.wqkv, &l.wz, &l.w_beta, &l.w_alpha, &l.dt_bias, &l.a_log)
                }
                qwen35::LayerWeights::DeltaNetMoe(l) => {
                    (&l.wqkv, &l.wz, &l.w_beta, &l.w_alpha, &l.dt_bias, &l.a_log)
                }
                _ => continue,
            };

            for step in 0..n_positions {
                let x =
                    source.x_in_bufs[la_idx].sub_offset(step * source.x_in_dim, source.x_in_dim);
                let qkv = self.qkv_bufs[la_idx].sub_offset(step * self.qkv_dim, self.qkv_dim);
                let route = match wqkv.gpu_dtype {
                    DType::MQ4G256 | DType::HFQ4G256 => {
                        let same_dtype = wz.gpu_dtype == wqkv.gpu_dtype
                            && w_beta.gpu_dtype == wqkv.gpu_dtype
                            && w_alpha.gpu_dtype == wqkv.gpu_dtype;
                        if same_dtype {
                            gpu.fused_qkvza_hfq4g256(
                                &wqkv.buf,
                                &wz.buf,
                                &w_beta.buf,
                                &w_alpha.buf,
                                &x,
                                &qkv,
                                &z,
                                &beta_raw,
                                &alpha_raw,
                                wqkv.m,
                                wz.m,
                                w_beta.m,
                                w_alpha.m,
                                wqkv.k,
                            )?;
                            QkvzaRouteCompare::Match
                        } else {
                            QkvzaRouteCompare::Unsupported("mixed_qkvza_dtype")
                        }
                    }
                    _ => compare_batched_qkvza_dispatch(
                        gpu, wqkv, wz, w_beta, w_alpha, &x, &qkv, &z, &beta_raw, &alpha_raw, 1,
                    )?,
                };
                match route {
                    QkvzaRouteCompare::Match => {}
                    other => {
                        let _ = gpu.free_tensor(z);
                        let _ = gpu.free_tensor(beta_raw);
                        let _ = gpu.free_tensor(alpha_raw);
                        return Ok(other);
                    }
                }

                let gate_offset = step * self.n_v_heads;
                gpu.hip.memcpy_dtod_at(
                    &self.alpha_raw_bufs[la_idx].buf,
                    gate_offset * 4,
                    &alpha_raw.buf,
                    0,
                    self.n_v_heads * 4,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &self.beta_raw_bufs[la_idx].buf,
                    gate_offset * 4,
                    &beta_raw.buf,
                    0,
                    self.n_v_heads * 4,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &self.alpha_bufs[la_idx].buf,
                    gate_offset * 4,
                    &alpha_raw.buf,
                    0,
                    self.n_v_heads * 4,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &self.beta_bufs[la_idx].buf,
                    gate_offset * 4,
                    &beta_raw.buf,
                    0,
                    self.n_v_heads * 4,
                )?;
                let alpha = self.alpha_bufs[la_idx].sub_offset(gate_offset, self.n_v_heads);
                let beta = self.beta_bufs[la_idx].sub_offset(gate_offset, self.n_v_heads);
                gpu.fused_sigmoid_alpha_gate_f32(&beta, &alpha, dt_bias, a_log, self.n_v_heads)?;
            }
            la_idx += 1;
        }
        let _ = gpu.free_tensor(z);
        let _ = gpu.free_tensor(beta_raw);
        let _ = gpu.free_tensor(alpha_raw);
        Ok(QkvzaRouteCompare::Match)
    }

    fn compare_batched_qkvza_from_captured_x_to_serial(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        layer_index: usize,
        n_positions: usize,
    ) -> HipResult<QkvzaRouteCompare> {
        let Some(layer) = weights
            .layers
            .iter()
            .filter(|layer| {
                matches!(
                    layer,
                    qwen35::LayerWeights::DeltaNet(_) | qwen35::LayerWeights::DeltaNetMoe(_)
                )
            })
            .nth(layer_index)
        else {
            return Ok(QkvzaRouteCompare::Unsupported(
                "missing_linear_attention_layer",
            ));
        };

        let batch_n = self.max_n.max(n_positions).max(2);
        let x = gpu.alloc_tensor(&[batch_n * self.x_in_dim], DType::F32)?;
        let qkv = gpu.alloc_tensor(&[batch_n * self.qkv_dim], DType::F32)?;
        let z = gpu.alloc_tensor(&[batch_n * self.v_dim], DType::F32)?;
        let beta = gpu.alloc_tensor(&[batch_n * self.n_v_heads], DType::F32)?;
        let alpha = gpu.alloc_tensor(&[batch_n * self.n_v_heads], DType::F32)?;
        let x_row_bytes = self.x_in_dim * 4;
        for row in 0..batch_n {
            let src_row = row.min(n_positions.saturating_sub(1));
            gpu.hip.memcpy_dtod_at(
                &x.buf,
                row * x_row_bytes,
                &self.x_in_bufs[layer_index].buf,
                src_row * x_row_bytes,
                x_row_bytes,
            )?;
        }

        match layer {
            qwen35::LayerWeights::DeltaNet(l) => eprintln!(
                "[dflash-rollback-qkvza-route-meta] layer={} dtype={:?} route={} qkv_m={} z_m={} beta_m={} alpha_m={} k={} n_positions={} batch_n={}",
                layer_index,
                l.wqkv.gpu_dtype,
                if matches!(l.wqkv.gpu_dtype, DType::MQ4G256 | DType::HFQ4G256) {
                    "gemm_qkvza_hfq4g256_exact"
                } else {
                    "non_hfq4_route"
                },
                l.wqkv.m,
                l.wz.m,
                l.w_beta.m,
                l.w_alpha.m,
                l.wqkv.k,
                n_positions,
                batch_n,
            ),
            qwen35::LayerWeights::DeltaNetMoe(l) => eprintln!(
                "[dflash-rollback-qkvza-route-meta] layer={} dtype={:?} route={} qkv_m={} z_m={} beta_m={} alpha_m={} k={} n_positions={} batch_n={}",
                layer_index,
                l.wqkv.gpu_dtype,
                if matches!(l.wqkv.gpu_dtype, DType::MQ4G256 | DType::HFQ4G256) {
                    "gemm_qkvza_hfq4g256_exact"
                } else {
                    "non_hfq4_route"
                },
                l.wqkv.m,
                l.wz.m,
                l.w_beta.m,
                l.w_alpha.m,
                l.wqkv.k,
                n_positions,
                batch_n,
            ),
            _ => {}
        }

        let dispatch = match layer {
            qwen35::LayerWeights::DeltaNet(l) => compare_batched_qkvza_dispatch(
                gpu, &l.wqkv, &l.wz, &l.w_beta, &l.w_alpha, &x, &qkv, &z, &beta, &alpha, batch_n,
            ),
            qwen35::LayerWeights::DeltaNetMoe(l) => compare_batched_qkvza_dispatch(
                gpu, &l.wqkv, &l.wz, &l.w_beta, &l.w_alpha, &x, &qkv, &z, &beta, &alpha, batch_n,
            ),
            _ => Ok(QkvzaRouteCompare::Unsupported("non_linear_attention_layer")),
        };

        let result = match dispatch? {
            QkvzaRouteCompare::Unsupported(reason) => QkvzaRouteCompare::Unsupported(reason),
            QkvzaRouteCompare::Match => {
                let qkv_bytes = n_positions * self.qkv_dim * 4;
                let alpha_beta_bytes = n_positions * self.n_v_heads * 4;
                let mut mismatch = None;
                for (family, actual, expected, bytes) in [
                    (
                        "qkvza_route_qkv",
                        &qkv.buf,
                        &self.qkv_bufs[layer_index].buf,
                        qkv_bytes,
                    ),
                    (
                        "qkvza_route_beta_raw",
                        &beta.buf,
                        &self.beta_raw_bufs[layer_index].buf,
                        alpha_beta_bytes,
                    ),
                    (
                        "qkvza_route_alpha_raw",
                        &alpha.buf,
                        &self.alpha_raw_bufs[layer_index].buf,
                        alpha_beta_bytes,
                    ),
                ] {
                    if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                        gpu,
                        family,
                        layer_index,
                        actual,
                        expected,
                        bytes,
                    )? {
                        mismatch = Some(diff);
                        break;
                    }
                }
                match mismatch {
                    Some(diff) => {
                        let qkv_row_bytes = self.qkv_dim * 4;
                        let alpha_beta_row_bytes = self.n_v_heads * 4;
                        let row_index = match diff.family {
                            "qkvza_route_qkv" => diff.first_offset / qkv_row_bytes,
                            "qkvza_route_beta_raw" | "qkvza_route_alpha_raw" => {
                                diff.first_offset / alpha_beta_row_bytes
                            }
                            _ => 0,
                        }
                        .min(n_positions.saturating_sub(1));
                        self.log_single_row_qkvza_from_captured_x_to_serial(
                            gpu,
                            layer,
                            layer_index,
                            row_index,
                        )?;
                        QkvzaRouteCompare::Mismatch(diff)
                    }
                    None => QkvzaRouteCompare::Match,
                }
            }
            QkvzaRouteCompare::Mismatch(diff) => QkvzaRouteCompare::Mismatch(diff),
        };

        let _ = gpu.free_tensor(x);
        let _ = gpu.free_tensor(qkv);
        let _ = gpu.free_tensor(z);
        let _ = gpu.free_tensor(beta);
        let _ = gpu.free_tensor(alpha);
        Ok(result)
    }

    fn log_single_row_qkvza_from_captured_x_to_serial(
        &self,
        gpu: &mut Gpu,
        layer: &qwen35::LayerWeights,
        layer_index: usize,
        row_index: usize,
    ) -> HipResult<()> {
        let (wqkv, wz, w_beta, w_alpha) = match layer {
            qwen35::LayerWeights::DeltaNet(l) => (&l.wqkv, &l.wz, &l.w_beta, &l.w_alpha),
            qwen35::LayerWeights::DeltaNetMoe(l) => (&l.wqkv, &l.wz, &l.w_beta, &l.w_alpha),
            _ => return Ok(()),
        };
        let same_dtype = wz.gpu_dtype == wqkv.gpu_dtype
            && w_beta.gpu_dtype == wqkv.gpu_dtype
            && w_alpha.gpu_dtype == wqkv.gpu_dtype;
        if !same_dtype {
            eprintln!(
                "[dflash-rollback-qkvza-single-row-compare] layer={} unsupported reason=mixed_qkvza_dtype",
                layer_index,
            );
            return Ok(());
        }
        if !matches!(wqkv.gpu_dtype, DType::MQ4G256 | DType::HFQ4G256) {
            eprintln!(
                "[dflash-rollback-qkvza-single-row-compare] layer={} unsupported reason=unsupported_qkvza_dtype dtype={:?}",
                layer_index,
                wqkv.gpu_dtype,
            );
            return Ok(());
        }

        let x = self.x_in_bufs[layer_index].sub_offset(row_index * self.x_in_dim, self.x_in_dim);
        let qkv = gpu.alloc_tensor(&[self.qkv_dim], DType::F32)?;
        let z = gpu.alloc_tensor(&[self.v_dim], DType::F32)?;
        let beta = gpu.alloc_tensor(&[self.n_v_heads], DType::F32)?;
        let alpha = gpu.alloc_tensor(&[self.n_v_heads], DType::F32)?;
        gpu.fused_qkvza_hfq4g256(
            &wqkv.buf,
            &wz.buf,
            &w_beta.buf,
            &w_alpha.buf,
            &x,
            &qkv,
            &z,
            &beta,
            &alpha,
            wqkv.m,
            wz.m,
            w_beta.m,
            w_alpha.m,
            wqkv.k,
        )?;
        std::mem::forget(x);

        let qkv_bytes = self.qkv_dim * 4;
        let alpha_beta_bytes = self.n_v_heads * 4;
        let expected_qkv =
            self.qkv_bufs[layer_index].sub_offset(row_index * self.qkv_dim, self.qkv_dim);
        let expected_beta =
            self.beta_raw_bufs[layer_index].sub_offset(row_index * self.n_v_heads, self.n_v_heads);
        let expected_alpha =
            self.alpha_raw_bufs[layer_index].sub_offset(row_index * self.n_v_heads, self.n_v_heads);
        let mut mismatch = None;
        for (family, actual, expected, bytes) in [
            ("qkvza_single_qkv", &qkv.buf, &expected_qkv.buf, qkv_bytes),
            (
                "qkvza_single_beta_raw",
                &beta.buf,
                &expected_beta.buf,
                alpha_beta_bytes,
            ),
            (
                "qkvza_single_alpha_raw",
                &alpha.buf,
                &expected_alpha.buf,
                alpha_beta_bytes,
            ),
        ] {
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                family,
                layer_index,
                actual,
                expected,
                bytes,
            )? {
                mismatch = Some(diff);
                break;
            }
        }
        match mismatch {
            Some(diff) => {
                eprintln!(
                    "[dflash-rollback-qkvza-single-row-compare] layer={} row={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} single_byte={}",
                    layer_index,
                    row_index,
                    diff.family,
                    diff.index,
                    diff.bytes,
                    diff.differing_bytes,
                    diff.first_offset,
                    diff.expected_byte,
                    diff.actual_byte,
                );
            }
            None => eprintln!(
                "[dflash-rollback-qkvza-single-row-compare] layer={} row={} match",
                layer_index, row_index,
            ),
        }
        std::mem::forget(expected_qkv);
        std::mem::forget(expected_beta);
        std::mem::forget(expected_alpha);

        let _ = gpu.free_tensor(qkv);
        let _ = gpu.free_tensor(z);
        let _ = gpu.free_tensor(beta);
        let _ = gpu.free_tensor(alpha);
        Ok(())
    }

    fn compare_first_batched_qkvza_from_captured_x_to_serial(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        n_positions: usize,
    ) -> HipResult<(usize, QkvzaRouteCompare)> {
        let mut last_checked = 0usize;
        for layer_index in 0..self.qkv_bufs.len() {
            last_checked = layer_index;
            match self.compare_batched_qkvza_from_captured_x_to_serial(
                gpu,
                weights,
                layer_index,
                n_positions,
            )? {
                QkvzaRouteCompare::Match => {}
                other => return Ok((layer_index, other)),
            }
        }
        Ok((last_checked, QkvzaRouteCompare::Match))
    }

    fn compare_captured_inputs_to(
        &self,
        gpu: &Gpu,
        expected: &GdnTape,
        n_positions: usize,
    ) -> HipResult<Option<DeltaNetSnapshotDiff>> {
        let fa_raw_atol = dflash_rollback_fa_raw_atol_from_env();
        let x_in_atol = dflash_rollback_x_in_atol_from_env();
        let x_in_bytes = n_positions * self.x_in_dim * 4;
        let qkv_bytes = n_positions * self.qkv_dim * 4;
        let alpha_beta_bytes = n_positions * self.n_v_heads * 4;
        let q_raw_bytes = n_positions * self.k_dim * 4;
        let v_bytes = n_positions * self.v_dim * 4;
        let ffn_bytes = n_positions * self.ffn_dim * 4;
        let fa_q_full_bytes = n_positions * self.fa_q_full_dim * 4;
        let fa_q_bytes = n_positions * self.fa_q_dim * 4;
        let fa_kv_bytes = n_positions * self.fa_kv_dim * 4;
        for i in 0..self.qkv_bufs.len() {
            if self.fa_bridge_valid[i] {
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_input",
                    i,
                    &self.fa_bridge_input_bufs[i].buf,
                    &expected.fa_bridge_input_bufs[i].buf,
                    x_in_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_x",
                    i,
                    &self.fa_bridge_x_bufs[i].buf,
                    &expected.fa_bridge_x_bufs[i].buf,
                    x_in_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_q_full",
                    i,
                    &self.fa_bridge_q_full_bufs[i].buf,
                    &expected.fa_bridge_q_full_bufs[i].buf,
                    fa_q_full_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_q_norm",
                    i,
                    &self.fa_bridge_q_norm_bufs[i].buf,
                    &expected.fa_bridge_q_norm_bufs[i].buf,
                    fa_q_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_q",
                    i,
                    &self.fa_bridge_q_bufs[i].buf,
                    &expected.fa_bridge_q_bufs[i].buf,
                    fa_q_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_k",
                    i,
                    &self.fa_bridge_k_bufs[i].buf,
                    &expected.fa_bridge_k_bufs[i].buf,
                    fa_kv_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_v",
                    i,
                    &self.fa_bridge_v_bufs[i].buf,
                    &expected.fa_bridge_v_bufs[i].buf,
                    fa_kv_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_attn_raw",
                    i,
                    &self.fa_bridge_attn_raw_bufs[i].buf,
                    &expected.fa_bridge_attn_raw_bufs[i].buf,
                    fa_q_bytes,
                )? {
                    if fa_raw_atol > 0.0
                        && diff
                            .f32_stats
                            .as_ref()
                            .is_some_and(|stats| stats.max_abs <= fa_raw_atol)
                    {
                        continue;
                    }
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_attn_out",
                    i,
                    &self.fa_bridge_attn_out_bufs[i].buf,
                    &expected.fa_bridge_attn_out_bufs[i].buf,
                    fa_q_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_wo_residual",
                    i,
                    &self.fa_bridge_wo_residual_bufs[i].buf,
                    &expected.fa_bridge_wo_residual_bufs[i].buf,
                    x_in_bytes,
                )? {
                    return Ok(Some(diff));
                }
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "fa_bridge_layer_out",
                    i,
                    &self.fa_bridge_layer_out_bufs[i].buf,
                    &expected.fa_bridge_layer_out_bufs[i].buf,
                    x_in_bytes,
                )? {
                    return Ok(Some(diff));
                }
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "x_in",
                i,
                &self.x_in_bufs[i].buf,
                &expected.x_in_bufs[i].buf,
                x_in_bytes,
            )? {
                if x_in_atol > 0.0
                    && diff
                        .f32_stats
                        .as_ref()
                        .is_some_and(|stats| stats.max_abs <= x_in_atol)
                {
                    continue;
                }
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "qkv",
                i,
                &self.qkv_bufs[i].buf,
                &expected.qkv_bufs[i].buf,
                qkv_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "alpha",
                i,
                &self.alpha_bufs[i].buf,
                &expected.alpha_bufs[i].buf,
                alpha_beta_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "beta",
                i,
                &self.beta_bufs[i].buf,
                &expected.beta_bufs[i].buf,
                alpha_beta_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "q_raw",
                i,
                &self.q_raw_bufs[i].buf,
                &expected.q_raw_bufs[i].buf,
                q_raw_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "k_raw",
                i,
                &self.k_raw_bufs[i].buf,
                &expected.k_raw_bufs[i].buf,
                q_raw_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "v",
                i,
                &self.v_bufs[i].buf,
                &expected.v_bufs[i].buf,
                v_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "q",
                i,
                &self.q_bufs[i].buf,
                &expected.q_bufs[i].buf,
                v_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "k",
                i,
                &self.k_bufs[i].buf,
                &expected.k_bufs[i].buf,
                v_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "attn_out",
                i,
                &self.attn_out_bufs[i].buf,
                &expected.attn_out_bufs[i].buf,
                v_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "normed",
                i,
                &self.normed_bufs[i].buf,
                &expected.normed_bufs[i].buf,
                v_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "wo_input",
                i,
                &self.wo_input_bufs[i].buf,
                &expected.wo_input_bufs[i].buf,
                v_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "wo_residual_in",
                i,
                &self.wo_residual_in_bufs[i].buf,
                &expected.wo_residual_in_bufs[i].buf,
                x_in_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "attn_residual",
                i,
                &self.attn_residual_bufs[i].buf,
                &expected.attn_residual_bufs[i].buf,
                x_in_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "ffn_input",
                i,
                &self.ffn_input_bufs[i].buf,
                &expected.ffn_input_bufs[i].buf,
                x_in_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "ffn_gate",
                i,
                &self.ffn_gate_bufs[i].buf,
                &expected.ffn_gate_bufs[i].buf,
                ffn_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "ffn_up",
                i,
                &self.ffn_up_bufs[i].buf,
                &expected.ffn_up_bufs[i].buf,
                ffn_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "w_down_residual_in",
                i,
                &self.w_down_residual_in_bufs[i].buf,
                &expected.w_down_residual_in_bufs[i].buf,
                x_in_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "w_down_input",
                i,
                &self.w_down_input_bufs[i].buf,
                &expected.w_down_input_bufs[i].buf,
                ffn_bytes,
            )? {
                return Ok(Some(diff));
            }
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "layer_out",
                i,
                &self.layer_out_bufs[i].buf,
                &expected.layer_out_bufs[i].buf,
                x_in_bytes,
            )? {
                return Ok(Some(diff));
            }
        }
        Ok(None)
    }

    fn compare_x_inputs_to(
        &self,
        gpu: &Gpu,
        expected: &GdnTape,
        n_positions: usize,
    ) -> HipResult<Option<DeltaNetSnapshotDiff>> {
        let x_in_atol = dflash_rollback_x_in_atol_from_env();
        let x_in_bytes = n_positions * self.x_in_dim * 4;
        for i in 0..self.x_in_bufs.len() {
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                "x_in",
                i,
                &self.x_in_bufs[i].buf,
                &expected.x_in_bufs[i].buf,
                x_in_bytes,
            )? {
                if x_in_atol > 0.0
                    && diff
                        .f32_stats
                        .as_ref()
                        .is_some_and(|stats| stats.max_abs <= x_in_atol)
                {
                    continue;
                }
                return Ok(Some(diff));
            }
        }
        Ok(None)
    }

    fn compare_hidden_boundaries_to(
        &self,
        gpu: &Gpu,
        expected: &GdnTape,
        n_positions: usize,
    ) -> HipResult<Option<DeltaNetSnapshotDiff>> {
        let x_in_atol = dflash_rollback_x_in_atol_from_env();
        let hidden_bytes = n_positions * self.x_in_dim * 4;
        let v_bytes = n_positions * self.v_dim * 4;
        let ffn_bytes = n_positions * self.ffn_dim * 4;
        for i in 0..self.x_in_bufs.len() {
            for (family, actual, expected, bytes) in [
                (
                    "wo_residual_in",
                    &self.wo_residual_in_bufs[i].buf,
                    &expected.wo_residual_in_bufs[i].buf,
                    hidden_bytes,
                ),
                (
                    "attn_out",
                    &self.attn_out_bufs[i].buf,
                    &expected.attn_out_bufs[i].buf,
                    v_bytes,
                ),
                (
                    "normed",
                    &self.normed_bufs[i].buf,
                    &expected.normed_bufs[i].buf,
                    v_bytes,
                ),
                (
                    "wo_input",
                    &self.wo_input_bufs[i].buf,
                    &expected.wo_input_bufs[i].buf,
                    v_bytes,
                ),
                (
                    "attn_residual",
                    &self.attn_residual_bufs[i].buf,
                    &expected.attn_residual_bufs[i].buf,
                    hidden_bytes,
                ),
                (
                    "ffn_input",
                    &self.ffn_input_bufs[i].buf,
                    &expected.ffn_input_bufs[i].buf,
                    hidden_bytes,
                ),
                (
                    "ffn_gate",
                    &self.ffn_gate_bufs[i].buf,
                    &expected.ffn_gate_bufs[i].buf,
                    ffn_bytes,
                ),
                (
                    "ffn_up",
                    &self.ffn_up_bufs[i].buf,
                    &expected.ffn_up_bufs[i].buf,
                    ffn_bytes,
                ),
                (
                    "w_down_residual_in",
                    &self.w_down_residual_in_bufs[i].buf,
                    &expected.w_down_residual_in_bufs[i].buf,
                    hidden_bytes,
                ),
                (
                    "w_down_input",
                    &self.w_down_input_bufs[i].buf,
                    &expected.w_down_input_bufs[i].buf,
                    ffn_bytes,
                ),
                (
                    "layer_out",
                    &self.layer_out_bufs[i].buf,
                    &expected.layer_out_bufs[i].buf,
                    hidden_bytes,
                ),
            ] {
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu, family, i, actual, expected, bytes,
                )? {
                    if x_in_atol > 0.0
                        && bytes == hidden_bytes
                        && diff
                            .f32_stats
                            .as_ref()
                            .is_some_and(|stats| stats.max_abs <= x_in_atol)
                    {
                        continue;
                    }
                    return Ok(Some(diff));
                }
            }
            if i + 1 < self.x_in_bufs.len() {
                if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                    gpu,
                    "next_x_in",
                    i + 1,
                    &self.x_in_bufs[i + 1].buf,
                    &expected.x_in_bufs[i + 1].buf,
                    hidden_bytes,
                )? {
                    if x_in_atol > 0.0
                        && diff
                            .f32_stats
                            .as_ref()
                            .is_some_and(|stats| stats.max_abs <= x_in_atol)
                    {
                        continue;
                    }
                    return Ok(Some(diff));
                }
            }
        }
        Ok(None)
    }

    fn compare_wo_projection_deltas_to(
        &self,
        gpu: &Gpu,
        expected: &GdnTape,
        n_positions: usize,
    ) -> HipResult<Option<DeltaNetSnapshotDiff>> {
        let hidden_bytes = n_positions * self.x_in_dim * 4;
        for i in 0..self.x_in_bufs.len() {
            if let Some(diff) = compare_projection_delta_prefix_to_snapshot(
                gpu,
                "wo_projection_delta",
                i,
                &self.attn_residual_bufs[i].buf,
                &self.wo_residual_in_bufs[i].buf,
                &expected.attn_residual_bufs[i].buf,
                &expected.wo_residual_in_bufs[i].buf,
                hidden_bytes,
            )? {
                return Ok(Some(diff));
            }
        }
        Ok(None)
    }

    fn compare_gdn_inputs_layer_to(
        &self,
        gpu: &Gpu,
        expected: &GdnTape,
        layer_index: usize,
        n_positions: usize,
    ) -> HipResult<Option<DeltaNetSnapshotDiff>> {
        let v_bytes = n_positions * self.v_dim * 4;
        let alpha_beta_bytes = n_positions * self.n_v_heads * 4;
        for (family, actual, expected, bytes) in [
            (
                "gdn_q",
                &self.q_bufs[layer_index].buf,
                &expected.q_bufs[layer_index].buf,
                v_bytes,
            ),
            (
                "gdn_k",
                &self.k_bufs[layer_index].buf,
                &expected.k_bufs[layer_index].buf,
                v_bytes,
            ),
            (
                "gdn_v",
                &self.v_bufs[layer_index].buf,
                &expected.v_bufs[layer_index].buf,
                v_bytes,
            ),
            (
                "gdn_alpha_raw",
                &self.alpha_raw_bufs[layer_index].buf,
                &expected.alpha_raw_bufs[layer_index].buf,
                alpha_beta_bytes,
            ),
            (
                "gdn_beta_raw",
                &self.beta_raw_bufs[layer_index].buf,
                &expected.beta_raw_bufs[layer_index].buf,
                alpha_beta_bytes,
            ),
            (
                "gdn_alpha",
                &self.alpha_bufs[layer_index].buf,
                &expected.alpha_bufs[layer_index].buf,
                alpha_beta_bytes,
            ),
            (
                "gdn_beta",
                &self.beta_bufs[layer_index].buf,
                &expected.beta_bufs[layer_index].buf,
                alpha_beta_bytes,
            ),
        ] {
            if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                gpu,
                family,
                layer_index,
                actual,
                expected,
                bytes,
            )? {
                return Ok(Some(diff));
            }
        }
        Ok(None)
    }

    fn compare_gdn_inputs_to(
        &self,
        gpu: &Gpu,
        expected: &GdnTape,
        n_positions: usize,
    ) -> HipResult<Option<DeltaNetSnapshotDiff>> {
        for layer_index in 0..self.q_bufs.len() {
            if let Some(diff) =
                self.compare_gdn_inputs_layer_to(gpu, expected, layer_index, n_positions)?
            {
                return Ok(Some(diff));
            }
        }
        Ok(None)
    }

    fn replay_gdn_fused_gate_conv_for_compare(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        expected_state: &DeltaNetSnapshot,
        n_steps: usize,
    ) -> HipResult<(
        Option<DeltaNetSnapshotDiff>,
        Option<DeltaNetSnapshotDiff>,
        Option<DeltaNetSnapshotDiff>,
    )> {
        assert!(
            n_steps <= self.max_n,
            "replay_gdn_fused_gate_conv_for_compare: n_steps {n_steps} > max_n {}",
            self.max_n
        );
        let n_v_heads = self.n_v_heads;
        let n_key_heads = self.n_key_heads;
        let hd = self.key_head_dim;
        let v_dim = self.v_dim;
        let k_dim = self.k_dim;
        let value_head_dim = self.value_head_dim;
        let mut la_idx = 0usize;
        let mut first_post_fused_diff: Option<DeltaNetSnapshotDiff> = None;
        let mut first_gdn_input_diff: Option<DeltaNetSnapshotDiff> = None;
        let mut first_layer_state_diff: Option<DeltaNetSnapshotDiff> = None;

        for (layer_idx, lt) in config.layer_types.iter().enumerate() {
            if *lt != qwen35::LayerType::LinearAttention {
                continue;
            }
            let (conv_weight, dt_bias, a_log) = match &weights.layers[layer_idx] {
                qwen35::LayerWeights::DeltaNet(l) => (&l.conv_weight, &l.dt_bias, &l.a_log),
                qwen35::LayerWeights::DeltaNetMoe(l) => (&l.conv_weight, &l.dt_bias, &l.a_log),
                _ => unreachable!("LA layer type mismatch in replay_gdn"),
            };

            for step in 0..n_steps {
                let qkv = self.qkv_bufs[la_idx].sub_offset(step * self.qkv_dim, self.qkv_dim);
                let alpha = self.alpha_scratch.sub_offset(step * n_v_heads, n_v_heads);
                let beta = self.beta_scratch.sub_offset(step * n_v_heads, n_v_heads);
                let q_raw = self.q_raw_scratch.sub_offset(step * k_dim, k_dim);
                let k_raw = self.k_raw_scratch.sub_offset(step * k_dim, k_dim);
                let v = self.v_scratch.sub_offset(step * v_dim, v_dim);
                let gate_offset_bytes = step * n_v_heads * 4;
                let gate_row_bytes = n_v_heads * 4;
                gpu.hip.memcpy_dtod_at(
                    &alpha.buf,
                    0,
                    &self.alpha_raw_bufs[la_idx].buf,
                    gate_offset_bytes,
                    gate_row_bytes,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &beta.buf,
                    0,
                    &self.beta_raw_bufs[la_idx].buf,
                    gate_offset_bytes,
                    gate_row_bytes,
                )?;
                gpu.fused_sigmoid_alpha_gate_conv1d_silu_split_f32(
                    &beta,
                    &alpha,
                    dt_bias,
                    a_log,
                    &q_raw,
                    &k_raw,
                    &v,
                    &qkv,
                    conv_weight,
                    &dn_state.conv_states[la_idx],
                    n_v_heads,
                    k_dim,
                    v_dim,
                )?;
            }

            if first_post_fused_diff.is_none() {
                let q_raw_bytes = n_steps * k_dim * 4;
                let v_bytes = n_steps * v_dim * 4;
                let alpha_beta_bytes = n_steps * n_v_heads * 4;
                for (family, actual, expected, bytes) in [
                    (
                        "fused_q_raw",
                        &self.q_raw_scratch.buf,
                        &self.q_raw_bufs[la_idx].buf,
                        q_raw_bytes,
                    ),
                    (
                        "fused_k_raw",
                        &self.k_raw_scratch.buf,
                        &self.k_raw_bufs[la_idx].buf,
                        q_raw_bytes,
                    ),
                    (
                        "fused_v",
                        &self.v_scratch.buf,
                        &self.v_bufs[la_idx].buf,
                        v_bytes,
                    ),
                    (
                        "fused_alpha",
                        &self.alpha_scratch.buf,
                        &self.alpha_bufs[la_idx].buf,
                        alpha_beta_bytes,
                    ),
                    (
                        "fused_beta",
                        &self.beta_scratch.buf,
                        &self.beta_bufs[la_idx].buf,
                        alpha_beta_bytes,
                    ),
                ] {
                    if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                        gpu, family, la_idx, actual, expected, bytes,
                    )? {
                        first_post_fused_diff = Some(diff);
                        break;
                    }
                }
            }

            for step in 0..n_steps {
                let q_raw = self.q_raw_scratch.sub_offset(step * k_dim, k_dim);
                let k_raw = self.k_raw_scratch.sub_offset(step * k_dim, k_dim);
                gpu.fused_qk_l2_norm_scale_f32(
                    &q_raw,
                    &k_raw,
                    n_key_heads,
                    hd,
                    1.0 / (hd as f32).sqrt(),
                    config.norm_eps,
                )?;
                if n_key_heads < n_v_heads {
                    let ratio = n_v_heads / n_key_heads;
                    let q = self.q_scratch.sub_offset(step * v_dim, v_dim);
                    let k = self.k_scratch.sub_offset(step * v_dim, v_dim);
                    gpu.repeat_interleave_qk_f32(&q_raw, &k_raw, &q, &k, n_key_heads, ratio, hd)?;
                } else {
                    let q = self.q_scratch.sub_offset(step * v_dim, v_dim);
                    let k = self.k_scratch.sub_offset(step * v_dim, v_dim);
                    gpu.hip
                        .memcpy_dtod_at(&q.buf, 0, &q_raw.buf, 0, k_dim * 4)?;
                    gpu.hip
                        .memcpy_dtod_at(&k.buf, 0, &k_raw.buf, 0, k_dim * 4)?;
                };
            }

            if first_gdn_input_diff.is_none() {
                let v_bytes = n_steps * v_dim * 4;
                let alpha_beta_bytes = n_steps * n_v_heads * 4;
                for (family, actual, expected, bytes) in [
                    (
                        "gdn_q",
                        &self.q_scratch.buf,
                        &self.q_bufs[la_idx].buf,
                        v_bytes,
                    ),
                    (
                        "gdn_k",
                        &self.k_scratch.buf,
                        &self.k_bufs[la_idx].buf,
                        v_bytes,
                    ),
                    (
                        "gdn_v",
                        &self.v_scratch.buf,
                        &self.v_bufs[la_idx].buf,
                        v_bytes,
                    ),
                    (
                        "gdn_alpha",
                        &self.alpha_scratch.buf,
                        &self.alpha_bufs[la_idx].buf,
                        alpha_beta_bytes,
                    ),
                    (
                        "gdn_beta",
                        &self.beta_scratch.buf,
                        &self.beta_bufs[la_idx].buf,
                        alpha_beta_bytes,
                    ),
                ] {
                    if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                        gpu, family, la_idx, actual, expected, bytes,
                    )? {
                        first_gdn_input_diff = Some(diff);
                        break;
                    }
                }
            }

            for step in 0..n_steps {
                let alpha = self.alpha_scratch.sub_offset(step * n_v_heads, n_v_heads);
                let beta = self.beta_scratch.sub_offset(step * n_v_heads, n_v_heads);
                let q = self.q_scratch.sub_offset(step * v_dim, v_dim);
                let k = self.k_scratch.sub_offset(step * v_dim, v_dim);
                let v = self.v_scratch.sub_offset(step * v_dim, v_dim);
                let out = self.attn_scratch.sub_offset(step * v_dim, v_dim);
                match dn_state.quant {
                    qwen35::StateQuant::FP32 => gpu.gated_delta_net_f32(
                        &q,
                        &k,
                        &v,
                        &alpha,
                        &beta,
                        &dn_state.s_matrices[la_idx],
                        &out,
                        1,
                        n_v_heads,
                        value_head_dim,
                    )?,
                    qwen35::StateQuant::FP16 => gpu.gated_delta_net_f16_batch_seq(
                        &q,
                        &k,
                        &v,
                        &alpha,
                        &beta,
                        &dn_state.s_matrices[la_idx],
                        &out,
                        1,
                        n_v_heads,
                        value_head_dim,
                    )?,
                }
            }

            if first_layer_state_diff.is_none() {
                first_layer_state_diff =
                    compare_delta_net_layer_to_snapshot(gpu, dn_state, expected_state, la_idx)?;
            }

            la_idx += 1;
        }
        Ok((
            first_post_fused_diff,
            first_gdn_input_diff,
            first_layer_state_diff,
        ))
    }

    fn replay_gdn_token_major_inner(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
        compare_attn_out: bool,
        frame_order: GdnReplayFrameOrder,
    ) -> HipResult<Option<(usize, DeltaNetSnapshotDiff)>> {
        assert!(
            n_steps <= self.max_n,
            "replay_gdn_token_major_inner: n_steps {n_steps} > max_n {}",
            self.max_n
        );
        let n_v_heads = self.n_v_heads;
        let n_key_heads = self.n_key_heads;
        let hd = self.key_head_dim;
        let v_dim = self.v_dim;
        let k_dim = self.k_dim;
        let value_head_dim = self.value_head_dim;
        let mut first_attn_out_diff: Option<(usize, DeltaNetSnapshotDiff)> = None;

        for step in 0..n_steps {
            let mut la_idx = 0usize;
            for (layer_idx, lt) in config.layer_types.iter().enumerate() {
                if *lt != qwen35::LayerType::LinearAttention {
                    continue;
                }
                let (conv_weight, dt_bias, a_log) = match &weights.layers[layer_idx] {
                    qwen35::LayerWeights::DeltaNet(l) => (&l.conv_weight, &l.dt_bias, &l.a_log),
                    qwen35::LayerWeights::DeltaNetMoe(l) => (&l.conv_weight, &l.dt_bias, &l.a_log),
                    _ => unreachable!("LA layer type mismatch in replay_gdn"),
                };

                let qkv = self.qkv_bufs[la_idx].sub_offset(step * self.qkv_dim, self.qkv_dim);
                let alpha = self.alpha_scratch.sub_offset(step * n_v_heads, n_v_heads);
                let beta = self.beta_scratch.sub_offset(step * n_v_heads, n_v_heads);
                let q_raw = self.q_raw_scratch.sub_offset(step * k_dim, k_dim);
                let k_raw = self.k_raw_scratch.sub_offset(step * k_dim, k_dim);
                let v = self.v_scratch.sub_offset(step * v_dim, v_dim);
                let gate_offset_bytes = step * n_v_heads * 4;
                let gate_row_bytes = n_v_heads * 4;
                gpu.hip.memcpy_dtod_at(
                    &alpha.buf,
                    0,
                    &self.alpha_raw_bufs[la_idx].buf,
                    gate_offset_bytes,
                    gate_row_bytes,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &beta.buf,
                    0,
                    &self.beta_raw_bufs[la_idx].buf,
                    gate_offset_bytes,
                    gate_row_bytes,
                )?;
                gpu.fused_sigmoid_alpha_gate_conv1d_silu_split_f32(
                    &beta,
                    &alpha,
                    dt_bias,
                    a_log,
                    &q_raw,
                    &k_raw,
                    &v,
                    &qkv,
                    conv_weight,
                    &dn_state.conv_states[la_idx],
                    n_v_heads,
                    k_dim,
                    v_dim,
                )?;

                gpu.fused_qk_l2_norm_scale_f32(
                    &q_raw,
                    &k_raw,
                    n_key_heads,
                    hd,
                    1.0 / (hd as f32).sqrt(),
                    config.norm_eps,
                )?;
                let (q, k) = if n_key_heads < n_v_heads {
                    let ratio = n_v_heads / n_key_heads;
                    let q = self.q_scratch.sub_offset(step * v_dim, v_dim);
                    let k = self.k_scratch.sub_offset(step * v_dim, v_dim);
                    gpu.repeat_interleave_qk_f32(&q_raw, &k_raw, &q, &k, n_key_heads, ratio, hd)?;
                    (q, k)
                } else {
                    (q_raw, k_raw)
                };
                let out = self.attn_scratch.sub_offset(step * v_dim, v_dim);
                frame_order.set_before_gdn(gpu, la_idx, step, n_steps);
                match dn_state.quant {
                    qwen35::StateQuant::FP32 => gpu.gated_delta_net_f32(
                        &q,
                        &k,
                        &v,
                        &alpha,
                        &beta,
                        &dn_state.s_matrices[la_idx],
                        &out,
                        1,
                        n_v_heads,
                        value_head_dim,
                    )?,
                    qwen35::StateQuant::FP16 => gpu.gated_delta_net_f16_batch_seq(
                        &q,
                        &k,
                        &v,
                        &alpha,
                        &beta,
                        &dn_state.s_matrices[la_idx],
                        &out,
                        1,
                        n_v_heads,
                        value_head_dim,
                    )?,
                }
                if compare_attn_out && first_attn_out_diff.is_none() {
                    let expected = self.attn_out_bufs[la_idx].sub_offset(step * v_dim, v_dim);
                    if let Some(diff) = compare_device_buffer_prefix_to_snapshot(
                        gpu,
                        "replay_attn_out",
                        la_idx,
                        &out.buf,
                        &expected.buf,
                        v_dim * 4,
                    )? {
                        first_attn_out_diff = Some((step, diff));
                    }
                }
                la_idx += 1;
            }
        }
        Ok(first_attn_out_diff)
    }

    fn replay_gdn_fused_gate_conv_token_major_for_compare(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
    ) -> HipResult<Option<(usize, DeltaNetSnapshotDiff)>> {
        self.replay_gdn_token_major_inner(
            gpu,
            weights,
            config,
            dn_state,
            n_steps,
            true,
            GdnReplayFrameOrder::Natural,
        )
    }

    fn replay_gdn_fused_gate_conv_token_major_layer_major_frames_for_compare(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
        frame_base: u32,
    ) -> HipResult<Option<(usize, DeltaNetSnapshotDiff)>> {
        self.replay_gdn_token_major_inner(
            gpu,
            weights,
            config,
            dn_state,
            n_steps,
            true,
            GdnReplayFrameOrder::LayerMajor { base: frame_base },
        )
    }

    fn replay_gdn_token_major_for_state_compare(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
    ) -> HipResult<()> {
        self.replay_gdn_token_major_inner(
            gpu,
            weights,
            config,
            dn_state,
            n_steps,
            false,
            GdnReplayFrameOrder::Natural,
        )
        .map(|_| ())
    }

    /// Replay the full LA sub-pipeline (conv1d + qk-l2norm + repeat-interleave +
    /// GDN recurrence) for `n_steps` across all LinearAttention layers. Advances
    /// both `dn_state.s_matrices`/`s_scales` AND `dn_state.conv_states` by
    /// exactly `n_steps` single-token updates. Caller must have restored the
    /// DN snapshot to the pre-verify point before calling this.
    ///
    /// Graph-capture path (OPT-IN with HIPFIRE_REPLAY_GRAPH=1): per distinct
    /// n_steps, the first call runs direct as a warmup, the second captures a
    /// hipGraph, and subsequent calls replay the graph. Eligibility:
    /// gpu.active_stream must be Some (so a verify-graph path that already
    /// created one has run first in this cycle).
    ///
    /// MEASURED NULL RESULT (2026-04-21, 27B HumanEval @ accept≈10):
    /// 77.27 → 77.41 tok/s (+0.18 %, noise). τ and mean_committed byte-exact
    /// across A/B. Replay's ~192 kernel launches per cycle add ~0.3 ms of
    /// dispatch API time out of a 130 ms cycle — graphing them saves that
    /// 0.3 ms but cycle cost lives in GDN kernel execution time (scales
    /// linearly with n_steps). Kept as opt-in infrastructure for future
    /// launch-overhead-dominated workloads (smaller models, finer kernels).
    pub fn replay_gdn(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
    ) -> HipResult<()> {
        let graph_enabled = std::env::var("HIPFIRE_REPLAY_GRAPH").ok().as_deref() == Some("1");
        let can_graph = graph_enabled && gpu.active_stream.is_some();

        if can_graph && gpu.replay_has_graph(n_steps) {
            return gpu.replay_graph_launch(n_steps);
        }

        if can_graph && gpu.replay_needs_warmup(n_steps) {
            self.replay_gdn_inner(gpu, weights, config, dn_state, n_steps)?;
            gpu.replay_mark_warmup_done(n_steps);
            return Ok(());
        }

        if can_graph {
            gpu.begin_replay_graph_capture(n_steps)?;
            let r = self.replay_gdn_inner(gpu, weights, config, dn_state, n_steps);
            if r.is_ok() {
                gpu.end_replay_graph_capture()?;
                // Same pattern as verify_graph: hipStreamBeginCapture records
                // without executing, so launch once here to apply this cycle's
                // state updates.
                gpu.replay_graph_launch(n_steps)?;
                return Ok(());
            } else {
                let _ = gpu
                    .hip
                    .stream_end_capture(gpu.active_stream.as_ref().unwrap());
                gpu.capture_mode = false;
                gpu.capture_blobs.clear();
                return r;
            }
        }

        self.replay_gdn_inner(gpu, weights, config, dn_state, n_steps)
    }

    /// Direct kernel path — the original `replay_gdn` body, retained as a
    /// helper so both the graph-warmup first call and the non-graph fallback
    /// share one implementation.
    fn replay_gdn_inner(
        &self,
        gpu: &mut Gpu,
        weights: &qwen35::Qwen35Weights,
        config: &qwen35::Qwen35Config,
        dn_state: &mut qwen35::DeltaNetState,
        n_steps: usize,
    ) -> HipResult<()> {
        assert!(
            n_steps <= self.max_n,
            "replay_gdn: n_steps {n_steps} > max_n"
        );
        let n_v_heads = self.n_v_heads;
        let n_key_heads = self.n_key_heads;
        let hd = self.key_head_dim;
        let v_dim = self.v_dim;
        let k_dim = self.k_dim;
        let value_head_dim = self.value_head_dim;
        let mut la_idx = 0usize;

        for (layer_idx, lt) in config.layer_types.iter().enumerate() {
            if *lt != qwen35::LayerType::LinearAttention {
                continue;
            }
            let conv_weight = match &weights.layers[layer_idx] {
                qwen35::LayerWeights::DeltaNet(l) => &l.conv_weight,
                qwen35::LayerWeights::DeltaNetMoe(l) => &l.conv_weight,
                _ => unreachable!("LA layer type mismatch in replay_gdn"),
            };

            // 1. conv1d + SiLU + split — advances conv_state, writes
            //    (q_raw, k_raw, v) into scratch.
            gpu.conv1d_silu_split_f32_n(
                &self.q_raw_scratch,
                &self.k_raw_scratch,
                &self.v_scratch,
                &self.qkv_bufs[la_idx],
                conv_weight,
                &dn_state.conv_states[la_idx],
                k_dim,
                v_dim,
                n_steps,
            )?;

            // 2. L2 norm(Q) + L2 norm(K) + scale(Q).
            gpu.fused_qk_l2_norm_scale_f32_batched(
                &self.q_raw_scratch,
                &self.k_raw_scratch,
                n_key_heads,
                hd,
                1.0 / (hd as f32).sqrt(),
                config.norm_eps,
                n_steps,
            )?;

            // 3. Repeat-interleave if GQA.
            if n_key_heads < n_v_heads {
                let ratio = n_v_heads / n_key_heads;
                gpu.repeat_interleave_qk_f32_batched(
                    &self.q_raw_scratch,
                    &self.k_raw_scratch,
                    &self.q_scratch,
                    &self.k_scratch,
                    n_key_heads,
                    ratio,
                    hd,
                    n_steps,
                )?;
            } else {
                let bytes = n_steps * k_dim * 4;
                gpu.hip.memcpy_dtod_at(
                    &self.q_scratch.buf,
                    0,
                    &self.q_raw_scratch.buf,
                    0,
                    bytes,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &self.k_scratch.buf,
                    0,
                    &self.k_raw_scratch.buf,
                    0,
                    bytes,
                )?;
            }

            // 4. GDN recurrence — advances S_state.
            match dn_state.quant {
                qwen35::StateQuant::FP32 => gpu.gated_delta_net_f32(
                    &self.q_scratch,
                    &self.k_scratch,
                    &self.v_scratch,
                    &self.alpha_bufs[la_idx],
                    &self.beta_bufs[la_idx],
                    &dn_state.s_matrices[la_idx],
                    &self.attn_scratch,
                    n_steps,
                    n_v_heads,
                    value_head_dim,
                )?,
                qwen35::StateQuant::FP16 => {
                    // Per-token, NOT the batched helper — same reason the Q8 arm
                    // this replaces looped. Rollback parity is defined against
                    // decode's per-token recurrent-state cadence, and the batched
                    // f16 kernel narrows the state to f16 ONCE after N tokens
                    // instead of once per token. That is fine for
                    // throughput-oriented prefill but not for replaying the
                    // AR-equivalent accepted prefix, where the replayed state
                    // must match what decode would have produced step by step.
                    //
                    // FP32 above can stay batched because it has no narrowing at
                    // all, so batched and per-token are identical there. f16 is
                    // the case where the distinction reappears.
                    hipfire_rdna::kernel_trace::record_fallback(
                        "dflash rollback GDN: per-token f16 recurrence",
                        &format!("StateQuant::FP16, {n_steps} single-step launches"),
                    );
                    for step in 0..n_steps {
                        let q = self.q_scratch.sub_offset(step * v_dim, v_dim);
                        let k = self.k_scratch.sub_offset(step * v_dim, v_dim);
                        let v = self.v_scratch.sub_offset(step * v_dim, v_dim);
                        let alpha = self.alpha_bufs[la_idx].sub_offset(step * n_v_heads, n_v_heads);
                        let beta = self.beta_bufs[la_idx].sub_offset(step * n_v_heads, n_v_heads);
                        let out = self.attn_scratch.sub_offset(step * v_dim, v_dim);
                        gpu.gated_delta_net_f16_batch_seq(
                            &q,
                            &k,
                            &v,
                            &alpha,
                            &beta,
                            &dn_state.s_matrices[la_idx],
                            &out,
                            1,
                            n_v_heads,
                            value_head_dim,
                        )?;
                    }
                }
            }

            la_idx += 1;
        }
        Ok(())
    }

    /// Slow-path companion to `replay_gdn` (Task #101 slow-path-kill, 2026-04-23).
    ///
    /// When the committed tree path diverges from the linearization order
    /// (`spine_accept = false` in `spec_step_ddtree_batched`), the per-tree-
    /// node qkv / alpha / beta innovations captured during tree verify at
    /// positions `[0..big_n]` need to be rearranged so that linear replay
    /// position `i+1` holds the values for accepted tree node
    /// `accepted_node_indices[i]`. Position 0 (seed) is already correct and
    /// stays put; positions 1..=accept_len are gathered from their
    /// tree-linearization slots.
    ///
    /// Uses `kv_compact_gather` (a generic slot-indexed row-gather kernel)
    /// via `gather_scratch` as staging, then memcpys back to the tape's
    /// own storage. The caller uploads `gather_indices_dev` with:
    ///   indices[0] = 0                              (seed stays at 0)
    ///   indices[i+1] = accepted_node_indices[i] + 1 (tree node → tape row)
    /// for `i ∈ [0, accept_len)`.
    pub fn gather_accepted(
        &self,
        gpu: &mut Gpu,
        gather_indices_dev: &GpuTensor,
        gather_scratch: &GpuTensor,
        n_positions: usize,
    ) -> HipResult<()> {
        let qkv_row_bytes = self.qkv_dim * 4;
        let alpha_row_bytes = self.n_v_heads * 4;
        for layer in 0..self.qkv_bufs.len() {
            // qkv
            gpu.kv_compact_gather(
                &self.qkv_bufs[layer],
                gather_scratch,
                gather_indices_dev,
                qkv_row_bytes,
                n_positions,
            )?;
            gpu.hip.memcpy_dtod_at(
                &self.qkv_bufs[layer].buf,
                0,
                &gather_scratch.buf,
                0,
                n_positions * qkv_row_bytes,
            )?;
            // alpha
            gpu.kv_compact_gather(
                &self.alpha_bufs[layer],
                gather_scratch,
                gather_indices_dev,
                alpha_row_bytes,
                n_positions,
            )?;
            gpu.hip.memcpy_dtod_at(
                &self.alpha_bufs[layer].buf,
                0,
                &gather_scratch.buf,
                0,
                n_positions * alpha_row_bytes,
            )?;
            // beta
            gpu.kv_compact_gather(
                &self.beta_bufs[layer],
                gather_scratch,
                gather_indices_dev,
                alpha_row_bytes,
                n_positions,
            )?;
            gpu.hip.memcpy_dtod_at(
                &self.beta_bufs[layer].buf,
                0,
                &gather_scratch.buf,
                0,
                n_positions * alpha_row_bytes,
            )?;
        }
        Ok(())
    }
}

impl DeltaNetTape {
    pub fn new_for(gpu: &mut Gpu, state: &DeltaNetState, n_slots: usize) -> HipResult<Self> {
        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            slots.push(DeltaNetSnapshot::new_for(gpu, state)?);
        }
        Ok(Self { slots })
    }

    pub fn n_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn save_at(&mut self, slot: usize, state: &DeltaNetState, gpu: &mut Gpu) -> HipResult<()> {
        self.slots[slot].save_from(state, gpu)
    }

    pub fn restore_from(
        &self,
        slot: usize,
        state: &mut DeltaNetState,
        gpu: &mut Gpu,
    ) -> HipResult<()> {
        self.slots[slot].restore_to(state, gpu)
    }
}

/// Compute the DFlash target-layer extraction indices for a model of
/// `num_target_layers` layers. Matches the `build_target_layer_ids` function in
/// the DFlash reference implementation:
///
/// ```text
/// start = 1
/// end   = num_target_layers - 3        # 29 for num_target_layers=32
/// step  = (end - start) / (num_extract - 1)
/// layers[i] = round(start + i * step)  # for i in 0..num_extract
/// ```
///
/// For Qwen3.5-9B (32 layers) and 5 extraction layers this returns
/// `[1, 8, 15, 22, 29]`, matching the hard-coded indices in the HuggingFace
/// `z-lab/Qwen3.5-9B-DFlash` config.
pub fn dflash_extract_layer_ids(num_target_layers: usize, num_extract: usize) -> Vec<usize> {
    if num_extract == 0 {
        return Vec::new();
    }
    if num_extract == 1 {
        return vec![1];
    }
    let start: f32 = 1.0;
    let end: f32 = (num_target_layers as i32 - 3).max(1) as f32;
    let step = (end - start) / (num_extract as f32 - 1.0);
    let mut ids: Vec<usize> = (0..num_extract)
        .map(|i| (start + i as f32 * step).round() as usize)
        .collect();
    // Force strictly increasing. On a SHALLOW target the spread collapses:
    // `end` floors at 1, so n_layers <= 4 with num_extract >= 2 produced
    // [1, 1, ...] — duplicates that `validate_hidden_extract_layers` rejects
    // with "must be unique and increasing", i.e. a panic at ring-buffer
    // construction rather than a diagnosable error. A 4-layer tiny fixture hits
    // it immediately.
    //
    // This pass only fires on collapse: the 40-layer/8-extract production shape
    // yields [1, 6, 11, 16, 22, 27, 32, 37] both before and after.
    let last = num_target_layers.saturating_sub(1);
    for i in 0..ids.len() {
        if i > 0 && ids[i] <= ids[i - 1] {
            ids[i] = ids[i - 1] + 1;
        }
        ids[i] = ids[i].min(last);
    }
    // Clamping can re-collapse at the tail when num_extract > num_target_layers,
    // which is unsatisfiable; drop the overflow rather than emit duplicates.
    ids.dedup();
    ids
}

/// Ring buffer holding the most recent `max_positions` of hidden state
/// extractions from the target model's forward pass. Each of the `extract_layers`
/// entries is a `[max_positions, hidden_dim]` f32 GPU tensor. `head` is the
/// position that the NEXT write will land at (0..max_positions). `written` is
/// the total cumulative number of writes, used to tell full vs partial buffer.
///
/// For DFlash, the draft model pulls a contiguous slice ending at the most
/// recent position to use as context KV input.
/// Persistent scratch for `spec_step_ddtree_batched` — eliminates the
/// per-cycle alloc/free churn that dominated early-benchmark wall-clock
/// time. Allocated once at session start, sized for the maximum tree we
/// may see.
///
/// Contents:
/// - `attn_bias`: `[max_n × max_n]` f32 additive bias buffer. `max_n =
///   1 + tree_budget`. Per cycle the caller uploads `big_n × big_n`
///   floats into its head — unused tail space is irrelevant because the
///   FA kernel reads at `global_bid * block_cols + col` with `block_cols
///   = big_n`.
///
/// Callers pass this by `&mut` to `spec_step_ddtree_batched`. It's OK
/// to over-allocate (max_n larger than any cycle's actual tree) — the
/// per-cycle cost is only the htod of the current cycle's mask bytes.
pub struct DdtreeScratch {
    pub max_n: usize,
    pub attn_bias: GpuTensor,
    /// Per-slot parent index consumed by tree-aware LA kernels when
    /// `HIPFIRE_DDTREE_TREE_LA=1`. `[max_n]` i32, uploaded fresh each
    /// cycle via `memcpy_htod` before calling `verify_dflash_block_tree`.
    /// Allocated as Raw bytes (4 × max_n) since there's no i32 DType.
    pub parent_indices: GpuTensor,
    /// Slow-path gather scratch (Task #101 slow-path-kill, 2026-04-23).
    /// When the committed tree path diverges from the rank-0 linearization
    /// (`spine_accept = false`), we need to rearrange already-computed
    /// per-position state into committed-chain order instead of paying a
    /// full re-verify forward. Three buffers:
    ///  - `kv_gather_indices`: [max_n] i32 device buf holding absolute KV
    ///    slot indices `[start_pos + 0, start_pos + 1 + accepted[0], ...]`
    ///    that `kv_compact_gather` reads to select K/V rows per layer.
    ///  - `kv_gather_scratch_k` / `_v`: per-layer gather destination + memcpy
    ///    staging, sized to hold `max_n × widest_k_bpp` / `widest_v_bpp`
    ///    bytes for the KV quant modes this model may use.
    pub kv_gather_indices: GpuTensor,
    pub kv_gather_scratch_k: GpuTensor,
    pub kv_gather_scratch_v: GpuTensor,
    /// Separately: the GdnTape also needs a gather-then-copy-back staging
    /// buffer for qkv/alpha/beta bufs. Sized to the widest tape row
    /// (`qkv_dim * 4` bytes) × `max_n`. Reused across all LA layers.
    pub tape_gather_scratch: GpuTensor,
    /// Path B per-FA-layer pre-RoPE K capture (slow-path-kill, WIP).
    /// One F32 tensor of `[max_n × n_kv_heads × head_dim]` per FullAttention
    /// layer in `config.layer_types`. Tree verify memcpy_dtods K into the
    /// matching slot BEFORE the RoPE kernel rotates K in-place. Slow path
    /// then re-RoPEs with committed positions instead of linearization
    /// positions. Empty Vec when Path B isn't wired (default today).
    pub pre_rope_k: Vec<GpuTensor>,
}

impl DdtreeScratch {
    /// Allocate for a worst-case tree of `max_budget` non-root nodes.
    ///
    /// `n_kv_heads` / `head_dim` come from the target's Qwen35Config and
    /// size the KV-gather staging buffers for the widest-possible quant
    /// mode (Q8, asym2/3/4 all ≤ Q8 bpp in bytes-per-position on K;
    /// V is always Q8 for the asym* modes).
    ///
    /// `qkv_dim` is the per-position GdnTape qkv row width (k_dim × 2 +
    /// v_dim) — see `GdnTape::new_for_config`.
    pub fn new(
        gpu: &mut Gpu,
        max_budget: usize,
        n_kv_heads: usize,
        head_dim: usize,
        qkv_dim: usize,
        n_fa_layers: usize,
    ) -> HipResult<Self> {
        let max_n = 1 + max_budget;
        let attn_bias = gpu.alloc_tensor(&[max_n * max_n], hipfire_rdna::DType::F32)?;
        let parent_indices = gpu.alloc_tensor(&[max_n * 4], hipfire_rdna::DType::Raw)?;
        // Path B per-FA-layer pre-RoPE K capture. Sized once at session
        // init. Empty on n_fa_layers=0 → capture is a no-op even if the
        // env gate is set (slow-path-kill won't have data to consume).
        let mut pre_rope_k: Vec<GpuTensor> = Vec::with_capacity(n_fa_layers);
        for _ in 0..n_fa_layers {
            pre_rope_k.push(
                gpu.alloc_tensor(&[max_n * n_kv_heads * head_dim], hipfire_rdna::DType::F32)?,
            );
        }

        // Widest bytes-per-position across KV quant modes we might run under.
        // Mirrors TriAttention's `widest_bpp` sizing (see triattn.rs:784).
        let q8_bpp = n_kv_heads * (head_dim / 32) * 34;
        let asym3_k_bpp = n_kv_heads * (4 + (head_dim * 3) / 8);
        let asym4_k_bpp = n_kv_heads * (4 + head_dim / 2);
        let asym2_k_bpp = n_kv_heads * (4 + head_dim / 4);
        let widest_k_bpp = q8_bpp.max(asym3_k_bpp).max(asym4_k_bpp).max(asym2_k_bpp);
        let widest_v_bpp = q8_bpp;

        let kv_gather_indices = gpu.alloc_tensor(&[max_n * 4], hipfire_rdna::DType::Raw)?;
        // Raw byte buffers sized to hold `max_n` full K / V rows.
        let kv_gather_scratch_k =
            gpu.alloc_tensor(&[(max_n * widest_k_bpp + 3) / 4], hipfire_rdna::DType::F32)?;
        let kv_gather_scratch_v =
            gpu.alloc_tensor(&[(max_n * widest_v_bpp + 3) / 4], hipfire_rdna::DType::F32)?;
        // Tape rows are F32 projections, so sized in F32 elements directly.
        let tape_gather_scratch = gpu.alloc_tensor(&[max_n * qkv_dim], hipfire_rdna::DType::F32)?;

        Ok(Self {
            max_n,
            attn_bias,
            parent_indices,
            kv_gather_indices,
            kv_gather_scratch_k,
            kv_gather_scratch_v,
            tape_gather_scratch,
            pre_rope_k,
        })
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.attn_bias);
        let _ = gpu.free_tensor(self.parent_indices);
        let _ = gpu.free_tensor(self.kv_gather_indices);
        let _ = gpu.free_tensor(self.kv_gather_scratch_k);
        let _ = gpu.free_tensor(self.kv_gather_scratch_v);
        let _ = gpu.free_tensor(self.tape_gather_scratch);
        for t in self.pre_rope_k {
            let _ = gpu.free_tensor(t);
        }
    }
}

/// Persistent per-decode-cycle scratch for the target verify pass and the
/// draft lm_head. Prior to 2026-04-16 these were allocated fresh every cycle
/// inside `verify_dflash_block_inner` and `spec_step_dflash` — ~8 hipMalloc
/// + hipFree pairs per cycle (biggest are 16 MB logits buffers). The HIP
/// allocator is 50–200 µs per call, so per-cycle overhead was 0.5–1.5 ms
/// just in allocator churn. Preallocating once at session start removes
/// the churn with no correctness impact.
///
/// `max_n` must be ≥ max of (verify block size, tree-verify node count).
/// The demo sizes it to `max(block_size, 1 + tree_budget)` to cover both
/// the vanilla DFlash and DDTree paths.
pub struct VerifyScratch {
    pub max_n: usize,
    pub dim: usize,
    pub vocab: usize,
    pub hidden_k: usize,
    /// Post-output-norm hidden from the target forward, [max_n × dim] F32.
    /// Drives the per-position lm_head GEMM.
    pub final_hidden: GpuTensor,
    /// Scratch logits from target + draft lm_head, [max_n × vocab] F32.
    /// Reused across target verify (n=B) and draft lm_head (n=B-1).
    pub logits: GpuTensor,
    /// FWHT-rotated hidden for MQ4 lm_head path, [max_n × hidden_k] F32.
    /// Allocated unconditionally; unused on non-MQ4 targets.
    pub rot: GpuTensor,
    /// int8 activations for the Opus (W8A8) lm_head path, [max_n × hidden_k].
    /// Preallocated for the same reason as `rot`: the verify lm_head runs
    /// inside a captured graph, so `weight_gemm`'s per-call `alloc_tensor` for
    /// xq/xs cannot be used here. Unused on non-Opus targets.
    pub act_q: GpuTensor,
    /// Per-group activation scales for the Opus lm_head path, [max_n × ng] F32
    /// where ng = hidden_k / 256.
    pub act_s: GpuTensor,
    /// Argmax output for greedy path, [max_n] f32 (treated as i32 host-side).
    pub argmax: GpuTensor,
    /// Persistent per-layer batch scratch for `qwen35::forward_prefill_batch`.
    /// Sized to `max_n`, so `verify_dflash_block` processes each block in a
    /// single chunk without the ~25 hipMalloc/hipFree pairs the in-function
    /// allocation would incur. Present whenever the caller passes a config
    /// to `VerifyScratch::with_prefill`. Absent (None) for the legacy
    /// constructor — `forward_prefill_batch` then falls back to allocating
    /// its own scratch.
    pub prefill_batch: Option<qwen35::PrefillBatchScratch>,
}

impl VerifyScratch {
    pub fn new(
        gpu: &mut Gpu,
        max_n: usize,
        dim: usize,
        vocab: usize,
        hidden_k: usize,
    ) -> HipResult<Self> {
        Ok(Self {
            max_n,
            dim,
            vocab,
            hidden_k,
            final_hidden: gpu.alloc_tensor(&[max_n * dim], hipfire_rdna::DType::F32)?,
            logits: gpu.alloc_tensor(&[max_n * vocab], hipfire_rdna::DType::F32)?,
            rot: gpu.alloc_tensor(&[max_n * hidden_k], hipfire_rdna::DType::F32)?,
            act_q: gpu.alloc_tensor(&[max_n * hidden_k], hipfire_rdna::DType::Raw)?,
            act_s: gpu
                .alloc_tensor(&[max_n * (hidden_k / 256).max(1)], hipfire_rdna::DType::F32)?,
            argmax: gpu.alloc_tensor(&[max_n], hipfire_rdna::DType::F32)?,
            prefill_batch: None,
        })
    }

    /// Like `new`, but also allocates a persistent `PrefillBatchScratch`
    /// sized to `max_n`. Use this for DFlash verify where the same block
    /// scratch is reused every cycle — drops ~25 tensor alloc/free pairs
    /// per cycle (measured ~3-5 ms/cycle on 27B Qwen3.5 where the per-call
    /// allocation dominated verify wall-time).
    pub fn with_prefill(
        gpu: &mut Gpu,
        max_n: usize,
        dim: usize,
        vocab: usize,
        hidden_k: usize,
        config: &qwen35::Qwen35Config,
    ) -> HipResult<Self> {
        let mut s = Self::new(gpu, max_n, dim, vocab, hidden_k)?;
        let mut pbs = qwen35::PrefillBatchScratch::new(gpu, config, max_n)?;
        if dflash_checkpoint_rollback_from_env() {
            // Snapshots follow the DeltaNet state precision, and for FP16 that
            // means NOT ALLOCATING THEM AT ALL.
            //
            // Only the FP32 kernels take a checkpoint (`ckpt_tape`) pointer —
            // `gated_delta_net_f16{,_routed_batch_seq,_tree}.hip` have no such
            // parameter, so under FP16 nothing ever writes these slots. The
            // restore already refuses to read them (it gates on
            // `dn_snapshots_written`, which only the FP32 arm sets), so the
            // buffers were correct-but-dead: ~768 MB of F32 on Qwen3.8-27B
            // (48 DeltaNet layers x 16 slots x 1 MB) allocated and never
            // touched. Allocating half as much f16 would not help — the f16
            // kernels cannot fill it either.
            //
            // Say so rather than silently skipping: `deltanet_state_precision`
            // defaults to fp16 as of 2026-08-27, so anyone opting into
            // checkpoint rollback on the default now gets a flag that does
            // nothing, and the reason has to be findable.
            match qwen35::default_state_quant(config) {
                qwen35::StateQuant::FP32 => {
                    // Up front, not on demand: the verify forward can run inside
                    // a captured graph and hipMalloc is not permitted under
                    // stream capture.
                    pbs.alloc_dn_checkpoints(gpu, config)?;
                }
                other => {
                    eprintln!(
                        "DFlash checkpoint rollback: DISABLED — it needs FP32 DeltaNet state \
                         and this session resolved {other:?}. Set deltanet_state_precision=fp32 \
                         (or HIPFIRE_DN_STATE_FP16=0) to use it. Skipping the snapshot \
                         allocation the FP16 kernels cannot fill."
                    );
                }
            }
        }
        s.prefill_batch = Some(pbs);
        Ok(s)
    }

    pub fn free_gpu(self, gpu: &mut Gpu) {
        let _ = gpu.free_tensor(self.final_hidden);
        let _ = gpu.free_tensor(self.logits);
        let _ = gpu.free_tensor(self.rot);
        let _ = gpu.free_tensor(self.act_q);
        let _ = gpu.free_tensor(self.act_s);
        let _ = gpu.free_tensor(self.argmax);
        if let Some(pbs) = self.prefill_batch {
            pbs.free_gpu(gpu);
        }
    }
}

pub struct HiddenStateRingBuffer {
    pub layer_bufs: Vec<GpuTensor>,
    pub extract_layers: Vec<usize>,
    pub max_positions: usize,
    pub hidden_dim: usize,
    pub head: usize,
    pub written: usize,
    /// Per-extract-layer staging buffer, shape `[max_batch × hidden_dim]`.
    /// Captured kernels (verify forward) write here with FIXED offsets so
    /// their captured pointers don't bake in a per-cycle `head`. After the
    /// graph returns, `commit_staging_to_ring` scatters staging → `layer_bufs`
    /// at the current head (outside the captured region, head-aware).
    pub staging_bufs: Vec<GpuTensor>,
    /// Max rows a single staging write can hold — sized to the maximum batch
    /// the caller ever passes to `write_rows_to_staging`. For DFlash verify
    /// this is `budget + 1`.
    pub max_batch: usize,
}

impl HiddenStateRingBuffer {
    /// Rows one forward chunk may stage (`staging_bufs` are `[rows x hidden_dim]`).
    pub fn staging_rows(&self) -> usize {
        self.staging_bufs
            .first()
            .map_or(usize::MAX, |t| t.numel() / self.hidden_dim.max(1))
    }

    /// Allocate GPU ring buffer for `num_extract` target layers.
    ///
    /// `max_batch` sizes the staging buffers used by the graph-capture path.
    /// Typical value for DFlash verify is `budget + 1`.
    pub fn new(
        gpu: &mut Gpu,
        num_target_layers: usize,
        num_extract: usize,
        hidden_dim: usize,
        max_positions: usize,
        max_batch: usize,
    ) -> HipResult<Self> {
        let extract_layers = dflash_extract_layer_ids(num_target_layers, num_extract);
        Self::new_for_layers(
            gpu,
            num_target_layers,
            extract_layers,
            hidden_dim,
            max_positions,
            max_batch,
        )
    }

    /// Allocate a hidden-state ring for explicitly selected logical layers.
    /// DFlash uses [`Self::new`]'s evenly spaced policy; calibration parity
    /// uses this constructor to observe every layer without coupling the probe
    /// to the DFlash extraction policy.
    pub fn new_for_layers(
        gpu: &mut Gpu,
        num_target_layers: usize,
        extract_layers: Vec<usize>,
        hidden_dim: usize,
        max_positions: usize,
        max_batch: usize,
    ) -> HipResult<Self> {
        validate_hidden_extract_layers(
            num_target_layers,
            &extract_layers,
            hidden_dim,
            max_positions,
            max_batch,
        )
        .map_err(|error| hip_bridge::HipError::new(0, &error))?;
        let mut layer_bufs = Vec::with_capacity(extract_layers.len());
        let mut staging_bufs = Vec::with_capacity(extract_layers.len());
        let ring_elements = max_positions * hidden_dim;
        let staging_elements = max_batch * hidden_dim;
        for _ in 0..extract_layers.len() {
            let layer = match gpu.alloc_tensor(&[ring_elements], hipfire_rdna::DType::F32) {
                Ok(tensor) => tensor,
                Err(error) => {
                    for tensor in layer_bufs {
                        let _ = gpu.free_tensor(tensor);
                    }
                    for tensor in staging_bufs {
                        let _ = gpu.free_tensor(tensor);
                    }
                    return Err(error);
                }
            };
            layer_bufs.push(layer);
            let staging = match gpu.alloc_tensor(&[staging_elements], hipfire_rdna::DType::F32) {
                Ok(tensor) => tensor,
                Err(error) => {
                    for tensor in layer_bufs {
                        let _ = gpu.free_tensor(tensor);
                    }
                    for tensor in staging_bufs {
                        let _ = gpu.free_tensor(tensor);
                    }
                    return Err(error);
                }
            };
            staging_bufs.push(staging);
        }
        Ok(Self {
            layer_bufs,
            extract_layers,
            max_positions,
            hidden_dim,
            head: 0,
            written: 0,
            staging_bufs,
            max_batch,
        })
    }

    /// Return all ring + staging buffers to the pool. Consumes self; call from
    /// the model-unload teardown (`GpuTensor`/`DeviceBuffer` have no `Drop`, so
    /// these leak until `drain_pool` otherwise).
    pub fn free_gpu(self, gpu: &mut Gpu) {
        for t in self.layer_bufs {
            let _ = gpu.free_tensor(t);
        }
        for t in self.staging_bufs {
            let _ = gpu.free_tensor(t);
        }
    }

    /// If `target_layer_idx` matches one of the extraction layers, return the
    /// index into `layer_bufs`/`extract_layers` for that layer. Otherwise None.
    #[inline]
    pub fn extract_slot(&self, target_layer_idx: usize) -> Option<usize> {
        self.extract_layers
            .iter()
            .position(|&l| l == target_layer_idx)
    }

    /// Copy `x` (shape `[hidden_dim]`) into the ring buffer slot for the given
    /// extraction layer at the CURRENT head position. Call once per extracted
    /// layer per forward pass, then `advance_head()` at the end of the forward
    /// to move to the next slot.
    pub fn write_at_head(&self, gpu: &mut Gpu, extract_idx: usize, x: &GpuTensor) -> HipResult<()> {
        let offset = self.head * self.hidden_dim * 4;
        gpu.hip.memcpy_dtod_at(
            &self.layer_bufs[extract_idx].buf,
            offset,
            &x.buf,
            0,
            self.hidden_dim * 4,
        )
    }

    /// Advance the write head. Call once per forward pass, AFTER all layer
    /// extractions for this position have been written.
    #[inline]
    pub fn advance_head(&mut self) {
        self.head = (self.head + 1) % self.max_positions;
        self.written += 1;
    }

    /// Advance the write head by `n`. Used by the batched prefill path after
    /// writing N rows per extract layer in a single dispatch.
    #[inline]
    pub fn advance_head_by(&mut self, n: usize) {
        self.head = (self.head + n) % self.max_positions;
        self.written += n;
    }

    /// Copy `n` contiguous rows from `src` (shape `[n × hidden_dim]` row-major)
    /// into the ring buffer slot for the given extraction layer, starting at
    /// the CURRENT head position. Handles the ring-buffer wrap: if head + n
    /// exceeds max_positions, the write splits into a head→end + 0→tail pair.
    /// Call this once per extracted layer per batched forward, then advance
    /// the head by `n` via `advance_head_by(n)` at the end.
    pub fn write_rows_at_head(
        &self,
        gpu: &mut Gpu,
        extract_idx: usize,
        src: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        let row_bytes = self.hidden_dim * 4;
        let head = self.head;
        let max_pos = self.max_positions;
        if head + n <= max_pos {
            gpu.hip.memcpy_dtod_at(
                &self.layer_bufs[extract_idx].buf,
                head * row_bytes,
                &src.buf,
                0,
                n * row_bytes,
            )?;
        } else {
            let first = max_pos - head;
            gpu.hip.memcpy_dtod_at(
                &self.layer_bufs[extract_idx].buf,
                head * row_bytes,
                &src.buf,
                0,
                first * row_bytes,
            )?;
            gpu.hip.memcpy_dtod_at(
                &self.layer_bufs[extract_idx].buf,
                0,
                &src.buf,
                first * row_bytes,
                (n - first) * row_bytes,
            )?;
        }
        Ok(())
    }

    /// Write `n` contiguous rows from `src` into the staging buffer for the
    /// given extraction layer at FIXED offset 0. Safe to call inside a
    /// hipGraph stream capture: the captured memcpy node bakes in the
    /// staging pointer (which is stable across cycles), not a per-cycle head.
    ///
    /// Callers must call `commit_staging_to_ring(n)` after the forward
    /// returns (outside the captured region) to scatter staging → `layer_bufs`
    /// at the current head, then advance the head.
    pub fn write_rows_to_staging(
        &self,
        gpu: &mut Gpu,
        extract_idx: usize,
        src: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        debug_assert!(
            n <= self.max_batch,
            "write_rows_to_staging: n {} > max_batch {}",
            n,
            self.max_batch
        );
        let row_bytes = self.hidden_dim * 4;
        let bytes = n * row_bytes;
        if let Some(stream) = gpu.active_stream.as_ref() {
            gpu.hip.memcpy_dtod_async_at(
                &self.staging_bufs[extract_idx].buf,
                0,
                &src.buf,
                0,
                bytes,
                stream,
            )
        } else {
            gpu.hip
                .memcpy_dtod_at(&self.staging_bufs[extract_idx].buf, 0, &src.buf, 0, bytes)
        }
    }

    /// Scatter staging buffers into `layer_bufs` at the current head, handling
    /// ring wrap, then advance the head by `n`. Must be called AFTER the
    /// forward (outside any captured region) — uses the current `head` to
    /// compute destination offsets, which would be baked wrong in a replayed
    /// graph.
    ///
    /// When `gpu.active_stream` is Some, we first sync the stream (so the
    /// captured forward's staging writes are complete) then use sync D2D
    /// for the scatter. This matches the existing sync-memcpy semantics the
    /// rest of the engine relies on for ordering with null-stream consumers
    /// (e.g. the draft forward's D2H of hidden rows after this commit).
    pub fn commit_staging_to_ring(&mut self, gpu: &mut Gpu, n: usize) -> HipResult<()> {
        let row_bytes = self.hidden_dim * 4;
        let head = self.head;
        let max_pos = self.max_positions;

        // If running under an explicit stream (graph capture path), wait
        // for the captured writes to complete before the scatter so we
        // don't read uninitialized staging.
        if let Some(stream) = gpu.active_stream.as_ref() {
            gpu.hip.stream_synchronize(stream)?;
        }

        for ei in 0..self.layer_bufs.len() {
            if head + n <= max_pos {
                gpu.hip.memcpy_dtod_at(
                    &self.layer_bufs[ei].buf,
                    head * row_bytes,
                    &self.staging_bufs[ei].buf,
                    0,
                    n * row_bytes,
                )?;
            } else {
                let first = max_pos - head;
                gpu.hip.memcpy_dtod_at(
                    &self.layer_bufs[ei].buf,
                    head * row_bytes,
                    &self.staging_bufs[ei].buf,
                    0,
                    first * row_bytes,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &self.layer_bufs[ei].buf,
                    0,
                    &self.staging_bufs[ei].buf,
                    first * row_bytes,
                    (n - first) * row_bytes,
                )?;
            }
        }
        self.head = (head + n) % max_pos;
        self.written += n;
        Ok(())
    }

    /// Reset to empty (head=0, written=0). GPU buffers are not zeroed; stale
    /// data is simply unreadable because `written < max_positions`.
    pub fn reset(&mut self) {
        self.head = 0;
        self.written = 0;
    }
}

fn validate_hidden_extract_layers(
    num_target_layers: usize,
    extract_layers: &[usize],
    hidden_dim: usize,
    max_positions: usize,
    max_batch: usize,
) -> Result<(), String> {
    if num_target_layers == 0 || hidden_dim == 0 || max_positions == 0 || max_batch == 0 {
        return Err(
            "hidden-state ring layer count, width, positions, and batch must be nonzero".into(),
        );
    }
    if max_batch > max_positions {
        return Err(format!(
            "hidden-state ring max_batch {max_batch} exceeds max_positions {max_positions}"
        ));
    }
    if max_positions.checked_mul(hidden_dim).is_none()
        || max_batch.checked_mul(hidden_dim).is_none()
    {
        return Err("hidden-state ring allocation shape overflows usize".into());
    }
    let mut prior = None;
    for &layer in extract_layers {
        if layer >= num_target_layers {
            return Err(format!(
                "hidden-state extraction layer {layer} is outside 0..{num_target_layers}"
            ));
        }
        if prior.is_some_and(|previous| layer <= previous) {
            return Err("hidden-state extraction layers must be unique and increasing".into());
        }
        prior = Some(layer);
    }
    Ok(())
}

#[inline]
fn argmax_u32_with_margin(logits: &[f32]) -> (u32, f32, f32, f32) {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut second_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            second_v = best_v;
            best_v = v;
            best = i;
        } else if v > second_v {
            second_v = v;
        }
    }
    let margin = if best_v.is_finite() && second_v.is_finite() {
        best_v - second_v
    } else {
        f32::NAN
    };
    (best as u32, best_v, second_v, margin)
}

/// Draw a categorical sample from `probs` given uniform u ∈ [0, 1).
#[inline]
fn sample_categorical(probs: &[f32], u: f32) -> u32 {
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Rolling bigram n-gram cache. Keyed by the last two committed tokens
/// `(a, b)`; value is a small map from possible next-token to count.
///
/// Populated incrementally from the committed output stream. Used as a
/// "free" second opinion on top of the DFlash draft: if the cache has
/// seen a (a, b) → c transition with high enough count, and the DFlash
/// draft proposed something else at that position, the n-gram's `c`
/// often turns out to match the target's argmax.
///
/// Scales: the cache size is bounded by the number of distinct bigrams
/// in the committed output — typically a few hundred per session, so
/// no eviction policy needed.
pub struct NgramCache {
    /// `(a, b) → { next: count, ... }` with the next-token histogram.
    pub bigram: std::collections::HashMap<(u32, u32), std::collections::HashMap<u32, u32>>,
    /// Minimum count before we trust the prediction. Smaller = more
    /// aggressive (more overrides), larger = more conservative. 3 is a
    /// reasonable default on hot-loop code / repetitive text.
    pub min_count: u32,
}

impl NgramCache {
    pub fn new(min_count: u32) -> Self {
        Self {
            bigram: std::collections::HashMap::new(),
            min_count,
        }
    }

    /// Record the triple `(a, b) → c` in the cache.
    #[inline]
    pub fn observe(&mut self, a: u32, b: u32, c: u32) {
        *self.bigram.entry((a, b)).or_default().entry(c).or_insert(0) += 1;
    }

    /// Predict `c` from last-two `(a, b)` if the max-count next-token
    /// reaches `min_count`. Returns (token, count).
    #[inline]
    pub fn predict(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let map = self.bigram.get(&(a, b))?;
        let (&tok, &cnt) = map.iter().max_by_key(|(_, &c)| c)?;
        if cnt >= self.min_count {
            Some((tok, cnt))
        } else {
            None
        }
    }

    /// Record every consecutive triple in a slice of committed tokens.
    /// Caller supplies the full token stream; this walks it in-place.
    pub fn observe_many(&mut self, tokens: &[u32]) {
        if tokens.len() >= 3 {
            for w in tokens.windows(3) {
                self.observe(w[0], w[1], w[2]);
            }
        }
    }
}

/// Prompt Lookup Decoding (Saxena 2023): training-free deterministic draft
/// built from context suffix self-match. If the last N tokens of context
/// appeared earlier in context, the tokens that followed that earlier
/// occurrence are a high-quality continuation guess.
///
/// Used as the draft source in Goose bypass mode (Jin et al. 2026,
/// arXiv:2604.02047 §4.3): PLD-matched tokens have 2–18× higher acceptance
/// than bigram (TR) tokens (median 6× across 5 models × 5 benchmarks).
/// When PLD confidence is high, the spine — a deep linear chain of
/// PLD-matched tokens — is verified in one target forward pass without
/// tree construction. That's exactly what we need on Qwen3.5 hybrid
/// (24 DeltaNet + 8 FullAttention): linear verify sidesteps the
/// state-forking problem that tree verify imposes on recurrent LA layers.
pub struct PldMatcher {
    /// n-gram suffix lengths to try, longest first. Paper uses {5,4,3}.
    /// Longer matches are more selective; if the longest fails we fall
    /// back to shorter. Order matters: we return the first (longest) hit.
    pub ngram_lens: Vec<usize>,
    /// Hard cap on spine length. Paper uses 8 — sufficient for typical
    /// block sizes and avoids running off the end of a match into drift.
    pub max_extract: usize,
    /// Minimum extracted length to count as a usable spine. Very short
    /// spines aren't worth the PLD path (bigram covers 1-token lookahead
    /// at lower risk); require at least this many continuation tokens.
    pub min_extract: usize,
}

impl Default for PldMatcher {
    fn default() -> Self {
        Self {
            ngram_lens: vec![5, 4, 3],
            max_extract: 8,
            min_extract: 3,
        }
    }
}

/// Result of a successful PLD lookup.
#[derive(Debug, Clone)]
pub struct PldMatch {
    /// The extracted spine (continuation tokens after the matched suffix).
    pub tokens: Vec<u32>,
    /// The suffix length that produced this match (the longest that hit).
    pub n: usize,
    /// Number of tried n-gram lengths that agreed on `tokens[0]`. Paper
    /// §4.3 uses this as part of the bypass-mode confidence signal;
    /// higher consensus = more reliable spine. Ranges 1..=ngram_lens.len().
    pub consensus: usize,
}

impl PldMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Find a spine continuation for `context`. Returns `None` if no tried
    /// n-gram length produces a match of length ≥ `self.min_extract`.
    ///
    /// For each n in `self.ngram_lens`: take the last-n tokens as the
    /// suffix, search for its last occurrence earlier in context, and
    /// extract the `max_extract` tokens that followed it (stopping before
    /// the suffix itself so we don't include tokens that would be about
    /// to be re-predicted). Returns the longest-n match with a usable
    /// spine; consensus counts how many alternate n's produced the same
    /// first continuation token.
    pub fn lookup(&self, context: &[u32]) -> Option<PldMatch> {
        if self.ngram_lens.is_empty() {
            return None;
        }
        // Per-n continuation, collected to compute consensus across lengths.
        let mut firsts: Vec<u32> = Vec::with_capacity(self.ngram_lens.len());
        let mut best: Option<(usize, Vec<u32>)> = None; // (n, spine)
        for &n in &self.ngram_lens {
            if context.len() <= n {
                continue;
            }
            let suffix_start = context.len() - n;
            let suffix = &context[suffix_start..];
            let haystack = &context[..suffix_start];
            if haystack.len() < n {
                continue;
            }
            // Last occurrence (freshest) of `suffix` in `haystack`.
            let mut found: Option<usize> = None;
            for i in (0..=haystack.len() - n).rev() {
                if &haystack[i..i + n] == suffix {
                    found = Some(i);
                    break;
                }
            }
            let start = match found {
                Some(s) => s,
                None => continue,
            };
            let cont_start = start + n;
            let cont_end = (cont_start + self.max_extract).min(suffix_start);
            if cont_end <= cont_start {
                continue;
            }
            let spine: Vec<u32> = context[cont_start..cont_end].to_vec();
            if spine.len() < self.min_extract {
                continue;
            }
            firsts.push(spine[0]);
            if best.is_none() {
                best = Some((n, spine));
            }
        }

        let (n, tokens) = best?;
        let consensus = firsts.iter().filter(|&&t| t == tokens[0]).count();
        Some(PldMatch {
            tokens,
            n,
            consensus,
        })
    }
}

/// Small, fast RNG for per-cycle sampling u ∈ [0, 1). Xorshift64*; deterministic
/// given the seed, cheap enough to inline into the B-rejection loop.
#[inline]
fn xorshift_next_unit(state: &mut u64) -> f32 {
    let mut s = *state;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *state = s;
    // Top 24 bits for a reasonable float mantissa; divide by 2^24.
    ((s >> 40) as f32) * (1.0 / 16_777_216.0)
}

/// One speculative decode step (greedy, Leviathan verify-and-accept).
/// Operates on separate `target` and `draft` `ModelSlot` handles so the
/// caller can keep them owned in top-level variables.
///
/// Preconditions:
/// - Both `target.scratch.logits` and `draft.scratch.logits` contain the
///   logits for position `pos` (from the previous commit or prompt prefill).
/// - `target_snap` / `draft_snap` are preallocated via `DeltaNetSnapshot::new_for`.
/// - `k >= 1` is the speculation count.
///
/// Postconditions:
/// - Both slots' state advances to `pos + committed.len()`, and their
///   `scratch.logits` contain logits at the new position.
/// - Returns a `SpecStepResult` describing how many draft tokens were
///   accepted, the bonus token, and the full committed sequence.
///
/// Naive sequential verification: runs the target on each drafted token one
/// at a time. Phase 5 replaces the inner loop with a single batched prefill.
pub fn spec_step_greedy(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft: &mut ModelSlot,
    pos: usize,
    k: usize,
    target_snap: &mut DeltaNetSnapshot,
    draft_snap: &mut DeltaNetSnapshot,
) -> HipResult<SpecStepResult> {
    assert!(k >= 1, "speculation count k must be ≥ 1");

    // Snapshot both models' recurrent state at position `pos` so we can
    // rewind after verification and commit the final accepted prefix.
    target_snap.save_from(&target.dn_state, gpu)?;
    draft_snap.save_from(&draft.dn_state, gpu)?;

    // Target's current logits (at position `pos`) are used to verify
    // drafted[0]. Capture before anything trashes them.
    let target_logits_at_pos: Vec<f32> = gpu.download_f32(&target.scratch.logits)?;

    // Draft k tokens. drafted[0] samples from draft's current logits (which
    // are also for position `pos`). drafted[i] samples from the logits
    // produced by draft.forward(drafted[i-1], pos+i-1).
    let mut drafted: Vec<u32> = Vec::with_capacity(k);
    {
        let first_logits = gpu.download_f32(&draft.scratch.logits)?;
        drafted.push(argmax_u32(&first_logits));
    }
    for i in 0..k {
        draft.forward(gpu, drafted[i], pos + i)?;
        if i + 1 < k {
            let logits = gpu.download_f32(&draft.scratch.logits)?;
            drafted.push(argmax_u32(&logits));
        }
    }

    // Verification: run the target on each drafted token, collect logits.
    // target_mid_logits[i] = target's prediction at position pos+i+1.
    let mut target_mid_logits: Vec<Vec<f32>> = Vec::with_capacity(k);
    for i in 0..k {
        target.forward(gpu, drafted[i], pos + i)?;
        target_mid_logits.push(gpu.download_f32(&target.scratch.logits)?);
    }
    // Acceptance:
    //   drafted[0] verified by target_logits_at_pos  (logits at pos)
    //   drafted[i] (i >= 1) verified by target_mid_logits[i-1] (logits at pos+i)
    let mut accepted: usize = 0;
    if !target_logits_at_pos.is_empty() && argmax_u32(&target_logits_at_pos) == drafted[0] {
        accepted = 1;
        for i in 1..k {
            if argmax_u32(&target_mid_logits[i - 1]) == drafted[i] {
                accepted += 1;
            } else {
                break;
            }
        }
    }

    // Bonus token = target's prediction at position pos+accepted.
    let bonus_logits: &[f32] = if accepted == 0 {
        &target_logits_at_pos
    } else {
        &target_mid_logits[accepted - 1]
    };
    let bonus_token = argmax_u32(bonus_logits);

    // Commit = accepted draft prefix + bonus.
    let mut committed: Vec<u32> = Vec::with_capacity(accepted + 1);
    committed.extend_from_slice(&drafted[..accepted]);
    committed.push(bonus_token);

    // Restore both models' state and replay the committed sequence so both
    // slots end at `pos + committed.len()` with correct logits.
    target_snap.restore_to(&mut target.dn_state, gpu)?;
    draft_snap.restore_to(&mut draft.dn_state, gpu)?;
    for (i, &tok) in committed.iter().enumerate() {
        target.forward(gpu, tok, pos + i)?;
        draft.forward(gpu, tok, pos + i)?;
    }

    Ok(SpecStepResult {
        accepted,
        bonus_token,
        drafted,
        committed,
        rollback_replay: SpecRollbackReplayKind::FullPrefill,
        verify_graph_mode: SpecVerifyGraphMode::NotApplicable,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// DFlash-specific target-side verify
// ═══════════════════════════════════════════════════════════════════════════

/// Output of a DFlash target verify step.
pub struct DflashVerifyOutput {
    /// Target argmax token at each of the B positions. argmax_per_pos[i]
    /// is what the target would greedy-decode at absolute position
    /// `start_pos + i` given the preceding context plus `draft_tokens[0..i]`.
    pub argmax_per_pos: Vec<u32>,
    /// Full logits downloaded for every position, concatenated row-major
    /// as `[B * vocab_size]`. Only populated when `want_full_logits=true`
    /// (i.e. temperature sampling). Empty otherwise — greedy decode
    /// uses GPU argmax and ships just B × 4 bytes to the host.
    pub logits_per_pos: Vec<f32>,
    /// Verify graph path used by this target verifier invocation.
    pub verify_graph_mode: SpecVerifyGraphMode,
}

/// `HIPFIRE_DFLASH_ROLLBACK_GDN_TAPE=1` — opt back into replaying a rejected
/// block from the recorded GDN tape instead of re-running the committed prefix
/// through `forward_prefill_batch` (`SpecRollbackReplayKind::FullPrefill`).
///
/// DEFAULT-OFF since 2026-08-26, and the reason is correctness before speed —
/// the same trade already recorded for the serial-vs-batched replay above.
/// Measured on Qwen3.5-35B-A3B--oq4.25++ with its DFlash drafter, greedy, 24
/// tokens, against plain AR decode of the same target:
///
/// ```text
///     gdn-tape replay  (this on)  -> `...561, 12386, 19825...`   DIVERGES
///     full-prefill     (this off) -> `...561, 30315, 557...`     BYTE-IDENTICAL to AR
/// ```
///
/// The tape replay restores the WRONG DeltaNet state. That state is recurrent
/// and lives OUTSIDE the KV cache, which is why the divergence is invariant to
/// `--kv-mode` (kvarn4/kvarn8/f32 all identical) and to the verify block size
/// (B=2/4/8/16 all identical) — rolling it back after a partial accept is the
/// one thing plain AR decode never does, so nothing else exercises it.
///
/// Spec decode's whole guarantee is that it cannot change the output, so a
/// rollback that diverges from AR is not a performance knob — it is incorrect.
/// Cost of the correct path here: 18.62 -> 15.27 tok/s. Turn this back on only
/// to work ON the tape bug, not to buy that back.
///
/// NOTE `HIPFIRE_COMPACT_GDN_TAPE=0` is NOT a substitute: it gates only the
/// COMPACT tape writer, so on a bf16 target the non-compact tape stays live and
/// the broken path is still taken. This knob covers both.
/// Checkpoint rollback — rewind DeltaNet by RESTORING the per-token state the
/// verify forward already produced, instead of re-forwarding the committed
/// prefix through the whole model. DEFAULT ON; `HIPFIRE_DFLASH_CHECKPOINT_ROLLBACK=0`
/// turns it off (debug A/B only).
///
/// Exact by construction (the restored bytes are the ones verify wrote), so
/// unlike the GDN-tape path it has no parity question. Engages only under FP32
/// DeltaNet state on the serial FP32 GDN arm, and only after that arm marked
/// this block size written (`dn_snapshots_written`); everything else falls back
/// to full-prefill replay. State is rebuilt from a per-token DELTA TAPE (the
/// rank-1 factors of each update, ~38 MB on Qwen3.8-27B) replayed from the
/// pre-verify snapshot; it replaced whole per-token states (~768 MB, 1.15 GB of
/// writes per cycle), +8.2% decode on the 27B (46.07 -> 49.83 tok/s, 9 tasks,
/// token streams identical).
///
/// Measured 2026-12-01 on gfx1151 (Strix Halo), greedy, 256 tokens, through
/// `hipfire-daemon`:
///
/// ```text
///                                       replay          checkpoint
///     Qwen3.8-27B + DFlash2, B=8        29.0 / 23.6     42.6 / 37.6 tok/s
///     Qwen3.5-35B-A3B + DFlash, 5 req   20.2-22.9       45.2-51.1 tok/s
///       (default / session_id A, B, A / default), tau 2.3-3.1 both arms
/// ```
///
/// `dflash_spec_demo` on the 27B, B=8: 21.4 -> 40.4 tok/s, token stream
/// byte-identical to the replay path (256/256).
///
/// History: on 2026-08-26 this collapsed acceptance through the daemon
/// (tau 1.595 -> 0.056 on the 35B) and no longer reproduces (table above).
/// Two defects that could cause it are closed, though neither was isolated as
/// THE cause: serving's routed GDN path never wrote the slots (the
/// `dn_snapshots_written == b` gate refuses those), and the restore strode
/// slots by the pooled `buf.size()` instead of the tensor's byte size, which
/// mis-addresses every slot past 0 whenever a state buffer sits in a larger
/// bucket.
fn dflash_checkpoint_rollback_from_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("HIPFIRE_DFLASH_CHECKPOINT_ROLLBACK")
                .ok()
                .as_deref(),
            Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
        )
    })
}

fn dflash_rollback_gdn_tape_from_env() -> bool {
    matches!(
        std::env::var("HIPFIRE_DFLASH_ROLLBACK_GDN_TAPE")
            .ok()
            .as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

fn dflash_use_gdn_tape_replay(
    caller_supplied_tape: bool,
    verify_populates_tape: bool,
    tape_replay_opt_in: bool,
) -> bool {
    caller_supplied_tape && verify_populates_tape && tape_replay_opt_in
}

/// Run the target on `draft_tokens` (length B) positions starting at
/// `start_pos`. Advances `target.kv_cache` and `target.dn_state` by B
/// positions. Writes B hidden-state rows into `hidden_rb` (ring head
/// advances B times). Returns downloaded logits + argmax per position.
///
/// Fast path (0.1.7 batched verify): one `forward_prefill_batch` call
/// over all B tokens with hidden extraction + per-token post-output-norm
/// hidden capture. Then B sequential `weight_gemv`s against the target's
/// lm_head to get per-position logits. The batched layer-level kernels
/// amortize launch overhead across all B tokens; the lm_head still loops
/// because a batched Q8/MQ4 lm_head GEMM isn't wired yet (task #13).
///
/// Fallback: when the batched path is ineligible (non-MQ weights,
/// non-Q8/asym KV cache, N < MIN_BATCH), `forward_prefill_batch` routes
/// to the per-token loop using `forward_scratch_with_hidden`, so hidden
/// extraction still works.
pub fn verify_dflash_block(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_tokens: &[u32],
    start_pos: usize,
    hidden_rb: Option<&mut HiddenStateRingBuffer>,
    gdn_tape: Option<&mut GdnTape>,
    want_full_logits: bool,
    verify_scratch: &VerifyScratch,
) -> HipResult<DflashVerifyOutput> {
    verify_dflash_block_with_graph_policy(
        gpu,
        target,
        draft_tokens,
        start_pos,
        hidden_rb,
        gdn_tape,
        want_full_logits,
        VerifyGraphPolicy::Default,
        verify_scratch,
    )
}

fn verify_dflash_block_with_graph_policy(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_tokens: &[u32],
    start_pos: usize,
    hidden_rb: Option<&mut HiddenStateRingBuffer>,
    gdn_tape: Option<&mut GdnTape>,
    want_full_logits: bool,
    graph_policy: VerifyGraphPolicy,
    verify_scratch: &VerifyScratch,
) -> HipResult<DflashVerifyOutput> {
    verify_dflash_block_inner(
        gpu,
        target,
        draft_tokens,
        start_pos,
        hidden_rb,
        gdn_tape,
        want_full_logits,
        None,
        graph_policy,
        verify_scratch,
    )
}

/// Tree-verify variant of `verify_dflash_block`. Pass the linearized
/// `(positions, attn_bias)` built from a `DdTree` and this runs the whole
/// tree through a single batched forward — per-position argmax at slot i
/// corresponds to target's prediction after tree node i (slot 0 = after
/// seed / tree root).
///
/// Note: `gdn_tape` captured from a tree verify records innovations in
/// linearization order, NOT commit order. Callers that need to advance
/// GDN state to a specific committed path should either (a) re-verify
/// the committed linear prefix with `verify_dflash_block` (no tree) and
/// capture tape on that, matching `spec_step_ddtree`'s pattern, or (b)
/// implement a slot-reordering replay (not currently available).
pub fn verify_dflash_block_tree(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_tokens: &[u32],
    start_pos: usize,
    hidden_rb: &mut HiddenStateRingBuffer,
    gdn_tape: Option<&mut GdnTape>,
    want_full_logits: bool,
    tree_verify: qwen35::TreeVerifyCtx<'_>,
    verify_scratch: &VerifyScratch,
) -> HipResult<DflashVerifyOutput> {
    verify_dflash_block_inner(
        gpu,
        target,
        draft_tokens,
        start_pos,
        Some(hidden_rb),
        gdn_tape,
        want_full_logits,
        Some(tree_verify),
        VerifyGraphPolicy::Default,
        verify_scratch,
    )
}

fn verify_dflash_block_inner(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_tokens: &[u32],
    start_pos: usize,
    mut hidden_rb: Option<&mut HiddenStateRingBuffer>,
    gdn_tape: Option<&mut GdnTape>,
    want_full_logits: bool,
    tree_verify: Option<qwen35::TreeVerifyCtx<'_>>,
    graph_policy: VerifyGraphPolicy,
    verify_scratch: &VerifyScratch,
) -> HipResult<DflashVerifyOutput> {
    // Tape row 0 records `draft_tokens[0]`, which occupies absolute sequence
    // position `start_pos`. Stamping it here means every replay of this tape
    // (including the branch re-capture in Path C, which passes its own
    // `branch_start_pos`) derives Q8 requant seeds from real positions rather
    // than dispatch history (issue #17).
    let mut gdn_tape = gdn_tape;
    if let Some(tape) = gdn_tape.as_deref_mut() {
        tape.set_base_position(start_pos);
    }

    let b = draft_tokens.len();
    let vocab = target.config.vocab_size;
    let dim = target.config.dim;

    assert!(
        b <= verify_scratch.max_n,
        "verify_scratch max_n {} < b {}",
        verify_scratch.max_n,
        b
    );
    assert_eq!(verify_scratch.dim, dim, "verify_scratch dim mismatch");
    assert_eq!(verify_scratch.vocab, vocab, "verify_scratch vocab mismatch");

    // Views into the persistent scratch — no per-cycle allocation. Sized to
    // the actual current `b` (≤ max_n) so downstream kernels see the right
    // shapes. sub_offset returns a non-owning view; do NOT free these.
    let final_hidden = verify_scratch.final_hidden.sub_offset(0, b * dim);
    let tree_verify_present = tree_verify.is_some();
    let moe_lmhead_graph_env = std::env::var("HIPFIRE_DFLASH_MOE_VERIFY_GRAPH_LMHEAD").ok();
    let moe_lmhead_graph_ok =
        dflash_moe_verify_graph_lmhead_eligible(
            target.config.num_experts,
            want_full_logits,
            tree_verify_present,
            moe_lmhead_graph_env.as_deref(),
        ) && dflash_batched_lm_head_supported(target.weights.output.gpu_dtype);

    // Graph-capture path eligibility. The captured forward bakes in:
    //   - N (the batch size) — via kernel grid dims
    //   - kernel selection + layer-type branches (dispatched once at capture)
    //   - weight/bias/buffer pointers (stable across cycles)
    // Per-cycle inputs (tokens, positions, kv_cache contents, dn_state contents,
    // hidden_rb staging dest) are read from device buffers whose *contents*
    // change between replays — the captured graph reads the current bytes.
    //
    // Eligibility is narrow: HFQ4G256 embedding (uploads via pbs.tokens),
    // no tree_verify (its attn_bias+positions are per-cycle), pbs is Some.
    // `gdn_tape` is safe because verify is single-chunk → tape_offset=0 always
    // → captured node's dst offset is correct across cycles.
    //
    // Default-on for dense DFlash correctness. Fresh Path C graph/nograph
    // promotion gates are mixed and return NOT_PROMOTED for speed, but direct
    // verify currently fails strict AR-token parity on the 27B prose smoke.
    // Use HIPFIRE_VERIFY_GRAPH=0 only for graph/nograph diagnostics and
    // promotion-gate rows until direct verify clears the same AR parity gate.
    // Tree-verify was historically excluded (tree_verify.is_none()) because
    // the tree-attention mask varies per cycle. In theory mask +
    // parent_indices live in fixed `ddtree_scratch` buffers that the caller
    // repopulates via uncaptured memcpy_htod before each graph replay, so
    // the graph's kernels would read fresh data every cycle.
    //
    // DIAGNOSTIC ONLY — known broken 2026-04-24 (commit 480e51e +
    // A/B bench ee0bedf-followup). 3-run median on 27B MQ4 asym3 b12-k2:
    //   code     τ 7.08 → 4.51 (-36 %)   tok/s 110 → 80.1 (-27 %)
    //   prose    τ 2.50 → 3.58 (+43 %)   tok/s 45.8 → 60.2 (+31 %, noisy)
    //   instr    τ 2.19 → 1.77 (-19 %)   tok/s 47.6 → 35.6 (-25 %)
    // Coherence-gate-dflash passes (no attractors), so it's a τ bug, not a
    // correctness bug. Suspect: a scalar kernarg or intra-forward memcpy
    // inside captured region bakes in first-cycle state; when tree shape
    // varies, acceptance collapses on code (high-variance trees) but
    // coincidentally holds on prose (more uniform trees). Needs root-cause
    // dive: most likely candidates are GDN tape-offset scalar kernargs or
    // the parent_indices-driven conv1d path. DO NOT ENABLE in production.
    //
    // Gate kept live so the next session can bisect without re-plumbing.
    let tree_graph_enabled =
        std::env::var("HIPFIRE_VERIFY_GRAPH_TREE").ok().as_deref() == Some("1");
    if tree_graph_enabled && tree_verify_present {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "[verify-graph-tree] WARN: HIPFIRE_VERIFY_GRAPH_TREE=1 is DIAGNOSTIC ONLY — known τ regression on code/instruct. Do not use for production benchmarks."
            );
        }
    }
    let tree_ok_for_graph = !tree_verify_present || tree_graph_enabled;
    let verify_graph_env = std::env::var("HIPFIRE_VERIFY_GRAPH").ok();
    let verify_graph_ok = graph_policy == VerifyGraphPolicy::Default
        && dflash_verify_graph_enabled_from_env_value(verify_graph_env.as_deref())
        && tree_ok_for_graph
        && matches!(
            target.weights.embd_format,
            hipfire_runtime::weights::EmbeddingFormat::HFQ4G256
                | hipfire_runtime::weights::EmbeddingFormat::Q8_0
                // BF16/F16/F32 are capture-equivalent to the two above: every
                // arm of the batched embed dispatch
                // (prefill_batch.rs:2529-2560) reads token ids from the SAME
                // `pbs.tokens` device buffer and writes `pbs.x_batch`. The
                // pointer is stable across cycles and only the CONTENTS change,
                // which is exactly what the capture contract above requires.
                // Listing only HFQ4G256/Q8_0 cost this model graph replay on
                // 11/11 verify cycles once its bf16 embedding stopped being
                // expanded to F32.
                //
                // Gated while it is proven: HIPFIRE_VERIFY_GRAPH_WIDE_EMBD=1.
                // Capture bugs here are subtle and this file documents a tau
                // collapse (code 7.08 -> 4.51) from enabling capture too eagerly
                // on the tree path, so this does not go default-on untested.
                //
                // ⚠️ TESTED 2026-08-26 ON Qwen3.5-35B-A3B--oq4.25++ (bf16 embed):
                // THE CAPTURE-EQUIVALENCE ARGUMENT ABOVE IS WRONG IN PRACTICE.
                // With HIPFIRE_VERIFY_GRAPH_WIDE_EMBD=1 the b=1 no-speculate path
                // STOPS being byte-identical to --ar-baseline. That is a
                // controlled case -- with the flag off it matches AR exactly, so
                // the capture is what changes the output. It is also SLOWER
                // there (48.47 -> 44.28 tok/s); normal spec-decode moves
                // 48.39 -> 49.32, not worth an output change.
                //
                // Replay IS engaging: HIPFIRE_VERIFY_GRAPH_TIMING=1 shows 21/24
                // cycles at mode=replay (1 warmup, 1 capture, 1365 blobs) — and
                // it is still slower than direct dispatch.
                //
                // ⚠️ It is NOT a stale capture-time scalar, which an earlier
                // revision of this comment guessed. Bisected with b=1
                // no-speculate as the oracle (AR-exact by construction at every
                // length): first divergence is at token 4, i.e. NOT the first
                // replay, and the streams then RE-CONVERGE for six tokens
                // before flipping again. Isolated near-tie flips with coherent
                // output are tiny NUMERICAL differences, not the garbage a bad
                // KV offset or context length would produce — and batched
                // attention reads positions from a DEVICE buffer with max_seq
                // constant, so neither can go stale anyway.
                //
                // Since replay is also a net LOSS here, this path is a dead end
                // on this model: the ~4.5 ms/token launch gap needs FEWER
                // dispatches, not cheaper ones.
                //
                // So do NOT promote BF16 into this list on the reasoning above.
                // The pointer-stability argument may well be right; something
                // else in the bf16 embed capture is not. Fix that first, and use
                // `--no-speculate` vs `--ar-baseline` byte-equality as the test
                // -- it is the only arm here that is AR-exact by construction.
                | hipfire_runtime::weights::EmbeddingFormat::BF16
                    if !matches!(
                        target.weights.embd_format,
                        hipfire_runtime::weights::EmbeddingFormat::BF16
                    ) || std::env::var("HIPFIRE_VERIFY_GRAPH_WIDE_EMBD").as_deref() == Ok("1"),
        )
        && verify_scratch.prefill_batch.is_some();
    if !verify_graph_ok {
        // Direct (uncaptured) verify forward: every kernel re-dispatched per
        // cycle. The embedding-format clause is the ladder that stops at the
        // HFQ4/Q8 families — an Opus or BF16 embedding silently loses graph
        // replay for the whole session.
        hipfire_rdna::kernel_trace::record_fallback(
            "dflash verify: no captured graph, direct dispatch",
            &format!(
                "embd={:?}, policy={:?}, tree={}, pbs={}, env={:?}",
                target.weights.embd_format,
                graph_policy,
                tree_verify_present,
                verify_scratch.prefill_batch.is_some(),
                verify_graph_env.as_deref(),
            ),
        );
    }

    // Per-cycle timing for verify-graph A/B diagnostic
    // (HIPFIRE_VERIFY_GRAPH_TIMING=1). Two device-sync points bracket the
    // forward + lm_head; the recorded mode tag distinguishes replay vs
    // warmup-direct vs first-capture vs no-graph-eligible.
    let vg_timing = std::env::var("HIPFIRE_VERIFY_GRAPH_TIMING").ok().as_deref() == Some("1");
    let mut vg_mode = SpecVerifyGraphMode::Direct;
    let vg_t0 = if vg_timing {
        gpu.hip.device_synchronize()?;
        Some(std::time::Instant::now())
    } else {
        None
    };
    let mut graph_includes_lmhead_argmax = false;

    let batch_result = if verify_graph_ok {
        let pbs = verify_scratch.prefill_batch.as_ref().unwrap();
        debug_assert!(b <= pbs.max_batch);
        // Pre-capture: pre-upload inputs and ensure a stream exists. memcpy_htod
        // runs on the host/null-stream side and is NOT captured.
        qwen35::upload_prefill_batch_inputs(gpu, pbs, draft_tokens, start_pos)?;
        if gpu.active_stream.is_none() {
            gpu.active_stream = Some(gpu.hip.stream_create()?);
        }
        if gpu.verify_has_graph(b) {
            vg_mode = SpecVerifyGraphMode::Replay;
            graph_includes_lmhead_argmax =
                moe_lmhead_graph_ok && gpu.verify_graph_has_lmhead_argmax(b);
            // Replay path: kernels read pbs.tokens/pbs.positions/dn_state/
            // kv_cache contents that were freshly updated above + upstream.
            gpu.verify_graph_launch(b)?;
            Ok(())
        } else if gpu.verify_needs_warmup(b) {
            vg_mode = SpecVerifyGraphMode::Warmup;
            // Warmup for this b: run direct so kernel JIT and any lazy scratch
            // allocations (e.g., MQ signs/x_rot/x_q8, FP16 shadow) happen
            // outside any captured region. Capturing a JIT + scratch-malloc
            // hits "hipMalloc not permitted under stream capture" the first
            // time any kernel is compiled inline. One warmup per distinct b.
            gpu.verify_mark_warmup_done(b);
            let r = qwen35::forward_prefill_batch_single_chunk_captured_opts(
                gpu,
                &target.weights,
                &target.config,
                draft_tokens,
                start_pos,
                &mut target.kv_cache,
                &mut target.dn_state,
                &target.scratch,
                pbs,
                hidden_rb.as_deref(),
                Some(&final_hidden),
                gdn_tape,
                tree_verify,
                false, // DFlash computes all verify logits from final_hidden below
            );
            if r.is_ok() {
                eprintln!(
                    "[verify-graph] warmup for B={} complete — capture next cycle at this B",
                    b
                );
            }
            r
        } else {
            vg_mode = SpecVerifyGraphMode::Capture;
            // Capture path: first call at this B after warmup.
            let capture_lmhead_argmax = moe_lmhead_graph_ok;
            gpu.begin_verify_graph_capture(b)?;
            let r = qwen35::forward_prefill_batch_single_chunk_captured_opts(
                gpu,
                &target.weights,
                &target.config,
                draft_tokens,
                start_pos,
                &mut target.kv_cache,
                &mut target.dn_state,
                &target.scratch,
                pbs,
                hidden_rb.as_deref(),
                Some(&final_hidden),
                gdn_tape,
                tree_verify,
                false, // DFlash computes all verify logits from final_hidden below
            );
            let r = if r.is_ok() && capture_lmhead_argmax {
                r.and_then(|_| {
                    dflash_enqueue_verify_lm_head_argmax(
                        gpu,
                        &target.weights.output,
                        &final_hidden,
                        verify_scratch,
                        b,
                        vocab,
                    )
                })
            } else {
                r
            };
            if r.is_ok() {
                let blob_count = gpu.capture_blobs.len();
                gpu.end_verify_graph_capture()?;
                if capture_lmhead_argmax {
                    gpu.verify_mark_graph_lmhead_argmax(b);
                    graph_includes_lmhead_argmax = true;
                }
                // Under `hipStreamBeginCapture`, kernels + memcpys on the
                // captured stream are RECORDED, not executed. final_hidden
                // and hidden_rb staging are left stale. Launching the graph
                // once here makes this cycle's forward actually run so lm_head
                // reads fresh data. DN state double-advance (if any future
                // HIP version does execute during capture) is washed out by
                // target_snap.restore_to after verify returns. KV cache
                // double-write writes the same data to the same positions.
                gpu.verify_graph_launch(b)?;
                eprintln!(
                    "[verify-graph] captured for B={} with {} blobs (cache size: {})",
                    b,
                    blob_count,
                    gpu.verify_graph_count(),
                );
            } else {
                // If capture failed, tear down the partial capture so we fall
                // back to the direct path next cycle cleanly.
                let _ = gpu
                    .hip
                    .stream_end_capture(gpu.active_stream.as_ref().unwrap());
                gpu.capture_mode = false;
                gpu.capture_blobs.clear();
            }
            r
        }
    } else {
        qwen35::forward_prefill_batch_with_pbs_opts(
            gpu,
            &target.weights,
            &target.config,
            draft_tokens,
            start_pos,
            &mut target.kv_cache,
            &mut target.dn_state,
            &target.scratch,
            hidden_rb.as_deref_mut(),
            Some(&final_hidden),
            gdn_tape,
            tree_verify,
            verify_scratch.prefill_batch.as_ref(),
            None,  // mask_override: speculative verify path doesn't use the MTP probe hook
            None,  // max_layer: DFlash verify always runs the full stack
            false, // DFlash computes all verify logits from final_hidden below
            false, // force_q8_gdn_per_token: DFlash verify preserves production policy
        )
    };

    // Commit hidden_rb staging to the ring (outside any captured region).
    // The captured forward wrote to staging[0..b*h]; this scatter places
    // those rows at the current head and advances head by b. Under the
    // graph path we manually drive this because the non-graph chunk loop
    // (forward_prefill_batch_with_pbs) that usually calls it was bypassed.
    if verify_graph_ok && batch_result.is_ok() {
        if let Some(hidden_rb) = hidden_rb.as_deref_mut() {
            hidden_rb.commit_staging_to_ring(gpu, b)?;
        }
    }
    // Tree mode at topk>1 REQUIRES this sync. Without it τ degrades badly
    // (e.g. budget=60 topk=8 drops 7.0 → 3.3; 9B asym3 2026-04-14). topk=1
    // is fine without the sync (byte-exact with baseline DFlash either way).
    // Root cause suspected: siblings at the same tree depth produce
    // duplicate entries in `positions[]`, so `kv_cache_write` dispatches
    // multiple batch rows targeting the same cache slot — the async write
    // order lets a subsequent attention kernel read a partially-committed
    // slot. Fix TODO: either serialize within-kernel per-slot, or ensure
    // the "winning" sibling's write happens last. Cost ~3–5 ms per cycle
    // until fixed.
    if batch_result.is_ok() && tree_verify.is_some() {
        gpu.hip.device_synchronize()?;
    }
    batch_result?;

    // Per-position lm_head. Fast paths in priority order:
    //   Q8_0      → DFlash-scoped Q8 lm_head dispatcher (gfx12 WMMA by default).
    //   MQ4G256   → batched rotate + gemm_hfq4g256 (one launch + one D2H).
    //   HFQ4G256  → batched gemm_hfq4g256 directly.
    //   else      → B sequential weight_gemv calls + B downloads (legacy).
    let w_out = &target.weights.output;
    let mut logits_per_pos: Vec<f32> = Vec::with_capacity(b * vocab);
    let mut argmax_per_pos: Vec<u32> = Vec::with_capacity(b);

    let try_batched = dflash_batched_lm_head_supported(w_out.gpu_dtype);
    if !try_batched {
        hipfire_rdna::kernel_trace::record_fallback(
            "dflash verify lm_head: no batched arm for dtype",
            &format!("{:?}", w_out.gpu_dtype),
        );
    }

    if graph_includes_lmhead_argmax {
        debug_assert!(!want_full_logits);
        // The MoE-only extended verify graph already enqueued lm_head+argmax.
        // Mirror MTP's graph shape: keep device work captured, then perform
        // the single small D2H read after graph launch.
        argmax_per_pos = dflash_download_verify_argmax(gpu, verify_scratch, b)?;
    } else if try_batched {
        let logits_batch = verify_scratch.logits.sub_offset(0, b * vocab);
        // Q8_0 routes through the DFlash lm_head helper so the gfx12 WMMA
        // arm can be coherence-gated independently of MTP. Set
        // HIPFIRE_DFLASH_Q8_LMHEAD_WMMA=0 to force the legacy scalar chunks.
        // MQ4/HFQ4/HFQ6/MQ6 kernels have no 64-row cap and take the
        // single-shot path.
        dflash_enqueue_verify_lm_head(gpu, w_out, &final_hidden, verify_scratch, b, vocab)?;
        if want_full_logits {
            // Rejection-sampling path needs full target distribution.
            // Cost: B × vocab × 4 bytes D2H per verify (~15 MB at B=16 × 248K).
            let host_logits = gpu.download_f32(&logits_batch)?;
            for i in 0..b {
                let row = &host_logits[i * vocab..(i + 1) * vocab];
                argmax_per_pos.push(argmax_u32(row));
            }
            logits_per_pos = host_logits;
        } else {
            // GPU-side batched argmax. Writes B i32 indices; we download just
            // 4*B bytes instead of the full B×vocab logits. Saves ~15 MB of
            // PCIe D2H per verify on the 4B Q8 lm_head (~3-5 ms/iter).
            let argmax_buf = verify_scratch.argmax.sub_offset(0, b);
            gpu.argmax_f32_batched(&logits_batch, &argmax_buf, vocab, b)?;
            argmax_per_pos = dflash_download_verify_argmax(gpu, verify_scratch, b)?;
        }
        // Greedy path doesn't need `logits_per_pos`; leave empty to avoid
        // the 15 MB D2H. If temp>0 sampling is added later, reinstate the
        // download or sample on-GPU.
    } else {
        // Fallback: B sequential GEMVs.
        hipfire_rdna::kernel_trace::record_fallback(
            "dflash verify lm_head: per-row weight_gemv",
            &format!("{:?}, B={b} full-vocab GEMVs/cycle", w_out.gpu_dtype),
        );
        for i in 0..b {
            let hidden_row = final_hidden.sub_offset(i * dim, dim);
            weights::weight_gemv(
                gpu,
                &target.weights.output,
                &hidden_row,
                &target.scratch.logits,
            )?;
            let row = gpu.download_f32(&target.scratch.logits)?;
            debug_assert_eq!(row.len(), vocab);
            argmax_per_pos.push(argmax_u32(&row));
            logits_per_pos.extend_from_slice(&row);
        }
    }

    if let Some(t0) = vg_t0 {
        gpu.hip.device_synchronize()?;
        eprintln!(
            "[vg-time] B={} mode={} elapsed_us={}",
            b,
            vg_mode.as_str(),
            t0.elapsed().as_micros()
        );
    }

    // HIPFIRE_DFLASH_VERIFY_DEBUG=1: the block's inputs and its per-position
    // argmax, side by side. Slot 0's argmax is the target's OWN next token for
    // the already-committed prefix — it is what plain decode would emit at
    // `start_pos`, so a mismatch there localizes the dense-DFlash miscompute to
    // the verify forward itself rather than to acceptance or rollback.
    if std::env::var("HIPFIRE_DFLASH_VERIFY_DEBUG").as_deref() == Ok("1") {
        eprintln!(
            "[verify-dbg] start_pos={start_pos} b={b} mode={} in={:?} argmax={:?}",
            vg_mode.as_str(),
            &draft_tokens[..b.min(8)],
            &argmax_per_pos[..argmax_per_pos.len().min(8)],
        );
    }

    Ok(DflashVerifyOutput {
        argmax_per_pos,
        logits_per_pos,
        verify_graph_mode: vg_mode,
    })
}

/// Download extracted target hidden states for the most recent B positions
/// from `hidden_rb` and concat them into a flat `[B × num_extract × hidden]`
/// host vector in the order expected by `dflash::draft_forward` (per-position,
/// then per-extract-layer).
///
/// Caller typically slices this by `[0..accept_len+1]` of the position
/// dimension when appending to the cumulative target_hidden buffer used
/// by subsequent draft forwards.
///
/// Partial-download path (2026-04-16): downloads only the B most recent
/// rows per layer via `memcpy_dtoh` of the exact slice needed, handling
/// the ring-buffer wrap as two segments when necessary. Prior version
/// downloaded the full `max_pos × hidden` per layer (~170 MB at ctx=2048
/// × hidden=4096 × 5 layers); this cuts per-cycle D2H to the useful
/// `B × hidden × 5 × 4` bytes (~1.3 MB). For a math prompt at ctx=1024
/// this saves ~7 ms/cycle of PCIe + sync overhead.
/// GPU-side scatter of the FIRST `n_rows` rows of the most recently written
/// `block_size` slots of `hidden_rb` into a flat dst tensor laid out as
/// `[max_ctx × num_extract × hidden]` (interleaved per-position).
///
/// Semantics mirror `download_hidden_block(b)` followed by a slice of the
/// first `rows_to_keep * num_extract * hidden` f32s — the spec_step caller
/// pattern. The ring has just been advanced by `block_size` (by a verify
/// forward); the slots written in THAT verify occupy
/// `[head − block_size, head)` (mod max_pos). We copy the first `n_rows`
/// of those to rows `[dst_row_offset, dst_row_offset + n_rows)` of dst.
///
/// For each row r in 0..n_rows:
/// - ring slot = (head − block_size + r) mod max_pos
/// - dst row   = (dst_row_offset + r)
/// - For each extract layer `ext`: D2D copy hidden×4 bytes from
///   `hidden_rb.layer_bufs[ext][slot × hidden ..]` to
///   `dst[(dst_row × num_extract + ext) × hidden ..]`.
///
/// When called after `seed_target_hidden_from_prompt` (no prior block), the
/// caller passes `block_size = n_rows = prompt_len` and `dst_row_offset = 0`.
///
/// Replaces the previous D2H-then-H2D roundtrip via `target_hidden_host`
/// Vec<f32> + `draft_forward`'s upload for the common ctx_slice=None path.
/// Eliminates 5 blocking D2H sync points per spec step (one per extract
/// layer) and the follow-on per-cycle H2D upload; remains about 80 small
/// async D2D enqueues per cycle (ne × n_rows ≤ 5 × 16), which the stream
/// dispatcher handles in ~200 µs of CPU time with zero cross-device waits.
pub fn scatter_hidden_block_to_interleaved(
    gpu: &Gpu,
    hidden_rb: &HiddenStateRingBuffer,
    dst: &GpuTensor,
    dst_row_offset: usize,
    block_size: usize,
    n_rows: usize,
) -> HipResult<()> {
    assert!(
        n_rows <= block_size,
        "scatter: n_rows {n_rows} > block_size {block_size}"
    );
    let num_extract = hidden_rb.extract_layers.len();
    let hidden = hidden_rb.hidden_dim;
    let max_pos = hidden_rb.max_positions;
    let head = hidden_rb.head;
    let written = hidden_rb.written;
    assert!(
        block_size <= written,
        "scatter: block_size {block_size} > written {written}"
    );
    let row_bytes = hidden * 4;
    let start_slot = (head + max_pos - block_size) % max_pos;

    // One strided copy per (extract layer, contiguous ring segment): the
    // prompt seed is n_rows = prompt_len, and per-row copies were ne x n_rows
    // synchronous memcpys (~13.5K, ~0.2 s, for a 2.7K-token 27B prompt).
    let mut r = 0;
    while r < n_rows {
        let slot = (start_slot + r) % max_pos;
        let rows = (n_rows - r).min(max_pos - slot);
        let dst_row_base_bytes = (dst_row_offset + r) * num_extract * row_bytes;
        for ext in 0..num_extract {
            gpu.hip.memcpy_dtod_2d_at(
                &dst.buf,
                dst_row_base_bytes + ext * row_bytes,
                num_extract * row_bytes,
                &hidden_rb.layer_bufs[ext].buf,
                slot * row_bytes,
                row_bytes,
                row_bytes,
                rows,
            )?;
        }
        r += rows;
    }
    Ok(())
}

pub fn download_hidden_block(
    gpu: &Gpu,
    hidden_rb: &HiddenStateRingBuffer,
    b: usize,
) -> HipResult<Vec<f32>> {
    let num_extract = hidden_rb.extract_layers.len();
    let hidden = hidden_rb.hidden_dim;
    let max_pos = hidden_rb.max_positions;
    let written = hidden_rb.written;

    // Figure out which ring positions hold the most recent B writes.
    // `head` points to where the NEXT write will land. After B advances,
    // the most recent B sit at ring slots (head - B) mod max_pos ..
    // (head - 1) mod max_pos.
    assert!(
        b <= written,
        "verify must have written at least B rows to ring buffer"
    );
    let head = hidden_rb.head;
    let start_slot = (head + max_pos - b) % max_pos;
    let row_bytes = hidden * 4;

    // Per layer, download only the B needed rows (not the full ring).
    // If start_slot + b <= max_pos: one contiguous segment.
    // Otherwise: two segments (head→end + 0→tail).
    //
    // Each layer's B-row slice lands at [ext × b × hidden] in layer_data_flat.
    let mut layer_data_flat = vec![0f32; num_extract * b * hidden];
    for ext in 0..num_extract {
        let src_buf = &hidden_rb.layer_bufs[ext].buf;
        let dst_offset_floats = ext * b * hidden;
        if start_slot + b <= max_pos {
            // Single contiguous copy.
            let dst_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    layer_data_flat.as_mut_ptr().add(dst_offset_floats) as *mut u8,
                    b * row_bytes,
                )
            };
            gpu.hip
                .memcpy_dtoh_at(dst_bytes, src_buf, start_slot * row_bytes)?;
        } else {
            // Two-segment ring wrap: tail of buffer, then head.
            let first_rows = max_pos - start_slot;
            let second_rows = b - first_rows;
            let dst_first_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    layer_data_flat.as_mut_ptr().add(dst_offset_floats) as *mut u8,
                    first_rows * row_bytes,
                )
            };
            gpu.hip
                .memcpy_dtoh_at(dst_first_bytes, src_buf, start_slot * row_bytes)?;
            let dst_second_bytes: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    layer_data_flat
                        .as_mut_ptr()
                        .add(dst_offset_floats + first_rows * hidden)
                        as *mut u8,
                    second_rows * row_bytes,
                )
            };
            gpu.hip.memcpy_dtoh_at(dst_second_bytes, src_buf, 0)?;
        }
    }

    // Rearrange into per-position-then-per-extract-layer order.
    // layer_data_flat is [ext × b × hidden]; we want [b × ext × hidden].
    let mut out: Vec<f32> = Vec::with_capacity(b * num_extract * hidden);
    for pi in 0..b {
        for ext in 0..num_extract {
            let src_off = (ext * b + pi) * hidden;
            out.extend_from_slice(&layer_data_flat[src_off..src_off + hidden]);
        }
    }

    debug_assert_eq!(out.len(), b * num_extract * hidden);
    Ok(out)
}

// ═══════════════════════════════════════════════════════════════════════════
// DFlash spec step — one speculative decode iteration
// ═══════════════════════════════════════════════════════════════════════════

/// One DFlash speculative iteration. Given a previously-accepted token at
/// `position - 1` (the "seed" for block_output_ids[0]) and a cumulative
/// `target_hidden_host` buffer of shape `[position × num_extract × hidden]`,
/// runs the draft to fill B-1 mask slots, verifies against the target,
/// commits the accepted prefix plus a bonus target token, and rewinds the
/// target's DeltaNet state so only `accept_len + 1` forwards are reflected.
///
/// Returns `SpecStepResult` describing accepted draft count, bonus token,
/// drafted proposals, and the full committed sequence (length accept+2:
/// `[seed_token, draft[..accept_len], posterior[accept_len]]` — note the
/// seed_token is ALSO committed here because it was the bonus token from
/// the PREVIOUS iteration and still needs the target forward at its
/// position). Callers append `committed[1..]` to the output token stream
/// (the seed was already emitted).
///
/// Side effects:
/// - Appends `accept_len + 1` positions × `num_extract × hidden` floats to
///   `target_hidden_host`.
/// - Advances target's KV cache and DeltaNet state by `accept_len + 1`
///   positions. Draft has no persistent state.
///
/// Preconditions:
/// - `target_hidden_host.len() == position × num_extract × hidden` (set up
///   by `seed_target_hidden_from_prompt`).
/// - `position ≤ draft_scratch.max_ctx_len`.
/// - `draft_cfg.block_size ≤ draft_scratch.max_block_size`.
///
/// `ctx_slice`: if `Some(N)`, the draft only sees the most recent `N` rows
/// of `target_hidden_host` (with RoPE positions `[position-N..position+B)`).
/// Use this for accept-rate bisect experiments — if training-time context
/// was shorter than inference-time, truncation may help. `None` uses the
/// full cumulative context (the default, distribution-preserving path).
#[allow(clippy::too_many_arguments)]
/// Block size to request for one speculative step.
///
/// An explicit override wins, else the drafter's trained block size. With
/// NEITHER — the drafter-free case where the caller passed no cap — the answer
/// is 1, which `spec_step_dflash` turns into a plain AR step rather than
/// speculating with nothing to speculate from.
pub(crate) fn requested_block_size(
    block_size_override: Option<usize>,
    draft_block_size: Option<usize>,
) -> usize {
    block_size_override.or(draft_block_size).unwrap_or(1)
}

/// Verify width for one step.
///
/// `untrained_cap` is `Some(verify_scratch.max_n)` exactly when nothing
/// supplies a trained width — no drafter AND no override. There `requested_b`
/// is `requested_block_size`'s bare fallback of 1, so bounding the spine by it
/// discards the spine entirely and every step degrades to a plain AR step. The
/// spine is the width in that case, capped by the scratch the verify asserts
/// on. Otherwise the trained/overridden width bounds it as before.
pub(crate) fn effective_block_size(
    pld_spine: Option<&[u32]>,
    requested_b: usize,
    untrained_cap: Option<usize>,
) -> usize {
    match (pld_spine, untrained_cap) {
        (Some(pld), Some(max_n)) => (1 + pld.len()).min(max_n).max(1),
        (Some(pld), None) => (1 + pld.len()).min(requested_b).max(1),
        (None, _) => requested_b,
    }
}

/// Hash the KVarN sealed-record buffer and the trailing-window buffer for one
/// layer, so a caller can compare them across a speculative step.
///
/// Layout-free on purpose. The records live in `k_gpu` as
/// `n_blocks x n_kv_heads x record_bytes`, and getting the per-head index wrong
/// would silently probe the wrong bytes — so this hashes the WHOLE buffer and
/// relies on an invariant that needs no layout knowledge: within a step that
/// does not complete a 128-token block, no record may be written at all, so the
/// record hash must be unchanged. The window legitimately changes (it stages the
/// partial block), but after a rejection it must hold only committed tokens.
#[cfg(feature = "deltanet")]
fn kvarn_probe_window_rows(gpu: &Gpu, kv: &hipfire_runtime::kv::KvCache) -> Vec<f32> {
    // First real window buffer, raw. Row-level deltas tell whether a rejected
    // draft's K was left staged; a hash only says "something moved".
    for t in kv.k_window.iter() {
        if t.shape.iter().product::<usize>() > 1 {
            if let Ok(v) = gpu.download_f32(t) {
                return v;
            }
        }
    }
    Vec::new()
}

#[cfg(feature = "deltanet")]
fn kvarn_probe_hashes(gpu: &Gpu, kv: &hipfire_runtime::kv::KvCache, layer: usize) -> (u64, u64) {
    fn fnv(v: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for x in v {
            for b in x.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }
    // `layer` is ignored: only ~6 of 24 layers carry KV on this family, and the
    // rest are 1-element placeholders whose hash is a constant. Fold every
    // buffer larger than one element instead, so the probe cannot silently
    // sample a placeholder.
    let _ = layer;
    let mut rec: u64 = 0xcbf29ce484222325;
    let mut win: u64 = 0xcbf29ce484222325;
    for t in kv.k_gpu.iter() {
        if t.shape.iter().product::<usize>() > 1 {
            if let Ok(v) = gpu.download_f32(t) {
                rec ^= fnv(&v);
            }
        }
    }
    for t in kv.k_window.iter() {
        if t.shape.iter().product::<usize>() > 1 {
            if let Ok(v) = gpu.download_f32(t) {
                win ^= fnv(&v);
            }
        }
    }
    (rec, win)
}

/// `HIPFIRE_KVARN_ROLLBACK_PROBE=1`: is the KVarN record buffer restored after a
/// speculative step whose drafts were rejected?
#[cfg(feature = "deltanet")]
fn kvarn_rollback_probe_enabled() -> bool {
    // Resolved once: this is called per spec step, and `std::env::var` on the
    // hot path is exactly the waste the DDTree path-C comment warns about.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_KVARN_ROLLBACK_PROBE").as_deref() == Ok("1"))
}

/// `HIPFIRE_KVARN_POISON_STALE=1`: after a speculative step, overwrite the
/// window rows belonging to REJECTED positions with zeros.
///
/// This is the causal test for "are the stale rows read?". The probe shows the
/// window is written for all `b` positions while only `accept_len + 1` are
/// committed, so `b - accept_len - 1` rows hold K for tokens the model did not
/// emit. If attention never reads them, zeroing them cannot change the output;
/// if it does, the output must change. No kernel reading required.
#[cfg(feature = "deltanet")]
fn kvarn_poison_stale_mode() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("HIPFIRE_KVARN_POISON_STALE").as_deref() {
            Ok("1") => 1, // rejected rows only
            Ok("2") => 2, // committed rows too -- falsification control
            _ => 0,
        },
    )
}

/// Zero window rows for positions `[first_stale, end)`. The window is a flat
/// `[GROUP * kv_dim]` ring, so a position's row is `pos % GROUP` and occupies
/// `kv_dim * elem_bytes` bytes at that row index.
#[cfg(feature = "deltanet")]
fn kvarn_zero_stale_window_rows(
    gpu: &Gpu,
    kv: &hipfire_runtime::kv::KvCache,
    kv_dim: usize,
    first_stale: usize,
    end: usize,
) -> HipResult<usize> {
    if first_stale >= end || kv_dim == 0 {
        return Ok(0);
    }
    let group = hipfire_runtime::kv::KvCache::KVARN_GROUP;
    let mut zeroed = 0usize;
    for t in kv.k_window.iter() {
        if t.shape.iter().product::<usize>() <= 1 {
            continue;
        }
        let elem_bytes = match t.dtype {
            hipfire_rdna::DType::F16 => 2usize,
            hipfire_rdna::DType::F32 => 4usize,
            _ => continue,
        };
        let row_bytes = kv_dim * elem_bytes;
        let total = t.buf.size();
        let mut host = vec![0u8; total];
        gpu.hip.memcpy_dtoh(&mut host, &t.buf)?;
        for pos in first_stale..end {
            let row = pos % group;
            let lo = row * row_bytes;
            let hi = lo + row_bytes;
            if hi <= total {
                host[lo..hi].fill(0);
                zeroed += 1;
            }
        }
        gpu.hip.memcpy_htod(&t.buf, &host)?;
    }
    Ok(zeroed)
}

pub fn spec_step_dflash(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_weights: Option<&DflashWeights>,
    draft_cfg: Option<&DflashConfig>,
    mut draft_scratch: Option<&mut DflashScratch>,
    mut hidden_rb: Option<&mut HiddenStateRingBuffer>,
    target_hidden_host: &mut Vec<f32>,
    target_snap: &mut DeltaNetSnapshot,
    verify_scratch: &VerifyScratch,
    position: usize,
    seed_token: u32,
    ctx_slice: Option<usize>,
    gdn_tape: Option<&mut GdnTape>,
    temp: f32,
    rng_state: &mut u64,
    block_size_override: Option<usize>,
    ngram_cache: Option<&NgramCache>,
    prev_committed: &[u32],
    cactus_delta: f32,
    pld_spine: Option<&[u32]>,
    repeat_penalty: f32,
    repeat_window: usize,
) -> HipResult<SpecStepResult> {
    // Effective block size for THIS step. Usually `draft_cfg.block_size`
    // (what the draft was trained at, 16 for Qwen3.5-*-DFlash) but a caller
    // doing adaptive-B based on rolling τ can shrink to save per-iter cost.
    //
    // When `pld_spine` is Some, shrink b to 1+pld.len() (capped at requested)
    // so we don't run off the end of the PLD continuation. PLD-supplied
    // spines are often shorter than the trained B; the paper caps at 8.
    // With no drafter there is nothing to draft FROM except a supplied spine.
    // An n-gram miss hands us `None`, and the honest answer there is "do not
    // speculate": an empty spine means b=1, which the branch below turns into a
    // plain AR step. This also makes the drafter branch unreachable when
    // `draft_weights` is None, which is what lets it unwrap below.
    let no_drafter_ar_step: [u32; 0] = [];
    let pld_spine = match (pld_spine, draft_weights.is_some()) {
        (None, false) => Some(&no_drafter_ar_step[..]),
        (other, _) => other,
    };
    let requested_b = requested_block_size(block_size_override, draft_cfg.map(|c| c.block_size));
    // `.max(1)`, not `.max(2)`: an EMPTY spine means "do not speculate at all".
    // b=1 verifies only the seed and commits the bonus -- one target forward,
    // which is exactly an AR step, with hidden/KV/DeltaNet left coherent because
    // the engine owns them. It also needs NO rollback: verify advances exactly
    // as far as the committed prefix, so there is nothing to undo.
    //
    // This is the "stop speculating" capability the engine previously lacked.
    // Without it a caller cannot fall back on a prompt the drafter cannot
    // predict, and DFlash measures 0.60x AR there while nothing notices.
    // See `effective_block_size`. The drafter-free n-gram path used to bound its
    // spine by `requested_b`, which with no drafter is the literal 1 — so the
    // spine was discarded on every step and the whole feature was inert:
    // measured on gfx1103, 9321 tokens drafted and 0 accepted, decoding 8%
    // SLOWER than AR because building the discarded spine still costs.
    let b = effective_block_size(
        pld_spine,
        requested_b,
        (draft_cfg.is_none() && block_size_override.is_none()).then_some(verify_scratch.max_n),
    );
    // Hidden width is the TARGET's; the drafter merely matches it.
    let h = draft_cfg.map(|c| c.hidden).unwrap_or(target.config.dim);
    // Extraction count is a drafter input. With no drafter nothing extracts, and
    // every use of `ne` sits inside the staging block that is then skipped.
    let ne = draft_cfg.map(|c| c.num_extract()).unwrap_or(0);
    let vocab = target.config.vocab_size;
    // Only meaningful when a drafter fills the block; unused on the spine path.
    let mask_token = draft_cfg.map(|c| c.mask_token_id).unwrap_or(0);

    // Ensure active_stream is set before any draft/verify work so memset_async
    // and stream-ordered launches have a non-null stream to ride on. Without
    // this, the lm_head pre-zero memsets in dispatch.rs:4475/4545 fall through
    // to the sync hipMemset path (~46 hot calls/cycle on 27B).
    if gpu.active_stream.is_none() {
        gpu.active_stream = Some(gpu.hip.stream_create()?);
    }

    // b == 1 is the no-speculation step (empty pld_spine); it skips the drafter
    // via the pld branch below, so the `b >= 2` asserts in the draft helpers are
    // unreachable from here.
    assert!(b >= 1, "dflash block size must be ≥ 1");
    // `target_hidden_host` is only authoritative on the ctx_slice=Some path,
    // where it backs the CPU slice handed to draft_forward. On the default
    // ctx_slice=None path the data lives on GPU in draft_scratch.target_hidden
    // (populated by D2D scatter, no CPU shadow). Only enforce the length
    // invariant when we actually read it.
    if ctx_slice.is_some() {
        assert_eq!(
            target_hidden_host.len(),
            position * ne * h,
            "target_hidden_host size mismatches position"
        );
    }

    // HIPFIRE_SPEC_PHASES=1: per-cycle phase breakdown. Inserts a
    // device_synchronize at each phase boundary so the wall-clock reflects
    // ACTUAL GPU completion (not CPU enqueue of async work). Perf-heavy —
    // use only for diagnostics. When disabled, zero cost beyond a handful
    // of Instant::now() calls.
    static PHASE_ON_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let phase_on = *PHASE_ON_ENV
        .get_or_init(|| std::env::var("HIPFIRE_SPEC_PHASES").ok().as_deref() == Some("1"));
    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_spec_start = std::time::Instant::now();
    let t_phase = t_spec_start;

    // ── 1. block_output_ids seeded with prev bonus at [0], masks at [1..B] ──
    let mut block: Vec<u32> = vec![mask_token; b];
    block[0] = seed_token;

    // Draft state: either synthesized from a PLD spine (Goose §4.3 bypass
    // mode — deterministic, skips the DFlash forward) or produced by the
    // DFlash draft forward pass below. Declared out here so the post-draft
    // common code (ngram gating, target verify, rejection) sees the same
    // `drafted` / `draft_softmaxes` / `draft_probs_at_drafted` regardless
    // of draft source.
    let mut drafted: Vec<u32> = vec![seed_token];
    let mut draft_probs_at_drafted: Vec<f32> = Vec::new();
    let mut draft_softmaxes: Vec<Vec<f32>> = Vec::new();
    let use_temp_sampling = temp > 0.0;
    let rp_active = repeat_penalty > 1.0 && !use_temp_sampling;
    // HIPFIRE_DFLASH_NO_REPEAT_NGRAM=1: apply sampler::apply_ngram_block to every
    // host-path row in BOTH draft and target argmax paths. Bans the next
    // token after any 3/4/5/6-gram repeat (NEG_INFINITY logit). Matches the
    // production-path defense in daemon/run/infer for the AR sampler.
    // Forces the per-row host download even when RP is off (extra D2H per
    // cycle); off-by-default for that reason.
    static NGRAM_BLOCK_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ngram_block_env = *NGRAM_BLOCK_ENV.get_or_init(|| {
        std::env::var("HIPFIRE_DFLASH_NO_REPEAT_NGRAM")
            .ok()
            .as_deref()
            == Some("1")
    });
    let ngram_block_active = !use_temp_sampling && ngram_block_env;
    let host_path_active = rp_active || ngram_block_active;
    let draft_ffn_graph_env = std::env::var("HIPFIRE_DFLASH_MOE_DRAFT_FFN_GRAPH").ok();
    let draft_ffn_graph = dflash_moe_draft_ffn_graph_eligible(
        target.config.num_experts,
        ctx_slice.is_some(),
        pld_spine.is_some(),
        use_temp_sampling,
        draft_ffn_graph_env.as_deref(),
    );

    if let Some(pld) = pld_spine {
        // PLD spine path: drafted tokens come from context-suffix match.
        // At temp>0, draft "probability" at each PLD token is 1.0 — PLD is
        // context-deterministic, not a softmax. The rejection math below
        // computes residual from (target_probs − draft_probs)+ normalized,
        // and with draft one-hot at tok, the residual pulls correctly from
        // target minus just that single-position overclaim.
        for i in 0..b - 1 {
            drafted.push(pld[i]);
        }
        if use_temp_sampling {
            draft_probs_at_drafted.reserve(b - 1);
            draft_softmaxes.reserve(b - 1);
            for i in 0..b - 1 {
                let mut probs = vec![0f32; vocab];
                probs[pld[i] as usize] = 1.0;
                draft_softmaxes.push(probs);
                draft_probs_at_drafted.push(1.0);
            }
        }
    } else {
        // Unreachable without a drafter: the match above forces an empty spine
        // in that case, which takes the branch overhead.
        let draft_weights = draft_weights
            .expect("drafter branch entered without weights; pld_spine forcing above is broken");
        let draft_cfg = draft_cfg.expect("drafter weights without a drafter config");
        let draft_scratch = draft_scratch
            .as_deref_mut()
            .expect("drafter weights without drafter scratch");
        // ── 2. noise_embedding = target.embed_tokens(block) written directly
        // into draft_scratch.x on GPU (no host round-trip). Target and draft
        // share the same Gpu, so the embedding lookup can target the draft's
        // scratch buffer. Avoids 16 × D2H + one H2D per iter (~1 ms saved).
        for (i, &tok) in block.iter().enumerate() {
            let dst = draft_scratch.x.sub_offset(i * h, h);
            match target.weights.embd_format {
                hipfire_runtime::weights::EmbeddingFormat::HFQ4G256 => {
                    gpu.embedding_lookup_hfq4g256(&target.weights.token_embd, &dst, tok, h)?
                }
                hipfire_runtime::weights::EmbeddingFormat::HFQ4G128 => {
                    gpu.embedding_lookup_hfq4g128(&target.weights.token_embd, &dst, tok, h)?
                }
                hipfire_runtime::weights::EmbeddingFormat::Q8_0 => {
                    gpu.embedding_lookup_q8(&target.weights.token_embd, &dst, tok, h)?
                }
                hipfire_runtime::weights::EmbeddingFormat::BF16 => {
                    gpu.embedding_lookup_bf16(&target.weights.token_embd, &dst, tok, h)?
                }
                hipfire_runtime::weights::EmbeddingFormat::F16 => {
                    gpu.embedding_lookup_f16(&target.weights.token_embd, &dst, tok, h)?
                }
                hipfire_runtime::weights::EmbeddingFormat::F32 => {
                    gpu.embedding_lookup(&target.weights.token_embd, &dst, tok, h)?
                }
                _ => panic!("dflash: unsupported target embedding format for noise lookup"),
            }
        }

        // ── 3. Position arrays + optional context slice ─────────────────────
        // Q positions: the absolute positions of the block slots,
        //   [position + compact_offset .. position + B + compact_offset).
        // K positions by default: absolute positions of all populated target_hidden
        // rows (potentially non-contiguous after a TriAttention eviction), then
        // the same block slots.
        //
        // Pre-eviction: positions are contiguous [0..position+B), so the
        // abs_positions vec contains [0..position) and this matches the old
        // behaviour byte-for-byte.
        // Post-eviction: abs_positions contains the subset retained by the last
        // FA layer's top-B mask, paired with the correct pre-eviction absolute
        // positions so draft RoPE aligns with target.
        //
        // If `ctx_slice = Some(N)` is set, restrict the draft's context view to
        // the last `N` rows of target_hidden_host, with RoPE positions
        // [position-N..position+B). Eviction-aware abs positions are not tracked
        // on this diagnostic path — callers using it don't expect FlashCASK.
        let effective_ctx_len = match ctx_slice {
            Some(n) => n.min(position),
            None => draft_scratch
                .target_hidden_abs_positions
                .len()
                .min(position),
        };
        let ctx_start = position - effective_ctx_len;
        let co = target.kv_cache.compact_offset as i32;
        let positions_q: Vec<i32> =
            ((position as i32 + co)..(position as i32 + b as i32 + co)).collect();
        let positions_k: Vec<i32> = if ctx_slice.is_some() {
            // Diagnostic path: keep legacy contiguous layout. abs_positions isn't
            // tracked here and eviction isn't supported with ctx_slice anyway.
            (ctx_start as i32..(position + b) as i32).collect()
        } else {
            let mut v = Vec::with_capacity(effective_ctx_len + b);
            let th_abs = &draft_scratch.target_hidden_abs_positions;
            let start_idx = th_abs.len().saturating_sub(effective_ctx_len);
            v.extend_from_slice(&th_abs[start_idx..]);
            for p in 0..b {
                v.push(position as i32 + p as i32 + co);
            }
            v
        };

        // Slice target_hidden_host to the last effective_ctx_len rows. When
        // ctx_slice is None, this is a no-op (ctx_start = 0). Row stride is
        // num_extract × hidden = ne * h.
        //
        // Fast path (ctx_slice == None, 2026-04-16): `draft_scratch.target_hidden`
        // is already populated via D2D scatter at the END of the previous cycle
        // (or seed_target_hidden_from_prompt for the first cycle). We pass
        // `target_hidden = None` to draft_forward so it skips the H2D upload
        // entirely — kills the per-cycle CPU roundtrip.
        //
        // ctx_slice=Some(N) still goes through the CPU shadow (target_hidden_host
        // Vec) because its moving-window semantics don't map onto the append-only
        // GPU buffer without an extra D2D shuffle. It's a diagnostic path anyway.
        let (th_arg, _th_offset): (Option<&[f32]>, usize) = if ctx_slice.is_some() {
            let th_offset = ctx_start * ne * h;
            (Some(&target_hidden_host[th_offset..]), th_offset)
        } else {
            (None, 0)
        };

        // ── 4. draft_forward ────────────────────────────────────────────────
        // Phase 1 seam: when the serial NPU draft is enabled (and the context
        // has grown to the body's fixed l_ctx window), run the DFlash NPU block
        // body in place of the GPU draft. It lands block hidden into
        // draft_scratch.x rows 1..B at the same layout, so everything downstream
        // (lm_head/argmax/accept/scatter/rollback) is untouched. The block's
        // target-embedding rows are already in draft_scratch.x[0..B] (step 2),
        // which the NPU body consumes as its seed. Losslessness is structural:
        // the target verifies every proposed token regardless of drafter.
        //
        // noise_embedding = None: on the GPU path we wrote embeddings directly
        // into draft_scratch.x above via D2D (no host round-trip).
        let ran_npu_draft = draft_scratch.npu_draft_forward(gpu, position, b)?;
        if !ran_npu_draft {
            dflash::draft_forward_opts(
                gpu,
                draft_weights,
                draft_cfg,
                None,
                th_arg,
                &positions_q,
                &positions_k,
                b,
                effective_ctx_len,
                draft_scratch,
                draft_ffn_graph,
            )?;
        }

        // ── 5. Apply target.lm_head to draft hidden positions 1..B ──────────
        // Fast path: a single batched GEMM against target.weights.output over
        // (B-1) hidden rows at once. Drops lm_head from ~40 ms (B-1 serial
        // weight_gemv + downloads) to ~8 ms (one batched GEMM + one download)
        // for MQ4/HFQ4 lm_heads. Falls back to the per-row loop when the
        // output weight dtype isn't covered by the batched gemm dispatch.
        //
        // Temperature-sampling mode (temp > 0): we must DOWNLOAD the full
        // (B-1, vocab) draft logits, softmax + sample + record p_draft[token]
        // for later rejection acceptance. The greedy GPU-argmax path is kept
        // intact for temp == 0 so we don't regress that case.
        let w_out = &target.weights.output;
        let use_batched_gemm = matches!(
            w_out.gpu_dtype,
            hipfire_rdna::DType::HFQ4G256
                | hipfire_rdna::DType::MQ4G256
                | hipfire_rdna::DType::MQ3G256
                | hipfire_rdna::DType::HFQ6G256
                | hipfire_rdna::DType::MQ6G256
                // Opus. Their absence here is why an oq4.25++ target paid the
                // per-row loop this fast path exists to avoid: B-1 full-vocab
                // GEMVs per cycle against a [248320, 5120] head, ~1.27 GB each,
                // ~9 GiB/cycle — comparable to a whole 14.4 GiB model sweep.
                // The comment above sizes it: ~40 ms serial vs ~8 ms batched.
                //
                // Same shape of gap as the DDTree draft ladder (910664f21) and
                // the compact tape arm (61c300992): a dtype ladder that stopped
                // at the MQ/HFQ families while an Opus artifact silently took
                // the slow branch.
                | hipfire_rdna::DType::Oq8G256
                | hipfire_rdna::DType::OqCompactG256
                | hipfire_rdna::DType::OqCompactG128,
        );
        let use_q8_staged = matches!(w_out.gpu_dtype, hipfire_rdna::DType::Q8_0);
        if !use_batched_gemm && !use_q8_staged {
            hipfire_rdna::kernel_trace::record_fallback(
                "dflash draft lm_head: no batched arm for dtype",
                &format!("{:?}", w_out.gpu_dtype),
            );
        }
        if use_batched_gemm || use_q8_staged {
            // Unified batched path: one GEMM over B-1 rows, GPU-side argmax,
            // download just (B-1) × 4 bytes of indices.
            //
            // Reuses `verify_scratch.logits` and `.rot` — same buffers the target
            // verify uses. Draft calls this BEFORE verify in the cycle, so
            // there's no aliasing. The verify call overwrites these buffers
            // afterward. Avoids 2-3 hipMalloc/Free pairs per cycle.
            let batch = b - 1;
            assert!(
                batch <= verify_scratch.max_n,
                "verify_scratch max_n {} < draft batch {}",
                verify_scratch.max_n,
                batch
            );
            let hidden_rows = draft_scratch.x.sub_offset(h, batch * h);
            let logits_batch = verify_scratch.logits.sub_offset(0, batch * vocab);

            match w_out.gpu_dtype {
                hipfire_rdna::DType::Q8_0 => {
                    dflash_gemm_q8_lmhead(gpu, w_out, &hidden_rows, &logits_batch, batch)?;
                }
                hipfire_rdna::DType::HFQ4G256 => {
                    run_spec_gemm_key(
                        gpu,
                        hipfire_dispatch::types::KernelKey::GemmHfq4G256BatchedLmhead,
                        &w_out.buf,
                        w_out.gpu_dtype,
                        &hidden_rows,
                        &logits_batch,
                        w_out.m,
                        w_out.k,
                        batch,
                    )?;
                }
                hipfire_rdna::DType::MQ4G256 => {
                    assert!(
                        batch * h <= verify_scratch.max_n * verify_scratch.hidden_k,
                        "verify_scratch.rot undersized for draft lm_head"
                    );
                    let rotated = verify_scratch.rot.sub_offset(0, batch * h);
                    // AWQ-aware rotation; same rationale as the target-verify
                    // arms above.
                    weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch)?;
                    run_spec_gemm_key(
                        gpu,
                        hipfire_dispatch::types::KernelKey::GemmHfq4G256BatchedLmhead,
                        &w_out.buf,
                        w_out.gpu_dtype,
                        &rotated,
                        &logits_batch,
                        w_out.m,
                        w_out.k,
                        batch,
                    )?;
                }
                hipfire_rdna::DType::MQ3G256 => {
                    assert!(
                        batch * h <= verify_scratch.max_n * verify_scratch.hidden_k,
                        "verify_scratch.rot undersized for MQ3 draft lm_head"
                    );
                    let rotated = verify_scratch.rot.sub_offset(0, batch * h);
                    weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch)?;
                    run_spec_gemm_key(
                        gpu,
                        hipfire_dispatch::types::KernelKey::GemmHfq3G256BatchedLmhead,
                        &w_out.buf,
                        w_out.gpu_dtype,
                        &rotated,
                        &logits_batch,
                        w_out.m,
                        w_out.k,
                        batch,
                    )?;
                }
                hipfire_rdna::DType::HFQ6G256 => {
                    run_spec_gemm_key(
                        gpu,
                        hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                        &w_out.buf,
                        w_out.gpu_dtype,
                        &hidden_rows,
                        &logits_batch,
                        w_out.m,
                        w_out.k,
                        batch,
                    )?;
                }
                hipfire_rdna::DType::MQ6G256 => {
                    assert!(
                        batch * h <= verify_scratch.max_n * verify_scratch.hidden_k,
                        "verify_scratch.rot undersized for MQ6 draft lm_head"
                    );
                    let rotated = verify_scratch.rot.sub_offset(0, batch * h);
                    weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch)?;
                    run_spec_gemm_key(
                        gpu,
                        hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                        &w_out.buf,
                        w_out.gpu_dtype,
                        &rotated,
                        &logits_batch,
                        w_out.m,
                        w_out.k,
                        batch,
                    )?;
                }
                hipfire_rdna::DType::Oq8G256
                | hipfire_rdna::DType::OqCompactG256
                | hipfire_rdna::DType::OqCompactG128 => {
                    dflash_gemm_opus_lmhead(gpu, w_out, &hidden_rows, &logits_batch, batch)?;
                }
                _ => unreachable!(),
            }

            if use_temp_sampling {
                // Full D2H of (B-1)×vocab logits, CPU softmax+sample.
                let host_logits = gpu.download_f32(&logits_batch)?;
                debug_assert_eq!(host_logits.len(), batch * vocab);
                draft_softmaxes.reserve(batch);
                for i in 0..batch {
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    let mut probs = Vec::with_capacity(vocab);
                    softmax_temp_into(row, temp, &mut probs);
                    let u = xorshift_next_unit(rng_state);
                    let t = sample_categorical(&probs, u);
                    draft_probs_at_drafted.push(probs[t as usize]);
                    drafted.push(t);
                    draft_softmaxes.push(probs);
                }
            } else if host_path_active {
                // RP / n-gram-block path: apply per-row penalties before argmax
                // so draft and target pick from the same reshaped distribution.
                // Keeps spec-decode aligned (τ doesn't collapse from mismatched
                // argmaxes — both sides see identical -inf logits on banned toks).
                let host_logits = gpu.download_f32(&logits_batch)?;
                debug_assert_eq!(host_logits.len(), batch * vocab);
                let mut row = vec![0f32; vocab];
                for i in 0..batch {
                    row.copy_from_slice(&host_logits[i * vocab..(i + 1) * vocab]);
                    if rp_active {
                        sampler::apply_repeat_penalty(
                            &mut row,
                            prev_committed,
                            repeat_window,
                            repeat_penalty,
                        );
                    }
                    if ngram_block_active {
                        sampler::apply_ngram_block(&mut row, prev_committed);
                    }
                    drafted.push(argmax_u32(&row));
                }
            } else if let Some(sel) = draft_weights.selector.as_ref() {
                // DFlash2 candidate selector. Rescores each position's top-k
                // against the PREVIOUS pick instead of taking a raw argmax —
                // the drafter carries trained codebooks for exactly this, and
                // ignoring them was costing acceptance (the load-time WARNING
                // this replaces said so at every load).
                //
                // Sequential by construction: each pick seeds the next
                // predecessor, so this cannot use the batched GPU argmax. It
                // pays one (B-1) x vocab D2H the argmax path avoids — 8 MB at
                // B=8, ~0.8 ms — against a 52 ms draft phase.
                //
                // Placed AFTER `host_path_active` so repeat-penalty / n-gram
                // blocking still win when they are on: those reshape the
                // distribution the TARGET also sees, and diverging from it
                // collapses acceptance outright, which is a worse failure than
                // leaving the selector unapplied.
                let host_logits = gpu.download_f32(&logits_batch)?;
                debug_assert_eq!(host_logits.len(), batch * vocab);
                let proj = gpu.alloc_tensor(&[sel.rank], hipfire_rdna::DType::F32)?;
                for i in 0..batch {
                    let hidden_row = draft_scratch.x.sub_offset((i + 1) * h, h);
                    weights::weight_gemv(gpu, &sel.hidden_projection, &hidden_row, &proj)?;
                    let hp = gpu.download_f32(&proj)?;
                    // `drafted` currently ends at position i, which is exactly
                    // the token position i+1 follows.
                    let prev = drafted.last().copied().unwrap_or(0);
                    let row = &host_logits[i * vocab..(i + 1) * vocab];
                    drafted.push(sel.pick(row, &hp, prev));
                }
                let _ = gpu.free_tensor(proj);
            } else {
                // GPU argmax over (B-1) rows — one kernel, small D2H.
                let argmax_buf = verify_scratch.argmax.sub_offset(0, batch);
                gpu.argmax_f32_batched(&logits_batch, &argmax_buf, vocab, batch)?;
                let mut host_idx = vec![0i32; batch];
                {
                    let bytes: &mut [u8] = unsafe {
                        std::slice::from_raw_parts_mut(host_idx.as_mut_ptr() as *mut u8, batch * 4)
                    };
                    gpu.hip.memcpy_dtoh(bytes, &argmax_buf.buf)?;
                }
                for &idx in &host_idx {
                    drafted.push(idx as u32);
                }
            }
        } else {
            // Fallback: per-row weight_gemv loop.
            hipfire_rdna::kernel_trace::record_fallback(
                "dflash draft lm_head: per-row weight_gemv",
                &format!(
                    "{:?}, B-1={} full-vocab GEMVs/cycle",
                    w_out.gpu_dtype,
                    b - 1
                ),
            );
            for i in 1..b {
                let hidden_row = draft_scratch.x.sub_offset(i * h, h);
                weights::weight_gemv(gpu, w_out, &hidden_row, &target.scratch.logits)?;
                let logits = gpu.download_f32(&target.scratch.logits)?;
                debug_assert_eq!(logits.len(), vocab);
                if use_temp_sampling {
                    let mut probs = Vec::with_capacity(vocab);
                    softmax_temp_into(&logits, temp, &mut probs);
                    let u = xorshift_next_unit(rng_state);
                    let t = sample_categorical(&probs, u);
                    draft_probs_at_drafted.push(probs[t as usize]);
                    drafted.push(t);
                    draft_softmaxes.push(probs);
                } else if host_path_active {
                    let mut row = logits.clone();
                    if rp_active {
                        sampler::apply_repeat_penalty(
                            &mut row,
                            prev_committed,
                            repeat_window,
                            repeat_penalty,
                        );
                    }
                    if ngram_block_active {
                        sampler::apply_ngram_block(&mut row, prev_committed);
                    }
                    drafted.push(argmax_u32(&row));
                } else if let Some(sel) = draft_weights.selector.as_ref() {
                    // Selector on the per-row fallback. This is the path a
                    // COMPACT target takes: the batched lm_head has no qt=36
                    // arm, so an oq4.25++ target lands here, which is exactly
                    // the configuration being tuned. Wiring only the batched
                    // path above left the selector dead for it — measured as
                    // byte-identical tau with the flag on and off.
                    let proj = gpu.alloc_tensor(&[sel.rank], hipfire_rdna::DType::F32)?;
                    weights::weight_gemv(gpu, &sel.hidden_projection, &hidden_row, &proj)?;
                    let hp = gpu.download_f32(&proj)?;
                    let _ = gpu.free_tensor(proj);
                    let prev = drafted.last().copied().unwrap_or(0);
                    drafted.push(sel.pick(&logits, &hp, prev));
                } else {
                    drafted.push(argmax_u32(&logits));
                }
            }
        }
    } // close else (DFlash draft path)

    for i in 1..b {
        block[i] = drafted[i];
    }

    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_draft_end = std::time::Instant::now();

    // ── 5b. N-gram override (DFlash path only) ───────────────────────────
    // When an n-gram cache is supplied, walk the block left-to-right. For
    // each position i, look up the bigram (block[i-2], block[i-1]) → t. If
    // the cache has a high-enough count for t, override block[i] with t.
    // Chained: subsequent lookups use the (possibly-overridden) prior
    // tokens. Chained overrides only "compound" when the cache captures
    // multi-step patterns (e.g. boilerplate phrases, code indentation).
    //
    // Cost: two HashMap lookups per block position = microseconds.
    //
    // Limitation: dflash's draft_forward already ran against the ORIGINAL
    // draft argmax block; overrides don't feed back into the draft. So
    // downstream positions' target-hidden cross-attention was computed
    // against the un-overridden block. In practice this doesn't matter
    // because the per-position target attention at verify time reruns
    // anyway — what matters is target's argmax at position i versus
    // block[i+1] (the override).
    // Skip bigram override when PLD is the draft source: per Goose §3,
    // PLD tokens have 2–18× higher acceptance than bigram (TR) tokens
    // (median 6×). Overriding PLD with a bigram guess strictly lowers τ.
    if pld_spine.is_none() {
        if let Some(ng) = ngram_cache {
            if prev_committed.len() >= 2 {
                let mut a = prev_committed[prev_committed.len() - 2];
                let mut bb = seed_token;
                for i in 1..b {
                    if let Some((tok, _cnt)) = ng.predict(a, bb) {
                        block[i] = tok;
                        // Also reflect the override in `drafted` so the committed
                        // sequence reported back to the caller matches what was
                        // actually verified against the target.
                        drafted[i] = tok;
                    }
                    a = bb;
                    bb = block[i];
                }
            }
        }
    }

    // ── 6. Snapshot DeltaNet pre-verify, run verify (advances state by B) ─
    //
    // If a GdnTape is supplied, the verify forward also records the
    // per-LA-layer (q, k, v, α, β) innovation tape so the rollback can
    // replay just the GDN recurrence for `accept+1` steps without
    // re-running the target.
    // b == 1 needs NO snapshot: rows_to_keep = accept_len + 1 = 1 = b, so
    // `verify_complete_rollback` is true and `restore_to` is never reached.
    // Skipping it is exact, not an approximation.
    //
    // Worth ~4.3 ms/token, most of the b=1 gap against a plain AR step (21.35
    // vs 15.82 ms). Only ~0.7 ms of that is GPU: rocprofv3 shows 3 copies per
    // LA layer (gx=10240 / 6144 / 512) x 30 layers = 90 BLOCKING memcpy_dtod
    // per cycle, and it is their HOST round-trip -- invisible to every GPU
    // counter -- that dominates. That is why b1 wall (169 ms) so exceeded b1
    // GPU busy (109.84 ms) while AR sat at 94.28 / 122.
    if b > 1 {
        target_snap.save_from(&target.dn_state, gpu)?;
    }
    // Mutable variable to allow both verify capture + rollback replay usage.
    let moe_router_logits_present = verify_scratch
        .prefill_batch
        .as_ref()
        .map(|pbs| pbs.moe_router_logits_batch.is_some())
        .unwrap_or(true);
    // `prefill_batch_pbs_eligible` alone is NOT what the forward gates on.
    // `forward_prefill_batch_with_pbs_opts` additionally requires a batched-
    // capable KV tier (`!kv_f32`, plus no asym2+tree), and on a miss it drops to
    // the tape-less per-token loop "leaving any passed tape stale" — its words.
    // Consulting only the base predicate here made spec-decode believe a tape
    // had been captured when none was, and replay a STALE one.
    //
    // That is the dense-Opus garbage: Qwen3.8-27B runs fp32 KV, so base=true but
    // final=false, the two disagreed, and committed tokens came off a stale GDN
    // tape ('嘟 plain' at 0.34 tok/s). Qwen3.5-35B-A3B is correct because it
    // reports base=false — the predicates happen to AGREE there, not because MoE
    // is special. Mirror the forward's condition so they cannot diverge again.
    let kv_batched_capable =
        target.kv_cache.quantized || target.kv_cache.quant_q8 || target.kv_cache.quant_hfq4;
    let verify_populates_tape = qwen35::prefill_batch_pbs_eligible(
        &target.weights,
        &target.config,
        &target.dn_state,
        b,
        gpu.arch.as_str(),
        moe_router_logits_present,
        /* tape_in_play */ true,
    ) && kv_batched_capable;
    let use_tape_replay = dflash_use_gdn_tape_replay(
        gdn_tape.is_some(),
        verify_populates_tape,
        dflash_rollback_gdn_tape_from_env(),
    );
    let mut gdn_tape_opt = if use_tape_replay { gdn_tape } else { None };
    let trace_position = dflash_trace_position_from_env();
    let trace_this_position = trace_position == Some(position);

    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_verify_start = std::time::Instant::now();
    let kvarn_probe = if kvarn_rollback_probe_enabled() {
        Some((
            kvarn_probe_hashes(gpu, &target.kv_cache, 0),
            kvarn_probe_window_rows(gpu, &target.kv_cache),
        ))
    } else {
        None
    };
    let verify_out = verify_dflash_block(
        gpu,
        target,
        &block,
        position,
        hidden_rb.as_deref_mut(),
        gdn_tape_opt.as_deref_mut(),
        use_temp_sampling || host_path_active || trace_this_position, // full target logits needed for rejection sampling, RP, n-gram block, or trace
        verify_scratch,
    )?;

    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_verify_end = std::time::Instant::now();

    // ── 7. Acceptance ──────────────────────────────────────────────────
    //
    // Greedy path: longest prefix where block[i+1] == argmax_per_pos[i].
    //   bonus = argmax_per_pos[accept_len].
    //
    // Rejection-sampling path (temp > 0):
    //   For each i in 0..B-1:
    //     t = block[i+1] (draft sampled this at position start+i+1)
    //     p_d = draft_softmax[i][t]
    //     p_t = target_softmax[i][t]  (softmax of verify logits row i, same temp)
    //     u = rng
    //     accept if u * p_d < p_t
    //     else: rejected → bonus = sample from (p_target - p_draft)+
    //   If all accepted → bonus = sample from target_softmax[B-1].
    let mut accept_len = 0usize;
    let bonus_token;
    if use_temp_sampling {
        let tgt_logits = &verify_out.logits_per_pos;
        debug_assert_eq!(tgt_logits.len(), b * vocab);
        debug_assert_eq!(draft_softmaxes.len(), b - 1);
        let mut target_probs = Vec::with_capacity(vocab);
        let mut rejected_bonus: Option<u32> = None;
        // CACTUS (Hao & Mou 2026, arXiv:2604.04987 Corollary 5) relaxes the
        // Leviathan acceptance ratio by a KL-bounded bump √(2δ·q·(1−q)),
        // trading controlled divergence from the verifier for higher τ.
        // δ==0 reduces to vanilla SpS. Paper's strongest setting is δ=1.0.
        let use_cactus = cactus_delta > 0.0;
        for i in 0..b - 1 {
            softmax_temp_into(
                &tgt_logits[i * vocab..(i + 1) * vocab],
                temp,
                &mut target_probs,
            );
            let t = block[i + 1] as usize;
            let p_d = draft_probs_at_drafted[i].max(f32::MIN_POSITIVE);
            let p_t = target_probs[t];
            // Bumped acceptance probability: γ* = min(p_t + √(2·δ·p_t·(1−p_t)), 1).
            // When δ==0 → γ* = p_t (standard Leviathan & Chen 2023).
            let accept_prob = if use_cactus {
                let bump = (2.0 * cactus_delta * p_t * (1.0 - p_t)).max(0.0).sqrt();
                (p_t + bump).min(1.0)
            } else {
                p_t
            };
            let u = xorshift_next_unit(rng_state);
            if u * p_d <= accept_prob {
                accept_len += 1;
            } else {
                // Rejected — sample bonus from the CACTUS-revised target h
                // (§2.3, Theorem 2), not raw q. h is built in-place over
                // target_probs (loop breaks right after, so no reuse):
                //   h(t)   = γ*
                //   h(i≠t) = (1−γ*)/(1−q(t)) · q(i)
                if use_cactus {
                    let qn = p_t.clamp(0.0, 1.0);
                    let gamma_star = accept_prob;
                    if qn >= 1.0 - 1e-6 {
                        // Degenerate: q is (near) one-hot on t; h is one-hot on t too.
                        for v in target_probs.iter_mut() {
                            *v = 0.0;
                        }
                        target_probs[t] = 1.0;
                    } else {
                        let scale = (1.0 - gamma_star) / (1.0 - qn);
                        for (j, v) in target_probs.iter_mut().enumerate() {
                            *v = if j == t { gamma_star } else { scale * *v };
                        }
                    }
                }
                let u2 = xorshift_next_unit(rng_state);
                rejected_bonus = Some(sample_residual(&target_probs, &draft_softmaxes[i], u2));
                break;
            }
        }
        bonus_token = if let Some(b) = rejected_bonus {
            b
        } else {
            // All accepted: sample from target_softmax at position B-1.
            let i = b - 1;
            softmax_temp_into(
                &tgt_logits[i * vocab..(i + 1) * vocab],
                temp,
                &mut target_probs,
            );
            let u = xorshift_next_unit(rng_state);
            sample_categorical(&target_probs, u)
        };
    } else {
        // Greedy path. If RP or n-gram-block is active, re-derive argmax per
        // row after applying penalties to the full target logits (requires
        // want_full_logits). `prev_committed` carries the emitted history
        // used as the penalty / block window.
        let argmax_per_pos: std::borrow::Cow<'_, [u32]> = if host_path_active {
            let tgt_logits = &verify_out.logits_per_pos;
            debug_assert_eq!(tgt_logits.len(), b * vocab);
            let mut out: Vec<u32> = Vec::with_capacity(b);
            let mut row = vec![0f32; vocab];
            for i in 0..b {
                row.copy_from_slice(&tgt_logits[i * vocab..(i + 1) * vocab]);
                if rp_active {
                    sampler::apply_repeat_penalty(
                        &mut row,
                        prev_committed,
                        repeat_window,
                        repeat_penalty,
                    );
                }
                if ngram_block_active {
                    sampler::apply_ngram_block(&mut row, prev_committed);
                }
                out.push(argmax_u32(&row));
            }
            std::borrow::Cow::Owned(out)
        } else {
            std::borrow::Cow::Borrowed(verify_out.argmax_per_pos.as_slice())
        };
        for i in 0..b - 1 {
            if argmax_per_pos[i] == block[i + 1] {
                accept_len += 1;
            } else {
                break;
            }
        }
        bonus_token = argmax_per_pos[accept_len];
    }
    if trace_this_position {
        let expected = dflash_trace_expected_token_from_env();
        let logits_present = verify_out.logits_per_pos.len() >= vocab;
        if logits_present {
            let row = &verify_out.logits_per_pos[..vocab];
            let mut top: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            top.truncate(5);
            let expected_logit = expected.and_then(|tok| row.get(tok).copied());
            eprintln!(
                "[trace-verify] pos={} B={} seed={} block1={:?} accepted={} bonus={} expected={:?} expected_logit={:?} bonus_logit={:?} top5={:?}",
                position,
                b,
                seed_token,
                block.get(1).copied(),
                accept_len,
                bonus_token,
                expected,
                expected_logit,
                row.get(bonus_token as usize).copied(),
                top,
            );
        } else {
            eprintln!(
                "[trace-verify] pos={} B={} seed={} block1={:?} accepted={} bonus={} expected={:?} logits=unavailable",
                position,
                b,
                seed_token,
                block.get(1).copied(),
                accept_len,
                bonus_token,
                expected,
            );
        }
    }

    // ── 7b. Seed-prediction oracle (Task #93 Phase B) ───────────────────
    // Three position-based proxies for the next cycle's `seed_token`
    // (= this cycle's `bonus_token`). See comment at top of file for the
    // reasoning — the PRD's "naive argmax at rejection boundary" proxy is
    // 0 % by construction (the accept loop broke precisely there), which
    // we measure as REJ_MATCH to document the dead-end. TAIL_MATCH and
    // ANYPOS_MATCH are the actually-usable ceilings.
    let rej_proxy: Option<u32> = if accept_len + 1 < b {
        Some(drafted[accept_len + 1])
    } else {
        None
    };
    let tail_proxy: u32 = drafted[b - 1];
    let anypos_hit: bool = drafted[1..b].iter().any(|&t| t == bonus_token);
    let rej_hit: bool = rej_proxy == Some(bonus_token);
    let tail_hit: bool = tail_proxy == bonus_token;
    // P6: seed-oracle telemetry now flows structured into the unified
    // spec-decode `done` ext (`seed_oracle` block) via the per-request
    // accumulator; the former env-gated per-cycle `eprintln!` stderr surface
    // (HIPFIRE_DFLASH_SEED_ORACLE) is retired.
    record_seed_oracle(
        accept_len,
        rej_hit,
        tail_hit,
        anypos_hit,
        rej_proxy.is_none(),
    );

    // ── 8. Committed sequence ───────────────────────────────────────────
    // committed[0] is the seed_token (already emitted by prev iter). The
    // caller's output stream appends committed[1..]. We include seed in
    // committed because target KV/state must be at position seed+accept_len+1
    // after this step.
    let mut committed: Vec<u32> = Vec::with_capacity(accept_len + 2);
    committed.push(seed_token);
    for i in 0..accept_len {
        committed.push(drafted[i + 1]);
    }
    committed.push(bonus_token);
    let committed_count = committed.len();
    debug_assert_eq!(committed_count, accept_len + 2);

    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_accept_end = std::time::Instant::now();

    // ── 9. Append accepted target hidden rows to target_hidden_host ─────
    // Verify wrote B rows into hidden_rb. We keep the first accept_len+1
    // (= committed_count - 1) because the last committed token (bonus) is
    // ALREADY reflected in target state + will get its hidden captured on
    // the NEXT verify when it's forwarded as block[0].
    //
    // Wait: bonus_token is placed at position `position + accept_len + 1`.
    // Its hidden was captured at ring slot (verify start + accept_len),
    // which corresponds to the B-th verify forward position = position +
    // accept_len. That's the bonus position if we identify it correctly.
    //
    // Actually every verify position writes one hidden row. Position i of
    // the B-verify corresponds to absolute position `position + i`, so:
    //   block[0] hidden captured at ring slot (head - B + 0) → pos=position
    //   block[1] hidden captured at ring slot (head - B + 1) → pos=position+1
    //   ...
    //   block[accept_len] hidden captured → pos=position+accept_len (THIS is the last committed before bonus)
    //   block[accept_len+1] hidden captured → pos=position+accept_len+1 (this would be bonus; but target's prediction at that slot is what drove the bonus choice)
    //
    // The bonus token is what target WOULD predict at position+accept_len+1
    // given the B-verify input. Its hidden was NOT captured at that
    // position — the hidden at that slot is for `block[accept_len+1]`, a
    // REJECTED draft token's target forward. We can't use that hidden for
    // the committed bonus token.
    //
    // Resolution: DON'T append bonus-token hidden here. Next iter's
    // verify will forward the bonus token at its position (position +
    // committed_count - 1) as its new block[0], capturing proper hidden
    // and target state there. Committed_count - 1 rows appended here
    // covers positions [position..position + committed_count - 2] =
    // [position..position + accept_len]. Bonus at position+accept_len+1
    // sits in no-man's land — its hidden will materialize on next iter.
    //
    // This matches the reference's `target_hidden = ...[:, :accept_len+1, :]`
    // pattern which slices the verify's hidden output to accept_len+1
    // rows — NOT accept_len+2.
    let rows_to_keep = accept_len + 1;
    // Staging the verify's hidden rows exists ONLY to feed the next drafter
    // cycle: it scatters into `draft_scratch.target_hidden` and keeps
    // `draft_forward`'s upload tracker in sync. With no drafter nothing ever
    // reads it, so the download, the scatter and the bookkeeping are all dead
    // work — skip them, and `hidden_rb` is None here anyway.
    if let (Some(hidden_rb), Some(draft_scratch)) =
        (hidden_rb.as_deref_mut(), draft_scratch.as_deref_mut())
    {
        if ctx_slice.is_some() {
            // ctx_slice path: CPU shadow still required for the window slice.
            let hidden_block = download_hidden_block(gpu, hidden_rb, b)?;
            target_hidden_host.extend_from_slice(&hidden_block[..rows_to_keep * ne * h]);
        } else {
            // Fast path: scatter straight from hidden_rb into draft scratch on GPU.
            // No D2H, no CPU reshape, no next-cycle H2D.
            //
            // Verify just wrote B slots to hidden_rb; we want the first
            // `rows_to_keep` (= accept+1) of those. Pass block_size=b so the
            // scatter function aligns to the verify-block origin, not the
            // ring tail.
            scatter_hidden_block_to_interleaved(
                gpu,
                hidden_rb,
                &draft_scratch.target_hidden,
                position,
                b,
                rows_to_keep,
            )?;
            // Keep draft_forward's incremental-upload tracker in sync so any future
            // ctx_slice=Some call in the same session doesn't try to re-upload what
            // GPU already has; and so the assertion-in-draft path stays coherent.
            draft_scratch.uploaded_target_hidden_rows = position + rows_to_keep;
            // Track the absolute positions of the rows we just appended. These are
            // the logical positions `position..position+rows_to_keep` plus the
            // current target KV compact_offset (zero pre-eviction; non-zero after).
            // Used by the next cycle's `positions_k` construction.
            let co = target.kv_cache.compact_offset as i32;
            for p in 0..rows_to_keep {
                draft_scratch
                    .target_hidden_abs_positions
                    .push(position as i32 + p as i32 + co);
            }
        }
    }

    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_scatter_end = std::time::Instant::now();

    // ── 10. Rewind DeltaNet + replay committed tokens ────────────────────
    // After verify, target state reflects B forwards. We need it to reflect
    // `committed_count - 1 = accept_len + 1` forwards (the seed + accepted
    // draft tokens). The bonus token is NOT replayed — it will be
    // block[0] of the next iter. This keeps the invariant that before each
    // verify, target state is at position `start` (= pre-verify position).
    let verify_complete_rollback = rows_to_keep == b;
    // Checkpoint rollback: the verify forward already wrote the DeltaNet state
    // after every token, so rewinding is a COPY of slot `accept_len` — no
    // rewind-to-pre-verify and no replay. Exact by construction: these are the
    // bytes verify itself produced, which is why this needs no parity gate the
    // way the GDN-tape path does.
    //
    // ⚠️ These conditions MUST mirror the WRITE site in
    // `prefill_lowered.rs`, which passes the snapshot buffers only from the
    // FP32 non-chunk arm. The Q8 state path runs a different GDN kernel, and
    // the chunkwise arm resolves tokens together — NEITHER writes checkpoints,
    // so restoring under them would copy never-written buffers and silently
    // corrupt DeltaNet state. Non-empty slots are not evidence of a write.
    let checkpoint_rollback = !verify_complete_rollback
        && dflash_checkpoint_rollback_from_env()
        && matches!(target.dn_state.quant, qwen35::StateQuant::FP32)
        && !hipfire_rdna::gdn_chunk::chunk_enabled()
        && verify_scratch.prefill_batch.as_ref().is_some_and(|p| {
            // ⚠️ ALLOCATION IS NOT PROOF OF WRITING. Two batched GDN paths
            // exist and only `prefill_lowered.rs` writes snapshots; serving's
            // verify takes the ROUTED path in `prefill_batch.rs`, which does
            // not. Restoring from unwritten slots copies ZEROS over live
            // DeltaNet state — measured tau 1.595 -> 0.056 through the daemon.
            // Require the writer to have marked exactly this block size.
            !p.dn_ckpt_tape.is_empty()
                && !p.dn_conv_snapshots.is_empty()
                && p.dn_snapshots_written
                    .load(std::sync::atomic::Ordering::Relaxed)
                    == b
        });
    if checkpoint_rollback {
        // One-shot, like the hand-path warning in decode_layers.rs. Without it
        // there is no way to tell from outside whether this path ENGAGED: a
        // gate can pass with the flag on simply because no block was ever
        // rejected (`verify_complete_rollback`), which looks like coverage and
        // is not.
        static ANNOUNCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ANNOUNCED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "[dflash] checkpoint rollback ENGAGED (b={b} accept={accept_len}) —                  DeltaNet restored from per-token slots, replay skipped"
            );
        }
        let pbs = verify_scratch.prefill_batch.as_ref().unwrap();
        // S: replay the first accept_len+1 rank-1 updates from the pre-verify
        // snapshot (`target_snap`, saved above for every b > 1) using verify's
        // own tape. Exact: same factors, same expression, same fp contraction.
        let n_heads = target.config.linear_num_value_heads;
        let head_dim = target.config.linear_key_head_dim;
        for (layer_idx, s_dst) in target.dn_state.s_matrices.iter().enumerate() {
            gpu.gated_delta_net_f32_ckpt_restore(
                &target_snap.s_matrix_bufs[layer_idx],
                s_dst,
                &pbs.dn_ckpt_tape[layer_idx],
                b,
                n_heads,
                head_dim,
                accept_len + 1,
            )?;
        }
        // Conv rings: copy slot accept_len. Slot stride is the TENSOR's byte
        // size, never `buf.size()`: the pool rounds buffers up to a size bucket
        // (35B conv state: 98304 B in a 131072 B bucket) while the kernel packs
        // slots at the tensor size.
        for (layer_idx, c_dst) in target.dn_state.conv_states.iter().enumerate() {
            let per_slot = c_dst.byte_size();
            gpu.hip.memcpy_dtod_at(
                &c_dst.buf,
                0,
                &pbs.dn_conv_snapshots[layer_idx].buf,
                accept_len * per_slot,
                per_slot,
            )?;
        }
    } else if !verify_complete_rollback {
        target_snap.restore_to(&mut target.dn_state, gpu)?;
    }

    if phase_on {
        gpu.hip.device_synchronize()?;
    }
    let t_restore_end = std::time::Instant::now();
    // Tape-replay path (0.1.7 perf): if a GdnTape was captured during verify,
    // replay the GatedDeltaNet recurrence for (accept+1) steps using the
    // recorded (q, k, v, α, β) tuples — no full-target re-run needed. The
    // FullAttention layers don't need explicit rewind because the next
    // verify (starting at position + accept + 1) will overwrite their KV
    // cache slots [position + accept + 1 .. position + accept + 1 + B),
    // which subsumes the previously-written [position..position + B) range.
    //
    // Fallback (no tape): batched forward_prefill_batch over (accept+1)
    // tokens, same as the prior version — re-runs the full target but one
    // batched call instead of (accept+1) sequential decodes.
    // Conservative default while proving rollback parity: replay committed
    // tokens through the same serial target path as AR. Fast GDN-tape replay
    // remains diagnostic-only because one-step production replay and
    // multi-step fast tape rows still lack parity.
    let force_serial_rollback = dflash_force_serial_rollback_replay(
        dflash_force_serial_rollback_replay_from_env(),
        gdn_tape_opt.is_some(),
        dflash_rollback_batched_prefill_from_env(),
    );
    let rollback_replay = if verify_complete_rollback {
        SpecRollbackReplayKind::VerifyComplete
    } else if checkpoint_rollback {
        // State is already at token `accept_len`; nothing to replay.
        SpecRollbackReplayKind::Checkpoint
    } else if dflash_prefix_verify_rollback_replay_from_env() && gdn_tape_opt.is_some() {
        let replay_tokens = &committed[..accept_len + 1];
        let mut prefix_tape = GdnTape::new_for_config(gpu, &target.config, replay_tokens.len())?;
        let hidden_ring_marks = hidden_rb.as_deref().map(|rb| (rb.head, rb.written));
        target_snap.restore_to(&mut target.dn_state, gpu)?;
        // Keep this replacement-candidate diagnostic from testing graph replay
        // state; the normal dense DFlash verify path still defaults graph-on.
        let _prefix_verify = verify_dflash_block_with_graph_policy(
            gpu,
            target,
            replay_tokens,
            position,
            hidden_rb.as_deref_mut(),
            Some(&mut prefix_tape),
            false,
            VerifyGraphPolicy::Disabled,
            verify_scratch,
        )?;
        // Prefix-verify rollback captures a replacement GDN tape after the
        // accepted rows were already scattered into the draft hidden cache.
        // Keep that diagnostic verify from shifting the ring cursor observed
        // by later DFlash cycles.
        if let (Some(rb), Some((head, written))) = (hidden_rb.as_deref_mut(), hidden_ring_marks) {
            rb.head = head;
            rb.written = written;
        }
        target_snap.restore_to(&mut target.dn_state, gpu)?;
        prefix_tape.replay_gdn(
            gpu,
            &target.weights,
            &target.config,
            &mut target.dn_state,
            replay_tokens.len(),
        )?;
        prefix_tape.free_gpu(gpu);
        SpecRollbackReplayKind::PrefixVerify
    } else if dflash_serial_tape_rollback_replay_from_env()
        && gdn_tape_opt.is_some()
        // gfx115x serial-tape replay can corrupt DeltaNet state and feed NaNs
        // into the next verifier cycle; use the conservative replay path here.
        && !gpu.arch_caps.is_rdna3p5()
    {
        let replay_tokens = &committed[..accept_len + 1];
        let serial_frame_start = gpu.debug_gdn_requant_frame();
        // Free the top-level rollback scratch (serial_tape / serial_result /
        // production_result) on EVERY path. `free_gpu` takes `self`, and the
        // diagnostic-heavy body below has many `?` sites; any GPU error (which
        // fires during a wedge cascade) would otherwise leak them. Hoist to
        // Option, run the fallible body in a closure, free after. (The nested
        // compare scratch is env-gated off by default and not covered here.)
        let mut serial_tape: Option<GdnTape> = None;
        let mut serial_result: Option<DeltaNetSnapshot> = None;
        let mut production_result: Option<DeltaNetSnapshot> = None;
        let serial_tape_rollback: HipResult<()> = (|| {
            let serial_tape = serial_tape.insert(GdnTape::new_for_config(
                gpu,
                &target.config,
                replay_tokens.len(),
            )?);
            // Tape row 0 = absolute sequence position `position` (issue #17).
            serial_tape.set_base_position(position);
            for (i, &tok) in replay_tokens.iter().enumerate() {
                qwen35::forward_scratch_capture_gdn_tape(
                    gpu,
                    &target.weights,
                    &target.config,
                    tok,
                    position + i,
                    &mut target.kv_cache,
                    &mut target.dn_state,
                    &target.scratch,
                    &mut *serial_tape,
                    i,
                )?;
            }
            let serial_result =
                serial_result.insert(DeltaNetSnapshot::new_for(gpu, &target.dn_state)?);
            serial_result.save_from(&target.dn_state, gpu)?;
            let serial_frame_end = gpu.debug_gdn_requant_frame();
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            gpu.debug_set_gdn_requant_frame(serial_frame_start);
            let serial_tape_attn_out_diff = serial_tape
                .replay_gdn_fused_gate_conv_token_major_for_compare(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    replay_tokens.len(),
                )?;
            let serial_tape_replay_frame_end = gpu.debug_gdn_requant_frame();
            gpu.debug_set_gdn_requant_frame(serial_frame_end);
            match serial_tape_attn_out_diff {
            Some((step, diff)) => {
                let context = format!(
                    "{}{}",
                    rollback_input_diff_context(&target.config, &*serial_tape, &diff, position),
                    rollback_frame_order_context(
                        &*serial_tape,
                        &diff,
                        serial_frame_start,
                        replay_tokens.len(),
                    ),
                );
                eprintln!(
                    "[dflash-rollback-fast-token-major-serial-tape-attn-out-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                    position,
                    accept_len,
                    replay_tokens.len(),
                    step,
                    diff.family,
                    diff.index,
                    diff.bytes,
                    diff.differing_bytes,
                    diff.first_offset,
                    diff.actual_byte,
                    diff.expected_byte,
                    context,
                );
            }
            None => eprintln!(
                "[dflash-rollback-fast-token-major-serial-tape-attn-out-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                position,
                accept_len,
                replay_tokens.len(),
            ),
        }
            eprintln!(
            "[dflash-rollback-fast-token-major-serial-tape-frame-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 serial_start={} serial_end={} replay_end={}",
            position,
            accept_len,
            replay_tokens.len(),
            serial_frame_start,
            serial_frame_end,
            serial_tape_replay_frame_end,
        );
            let production_result =
                production_result.insert(DeltaNetSnapshot::new_for(gpu, &target.dn_state)?);
            production_result.save_from(&target.dn_state, gpu)?;
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &*serial_result)? {
            Some(diff) => {
                let context = rollback_snapshot_diff_context(&diff);
                eprintln!(
                    "[dflash-rollback-serial-tape-state-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} serial_tape_byte={}{}",
                    position,
                    accept_len,
                    replay_tokens.len(),
                    diff.family,
                    diff.index,
                    diff.bytes,
                    diff.differing_bytes,
                    diff.first_offset,
                    diff.expected_byte,
                    diff.actual_byte,
                    context,
                );
            }
            None => eprintln!(
                "[dflash-rollback-serial-tape-state-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                position,
                accept_len,
                replay_tokens.len(),
            ),
        }
            if let Some(tape) = gdn_tape_opt.as_deref() {
                if dflash_compare_rollback_replay_from_env()
                    && (trace_position.is_none() || trace_this_position)
                {
                    match serial_tape.compare_captured_inputs_to(gpu, tape, replay_tokens.len())? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-input-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-input-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    match serial_tape.compare_x_inputs_to(gpu, tape, replay_tokens.len())? {
                    Some(diff) => {
                        let context =
                            rollback_input_diff_context(&target.config, tape, &diff, position);
                        eprintln!(
                            "[dflash-rollback-x-in-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} verify_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-x-in-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    match serial_tape.compare_hidden_boundaries_to(gpu, tape, replay_tokens.len())? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-hidden-boundary-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} verify_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-hidden-boundary-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    match serial_tape.compare_wo_projection_deltas_to(gpu, tape, replay_tokens.len())? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-wo-delta-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} verify_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-wo-delta-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    let (qkvza_layer, qkvza_route_compare) = serial_tape
                        .compare_first_batched_qkvza_from_captured_x_to_serial(
                            gpu,
                            &target.weights,
                            replay_tokens.len(),
                        )?;
                    match qkvza_route_compare {
                    QkvzaRouteCompare::Mismatch(diff) => {
                        let context = rollback_input_diff_context(
                            &target.config,
                            &serial_tape,
                            &diff,
                            position,
                        );
                        eprintln!(
                            "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 layer={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} batched_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            qkvza_layer,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    QkvzaRouteCompare::Match => eprintln!(
                        "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 layer={} match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                        qkvza_layer,
                    ),
                    QkvzaRouteCompare::Unsupported(reason) => eprintln!(
                        "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 layer={} unsupported reason={}",
                        position,
                        accept_len,
                        replay_tokens.len(),
                        qkvza_layer,
                        reason,
                    ),
                }
                    match serial_tape.compare_gdn_inputs_layer_to(gpu, tape, 0, replay_tokens.len())? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-la0-gdn-input-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-la0-gdn-input-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    match serial_tape.compare_gdn_inputs_to(gpu, tape, replay_tokens.len())? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-gdn-input-all-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-gdn-input-all-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }

                    target_snap.restore_to(&mut target.dn_state, gpu)?;
                    gpu.debug_set_gdn_requant_frame(serial_frame_start);
                    let fast_token_major_attn_out_diff = tape
                        .replay_gdn_fused_gate_conv_token_major_for_compare(
                            gpu,
                            &target.weights,
                            &target.config,
                            &mut target.dn_state,
                            replay_tokens.len(),
                        )?;
                    let fast_token_major_frame_end = gpu.debug_gdn_requant_frame();
                    eprintln!(
                    "[dflash-rollback-fast-token-major-frame-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 serial_start={} serial_end={} replay_end={}",
                    position,
                    accept_len,
                    replay_tokens.len(),
                    serial_frame_start,
                    serial_frame_end,
                    fast_token_major_frame_end,
                );
                    gpu.debug_set_gdn_requant_frame(serial_frame_end);
                    match fast_token_major_attn_out_diff {
                    Some((step, diff)) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-fast-token-major-attn-out-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            step,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-attn-out-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    match compare_delta_net_state_to_snapshot(
                        gpu,
                        &target.dn_state,
                        &*serial_result,
                    )? {
                        Some(diff) => {
                            let context = rollback_snapshot_diff_context(&diff);
                            eprintln!(
                            "[dflash-rollback-fast-token-major-serial-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                            eprintln!(
                            "[dflash-rollback-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                        }
                        None => {
                            eprintln!(
                            "[dflash-rollback-fast-token-major-serial-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                            position,
                            accept_len,
                            replay_tokens.len(),
                        );
                            eprintln!(
                            "[dflash-rollback-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                            position,
                            accept_len,
                            replay_tokens.len(),
                        );
                        }
                    }
                    match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &production_result)?
                {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-fast-token-major-vs-production-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} fast_token_major_byte={} production_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-vs-production-compare] pos={} accepted={} replay_steps={} serial_tape_live=1 match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    let mut fast_replay_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
                    fast_replay_result.save_from(&target.dn_state, gpu)?;
                    target_snap.restore_to(&mut target.dn_state, gpu)?;
                    gpu.debug_set_gdn_requant_frame(serial_frame_start);
                    let layer_major_attn_out_diff = tape
                        .replay_gdn_fused_gate_conv_token_major_layer_major_frames_for_compare(
                            gpu,
                            &target.weights,
                            &target.config,
                            &mut target.dn_state,
                            replay_tokens.len(),
                            serial_frame_start,
                        )?;
                    let layer_major_frame_end = gpu.debug_gdn_requant_frame();
                    eprintln!(
                    "[dflash-rollback-fast-token-major-layer-major-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} replay_end={}",
                    position,
                    accept_len,
                    replay_tokens.len(),
                    serial_frame_start,
                    serial_frame_end,
                    layer_major_frame_end,
                );
                    gpu.debug_set_gdn_requant_frame(serial_frame_end);
                    match layer_major_attn_out_diff {
                    Some((step, diff)) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(
                                tape,
                                &diff,
                                serial_frame_start,
                                replay_tokens.len(),
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-fast-token-major-layer-major-frame-attn-out-compare] pos={} accepted={} replay_steps={} step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            step,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-layer-major-frame-attn-out-compare] pos={} accepted={} replay_steps={} match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &*serial_result)? {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-fast-token-major-layer-major-frame-serial-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                            position,
                            accept_len,
                            replay_tokens.len(),
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-layer-major-frame-serial-compare] pos={} accepted={} replay_steps={} match",
                        position,
                        accept_len,
                        replay_tokens.len(),
                    ),
                }
                    let serial_accepted_kv_rows = KvCacheRowsSnapshot::new_for(
                        gpu,
                        &target.kv_cache,
                        position,
                        replay_tokens.len(),
                    )?;
                    let logit_compare_steps = dflash_rollback_logit_compare_steps_from_env();
                    let bonus_position = position + accept_len + 1;
                    let kv_rows = KvCacheRowsSnapshot::new_for(
                        gpu,
                        &target.kv_cache,
                        bonus_position,
                        logit_compare_steps,
                    )?;
                    let mut serial_logit_rows = Vec::with_capacity(logit_compare_steps);
                    let mut compare_token = bonus_token;
                    serial_result.restore_to(&mut target.dn_state, gpu)?;
                    serial_accepted_kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                    kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                    gpu.debug_set_gdn_requant_frame(serial_frame_end);
                    for step in 0..logit_compare_steps {
                        let step_position = bonus_position + step;
                        qwen35::forward_scratch(
                            gpu,
                            &target.weights,
                            &target.config,
                            compare_token,
                            step_position,
                            &mut target.kv_cache,
                            &mut target.dn_state,
                            &target.scratch,
                        )?;
                        let serial_logits = gpu.download_f32(&target.scratch.logits)?;
                        let (
                            serial_argmax,
                            serial_argmax_logit,
                            serial_runner_up_logit,
                            serial_argmax_margin,
                        ) = argmax_u32_with_margin(&serial_logits);
                        serial_logit_rows.push((
                            compare_token,
                            step_position,
                            serial_argmax,
                            serial_argmax_logit,
                            serial_runner_up_logit,
                            serial_argmax_margin,
                            serial_logits,
                        ));
                        compare_token = serial_argmax;
                    }

                    fast_replay_result.restore_to(&mut target.dn_state, gpu)?;
                    serial_accepted_kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                    kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                    gpu.debug_set_gdn_requant_frame(serial_frame_end);
                    for (
                        step,
                        (
                            step_token,
                            step_position,
                            serial_argmax,
                            serial_argmax_logit,
                            serial_runner_up_logit,
                            serial_argmax_margin,
                            serial_logits,
                        ),
                    ) in serial_logit_rows.iter().enumerate()
                    {
                        qwen35::forward_scratch(
                            gpu,
                            &target.weights,
                            &target.config,
                            *step_token,
                            *step_position,
                            &mut target.kv_cache,
                            &mut target.dn_state,
                            &target.scratch,
                        )?;
                        let fast_logits = gpu.download_f32(&target.scratch.logits)?;
                        let logit_stats = logit_diff_stats(&fast_logits, serial_logits);
                        let fast_argmax = argmax_u32(&fast_logits);
                        let token_idx = *step_token as usize;
                        let serial_token_logit =
                            serial_logits.get(token_idx).copied().unwrap_or(f32::NAN);
                        let fast_token_logit =
                            fast_logits.get(token_idx).copied().unwrap_or(f32::NAN);
                        eprintln!(
                        "[dflash-rollback-next-logit-compare] pos={} step={} compare_steps={} token_pos={} token={} serial_argmax={} fast_argmax={} serial_token_logit={:.8e} fast_token_logit={:.8e} f32_words={} f32_bit_diff_words={} max_abs={:.8e} mean_abs={:.8e} max_rel={:.8e} serial_argmax_logit={:.8e} serial_runner_up_logit={:.8e} serial_argmax_margin={:.8e}",
                        position,
                        step,
                        logit_compare_steps,
                        step_position,
                        step_token,
                        serial_argmax,
                        fast_argmax,
                        serial_token_logit,
                        fast_token_logit,
                        logit_stats.words,
                        logit_stats.bit_different_words,
                        logit_stats.max_abs,
                        logit_stats.mean_abs,
                        logit_stats.max_rel,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                    );
                    }
                    fast_replay_result.free_gpu(gpu);
                    serial_accepted_kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                    kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                    serial_accepted_kv_rows.free_gpu(gpu);
                    kv_rows.free_gpu(gpu);
                    gpu.debug_set_gdn_requant_frame(serial_frame_end);
                    production_result.restore_to(&mut target.dn_state, gpu)?;
                }
            }
            Ok(())
        })();
        // Free whatever the closure managed to allocate (Some only for the
        // objects that were reached before any error), on both the Ok and Err
        // paths, then propagate the error.
        if let Some(t) = serial_tape {
            t.free_gpu(gpu);
        }
        if let Some(s) = serial_result {
            s.free_gpu(gpu);
        }
        if let Some(p) = production_result {
            p.free_gpu(gpu);
        }
        serial_tape_rollback?;
        SpecRollbackReplayKind::SerialTape
    } else if force_serial_rollback {
        let serial_frame_start = gpu.debug_gdn_requant_frame();
        for (i, &tok) in committed[..accept_len + 1].iter().enumerate() {
            // `_no_logits`: replay exists only to walk dn_state + kv_cache
            // forward over tokens that are ALREADY committed. Nothing reads
            // `scratch.logits` afterwards -- the compare diagnostic below runs
            // its own logits-producing forward. The lm_head is vocab-wide and
            // costs ~1.2 ms/token on Qwen3.5-35B-A3B (rocprofv3), so the
            // logits-producing variant burned that per replayed token.
            qwen35::forward_scratch_no_logits(
                gpu,
                &target.weights,
                &target.config,
                tok,
                position + i,
                &mut target.kv_cache,
                &mut target.dn_state,
                &target.scratch,
            )?;
        }
        let serial_frame_end = gpu.debug_gdn_requant_frame();
        if let Some(tape) = gdn_tape_opt.as_deref() {
            if dflash_compare_rollback_replay_from_env()
                && (trace_position.is_none() || trace_this_position)
            {
                let mut serial_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
                serial_result.save_from(&target.dn_state, gpu)?;
                let serial_accepted_kv_rows =
                    KvCacheRowsSnapshot::new_for(gpu, &target.kv_cache, position, accept_len + 1)?;

                target_snap.restore_to(&mut target.dn_state, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_start);
                let mut prefill_tape =
                    GdnTape::new_for_config(gpu, &target.config, accept_len + 1)?;
                // Tape row 0 = absolute sequence position `position` (issue #17).
                prefill_tape.set_base_position(position);
                qwen35::forward_prefill_batch_force_q8_gdn_per_token(
                    gpu,
                    &target.weights,
                    &target.config,
                    &committed[..accept_len + 1],
                    position,
                    &mut target.kv_cache,
                    &mut target.dn_state,
                    &target.scratch,
                    None,
                    None,
                    Some(&mut prefill_tape),
                    None,
                )?;
                let prefill_frame_end = gpu.debug_gdn_requant_frame();
                let mut prefill_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
                prefill_result.save_from(&target.dn_state, gpu)?;
                let prefill_accepted_kv_rows =
                    KvCacheRowsSnapshot::new_for(gpu, &target.kv_cache, position, accept_len + 1)?;

                eprintln!(
                    "[dflash-rollback-prefill-frame-compare] pos={} accepted={} replay_steps={} forced_serial=1 serial_start={} serial_end={} prefill_end={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    serial_frame_start,
                    serial_frame_end,
                    prefill_frame_end,
                );
                gpu.debug_set_gdn_requant_frame(prefill_frame_end);
                match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)?
                {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-prefill-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} prefill_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-prefill-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                serial_result.restore_to(&mut target.dn_state, gpu)?;

                target_snap.restore_to(&mut target.dn_state, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_start);
                let mut serial_tape = GdnTape::new_for_config(gpu, &target.config, accept_len + 1)?;
                // Tape row 0 = absolute sequence position `position` (issue #17).
                serial_tape.set_base_position(position);
                let mut serial_prefix_result: Option<DeltaNetSnapshot> = None;
                for (i, &tok) in committed[..accept_len + 1].iter().enumerate() {
                    qwen35::forward_scratch_capture_gdn_tape(
                        gpu,
                        &target.weights,
                        &target.config,
                        tok,
                        position + i,
                        &mut target.kv_cache,
                        &mut target.dn_state,
                        &target.scratch,
                        &mut serial_tape,
                        i,
                    )?;
                    if i == 0 {
                        let mut prefix_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
                        prefix_result.save_from(&target.dn_state, gpu)?;
                        serial_prefix_result = Some(prefix_result);
                    }
                }
                let serial_capture_frame_end = gpu.debug_gdn_requant_frame();
                eprintln!(
                    "[dflash-rollback-forced-serial-input-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} capture_end={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    serial_frame_start,
                    serial_frame_end,
                    serial_capture_frame_end,
                );
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                target_snap.restore_to(&mut target.dn_state, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_start);
                let serial_tape_attn_out_diff = serial_tape
                    .replay_gdn_fused_gate_conv_token_major_for_compare(
                        gpu,
                        &target.weights,
                        &target.config,
                        &mut target.dn_state,
                        accept_len + 1,
                    )?;
                let serial_tape_replay_frame_end = gpu.debug_gdn_requant_frame();
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                match serial_tape_attn_out_diff {
                    Some((step, diff)) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, &serial_tape, &diff, position),
                            rollback_frame_order_context(
                                &serial_tape,
                                &diff,
                                serial_frame_start,
                                accept_len + 1,
                            ),
                        );
                        eprintln!(
                            "[dflash-rollback-fast-token-major-serial-tape-attn-out-compare] pos={} accepted={} replay_steps={} forced_serial=1 step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            step,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-serial-tape-attn-out-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                eprintln!(
                    "[dflash-rollback-fast-token-major-serial-tape-frame-compare] pos={} accepted={} replay_steps={} forced_serial=1 serial_start={} serial_end={} replay_end={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    serial_frame_start,
                    serial_frame_end,
                    serial_tape_replay_frame_end,
                );
                serial_result.restore_to(&mut target.dn_state, gpu)?;
                if let Some(prefix_result) = serial_prefix_result.as_ref() {
                    target_snap.restore_to(&mut target.dn_state, gpu)?;
                    gpu.debug_set_gdn_requant_frame(serial_frame_start);
                    tape.replay_gdn_token_major_for_state_compare(
                        gpu,
                        &target.weights,
                        &target.config,
                        &mut target.dn_state,
                        1,
                    )?;
                    let prefix_replay_frame_end = gpu.debug_gdn_requant_frame();
                    eprintln!(
                        "[dflash-rollback-fast-token-major-prefix-frame-compare] pos={} accepted={} replay_steps=1 forced_serial=1 serial_start={} serial_end={} replay_end={}",
                        position,
                        accept_len,
                        serial_frame_start,
                        serial_frame_start + 1,
                        prefix_replay_frame_end,
                    );
                    gpu.debug_set_gdn_requant_frame(serial_frame_end);
                    match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, prefix_result)?
                    {
                        Some(diff) => {
                            let context = rollback_snapshot_diff_context(&diff);
                            eprintln!(
                                "[dflash-rollback-fast-token-major-prefix-serial-compare] pos={} accepted={} replay_steps=1 forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                                position,
                                accept_len,
                                diff.family,
                                diff.index,
                                diff.bytes,
                                diff.differing_bytes,
                                diff.first_offset,
                                diff.expected_byte,
                                diff.actual_byte,
                                context,
                            );
                        }
                        None => eprintln!(
                            "[dflash-rollback-fast-token-major-prefix-serial-compare] pos={} accepted={} replay_steps=1 forced_serial=1 match",
                            position,
                            accept_len,
                        ),
                    }
                    match compare_delta_net_layer_to_snapshot(
                        gpu,
                        &target.dn_state,
                        prefix_result,
                        0,
                    )? {
                        Some(diff) => {
                            let context = rollback_snapshot_diff_context(&diff);
                            eprintln!(
                                "[dflash-rollback-fast-token-major-prefix-la0-serial-compare] pos={} accepted={} replay_steps=1 forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                                position,
                                accept_len,
                                diff.family,
                                diff.index,
                                diff.bytes,
                                diff.differing_bytes,
                                diff.first_offset,
                                diff.expected_byte,
                                diff.actual_byte,
                                context,
                            );
                        }
                        None => eprintln!(
                            "[dflash-rollback-fast-token-major-prefix-la0-serial-compare] pos={} accepted={} replay_steps=1 forced_serial=1 match",
                            position,
                            accept_len,
                        ),
                    }
                }
                match serial_tape.compare_captured_inputs_to(gpu, tape, accept_len + 1)? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                        );
                        eprintln!(
                            "[dflash-rollback-input-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-input-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                match serial_tape.compare_x_inputs_to(gpu, tape, accept_len + 1)? {
                    Some(diff) => {
                        let context =
                            rollback_input_diff_context(&target.config, tape, &diff, position);
                        eprintln!(
                            "[dflash-rollback-x-in-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} verify_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-x-in-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                match serial_tape.compare_hidden_boundaries_to(gpu, tape, accept_len + 1)? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                        );
                        eprintln!(
                            "[dflash-rollback-hidden-boundary-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} verify_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-hidden-boundary-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                match serial_tape.compare_wo_projection_deltas_to(gpu, tape, accept_len + 1)? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                        );
                        eprintln!(
                            "[dflash-rollback-wo-delta-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} verify_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-wo-delta-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                let (qkvza_layer, qkvza_route_compare) = serial_tape
                    .compare_first_batched_qkvza_from_captured_x_to_serial(
                        gpu,
                        &target.weights,
                        accept_len + 1,
                    )?;
                match qkvza_route_compare {
                    QkvzaRouteCompare::Mismatch(diff) => {
                        let context =
                            rollback_input_diff_context(&target.config, &serial_tape, &diff, position);
                        eprintln!(
                            "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} forced_serial=1 layer={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} batched_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            qkvza_layer,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    QkvzaRouteCompare::Match => eprintln!(
                        "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} forced_serial=1 layer={} match",
                        position,
                        accept_len,
                        accept_len + 1,
                        qkvza_layer,
                    ),
                    QkvzaRouteCompare::Unsupported(reason) => eprintln!(
                        "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} forced_serial=1 layer={} unsupported reason={}",
                        position,
                        accept_len,
                        accept_len + 1,
                        qkvza_layer,
                        reason,
                    ),
                }
                match serial_tape.compare_gdn_inputs_layer_to(gpu, tape, 0, accept_len + 1)? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                        );
                        eprintln!(
                            "[dflash-rollback-la0-gdn-input-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-la0-gdn-input-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                match serial_tape.compare_gdn_inputs_to(gpu, tape, accept_len + 1)? {
                    Some(diff) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                        );
                        eprintln!(
                            "[dflash-rollback-gdn-input-all-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-gdn-input-all-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }

                target_snap.restore_to(&mut target.dn_state, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_start);
                tape.replay_gdn(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    accept_len + 1,
                )?;
                let replay_frame_end = gpu.debug_gdn_requant_frame();
                eprintln!(
                    "[dflash-rollback-forced-serial-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} replay_end={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    serial_frame_start,
                    serial_frame_end,
                    replay_frame_end,
                );
                gpu.debug_set_gdn_requant_frame(serial_frame_end);

                match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)? {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                let mut fast_replay_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
                fast_replay_result.save_from(&target.dn_state, gpu)?;

                for (repair_source_name, repair_source_tape) in
                    [("verify", tape), ("serial", &serial_tape)]
                {
                    let mut repaired_tape =
                        GdnTape::new_for_config(gpu, &target.config, accept_len + 1)?;
                    // Repaired rows mirror the source tape's rows 0..accept_len+1,
                    // which start at absolute position `position` (issue #17).
                    repaired_tape.set_base_position(position);
                    match repaired_tape.repair_qkvza_from_captured_x_single_row(
                        gpu,
                        &target.weights,
                        repair_source_tape,
                        accept_len + 1,
                    )? {
                        QkvzaRouteCompare::Match => {
                            target_snap.restore_to(&mut target.dn_state, gpu)?;
                            gpu.debug_set_gdn_requant_frame(serial_frame_start);
                            repaired_tape.replay_gdn(
                                gpu,
                                &target.weights,
                                &target.config,
                                &mut target.dn_state,
                                accept_len + 1,
                            )?;
                            let repaired_frame_end = gpu.debug_gdn_requant_frame();
                            eprintln!(
                                "[dflash-rollback-qkvza-repair-frame-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} serial_start={} serial_end={} replay_end={}",
                                position,
                                accept_len,
                                accept_len + 1,
                                repair_source_name,
                                serial_frame_start,
                                serial_frame_end,
                                repaired_frame_end,
                            );
                            gpu.debug_set_gdn_requant_frame(serial_frame_end);
                            match compare_delta_net_state_to_snapshot(
                                gpu,
                                &target.dn_state,
                                &serial_result,
                            )? {
                                Some(diff) => {
                                    let context = rollback_snapshot_diff_context(&diff);
                                    eprintln!(
                                        "[dflash-rollback-qkvza-repair-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} repaired_byte={}{}",
                                        position,
                                        accept_len,
                                        accept_len + 1,
                                        repair_source_name,
                                        diff.family,
                                        diff.index,
                                        diff.bytes,
                                        diff.differing_bytes,
                                        diff.first_offset,
                                        diff.expected_byte,
                                        diff.actual_byte,
                                        context,
                                    );
                                }
                                None => eprintln!(
                                    "[dflash-rollback-qkvza-repair-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} match",
                                    position,
                                    accept_len,
                                    accept_len + 1,
                                    repair_source_name,
                                ),
                            }

                            target_snap.restore_to(&mut target.dn_state, gpu)?;
                            gpu.debug_set_gdn_requant_frame(serial_frame_start);
                            repaired_tape.replay_gdn_token_major_for_state_compare(
                                gpu,
                                &target.weights,
                                &target.config,
                                &mut target.dn_state,
                                accept_len + 1,
                            )?;
                            let repaired_token_major_frame_end = gpu.debug_gdn_requant_frame();
                            eprintln!(
                                "[dflash-rollback-qkvza-repair-token-major-frame-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} serial_start={} serial_end={} replay_end={}",
                                position,
                                accept_len,
                                accept_len + 1,
                                repair_source_name,
                                serial_frame_start,
                                serial_frame_end,
                                repaired_token_major_frame_end,
                            );
                            gpu.debug_set_gdn_requant_frame(serial_frame_end);
                            match compare_delta_net_state_to_snapshot(
                                gpu,
                                &target.dn_state,
                                &serial_result,
                            )? {
                                Some(diff) => {
                                    let context = rollback_snapshot_diff_context(&diff);
                                    eprintln!(
                                        "[dflash-rollback-qkvza-repair-token-major-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} repaired_byte={}{}",
                                        position,
                                        accept_len,
                                        accept_len + 1,
                                        repair_source_name,
                                        diff.family,
                                        diff.index,
                                        diff.bytes,
                                        diff.differing_bytes,
                                        diff.first_offset,
                                        diff.expected_byte,
                                        diff.actual_byte,
                                        context,
                                    );
                                }
                                None => eprintln!(
                                    "[dflash-rollback-qkvza-repair-token-major-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} match",
                                    position,
                                    accept_len,
                                    accept_len + 1,
                                    repair_source_name,
                                ),
                            }
                        }
                        QkvzaRouteCompare::Mismatch(diff) => {
                            let context = rollback_input_diff_context(
                                &target.config,
                                repair_source_tape,
                                &diff,
                                position,
                            );
                            eprintln!(
                                "[dflash-rollback-qkvza-repair-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} repair_mismatch family={} index={} bytes={} differing_bytes={} first_offset={} expected_byte={} actual_byte={}{}",
                                position,
                                accept_len,
                                accept_len + 1,
                                repair_source_name,
                                diff.family,
                                diff.index,
                                diff.bytes,
                                diff.differing_bytes,
                                diff.first_offset,
                                diff.expected_byte,
                                diff.actual_byte,
                                context,
                            );
                        }
                        QkvzaRouteCompare::Unsupported(reason) => eprintln!(
                            "[dflash-rollback-qkvza-repair-compare] pos={} accepted={} replay_steps={} forced_serial=1 source={} unsupported reason={}",
                            position,
                            accept_len,
                            accept_len + 1,
                            repair_source_name,
                            reason,
                        ),
                    }
                    repaired_tape.free_gpu(gpu);
                }

                target_snap.restore_to(&mut target.dn_state, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_start);
                let fast_token_major_attn_out_diff = tape
                    .replay_gdn_fused_gate_conv_token_major_for_compare(
                        gpu,
                        &target.weights,
                        &target.config,
                        &mut target.dn_state,
                        accept_len + 1,
                    )?;
                let fast_token_major_frame_end = gpu.debug_gdn_requant_frame();
                eprintln!(
                    "[dflash-rollback-fast-token-major-frame-compare] pos={} accepted={} replay_steps={} forced_serial=1 serial_start={} serial_end={} replay_end={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    serial_frame_start,
                    serial_frame_end,
                    fast_token_major_frame_end,
                );
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                match fast_token_major_attn_out_diff {
                    Some((step, diff)) => {
                        let context = format!(
                            "{}{}",
                            rollback_input_diff_context(&target.config, tape, &diff, position),
                            rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                        );
                        eprintln!(
                            "[dflash-rollback-fast-token-major-attn-out-compare] pos={} accepted={} replay_steps={} forced_serial=1 step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            step,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-attn-out-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)? {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-fast-token-major-serial-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-serial-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }
                match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &fast_replay_result)? {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-fast-token-major-vs-production-compare] pos={} accepted={} replay_steps={} forced_serial=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} fast_token_major_byte={} production_byte={}{}",
                            position,
                            accept_len,
                            accept_len + 1,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.actual_byte,
                            diff.expected_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-vs-production-compare] pos={} accepted={} replay_steps={} forced_serial=1 match",
                        position,
                        accept_len,
                        accept_len + 1,
                    ),
                }

                let logit_compare_steps = dflash_rollback_logit_compare_steps_from_env();
                let bonus_position = position + accept_len + 1;
                let kv_rows = KvCacheRowsSnapshot::new_for(
                    gpu,
                    &target.kv_cache,
                    bonus_position,
                    logit_compare_steps,
                )?;
                let mut serial_logit_rows = Vec::with_capacity(logit_compare_steps);
                let mut compare_token = bonus_token;
                serial_result.restore_to(&mut target.dn_state, gpu)?;
                serial_accepted_kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                for step in 0..logit_compare_steps {
                    let step_position = bonus_position + step;
                    qwen35::forward_scratch(
                        gpu,
                        &target.weights,
                        &target.config,
                        compare_token,
                        step_position,
                        &mut target.kv_cache,
                        &mut target.dn_state,
                        &target.scratch,
                    )?;
                    let serial_logits = gpu.download_f32(&target.scratch.logits)?;
                    let (
                        serial_argmax,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                    ) = argmax_u32_with_margin(&serial_logits);
                    serial_logit_rows.push((
                        compare_token,
                        step_position,
                        serial_argmax,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                        serial_logits,
                    ));
                    compare_token = serial_argmax;
                }

                fast_replay_result.restore_to(&mut target.dn_state, gpu)?;
                kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                for (
                    step,
                    (
                        step_token,
                        step_position,
                        serial_argmax,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                        serial_logits,
                    ),
                ) in serial_logit_rows.iter().enumerate()
                {
                    qwen35::forward_scratch(
                        gpu,
                        &target.weights,
                        &target.config,
                        *step_token,
                        *step_position,
                        &mut target.kv_cache,
                        &mut target.dn_state,
                        &target.scratch,
                    )?;
                    let fast_logits = gpu.download_f32(&target.scratch.logits)?;
                    let logit_stats = logit_diff_stats(&fast_logits, serial_logits);
                    let fast_argmax = argmax_u32(&fast_logits);
                    let token_idx = *step_token as usize;
                    let serial_token_logit =
                        serial_logits.get(token_idx).copied().unwrap_or(f32::NAN);
                    let fast_token_logit = fast_logits.get(token_idx).copied().unwrap_or(f32::NAN);
                    eprintln!(
                        "[dflash-rollback-next-logit-compare] pos={} step={} compare_steps={} token_pos={} token={} serial_argmax={} fast_argmax={} serial_token_logit={:.8e} fast_token_logit={:.8e} f32_words={} f32_bit_diff_words={} max_abs={:.8e} mean_abs={:.8e} max_rel={:.8e} serial_argmax_logit={:.8e} serial_runner_up_logit={:.8e} serial_argmax_margin={:.8e}",
                        position,
                        step,
                        logit_compare_steps,
                        step_position,
                        step_token,
                        serial_argmax,
                        fast_argmax,
                        serial_token_logit,
                        fast_token_logit,
                        logit_stats.words,
                        logit_stats.bit_different_words,
                        logit_stats.max_abs,
                        logit_stats.mean_abs,
                        logit_stats.max_rel,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                    );
                }
                prefill_result.restore_to(&mut target.dn_state, gpu)?;
                prefill_accepted_kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                gpu.debug_set_gdn_requant_frame(prefill_frame_end);
                for (
                    step,
                    (
                        step_token,
                        step_position,
                        serial_argmax,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                        serial_logits,
                    ),
                ) in serial_logit_rows.iter().enumerate()
                {
                    qwen35::forward_scratch(
                        gpu,
                        &target.weights,
                        &target.config,
                        *step_token,
                        *step_position,
                        &mut target.kv_cache,
                        &mut target.dn_state,
                        &target.scratch,
                    )?;
                    let prefill_logits = gpu.download_f32(&target.scratch.logits)?;
                    let logit_stats = logit_diff_stats(&prefill_logits, serial_logits);
                    let prefill_argmax = argmax_u32(&prefill_logits);
                    let token_idx = *step_token as usize;
                    let serial_token_logit =
                        serial_logits.get(token_idx).copied().unwrap_or(f32::NAN);
                    let prefill_token_logit =
                        prefill_logits.get(token_idx).copied().unwrap_or(f32::NAN);
                    eprintln!(
                        "[dflash-rollback-prefill-next-logit-compare] pos={} step={} compare_steps={} token_pos={} token={} serial_argmax={} prefill_argmax={} serial_token_logit={:.8e} prefill_token_logit={:.8e} f32_words={} f32_bit_diff_words={} max_abs={:.8e} mean_abs={:.8e} max_rel={:.8e} serial_argmax_logit={:.8e} serial_runner_up_logit={:.8e} serial_argmax_margin={:.8e}",
                        position,
                        step,
                        logit_compare_steps,
                        step_position,
                        step_token,
                        serial_argmax,
                        prefill_argmax,
                        serial_token_logit,
                        prefill_token_logit,
                        logit_stats.words,
                        logit_stats.bit_different_words,
                        logit_stats.max_abs,
                        logit_stats.mean_abs,
                        logit_stats.max_rel,
                        serial_argmax_logit,
                        serial_runner_up_logit,
                        serial_argmax_margin,
                    );
                }
                serial_result.restore_to(&mut target.dn_state, gpu)?;
                serial_accepted_kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                kv_rows.restore_to(&mut target.kv_cache, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                kv_rows.free_gpu(gpu);
                fast_replay_result.free_gpu(gpu);
                serial_tape.free_gpu(gpu);
                if let Some(prefix_result) = serial_prefix_result {
                    prefix_result.free_gpu(gpu);
                }
                prefill_tape.free_gpu(gpu);
                prefill_accepted_kv_rows.free_gpu(gpu);
                serial_accepted_kv_rows.free_gpu(gpu);
                prefill_result.free_gpu(gpu);
                serial_result.free_gpu(gpu);
            }
        }
        SpecRollbackReplayKind::FullPrefill
    } else if let Some(tape) = gdn_tape_opt.as_deref() {
        let replay_frame_restore = if dflash_verify_frame_rollback_replay_from_env() {
            tape.q8_requant_frame_base
                .map(|frame_base| (gpu.debug_gdn_requant_frame(), frame_base))
        } else {
            None
        };
        if let Some((_, frame_base)) = replay_frame_restore {
            gpu.debug_set_gdn_requant_frame(frame_base);
        }
        let fast_tape_attn_out_result = tape.replay_gdn_fused_gate_conv_token_major_for_compare(
            gpu,
            &target.weights,
            &target.config,
            &mut target.dn_state,
            accept_len + 1,
        );
        if let Some((restore_frame, _)) = replay_frame_restore {
            gpu.debug_set_gdn_requant_frame(restore_frame);
        }
        let _fast_tape_attn_out_diff = fast_tape_attn_out_result?;
        if dflash_compare_rollback_replay_from_env()
            && (trace_position.is_none() || trace_this_position)
        {
            let mut gdn_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
            gdn_result.save_from(&target.dn_state, gpu)?;

            // REFERENCE ARM: the tape-free re-run of the committed prefix
            // (`SpecRollbackReplayKind::FullPrefill`). This is the arm whose
            // committed tokens match plain AR decode byte-for-byte, so it — not
            // the serial replay — is what a rollback has to reproduce.
            //
            // Every other comparison in this block checks the GDN tape against
            // the SERIAL replay, and a check between two paths cannot see a
            // defect they SHARE. They do share one: both replay hidden states
            // captured over the DRAFTED block, so committed output follows the
            // drafter (that is bug #21, recorded on
            // `dflash_serial_tape_rollback_replay_from_env` above, and it is why
            // the serial-tape path is already default-off). Measured on
            // Qwen3.5-35B-A3B--oq4.25++, gdn-vs-serial reported `match` on every
            // cycle while the emitted tokens diverged from AR — this arm is what
            // that green light was missing.
            let full_prefill_frame_start = gpu.debug_gdn_requant_frame();
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            qwen35::forward_prefill_batch(
                gpu,
                &target.weights,
                &target.config,
                &committed[..accept_len + 1],
                position,
                &mut target.kv_cache,
                &mut target.dn_state,
                &target.scratch,
                None,
                None,
                None,
                None,
            )?;
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &gdn_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-gdn-full-prefill-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} full_prefill_byte={} gdn_tape_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-gdn-full-prefill-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            gpu.debug_set_gdn_requant_frame(full_prefill_frame_start);

            let serial_frame_start = gpu.debug_gdn_requant_frame();
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            let mut serial_tape = GdnTape::new_for_config(gpu, &target.config, accept_len + 1)?;
            // Tape row 0 = absolute sequence position `position` (issue #17).
            serial_tape.set_base_position(position);
            let mut serial_prefix_result: Option<DeltaNetSnapshot> = None;
            for (i, &tok) in committed[..accept_len + 1].iter().enumerate() {
                qwen35::forward_scratch_capture_gdn_tape(
                    gpu,
                    &target.weights,
                    &target.config,
                    tok,
                    position + i,
                    &mut target.kv_cache,
                    &mut target.dn_state,
                    &target.scratch,
                    &mut serial_tape,
                    i,
                )?;
                if i == 0 {
                    let mut prefix_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
                    prefix_result.save_from(&target.dn_state, gpu)?;
                    serial_prefix_result = Some(prefix_result);
                }
            }
            let mut serial_result = DeltaNetSnapshot::new_for(gpu, &target.dn_state)?;
            serial_result.save_from(&target.dn_state, gpu)?;
            let serial_frame_end = gpu.debug_gdn_requant_frame();
            if let Some(prefix_result) = serial_prefix_result.as_ref() {
                target_snap.restore_to(&mut target.dn_state, gpu)?;
                gpu.debug_set_gdn_requant_frame(serial_frame_start);
                tape.replay_gdn_token_major_for_state_compare(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    1,
                )?;
                let prefix_replay_frame_end = gpu.debug_gdn_requant_frame();
                eprintln!(
                    "[dflash-rollback-fast-token-major-prefix-frame-compare] pos={} accepted={} replay_steps=1 serial_start={} serial_end={} replay_end={}",
                    position,
                    accept_len,
                    serial_frame_start,
                    serial_frame_start + 1,
                    prefix_replay_frame_end,
                );
                gpu.debug_set_gdn_requant_frame(serial_frame_end);
                match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, prefix_result)? {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-fast-token-major-prefix-serial-compare] pos={} accepted={} replay_steps=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                            position,
                            accept_len,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-prefix-serial-compare] pos={} accepted={} replay_steps=1 match",
                        position,
                        accept_len,
                    ),
                }
                match compare_delta_net_layer_to_snapshot(gpu, &target.dn_state, prefix_result, 0)? {
                    Some(diff) => {
                        let context = rollback_snapshot_diff_context(&diff);
                        eprintln!(
                            "[dflash-rollback-fast-token-major-prefix-la0-serial-compare] pos={} accepted={} replay_steps=1 mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                            position,
                            accept_len,
                            diff.family,
                            diff.index,
                            diff.bytes,
                            diff.differing_bytes,
                            diff.first_offset,
                            diff.expected_byte,
                            diff.actual_byte,
                            context,
                        );
                    }
                    None => eprintln!(
                        "[dflash-rollback-fast-token-major-prefix-la0-serial-compare] pos={} accepted={} replay_steps=1 match",
                        position,
                        accept_len,
                    ),
                }
            }
            match serial_tape.compare_captured_inputs_to(gpu, tape, accept_len + 1)? {
                Some(diff) => {
                    let context =
                        rollback_input_diff_context(&target.config, tape, &diff, position);
                    eprintln!(
                        "[dflash-rollback-input-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-input-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            let (qkvza_layer, qkvza_route_compare) = serial_tape
                .compare_first_batched_qkvza_from_captured_x_to_serial(
                    gpu,
                    &target.weights,
                    accept_len + 1,
                )?;
            match qkvza_route_compare {
                QkvzaRouteCompare::Mismatch(diff) => {
                    let context =
                        rollback_input_diff_context(&target.config, &serial_tape, &diff, position);
                    eprintln!(
                        "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} layer={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} batched_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        qkvza_layer,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                QkvzaRouteCompare::Match => eprintln!(
                    "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} layer={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                    qkvza_layer,
                ),
                QkvzaRouteCompare::Unsupported(reason) => eprintln!(
                    "[dflash-rollback-qkvza-route-compare] pos={} accepted={} replay_steps={} layer={} unsupported reason={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    qkvza_layer,
                    reason,
                ),
            }
            match serial_tape.compare_gdn_inputs_layer_to(gpu, tape, 0, accept_len + 1)? {
                Some(diff) => {
                    let context =
                        rollback_input_diff_context(&target.config, tape, &diff, position);
                    eprintln!(
                        "[dflash-rollback-la0-gdn-input-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-la0-gdn-input-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match serial_tape.compare_gdn_inputs_to(gpu, tape, accept_len + 1)? {
                Some(diff) => {
                    let context =
                        rollback_input_diff_context(&target.config, tape, &diff, position);
                    eprintln!(
                        "[dflash-rollback-gdn-input-all-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-gdn-input-all-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            gpu.debug_set_gdn_requant_frame(serial_frame_start);
            let (post_fused_diff, gdn_input_diff, layer_state_diff) = serial_tape
                .replay_gdn_fused_gate_conv_for_compare(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    &serial_result,
                    accept_len + 1,
                )?;
            let replay_frame_end = gpu.debug_gdn_requant_frame();
            eprintln!(
                "[dflash-rollback-gdn-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} replay_end={}",
                position,
                accept_len,
                accept_len + 1,
                serial_frame_start,
                serial_frame_end,
                replay_frame_end,
            );
            gpu.debug_set_gdn_requant_frame(serial_frame_end);
            match post_fused_diff {
                Some(diff) => eprintln!(
                    "[dflash-rollback-fused-output-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} replay_byte={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    diff.family,
                    diff.index,
                    diff.bytes,
                    diff.differing_bytes,
                    diff.first_offset,
                    diff.expected_byte,
                    diff.actual_byte,
                ),
                None => eprintln!(
                    "[dflash-rollback-fused-output-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match gdn_input_diff {
                Some(diff) => eprintln!(
                    "[dflash-rollback-gdn-input-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} replay_byte={}",
                    position,
                    accept_len,
                    accept_len + 1,
                    diff.family,
                    diff.index,
                    diff.bytes,
                    diff.differing_bytes,
                    diff.first_offset,
                    diff.expected_byte,
                    diff.actual_byte,
                ),
                None => eprintln!(
                    "[dflash-rollback-gdn-input-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match layer_state_diff {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-layer-state-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} replay_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-layer-state-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-serial-tape-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} serial_tape_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-serial-tape-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            gpu.debug_set_gdn_requant_frame(serial_frame_start);
            let fast_token_major_attn_out_diff = tape
                .replay_gdn_fused_gate_conv_token_major_for_compare(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    accept_len + 1,
                )?;
            let fast_token_major_frame_end = gpu.debug_gdn_requant_frame();
            eprintln!(
                "[dflash-rollback-fast-token-major-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} replay_end={}",
                position,
                accept_len,
                accept_len + 1,
                serial_frame_start,
                serial_frame_end,
                fast_token_major_frame_end,
            );
            gpu.debug_set_gdn_requant_frame(serial_frame_end);
            match fast_token_major_attn_out_diff {
                Some((step, diff)) => {
                    let context = rollback_input_diff_context(&target.config, tape, &diff, position);
                    eprintln!(
                        "[dflash-rollback-fast-token-major-attn-out-compare] pos={} accepted={} replay_steps={} step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        step,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-fast-token-major-attn-out-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-fast-token-major-serial-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-fast-token-major-serial-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &gdn_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-fast-token-major-vs-production-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} fast_token_major_byte={} production_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-fast-token-major-vs-production-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            gpu.debug_set_gdn_requant_frame(serial_frame_start);
            let layer_major_attn_out_diff = tape
                .replay_gdn_fused_gate_conv_token_major_layer_major_frames_for_compare(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    accept_len + 1,
                    serial_frame_start,
                )?;
            let layer_major_frame_end = gpu.debug_gdn_requant_frame();
            eprintln!(
                "[dflash-rollback-fast-token-major-layer-major-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} replay_end={}",
                position,
                accept_len,
                accept_len + 1,
                serial_frame_start,
                serial_frame_end,
                layer_major_frame_end,
            );
            gpu.debug_set_gdn_requant_frame(serial_frame_end);
            match layer_major_attn_out_diff {
                Some((step, diff)) => {
                    let context = format!(
                        "{}{}",
                        rollback_input_diff_context(&target.config, tape, &diff, position),
                        rollback_frame_order_context(tape, &diff, serial_frame_start, accept_len + 1),
                    );
                    eprintln!(
                        "[dflash-rollback-fast-token-major-layer-major-frame-attn-out-compare] pos={} accepted={} replay_steps={} step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        step,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-fast-token-major-layer-major-frame-attn-out-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-fast-token-major-layer-major-frame-serial-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} fast_token_major_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-fast-token-major-layer-major-frame-serial-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            gpu.debug_set_gdn_requant_frame(serial_frame_start);
            let mut token_major_tape =
                GdnTape::new_for_config(gpu, &target.config, accept_len + 1)?;
            // Tape row 0 = absolute sequence position `position` (issue #17).
            token_major_tape.set_base_position(position);
            for (i, &tok) in committed[..accept_len + 1].iter().enumerate() {
                qwen35::forward_scratch_capture_gdn_tape(
                    gpu,
                    &target.weights,
                    &target.config,
                    tok,
                    position + i,
                    &mut target.kv_cache,
                    &mut target.dn_state,
                    &target.scratch,
                    &mut token_major_tape,
                    i,
                )?;
            }
            let token_major_capture_frame_end = gpu.debug_gdn_requant_frame();
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            gpu.debug_set_gdn_requant_frame(serial_frame_start);
            let token_major_attn_out_diff = token_major_tape
                .replay_gdn_fused_gate_conv_token_major_for_compare(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    accept_len + 1,
                )?;
            let token_major_frame_end = gpu.debug_gdn_requant_frame();
            eprintln!(
                "[dflash-rollback-token-major-frame-compare] pos={} accepted={} replay_steps={} serial_start={} serial_end={} recapture_end={} replay_end={}",
                position,
                accept_len,
                accept_len + 1,
                serial_frame_start,
                serial_frame_end,
                token_major_capture_frame_end,
                token_major_frame_end,
            );
            gpu.debug_set_gdn_requant_frame(serial_frame_end);
            match token_major_attn_out_diff {
                Some((step, diff)) => {
                    let context =
                        rollback_input_diff_context(&target.config, &token_major_tape, &diff, position);
                    eprintln!(
                        "[dflash-rollback-serial-token-major-attn-out-compare] pos={} accepted={} replay_steps={} step={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} replay_byte={} tape_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        step,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-serial-token-major-attn-out-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &serial_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-serial-tape-token-major-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} serial_tape_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.expected_byte,
                        diff.actual_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-serial-tape-token-major-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            token_major_tape.free_gpu(gpu);
            serial_result.restore_to(&mut target.dn_state, gpu)?;
            match compare_delta_net_state_to_snapshot(gpu, &target.dn_state, &gdn_result)? {
                Some(diff) => {
                    let context = rollback_snapshot_diff_context(&diff);
                    eprintln!(
                        "[dflash-rollback-compare] pos={} accepted={} replay_steps={} mismatch family={} index={} bytes={} differing_bytes={} first_offset={} serial_byte={} gdn_byte={}{}",
                        position,
                        accept_len,
                        accept_len + 1,
                        diff.family,
                        diff.index,
                        diff.bytes,
                        diff.differing_bytes,
                        diff.first_offset,
                        diff.actual_byte,
                        diff.expected_byte,
                        context,
                    );
                }
                None => eprintln!(
                    "[dflash-rollback-compare] pos={} accepted={} replay_steps={} match",
                    position,
                    accept_len,
                    accept_len + 1,
                ),
            }
            if let Some(prefix_result) = serial_prefix_result {
                prefix_result.free_gpu(gpu);
            }
            serial_tape.free_gpu(gpu);
            serial_result.free_gpu(gpu);
            gdn_result.restore_to(&mut target.dn_state, gpu)?;
            gdn_result.free_gpu(gpu);
        }
        SpecRollbackReplayKind::GdnTape
    } else {
        // No usable GDN tape: re-run the whole target over the committed
        // prefix instead of replaying the recorded innovations. The usual
        // cause is `verify_populates_tape == false`, i.e. the verify forward
        // itself dropped to the tape-less per-token loop.
        hipfire_rdna::kernel_trace::record_fallback(
            "dflash rollback: full-prefill re-run, no GDN tape",
            &format!(
                "verify_populates_tape={verify_populates_tape}, kv_batched_capable={kv_batched_capable}, replay_steps={}",
                accept_len + 1
            ),
        );
        let replay_tokens = &committed[..accept_len + 1];
        qwen35::forward_prefill_batch(
            gpu,
            &target.weights,
            &target.config,
            replay_tokens,
            position,
            &mut target.kv_cache,
            &mut target.dn_state,
            &target.scratch,
            None,
            None,
            None,
            None,
        )?;
        SpecRollbackReplayKind::FullPrefill
    };
    // Target state is now at position + accept_len + 1. KV cache has
    // written K/V at positions [position..position+accept_len]. The bonus
    // token's K/V will be written on the next iter's verify (at position
    // `position + accept_len + 1`) as part of that iter's block[0] forward.

    if phase_on {
        gpu.hip.device_synchronize()?;
        let t_end = std::time::Instant::now();
        let us_draft = t_draft_end.duration_since(t_spec_start).as_micros();
        let us_ngram = t_verify_start.duration_since(t_draft_end).as_micros();
        let us_verify = t_verify_end.duration_since(t_verify_start).as_micros();
        let us_accept = t_accept_end.duration_since(t_verify_end).as_micros();
        let us_scatter = t_scatter_end.duration_since(t_accept_end).as_micros();
        let us_restore = t_restore_end.duration_since(t_scatter_end).as_micros();
        let us_replay = t_end.duration_since(t_restore_end).as_micros();
        let us_total = t_end.duration_since(t_spec_start).as_micros();
        eprintln!(
            "[phase] B={} accept={} draft={}µs ngram={}µs verify={}µs \
             cmpr={}µs scatter={}µs restore={}µs replay={}µs | total={}µs",
            b,
            accept_len,
            us_draft,
            us_ngram,
            us_verify,
            us_accept,
            us_scatter,
            us_restore,
            us_replay,
            us_total,
        );
    }
    let _ = (
        t_phase,
        t_draft_end,
        t_verify_start,
        t_verify_end,
        t_accept_end,
        t_scatter_end,
        t_restore_end,
    );

    if let Some(((rec0, win0), wrows0)) = kvarn_probe {
        let (rec1, win1) = kvarn_probe_hashes(gpu, &target.kv_cache, 0);
        let wrows1 = kvarn_probe_window_rows(gpu, &target.kv_cache);
        let kvd = target.config.linear_key_head_dim.max(1) * target.config.n_kv_heads.max(1);
        let changed_rows = if wrows0.len() == wrows1.len() && kvd > 0 {
            (0..wrows0.len() / kvd)
                .filter(|r| {
                    let a = &wrows0[r * kvd..(r + 1) * kvd];
                    let bb = &wrows1[r * kvd..(r + 1) * kvd];
                    a != bb
                })
                .count()
        } else {
            usize::MAX
        };
        let group = hipfire_runtime::kv::KvCache::KVARN_GROUP;
        // A block completes inside this step only if `position + b` crosses a
        // multiple of GROUP. When it does not, `k_gpu` must be untouched.
        // A block COMPLETES when a written position is the last of its block
        // (`p % group == group - 1`). The earlier crossing test
        // `(pos/group) != ((pos+b-1)/group)` cannot see that for b=1 and
        // mislabelled two genuine completions as spurious record writes.
        let sealed = (position..position + b.max(1)).any(|p| p % group == group - 1);
        // Causal test: blank the rejected positions' rows. If output is
        // unchanged across a whole generation, they were never read.
        // CONTROL: `=2` poisons from `position` instead, so COMMITTED rows are
        // blanked too. If that does not change the output either, the poison
        // mechanism is broken and the negative result above means nothing.
        let poison_mode = kvarn_poison_stale_mode();
        let poisoned = if poison_mode > 0 {
            let kv_dim = target.config.n_kv_heads * target.config.head_dim;
            kvarn_zero_stale_window_rows(
                gpu,
                &target.kv_cache,
                kv_dim,
                if poison_mode == 2 {
                    position
                } else {
                    position + accept_len + 1
                },
                position + b,
            )
            .unwrap_or(0)
        } else {
            0
        };
        let _ = poisoned;
        eprintln!(
            "[kvarn-probe] pos={position} b={b} accept={accept_len} rejected={} sealed_block={sealed} \
             rec {} {:016x}->{:016x}  win {} {:016x}->{:016x} win_rows_changed={} poisoned={}",
            b.saturating_sub(1) - accept_len.min(b.saturating_sub(1)),
            if rec0 == rec1 { "same" } else { "CHANGED" },
            rec0,
            rec1,
            if win0 == win1 { "same" } else { "changed" },
            win0,
            win1,
            changed_rows,
            poisoned,
        );
    }
    Ok(SpecStepResult {
        accepted: accept_len,
        bonus_token,
        drafted,
        committed,
        rollback_replay,
        verify_graph_mode: verify_out.verify_graph_mode,
    })
}

/// Run the DFlash draft forward + lm_head, return the raw per-position draft
/// logits as a host `Vec<f32>` of length `(b - 1) * vocab`.
///
/// Shared factor-out of the draft-producing half of spec_step_dflash — used by
/// spec_step_ddtree to feed Algorithm 1 with per-position top-K. The vanilla
/// DFlash path doesn't call this because it takes the argmax/softmax directly
/// on GPU (smaller D2H); the tree path needs raw logits for top-K + log-norm.
///
/// Leaves `draft_scratch.x` populated with draft hidden rows, so callers that
/// also want argmax for diagnostics can walk those rows afterward (not used
/// here). Does NOT advance the target KV cache or DeltaNet state — only the
/// draft forward runs.
#[cfg(feature = "deltanet")]
fn run_dflash_draft_for_logits(
    gpu: &mut Gpu,
    target: &ModelSlot,
    draft_weights: &DflashWeights,
    draft_cfg: &DflashConfig,
    draft_scratch: &mut DflashScratch,
    target_hidden_host: &[f32],
    position: usize,
    seed_token: u32,
    ctx_slice: Option<usize>,
    b: usize,
) -> HipResult<Vec<f32>> {
    let h = draft_cfg.hidden;
    let ne = draft_cfg.num_extract();
    let vocab = target.config.vocab_size;
    let mask_token = draft_cfg.mask_token_id;
    assert!(b >= 2, "dflash draft: b must be ≥ 2");

    // Block: [seed, mask, mask, ...].
    let mut block: Vec<u32> = vec![mask_token; b];
    block[0] = seed_token;

    // Step 1: D2D embedding lookup per block slot (parallels spec_step_dflash).
    for (i, &tok) in block.iter().enumerate() {
        let dst = draft_scratch.x.sub_offset(i * h, h);
        match target.weights.embd_format {
            hipfire_runtime::weights::EmbeddingFormat::HFQ4G256 => {
                gpu.embedding_lookup_hfq4g256(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::HFQ4G128 => {
                gpu.embedding_lookup_hfq4g128(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::Q8_0 => {
                gpu.embedding_lookup_q8(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::BF16 => {
                gpu.embedding_lookup_bf16(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::F16 => {
                gpu.embedding_lookup_f16(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::F32 => {
                gpu.embedding_lookup(&target.weights.token_embd, &dst, tok, h)?
            }
            _ => panic!("ddtree draft: unsupported target embedding format"),
        }
    }

    // Step 2: Positions + optional ctx_slice (identical to spec_step_dflash).
    let effective_ctx_len = match ctx_slice {
        Some(n) => n.min(position),
        None => position,
    };
    let ctx_start = position - effective_ctx_len;
    let positions_q: Vec<i32> = (position as i32..(position + b) as i32).collect();
    let positions_k: Vec<i32> = (ctx_start as i32..(position + b) as i32).collect();
    let th_offset = ctx_start * ne * h;
    let th_slice: &[f32] = &target_hidden_host[th_offset..];

    // Step 3: Draft forward (fills draft_scratch.x with per-position draft
    // hidden rows).
    dflash::draft_forward(
        gpu,
        draft_weights,
        draft_cfg,
        None,
        Some(th_slice),
        &positions_q,
        &positions_k,
        b,
        effective_ctx_len,
        draft_scratch,
    )?;

    // Step 4: Apply target.lm_head to draft hidden rows [1..B). Same batched
    // GEMM paths as spec_step_dflash. Unlike the vanilla path we download
    // the full (B-1) × vocab logits so the tree builder can compute top-K.
    let batch = b - 1;
    let hidden_rows = draft_scratch.x.sub_offset(h, batch * h);
    let logits_batch = gpu.alloc_owned(&[batch * vocab], hipfire_rdna::DType::F32)?;
    let w_out = &target.weights.output;

    let gemm_result = match w_out.gpu_dtype {
        hipfire_rdna::DType::Q8_0 => {
            dflash_gemm_q8_lmhead(gpu, w_out, &hidden_rows, &logits_batch, batch)
        }
        hipfire_rdna::DType::HFQ4G256 => run_spec_gemm_key(
            gpu,
            hipfire_dispatch::types::KernelKey::GemmHfq4G256,
            &w_out.buf,
            w_out.gpu_dtype,
            &hidden_rows,
            &logits_batch,
            w_out.m,
            w_out.k,
            batch,
        ),
        hipfire_rdna::DType::MQ4G256 => {
            let rotated = gpu.alloc_tensor(&[batch * h], hipfire_rdna::DType::F32)?;
            // AWQ-aware rotation; see the target-verify dispatch above for the
            // rationale (numerically identical when `w_out.awq_scale` is None).
            let r1 = weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch);
            if let Err(e) = r1 {
                let _ = gpu.free_tensor(rotated);
                return Err(e);
            }
            let r2 = run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq4G256,
                &w_out.buf,
                w_out.gpu_dtype,
                &rotated,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            );
            let _ = gpu.free_tensor(rotated);
            r2
        }
        hipfire_rdna::DType::MQ3G256 => {
            let rotated = gpu.alloc_tensor(&[batch * h], hipfire_rdna::DType::F32)?;
            let r1 = weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch);
            if let Err(e) = r1 {
                let _ = gpu.free_tensor(rotated);
                return Err(e);
            }
            // MQ3 has no scalar batched gemm (unlike MQ4), so use the
            // WMMA-residual lm_head wrapper which pre-zeros Y. Same pattern
            // as the verify path — keeps draft and verify byte-identical
            // for MQ3 targets.
            let r2 = run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq3G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rotated,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            );
            let _ = gpu.free_tensor(rotated);
            r2
        }
        hipfire_rdna::DType::HFQ6G256 => {
            // Phase A.4: HFQ6 lm_head batched via gemm_hfq6g256_batched_lmhead
            // (which zeros Y then dispatches the dp4a residual on gfx906 or
            // WMMA / FP16 fallbacks elsewhere).
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &hidden_rows,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            )
        }
        hipfire_rdna::DType::MQ6G256 => {
            let rotated = gpu.alloc_tensor(&[batch * h], hipfire_rdna::DType::F32)?;
            let r1 = weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch);
            if let Err(e) = r1 {
                let _ = gpu.free_tensor(rotated);
                return Err(e);
            }
            let r2 = run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rotated,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            );
            let _ = gpu.free_tensor(rotated);
            r2
        }
        // Opus, dense and compact-resident. See `dflash_gemm_opus_lmhead`:
        // absent these, DDTree could not run at all on an oq4.25++ target.
        hipfire_rdna::DType::Oq8G256
        | hipfire_rdna::DType::OqCompactG256
        | hipfire_rdna::DType::OqCompactG128 => {
            dflash_gemm_opus_lmhead(gpu, w_out, &hidden_rows, &logits_batch, batch)
        }
        _ => Err(hip_bridge::HipError::new(
            0,
            "ddtree: unsupported target.output dtype (need Q8/HFQ4G256/MQ4G256/MQ3G256/\
             HFQ6G256/MQ6G256/Oq8G256/OqCompactG256/OqCompactG128)",
        )),
    };
    gemm_result?;

    let host_logits = gpu.download_f32(&logits_batch)?;
    // `logits_batch` (RAII `OwnedTensor`) returns to the pool on drop.
    drop(logits_batch);
    gpu.reclaim_pending();
    debug_assert_eq!(host_logits.len(), batch * vocab);
    Ok(host_logits)
}

/// Like `run_dflash_draft_for_logits` but does the top-K + log-sum-exp
/// ON GPU via `topk_logsumexp_batched_f32`, returning only the top-K
/// tokens and log-probs per row. Used by `spec_step_ddtree_batched` to
/// skip the ~20 ms CPU sort and the 15 MB logits D2H.
///
/// Returns `(top_tokens, top_log_probs)` each of size `(b-1) * k` in
/// row-major order (same convention as `ddtree::topk_from_logits`).
#[allow(clippy::too_many_arguments)]
fn run_dflash_draft_for_topk_gpu(
    gpu: &mut Gpu,
    target: &ModelSlot,
    draft_weights: &DflashWeights,
    draft_cfg: &DflashConfig,
    draft_scratch: &mut DflashScratch,
    target_hidden_host: &[f32],
    position: usize,
    seed_token: u32,
    ctx_slice: Option<usize>,
    b: usize,
    k: usize,
) -> HipResult<(Vec<u32>, Vec<f32>)> {
    let h = draft_cfg.hidden;
    let ne = draft_cfg.num_extract();
    let vocab = target.config.vocab_size;
    let mask_token = draft_cfg.mask_token_id;
    assert!(b >= 2, "dflash draft: b must be ≥ 2");
    assert!(k >= 1 && k <= 8, "topk k={} must be in [1, 8]", k);

    // Step 1-3: identical to run_dflash_draft_for_logits — embed, positions,
    // draft forward. Duplicating the small glue to avoid a refactor risk;
    // this path is shipped after. (Could factor out, but the savings is <50
    // lines and the call site is stable.)
    let mut block: Vec<u32> = vec![mask_token; b];
    block[0] = seed_token;
    for (i, &tok) in block.iter().enumerate() {
        let dst = draft_scratch.x.sub_offset(i * h, h);
        match target.weights.embd_format {
            hipfire_runtime::weights::EmbeddingFormat::HFQ4G256 => {
                gpu.embedding_lookup_hfq4g256(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::HFQ4G128 => {
                gpu.embedding_lookup_hfq4g128(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::Q8_0 => {
                gpu.embedding_lookup_q8(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::BF16 => {
                gpu.embedding_lookup_bf16(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::F16 => {
                gpu.embedding_lookup_f16(&target.weights.token_embd, &dst, tok, h)?
            }
            hipfire_runtime::weights::EmbeddingFormat::F32 => {
                gpu.embedding_lookup(&target.weights.token_embd, &dst, tok, h)?
            }
            _ => panic!("ddtree draft: unsupported target embedding format"),
        }
    }
    let effective_ctx_len = match ctx_slice {
        Some(n) => n.min(position),
        None => position,
    };
    let ctx_start = position - effective_ctx_len;
    let positions_q: Vec<i32> = (position as i32..(position + b) as i32).collect();
    let positions_k: Vec<i32> = (ctx_start as i32..(position + b) as i32).collect();
    let th_offset = ctx_start * ne * h;
    let th_slice: &[f32] = &target_hidden_host[th_offset..];

    dflash::draft_forward(
        gpu,
        draft_weights,
        draft_cfg,
        None,
        Some(th_slice),
        &positions_q,
        &positions_k,
        b,
        effective_ctx_len,
        draft_scratch,
    )?;

    // Step 4: lm_head → [batch × vocab] logits (GPU-resident).
    let batch = b - 1;
    let hidden_rows = draft_scratch.x.sub_offset(h, batch * h);
    let logits_batch = gpu.alloc_owned(&[batch * vocab], hipfire_rdna::DType::F32)?;
    let w_out = &target.weights.output;
    let gemm_result = match w_out.gpu_dtype {
        hipfire_rdna::DType::Q8_0 => {
            dflash_gemm_q8_lmhead(gpu, w_out, &hidden_rows, &logits_batch, batch)
        }
        hipfire_rdna::DType::HFQ4G256 => run_spec_gemm_key(
            gpu,
            hipfire_dispatch::types::KernelKey::GemmHfq4G256,
            &w_out.buf,
            w_out.gpu_dtype,
            &hidden_rows,
            &logits_batch,
            w_out.m,
            w_out.k,
            batch,
        ),
        hipfire_rdna::DType::MQ4G256 => {
            let rotated = gpu.alloc_tensor(&[batch * h], hipfire_rdna::DType::F32)?;
            // AWQ-aware rotation for the target lm_head when an AWQ
            // sidecar is attached. Sister of the spec-verify dispatch above.
            let r1 = weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch);
            if let Err(e) = r1 {
                let _ = gpu.free_tensor(rotated);
                return Err(e);
            }
            let r2 = run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq4G256,
                &w_out.buf,
                w_out.gpu_dtype,
                &rotated,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            );
            let _ = gpu.free_tensor(rotated);
            r2
        }
        hipfire_rdna::DType::MQ3G256 => {
            let rotated = gpu.alloc_tensor(&[batch * h], hipfire_rdna::DType::F32)?;
            let r1 = weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch);
            if let Err(e) = r1 {
                let _ = gpu.free_tensor(rotated);
                return Err(e);
            }
            let r2 = run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq3G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rotated,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            );
            let _ = gpu.free_tensor(rotated);
            r2
        }
        hipfire_rdna::DType::HFQ6G256 => {
            // Phase A.4: HFQ6 lm_head batched.
            run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &hidden_rows,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            )
        }
        hipfire_rdna::DType::MQ6G256 => {
            let rotated = gpu.alloc_tensor(&[batch * h], hipfire_rdna::DType::F32)?;
            let r1 = weights::rotate_x_mq_batched_for(gpu, w_out, &hidden_rows, &rotated, h, batch);
            if let Err(e) = r1 {
                let _ = gpu.free_tensor(rotated);
                return Err(e);
            }
            let r2 = run_spec_gemm_key(
                gpu,
                hipfire_dispatch::types::KernelKey::GemmHfq6G256BatchedLmhead,
                &w_out.buf,
                w_out.gpu_dtype,
                &rotated,
                &logits_batch,
                w_out.m,
                w_out.k,
                batch,
            );
            let _ = gpu.free_tensor(rotated);
            r2
        }
        // Opus, dense and compact-resident. See `dflash_gemm_opus_lmhead`:
        // absent these, DDTree could not run at all on an oq4.25++ target.
        hipfire_rdna::DType::Oq8G256
        | hipfire_rdna::DType::OqCompactG256
        | hipfire_rdna::DType::OqCompactG128 => {
            dflash_gemm_opus_lmhead(gpu, w_out, &hidden_rows, &logits_batch, batch)
        }
        _ => Err(hip_bridge::HipError::new(
            0,
            "ddtree: unsupported target.output dtype (need Q8/HFQ4G256/MQ4G256/MQ3G256/\
             HFQ6G256/MQ6G256/Oq8G256/OqCompactG256/OqCompactG128)",
        )),
    };
    gemm_result?;

    // Step 5: GPU top-K + log-sum-exp. Writes [batch × k] indices + log-probs.
    let topk_idx_gpu = gpu.alloc_owned(&[batch * k], hipfire_rdna::DType::F32)?;
    let topk_val_gpu = gpu.alloc_owned(&[batch * k], hipfire_rdna::DType::F32)?;
    let topk_result = gpu.topk_logsumexp_batched_f32(
        &logits_batch,
        &topk_idx_gpu,
        &topk_val_gpu,
        vocab,
        k,
        batch,
    );
    // `logits_batch` is done; release it (RAII drop) before the D2H, matching the
    // original eager free at this point.
    drop(logits_batch);
    topk_result?;

    // Step 6: D2H just the top-K outputs (tiny — 8 × 15 × 4 = 480 bytes for k=8).
    let mut idx_host: Vec<i32> = vec![0i32; batch * k];
    let mut val_host: Vec<f32> = vec![0f32; batch * k];
    let idx_bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(idx_host.as_mut_ptr() as *mut u8, batch * k * 4) };
    let val_bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(val_host.as_mut_ptr() as *mut u8, batch * k * 4) };
    let copy_result = gpu
        .hip
        .memcpy_dtoh(idx_bytes, &topk_idx_gpu.buf)
        .and_then(|()| gpu.hip.memcpy_dtoh(val_bytes, &topk_val_gpu.buf));
    // `topk_idx_gpu`/`topk_val_gpu` (RAII `OwnedTensor`) return to the pool on drop.
    drop(topk_idx_gpu);
    drop(topk_val_gpu);
    gpu.reclaim_pending();
    copy_result?;

    let top_tokens: Vec<u32> = idx_host.into_iter().map(|x| x as u32).collect();
    Ok((top_tokens, val_host))
}

/// Enumerate all root-to-leaf paths in a DdTree. Returns paths as Vec<Vec<usize>>
/// where each inner Vec is the sequence of node indices from the first
/// child-of-root (depth 1) down to a leaf. Leaves are nodes with no children
/// in the tree; if the tree is empty (N=0) this returns a single empty path.
fn enumerate_paths(tree: &hipfire_runtime::ddtree::DdTree) -> Vec<Vec<usize>> {
    if tree.nodes.is_empty() {
        return vec![Vec::new()];
    }
    let mut leaves: Vec<usize> = Vec::new();
    for i in 0..tree.nodes.len() {
        let slot = i + 1;
        if tree.child_maps[slot].is_empty() {
            leaves.push(i);
        }
    }
    let mut paths: Vec<Vec<usize>> = Vec::with_capacity(leaves.len());
    for &leaf_idx in &leaves {
        let mut path: Vec<usize> = Vec::new();
        let mut cur: i32 = leaf_idx as i32;
        while cur >= 0 {
            path.push(cur as usize);
            cur = tree.nodes[cur as usize].parent_index;
        }
        path.reverse();
        paths.push(path);
    }
    paths
}

/// DDTree speculative step (Ringel & Romano 2026, our hybrid-arch port).
///
/// Flow per cycle:
///   1. Run DFlash draft, download raw (B-1) × vocab logits.
///   2. CPU top-K + log-norm per row → per-position (tokens, log-probs).
///   3. Algorithm 1: best-first heap builds up to `tree_budget` tree nodes.
///   4. Snapshot target state (pre-seed). Forward seed once to get posterior[0]
///      and the post-seed branch point; snapshot post-seed state.
///   5. For each root-to-leaf path in the tree, forward each node sequentially
///      through `forward_scratch`; on first visit of a node slot, record its
///      target argmax as `posterior[slot]`. Restore post-seed state between paths.
///   6. Greedy walk: follow target's argmax down the tree to the longest
///      accepted path + bonus token.
///   7. Restore to pre-seed, re-forward (seed + accepted path) with hidden
///      capture so the next cycle's DFlash draft has valid target_hidden_host.
///
/// Cost per cycle: O(N) target forwards where N is the node budget (paper
/// uses 60; we default to `draft_cfg.block_size` = 16 for a cheaper spike).
/// That's ~5× the batched-verify cost of spec_step_dflash; no batched tree
/// attention on hybrid arch would change that, but per-path verify is the
/// correctness-first path (LA state is not polluted across branches).
///
/// Temp=0 only for now — rejection-sampling / CACTUS integration is deferred
/// until the greedy signal looks promising. Paper's DDTree numbers are
/// temp=0 too, so this matches the reference setup.
#[cfg(feature = "deltanet")]
pub fn spec_step_ddtree(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_weights: &DflashWeights,
    draft_cfg: &DflashConfig,
    draft_scratch: &mut DflashScratch,
    hidden_rb: &mut HiddenStateRingBuffer,
    target_hidden_host: &mut Vec<f32>,
    target_snap: &mut DeltaNetSnapshot,
    post_seed_snap: &mut DeltaNetSnapshot,
    gdn_tape: &mut GdnTape,
    verify_scratch: &VerifyScratch,
    position: usize,
    seed_token: u32,
    ctx_slice: Option<usize>,
    tree_budget: usize,
    tree_topk: usize,
) -> HipResult<SpecStepResult> {
    let b = draft_cfg.block_size;
    let vocab = target.config.vocab_size;
    let h = draft_cfg.hidden;
    let ne = draft_cfg.num_extract();
    assert!(b >= 2, "spec_step_ddtree: block_size must be ≥ 2");
    assert_eq!(
        target_hidden_host.len(),
        position * ne * h,
        "target_hidden_host size mismatches position"
    );
    assert!(
        tree_topk >= 1 && tree_topk <= vocab,
        "tree_topk must be in [1, vocab]"
    );

    // ── 1. Run DFlash draft, download raw logits ─────────────────────────
    let draft_logits = run_dflash_draft_for_logits(
        gpu,
        target,
        draft_weights,
        draft_cfg,
        draft_scratch,
        target_hidden_host,
        position,
        seed_token,
        ctx_slice,
        b,
    )?;

    // ── 2. Per-position top-K + log-normalize (CPU) ───────────────────────
    let (top_tokens, top_log_probs) =
        hipfire_runtime::ddtree::topk_from_logits(&draft_logits, b - 1, vocab, tree_topk);

    // ── 3. Build the DDTree ───────────────────────────────────────────────
    // HIPFIRE_DDTREE_LOGW_CUTOFF=<f32> enables the meta-verifier pruner: stop
    // heap expansion when the next candidate's cumulative log-probability
    // drops below -cutoff. Per-cycle dynamic budget. Disabled (= 0.0 or
    // unset) preserves the fixed-budget behaviour.
    let tree = hipfire_runtime::ddtree::build_ddtree_tree_with_cutoff(
        &top_tokens,
        &top_log_probs,
        b - 1,
        tree_topk,
        tree_budget,
        ddtree_logw_cutoff(),
    );
    record_ddtree_meta_nodes(tree.num_nodes());

    // Edge case: empty tree (shouldn't happen if budget≥1 and b≥2, but guard).
    // With zero nodes there's nothing to verify — just forward seed, sample,
    // commit. Mirrors the behavior of a B=2 DFlash cycle.
    // Note: `forward_scratch_with_hidden` runs the final rmsnorm + lm_head
    // internally and leaves the next-token logits in `scratch.logits` — do
    // NOT call weight_gemv again on scratch.x (that's pre-rmsnorm hidden
    // and produces incorrect logits).
    if tree.nodes.is_empty() {
        target_snap.save_from(&target.dn_state, gpu)?;
        qwen35::forward_scratch_with_hidden(
            gpu,
            &target.weights,
            &target.config,
            seed_token,
            position,
            &mut target.kv_cache,
            &mut target.dn_state,
            &target.scratch,
            hidden_rb,
        )?;
        let logits0 = gpu.download_f32(&target.scratch.logits)?;
        let bonus = argmax_u32(&logits0);
        let hidden_block = download_hidden_block(gpu, hidden_rb, 1)?;
        target_hidden_host.extend_from_slice(&hidden_block[..1 * ne * h]);
        return Ok(SpecStepResult {
            accepted: 0,
            bonus_token: bonus,
            drafted: vec![seed_token],
            committed: vec![seed_token, bonus],
            rollback_replay: SpecRollbackReplayKind::FullPrefill,
            verify_graph_mode: SpecVerifyGraphMode::NotApplicable,
        });
    }

    // ── 4. Snapshot pre-seed target state ─────────────────────────────────
    //
    // We verify each root-to-leaf path via `verify_dflash_block` starting
    // from the pre-seed state — this is the same batched target forward
    // DFlash uses for its verify, so we stay byte-exact with the non-tree
    // path. Between paths we restore pre-seed (both DN and KV cache; KV
    // overwrites happen naturally because each verify writes to the same
    // position range starting at `position`).
    target_snap.save_from(&target.dn_state, gpu)?;
    // post_seed_snap is allocated by the caller but unused in this path —
    // kept in the signature so the API stays compatible with potentially
    // sharing-the-seed-forward optimizations in a later rev. Suppress the
    // unused warning without asking the caller to annotate.
    let _ = &post_seed_snap;

    let mut posterior: Vec<u32> = vec![0; 1 + tree.num_nodes()];
    let mut posterior_set: Vec<bool> = vec![false; 1 + tree.num_nodes()];

    // ── 5. Per-path verify via verify_dflash_block ───────────────────────
    //
    // For each root-to-leaf path, run the batched target verify on
    // [seed_token, path_tokens...]. verify_dflash_block gives us argmax
    // per position via the same code path as spec_step_dflash, which
    // guarantees no numerical drift vs baseline at temp=0. Per-node
    // posterior records are first-visit-wins — all paths traversing the
    // same ancestor produce the same argmax at that ancestor's slot.
    let paths = enumerate_paths(&tree);
    for path in &paths {
        // Build verify block: [seed] + path_tokens.
        let mut verify_block: Vec<u32> = Vec::with_capacity(1 + path.len());
        verify_block.push(seed_token);
        for &ni in path {
            verify_block.push(tree.nodes[ni].token);
        }

        // Restore pre-seed state before each verify. DN state via snapshot;
        // KV cache self-overwrites at positions [position, position+N).
        target_snap.restore_to(&mut target.dn_state, gpu)?;

        // NOTE: verify_dflash_block takes &mut HiddenStateRingBuffer (not
        // Option); we pass our buffer but its writes get clobbered by the
        // step-8 replay. That's fine — we only read hidden_rb in step 9
        // after the replay. Path verifies DO advance the ring buffer head
        // but the final replay brings it right back.
        let verify_out = verify_dflash_block(
            gpu,
            target,
            &verify_block,
            position,
            Some(hidden_rb),
            None,
            false, // want_full_logits=false — greedy only for now
            verify_scratch,
        )?;

        // verify_out.argmax_per_pos has length N = verify_block.len().
        // argmax_per_pos[i] = target's predicted NEXT token at position
        // `position + i`. That's:
        //   i=0          → prediction after seed = what should match block[1]
        //                  = posterior at root slot
        //   i=1..N-1     → prediction after node at path-position i-1
        //                  = posterior at path[i-1]'s slot
        // (We don't use argmax_per_pos[N-1] because we'd need a child of
        // the leaf, which the tree doesn't have — greedy walk stops there.)
        if !posterior_set[0] {
            posterior[0] = verify_out.argmax_per_pos[0];
            posterior_set[0] = true;
        }
        for (i, &ni) in path.iter().enumerate() {
            let slot = ni + 1;
            if !posterior_set[slot] && i + 1 < verify_out.argmax_per_pos.len() {
                posterior[slot] = verify_out.argmax_per_pos[i + 1];
                posterior_set[slot] = true;
            }
        }
    }

    // ── 6. Greedy walk: longest accepted path + bonus ─────────────────────
    let (accepted_node_indices, bonus_token) =
        hipfire_runtime::ddtree::follow_verified_tree(&tree, &posterior);
    let accept_len = accepted_node_indices.len();

    // ── 7. Build committed + drafted sequences ────────────────────────────
    let mut committed: Vec<u32> = Vec::with_capacity(accept_len + 2);
    committed.push(seed_token);
    for &ni in &accepted_node_indices {
        committed.push(tree.nodes[ni].token);
    }
    committed.push(bonus_token);

    let mut drafted: Vec<u32> = Vec::with_capacity(accept_len + 1);
    drafted.push(seed_token);
    for &ni in &accepted_node_indices {
        drafted.push(tree.nodes[ni].token);
    }

    // ── 8. Tape-capturing verify on the committed path, then tape replay ─
    //
    // The tape records per-LA-layer (q, k, v, α, β) innovations for the
    // tokens it processes. Replaying the tape then advances DN state
    // through THOSE tokens. So the tape MUST be captured from a verify
    // whose block contains the actual committed tokens — any divergence
    // (e.g., capturing from the top-1 chain when the tree accepted a
    // rank>0 branch) feeds wrong LA updates into the next cycle's state.
    //
    // For topk=1 the tree's only path IS the top-1 chain, so committed
    // (length accept_len+1) is a prefix of the full-B DFlash block; we
    // still verify at full B here to stay batch-size-identical with the
    // DFlash baseline, then replay just the first accept_len+1 tape
    // steps. That path is byte-exact with baseline.
    //
    // For topk>1 the committed path may contain branch tokens that don't
    // appear in dflash_block's top-1 chain. In that case we fall back to
    // running the tape capture over the committed path directly — not
    // batch-size-equal to DFlash but tokens-correct. Some cross-cycle
    // numerical drift vs baseline is the tradeoff; output should remain
    // a valid target-greedy sequence.
    let topk1_is_committed_prefix = accept_len > 0
        && committed[1..=accept_len]
            .iter()
            .enumerate()
            .all(|(d, &tok)| tok == top_tokens[d * tree_topk]);
    let tape_block: Vec<u32> = if topk1_is_committed_prefix || accept_len == 0 {
        // Safe to use full-B top-1 block (byte-exact with DFlash path).
        let mut vb: Vec<u32> = Vec::with_capacity(b);
        vb.push(seed_token);
        for d in 0..(b - 1) {
            vb.push(top_tokens[d * tree_topk]);
        }
        vb
    } else {
        // Accepted a branch — verify over the committed tokens to get
        // correct LA innovations.
        committed[..accept_len + 1].to_vec()
    };
    target_snap.restore_to(&mut target.dn_state, gpu)?;
    let tape_verify = verify_dflash_block(
        gpu,
        target,
        &tape_block,
        position,
        Some(hidden_rb),
        Some(gdn_tape),
        false,
        verify_scratch,
    )?;
    target_snap.restore_to(&mut target.dn_state, gpu)?;
    gdn_tape.replay_gdn(
        gpu,
        &target.weights,
        &target.config,
        &mut target.dn_state,
        accept_len + 1,
    )?;
    // Target state is now at position + accept_len + 1. Bonus token's state
    // is deferred to next cycle's block[0], matching spec_step_dflash.

    // ── 9. Append (1 + accept_len) hidden rows to target_hidden_host ─────
    //
    // The tape-capturing verify wrote `tape_block.len()` rows to hidden_rb.
    // We want the FIRST (accept_len + 1) — positions [position, position +
    // accept_len] of the verified block. download_hidden_block returns the
    // most-recent N rows in order, so pulling tape_block.len() rows and
    // slicing to accept_len+1 grabs the right prefix.
    let hidden_rows_written = tape_block.len();
    let hidden_block = download_hidden_block(gpu, hidden_rb, hidden_rows_written)?;
    let rows_to_keep = accept_len + 1;
    target_hidden_host.extend_from_slice(&hidden_block[..rows_to_keep * ne * h]);

    Ok(SpecStepResult {
        accepted: accept_len,
        bonus_token,
        drafted,
        committed,
        rollback_replay: SpecRollbackReplayKind::GdnTape,
        verify_graph_mode: tape_verify.verify_graph_mode,
    })
}

/// Batched tree-verify counterpart of `spec_step_ddtree`. Replaces the
/// per-path DFS with a single `verify_dflash_block_tree` call using the
/// FA tree-attention mask infrastructure (commits 835aa46 / f0ee980 /
/// 704bf11). Same return value and side-effect semantics as the per-path
/// version — callers swap the two transparently.
///
/// Correctness notes:
///
/// - **FA side (tree-exact):** each tree node's Q attends only to its
///   ancestors + prompt. The mask is -inf on non-ancestor in-block keys
///   so exp-sum collapses, matching per-path DFS argmaxes exactly at
///   temp=0.
/// - **GDN side (linear-replay approximation):** in the tree forward
///   the recurrent GDN kernel advances state sequentially through the
///   linearized token order `[seed, n0, n1, ...]`. For siblings at the
///   same tree depth this cross-contaminates state — node b's S-state
///   update sees node a's innovations even though they're alternatives,
///   not sequential. At `topk=1` the tree is a pure chain so state
///   advance is identical to DFlash (byte-exact). At `topk>1` the FA
///   posteriors are still correct (ancestor attention), but the GDN
///   contribution to each node's hidden has small drift vs per-path DFS.
/// - **Tape/commit path (correct):** we do a SECOND verify on the
///   committed prefix (no tree) for tape capture. That tape is byte-
///   exact with per-path DFS's committed-prefix verify, so LA state
///   advances correctly after the cycle completes.
///
/// Target: replaces 8–16 forwards per cycle (per-path DFS) with 2
/// forwards per cycle (tree verify + linear tape capture). Converts the
/// τ wins (+40–46% on creative/essay) into wall-clock wins.
#[allow(clippy::too_many_arguments)]
pub fn spec_step_ddtree_batched(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_weights: &DflashWeights,
    draft_cfg: &DflashConfig,
    draft_scratch: &mut DflashScratch,
    hidden_rb: &mut HiddenStateRingBuffer,
    target_hidden_host: &mut Vec<f32>,
    target_snap: &mut DeltaNetSnapshot,
    post_seed_snap: &mut DeltaNetSnapshot,
    gdn_tape: &mut GdnTape,
    scratch: &DdtreeScratch,
    verify_scratch: &VerifyScratch,
    position: usize,
    seed_token: u32,
    ctx_slice: Option<usize>,
    tree_budget: usize,
    tree_topk: usize,
) -> HipResult<SpecStepResult> {
    let b = draft_cfg.block_size;
    let vocab = target.config.vocab_size;
    let h = draft_cfg.hidden;
    let ne = draft_cfg.num_extract();
    assert!(b >= 2, "spec_step_ddtree_batched: block_size must be ≥ 2");
    assert_eq!(
        target_hidden_host.len(),
        position * ne * h,
        "target_hidden_host size mismatches position"
    );
    assert!(
        tree_topk >= 1 && tree_topk <= vocab,
        "tree_topk must be in [1, vocab]"
    );
    // Unused in the batched path (no per-path DFS), kept in signature for
    // API compatibility with `spec_step_ddtree` so callers can switch by
    // flipping a single fn pointer.
    let _ = &post_seed_snap;

    // `DDTREE_TIMING=1` prints per-cycle breakdown: draft / topk / build /
    // pre_verify / verify. Used to diagnose where the wall-clock goes.
    // `DDTREE_TIMING=1` prints per-cycle breakdown: draft+topk / build /
    // pre_verify / verify. The draft and top-K are fused into one GPU-
    // resident path now — no separate timer.
    let debug_tm = std::env::var("DDTREE_TIMING").is_ok();
    let t_all = std::time::Instant::now();

    // ── 1+2. GPU-resident draft + per-row top-K + log-sum-exp ────────────
    // Keeps logits on device; returns only (b-1) × k indices + log-probs
    // to the host. Replaces the prior 15 MB D2H + CPU sort pair (~34 ms)
    // with an on-device top-K (~µs) plus a ~480 byte D2H.
    let (top_tokens, top_log_probs) = run_dflash_draft_for_topk_gpu(
        gpu,
        target,
        draft_weights,
        draft_cfg,
        draft_scratch,
        target_hidden_host,
        position,
        seed_token,
        ctx_slice,
        b,
        tree_topk,
    )?;

    let t_draft = t_all.elapsed();
    let t_topk = t_draft; // fused with draft now

    // ── 3. Build the DDTree ───────────────────────────────────────────────
    // HIPFIRE_DDTREE_LOGW_CUTOFF=<f32> enables the meta-verifier pruner: stop
    // heap expansion when the next candidate's cumulative log-probability
    // drops below -cutoff. Per-cycle dynamic budget. Disabled (= 0.0 or
    // unset) preserves the fixed-budget behaviour.
    let tree = hipfire_runtime::ddtree::build_ddtree_tree_with_cutoff(
        &top_tokens,
        &top_log_probs,
        b - 1,
        tree_topk,
        tree_budget,
        ddtree_logw_cutoff(),
    );
    record_ddtree_meta_nodes(tree.num_nodes());

    let t_build = t_all.elapsed();

    // Empty-tree shortcut (identical to spec_step_ddtree's path).
    if tree.nodes.is_empty() {
        target_snap.save_from(&target.dn_state, gpu)?;
        qwen35::forward_scratch_with_hidden(
            gpu,
            &target.weights,
            &target.config,
            seed_token,
            position,
            &mut target.kv_cache,
            &mut target.dn_state,
            &target.scratch,
            hidden_rb,
        )?;
        let logits0 = gpu.download_f32(&target.scratch.logits)?;
        let bonus = argmax_u32(&logits0);
        let hidden_block = download_hidden_block(gpu, hidden_rb, 1)?;
        target_hidden_host.extend_from_slice(&hidden_block[..ne * h]);
        return Ok(SpecStepResult {
            accepted: 0,
            bonus_token: bonus,
            drafted: vec![seed_token],
            committed: vec![seed_token, bonus],
            rollback_replay: SpecRollbackReplayKind::FullPrefill,
            verify_graph_mode: SpecVerifyGraphMode::NotApplicable,
        });
    }

    // ── 4. Linearize the tree into (tokens, positions, mask_host, parents) ─
    let (verify_tokens, verify_positions, mask_host, parent_host) =
        hipfire_runtime::ddtree::linearize_tree_with_parents(&tree, seed_token, position as u32);
    let big_n = verify_tokens.len();
    debug_assert_eq!(big_n, 1 + tree.num_nodes());
    debug_assert_eq!(parent_host.len(), big_n);

    // ── 5. Upload mask to GPU into the persistent bias scratch ───────────
    //
    // Reuses `scratch.attn_bias` (sized for max_budget at init time), so
    // per cycle we only pay for the htod of the current cycle's mask. The
    // FA kernel reads at `row * block_cols + col` with block_cols = big_n;
    // unused tail space in the buffer is never accessed.
    assert!(
        big_n <= scratch.max_n,
        "tree big_n {} exceeds scratch.max_n {} (increase DdtreeScratch size)",
        big_n,
        scratch.max_n,
    );
    {
        let mask_bytes = unsafe {
            std::slice::from_raw_parts(mask_host.as_ptr() as *const u8, mask_host.len() * 4)
        };
        gpu.hip.memcpy_htod(&scratch.attn_bias.buf, mask_bytes)?;
    }

    // ── 5b. Upload parent_indices for tree-aware LA kernels ──────────────
    //
    // ON BY DEFAULT as of 2026-04-24 — Task #101 Phase 3d validation bench
    // (3-run medians on 27B MQ4 asym3 b12-k2, commit 4a3f2b3):
    //   code:     110.0 → 119.1 tok/s (+8.3 %)   τ 6.80 → 7.30 (+7 %)
    //   prose:     52.3 →  57.8 tok/s (+10.5 %)  τ 3.00 → 3.52 (+17 %)
    //   instruct:  42.1 →  47.4 tok/s (+12.6 %)  τ 2.02 → 2.47 (+22 %)
    // Coherence-gate-dflash passes on all 4 tests. Mechanism: tree-aware
    // LA kernels read parent_indices to walk ancestor chains correctly at
    // topk>1, so the fast-tape path fires on 90 %+ of cycles instead of
    // the slow-path re-verify that used to trigger on sibling pollution.
    //
    // Opt out with HIPFIRE_DDTREE_TREE_LA=0 if a regression is suspected.
    let use_tree_la = std::env::var("HIPFIRE_DDTREE_TREE_LA").ok().as_deref() != Some("0");
    if use_tree_la {
        let parent_bytes = unsafe {
            std::slice::from_raw_parts(parent_host.as_ptr() as *const u8, parent_host.len() * 4)
        };
        gpu.hip
            .memcpy_htod(&scratch.parent_indices.buf, parent_bytes)?;
    }

    // ── 6. Snapshot pre-seed target state ─────────────────────────────────
    target_snap.save_from(&target.dn_state, gpu)?;

    // ── 7. Tree verify: single batched forward with tree-attention mask ──
    //
    // Key optimization: pass `gdn_tape` INTO the tree verify so GDN
    // innovations get captured in the linear tree-traversal order. For the
    // topk=1 (or topk>1 where the accepted path coincides with the top-1
    // linear chain) case, the committed path is a contiguous prefix of the
    // linear order — so replaying `tape[0..accept_len+1]` advances LA state
    // correctly and we save an entire forward pass. For topk>1 paths that
    // diverge from the linear prefix, we fall back to a second verify over
    // the committed tokens (step 10 below).
    //
    // argmax_per_pos[i] = target's argmax prediction at slot i in the
    // linearization, i.e. what comes AFTER the token at that slot.
    // Sub-offset view sized to the exact big_n × big_n the current tree needs.
    // scratch.attn_bias is sized for the worst case (max_n² = (1+max_budget)²),
    // but when the actual tree is smaller (e.g. topk=1 linear-chain trees
    // don't fill max_budget), forward_prefill_batch's assert rejects the
    // oversized buffer. The kernel only ever reads up to big_n² floats via
    // `tree_bias[row × block_cols + col]`, so a view is equivalent and keeps
    // the assert semantics meaningful.
    let attn_bias_view = scratch.attn_bias.sub_offset(0, big_n * big_n);
    // Parent-indices sub-view sized to big_n (one i32 per slot; stored as
    // 4 × big_n raw bytes). Only populated when HIPFIRE_DDTREE_TREE_LA=1.
    let parent_view = scratch.parent_indices.sub_offset(0, big_n * 4);
    // Path B (slow-path-kill, work-in-progress): when enabled, supply the
    // per-FA-layer pre-RoPE K capture scratch so tree verify can dump K
    // BEFORE rope_partial_interleaved mutates it. Slow path then gathers
    // accepted rows out of the scratch, re-RoPEs with committed phases,
    // and quant-writes to the committed kv slots — no full re-verify
    // forward. CONSUMER NOT YET WIRED: capture is currently a no-op
    // overhead until the slow-path branch is replaced. Keep gated until
    // the eyeball-tested smoke (see PRD trap surface) passes.
    let pre_rope_capture = if std::env::var("HIPFIRE_DDTREE_PATH_B_CAPTURE")
        .ok()
        .as_deref()
        == Some("1")
        && !scratch.pre_rope_k.is_empty()
    {
        Some(scratch.pre_rope_k.as_slice())
    } else {
        None
    };
    let ctx = qwen35::TreeVerifyCtx {
        positions: &verify_positions,
        attn_bias: &attn_bias_view,
        parent_indices: if use_tree_la {
            Some(&parent_view)
        } else {
            None
        },
        pre_rope_k_capture: pre_rope_capture,
    };
    let t_pre_verify = t_all.elapsed();
    let verify_out = verify_dflash_block_tree(
        gpu,
        target,
        &verify_tokens,
        position,
        hidden_rb,
        Some(gdn_tape),
        false,
        ctx,
        verify_scratch,
    )?;
    let posterior = verify_out.argmax_per_pos;
    let t_post_verify = t_all.elapsed();

    // ── 8. Greedy walk: longest accepted path + bonus ─────────────────────
    let (accepted_node_indices, bonus_token) =
        hipfire_runtime::ddtree::follow_verified_tree(&tree, &posterior);
    let accept_len = accepted_node_indices.len();

    // ── 9. Build committed + drafted sequences ────────────────────────────
    let mut committed: Vec<u32> = Vec::with_capacity(accept_len + 2);
    committed.push(seed_token);
    for &ni in &accepted_node_indices {
        committed.push(tree.nodes[ni].token);
    }
    committed.push(bonus_token);

    let mut drafted: Vec<u32> = Vec::with_capacity(accept_len + 1);
    drafted.push(seed_token);
    for &ni in &accepted_node_indices {
        drafted.push(tree.nodes[ni].token);
    }

    // ── 10. Tape/hidden path selection ────────────────────────────────────
    //
    // Fast path: accepted tree nodes occupy linear slots [0, 1, 2, ...,
    // accept_len - 1] in the tree. Their tokens are in linear-order
    // positions [1, 2, ..., accept_len] of the tape (slot 0 = seed). The
    // tree tape captures innovations at those same linear slots, so
    // `replay_gdn(accept_len + 1)` is exact with DFlash.
    //
    // Fast path is ALWAYS the case at topk=1 (tree is a chain, accepted
    // indices are [0, 1, 2, ...]). At topk>1 it holds iff the greedy walk
    // picked the rank-0 child at every accepted step (no sibling detour).
    //
    // Slow path (topk>1 detour): re-capture tape on the committed prefix
    // with a second verify, then replay as before. Costs +1 forward but
    // keeps LA state byte-correct.
    // HIPFIRE_DDTREE_FORCE_SLOW=1: force the slow (re-verify) path even when
    // committed path == linearization prefix. Diagnostic — quantifies the
    // cost of always re-running the committed tokens through a non-tree
    // verify to fix KV cache entries at committed slots (topk>1 siblings
    // at same depth otherwise race and the LAST write wins regardless of
    // which sibling was committed).
    let force_slow = std::env::var("HIPFIRE_DDTREE_FORCE_SLOW").ok().as_deref() == Some("1");
    let spine_accept = accepted_node_indices
        .iter()
        .enumerate()
        .all(|(i, &ni)| ni == i);
    let fast_tape_ok = !force_slow && spine_accept;
    // Per-cycle fast/slow accounting. HIPFIRE_DDTREE_TAPE_DUMP=1 emits a
    // per-cycle line to stderr; useful to quantify how often the slow-path
    // 2nd verify fires at a given topk / workload. Aggregate stats are
    // printed by dflash_spec_demo at end-of-generation via this thread-local.
    thread_local! {
        static DDTREE_FAST_COUNT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static DDTREE_SLOW_COUNT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    if fast_tape_ok {
        DDTREE_FAST_COUNT.with(|c| c.set(c.get() + 1));
    } else if !force_slow {
        DDTREE_SLOW_COUNT.with(|c| c.set(c.get() + 1));
    }
    if std::env::var("HIPFIRE_DDTREE_TAPE_DUMP").ok().as_deref() == Some("1") {
        let fast = DDTREE_FAST_COUNT.with(|c| c.get());
        let slow = DDTREE_SLOW_COUNT.with(|c| c.get());
        eprintln!(
            "[ddtree-tape] cycle: fast_tape_ok={} accept_len={} spine_accept={} tree_la={} (cumulative fast={}/slow={})",
            fast_tape_ok, accept_len, spine_accept, use_tree_la, fast, slow,
        );
    }
    let hidden_rows_written;
    if fast_tape_ok {
        // Tape already captured in tree verify. Restore + replay directly.
        target_snap.restore_to(&mut target.dn_state, gpu)?;
        gdn_tape.replay_gdn(
            gpu,
            &target.weights,
            &target.config,
            &mut target.dn_state,
            accept_len + 1,
        )?;
        hidden_rows_written = big_n;
    } else if std::env::var("HIPFIRE_DDTREE_PATH_B_CAPTURE")
        .ok()
        .as_deref()
        == Some("1")
        && !scratch.pre_rope_k.is_empty()
    {
        // Path B slow-path-kill (opt-in, WIP). Replaces the ~40-50 ms full
        // re-verify with a gather + per-commit RoPE + quant-write chain
        // that operates on the pre-RoPE K captured during tree verify
        // (qwen35.rs:3486 — Phase 1 capture). Plus the existing tape
        // gather scaffolding from ecbc49d.
        //
        // Path A failed because gathered K carried stale RoPE phase. Path
        // B fixes that by re-applying RoPE for the COMMITTED slot phases
        // before quant-writing back to the cache.
        //
        // CORRECTNESS-CRITICAL: the dflash coherence battery
        // (scripts/coherence-gate-dflash.sh) is the ONLY barrier between
        // a Path B regression and a corrupted-output release. Token
        // attractors here look like +τ/+tok-s wins on stat gates. Run
        // the eyeball check before trusting any result.
        let n_positions = accept_len + 1;
        let kv = &mut target.kv_cache;
        let n_kv_heads = kv.n_kv_heads;
        let head_dim = kv.head_dim;
        let kv_dim = n_kv_heads * head_dim;

        // ── (a) Tape gather (qkv/alpha/beta innovations into committed order)
        let tape_idx_host: Vec<i32> = std::iter::once(0i32)
            .chain(accepted_node_indices.iter().map(|&i| (i + 1) as i32))
            .collect();
        let tape_idx_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(tape_idx_host.as_ptr() as *const u8, n_positions * 4)
        };
        gpu.hip
            .memcpy_htod(&scratch.parent_indices.buf, tape_idx_bytes)?;
        gdn_tape.gather_accepted(
            gpu,
            &scratch.parent_indices,
            &scratch.tape_gather_scratch,
            n_positions,
        )?;

        // ── (b) Per-FA-layer K rotate + V gather + quant-write
        //
        // For K: gather pre-RoPE K rows (captured BEFORE the original
        // rope_partial in qwen35.rs:3486) by accepted indices into a
        // contiguous F32 buffer, apply RoPE with COMMITTED positions
        // [start_pos, start_pos+1, ...], then quant-write to KV cache at
        // those committed slots. The Q half of rope_partial is throwaway —
        // we feed verify_scratch.prefill_batch's fa_q_batch as a scratch
        // and ignore the rotated Q.
        //
        // For V: V doesn't carry a position-dependent rotation, so a
        // pure byte gather (raced slot → committed slot) is correct. Same
        // pattern Path A used.
        let pbs = verify_scratch
            .prefill_batch
            .as_ref()
            .expect("Path B requires VerifyScratch.prefill_batch (set during DdtreeScratch init)");

        // Tree-verify K source indices (one per accepted committed slot, in
        // pre-RoPE K scratch which has positions [0..big_n] in tree-
        // linearization order, so 0 = seed slot, i+1 = tree node i).
        let k_src_idx_host: Vec<i32> = std::iter::once(0i32)
            .chain(accepted_node_indices.iter().map(|&i| (i + 1) as i32))
            .collect();
        let k_src_idx_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(k_src_idx_host.as_ptr() as *const u8, n_positions * 4)
        };
        // Reuse parent_indices buffer for the K gather indices (it was
        // already used for the tape gather above; re-upload now).
        gpu.hip
            .memcpy_htod(&scratch.parent_indices.buf, k_src_idx_bytes)?;

        // Committed slot positions for RoPE + KV write: [start_pos+0..start_pos+accept_len].
        let pos_host: Vec<i32> = (0..n_positions).map(|i| (position + i) as i32).collect();
        let pos_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(pos_host.as_ptr() as *const u8, n_positions * 4) };
        gpu.hip
            .memcpy_htod(&scratch.kv_gather_indices.buf, pos_bytes)?;

        // Absolute KV slots for V gather: [position+0, position+1+acc[0], ...]
        // (V is the same as Path A: byte gather from raced slots to committed).
        let v_src_abs_host: Vec<i32> = std::iter::once(position as i32)
            .chain(
                accepted_node_indices
                    .iter()
                    .map(|&i| (position + 1 + i) as i32),
            )
            .collect();
        let v_src_abs_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(v_src_abs_host.as_ptr() as *const u8, n_positions * 4)
        };
        // Park the V indices in the tape_gather_scratch's first 4×n bytes —
        // tape gather is done; the buffer is free until next cycle. (Avoids
        // adding yet another tiny i32 buffer to DdtreeScratch.)
        gpu.hip
            .memcpy_htod(&scratch.tape_gather_scratch.buf, v_src_abs_bytes)?;

        let v_bpp = n_kv_heads * (head_dim / 32) * 34; // Q8 V (all asym* modes use Q8 V)

        let n_rot = (target.config.head_dim as f32 * target.config.partial_rotary_factor) as usize;

        for (fa_idx, layer_idx) in target
            .config
            .layer_types
            .iter()
            .enumerate()
            .filter_map(|(li, lt)| {
                if *lt == qwen35::LayerType::FullAttention {
                    Some(li)
                } else {
                    None
                }
            })
            .enumerate()
        {
            // 1. Gather pre-RoPE K rows by k_src_idx into pbs.fa_k_batch.
            //    Each row is n_kv_heads * head_dim F32 = kv_dim*4 bytes.
            gpu.kv_compact_gather(
                &scratch.pre_rope_k[fa_idx],
                &pbs.fa_k_batch,
                &scratch.parent_indices,
                kv_dim * 4,
                n_positions,
            )?;

            // 2. Apply RoPE in-place to gathered K with committed positions.
            //    Q is throwaway — fa_q_batch is large enough.
            gpu.rope_partial_interleaved_f32_batched(
                &pbs.fa_q_batch,
                &pbs.fa_k_batch,
                &scratch.kv_gather_indices,
                target.config.n_heads,
                target.config.n_kv_heads,
                target.config.head_dim,
                n_rot,
                n_rot,
                target.config.rope_theta,
                n_positions,
                0,
            )?;

            // 3. V gather via the existing kv_compact_gather pattern.
            gpu.kv_compact_gather(
                &kv.v_gpu[layer_idx],
                &scratch.kv_gather_scratch_v,
                &scratch.tape_gather_scratch,
                v_bpp,
                n_positions,
            )?;

            // 4. Quant-write K (rotated, in pbs.fa_k_batch) + V (gathered,
            //    in scratch.kv_gather_scratch_v) to the committed KV slots.
            //    All asym* and q8 KV variants supported. F16 unquantized
            //    isn't on the batched path so we panic here — see the
            //    fa_batched_ok gate in qwen35.rs:3081.
            if kv.quant_asym3 {
                let ct = kv.givens_cos.as_ref().expect("asym3 requires Givens cos");
                let st = kv.givens_sin.as_ref().expect("asym3 requires Givens sin");
                // The batched K writer expects a contiguous K source of
                // [n × n_kv_heads × head_dim] F32 — pbs.fa_k_batch is
                // exactly that. We give it the REAL kv.v_gpu as the V
                // dst (so writer indices stay in-bounds for absolute slot
                // numbers). The V values it writes are garbage (sourced
                // from pbs.fa_v_batch, leftover from the last FA layer)
                // but we OVERWRITE every committed V slot below from a
                // proper gather of the raced-but-correctly-quantized V
                // values. So the garbage V write is a transient no-op.
                gpu.kv_cache_write_asym3_batched(
                    &kv.k_gpu[layer_idx],
                    &kv.v_gpu[layer_idx],
                    &pbs.fa_k_batch,
                    &pbs.fa_v_batch,
                    &scratch.kv_gather_indices,
                    ct,
                    st,
                    n_kv_heads,
                    head_dim,
                    n_positions,
                )?;
                // V byte-gather: read pre-quantized V from raced slots
                // [position+0, position+1+acc[0], ...] into a contiguous
                // scratch, then memcpy scratch → kv.v_gpu at committed
                // slots [position..position+accept_len]. Using a scratch
                // intermediate avoids same-slot src=dst memcpys (which
                // are HIP UB) when the accept chain happens to hit the
                // rank-0 prefix early.
                gpu.kv_compact_gather(
                    &kv.v_gpu[layer_idx],
                    &scratch.kv_gather_scratch_v,
                    &scratch.tape_gather_scratch,
                    v_bpp,
                    n_positions,
                )?;
                gpu.hip.memcpy_dtod_at(
                    &kv.v_gpu[layer_idx].buf,
                    position * v_bpp,
                    &scratch.kv_gather_scratch_v.buf,
                    0,
                    n_positions * v_bpp,
                )?;
            } else {
                // TODO: asym4 / asym2 / q8 paths — same pattern as asym3
                // but with the matching kv_cache_write_*_batched call.
                // For initial Phase 2 prototype, panic so we notice if a
                // non-asym3 model accidentally enables Path B.
                panic!(
                    "Path B Phase 2 only supports asym3 KV today (got: q8={} asym4={} asym2={})",
                    kv.quant_q8, kv.quant_asym4, kv.quant_asym2
                );
            }
        }

        // ── (c) Replay GDN tape on the committed-order tape.
        target_snap.restore_to(&mut target.dn_state, gpu)?;
        gdn_tape.replay_gdn(
            gpu,
            &target.weights,
            &target.config,
            &mut target.dn_state,
            n_positions,
        )?;
        hidden_rows_written = big_n;
    } else {
        // Default slow path: re-verify the committed prefix to get a
        // linear-order tape AND correctly RoPE'd K written to committed
        // slots. ~40-50 ms cost on 27B. Path B kill is opt-in via
        // HIPFIRE_DDTREE_PATH_B_CAPTURE=1.
        hipfire_rdna::kernel_trace::record_fallback(
            "ddtree: 2nd verify forward for committed-order tape",
            &format!(
                "spine_accept={spine_accept}, force_slow={force_slow}, replay_steps={}",
                accept_len + 1
            ),
        );
        let tape_block: Vec<u32> = committed[..accept_len + 1].to_vec();
        target_snap.restore_to(&mut target.dn_state, gpu)?;
        let _tape_verify = verify_dflash_block(
            gpu,
            target,
            &tape_block,
            position,
            Some(hidden_rb),
            Some(gdn_tape),
            false,
            verify_scratch,
        )?;
        target_snap.restore_to(&mut target.dn_state, gpu)?;
        gdn_tape.replay_gdn(
            gpu,
            &target.weights,
            &target.config,
            &mut target.dn_state,
            accept_len + 1,
        )?;
        hidden_rows_written = tape_block.len();
    }

    // ── 11. Append (1 + accept_len) hidden rows to target_hidden_host ────
    // Default slow path's 2nd verify wrote accept_len+1 rows in committed
    // order → first N rows are correct. Fast path: rank-0 chain == linear
    // prefix → first N rows still correct. Path A slow path keeps tree-
    // verify's big_n rows in linearization order → CPU-gather committed
    // rows out of the block.
    let hidden_block = download_hidden_block(gpu, hidden_rb, hidden_rows_written)?;
    let row_stride = ne * h;
    if hidden_rows_written == big_n && !fast_tape_ok {
        target_hidden_host.extend_from_slice(&hidden_block[0..row_stride]);
        for i in 0..accept_len {
            let src_row = accepted_node_indices[i] + 1;
            let src_start = src_row * row_stride;
            target_hidden_host.extend_from_slice(&hidden_block[src_start..src_start + row_stride]);
        }
    } else {
        let rows_to_keep = accept_len + 1;
        target_hidden_host.extend_from_slice(&hidden_block[..rows_to_keep * row_stride]);
    }

    if debug_tm {
        let total = t_all.elapsed();
        eprintln!(
            "[ddtree-tm] draft={:.2}ms topk={:.2}ms build={:.2}ms pre_verify={:.2}ms verify={:.2}ms total={:.2}ms  (N={} accept={})",
            t_draft.as_secs_f64() * 1000.0,
            (t_topk - t_draft).as_secs_f64() * 1000.0,
            (t_build - t_topk).as_secs_f64() * 1000.0,
            (t_pre_verify - t_build).as_secs_f64() * 1000.0,
            (t_post_verify - t_pre_verify).as_secs_f64() * 1000.0,
            total.as_secs_f64() * 1000.0,
            big_n, accept_len,
        );
    }

    Ok(SpecStepResult {
        accepted: accept_len,
        bonus_token,
        drafted,
        committed,
        rollback_replay: SpecRollbackReplayKind::GdnTape,
        verify_graph_mode: verify_out.verify_graph_mode,
    })
}

/// Auxiliary DeltaNet snapshots that Path C Phase 2 needs but Phase 1
/// does not. Pre-allocated by the caller (one of each at session start)
/// and re-used across cycles. Pass `Some(...)` to enable Phase 2 (Step 2
/// + Step 3 of the PRD); pass `None` for Phase 1 behavior.
///
/// - `parent_pre_snap`: the DN state at "after position + accepted_main −
///   1", i.e. immediately before the branch's parent is forwarded. Saved
///   by the orchestrator, restored before the branch FA forward.
/// - `main_end_snap`: the DN state at "after position + accepted_main",
///   i.e. the main path's final committed state. Saved before the branch
///   FA forward. Restored on branch reject so callers see the same
///   `target.dn_state` they would have under Phase 1.
#[cfg(feature = "deltanet")]
pub struct Phase2Snapshots<'a> {
    pub parent_pre_snap: &'a mut DeltaNetSnapshot,
    pub main_end_snap: &'a mut DeltaNetSnapshot,
}

/// Path C — main-path-first lazy FA-only re-verify (PRD orchestrator).
///
/// PRD: `docs/plans/ddtree-path-c-main-path-first-from-lucebox.prd`.
///
/// **Phase 1** (`path_c_phase2 = None`): runs Step 1 only — linear verify
/// on the DDTree's greedy main chain, no branches. Output is bit-exact
/// with calling [`verify_dflash_block`] directly on the same chain (by
/// construction — the only forward run IS that linear verify).
///
/// **Phase 2** (`path_c_phase2 = Some(...)`): adds Steps 2+3 — at most
/// **one** lazy branch FA-only re-verify per cycle (the candidate sibling
/// at fork depth = `accepted_main` whose first token equals the main
/// verify's bonus). On branch accept the commit is extended by the
/// accepted branch tokens; on reject behavior matches Phase 1.
///
/// **No KV backup buffers needed**. Phase 2 lets the branch FA forward
/// freely overwrite KV slots past the main path's accept boundary
/// (`position + accepted_main + 1` onwards). Stale branch K/V written
/// past the new commit boundary is tolerated by the same mechanism that
/// makes [`spec_step_dflash`]'s rejected-tail K/V tolerable: the next
/// decode cycle's verify starts at the new commit boundary and overwrites
/// every slot it will subsequently read. See `spec_step_dflash` ~line
/// 3097 for the original write-up of this invariant.
///
/// Signature mirrors [`spec_step_ddtree_batched`] for drop-in dispatch
/// from the daemon, minus the `post_seed_snap` and `scratch` arguments
/// (this function uses `target_snap` + `path_c_phase2` snapshots instead).
#[cfg(feature = "deltanet")]
pub fn spec_step_ddtree_path_c(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    draft_weights: &DflashWeights,
    draft_cfg: &DflashConfig,
    draft_scratch: &mut DflashScratch,
    hidden_rb: &mut HiddenStateRingBuffer,
    target_hidden_host: &mut Vec<f32>,
    target_snap: &mut DeltaNetSnapshot,
    gdn_tape: &mut GdnTape,
    verify_scratch: &VerifyScratch,
    position: usize,
    seed_token: u32,
    ctx_slice: Option<usize>,
    tree_budget: usize,
    tree_topk: usize,
    path_c_phase2: Option<Phase2Snapshots<'_>>,
) -> HipResult<SpecStepResult> {
    let b = draft_cfg.block_size;
    let vocab = target.config.vocab_size;
    let h = draft_cfg.hidden;
    let ne = draft_cfg.num_extract();
    assert!(b >= 2, "spec_step_ddtree_path_c: block_size must be ≥ 2");
    assert_eq!(
        target_hidden_host.len(),
        position * ne * h,
        "target_hidden_host size mismatches position"
    );
    assert!(
        tree_topk >= 1 && tree_topk <= vocab,
        "tree_topk must be in [1, vocab]"
    );

    // ── 1+2. GPU-resident draft + per-row top-K (identical to batched path) ──
    let (top_tokens, top_log_probs) = run_dflash_draft_for_topk_gpu(
        gpu,
        target,
        draft_weights,
        draft_cfg,
        draft_scratch,
        target_hidden_host,
        position,
        seed_token,
        ctx_slice,
        b,
        tree_topk,
    )?;

    // ── 3. Build the DDTree ───────────────────────────────────────────────
    let tree = hipfire_runtime::ddtree::build_ddtree_tree_with_cutoff(
        &top_tokens,
        &top_log_probs,
        b - 1,
        tree_topk,
        tree_budget,
        ddtree_logw_cutoff(),
    );
    record_ddtree_meta_nodes(tree.num_nodes());

    // ── 3b. Empty-tree shortcut (matches spec_step_ddtree_batched). Also
    //       handles the degenerate case where build returned a tree with no
    //       direct root child (would imply main_path is empty too).
    let main_path: Vec<usize> = if tree.nodes.is_empty() {
        Vec::new()
    } else {
        hipfire_runtime::ddtree::select_main_path(&tree)
    };
    if main_path.is_empty() {
        target_snap.save_from(&target.dn_state, gpu)?;
        qwen35::forward_scratch_with_hidden(
            gpu,
            &target.weights,
            &target.config,
            seed_token,
            position,
            &mut target.kv_cache,
            &mut target.dn_state,
            &target.scratch,
            hidden_rb,
        )?;
        let logits0 = gpu.download_f32(&target.scratch.logits)?;
        let bonus = argmax_u32(&logits0);
        let hidden_block = download_hidden_block(gpu, hidden_rb, 1)?;
        target_hidden_host.extend_from_slice(&hidden_block[..ne * h]);
        return Ok(SpecStepResult {
            accepted: 0,
            bonus_token: bonus,
            drafted: vec![seed_token],
            committed: vec![seed_token, bonus],
            rollback_replay: SpecRollbackReplayKind::FullPrefill,
            verify_graph_mode: SpecVerifyGraphMode::NotApplicable,
        });
    }

    // ── 4. Build the main-path verify chain: [seed, main_path tokens…] ───
    let mut verify_tokens: Vec<u32> = Vec::with_capacity(1 + main_path.len());
    verify_tokens.push(seed_token);
    for &ni in &main_path {
        verify_tokens.push(tree.nodes[ni].token);
    }

    // ── 5. Snapshot pre-seed target DN state for tape replay below. ──────
    target_snap.save_from(&target.dn_state, gpu)?;

    // ── 6. Linear verify on the main chain. No tree mask, no linearization
    //       phase poisoning — RoPE phases match committed slots exactly.
    //       This is the entire "Step 1" of the PRD's three-step pattern.
    let graph_policy = if ddtree_path_c_verify_graph_enabled_from_env() {
        VerifyGraphPolicy::Default
    } else {
        VerifyGraphPolicy::Disabled
    };
    let main_verify_out = verify_dflash_block_with_graph_policy(
        gpu,
        target,
        &verify_tokens,
        position,
        Some(hidden_rb),
        Some(gdn_tape),
        false,
        graph_policy,
        verify_scratch,
    )?;
    let main_posterior = main_verify_out.argmax_per_pos;
    debug_assert_eq!(main_posterior.len(), 1 + main_path.len());

    // ── 7. Greedy walk on the main chain (see Phase 1 doc-comment). ──────
    let mut accepted_main: usize = 0;
    for j in 0..main_path.len() {
        let drafted_tok = tree.nodes[main_path[j]].token;
        if main_posterior[j] == drafted_tok {
            accepted_main = j + 1;
        } else {
            break;
        }
    }
    let bonus_token = main_posterior[accepted_main];

    // ── 8. Drive DN state to "main-end" via tape replay. Same as Phase 1.
    target_snap.restore_to(&mut target.dn_state, gpu)?;
    gdn_tape.replay_gdn(
        gpu,
        &target.weights,
        &target.config,
        &mut target.dn_state,
        accepted_main + 1,
    )?;

    // ── 9. Download main verify's hidden rows. download_hidden_block
    //       reads the LAST `n` rows from the ring; after main verify's
    //       writes those last `n` rows ARE the main chain's hidden states.
    //       Branch verify (if any) will overwrite this region of the ring,
    //       so we must download main rows BEFORE running it.
    let main_chain_len = 1 + main_path.len();
    let main_hidden_block = download_hidden_block(gpu, hidden_rb, main_chain_len)?;
    let row_stride = ne * h;

    // ── 10. Phase 2: lazy branch FA-only re-verify. At most one branch
    //        per cycle is structurally able to accept (PRD §"Architecture
    //        /Step 2"): the candidate is the sibling at fork depth =
    //        `accepted_main` whose first token equals `bonus_token`. All
    //        other branches' first tokens are guaranteed to mismatch the
    //        target's posterior at their fork depth (because main verify
    //        accepted main_path's child there, OR rejected with a posterior
    //        != any siblings' tokens). So one candidate at most.
    let mut accepted_branch_indices: Vec<usize> = Vec::new();
    let mut effective_bonus = bonus_token;
    let mut branch_hidden_block: Option<Vec<f32>> = None;
    // Diagnostic counters keyed by HIPFIRE_DDTREE_PATH_C_VERBOSE=1. Tracks
    // the funnel: how often does the tree even contain a sibling at the
    // right fork depth, how often does its first token match the main
    // verify's bonus, and how often does the branch FA forward then accept
    // ≥1 of its tokens. Lets us tell a "draft has no useful siblings"
    // signal apart from "draft has them but target rejects" signal.
    thread_local! {
        static PATH_C_TOTAL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static PATH_C_PHASE2: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static PATH_C_HAS_FORK_SIBLING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static PATH_C_CANDIDATE_FOUND: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static PATH_C_BRANCH_ACCEPTED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        static PATH_C_BRANCH_TOKENS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    PATH_C_TOTAL.with(|c| c.set(c.get() + 1));
    let verbose = std::env::var("HIPFIRE_DDTREE_PATH_C_VERBOSE")
        .ok()
        .as_deref()
        == Some("1");
    let mut diag_phase2 = false;
    let mut diag_fork_sibling = false;
    let mut diag_candidate = false;
    let mut diag_accept_branch: usize = 0;
    if let Some(snaps) = path_c_phase2 {
        diag_phase2 = true;
        PATH_C_PHASE2.with(|c| c.set(c.get() + 1));
        // Save the main-end DN state so we can roll back on branch reject.
        snaps.main_end_snap.save_from(&target.dn_state, gpu)?;

        // Find the unique candidate branch.
        let branches =
            hipfire_runtime::ddtree::enumerate_branches(&tree, &main_path, accepted_main);
        diag_fork_sibling = branches
            .iter()
            .any(|b| b.fork_depth as usize == accepted_main);
        if diag_fork_sibling {
            PATH_C_HAS_FORK_SIBLING.with(|c| c.set(c.get() + 1));
        }
        let candidate = branches.into_iter().find(|b| {
            b.fork_depth as usize == accepted_main
                && tree
                    .nodes
                    .get(b.chain[0])
                    .map(|n| n.token == bonus_token)
                    .unwrap_or(false)
        });
        diag_candidate = candidate.is_some();
        if diag_candidate {
            PATH_C_CANDIDATE_FOUND.with(|c| c.set(c.get() + 1));
        }

        if let Some(branch) = candidate {
            // Step 2.1: restore DN to the branch parent's pre-state.
            target_snap.restore_to(&mut target.dn_state, gpu)?;
            if accepted_main > 0 {
                gdn_tape.replay_gdn(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    accepted_main,
                )?;
            }
            // Save it: we'll restore here again on accept to replay
            // branch tape rows into the correct intermediate state.
            snaps.parent_pre_snap.save_from(&target.dn_state, gpu)?;

            // Step 2.2: run the branch FA forward. start_pos =
            // position + accepted_main is the parent's absolute slot;
            // forwarding [parent_tok, c0, c1, ...] there has the model
            // see committed RoPE phases (no linearization-slot phase
            // poisoning) and a freshly-restored DN state for LA layers.
            //
            // We pass `Some(gdn_tape)`: branch innovations are captured
            // into tape rows [0..1+chain.len()], CLOBBERING main verify's
            // captures. That's safe — main tape was already replayed in
            // step 8 to drive DN to main-end, we don't need it anymore.
            let parent_tok = if accepted_main == 0 {
                seed_token
            } else {
                tree.nodes[main_path[accepted_main - 1]].token
            };
            let mut branch_chain_tokens: Vec<u32> = Vec::with_capacity(1 + branch.chain.len());
            branch_chain_tokens.push(parent_tok);
            for &ni in &branch.chain {
                branch_chain_tokens.push(tree.nodes[ni].token);
            }
            let branch_start_pos = position + accepted_main;
            let branch_verify_out = verify_dflash_block_with_graph_policy(
                gpu,
                target,
                &branch_chain_tokens,
                branch_start_pos,
                Some(hidden_rb),
                Some(gdn_tape),
                false,
                graph_policy,
                verify_scratch,
            )?;
            let branch_posterior = branch_verify_out.argmax_per_pos;
            debug_assert_eq!(branch_posterior.len(), 1 + branch.chain.len());

            // Step 2.3: greedy walk on the branch.
            //   branch_posterior[j] = target's predict at branch_start_pos+j+1
            //   given prefix [parent, c0, ..., c_{j-1}]. Accept c_j iff
            //   branch_posterior[j] == c_j.tok.
            let mut accepted_branch: usize = 0;
            for j in 0..branch.chain.len() {
                let drafted_tok = tree.nodes[branch.chain[j]].token;
                if branch_posterior[j] == drafted_tok {
                    accepted_branch = j + 1;
                } else {
                    break;
                }
            }

            diag_accept_branch = accepted_branch;
            if accepted_branch > 0 {
                PATH_C_BRANCH_ACCEPTED.with(|c| c.set(c.get() + 1));
                PATH_C_BRANCH_TOKENS.with(|c| c.set(c.get() + accepted_branch as u32));
            }

            if accepted_branch == 0 {
                // Branch reject: restore main-end DN state. KV writes the
                // branch did at slots > position+accepted_main are stale
                // but tolerated (next cycle overwrites — see fn doc-comment).
                snaps.main_end_snap.restore_to(&mut target.dn_state, gpu)?;
            } else {
                // Branch accept: extend commit by accepted_branch tokens.
                // Step 3: drive DN state to "after position + accepted_main +
                // accepted_branch" via tape replay on the branch tape we
                // just captured (rows [0..1+accepted_branch]).
                snaps
                    .parent_pre_snap
                    .restore_to(&mut target.dn_state, gpu)?;
                gdn_tape.replay_gdn(
                    gpu,
                    &target.weights,
                    &target.config,
                    &mut target.dn_state,
                    1 + accepted_branch,
                )?;

                // Branch hidden rows (1 + chain.len() rows for [parent,
                // c0..c_{chain.len()-1}]). Download now while they're the
                // most-recent ring writes; we'll skip parent's row at index 0
                // (it's a duplicate of the corresponding main verify row).
                let bb = download_hidden_block(gpu, hidden_rb, 1 + branch.chain.len())?;
                branch_hidden_block = Some(bb);

                // Update the bonus token to the branch's predict-after-last-
                // accepted slot (= branch_posterior[accepted_branch] —
                // same off-by-one convention as the main greedy walk).
                effective_bonus = branch_posterior[accepted_branch];

                // Capture which branch nodes we accepted so we can build
                // the final committed/drafted lists once we're out of the
                // Phase 2 block (where the borrow on `branch.chain` ends).
                accepted_branch_indices.extend_from_slice(&branch.chain[..accepted_branch]);
            }
        }
    }

    // ── 11. Build committed + drafted sequences. Includes any accepted
    //        branch tokens (empty when Phase 2 is off, no candidate, or
    //        candidate rejected).
    let total_accepted = accepted_main + accepted_branch_indices.len();
    let mut committed: Vec<u32> = Vec::with_capacity(total_accepted + 2);
    committed.push(seed_token);
    for j in 0..accepted_main {
        committed.push(tree.nodes[main_path[j]].token);
    }
    for &ni in &accepted_branch_indices {
        committed.push(tree.nodes[ni].token);
    }
    committed.push(effective_bonus);

    let mut drafted: Vec<u32> =
        Vec::with_capacity(1 + main_path.len() + accepted_branch_indices.len());
    drafted.push(seed_token);
    for &ni in &main_path {
        drafted.push(tree.nodes[ni].token);
    }
    for &ni in &accepted_branch_indices {
        drafted.push(tree.nodes[ni].token);
    }

    // ── 12. Append accepted hidden rows to target_hidden_host. Same row
    //        accounting as spec_step_dflash: keep `1 + accepted_count`
    //        rows (seed + accepted committed); the bonus-token row is
    //        deliberately NOT appended because its hidden was captured at
    //        a wrong-token slot (will materialize correctly on next cycle's
    //        verify). See spec_step_dflash §"step 9" comment block.
    let main_rows_to_keep = accepted_main + 1; // seed + accepted main
    target_hidden_host.extend_from_slice(&main_hidden_block[..main_rows_to_keep * row_stride]);
    if let Some(bb) = &branch_hidden_block {
        // Branch block layout: row 0 = parent (duplicate), rows
        // [1..1+accepted_branch] = c_0 .. c_{accepted_branch-1}.
        let start = row_stride;
        let end = (1 + accepted_branch_indices.len()) * row_stride;
        target_hidden_host.extend_from_slice(&bb[start..end]);
    }

    if verbose {
        let total = PATH_C_TOTAL.with(|c| c.get());
        let p2 = PATH_C_PHASE2.with(|c| c.get());
        let fs = PATH_C_HAS_FORK_SIBLING.with(|c| c.get());
        let cf = PATH_C_CANDIDATE_FOUND.with(|c| c.get());
        let ba = PATH_C_BRANCH_ACCEPTED.with(|c| c.get());
        let bt = PATH_C_BRANCH_TOKENS.with(|c| c.get());
        let mean_branch = if ba > 0 { bt as f32 / ba as f32 } else { 0.0 };
        let cand_rate = if p2 > 0 {
            100.0 * cf as f32 / p2 as f32
        } else {
            0.0
        };
        let accept_rate = if cf > 0 {
            100.0 * ba as f32 / cf as f32
        } else {
            0.0
        };
        eprintln!(
            "[path-c] cycle: phase2={} acc_main={} fork_sibling={} candidate={} accept_branch={} \
             | cumul: cycles={} phase2={} fork_sib={} cand={} ({:.1}% of phase2) \
             accept={} ({:.1}% of cand) mean_branch_tok={:.2}",
            diag_phase2,
            accepted_main,
            diag_fork_sibling,
            diag_candidate,
            diag_accept_branch,
            total,
            p2,
            fs,
            cf,
            cand_rate,
            ba,
            accept_rate,
            mean_branch,
        );
    }

    Ok(SpecStepResult {
        accepted: total_accepted,
        bonus_token: effective_bonus,
        drafted,
        committed,
        rollback_replay: SpecRollbackReplayKind::GdnTape,
        verify_graph_mode: main_verify_out.verify_graph_mode,
    })
}

/// Seed `target_hidden_host` from the prompt by running the target over
/// each prompt token one at a time with hidden-state extraction enabled.
/// This is a slow but correct MVP path — the target already ran a fast
/// prefill earlier; this exists only to populate `hidden_rb` + host vec
/// with the prompt's layer-selected hidden states.
///
/// Callers with a fast-path prefill that already populates `hidden_rb`
/// should skip this and just call `download_hidden_block(hidden_rb, len)`
/// instead. For MVP we eat the redundant work because it's a one-shot
/// cost at session start.
/// Prefill the prompt, optionally extracting target hidden states for a drafter.
///
/// `hidden_rb: None` is the drafter-free case: the prompt is still prefilled —
/// KV and DeltaNet state are what the target needs regardless — but no hidden
/// states are extracted and nothing is downloaded, because only a drafter ever
/// reads them.
pub fn seed_target_hidden_from_prompt(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    mut hidden_rb: Option<&mut HiddenStateRingBuffer>,
    target_hidden_host: &mut Vec<f32>,
    prompt_tokens: &[u32],
) -> HipResult<()> {
    // One batched prefill populates hidden_rb + KV + dn_state in a single
    // forward (`forward_prefill_batch` falls back to per-token internally
    // where the fast path does not apply).
    prefill_target_capture_hidden(gpu, target, hidden_rb.as_deref_mut(), prompt_tokens)?;
    // Gather the just-written rows from the ring buffer. Only a drafter reads
    // them, so with no ring there is nothing to gather.
    if let Some(hidden_rb) = hidden_rb.as_deref() {
        let block = download_hidden_block(gpu, hidden_rb, prompt_tokens.len())?;
        target_hidden_host.extend_from_slice(&block);
    }
    Ok(())
}

/// [`seed_target_hidden_from_prompt`] without the host copy: the prompt's
/// hidden rows stay in `hidden_rb` for the caller to scatter on the GPU and
/// download (`download_hidden_block`) once the first token is out -- the
/// download and its host reshuffle are ~0.2 s of a 2.7K-token 27B prompt.
pub fn prefill_target_capture_hidden(
    gpu: &mut Gpu,
    target: &mut ModelSlot,
    hidden_rb: Option<&mut HiddenStateRingBuffer>,
    prompt_tokens: &[u32],
) -> HipResult<()> {
    target.reset_state(gpu);
    qwen35::forward_prefill_batch(
        gpu,
        &target.weights,
        &target.config,
        prompt_tokens,
        0,
        &mut target.kv_cache,
        &mut target.dn_state,
        &target.scratch,
        hidden_rb,
        None,
        None,
        None,
    )
}

/// Mirror a TriAttention KV eviction into the DFlash draft's GPU-resident
/// `target_hidden` and `target_hidden_abs_positions`, so the draft's cross-
/// attention sees the same subset of context target now has.
///
/// `retain_mask` is the source-position retain selection returned by
/// `EvictionCtx::maybe_evict` (ascending, length == budget). An empty
/// `retain_mask` is a no-op — the caller should have skipped calling this
/// (CASK m-fold path returns empty because merged slots don't map cleanly
/// to a single source position).
///
/// Implementation: download the relevant `physical` rows of `target_hidden`,
/// reorder to `budget` rows on the host per `retain_mask`, upload back. Runs
/// at eviction cadence (~once per β decoded tokens) so the PCIe round-trip
/// is amortized — perf impact is small relative to the τ recovery.
///
/// Post-conditions:
/// - `draft_scratch.target_hidden_abs_positions` has exactly `budget` entries,
///   each pulled from `retain_mask[i]` of the pre-eviction abs_positions.
/// - `draft_scratch.target_hidden` GPU slots [0..budget) hold the retained
///   rows in ascending source order.
/// - `draft_scratch.uploaded_target_hidden_rows = budget` so the next
///   draft_forward sees the compacted layout as already-uploaded.
pub fn apply_eviction_retain_to_draft(
    gpu: &mut hipfire_rdna::Gpu,
    draft_scratch: &mut dflash::DflashScratch,
    retain_mask: &[u32],
    ne: usize,
    h: usize,
    physical: usize,
) -> HipResult<()> {
    if retain_mask.is_empty() {
        return Ok(());
    }
    let row_floats = ne * h;
    // Download only the populated prefix of target_hidden. `alloc_tensor`
    // is sized to max_ctx_len — we just need `physical` rows.
    let mut host = vec![0f32; physical * row_floats];
    {
        let bytes: &mut [u8] = unsafe {
            std::slice::from_raw_parts_mut(
                host.as_mut_ptr() as *mut u8,
                host.len() * std::mem::size_of::<f32>(),
            )
        };
        gpu.hip
            .memcpy_dtoh(bytes, &draft_scratch.target_hidden.buf)?;
    }
    let budget = retain_mask.len();
    let mut compacted = Vec::with_capacity(budget * row_floats);
    let mut new_abs = Vec::with_capacity(budget);
    for &src_idx in retain_mask {
        let s = src_idx as usize;
        let row = &host[s * row_floats..(s + 1) * row_floats];
        compacted.extend_from_slice(row);
        new_abs.push(
            *draft_scratch
                .target_hidden_abs_positions
                .get(s)
                .expect("retain_mask index out of range for abs_positions"),
        );
    }
    let dst_bytes = budget * row_floats * std::mem::size_of::<f32>();
    let compacted_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(compacted.as_ptr() as *const u8, dst_bytes) };
    gpu.hip
        .memcpy_htod(&draft_scratch.target_hidden.buf, compacted_bytes)?;
    draft_scratch.target_hidden_abs_positions = new_abs;
    draft_scratch.uploaded_target_hidden_rows = budget;
    // The per-layer k_ctx/v_ctx projection cache is indexed by the
    // pre-eviction row layout. After compaction it's stale — rebuild on
    // the next draft_forward. One slow cycle per eviction is fine.
    draft_scratch.invalidate_draft_ctx_cache();
    Ok(())
}

/// Compact the CPU-side `target_hidden_host` shadow after a TriAttention/CASK
/// eviction so it stays in lockstep with the GPU-resident `target_hidden`
/// (which [`apply_eviction_retain_to_draft`] compacts to `retain_mask.len()`
/// rows).
pub fn compact_target_hidden_host(
    target_hidden_host: &mut Vec<f32>,
    retain_mask: &[u32],
    ne: usize,
    h: usize,
) {
    if retain_mask.is_empty() {
        return;
    }
    let row_floats = ne * h;
    let mut compacted = Vec::with_capacity(retain_mask.len() * row_floats);
    for &src_idx in retain_mask {
        let start = src_idx as usize * row_floats;
        compacted.extend_from_slice(&target_hidden_host[start..start + row_floats]);
    }
    *target_hidden_host = compacted;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn a_supplied_spine_is_not_bounded_by_the_no_drafter_fallback() {
        // The regression. `requested_block_size(None, None)` is 1 and rightly so
        // (see the next test) -- but bounding a spine by it discarded the spine
        // on every step, so drafter-free n-gram spec decode never speculated:
        // 9321 drafted / 0 accepted on gfx1103, 8% slower than plain AR.
        let spine: Vec<u32> = (0..16).collect();
        let requested_b = requested_block_size(None, None);
        assert_eq!(
            effective_block_size(Some(&spine), requested_b, Some(64)),
            17,
            "spine must supply the width when nothing else does"
        );
        // Bounded by the verify scratch, which is what the verify asserts on.
        assert_eq!(effective_block_size(Some(&spine), requested_b, Some(8)), 8);
        // An empty spine still means "do not speculate".
        assert_eq!(effective_block_size(Some(&[]), requested_b, Some(64)), 1);
        // A drafter or an override is authoritative: unchanged behaviour.
        assert_eq!(effective_block_size(Some(&spine), 4, None), 4);
        assert_eq!(effective_block_size(None, 4, None), 4);
    }

    #[test]
    fn a_step_with_no_drafter_and_no_cap_does_not_speculate() {
        // b == 1 is the no-speculation step: verify the seed, commit the bonus,
        // one target forward. Without this a drafter-free caller that supplied
        // no spine would ask for a block it has nothing to fill.
        assert_eq!(requested_block_size(None, None), 1);
        // A drafter-free caller normally DOES cap it — the n-gram max spine.
        assert_eq!(requested_block_size(Some(16), None), 16);
        // With a drafter the trained block size still applies untouched, and an
        // explicit override still wins over it.
        assert_eq!(requested_block_size(None, Some(16)), 16);
        assert_eq!(requested_block_size(Some(4), Some(16)), 4);
    }

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// Serialize the env-var tests, tolerating a poisoned lock.
    ///
    /// The guarded state is process env, not an invariant a panic can corrupt,
    /// so poisoning carries no information. Propagating it did active harm: one
    /// failing assertion took a sibling test down with a `PoisonError`, so a
    /// single stale assertion was reported as two unrelated failures.
    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn explicit_hidden_extract_layers_require_a_unique_increasing_subset() {
        assert!(validate_hidden_extract_layers(4, &[0, 1, 3], 8, 16, 4).is_ok());
        assert!(validate_hidden_extract_layers(4, &[1, 1], 8, 16, 4).is_err());
        assert!(validate_hidden_extract_layers(4, &[2, 1], 8, 16, 4).is_err());
        assert!(validate_hidden_extract_layers(4, &[4], 8, 16, 4).is_err());
        assert!(validate_hidden_extract_layers(4, &[0], 8, 4, 5).is_err());
    }

    #[test]
    fn compact_target_hidden_host_keeps_selected_rows() {
        let (ne, h) = (1usize, 2usize);
        let mut thh = vec![
            0.0, 1.0, // row 0
            2.0, 3.0, // row 1
            4.0, 5.0, // row 2
            6.0, 7.0, // row 3
        ];
        compact_target_hidden_host(&mut thh, &[0, 2, 3], ne, h);
        assert_eq!(thh, vec![0.0, 1.0, 4.0, 5.0, 6.0, 7.0]);
        assert_eq!(thh.len(), 3 * ne * h);
    }

    #[test]
    fn compact_target_hidden_host_empty_mask_is_noop() {
        let mut thh = vec![1.0, 2.0, 3.0, 4.0];
        compact_target_hidden_host(&mut thh, &[], 2, 1);
        assert_eq!(thh, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn dflash_gdn_tape_replay_uses_actual_verify_eligibility() {
        // Opted in: still gated on BOTH eligibility terms.
        assert!(dflash_use_gdn_tape_replay(true, true, true));
        assert!(!dflash_use_gdn_tape_replay(false, true, true));
        assert!(!dflash_use_gdn_tape_replay(true, false, true));
        // Default (no opt-in) declines even when both terms say yes — the
        // tape replay diverges from AR, so FullPrefill is the default.
        assert!(!dflash_use_gdn_tape_replay(true, true, false));
    }

    #[test]
    fn dflash_serial_rollback_replay_is_conservative_default() {
        let _guard = env_lock();
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_REPLAY");
        }
        assert!(dflash_force_serial_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_REPLAY", "0");
        }
        assert!(!dflash_force_serial_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_REPLAY", "1");
        }
        assert!(dflash_force_serial_rollback_replay_from_env());
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_REPLAY");
        }
    }

    #[test]
    fn dflash_live_rollback_allows_fast_tape_when_explicitly_opted_in() {
        assert!(!dflash_force_serial_rollback_replay(false, true, false));
        // no tape + batched replay opted in => NOT serial (the compact case)
        assert!(!dflash_force_serial_rollback_replay(true, false, true));
        assert!(dflash_force_serial_rollback_replay(true, false, false));
        assert!(dflash_force_serial_rollback_replay(true, true, false));
        assert!(dflash_force_serial_rollback_replay(true, false, false));
        assert!(dflash_force_serial_rollback_replay(false, false, false));
    }

    #[test]
    fn dflash_prefix_verify_rollback_replay_is_opt_in() {
        let _guard = env_lock();
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY");
        }
        assert!(!dflash_prefix_verify_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY", "1");
        }
        assert!(dflash_prefix_verify_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY", "true");
        }
        assert!(dflash_prefix_verify_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY", "0");
        }
        assert!(!dflash_prefix_verify_rollback_replay_from_env());
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_PREFIX_VERIFY");
        }
    }

    #[test]
    fn dflash_verify_frame_rollback_replay_is_opt_in() {
        let _guard = env_lock();
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES");
        }
        assert!(!dflash_verify_frame_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES", "1");
        }
        assert!(dflash_verify_frame_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES", "true");
        }
        assert!(dflash_verify_frame_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES", "0");
        }
        assert!(!dflash_verify_frame_rollback_replay_from_env());
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_VERIFY_FRAMES");
        }
    }

    /// Default-OFF since 82b537930, which measured the replay's *inputs* as
    /// wrong (`wo_residual_in[0]`, mean_abs 1.30e-2) and found that skipping it
    /// makes all four drafters commit byte-identical tokens to `--ar-baseline`
    /// while running ~30% faster. This asserts that opt-in contract.
    #[test]
    fn dflash_serial_tape_rollback_replay_is_opt_in() {
        let _guard = env_lock();
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE");
        }
        assert!(!dflash_serial_tape_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE", "1");
        }
        assert!(dflash_serial_tape_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE", "true");
        }
        assert!(dflash_serial_tape_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE", "0");
        }
        assert!(!dflash_serial_tape_rollback_replay_from_env());
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_SERIAL_TAPE");
        }
    }

    #[test]
    fn dflash_rollback_compare_is_opt_in_diagnostic() {
        let _guard = env_lock();
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_COMPARE");
        }
        assert!(!dflash_compare_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_COMPARE", "1");
        }
        assert!(dflash_compare_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_COMPARE", "true");
        }
        assert!(dflash_compare_rollback_replay_from_env());
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_COMPARE", "0");
        }
        assert!(!dflash_compare_rollback_replay_from_env());
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_COMPARE");
        }
    }

    #[test]
    fn dflash_rollback_logit_compare_steps_default_and_cap() {
        let _guard = env_lock();
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_LOGIT_COMPARE_STEPS");
        }
        assert_eq!(dflash_rollback_logit_compare_steps_from_env(), 1);
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_LOGIT_COMPARE_STEPS", "0");
        }
        assert_eq!(dflash_rollback_logit_compare_steps_from_env(), 1);
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_LOGIT_COMPARE_STEPS", "4");
        }
        assert_eq!(dflash_rollback_logit_compare_steps_from_env(), 4);
        unsafe {
            std::env::set_var("HIPFIRE_DFLASH_ROLLBACK_LOGIT_COMPARE_STEPS", "32");
        }
        assert_eq!(dflash_rollback_logit_compare_steps_from_env(), 8);
        unsafe {
            std::env::remove_var("HIPFIRE_DFLASH_ROLLBACK_LOGIT_COMPARE_STEPS");
        }
    }

    #[test]
    fn spec_rollback_parity_admits_single_session_accept_and_reject_paths() {
        let accept = spec_rollback_parity_decision(32, 3, 5, 4, 36);
        assert!(accept.allow_single_session);
        assert!(!accept.allow_multi_request_verify_batch);
        assert_eq!(accept.next_position, 36);
        assert_eq!(
            accept.reason,
            "multi_request_verify_batch_disabled_pending_rollback_parity"
        );

        let reject = spec_rollback_parity_decision(32, 0, 2, 4, 33);
        assert!(reject.allow_single_session);
        assert!(!reject.allow_multi_request_verify_batch);
        assert_eq!(reject.next_position, 33);
    }

    #[test]
    fn spec_rollback_replay_kind_labels_are_stable() {
        assert_eq!(SpecRollbackReplayKind::GdnTape.as_str(), "gdn_tape");
        assert_eq!(
            SpecRollbackReplayKind::BatchedPrefill.as_str(),
            "batched_prefill"
        );
        assert_eq!(SpecRollbackReplayKind::FullPrefill.as_str(), "full_prefill");
        assert_eq!(
            SpecRollbackReplayKind::PrefixVerify.as_str(),
            "prefix_verify"
        );
        assert_eq!(SpecRollbackReplayKind::SerialTape.as_str(), "serial_tape");
        assert_eq!(
            SpecRollbackReplayKind::VerifyComplete.as_str(),
            "verify_complete"
        );
    }

    #[test]
    fn spec_verify_graph_mode_labels_are_stable() {
        assert_eq!(
            SpecVerifyGraphMode::NotApplicable.as_str(),
            "not_applicable"
        );
        assert_eq!(SpecVerifyGraphMode::Direct.as_str(), "direct");
        assert_eq!(SpecVerifyGraphMode::Warmup.as_str(), "warmup");
        assert_eq!(SpecVerifyGraphMode::Capture.as_str(), "capture");
        assert_eq!(SpecVerifyGraphMode::Replay.as_str(), "replay");
    }

    #[test]
    fn spec_rollback_parity_decision_for_step_derives_replay_boundary() {
        let full_accept_step = SpecStepResult {
            accepted: 3,
            bonus_token: 17,
            drafted: vec![3, 5, 7, 11],
            committed: vec![2, 5, 7, 11, 17],
            rollback_replay: SpecRollbackReplayKind::GdnTape,
            verify_graph_mode: SpecVerifyGraphMode::Replay,
        };
        let full_accept = spec_rollback_parity_decision_for_step(32, &full_accept_step);
        assert!(full_accept.allow_single_session);
        assert!(!full_accept.allow_multi_request_verify_batch);
        assert_eq!(full_accept.accepted, 3);
        assert_eq!(full_accept.committed_len, 5);
        assert_eq!(full_accept.ar_replay_start, 36);
        assert_eq!(full_accept.next_position, 36);

        let reject_step = SpecStepResult {
            accepted: 0,
            bonus_token: 19,
            drafted: vec![3, 5, 7, 11],
            committed: vec![2, 19],
            rollback_replay: SpecRollbackReplayKind::GdnTape,
            verify_graph_mode: SpecVerifyGraphMode::Replay,
        };
        let reject = spec_rollback_parity_decision_for_step(32, &reject_step);
        assert!(reject.allow_single_session);
        assert!(!reject.allow_multi_request_verify_batch);
        assert_eq!(reject.ar_replay_start, 33);
        assert_eq!(reject.next_position, 33);
    }

    #[test]
    fn spec_rollback_parity_decision_for_step_rejects_corrupt_step_shape() {
        let corrupt_step = SpecStepResult {
            accepted: 2,
            bonus_token: 17,
            drafted: vec![3, 5, 7, 11],
            committed: vec![2, 5, 17],
            rollback_replay: SpecRollbackReplayKind::GdnTape,
            verify_graph_mode: SpecVerifyGraphMode::Replay,
        };
        let decision = spec_rollback_parity_decision_for_step(32, &corrupt_step);
        assert!(!decision.allow_single_session);
        assert!(!decision.allow_multi_request_verify_batch);
        assert_eq!(decision.reason, "commit_shape_mismatch");
    }

    #[test]
    fn spec_rollback_parity_rejects_bad_replay_or_commit_shape() {
        let empty_commit = spec_rollback_parity_decision(32, 0, 0, 4, 32);
        assert!(!empty_commit.allow_single_session);
        assert!(!empty_commit.allow_multi_request_verify_batch);
        assert_eq!(empty_commit.reason, "empty_commit");

        let replay_mismatch = spec_rollback_parity_decision(32, 1, 3, 4, 32);
        assert!(!replay_mismatch.allow_single_session);
        assert_eq!(
            replay_mismatch.reason,
            "ar_replay_does_not_start_at_commit_boundary"
        );

        let shape_mismatch = spec_rollback_parity_decision(32, 1, 2, 4, 34);
        assert!(!shape_mismatch.allow_single_session);
        assert_eq!(shape_mismatch.reason, "commit_shape_mismatch");

        let impossible_accept = spec_rollback_parity_decision(32, 5, 7, 4, 38);
        assert!(!impossible_accept.allow_single_session);
        assert_eq!(impossible_accept.reason, "accepted_prefix_exceeds_verify");
    }

    #[test]
    fn dflash_extended_verify_graph_is_moe_greedy_only() {
        assert!(dflash_moe_verify_graph_lmhead_eligible(
            256, false, false, None
        ));
        assert!(!dflash_moe_verify_graph_lmhead_eligible(
            0, false, false, None
        ));
        assert!(!dflash_moe_verify_graph_lmhead_eligible(
            256, true, false, None
        ));
        assert!(!dflash_moe_verify_graph_lmhead_eligible(
            256, false, true, None
        ));
        assert!(!dflash_moe_verify_graph_lmhead_eligible(
            256,
            false,
            false,
            Some("0")
        ));
    }

    #[test]
    fn dflash_verify_graph_is_default_on_with_explicit_disable() {
        assert!(dflash_verify_graph_enabled_from_env_value(None));
        assert!(dflash_verify_graph_enabled_from_env_value(Some("1")));
        assert!(dflash_verify_graph_enabled_from_env_value(Some("true")));
        assert!(dflash_verify_graph_enabled_from_env_value(Some("on")));
        assert!(dflash_verify_graph_enabled_from_env_value(Some("yes")));
        assert!(!dflash_verify_graph_enabled_from_env_value(Some("0")));
        assert!(!dflash_verify_graph_enabled_from_env_value(Some("false")));
        assert!(!dflash_verify_graph_enabled_from_env_value(Some("off")));
        assert!(!dflash_verify_graph_enabled_from_env_value(Some("no")));
        assert!(dflash_verify_graph_enabled_from_env_value(Some("auto")));
    }

    #[test]
    fn ddtree_path_c_verify_graph_is_explicit_opt_in() {
        assert!(!ddtree_path_c_verify_graph_enabled_from_env_value(None));
        assert!(!ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "0"
        )));
        assert!(!ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "false"
        )));
        assert!(!ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "off"
        )));
        assert!(!ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "no"
        )));
        assert!(!ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "auto"
        )));
        assert!(ddtree_path_c_verify_graph_enabled_from_env_value(Some("1")));
        assert!(ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "true"
        )));
        assert!(ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "on"
        )));
        assert!(ddtree_path_c_verify_graph_enabled_from_env_value(Some(
            "yes"
        )));
    }

    #[test]
    fn dflash_draft_ffn_graph_is_moe_plain_dflash_only() {
        assert!(dflash_moe_draft_ffn_graph_eligible(
            256, false, false, false, None
        ));
        assert!(!dflash_moe_draft_ffn_graph_eligible(
            0, false, false, false, None
        ));
        assert!(!dflash_moe_draft_ffn_graph_eligible(
            256, true, false, false, None
        ));
        assert!(!dflash_moe_draft_ffn_graph_eligible(
            256, false, true, false, None
        ));
        assert!(!dflash_moe_draft_ffn_graph_eligible(
            256, false, false, true, None
        ));
        assert!(!dflash_moe_draft_ffn_graph_eligible(
            256,
            false,
            false,
            false,
            Some("0")
        ));
    }
}
