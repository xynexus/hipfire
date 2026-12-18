// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5 decode: the per-token / batched decode-step kernels and the
//! batch-decode driver, plus the decode-capability/signature validators the
//! request loop runs before admitting a batched-decode request.
//!
//! Covers the fused-dense and grouped-MoE native/layer-chunked decode kernels,
//! the serial reference, chunk-range planning, decode scratch allocation, and
//! the runtime-surface / session-signature / model-capability validators.
//! Extracted verbatim from the former `main.rs` monolith (no behavior change);
//! items called from `main.rs` are `pub`.

use std::time::Instant;

use hipfire_arch_qwen35::qwen35;
use hipfire_generate::{
    qwen35_decode_batch_requested_auto, qwen35_decode_batch_scheduler_metadata,
    qwen35_generate_batch_decode_step_done_json,
    qwen35_grouped_moe_decode_auto_latency_gate_passed, select_qwen35_decode_batch_backend,
    GenerateBatchDecodeEnvelope, GenerateBatchDecodeSession, GenerateBatchPrefillEnvelope,
    Qwen35DecodeBatchBackend, Qwen35DecodeBatchStepResult, Qwen35DecodeTokenOutcome,
};
use hipfire_model::{is_qwen35_dense_arch_id, is_qwen35_family_arch_id, is_qwen35_moe_arch_id};
use hipfire_state::model_worker_runtime_view_json;

use crate::model::LoadedModel;
use crate::session::{
    loaded_model_state_arena_backend, loaded_model_worker_runtime_view, qwen35_activate_session,
    qwen35_restore_or_error, qwen35_save_active_session,
    sequence_state_arena_resident_session_count, Qwen35RequestSessionState,
};

// ── Batch-decode admission validators ──────────────────────────────────────
// Run before a `generate_batch_decode_step` request is admitted: confirm the
// loaded model's arch/pp/KV/state and the per-session state signatures match
// what the fused-dense / grouped-MoE decode kernels require, else fall back to
// the serial path or reject with a clear error.

/// Gate: batched decode is single-GPU qwen35/qwen35-moe only, and incompatible
/// with DFlash or active eviction.
pub fn validate_qwen35_decode_batch_runtime_surface(
    arch_id: u32,
    pp: usize,
    dflash_loaded: bool,
    eviction_active: bool,
) -> Result<(), String> {
    if !is_qwen35_family_arch_id(arch_id) || pp != 1 {
        return Err(format!(
            "generate_batch_decode_step currently supports single-GPU qwen35/qwen35-moe only (arch_id={arch_id} pp={pp})"
        ));
    }
    // A loaded drafter no longer refuses the batched decode. The batched path never
    // speculates — it advances every resident session by one real token — and nothing
    // here touches `DflashState`, so the old refusal was "never validated" rather than
    // "known to corrupt". Verified 2026-09-05: with a sibling drafter loaded, batched
    // decode produces correct output at N=1..8.
    //
    // WHETHER to batch a drafter-loaded model is a routing question, not a capability
    // one, and it is answered in the server by `spec_batch_threshold` — speculation
    // lives on the legacy path, so the choice is between paths, not inside this one.
    let _ = dflash_loaded;
    if eviction_active {
        return Err(
            "generate_batch_decode_step is not supported with active eviction state".to_string(),
        );
    }
    Ok(())
}

/// Capture a session's KV/DeltaNet quant state signature, compared across
/// sessions to confirm a batch can share the fused kernel.
pub fn qwen35_fused_dense_decode_signature(
    state: &Qwen35RequestSessionState,
) -> qwen35::DensePrefillSessionBatchStateSignature {
    qwen35::DensePrefillSessionBatchStateSignature {
        kv_physical_cap: state.kv_cache().physical_cap,
        kv_compact_offset: state.kv_cache().compact_offset,
        kv_quantized: state.kv_cache().quantized,
        kv_quant_q8: state.kv_cache().quant_q8,
        kv_quant_kvarn: state.kv_cache().quant_kvarn,
        kv_quant_asym2: state.kv_cache().quant_asym2,
        kv_quant_asym3: state.kv_cache().quant_asym3,
        kv_quant_asym4: state.kv_cache().quant_asym4,
        kv_quant_fwht: state.kv_cache().quant_fwht,
        dn_quant: state.dn_state().quant,
    }
}

/// Validate that a batch of dense-decode session signatures satisfies the
/// fused-prefix full-precision contract.
pub fn validate_qwen35_fused_dense_decode_session_signatures(
    config: &qwen35::Qwen35Config,
    signatures: &[qwen35::DensePrefillSessionBatchStateSignature],
    session_count: usize,
) -> Result<(), String> {
    let execution_plan = qwen35::DensePrefillSessionBatchExecutionPlan {
        rounds: Vec::new(),
        state_routes: Vec::new(),
        total_rows: session_count,
        max_rows_per_round: session_count,
        multi_state_rounds: 1,
        multi_state_prefix_rounds: 1,
        multi_state_prefix_rows: session_count,
    };
    qwen35::validate_dense_prefill_session_batch_fused_prefix_full_precision_contract(
        config,
        signatures,
        &execution_plan,
        qwen35::qwen35_kvarn_fused_batch_enabled(),
    )
}

/// Validate a batch of grouped-MoE decode session signatures against the q8
/// state contract.
pub fn validate_qwen35_grouped_moe_decode_session_signatures(
    config: &qwen35::Qwen35Config,
    signatures: &[qwen35::DensePrefillSessionBatchStateSignature],
    session_count: usize,
    arch: &str,
    allow_kvarn: bool,
) -> Result<(), String> {
    let execution_plan = qwen35::DensePrefillSessionBatchExecutionPlan {
        rounds: Vec::new(),
        state_routes: Vec::new(),
        total_rows: session_count,
        max_rows_per_round: session_count,
        multi_state_rounds: 1,
        multi_state_prefix_rounds: 1,
        multi_state_prefix_rows: session_count,
    };
    qwen35::validate_grouped_moe_prefill_session_batch_state_contract(
        config,
        signatures,
        &execution_plan,
        arch,
        allow_kvarn,
    )
}

/// Confirm the loaded model is dense Qwen35 (arch_id 5) with FP32 KV + DeltaNet
/// state and fused-kernel-compatible weights — the model-level gate for the
/// fused-dense decode path.
pub fn validate_qwen35_fused_dense_decode_model_capability(
    m: &LoadedModel,
    session_count: usize,
) -> Result<(), String> {
    if !is_qwen35_dense_arch_id(m.arch_id) {
        return Err(format!(
            "qwen35 fused dense decode requires dense Qwen35 arch_id=5; loaded arch_id={}",
            m.arch_id
        ));
    }
    let _ = session_count;
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 fused dense decode requires qwen35 config".to_string())?;
    if config.num_experts != 0 || config.has_shared_expert {
        return Err(
            "qwen35 fused dense decode supports dense Qwen35 only; grouped-MoE stays serial_reference"
                .to_string(),
        );
    }
    let kv_mode = m
        .q35_kv_mode
        .as_deref()
        .ok_or_else(|| "qwen35 fused dense decode requires known KV mode".to_string())?;
    // FP32 or plain Q8 KV. The decode chunk reuses `forward_prefill_dense_session_batch`,
    // which branches its per-layer KV write/attention on Q8 (the quant-dense
    // prefill port). KVarN joined that list once the dense body gained its own
    // routed window-write + flush + routed-attention arms; asym/turbo still have
    // no fused kernel and fall back to serial_reference here.
    let kvarn_ok = kv_mode.starts_with("kvarn") && qwen35::qwen35_kvarn_fused_batch_enabled();
    if !matches!(kv_mode, "fp32" | "f32" | "q8" | "int8") && !kvarn_ok {
        return Err(format!(
            "qwen35 fused dense decode requires FP32, plain Q8{} KV state; loaded kv_mode={kv_mode}; use HIPFIRE_QWEN35_DECODE_BATCH=serial",
            if qwen35::qwen35_kvarn_fused_batch_enabled() { " or KVarN" } else { "" },
        ));
    }
    let state_quant = m.q35_state_quant.ok_or_else(|| {
        "qwen35 fused dense decode requires known DeltaNet state quant".to_string()
    })?;
    // FP32 | FP16. The decode chunk reuses `forward_prefill_dense_session_batch`, which
    // now selects the routed DeltaNet arm from the rows' own `dn_state.quant`, so the
    // FP16 arm added for the prefix serves decode unchanged. Narrower state (Q8 and
    // below) still has no routed arm.
    if !matches!(
        state_quant,
        qwen35::StateQuant::FP32 | qwen35::StateQuant::FP16
    ) {
        return Err(format!(
            "qwen35 fused dense decode has FP32 and FP16 routed DeltaNet arms only; loaded state={state_quant:?}; use HIPFIRE_QWEN35_DECODE_BATCH=serial"
        ));
    }
    let weights = m
        .q35_weights
        .as_ref()
        .ok_or_else(|| "qwen35 fused dense decode requires qwen35 weights".to_string())?;
    qwen35::validate_dense_prefill_session_batch_fused_prefix_full_precision_weights(weights)
        .map_err(|e| format!("qwen35 fused dense decode unsupported weights: {e}"))?;
    if m.q35_scratch.is_none() {
        return Err("qwen35 fused dense decode requires single-GPU qwen35 scratch".to_string());
    }
    Ok(())
}

/// Model-level gate for the grouped-MoE decode path: Qwen35 MoE (arch_id 6),
/// ≥2 sessions, grouped-MoE config + scratch present.
pub fn validate_qwen35_grouped_moe_decode_model_capability(
    m: &LoadedModel,
    session_count: usize,
    arch: &str,
) -> Result<(), String> {
    if !is_qwen35_moe_arch_id(m.arch_id) {
        return Err(format!(
            "qwen35 grouped-MoE decode requires Qwen35 MoE arch_id=6; loaded arch_id={}",
            m.arch_id
        ));
    }
    if session_count < 2 {
        return Err("qwen35 grouped-MoE decode requires at least two sessions".to_string());
    }
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 grouped-MoE decode requires qwen35 config".to_string())?;
    if config.num_experts == 0 || !config.has_shared_expert {
        return Err("qwen35 grouped-MoE decode requires a grouped-MoE Qwen35 config".to_string());
    }
    if m.q35_scratch.is_none() {
        return Err("qwen35 grouped-MoE decode requires single-GPU qwen35 scratch".to_string());
    }
    // The decode advance runs the grouped-MoE fused prefix body, which refuses
    // these weights per layer. Unchecked here, `auto` selected it for the
    // 35B-A3B (OqCompact attention) and every batch of 2+ failed its first step.
    if let Some(weights) = m.q35_weights.as_ref() {
        let unsupported = weights.layers.iter().any(|layer| {
            matches!(layer, qwen35::LayerWeights::DeltaNetMoe(l)
                if !qwen35::grouped_moe_prefix_supports_attention(l))
        });
        if unsupported {
            return Err(
                "qwen35 grouped-MoE decode does not support this model's DeltaNet-MoE attention weight format"
                    .to_string(),
            );
        }
    }
    // The KV flags must reflect the LOADED model, not a convenient constant.
    // Hardcoding `kv_quant_q8: true` made this probe's KV test vacuous: it passed
    // for every mode, so an ineligible KV mode was not caught at selection time
    // and instead failed inside the decode advance — which is why turning the
    // KVarN gate off produced hard request failures rather than a fall back to
    // SerialReference.
    let kvarn_kv = m
        .q35_kv_mode
        .as_deref()
        .is_some_and(|mode| mode.starts_with("kvarn"));
    let signatures = vec![
        qwen35::DensePrefillSessionBatchStateSignature {
            kv_physical_cap: 128,
            kv_compact_offset: 0,
            kv_quantized: true,
            kv_quant_q8: !kvarn_kv,
            kv_quant_kvarn: kvarn_kv,
            kv_quant_asym2: false,
            kv_quant_asym3: false,
            kv_quant_asym4: false,
            kv_quant_fwht: false,
            dn_quant: qwen35::StateQuant::FP32,
        };
        session_count
    ];
    validate_qwen35_grouped_moe_decode_session_signatures(
        config,
        &signatures,
        session_count,
        arch,
        qwen35::qwen35_kvarn_fused_batch_enabled(),
    )
    .map_err(|e| format!("qwen35 grouped-MoE decode unsupported model contract: {e}"))?;
    Ok(())
}

/// Confirm every session named in the decode request is actually resident
/// before stepping the batch.
/// `HIPFIRE_KVARN_DUMP=<path>` — dump session 0's KVarN K state once, at the
/// first decode step, i.e. immediately after prefill has populated it.
///
/// Text-level fused-vs-serial A/B ran out of resolution on the dense KVarN
/// divergence: six hypotheses, one GPU run each, and the surviving ones all need
/// the actual K values. Dumping the window and the block records at a point BOTH
/// prefill backends reach identically turns "which of N guesses" into one diff.
///
/// Writes `<path>` as: u32 layer, u32 n_full_blocks, u32 window_elems,
/// u32 record_elems, then the f32 window, then the record bytes as f32-typed.
/// Compare two runs that differ only in the prefill backend.
pub fn maybe_dump_kvarn_state(
    m: &LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    envelope: &GenerateBatchDecodeEnvelope,
) {
    use std::io::Write as _;
    let Ok(path) = std::env::var("HIPFIRE_KVARN_DUMP") else {
        return;
    };
    // `HIPFIRE_KVARN_DUMP_STEP=N` dumps at the Nth decode step instead of the
    // first. Step 1 captures the state after PREFILL only; a later step is what
    // exercises the decode-side KV write, which is otherwise unverified.
    let want_step: u64 = std::env::var("HIPFIRE_KVARN_DUMP_STEP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    static STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let step = STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if step != want_step {
        return;
    }
    let Some(session) = envelope.sessions.first() else {
        return;
    };
    let Some(state) = m.q35_registry.sessions.get(&session.session_id) else {
        return;
    };
    let kv = state.kv_cache();
    if !kv.quant_kvarn {
        tracing::debug!("session KV is not kvarn; nothing to dump");
        return;
    }
    // First layer whose window is actually POPULATED. Selecting on `numel() > 0`
    // is not enough: a hybrid model keeps full-size placeholder buffers for its
    // LinearAttention layers, so that picks layer 0, dumps all zeros, and two
    // runs compare "identical" while proving nothing. Read the contents.
    // `HIPFIRE_KVARN_DUMP_LAYER` overrides.
    let forced = std::env::var("HIPFIRE_KVARN_DUMP_LAYER")
        .ok()
        .and_then(|v| v.parse::<usize>().ok());
    let mut layer = usize::MAX;
    if let Some(l) = forced {
        layer = l;
    } else {
        for (idx, w) in kv.k_window.iter().enumerate() {
            if w.numel() == 0 {
                continue;
            }
            if let Ok(vals) = gpu.download_f32(w) {
                if vals.iter().any(|v| *v != 0.0) {
                    layer = idx;
                    break;
                }
            }
        }
    }
    if layer == usize::MAX || layer >= kv.k_window.len() {
        tracing::debug!(
            "no populated KVarN window found across {} layers",
            kv.k_window.len()
        );
        return;
    }
    // The window is f16 or f32 depending on KvCache::kvarn_window_dtype; a bare
    // download_f32 on an f16 window reinterprets the bytes and returns garbage
    // with no error, so read it in its own dtype and widen.
    let window_is_f16 = kv.k_window[layer].dtype == hipfire_rdna::DType::F16;
    let window = if window_is_f16 {
        let n = kv.k_window[layer].shape.iter().product::<usize>();
        match gpu.download_raw(&kv.k_window[layer], n * 2) {
            Ok(b) => b
                .chunks_exact(2)
                .map(|c| hipfire_runtime::llama::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect::<Vec<f32>>(),
            Err(e) => {
                tracing::warn!("window readback (f16) failed: {}", e.message);
                return;
            }
        }
    } else {
        match gpu.download_f32(&kv.k_window[layer]) {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!("window readback failed: {}", e.message);
                return;
            }
        }
    };
    let records = match gpu.download_f32(&kv.k_gpu[layer]) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("records readback failed: {}", e.message);
            return;
        }
    };
    // DeltaNet state dynamic range vs FP16 limits. The FP16 state path is a
    // plain `(_Float16)` cast with no scale and no clamp
    // (kernels/src/gated_delta_net_f16.hip:115), so anything above 65504
    // saturates to inf and anything below ~6.1e-5 goes subnormal. If the state
    // lives near either edge, "FP16 costs more KLD on the bigger model" is a
    // range problem, not a rounding one.
    {
        let dn = state.dn_state();
        let mut gmax = 0.0f32;
        let mut gmin_nz = f32::INFINITY;
        let mut n_over = 0usize;
        let mut n_sub = 0usize;
        let mut n_tot = 0usize;
        let mut n_nonfinite = 0usize;
        // L2 and mean|S| let two runs be compared without shipping the buffers
        // around: if FP16's norms drift further from FP32's as the sequence
        // grows, the cost is COMPOUNDING per-step rounding, not a fixed
        // storage error.
        let mut l2 = 0.0f64;
        let mut sum_abs = 0.0f64;
        for (li, t) in dn.s_matrices.iter().enumerate() {
            // Dtype-aware: `download_f32` reads numel*4 bytes with NO dtype
            // check, so calling it on the FP16 state over-reads the allocation
            // by 2x and faults in memcpy_dtoh. That crash is this probe's, not
            // the FP16 path's — worth the comment because it looks exactly like
            // the FP16 bug one would be hunting.
            // Decide by BYTES PER ELEMENT, not by the dtype label: FP16 state is
            // allocated as `DType::Raw` on purpose (state.rs — "there is no f16
            // DType at this layer, and labelling it F32 would make every
            // downstream size calculation wrong"), so matching on F16 never
            // fires and the F32 path then over-reads.
            let bpe = t.buf.size() / t.numel().max(1);
            let v: Vec<f32> = match bpe {
                2 => {
                    let Ok(raw) = gpu.download_raw(t, t.numel() * 2) else {
                        continue;
                    };
                    raw.chunks_exact(2)
                        .map(|c| {
                            let h = u16::from_le_bytes([c[0], c[1]]);
                            let sign = ((h >> 15) & 1) as u32;
                            let exp = ((h >> 10) & 0x1f) as u32;
                            let man = (h & 0x3ff) as u32;
                            let bits = if exp == 0 {
                                if man == 0 {
                                    sign << 31
                                } else {
                                    // subnormal: renormalise
                                    let mut e = -1i32;
                                    let mut m = man;
                                    while m & 0x400 == 0 {
                                        m <<= 1;
                                        e -= 1;
                                    }
                                    let e = (e + 1 - 15 + 127) as u32;
                                    (sign << 31) | (e << 23) | ((m & 0x3ff) << 13)
                                }
                            } else if exp == 0x1f {
                                (sign << 31) | (0xff << 23) | (man << 13)
                            } else {
                                (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13)
                            };
                            f32::from_bits(bits)
                        })
                        .collect()
                }
                4 => match gpu.download_f32(t) {
                    Ok(v) => v,
                    Err(_) => continue,
                },
                _ => continue,
            };
            for &x in &v {
                if !x.is_finite() {
                    n_nonfinite += 1;
                    continue;
                }
                let a = x.abs();
                n_tot += 1;
                l2 += (a as f64) * (a as f64);
                sum_abs += a as f64;
                if a > gmax {
                    gmax = a;
                }
                if a > 0.0 {
                    if a < gmin_nz {
                        gmin_nz = a;
                    }
                    if a < 6.104e-5 {
                        n_sub += 1;
                    }
                }
                if a > 65504.0 {
                    n_over += 1;
                }
            }
            if li >= 3 {
                break; // first few layers are enough to characterise the range
            }
        }
        tracing::debug!(
            "dn-range pos={} layers=0..3 elems={n_tot} max|S|={gmax:.6e} \
             min_nonzero|S|={:.6e} over_fp16_max={n_over} subnormal_in_fp16={n_sub} \
             ({:.3}%) nonfinite={n_nonfinite} l2={:.9e} mean_abs={:.9e}",
            state.cursor.seq_pos,
            if gmin_nz.is_finite() { gmin_nz } else { 0.0 },
            100.0 * n_sub as f64 / n_tot.max(1) as f64,
            l2.sqrt(),
            sum_abs / n_tot.max(1) as f64,
        );
    }
    let pos = state.cursor.seq_pos;
    let mut out = Vec::with_capacity(16 + (window.len() + records.len()) * 4);
    out.extend_from_slice(&(layer as u32).to_le_bytes());
    out.extend_from_slice(&(pos as u32).to_le_bytes());
    out.extend_from_slice(&(window.len() as u32).to_le_bytes());
    out.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for v in &window {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in &records {
        out.extend_from_slice(&v.to_le_bytes());
    }
    match std::fs::File::create(&path).and_then(|mut f| f.write_all(&out)) {
        Ok(()) => tracing::debug!(
            "layer={layer} seq_pos={pos} window={} records={} -> {path}",
            window.len(),
            records.len()
        ),
        Err(e) => tracing::warn!("write failed: {e}"),
    }
}

pub fn validate_qwen35_decode_resident_sessions(
    m: &LoadedModel,
    envelope: &GenerateBatchDecodeEnvelope,
    backend_label: &str,
) -> Result<(), String> {
    for session in &envelope.sessions {
        let state = m
            .q35_registry
            .sessions
            .get(&session.session_id)
            .ok_or_else(|| {
                format!(
                    "decode session {} is not resident for {backend_label} decode",
                    session.session_id
                )
            })?;
        let logical_position = state.cursor.seq_pos
            + state.kv_cache().compact_offset
            + crate::qwen35_batch_spec::spec_pending_len(m, &session.session_id);
        if logical_position != session.logical_position {
            return Err(format!(
                "decode session {} logical_position mismatch: expected={} resident={}",
                session.session_id, session.logical_position, logical_position
            ));
        }
    }
    Ok(())
}

/// Resident-session check specialized for the fused-dense path (also collects
/// the per-session signatures for the contract validators).
pub fn validate_qwen35_fused_dense_decode_resident_sessions(
    m: &LoadedModel,
    envelope: &GenerateBatchDecodeEnvelope,
) -> Result<(), String> {
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 fused dense decode requires qwen35 config".to_string())?;
    let mut signatures = Vec::with_capacity(envelope.sessions.len());
    for session in &envelope.sessions {
        let state = m
            .q35_registry
            .sessions
            .get(&session.session_id)
            .ok_or_else(|| {
                format!(
                    "decode session {} is not resident for fused dense decode",
                    session.session_id
                )
            })?;
        let logical_position = state.cursor.seq_pos
            + state.kv_cache().compact_offset
            + crate::qwen35_batch_spec::spec_pending_len(m, &session.session_id);
        if logical_position != session.logical_position {
            return Err(format!(
                "decode session {} logical_position mismatch: expected={} resident={}",
                session.session_id, session.logical_position, logical_position
            ));
        }
        signatures.push(qwen35_fused_dense_decode_signature(state));
    }
    if signatures.len() == 1 {
        signatures.push(signatures[0]);
    }
    validate_qwen35_fused_dense_decode_session_signatures(config, &signatures, signatures.len())
        .map_err(|e| format!("qwen35 fused dense decode unsupported resident state: {e}"))
}

/// Emit the `generate_batch_prefill_ready` capability event for the real
/// (non-dummy) qwen35 backend.
pub fn emit_generate_batch_prefill_ready(
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchPrefillEnvelope,
) {
    let line = serde_json::json!({
        "type": "generate_batch_prefill_ready",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": envelope.session_count,
        "supported": true,
        "mode": "qwen35_serial_exact_token_prefill",
        "reason": "qwen35_serial_exact_token_prefill_available",
    });
    let _ = writeln!(stdout, "{line}");
    let _ = stdout.flush();
}

/// Emit a `generate_batch_prefill_ready` event reporting the request is
/// unsupported, with the reason.
pub fn emit_generate_batch_prefill_unsupported(
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchPrefillEnvelope,
    reason: &str,
) {
    let line = serde_json::json!({
        "type": "generate_batch_prefill_unsupported",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": envelope.session_count,
        "supported": false,
        "reason": reason,
    });
    let _ = writeln!(stdout, "{line}");
    let _ = stdout.flush();
}
/// Drive one `generate_batch_decode_step`: validate + admit the batch, select
/// the decode backend (fused-dense / grouped-MoE native or layer-chunked, or
/// serial reference), step every resident session one token, and emit the
/// per-session outcomes + the batch done event. The multi-session decode entry
/// point the request loop calls.
pub fn run_generate_batch_decode_step_qwen35(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchDecodeEnvelope,
) -> Result<(), String> {
    // The gate's parameter is "a DFlash DRAFTER is loaded", so pass that rather than
    // "a DflashState exists": the n-gram path carries the state with no drafter, and
    // `m.dflash.is_some()` refused it here too. Must match the prefill probe
    // (`batch_executor::has_draft_model`) exactly — the probe admitting what this
    // refuses is a `fail_all` for every session in the cycle, not a fallback.
    validate_qwen35_decode_batch_runtime_surface(
        m.arch_id,
        m.pp,
        crate::batch_executor::has_draft_model(m),
        m.eviction.is_some(),
    )?;
    // A decode step writes one KV row at `logical_position`. Past the session's
    // capacity that write lands outside its cache — the window write wraps, but
    // the block flush and the V plane are indexed absolutely. The server stops
    // sessions at `kv_capacity` first; this turns a server that does not into an
    // error instead of corrupted device memory.
    for session in &envelope.sessions {
        if let Some(cap) = crate::session::qwen35_session_kv_capacity(m, &session.session_id) {
            if session.logical_position >= cap {
                return Err(format!(
                    "decode session {} at logical_position={} is past its KV capacity {cap}",
                    session.session_id, session.logical_position
                ));
            }
        }
    }
    let requested_backend =
        std::env::var("HIPFIRE_QWEN35_DECODE_BATCH").unwrap_or_else(|_| "auto".to_string());
    // Fused grouped-MoE decode starts at 4 sessions, where it beats per-session
    // decode on its own. With speculation it wins from 2: drafts need the fused
    // verify, and measured on the 35B-A3B, 2 sessions copying code ran 12.5s
    // serial vs 4.5s fused + speculation, with prose unchanged (10.0s both).
    let moe_decode_gate =
        qwen35_grouped_moe_decode_auto_latency_gate_passed(envelope.session_count)
            || (crate::qwen35_batch_spec::batch_ngram_spec_enabled()
                && envelope.session_count >= 2);
    let mut backend = select_qwen35_decode_batch_backend(
        requested_backend.as_str(),
        m.arch_id,
        envelope.session_count,
    )?;
    if qwen35_decode_batch_requested_auto(requested_backend.as_str())
        && is_qwen35_dense_arch_id(m.arch_id)
        && envelope.session_count >= 2
    {
        qwen35_save_active_session(m, gpu)?;
    }
    if qwen35_decode_batch_requested_auto(requested_backend.as_str())
        && is_qwen35_moe_arch_id(m.arch_id)
        && moe_decode_gate
    {
        qwen35_save_active_session(m, gpu)?;
    }
    if qwen35_decode_batch_requested_auto(requested_backend.as_str())
        && is_qwen35_dense_arch_id(m.arch_id)
        && envelope.session_count >= 2
    {
        // Report WHY a fused-eligible batch fell back. Without this the only
        // symptom is per-row launch counts, and narrowing it means guessing at
        // one predicate at a time — which cost three wrong hypotheses (AWQ
        // pre-scaling, weight dtype, the VL wrapper) before the real gate (a KV
        // mode allowlist) turned up.
        match validate_qwen35_fused_dense_decode_model_capability(m, envelope.session_count)
            .and_then(|()| validate_qwen35_fused_dense_decode_resident_sessions(m, envelope))
        {
            Ok(()) => backend = Qwen35DecodeBatchBackend::FusedDenseLayerChunked,
            Err(reason) => {
                if std::env::var("HIPFIRE_DECODE_BACKEND_TRACE")
                    .ok()
                    .as_deref()
                    == Some("1")
                {
                    tracing::debug!("fused dense declined: {reason}");
                }
            }
        }
    }
    if qwen35_decode_batch_requested_auto(requested_backend.as_str())
        && is_qwen35_moe_arch_id(m.arch_id)
        && moe_decode_gate
        && validate_qwen35_grouped_moe_decode_model_capability(
            m,
            envelope.session_count,
            gpu.arch.as_str(),
        )
        .is_ok()
        && validate_qwen35_decode_resident_sessions(m, envelope, "grouped-MoE auto").is_ok()
    {
        backend = Qwen35DecodeBatchBackend::FusedGroupedMoeLayerChunked;
    }
    // Hierarchical KV is a per-token-attention feature (hot-ring read lives in
    // kv_cache_attention_dispatch). The fused layer-chunked decode backends run
    // their own batched attention and bypass it → the two-tier cache is never read
    // and decode degenerates. Force the SerialReference decode (per-token
    // forward_scratch per session), which honours the dispatch. Per-token decode is
    // slower but correct; hier is a KV-memory feature, not a throughput one. (Mirrors
    // the prefill-side override in qwen35_prefill_suffix_batch.)
    if std::env::var("HIPFIRE_KV_HIERARCHICAL").ok().as_deref() == Some("1") {
        backend = Qwen35DecodeBatchBackend::SerialReference;
    }
    // A lone dense session speculates too: its drafts are what turn one row a
    // step into several, and the fused forward takes one session.
    let single_spec = envelope.session_count == 1
        && crate::qwen35_batch_spec::batch_ngram_spec_enabled()
        && qwen35_decode_batch_requested_auto(requested_backend.as_str())
        && std::env::var("HIPFIRE_KV_HIERARCHICAL").ok().as_deref() != Some("1")
        && (validate_qwen35_fused_dense_decode_model_capability(m, 2).is_ok()
            || validate_qwen35_grouped_moe_decode_model_capability(m, 2, gpu.arch.as_str())
                .is_ok());
    if single_spec {
        qwen35_save_active_session(m, gpu)?;
        backend = if is_qwen35_moe_arch_id(m.arch_id) {
            Qwen35DecodeBatchBackend::FusedGroupedMoeLayerChunked
        } else {
            Qwen35DecodeBatchBackend::FusedDenseLayerChunked
        };
    }
    // Pending speculative tokens (`qwen35_batch_spec`) are consumed only by the
    // speculative fused dense step; every other path needs them fed first.
    if !matches!(
        backend,
        Qwen35DecodeBatchBackend::FusedDenseLayerChunked
            | Qwen35DecodeBatchBackend::FusedGroupedMoeLayerChunked
    ) || !crate::qwen35_batch_spec::batch_ngram_spec_enabled()
    {
        for session in &envelope.sessions {
            crate::qwen35_batch_spec::flush_spec_pending(m, gpu, &session.session_id)?;
        }
    }
    // `single_spec` was validated as a 2-session batch when it was chosen; the
    // speculative step's forward takes the one session through its calibration
    // schedule, which these checks' two-session minimum does not know about.
    if single_spec {
    } else if backend == Qwen35DecodeBatchBackend::FusedDenseLayerChunked {
        validate_qwen35_fused_dense_decode_model_capability(m, envelope.session_count)?;
    } else if backend == Qwen35DecodeBatchBackend::FusedGroupedMoeLayerChunked {
        validate_qwen35_grouped_moe_decode_model_capability(
            m,
            envelope.session_count,
            gpu.arch.as_str(),
        )?;
    }
    // Post-prefill KV snapshot, before this step mutates anything.
    maybe_dump_kvarn_state(m, gpu, envelope);
    let im_end = {
        let tokenizer = m
            .tokenizer
            .as_ref()
            .ok_or_else(|| "generate_batch_decode_step requires a tokenizer".to_string())?;
        tokenizer.encode("<|im_end|>")
    };
    let im_end_token = if im_end.len() == 1 {
        Some(im_end[0])
    } else {
        None
    };
    let t0 = Instant::now();
    let step_result = match backend {
        _ if single_spec => Qwen35DecodeBatchStepResult {
            session_lines: crate::qwen35_batch_spec::qwen35_decode_step_fused_dense_spec_chunk(
                m,
                gpu,
                envelope,
                &envelope.sessions,
                im_end_token,
            )?,
            chunk_count: 1,
            chunk_size: 1,
        },
        Qwen35DecodeBatchBackend::SerialReference => Qwen35DecodeBatchStepResult {
            session_lines: qwen35_decode_step_serial_reference(
                m,
                gpu,
                stdout,
                envelope,
                im_end_token,
            )?,
            chunk_count: 1,
            chunk_size: envelope.session_count,
        },
        Qwen35DecodeBatchBackend::FusedDenseLayerChunked => {
            qwen35_decode_step_fused_dense_layer_chunked(m, gpu, stdout, envelope, im_end_token)?
        }
        Qwen35DecodeBatchBackend::FusedGroupedMoeLayerChunked => {
            qwen35_decode_step_fused_grouped_moe_layer_chunked(
                m,
                gpu,
                stdout,
                envelope,
                im_end_token,
            )?
        }
    };
    for line in &step_result.session_lines {
        let _ = writeln!(stdout, "{line}");
    }
    let worker = loaded_model_worker_runtime_view(m);
    let scheduler_metadata = qwen35_decode_batch_scheduler_metadata(
        requested_backend.as_str(),
        m.arch_id,
        backend,
        envelope.session_count,
        envelope.cached_prefix_tokens,
    );
    let done = qwen35_generate_batch_decode_step_done_json(
        envelope,
        &step_result,
        backend,
        &scheduler_metadata,
        t0.elapsed().as_secs_f64() * 1000.0,
        sequence_state_arena_resident_session_count(loaded_model_state_arena_backend(m), m),
        model_worker_runtime_view_json(&worker),
    );
    let _ = writeln!(stdout, "{done}");
    let _ = stdout.flush();
    Ok(())
}

/// Max sessions per native-decode chunk for a given batch size (the kernels
/// process the batch in chunks of at most this many rows).
pub fn qwen35_decode_batch_max_chunk_size(session_count: usize) -> usize {
    std::env::var("HIPFIRE_QWEN35_DECODE_BATCH_MAX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(session_count)
        .max(1)
}

/// Whether the dense native-decode multi-row kernel is enabled.
///
/// On by default: a multi-row chunk advances N sessions in ONE pass over the
/// weights instead of N singleton forwards, which is the whole point of the
/// fused decode path. Measured on gfx1103 (Qwen3.5-0.8B--mq4, 4 sessions in
/// lockstep, 38 steps): chunk 4x1 = 1229 ms vs chunk 1x4 = 2710 ms, output
/// byte-identical — 2.2x for the same result.
///
/// It was off by default while the fused body silently miscomputed AWQ
/// pre-scaled weights; that is now rejected at the weights contract
/// (`dense_prefill_weight_unsupported_reason`), so such models take the serial
/// path instead of reaching this kernel.
///
/// `HIPFIRE_QWEN35_DECODE_NATIVE_MULTIROW=0` (or `off`/`false`/`no`) is the kill
/// switch back to one-session-per-forward. Mirrors the
/// `server_prefill_batch_enabled` convention.
pub fn qwen35_decode_dense_native_multirow_enabled() -> bool {
    multirow_enabled_from_env_value(
        std::env::var("HIPFIRE_QWEN35_DECODE_NATIVE_MULTIROW")
            .ok()
            .as_deref(),
    )
}

/// Pure half of [`qwen35_decode_dense_native_multirow_enabled`], split out so the
/// default and the kill switch are testable without mutating process env.
fn multirow_enabled_from_env_value(value: Option<&str>) -> bool {
    value
        .map(|value| {
            !matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
        .unwrap_or(true)
}

#[cfg(test)]
mod multirow_gate_tests {
    use super::multirow_enabled_from_env_value;

    #[test]
    fn multirow_is_on_by_default_with_a_kill_switch() {
        // Unset -> on. This is the change: multi-row amortizes one weight pass
        // across N sessions (2.2x measured on gfx1103), and the AWQ artifacts
        // that used to be miscomputed here are now rejected by the weights
        // contract before reaching the kernel.
        assert!(multirow_enabled_from_env_value(None));

        for off in ["0", "off", "false", "no", "OFF", " No "] {
            assert!(
                !multirow_enabled_from_env_value(Some(off)),
                "{off:?} should disable multi-row"
            );
        }
        for on in ["1", "true", "on", "yes", "ON", "anything-else"] {
            assert!(
                multirow_enabled_from_env_value(Some(on)),
                "{on:?} should leave multi-row enabled"
            );
        }
    }
}

/// Whether internal parity-checking (native vs serial reference) is enabled
/// (debug env override).
pub fn qwen35_decode_internal_parity_enabled() -> bool {
    matches!(
        std::env::var("HIPFIRE_QWEN35_DECODE_INTERNAL_PARITY")
            .ok()
            .as_deref(),
        Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
    )
}

/// Compact debug summary of a logits vector (argmax + a few stats) for the
/// internal-parity diagnostics.
pub fn qwen35_logits_debug_summary(
    gpu: &hipfire_rdna::Gpu,
    logits: &hipfire_rdna::GpuTensor,
    token_a: u32,
    token_b: u32,
) -> String {
    let Ok(values) = gpu.download_f32(logits) else {
        return "logits_download=failed".to_string();
    };
    let token_a_idx = token_a as usize;
    let token_b_idx = token_b as usize;
    let token_a_value = values.get(token_a_idx).copied().unwrap_or(f32::NAN);
    let token_b_value = values.get(token_b_idx).copied().unwrap_or(f32::NAN);
    let mut top: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top = top
        .into_iter()
        .take(4)
        .map(|(idx, value)| format!("{idx}:{value:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    format!("token_{token_a}={token_a_value:.6} token_{token_b}={token_b_value:.6} top=[{top}]")
}

/// Sample/select the next token for one session from its decode logits and
/// package the per-session [`Qwen35DecodeTokenOutcome`] (token + stop state).
/// `history` is the session's tokens before this one: a terminator inside an
/// open `<tool_call>` is the call's text, not a stop.
pub fn qwen35_decode_token_outcome(
    m: &LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    logits: &hipfire_rdna::GpuTensor,
    max_tokens_remaining: usize,
    im_end_token: Option<u32>,
    history: &[u32],
    max_think_tokens: u32,
    ignore_eos: bool,
) -> Result<Qwen35DecodeTokenOutcome, String> {
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 config missing".to_string())?;
    decode_token_outcome(
        m,
        gpu,
        logits,
        config.vocab_size,
        config.eos_token,
        max_tokens_remaining,
        im_end_token,
        history,
        max_think_tokens,
        ignore_eos,
        None,
    )
}

/// [`qwen35_decode_token_outcome`] for any arch: greedy argmax over `vocab`
/// logits, the think budget, terminators (`eos`, `im_end_token`, the
/// tokenizer's) unless `ignore_eos`, and UTF-8-safe text.
#[allow(clippy::too_many_arguments)]
pub fn decode_token_outcome(
    m: &LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    logits: &hipfire_rdna::GpuTensor,
    vocab: usize,
    eos: u32,
    max_tokens_remaining: usize,
    im_end_token: Option<u32>,
    history: &[u32],
    max_think_tokens: u32,
    ignore_eos: bool,
    sampled: Option<u32>,
) -> Result<Qwen35DecodeTokenOutcome, String> {
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| "generate_batch_decode_step requires a tokenizer".to_string())?;
    let token = match sampled {
        Some(t) => t,
        None => gpu
            .argmax_f32(logits, vocab)
            .map_err(|e| format!("batch decode argmax: {e:?}"))?,
    };
    let token = tokenizer.close_think_at_budget(history.iter().copied(), max_think_tokens, token);
    let is_terminator = !ignore_eos
        && (token == eos || im_end_token == Some(token) || tokenizer.is_terminator(token))
        && !tokenizer.tool_call_open(history.iter().copied());
    let stop = is_terminator || max_tokens_remaining <= 1;
    let text = if is_terminator {
        String::new()
    } else {
        tokenizer.decode_marked(history, &[token])
    };
    Ok(Qwen35DecodeTokenOutcome {
        token,
        text,
        stop,
        by_length: !is_terminator && max_tokens_remaining <= 1,
    })
}

// ── Decode-step kernels ─────────────────────────────────────────────────────
// One decode step (one token per session) under different execution strategies:
// the serial reference (per-session forward, the correctness baseline), the
// fused-dense and grouped-MoE variants in layer-chunked and native-chunk forms,
// and the single-row native fast path. The driver picks one per the validated
// backend; chunk-range planning and scratch allocation support them.

/// Serial reference decode step: advance each session one token via the
/// per-session forward — the correctness baseline and the universal fallback.
pub fn qwen35_decode_step_serial_reference(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchDecodeEnvelope,
    im_end_token: Option<u32>,
) -> Result<Vec<serde_json::Value>, String> {
    qwen35_save_active_session(m, gpu)?;
    let mut session_lines = Vec::with_capacity(envelope.sessions.len());
    for session in &envelope.sessions {
        qwen35_activate_session(m, gpu, &session.session_id)?;
        let mut state = Qwen35RequestSessionState::take_from_loaded(m, gpu)?;
        let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
        if logical_position != session.logical_position {
            qwen35_restore_or_error(stdout, &session.id, m, gpu, state);
            return Err(format!(
                "decode session {} logical_position mismatch: expected={} resident={}",
                session.session_id, session.logical_position, logical_position
            ));
        }
        let scratch = m
            .q35_scratch
            .as_ref()
            .ok_or_else(|| "qwen35 scratch missing".to_string())?;
        let outcome = qwen35_decode_token_outcome(
            m,
            gpu,
            &scratch.logits,
            session.max_tokens_remaining,
            im_end_token,
            &state.cursor.conversation_tokens,
            session.max_think_tokens,
            session.ignore_eos,
        )?;
        state.cursor.conversation_tokens.push(outcome.token);
        {
            let config = m
                .q35_config
                .as_ref()
                .ok_or_else(|| "qwen35 config missing".to_string())?;
            let weights = m
                .q35_weights
                .as_ref()
                .ok_or_else(|| "qwen35 weights missing".to_string())?;
            let scratch = m
                .q35_scratch
                .as_ref()
                .ok_or_else(|| "qwen35 scratch missing".to_string())?;
            qwen35::forward_scratch(
                gpu,
                weights,
                config,
                outcome.token,
                state.cursor.seq_pos,
                state.sequence_state.kv.as_mut().expect("qwen35 session KV"),
                state
                    .sequence_state
                    .recurrent
                    .as_mut()
                    .expect("qwen35 session dn")
                    .as_any_mut()
                    .downcast_mut::<qwen35::DeltaNetState>()
                    .expect("qwen35 session dn"),
                scratch,
            )
            .map_err(|e| format!("qwen35 decode forward_scratch: {e:?}"))?;
            crate::session::copy_logits(gpu, &state.logits, &scratch.logits)
                .map_err(|e| format!("save qwen35 decode logits snapshot: {e:?}"))?;
        }
        state.cursor.seq_pos += 1;
        let new_logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
        qwen35_restore_or_error(stdout, &session.id, m, gpu, state);
        session_lines.push(serde_json::json!({
            "type": "generate_batch_decode_step_session_done",
            "id": envelope.id,
            "batch_id": envelope.batch_id,
            "session_id": session.id,
            "runtime_state_handle": session.session_id,
            "token": outcome.token,
            "text": outcome.text,
            "stop": outcome.stop,
            "finish_reason": outcome.finish_reason(),
            "logical_position": new_logical_position,
        }));
    }
    Ok(session_lines)
}

pub fn qwen35_decode_step_fused_dense_layer_chunked(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    _stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchDecodeEnvelope,
    im_end_token: Option<u32>,
) -> Result<Qwen35DecodeBatchStepResult, String> {
    qwen35_save_active_session(m, gpu)?;
    validate_qwen35_fused_dense_decode_resident_sessions(m, envelope)?;

    let chunk_size = qwen35_decode_batch_max_chunk_size(envelope.session_count);
    qwen35_decode_step_fused_dense_native_chunks(m, gpu, envelope, im_end_token, chunk_size)
}

pub fn qwen35_decode_step_fused_grouped_moe_layer_chunked(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    _stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchDecodeEnvelope,
    im_end_token: Option<u32>,
) -> Result<Qwen35DecodeBatchStepResult, String> {
    qwen35_save_active_session(m, gpu)?;
    validate_qwen35_decode_resident_sessions(m, envelope, "grouped-MoE chunked")?;

    let chunk_size = qwen35_decode_batch_max_chunk_size(envelope.session_count);
    qwen35_decode_step_fused_grouped_moe_native_chunks(m, gpu, envelope, im_end_token, chunk_size)
}

pub fn qwen35_decode_step_fused_dense_native_chunks(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    envelope: &GenerateBatchDecodeEnvelope,
    im_end_token: Option<u32>,
    chunk_size: usize,
) -> Result<Qwen35DecodeBatchStepResult, String> {
    let effective_chunk_size = if qwen35_decode_dense_native_multirow_enabled() {
        chunk_size
    } else {
        1
    };
    let chunks = qwen35_decode_native_chunk_ranges(envelope.session_count, effective_chunk_size)?;
    let mut session_lines = Vec::with_capacity(envelope.sessions.len());

    for (start, end) in &chunks {
        let chunk = &envelope.sessions[*start..*end];
        let mut chunk_lines =
            if chunk.len() >= 2 && crate::qwen35_batch_spec::batch_ngram_spec_enabled() {
                crate::qwen35_batch_spec::qwen35_decode_step_fused_dense_spec_chunk(
                    m,
                    gpu,
                    envelope,
                    chunk,
                    im_end_token,
                )?
            } else {
                qwen35_decode_step_fused_dense_native_chunk(m, gpu, envelope, chunk, im_end_token)?
            };
        session_lines.append(&mut chunk_lines);
    }

    Ok(Qwen35DecodeBatchStepResult {
        session_lines,
        chunk_count: chunks.len(),
        chunk_size: effective_chunk_size.min(envelope.session_count),
    })
}

pub fn qwen35_decode_step_fused_grouped_moe_native_chunks(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    envelope: &GenerateBatchDecodeEnvelope,
    im_end_token: Option<u32>,
    chunk_size: usize,
) -> Result<Qwen35DecodeBatchStepResult, String> {
    let chunks = qwen35_decode_native_chunk_ranges(envelope.session_count, chunk_size)?;
    let mut session_lines = Vec::with_capacity(envelope.sessions.len());

    for (start, end) in &chunks {
        let chunk = &envelope.sessions[*start..*end];
        let mut chunk_lines =
            if crate::qwen35_batch_spec::batch_ngram_spec_enabled() && chunk.len() >= 2 {
                crate::qwen35_batch_spec::qwen35_decode_step_fused_dense_spec_chunk(
                    m,
                    gpu,
                    envelope,
                    chunk,
                    im_end_token,
                )?
            } else if chunk.len() == 1 {
                qwen35_decode_step_fused_dense_native_singleton(
                    m,
                    gpu,
                    envelope,
                    &chunk[0],
                    im_end_token,
                )?
            } else {
                qwen35_decode_step_fused_grouped_moe_native_chunk(
                    m,
                    gpu,
                    envelope,
                    chunk,
                    im_end_token,
                )?
            };
        session_lines.append(&mut chunk_lines);
    }

    Ok(Qwen35DecodeBatchStepResult {
        session_lines,
        chunk_count: chunks.len(),
        chunk_size: chunk_size.min(envelope.session_count),
    })
}

pub fn qwen35_decode_step_fused_grouped_moe_native_chunk(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    envelope: &GenerateBatchDecodeEnvelope,
    chunk: &[GenerateBatchDecodeSession],
    im_end_token: Option<u32>,
) -> Result<Vec<serde_json::Value>, String> {
    qwen35_ensure_decode_prefill_batch_scratch(m, gpu, chunk.len())?;

    let mut states: Vec<(GenerateBatchDecodeSession, Qwen35RequestSessionState)> =
        Vec::with_capacity(chunk.len());
    for session in chunk {
        let state = m
            .q35_registry
            .sessions
            .remove(&session.session_id)
            .ok_or_else(|| {
                format!(
                    "decode session {} is not resident for fused grouped-MoE native decode",
                    session.session_id
                )
            })?;
        states.push((session.clone(), state));
    }

    let result = (|| -> Result<Vec<serde_json::Value>, String> {
        let mut outcomes = Vec::with_capacity(states.len());
        for (session, state) in &states {
            let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
            if logical_position != session.logical_position {
                return Err(format!(
                    "decode session {} logical_position mismatch: expected={} resident={}",
                    session.session_id, session.logical_position, logical_position
                ));
            }
            outcomes.push(qwen35_decode_token_outcome(
                m,
                gpu,
                &state.logits,
                session.max_tokens_remaining,
                im_end_token,
                &state.cursor.conversation_tokens,
                session.max_think_tokens,
                session.ignore_eos,
            )?);
        }
        let mut oracle_states = if qwen35_decode_internal_parity_enabled() {
            let mut cloned = Vec::with_capacity(states.len());
            for (session, state) in &states {
                cloned.push((
                    session.clone(),
                    Qwen35RequestSessionState::fork_from(gpu, state)?,
                ));
            }
            Some(cloned)
        } else {
            None
        };

        for ((_, state), outcome) in states.iter_mut().zip(outcomes.iter()) {
            state.cursor.conversation_tokens.push(outcome.token);
        }

        let token_rows: Vec<[u32; 1]> = outcomes.iter().map(|outcome| [outcome.token]).collect();
        let weights = m
            .q35_weights
            .as_ref()
            .ok_or_else(|| "qwen35 weights missing".to_string())?;
        let config = m
            .q35_config
            .as_ref()
            .ok_or_else(|| "qwen35 config missing".to_string())?;
        let scratch = m
            .q35_scratch
            .as_ref()
            .ok_or_else(|| "qwen35 scratch missing".to_string())?;
        let pbs = scratch
            .prefill_batch
            .as_ref()
            .ok_or_else(|| "qwen35 grouped-MoE decode native batch scratch missing".to_string())?;
        let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = states
            .iter_mut()
            .zip(token_rows.iter())
            .map(|((_, state), tokens)| qwen35::DensePrefillSessionBatchRow {
                tokens,
                start_pos: state.cursor.seq_pos,
                kv_cache: state.sequence_state.kv.as_mut().expect("qwen35 session KV"),
                dn_state: state
                    .sequence_state
                    .recurrent
                    .as_mut()
                    .expect("qwen35 session dn")
                    .as_any_mut()
                    .downcast_mut::<qwen35::DeltaNetState>()
                    .expect("qwen35 session dn"),
                logits: &state.logits,
            })
            .collect();
        qwen35::forward_prefill_grouped_moe_session_batch(
            gpu, weights, config, &mut rows, scratch, pbs,
        )
        .map_err(|e| format!("qwen35 fused grouped-MoE native decode advance: {e:?}"))?;
        drop(rows);

        let mut lines = Vec::with_capacity(states.len());
        for ((session, state), outcome) in states.iter_mut().zip(outcomes.iter()) {
            state.cursor.seq_pos += 1;
            let new_logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
            lines.push(serde_json::json!({
                "type": "generate_batch_decode_step_session_done",
                "id": envelope.id,
                "batch_id": envelope.batch_id,
                "session_id": session.id,
                "runtime_state_handle": session.session_id,
                "token": outcome.token,
                "text": outcome.text,
                "stop": outcome.stop,
            "finish_reason": outcome.finish_reason(),
                "logical_position": new_logical_position,
            }));
        }
        if let Some(oracle_states) = oracle_states.as_mut() {
            let config = m
                .q35_config
                .as_ref()
                .ok_or_else(|| "qwen35 config missing".to_string())?;
            let weights = m
                .q35_weights
                .as_ref()
                .ok_or_else(|| "qwen35 weights missing".to_string())?;
            let scratch = m
                .q35_scratch
                .as_ref()
                .ok_or_else(|| "qwen35 scratch missing".to_string())?;
            for (((session, fused_state), outcome), (_, oracle_state)) in states
                .iter()
                .zip(outcomes.iter())
                .zip(oracle_states.iter_mut())
            {
                let oracle_outcome = qwen35_decode_token_outcome(
                    m,
                    gpu,
                    &oracle_state.logits,
                    session.max_tokens_remaining,
                    im_end_token,
                    &fused_state.cursor.conversation_tokens,
                    session.max_think_tokens,
                    session.ignore_eos,
                )?;
                if oracle_outcome.token != outcome.token {
                    return Err(format!(
                        "qwen35 fused grouped-MoE native decode parity mismatch before advance for {}: fused_token={} serial_token={}",
                        session.session_id, outcome.token, oracle_outcome.token
                    ));
                }
                oracle_state
                    .cursor
                    .conversation_tokens
                    .push(oracle_outcome.token);
                qwen35::forward_scratch(
                    gpu,
                    weights,
                    config,
                    oracle_outcome.token,
                    oracle_state.cursor.seq_pos,
                    oracle_state
                        .sequence_state
                        .kv
                        .as_mut()
                        .expect("qwen35 session KV"),
                    oracle_state
                        .sequence_state
                        .recurrent
                        .as_mut()
                        .expect("qwen35 session dn")
                        .as_any_mut()
                        .downcast_mut::<qwen35::DeltaNetState>()
                        .expect("qwen35 session dn"),
                    scratch,
                )
                .map_err(|e| {
                    format!("qwen35 grouped-MoE decode internal serial parity advance: {e:?}")
                })?;
                crate::session::copy_logits(gpu, &oracle_state.logits, &scratch.logits).map_err(
                    |e| format!("save qwen35 grouped-MoE decode internal parity logits: {e:?}"),
                )?;
                oracle_state.cursor.seq_pos += 1;
                let fused_next = gpu
                    .argmax_f32(&fused_state.logits, config.vocab_size)
                    .map_err(|e| format!("qwen35 grouped-MoE fused parity fused argmax: {e:?}"))?;
                let serial_next = gpu
                    .argmax_f32(&oracle_state.logits, config.vocab_size)
                    .map_err(|e| format!("qwen35 grouped-MoE fused parity serial argmax: {e:?}"))?;
                if fused_next != serial_next {
                    let fused_summary = qwen35_logits_debug_summary(
                        gpu,
                        &fused_state.logits,
                        fused_next,
                        serial_next,
                    );
                    let serial_summary = qwen35_logits_debug_summary(
                        gpu,
                        &oracle_state.logits,
                        fused_next,
                        serial_next,
                    );
                    return Err(format!(
                        "qwen35 fused grouped-MoE native decode parity mismatch after advance for {}: fused_next={} serial_next={} fused_logits=({}) serial_logits=({})",
                        session.session_id, fused_next, serial_next, fused_summary, serial_summary
                    ));
                }
            }
        }
        Ok(lines)
    })();

    for (session, state) in states {
        m.q35_registry.sessions.insert(session.session_id, state);
    }

    result
}

pub fn qwen35_decode_native_chunk_ranges(
    session_count: usize,
    chunk_size: usize,
) -> Result<Vec<(usize, usize)>, String> {
    if session_count <= chunk_size {
        return Ok(vec![(0, session_count)]);
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    while start < session_count {
        let end = (start + chunk_size).min(session_count);
        ranges.push((start, end));
        start = end;
    }
    Ok(ranges)
}

pub fn qwen35_ensure_decode_prefill_batch_scratch(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    min_rows: usize,
) -> Result<(), String> {
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 config missing".to_string())?;
    let scratch = m
        .q35_scratch
        .as_mut()
        .ok_or_else(|| "qwen35 scratch missing".to_string())?;
    let needs_alloc = scratch
        .prefill_batch
        .as_ref()
        .map(|pbs| pbs.max_batch < min_rows)
        .unwrap_or(true);
    if needs_alloc {
        if let Some(existing) = scratch.prefill_batch.take() {
            existing.free_gpu(gpu);
        }
        let configured_max = std::env::var("HIPFIRE_PREFILL_MAX_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 2)
            .unwrap_or(qwen35::default_prefill_max_batch(config));
        let max_batch = configured_max.max(min_rows);
        scratch.prefill_batch = Some(
            qwen35::PrefillBatchScratch::new_without_tree_tape(gpu, config, max_batch)
                .map_err(|e| format!("alloc qwen35 decode native batch scratch: {e:?}"))?,
        );
    }
    Ok(())
}

pub fn qwen35_decode_step_fused_dense_native_chunk(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    envelope: &GenerateBatchDecodeEnvelope,
    chunk: &[GenerateBatchDecodeSession],
    im_end_token: Option<u32>,
) -> Result<Vec<serde_json::Value>, String> {
    if chunk.len() == 1 {
        return qwen35_decode_step_fused_dense_native_singleton(
            m,
            gpu,
            envelope,
            &chunk[0],
            im_end_token,
        );
    }
    qwen35_ensure_decode_prefill_batch_scratch(m, gpu, chunk.len())?;

    let mut states: Vec<(GenerateBatchDecodeSession, Qwen35RequestSessionState)> =
        Vec::with_capacity(chunk.len());
    for session in chunk {
        let state = m
            .q35_registry
            .sessions
            .remove(&session.session_id)
            .ok_or_else(|| {
                format!(
                    "decode session {} is not resident for fused dense native decode",
                    session.session_id
                )
            })?;
        states.push((session.clone(), state));
    }

    let result = (|| -> Result<Vec<serde_json::Value>, String> {
        let mut outcomes = Vec::with_capacity(states.len());
        for (session, state) in &states {
            let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
            if logical_position != session.logical_position {
                return Err(format!(
                    "decode session {} logical_position mismatch: expected={} resident={}",
                    session.session_id, session.logical_position, logical_position
                ));
            }
            outcomes.push(qwen35_decode_token_outcome(
                m,
                gpu,
                &state.logits,
                session.max_tokens_remaining,
                im_end_token,
                &state.cursor.conversation_tokens,
                session.max_think_tokens,
                session.ignore_eos,
            )?);
        }
        let mut oracle_states = if qwen35_decode_internal_parity_enabled() {
            let mut cloned = Vec::with_capacity(states.len());
            for (session, state) in &states {
                cloned.push((
                    session.clone(),
                    Qwen35RequestSessionState::fork_from(gpu, state)?,
                ));
            }
            Some(cloned)
        } else {
            None
        };

        for ((_, state), outcome) in states.iter_mut().zip(outcomes.iter()) {
            state.cursor.conversation_tokens.push(outcome.token);
        }

        let token_rows: Vec<[u32; 1]> = outcomes.iter().map(|outcome| [outcome.token]).collect();
        let weights = m
            .q35_weights
            .as_ref()
            .ok_or_else(|| "qwen35 weights missing".to_string())?;
        let config = m
            .q35_config
            .as_ref()
            .ok_or_else(|| "qwen35 config missing".to_string())?;
        let scratch = m
            .q35_scratch
            .as_ref()
            .ok_or_else(|| "qwen35 scratch missing".to_string())?;
        let pbs = scratch
            .prefill_batch
            .as_ref()
            .ok_or_else(|| "qwen35 decode native batch scratch missing".to_string())?;
        let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = states
            .iter_mut()
            .zip(token_rows.iter())
            .map(|((_, state), tokens)| qwen35::DensePrefillSessionBatchRow {
                tokens,
                start_pos: state.cursor.seq_pos,
                kv_cache: state.sequence_state.kv.as_mut().expect("qwen35 session KV"),
                dn_state: state
                    .sequence_state
                    .recurrent
                    .as_mut()
                    .expect("qwen35 session dn")
                    .as_any_mut()
                    .downcast_mut::<qwen35::DeltaNetState>()
                    .expect("qwen35 session dn"),
                logits: &state.logits,
            })
            .collect();
        qwen35::forward_prefill_dense_session_batch(gpu, weights, config, &mut rows, scratch, pbs)
            .map_err(|e| format!("qwen35 fused dense native decode advance: {e:?}"))?;
        drop(rows);

        let mut lines = Vec::with_capacity(states.len());
        for ((session, state), outcome) in states.iter_mut().zip(outcomes.iter()) {
            state.cursor.seq_pos += 1;
            let new_logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
            lines.push(serde_json::json!({
                "type": "generate_batch_decode_step_session_done",
                "id": envelope.id,
                "batch_id": envelope.batch_id,
                "session_id": session.id,
                "runtime_state_handle": session.session_id,
                "token": outcome.token,
                "text": outcome.text,
                "stop": outcome.stop,
            "finish_reason": outcome.finish_reason(),
                "logical_position": new_logical_position,
            }));
        }
        if let Some(oracle_states) = oracle_states.as_mut() {
            let config = m
                .q35_config
                .as_ref()
                .ok_or_else(|| "qwen35 config missing".to_string())?;
            let weights = m
                .q35_weights
                .as_ref()
                .ok_or_else(|| "qwen35 weights missing".to_string())?;
            let scratch = m
                .q35_scratch
                .as_ref()
                .ok_or_else(|| "qwen35 scratch missing".to_string())?;
            for (((session, fused_state), outcome), (_, oracle_state)) in states
                .iter()
                .zip(outcomes.iter())
                .zip(oracle_states.iter_mut())
            {
                let oracle_outcome = qwen35_decode_token_outcome(
                    m,
                    gpu,
                    &oracle_state.logits,
                    session.max_tokens_remaining,
                    im_end_token,
                    &fused_state.cursor.conversation_tokens,
                    session.max_think_tokens,
                    session.ignore_eos,
                )?;
                if oracle_outcome.token != outcome.token {
                    return Err(format!(
                        "qwen35 fused dense native decode parity mismatch before advance for {}: fused_token={} serial_token={}",
                        session.session_id, outcome.token, oracle_outcome.token
                    ));
                }
                oracle_state
                    .cursor
                    .conversation_tokens
                    .push(oracle_outcome.token);
                qwen35::forward_scratch(
                    gpu,
                    weights,
                    config,
                    oracle_outcome.token,
                    oracle_state.cursor.seq_pos,
                    oracle_state
                        .sequence_state
                        .kv
                        .as_mut()
                        .expect("qwen35 session KV"),
                    oracle_state
                        .sequence_state
                        .recurrent
                        .as_mut()
                        .expect("qwen35 session dn")
                        .as_any_mut()
                        .downcast_mut::<qwen35::DeltaNetState>()
                        .expect("qwen35 session dn"),
                    scratch,
                )
                .map_err(|e| format!("qwen35 decode internal serial parity advance: {e:?}"))?;
                crate::session::copy_logits(gpu, &oracle_state.logits, &scratch.logits)
                    .map_err(|e| format!("save qwen35 decode internal parity logits: {e:?}"))?;
                oracle_state.cursor.seq_pos += 1;
                let fused_next = gpu
                    .argmax_f32(&fused_state.logits, config.vocab_size)
                    .map_err(|e| format!("qwen35 fused parity fused argmax: {e:?}"))?;
                let serial_next = gpu
                    .argmax_f32(&oracle_state.logits, config.vocab_size)
                    .map_err(|e| format!("qwen35 fused parity serial argmax: {e:?}"))?;
                if fused_next != serial_next {
                    let fused_summary = qwen35_logits_debug_summary(
                        gpu,
                        &fused_state.logits,
                        fused_next,
                        serial_next,
                    );
                    let serial_summary = qwen35_logits_debug_summary(
                        gpu,
                        &oracle_state.logits,
                        fused_next,
                        serial_next,
                    );
                    return Err(format!(
                        "qwen35 fused dense native decode parity mismatch after advance for {}: fused_next={} serial_next={} fused_logits=({}) serial_logits=({})",
                        session.session_id, fused_next, serial_next, fused_summary, serial_summary
                    ));
                }
            }
        }
        Ok(lines)
    })();

    for (session, state) in states {
        m.q35_registry.sessions.insert(session.session_id, state);
    }

    result
}

pub fn qwen35_decode_step_fused_dense_native_singleton(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    envelope: &GenerateBatchDecodeEnvelope,
    session: &GenerateBatchDecodeSession,
    im_end_token: Option<u32>,
) -> Result<Vec<serde_json::Value>, String> {
    crate::qwen35_batch_spec::flush_spec_pending(m, gpu, &session.session_id)?;
    qwen35_activate_session(m, gpu, &session.session_id)?;
    let mut state = Qwen35RequestSessionState::take_from_loaded(m, gpu)?;

    let result = (|| -> Result<Vec<serde_json::Value>, String> {
        let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
        if logical_position != session.logical_position {
            return Err(format!(
                "decode session {} logical_position mismatch: expected={} resident={}",
                session.session_id, session.logical_position, logical_position
            ));
        }
        let outcome = qwen35_decode_token_outcome(
            m,
            gpu,
            &state.logits,
            session.max_tokens_remaining,
            im_end_token,
            &state.cursor.conversation_tokens,
            session.max_think_tokens,
            session.ignore_eos,
        )?;
        state.cursor.conversation_tokens.push(outcome.token);
        {
            let config = m
                .q35_config
                .as_ref()
                .ok_or_else(|| "qwen35 config missing".to_string())?;
            let weights = m
                .q35_weights
                .as_ref()
                .ok_or_else(|| "qwen35 weights missing".to_string())?;
            let scratch = m
                .q35_scratch
                .as_ref()
                .ok_or_else(|| "qwen35 scratch missing".to_string())?;
            qwen35::forward_scratch(
                gpu,
                weights,
                config,
                outcome.token,
                state.cursor.seq_pos,
                state.sequence_state.kv.as_mut().expect("qwen35 session KV"),
                state
                    .sequence_state
                    .recurrent
                    .as_mut()
                    .expect("qwen35 session dn")
                    .as_any_mut()
                    .downcast_mut::<qwen35::DeltaNetState>()
                    .expect("qwen35 session dn"),
                scratch,
            )
            .map_err(|e| format!("qwen35 fused dense native singleton decode advance: {e:?}"))?;
            crate::session::copy_logits(gpu, &state.logits, &scratch.logits)
                .map_err(|e| format!("save qwen35 native singleton logits snapshot: {e:?}"))?;
        }
        state.cursor.seq_pos += 1;
        let new_logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
        Ok(vec![serde_json::json!({
            "type": "generate_batch_decode_step_session_done",
            "id": envelope.id,
            "batch_id": envelope.batch_id,
            "session_id": session.id,
            "runtime_state_handle": session.session_id,
            "token": outcome.token,
            "text": outcome.text,
            "stop": outcome.stop,
            "finish_reason": outcome.finish_reason(),
            "logical_position": new_logical_position,
        })])
    })();

    let restore_result = state.restore_into_loaded(m, gpu);
    let save_result = restore_result.and_then(|()| qwen35_save_active_session(m, gpu));
    save_result?;
    result
}
