// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Qwen3.5 prefill: turning a (possibly multi-session) batch of prompts into
//! resident KV/DeltaNet state.
//!
//! Covers the fused-dense and grouped-MoE batched suffix-prefill kernels, the
//! serial reference path, batch-prompt materialization, prefix-hash candidate
//! computation + preflight (for prefix-cache reuse), semantic-boundary
//! checkpoints, and the per-session prefill-checkpoint emit helpers. Extracted
//! verbatim from the former `main.rs` monolith (no behavior change); items
//! called from `main.rs` are `pub`.

use std::collections::HashMap;
use std::time::Instant;

use hipfire_arch_qwen35::qwen35;
use hipfire_generate::sampler::SamplerConfig;
use hipfire_generate::{
    build_qwen35_fused_dense_prefill_batch_contract, compute_qwen35_prefix_hash,
    plan_generate_batch_prefill_qwen35, prefix_hash_preflight_done_json,
    qwen35_fused_prefill_boundary_cuts, qwen35_generate_batch_prefill_done_json,
    qwen35_generate_batch_prefill_session_done_json, qwen35_prefill_checkpoint_boundary_kind,
    qwen35_prefill_checkpoint_session_id, qwen35_prefill_scratch_target_batch,
    select_qwen35_prefill_batch_backend, validate_qwen35_fused_grouped_moe_prefill_batch_preflight,
    GenerateBatchPrefillEnvelope, GenerateBatchPrefillPlan, GenerateBatchPrefillSession,
    PrefixHashPreflightCandidate, PrefixHashPreflightEnvelope, Qwen35FusedDensePrefillInputKind,
    Qwen35PrefillBatchBackend, Qwen35PrefillBatchResult, Qwen35PrefillCheckpointHook,
    Qwen35PrefillCheckpointKind, Qwen35PrefillSessionResult, Qwen35PreparedPrefillSession,
    Qwen35SemanticBoundaryCheckpoint,
};
use hipfire_model::is_qwen35_family_arch_id;
use hipfire_prompt as prompt_frame;
use hipfire_runtime::sampler;
use hipfire_state::{
    generate_state_kinds_include_required, model_worker_runtime_view_json,
    SequenceStateArenaBackend, SequenceStateCheckpointRequest, SequenceStateForkRequest,
    SequenceStatePageKind,
};

use crate::model::{effective_raw, LoadedModel};
use crate::output_filter::normalize_daemon_prompt;
use crate::session::{
    loaded_model_state_arena_backend, loaded_model_worker_runtime_view, qwen35_activate_session,
    qwen35_active_logical_position, qwen35_allocate_session_state, qwen35_reset_active_session,
    qwen35_save_active_session, sequence_state_arena_activate_session,
    sequence_state_arena_active_logical_position, sequence_state_arena_checkpoint_session_state,
    sequence_state_arena_fork_session_state, sequence_state_arena_is_session_resident,
    sequence_state_arena_reset_active_session, sequence_state_arena_resident_session_count,
    validate_qwen35_fused_dense_prefill_model_capability,
    validate_qwen35_fused_grouped_moe_prefill_model_capability, Qwen35RequestSessionState,
};

/// Emit a `generate_batch_prefill_session_done` checkpoint event for one
/// session as the batch prefill advances past a semantic boundary (the hook the
/// prefill kernels call so clients can resume from a cached prefix).
/// Whether prefill mints a Final checkpoint per session.
///
/// Off by default. The checkpoint is a full clone of the session state, and the
/// only path that could attach to one is gated on a `runtime_state_handle` that
/// no production caller sets — while releasing the request session does not
/// free the clone (BUGS.md, "Session release LEAKS its KV and DeltaNet GPU
/// buffers"). So every request left a second session's worth of KV behind for
/// nothing. Load-time, so resolving once is correct.
fn qwen35_final_checkpoints_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        if let Ok(v) = std::env::var("HIPFIRE_QWEN35_FINAL_CHECKPOINTS") {
            return matches!(v.trim(), "1" | "true" | "on" | "yes");
        }
        hipfire_config::load_config_bundle()
            .config
            .qwen35_final_checkpoints
    })
}

pub fn emit_qwen35_prefill_checkpoint(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    arena_backend: SequenceStateArenaBackend,
    hook: Qwen35PrefillCheckpointHook<'_>,
) -> Result<String, String> {
    if qwen35_prefill_checkpoint_boundary_kind(hook).is_empty() {
        return Err("qwen35 prefill checkpoint boundary kind is empty".to_string());
    }
    let checkpoint_id = qwen35_prefill_checkpoint_session_id(hook);
    sequence_state_arena_checkpoint_session_state(
        arena_backend,
        m,
        gpu,
        SequenceStateCheckpointRequest {
            source_session_id: hook.source_state_handle,
            dest_session_id: &checkpoint_id,
            expected_logical_position: hook.logical_position,
            requested_prefix_hash: None,
            checkpoint_prefix_hash: Some(hook.prefix_hash),
        },
    )?;
    Ok(checkpoint_id)
}

/// Prefill the active session's prompt suffix into resident KV/DeltaNet state,
/// selecting the batched (fused-dense / grouped-MoE) or serial backend and
/// emitting per-boundary checkpoints. The single-session prefill entry point.
pub fn qwen35_prefill_active_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    tokens: &[u32],
    replay_as_generated_suffix: bool,
) -> Result<usize, String> {
    debug_assert!(
        m.active
            .sequence_state
            .as_ref()
            .is_none_or(|s| m.active.cursor.seq_pos >= s.shared_floor),
        "prefill would write KV below the floor it shares with a fork (rewind_kv_to first)"
    );
    if tokens.is_empty() {
        return Ok(0);
    }
    // The session's own cache, not the model's: a batch session can be sized
    // below the model's physical_cap, and the kernels index the session's cache.
    let physical_cap = m.kv_cache().map_or(m.physical_cap, |kv| kv.physical_cap);
    if m.active.cursor.seq_pos + tokens.len() > physical_cap {
        return Err(format!(
            "generate_batch_prefill exceeds loaded KV budget: seq_pos={} + prefill={} > physical_cap={}",
            m.active.cursor.seq_pos,
            tokens.len(),
            physical_cap
        ));
    }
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
        .ok_or_else(|| "qwen35 scratch missing; PP batch-prefill is not supported".to_string())?;
    let ss = m
        .active
        .sequence_state
        .as_mut()
        .ok_or_else(|| "qwen35 active session missing decode state".to_string())?;
    let kv = ss
        .kv
        .as_mut()
        .ok_or_else(|| "qwen35 active session missing KV cache".to_string())?;
    let dn = ss
        .recurrent
        .as_mut()
        .ok_or_else(|| "qwen35 active session missing DeltaNet state".to_string())?
        .as_any_mut()
        .downcast_mut::<qwen35::DeltaNetState>()
        .ok_or_else(|| "qwen35 active recurrent state is DeltaNetState".to_string())?;
    let hier_enabled = kv.hier.as_ref().map(|h| h.enabled).unwrap_or(false);
    // Deferred-hierarchical KV: on a CONTINUED turn (history present, seq_pos > 0),
    // drain the hot ring into cold here at the prefill entry — i.e. during the idle
    // gap between turns, off the decode critical path. The next turn's prompt then
    // prefills into a near-empty hot ring with full (compressed) history in cold.
    // Flag-gated (hier.enabled); no-op for fresh sessions (seq_pos == 0 → reset path).
    if hier_enabled && m.active.cursor.seq_pos > 0 {
        if let Some(h) = kv.hier.as_mut() {
            let keep = std::env::var("HIPFIRE_KV_IDLE_KEEP")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0usize);
            h.idle_compact(gpu, keep)
                .map_err(|e| format!("qwen35 hierarchical idle_compact failed: {e:?}"))?;
        }
    }
    // Hierarchical KV requires the per-token attention dispatch (its hot-ring append
    // + two-tier read live there); the batched forward_prefill_batch path bypasses
    // it. Force the per-token forward_scratch prefill so the hot ring is populated.
    if replay_as_generated_suffix || hier_enabled {
        for &token in tokens {
            m.active.cursor.conversation_tokens.push(token);
            qwen35::forward_scratch(
                gpu,
                weights,
                config,
                token,
                m.active.cursor.seq_pos,
                kv,
                dn,
                scratch,
            )
            .map_err(|e| format!("qwen35 forward_scratch suffix replay failed: {e:?}"))?;
            m.active.cursor.seq_pos += 1;
        }
    } else {
        let pos = m.active.cursor.seq_pos;
        qwen35::forward_prefill_batch(
            gpu, weights, config, tokens, pos, kv, dn, scratch, None, None, None, None,
        )
        .map_err(|e| format!("qwen35 forward_prefill_batch failed: {e:?}"))?;
        m.active.cursor.seq_pos += tokens.len();
        m.active
            .cursor
            .conversation_tokens
            .extend_from_slice(tokens);
    }
    gpu.hip
        .device_synchronize()
        .map_err(|e| format!("qwen35 batch-prefill session sync failed: {e:?}"))?;
    m.active.q35_active_prefilled_generated_suffix_len = if replay_as_generated_suffix {
        tokens.len()
    } else {
        0
    };
    Ok(tokens.len())
}

/// Steer-capture prefill: run the block-hooked qwen35 forward ONCE over `tokens`
/// from a fresh single-sequence state (positions from 0), discarding logits, so
/// the wired block-boundary steer hook (`maybe_steer_block_batched`) folds the
/// last-prompt-token residual per layer into the active capture session. Reuses
/// the exact serving forward-assembly (`qwen35_prefill_active_session` →
/// `forward_prefill_batch`) so residuals match serving. Resets the active session
/// before AND after so the capture prompt leaves no state for the next request.
pub fn run_steer_capture_prefill_qwen35(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    tokens: &[u32],
) -> Result<(), String> {
    if !is_qwen35_family_arch_id(m.arch_id) {
        return Err(format!(
            "steer_capture: arch_id {} is not qwen35 family",
            m.arch_id
        ));
    }
    // Fresh single-sequence state: seq_pos=0, KV + DeltaNet cleared.
    qwen35_reset_active_session(m, gpu)?;
    let result = qwen35_prefill_active_session(m, gpu, tokens, false).map(|_| ());
    // Tear down so the capture prompt does not leak into the next real request.
    qwen35_reset_active_session(m, gpu)?;
    result
}

/// Serial-path prefill of one owned session's token segment (the per-session
/// unit the serial batch driver loops over).
pub fn qwen35_prefill_owned_session_serial_segment(
    gpu: &mut hipfire_rdna::Gpu,
    weights: &qwen35::Qwen35Weights,
    config: &qwen35::Qwen35Config,
    scratch: &qwen35::Qwen35Scratch,
    state: &mut Qwen35RequestSessionState,
    tokens: &[u32],
) -> Result<usize, String> {
    for &token in tokens {
        qwen35::forward_scratch(
            gpu,
            weights,
            config,
            token,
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
        .map_err(|e| format!("qwen35 serial boundary prefill segment failed: {e:?}"))?;
        state.cursor.seq_pos += 1;
        state.cursor.conversation_tokens.push(token);
    }
    Ok(tokens.len())
}

/// Turn a batch-prefill session request (prompt text or pre-tokenized suffix +
/// system prompt) into the concrete token sequence to prefill, applying the
/// chat frame and prompt normalization.
pub fn qwen35_materialize_batch_prefill_prompt(
    m: &LoadedModel,
    session: &GenerateBatchPrefillSession,
) -> Result<Vec<u32>, String> {
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| "tokenizer not loaded".to_string())?;
    let prompt = session.prompt.as_deref().unwrap_or("");
    let prompt_norm = normalize_daemon_prompt(prompt);
    let prompt = prompt_norm.as_ref();
    let raw_q_tokens = tokenizer.encode(prompt);
    // Prompt-hash/preload sessions that declare a zero logical position need
    // to materialize the full prompt from position zero even if another active
    // resident session has advanced m.active.cursor.seq_pos. Attached prompt sessions also
    // render from zero so the daemon can slice off the cached prefix that was
    // fingerprinted by prefix_hash_preflight, and so does a later slice of a
    // sliced prefill (`prefill_until`), which skips the part already prefilled.
    let seq_pos_for_prompt = if session.state_handle.runtime_state_handle.is_some()
        || session.prefill_until.is_some()
        || (session.state_handle.logical_position == 0
            && session.state_handle.cached_prefix_tokens == 0)
    {
        0
    } else {
        m.active.cursor.seq_pos
    };
    let assistant_prefix =
        prompt_frame::AssistantPrefix::from_label(Some(&session.assistant_prefix));
    let try_jinja = m.renders_jinja() && seq_pos_for_prompt == 0;
    let system_prompt = session.system_prompt.as_deref();
    let tools = session.tools.as_deref();
    let messages_history = session.messages_history.as_deref();

    if try_jinja {
        let template = m.chat_template.as_ref().unwrap();
        let frame = prompt_frame::JinjaChatFrame {
            tokenizer,
            template,
            system: system_prompt,
            user: prompt,
            reasoning_effort: hipfire_prompt::template_reasoning_effort(session.max_think_tokens),
            enable_thinking: session.max_think_tokens != 1,
            bos_token: None,
        };
        let render_result = if tools.is_some() || messages_history.is_some() {
            let synthesized: Vec<prompt_frame::Message>;
            let messages_slice: &[prompt_frame::Message] = match messages_history {
                Some(m) => m,
                None => {
                    let mut v = Vec::new();
                    if let Some(sys) = system_prompt {
                        v.push(prompt_frame::Message {
                            role: prompt_frame::Role::System,
                            content: sys.to_string(),
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                        });
                    }
                    v.push(prompt_frame::Message {
                        role: prompt_frame::Role::User,
                        content: prompt.to_string(),
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                    });
                    synthesized = v;
                    &synthesized
                }
            };
            frame.render_messages(messages_slice, tools, None)
        } else {
            frame.render()
        };
        match render_result {
            Ok(rendered) => {
                // Diagnostic: the exact rendered prompt, one file per session.
                if let Some(dir) = std::env::var_os("HIPFIRE_DEBUG_RENDER_DIR") {
                    let path = std::path::Path::new(&dir).join(format!("{}.txt", session.id));
                    let _ = std::fs::write(path, &rendered);
                }
                Ok(tokenizer.encode(&rendered))
            }
            Err(e) => {
                tracing::warn!("batch-prefill jinja render failed ({e}) -- falling back to Plain");
                Ok(prompt_frame::ChatFrame {
                    tokenizer,
                    system: system_prompt,
                    user: "",
                    assistant_prefix,
                    raw: effective_raw(m, session.raw),
                }
                .build_tokens_with_history(&raw_q_tokens, messages_history))
            }
        }
    } else {
        Ok(prompt_frame::ChatFrame {
            tokenizer,
            system: if seq_pos_for_prompt == 0 {
                system_prompt
            } else {
                None
            },
            user: "",
            assistant_prefix,
            raw: effective_raw(m, session.raw),
        }
        .build_tokens_with_history(
            &raw_q_tokens,
            messages_history.filter(|_| seq_pos_for_prompt == 0),
        ))
    }
}

/// Compute the prefix-hash candidates for a session's prompt (one per semantic
/// boundary), used to match against cached prefixes for KV reuse.
pub fn qwen35_prefix_hash_candidates(
    m: &LoadedModel,
    session: &GenerateBatchPrefillSession,
) -> Result<Vec<PrefixHashPreflightCandidate>, String> {
    let full_tokens = qwen35_materialize_batch_prefill_prompt(m, session)?;
    qwen35_prefix_hash_candidates_for_tokens(m, session, &full_tokens)
}

/// [`qwen35_prefix_hash_candidates`] over an explicit token slice (the
/// tokenizer-free core, shared by the request and preflight paths).
pub fn qwen35_prefix_hash_candidates_for_tokens(
    m: &LoadedModel,
    session: &GenerateBatchPrefillSession,
    full_tokens: &[u32],
) -> Result<Vec<PrefixHashPreflightCandidate>, String> {
    let tokenizer = m
        .tokenizer
        .as_ref()
        .ok_or_else(|| "tokenizer not loaded".to_string())?;
    let full_hash = compute_qwen35_prefix_hash(
        m.arch_id,
        m.q35_kv_mode.as_deref(),
        &session.state_handle.state_kinds,
        &session.assistant_prefix,
        session.max_think_tokens,
        full_tokens,
    );
    let mut candidates = Vec::new();
    let boundary_tokens: Vec<(&str, Vec<u32>)> = [
        ("message_end", "<|im_end|>"),
        ("vision_end", "<|vision_end|>"),
        ("tool_end", "<|tool_call_end|>"),
        ("tool_response_end", "<|tool_response_end|>"),
    ]
    .into_iter()
    .filter_map(|(boundary, marker)| {
        let marker_tokens = tokenizer
            .special_token_id(marker)
            .map(|id| vec![id])
            .unwrap_or_else(|| tokenizer.encode(marker));
        if marker_tokens.is_empty() {
            None
        } else {
            Some((boundary, marker_tokens))
        }
    })
    .collect();
    let mut boundary_index = 0usize;
    let mut push_boundary_candidate = |candidates: &mut Vec<PrefixHashPreflightCandidate>,
                                       prefix_len: usize,
                                       boundary: &str| {
        if prefix_len == 0 || prefix_len >= full_tokens.len() {
            return;
        }
        let hash = compute_qwen35_prefix_hash(
            m.arch_id,
            m.q35_kv_mode.as_deref(),
            &session.state_handle.state_kinds,
            &session.assistant_prefix,
            session.max_think_tokens,
            &full_tokens[..prefix_len],
        );
        if !candidates
            .iter()
            .any(|candidate: &PrefixHashPreflightCandidate| {
                candidate.hash.prefix_len == hash.prefix_len && candidate.hash.value == hash.value
            })
        {
            candidates.push(PrefixHashPreflightCandidate {
                hash,
                boundary: boundary.to_string(),
                boundary_index,
                checkpoint_id: None,
            });
            boundary_index += 1;
        }
    };
    for (idx, _) in full_tokens.iter().enumerate() {
        let prefix_len = idx + 1;
        if prefix_len >= full_tokens.len() {
            continue;
        }
        let Some((boundary, _)) = boundary_tokens.iter().find(|(_, marker_tokens)| {
            prefix_len >= marker_tokens.len()
                && full_tokens[prefix_len - marker_tokens.len()..prefix_len] == marker_tokens[..]
        }) else {
            continue;
        };
        push_boundary_candidate(&mut candidates, prefix_len, boundary);
    }

    let assistant_start: Vec<u32> = [
        tokenizer.encode("<|im_start|>"),
        tokenizer.encode("assistant"),
        tokenizer.encode("\n"),
    ]
    .into_iter()
    .flatten()
    .collect();
    if !assistant_start.is_empty() && full_tokens.len() > assistant_start.len() {
        for idx in 0..=full_tokens.len() - assistant_start.len() {
            if full_tokens[idx..idx + assistant_start.len()] == assistant_start[..] {
                push_boundary_candidate(&mut candidates, idx, "assistant_turn_start");
            }
        }
    }
    candidates.push(PrefixHashPreflightCandidate {
        hash: full_hash,
        boundary: "full".to_string(),
        boundary_index: candidates.len(),
        checkpoint_id: None,
    });
    candidates.sort_by_key(|candidate| candidate.hash.prefix_len);
    Ok(candidates)
}

/// Compute the semantic-boundary token offsets (turn / message boundaries) at
/// which prefill emits checkpoints and prefix hashes are anchored.
pub fn qwen35_semantic_boundary_checkpoints(
    m: &LoadedModel,
    session: &GenerateBatchPrefillSession,
    full_tokens: &[u32],
) -> Result<Vec<Qwen35SemanticBoundaryCheckpoint>, String> {
    if !session.semantic_boundary_checkpoints {
        return Ok(Vec::new());
    }
    if matches!(
        std::env::var("HIPFIRE_PREFIX_BOUNDARY_CHECKPOINTS")
            .ok()
            .as_deref(),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    ) {
        return Ok(Vec::new());
    }
    let candidates = qwen35_prefix_hash_candidates_for_tokens(m, session, full_tokens)?;
    if std::env::var_os("HIPFIRE_DEBUG_PREFIX_BOUNDARIES").is_some() {
        tracing::debug!(
            "prefix boundary candidates session={} tokens={} candidates={}",
            session.id,
            full_tokens.len(),
            candidates.len()
        );
        for candidate in &candidates {
            tracing::debug!(
                "prefix boundary candidate session={} boundary={} index={} len={} hash={}",
                session.id,
                candidate.boundary,
                candidate.boundary_index,
                candidate.hash.prefix_len,
                candidate.hash.value
            );
        }
    }
    Ok(candidates
        .into_iter()
        .filter(|candidate| candidate.boundary != "full")
        .filter(|candidate| candidate.hash.prefix_len > 0)
        .filter(|candidate| candidate.hash.prefix_len < full_tokens.len())
        .map(|candidate| Qwen35SemanticBoundaryCheckpoint {
            checkpoint_id: None,
            prefix_len: candidate.hash.prefix_len,
            hash: candidate.hash,
            boundary: candidate.boundary,
            boundary_index: candidate.boundary_index,
        })
        .collect())
}

/// Checkpoints a cold prefill may take, `HIPFIRE_PREFIX_MINT_MAX` (default 4; 0 = no
/// cap). Each is a full snapshot — ~72 MB of DeltaNet state on the 27B plus the KV up
/// to that boundary — and a long tool conversation has a boundary per turn: one cold
/// 28.7K-token Corrode conversation minted ~45 at once, most released straight back
/// (the server keeps 16), and two of them together drove GTT to 107 GiB.
fn cold_mint_max() -> usize {
    std::env::var("HIPFIRE_PREFIX_MINT_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
}

/// Keep the first `max - 1` boundaries and the last. The early ones are what other
/// requests share (system turn, then stacked shared turns: `p1`, `p1 + p2`); the last
/// is where this conversation's next step attaches. The middle of one conversation is
/// reached by nobody else.
fn cap_cold_boundaries<T>(mut boundaries: Vec<T>, max: usize) -> Vec<T> {
    if max == 0 || boundaries.len() <= max {
        return boundaries;
    }
    let last = boundaries.pop();
    boundaries.truncate(max - 1);
    boundaries.extend(last);
    boundaries
}

/// Handle a `prefix_hash_preflight` request: compute the candidate hashes for a
/// prompt and report which prefix lengths the client can reuse, before any GPU
/// prefill work.
pub fn run_prefix_hash_preflight_qwen35(
    m: &LoadedModel,
    stdout: &mut dyn std::io::Write,
    envelope: &PrefixHashPreflightEnvelope,
) -> Result<(), String> {
    if !is_qwen35_family_arch_id(m.arch_id) {
        return Err(format!(
            "prefix_hash_preflight currently supports qwen35/qwen35-moe only (arch_id={})",
            m.arch_id
        ));
    }
    if envelope.boundary_policy != "semantic_chat_template" {
        return Err(
            "prefix_hash_preflight.boundary_policy must be semantic_chat_template".to_string(),
        );
    }
    let candidates = qwen35_prefix_hash_candidates(m, &envelope.session)?;
    let line =
        prefix_hash_preflight_done_json(&envelope.id, &envelope.boundary_policy, &candidates)?;
    let _ = writeln!(stdout, "{line}");
    let _ = stdout.flush();
    Ok(())
}

/// Batched suffix prefill dispatcher: pick the fused-dense or grouped-MoE kernel
/// for the loaded arch (falling back to the serial reference) and run it over
/// the prompt suffix.
pub fn qwen35_prefill_suffix_batch(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    batch_id: &str,
    prepared: &[Qwen35PreparedPrefillSession],
    plan: GenerateBatchPrefillPlan,
    backend: Qwen35PrefillBatchBackend,
) -> Result<Qwen35PrefillBatchResult, String> {
    // Hierarchical KV is a per-token-attention feature (hot-ring append + two-tier
    // read live in kv_cache_attention_dispatch); the fused batched-attention
    // backends bypass it. Route every session through the SerialReference path
    // (→ qwen35_prefill_active_session → per-token forward_scratch), which honours
    // the dispatch and the between-turns idle_compact hook. Serial per-token prefill
    // is slower than the fused batch, but hier is a KV-memory feature, not a
    // throughput one, so the trade is correct.
    let backend = if std::env::var("HIPFIRE_KV_HIERARCHICAL").ok().as_deref() == Some("1") {
        Qwen35PrefillBatchBackend::SerialReference
    } else {
        backend
    };
    let (attach_only, non_empty): (Vec<_>, Vec<_>) = prepared
        .iter()
        .partition(|session| session.tokens.is_empty());
    if !attach_only.is_empty() {
        let effective_backend = if non_empty.len() < 2 {
            Qwen35PrefillBatchBackend::SerialReference
        } else {
            backend
        };
        let mut sessions_by_id: HashMap<String, Qwen35PrefillSessionResult> = HashMap::new();
        let mut total_prefill_tokens = 0usize;
        let mut mode = match effective_backend {
            Qwen35PrefillBatchBackend::SerialReference => "serial_prefill",
            Qwen35PrefillBatchBackend::FusedDense => "qwen35_fused_dense_prefill",
            Qwen35PrefillBatchBackend::FusedGroupedMoe => "qwen35_fused_grouped_moe_prefill",
        };
        if !non_empty.is_empty() {
            let non_empty_prepared: Vec<Qwen35PreparedPrefillSession> =
                non_empty.into_iter().cloned().collect();
            let result = qwen35_prefill_suffix_batch(
                m,
                gpu,
                batch_id,
                &non_empty_prepared,
                plan,
                effective_backend,
            )?;
            total_prefill_tokens += result.total_prefill_tokens;
            mode = result.mode;
            for session in result.sessions {
                sessions_by_id.insert(session.id.clone(), session);
            }
        }
        for session in attach_only {
            qwen35_activate_session(m, gpu, &session.id)?;
            qwen35_save_active_session(m, gpu)?;
            let saved = m.q35_registry.sessions.get(&session.id).ok_or_else(|| {
                format!(
                    "qwen35 attach-only session {} missing after activation",
                    session.id
                )
            })?;
            let logical_position = saved.cursor.seq_pos + saved.kv_cache().compact_offset;
            let prefix_hash = compute_qwen35_prefix_hash(
                m.arch_id,
                m.q35_kv_mode.as_deref(),
                &session.state_kinds,
                &session.assistant_prefix,
                session.max_think_tokens,
                &saved.cursor.conversation_tokens,
            );
            if let Some(saved) = m.q35_registry.sessions.get_mut(&session.id) {
                saved.prefix_hash = Some(prefix_hash.clone());
            }
            sessions_by_id.insert(
                session.id.clone(),
                Qwen35PrefillSessionResult {
                    id: session.id.clone(),
                    prefill_tokens: 0,
                    logical_position,
                    cached_prefix_tokens: session.cached_prefix_tokens,
                    prefix_hash,
                    debug_sample_token: None,
                    boundary_checkpoints: Vec::new(),
                },
            );
        }
        let sessions = prepared
            .iter()
            .map(|session| {
                sessions_by_id
                    .remove(&session.id)
                    .ok_or_else(|| format!("qwen35 prefill result missing session {}", session.id))
            })
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Qwen35PrefillBatchResult {
            mode,
            plan,
            backend: effective_backend,
            total_prefill_tokens,
            sessions,
        });
    }

    if matches!(
        backend,
        Qwen35PrefillBatchBackend::FusedDense | Qwen35PrefillBatchBackend::FusedGroupedMoe
    ) {
        if let Err(err) = qwen35_fused_prefill_boundary_cuts(prepared) {
            if std::env::var_os("HIPFIRE_DEBUG_PREFIX_BOUNDARIES").is_some() {
                tracing::warn!("fused prefill boundary checkpoint fallback: {err}");
            }
            return qwen35_prefill_suffix_batch_serial_reference(
                m,
                gpu,
                batch_id,
                prepared,
                plan,
                Qwen35PrefillBatchBackend::SerialReference,
            );
        }
    }

    match backend {
        Qwen35PrefillBatchBackend::SerialReference => {
            qwen35_prefill_suffix_batch_serial_reference(m, gpu, batch_id, prepared, plan, backend)
        }
        Qwen35PrefillBatchBackend::FusedDense => {
            qwen35_prefill_suffix_batch_fused_dense(m, gpu, batch_id, prepared, plan, backend)
        }
        Qwen35PrefillBatchBackend::FusedGroupedMoe => {
            qwen35_prefill_suffix_batch_fused_grouped_moe(m, gpu, batch_id, prepared, plan, backend)
        }
    }
}

/// Checkpoint-emit variant for the owned-session serial segment path (mirrors
/// [`emit_qwen35_prefill_checkpoint`] for serially-prefilled owned sessions).
pub fn emit_qwen35_owned_prefill_checkpoint(
    sessions: &mut HashMap<String, Qwen35RequestSessionState>,
    gpu: &mut hipfire_rdna::Gpu,
    hook: Qwen35PrefillCheckpointHook<'_>,
    source: &mut Qwen35RequestSessionState,
) -> Result<String, String> {
    if qwen35_prefill_checkpoint_boundary_kind(hook).is_empty() {
        return Err("qwen35 prefill checkpoint boundary kind is empty".to_string());
    }
    let logical_position = source.cursor.seq_pos + source.kv_cache().compact_offset;
    if logical_position != hook.logical_position {
        return Err(format!(
            "qwen35 owned prefill checkpoint source {} logical_position mismatch: expected={} resident={}",
            hook.source_state_handle, hook.logical_position, logical_position
        ));
    }
    source.prefix_hash = Some(hook.prefix_hash.clone());
    let checkpoint_id = qwen35_prefill_checkpoint_session_id(hook);
    // A checkpoint is a prefix: map what it holds (rounded up to the KV group, as an
    // attach checkpoint is -- `session.rs`), not the source's whole decode capacity,
    // which every owned mint used to map in full.
    let group = hipfire_runtime::kv::KvCache::KVARN_GROUP;
    let cap = source.cursor.seq_pos.max(1).div_ceil(group) * group;
    let checkpoint = Qwen35RequestSessionState::fork_from_capped(gpu, source, Some(cap))?;
    source.mark_shared_through();
    sessions.insert(checkpoint_id.clone(), checkpoint);
    Ok(checkpoint_id)
}

/// Grouped-MoE batched suffix prefill: the fused kernel path for Qwen3.5 MoE
/// (arch_id 6), prefilling the whole suffix in batched layer passes with the
/// expert-grouped FFN.
/// Token cap for a single fused multi-session prefill dispatch.
///
/// `HIPFIRE_PREFILL_MAX_BATCH` cannot do this job: for the fused path it is a
/// **floor**, not a ceiling — `qwen35_prefill_scratch_target_batch` returns
/// `configured.max(required_rows)`, so lowering it grows the scratch to fit the
/// batch anyway and the whole prefill still goes out as one indivisible
/// dispatch. That is what leaves fused prefill with no latency cap at all.
///
/// Unset or `0` keeps the single-dispatch behaviour exactly. A value of 1 is
/// rejected along with 0 because a 1-token band would drive the batched path
/// per-token.
fn fused_prefill_chunk_tokens() -> Option<usize> {
    std::env::var("HIPFIRE_PREFILL_FUSED_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 2)
}

/// Run a fused prefill with the sessions it takes out of the registry in custody:
/// whatever `body` still holds when it returns -- on an error, a `?` included -- goes
/// back in the registry. The fused workers moved sessions into a local vector and
/// several exits (a scratch or checkpoint allocation failing under OOM, a missing
/// scratch) returned without restoring them, so each retried OOM stranded those
/// sessions' KV and DeltaNet state: a ratchet toward host OOM. On success `body`
/// has already consumed the vector and re-registered every session itself.
fn with_session_custody<T>(
    m: &mut LoadedModel,
    body: impl FnOnce(
        &mut LoadedModel,
        &mut Vec<(String, Qwen35RequestSessionState)>,
    ) -> Result<T, String>,
) -> Result<T, String> {
    let mut custody = Vec::new();
    let result = body(m, &mut custody);
    for (id, state) in custody {
        m.q35_registry.sessions.insert(id, state);
    }
    result
}

pub fn qwen35_prefill_suffix_batch_fused_grouped_moe(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    batch_id: &str,
    prepared: &[Qwen35PreparedPrefillSession],
    plan: GenerateBatchPrefillPlan,
    backend: Qwen35PrefillBatchBackend,
) -> Result<Qwen35PrefillBatchResult, String> {
    with_session_custody(m, |m, owned_sessions| {
        fused_grouped_moe_in_custody(m, gpu, batch_id, prepared, plan, backend, owned_sessions)
    })
}

fn fused_grouped_moe_in_custody(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    batch_id: &str,
    prepared: &[Qwen35PreparedPrefillSession],
    plan: GenerateBatchPrefillPlan,
    backend: Qwen35PrefillBatchBackend,
    owned_sessions: &mut Vec<(String, Qwen35RequestSessionState)>,
) -> Result<Qwen35PrefillBatchResult, String> {
    if plan != GenerateBatchPrefillPlan::GroupedMoeQwen35Candidate {
        return Err(format!(
            "qwen35 grouped-MoE fused prefill-session batch worker requires plan={}, got {}",
            GenerateBatchPrefillPlan::GroupedMoeQwen35Candidate.as_str(),
            plan.as_str()
        ));
    }
    validate_qwen35_fused_grouped_moe_prefill_batch_preflight(prepared, plan)?;
    qwen35_save_active_session(m, gpu)?;
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 config missing".to_string())?;
    if config.num_experts == 0 || !config.has_shared_expert {
        return Err(
            "qwen35 grouped-MoE fused prefill-session batch requires MoE/A3B weights".to_string(),
        );
    }
    let weights = m
        .q35_weights
        .as_ref()
        .ok_or_else(|| "qwen35 weights missing".to_string())?;
    let boundary_cuts = qwen35_fused_prefill_boundary_cuts(prepared)?;
    for spec in prepared {
        let state = match m.q35_registry.sessions.remove(&spec.id) {
            Some(state) => state,
            None => match qwen35_allocate_session_state(m, gpu, &spec.id) {
                Ok(state) => state,
                Err(e) => {
                    return Err(e);
                }
            },
        };
        let cap = state.kv_cache().physical_cap;
        if state.cursor.seq_pos + spec.tokens.len() > cap {
            let id = spec.id.to_string();
            let seq_pos = state.cursor.seq_pos;
            m.q35_registry.sessions.insert(id.clone(), state);
            return Err(format!(
                "generate_batch_prefill exceeds loaded KV budget for session {}: seq_pos={} + prefill={} > physical_cap={}",
                id,
                seq_pos,
                spec.tokens.len(),
                cap
            ));
        }
        owned_sessions.push((spec.id.to_string(), state));
    }

    if let Some(boundary_cuts) = boundary_cuts {
        let total_tokens = prepared.iter().map(|spec| spec.tokens.len()).sum::<usize>();
        let mut progress = vec![0usize; prepared.len()];
        let mut boundary_checkpoints_by_session = vec![Vec::new(); prepared.len()];
        let mut shape_total_tokens = 0usize;
        for &cut in &boundary_cuts {
            let active_indices: Vec<usize> = prepared
                .iter()
                .enumerate()
                .filter_map(|(idx, spec)| {
                    let end = spec.tokens.len().min(cut);
                    (progress[idx] < end).then_some(idx)
                })
                .collect();
            if active_indices.len() < 2 {
                let scratch = m.q35_scratch.as_ref().ok_or_else(|| {
                    "qwen35 scratch missing; grouped-MoE serial boundary segment is pp=1 only"
                        .to_string()
                })?;
                for &idx in &active_indices {
                    let start = progress[idx];
                    let end = prepared[idx].tokens.len().min(cut);
                    let state = &mut owned_sessions[idx].1;
                    let segment_tokens = match qwen35_prefill_owned_session_serial_segment(
                        gpu,
                        weights,
                        config,
                        scratch,
                        state,
                        &prepared[idx].tokens[start..end],
                    ) {
                        Ok(tokens) => tokens,
                        Err(err) => {
                            return Err(err);
                        }
                    };
                    shape_total_tokens += segment_tokens;
                    progress[idx] = end;
                    for mut boundary in prepared[idx]
                        .boundary_checkpoints
                        .iter()
                        .filter(|boundary| boundary.prefix_len == end)
                        .cloned()
                    {
                        let hook = Qwen35PrefillCheckpointHook {
                            batch_id,
                            session_id: &prepared[idx].id,
                            source_state_handle: &prepared[idx].id,
                            logical_position: prepared[idx].cached_prefix_tokens + end,
                            kind: Qwen35PrefillCheckpointKind::SemanticBoundary {
                                boundary: &boundary.boundary,
                                boundary_index: boundary.boundary_index,
                            },
                            prefix_hash: &boundary.hash,
                        };
                        let checkpoint_id_for_error = qwen35_prefill_checkpoint_session_id(hook);
                        let checkpoint_id = emit_qwen35_owned_prefill_checkpoint(
                            &mut m.q35_registry.sessions,
                            gpu,
                            hook,
                            state,
                        )
                        .map_err(|e| {
                            format!(
                                "qwen35 session {} failed to create fused semantic boundary checkpoint {}: {}",
                                prepared[idx].id, checkpoint_id_for_error, e
                            )
                        })?;
                        boundary.checkpoint_id = Some(checkpoint_id);
                        boundary_checkpoints_by_session[idx].push(boundary);
                    }
                }
                continue;
            }
            let worker_result = {
                let scratch = m.q35_scratch.as_mut().ok_or_else(|| {
                    "qwen35 scratch missing; grouped-MoE fused prefill is pp=1 only".to_string()
                })?;
                let scratch_target_batch = qwen35_prefill_scratch_target_batch(
                    config.paged_experts,
                    total_tokens,
                    std::env::var("HIPFIRE_PREFILL_MAX_BATCH").ok().as_deref(),
                    qwen35::default_prefill_max_batch(config),
                );
                let needs_scratch = scratch
                    .prefill_batch
                    .as_ref()
                    .map(|pbs| pbs.max_batch < scratch_target_batch)
                    .unwrap_or(true);
                if needs_scratch {
                    if let Some(existing) = scratch.prefill_batch.take() {
                        existing.free_gpu(gpu);
                    }
                    scratch.prefill_batch = Some(
                        qwen35::PrefillBatchScratch::new_without_tree_tape(
                            gpu,
                            config,
                            scratch_target_batch,
                        )
                        .map_err(|e| {
                            format!("allocate qwen35 grouped-MoE fused prefill scratch: {e:?}")
                        })?,
                    );
                }
                let pbs_max_batch = scratch.prefill_batch.as_ref().unwrap().max_batch;
                if pbs_max_batch < total_tokens {
                    return Err(format!(
                        "qwen35 grouped-MoE fused prefill scratch max_batch={pbs_max_batch} is smaller than required fused rows {}; increase HIPFIRE_PREFILL_MAX_BATCH or restart the daemon",
                        total_tokens,
                    ));
                }
                let pbs = scratch.prefill_batch.as_ref().unwrap();
                let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = owned_sessions
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(idx, (_, state))| {
                        let end = prepared[idx].tokens.len().min(cut);
                        (progress[idx] < end).then(|| qwen35::DensePrefillSessionBatchRow {
                            tokens: &prepared[idx].tokens[progress[idx]..end],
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
                    })
                    .collect();
                qwen35::forward_prefill_grouped_moe_session_batch(
                    gpu, weights, config, &mut rows, scratch, pbs,
                )
            };
            let shape = match worker_result {
                Ok(shape) => shape,
                Err(e) => {
                    return Err(format!(
                        "qwen35 grouped-MoE fused boundary prefill-session batch backend failed: {e:?}; \
                         use HIPFIRE_QWEN35_PREFILL_SESSION_BATCH=auto or serial"
                    ));
                }
            };
            shape_total_tokens += shape.total_tokens;
            for idx in active_indices {
                let start = progress[idx];
                let end = prepared[idx].tokens.len().min(cut);
                let state = &mut owned_sessions[idx].1;
                state.cursor.seq_pos += end - start;
                state
                    .cursor
                    .conversation_tokens
                    .extend_from_slice(&prepared[idx].tokens[start..end]);
                progress[idx] = end;
                for mut boundary in prepared[idx]
                    .boundary_checkpoints
                    .iter()
                    .filter(|boundary| boundary.prefix_len == end)
                    .cloned()
                {
                    let hook = Qwen35PrefillCheckpointHook {
                        batch_id,
                        session_id: &prepared[idx].id,
                        source_state_handle: &prepared[idx].id,
                        logical_position: prepared[idx].cached_prefix_tokens + end,
                        kind: Qwen35PrefillCheckpointKind::SemanticBoundary {
                            boundary: &boundary.boundary,
                            boundary_index: boundary.boundary_index,
                        },
                        prefix_hash: &boundary.hash,
                    };
                    let checkpoint_id_for_error = qwen35_prefill_checkpoint_session_id(hook);
                    let checkpoint_id =
                        emit_qwen35_owned_prefill_checkpoint(&mut m.q35_registry.sessions, gpu, hook, state).map_err(|e| {
                            format!(
                                "qwen35 session {} failed to create fused semantic boundary checkpoint {}: {}",
                                prepared[idx].id, checkpoint_id_for_error, e
                            )
                        })?;
                    boundary.checkpoint_id = Some(checkpoint_id);
                    boundary_checkpoints_by_session[idx].push(boundary);
                }
            }
        }
        let mut sessions = Vec::with_capacity(owned_sessions.len());
        for (idx, (id, mut state)) in std::mem::take(owned_sessions).into_iter().enumerate() {
            state.prefilled_generated_suffix_len = 0;
            let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
            let prefix_hash = compute_qwen35_prefix_hash(
                m.arch_id,
                m.q35_kv_mode.as_deref(),
                &prepared[idx].state_kinds,
                &prepared[idx].assistant_prefix,
                prepared[idx].max_think_tokens,
                &state.cursor.conversation_tokens,
            );
            state.prefix_hash = Some(prefix_hash.clone());
            sessions.push(Qwen35PrefillSessionResult {
                id: id.clone(),
                prefill_tokens: prepared[idx].tokens.len(),
                logical_position,
                cached_prefix_tokens: prepared[idx].cached_prefix_tokens,
                prefix_hash,
                debug_sample_token: None,
                boundary_checkpoints: std::mem::take(&mut boundary_checkpoints_by_session[idx]),
            });
            m.q35_registry.sessions.insert(id, state);
        }
        return Ok(Qwen35PrefillBatchResult {
            mode: "qwen35_fused_grouped_moe_prefill_boundary_chunked",
            plan,
            backend,
            total_prefill_tokens: shape_total_tokens,
            sessions,
        });
    }

    let worker_result = {
        let scratch = m.q35_scratch.as_mut().ok_or_else(|| {
            "qwen35 scratch missing; grouped-MoE fused prefill is pp=1 only".to_string()
        })?;
        let total_tokens = prepared.iter().map(|spec| spec.tokens.len()).sum::<usize>();
        let scratch_target_batch = qwen35_prefill_scratch_target_batch(
            config.paged_experts,
            total_tokens,
            std::env::var("HIPFIRE_PREFILL_MAX_BATCH").ok().as_deref(),
            qwen35::default_prefill_max_batch(config),
        );
        let needs_scratch = scratch
            .prefill_batch
            .as_ref()
            .map(|pbs| pbs.max_batch < scratch_target_batch)
            .unwrap_or(true);
        if needs_scratch {
            if let Some(existing) = scratch.prefill_batch.take() {
                existing.free_gpu(gpu);
            }
            scratch.prefill_batch = Some(
                qwen35::PrefillBatchScratch::new_without_tree_tape(
                    gpu,
                    config,
                    scratch_target_batch,
                )
                .map_err(|e| format!("allocate qwen35 grouped-MoE fused prefill scratch: {e:?}"))?,
            );
        }
        let pbs_max_batch = scratch.prefill_batch.as_ref().unwrap().max_batch;
        if pbs_max_batch < total_tokens {
            return Err(format!(
                "qwen35 grouped-MoE fused prefill scratch max_batch={pbs_max_batch} is smaller than required fused rows {}; increase HIPFIRE_PREFILL_MAX_BATCH or restart the daemon",
                total_tokens,
            ));
        }
        let pbs = scratch.prefill_batch.as_ref().unwrap();
        match fused_prefill_chunk_tokens() {
            // Default: one dispatch for the whole batch, exactly as before.
            None => {
                let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = owned_sessions
                    .iter_mut()
                    .zip(prepared.iter())
                    .map(|((_, state), spec)| qwen35::DensePrefillSessionBatchRow {
                        tokens: &spec.tokens,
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
            }
            // Capped: walk the batch in `step`-token bands so no single
            // dispatch is longer than the operator asked for. Each band is an
            // ordinary continuation call — same thing a second conversation
            // turn does — so the KV and DeltaNet state carry across bands.
            Some(step) => {
                // Every band must keep ALL sessions, because the fused entry
                // rejects a batch of fewer than two rows outright
                // (`validate_dense_prefill_session_batch_shape`). Banding
                // naively on the longest session strands the ragged tail as a
                // one-row dispatch and the whole prefill fails — measured, not
                // predicted. The batch kernel runs that ragged tail itself, but
                // only inside a call that started with two or more sessions, so
                // the banding must not split it out.
                //
                // So: cut bands inside the SHORTEST session, and let the final
                // band run to each session's own end. Every band then carries
                // every session. The cost is that the last band is up to
                // `step + (max_len - min_len)` tokens rather than `step` — the
                // cap is honoured except across the ragged tail, which is the
                // spread in prompt lengths.
                let min_len = prepared.iter().map(|s| s.tokens.len()).min().unwrap_or(0);
                let mut starts: Vec<usize> = Vec::new();
                let mut at = 0usize;
                while at.saturating_add(step) < min_len {
                    starts.push(at);
                    at = at.saturating_add(step);
                }
                starts.push(at);
                let last = starts.len() - 1;

                let mut band_result = Ok(());
                for (i, &begin) in starts.iter().enumerate() {
                    let is_last = i == last;
                    let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = owned_sessions
                        .iter_mut()
                        .zip(prepared.iter())
                        .map(|((_, state), spec)| {
                            let end = if is_last {
                                spec.tokens.len()
                            } else {
                                begin.saturating_add(step).min(spec.tokens.len())
                            };
                            qwen35::DensePrefillSessionBatchRow {
                                tokens: &spec.tokens[begin..end],
                                start_pos: state.cursor.seq_pos + begin,
                                kv_cache: state
                                    .sequence_state
                                    .kv
                                    .as_mut()
                                    .expect("qwen35 session KV"),
                                dn_state: state
                                    .sequence_state
                                    .recurrent
                                    .as_mut()
                                    .expect("qwen35 session dn")
                                    .as_any_mut()
                                    .downcast_mut::<qwen35::DeltaNetState>()
                                    .expect("qwen35 session dn"),
                                logits: &state.logits,
                            }
                        })
                        .collect();
                    if let Err(e) = qwen35::forward_prefill_grouped_moe_session_batch(
                        gpu, weights, config, &mut rows, scratch, pbs,
                    ) {
                        band_result = Err(e);
                        break;
                    }
                }
                // The bands together cover exactly the tokens the single
                // dispatch would have, so report the shape it would have.
                band_result.map(|()| qwen35::DensePrefillSessionBatchShape {
                    sessions: prepared.len(),
                    total_tokens: prepared.iter().map(|s| s.tokens.len()).sum(),
                    max_tokens_per_session: prepared
                        .iter()
                        .map(|s| s.tokens.len())
                        .max()
                        .unwrap_or(0),
                })
            }
        }
    };

    let shape = match worker_result {
        Ok(shape) => shape,
        Err(e) => {
            return Err(format!(
                "qwen35 grouped-MoE fused prefill-session batch backend failed: {e:?}; \
                 use HIPFIRE_QWEN35_PREFILL_SESSION_BATCH=auto or serial"
            ));
        }
    };

    let mut sessions = Vec::with_capacity(owned_sessions.len());
    for ((id, mut state), spec) in std::mem::take(owned_sessions)
        .into_iter()
        .zip(prepared.iter())
    {
        state.cursor.seq_pos += spec.tokens.len();
        state
            .cursor
            .conversation_tokens
            .extend_from_slice(&spec.tokens);
        state.prefilled_generated_suffix_len = if spec.replay_as_generated_suffix {
            spec.tokens.len()
        } else {
            0
        };
        let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
        let debug_sample_token = if spec.replay_as_generated_suffix
            && std::env::var_os("HIPFIRE_GENERATE_BATCH_PREFILL_DEBUG_SAMPLE").is_some()
        {
            let scratch = m.q35_scratch.as_ref().ok_or_else(|| {
                "qwen35 scratch missing; fused grouped-MoE debug sampling unavailable".to_string()
            })?;
            let mut rng_state = hipfire_runtime::sampler::initial_rng_state();
            let cfg = SamplerConfig {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 20,
                repeat_window: 0,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                blocked_tokens: Vec::new(),
            };
            Some(sampler::sample(
                gpu,
                &state.logits,
                &scratch.sample_buf,
                &scratch.repeat_buf,
                config.vocab_size,
                &spec.tokens,
                &cfg,
                &mut rng_state,
            ))
        } else {
            None
        };
        let prefix_hash = compute_qwen35_prefix_hash(
            m.arch_id,
            m.q35_kv_mode.as_deref(),
            &spec.state_kinds,
            &spec.assistant_prefix,
            spec.max_think_tokens,
            &state.cursor.conversation_tokens,
        );
        state.prefix_hash = Some(prefix_hash.clone());
        sessions.push(Qwen35PrefillSessionResult {
            id: id.clone(),
            prefill_tokens: spec.tokens.len(),
            logical_position,
            cached_prefix_tokens: spec.cached_prefix_tokens,
            prefix_hash,
            debug_sample_token,
            boundary_checkpoints: Vec::new(),
        });
        m.q35_registry.sessions.insert(id, state);
    }

    Ok(Qwen35PrefillBatchResult {
        mode: if prepared[0].replay_as_generated_suffix {
            "qwen35_fused_grouped_moe_suffix_replay"
        } else {
            "qwen35_fused_grouped_moe_prefill"
        },
        plan,
        backend,
        total_prefill_tokens: shape.total_tokens,
        sessions,
    })
}

/// Fused-dense batched suffix prefill: the fused kernel path for dense Qwen3.5
/// (arch_id 5), prefilling the suffix in batched layer passes.
pub fn qwen35_prefill_suffix_batch_fused_dense(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    batch_id: &str,
    prepared: &[Qwen35PreparedPrefillSession],
    plan: GenerateBatchPrefillPlan,
    backend: Qwen35PrefillBatchBackend,
) -> Result<Qwen35PrefillBatchResult, String> {
    with_session_custody(m, |m, owned_sessions| {
        fused_dense_in_custody(m, gpu, batch_id, prepared, plan, backend, owned_sessions)
    })
}

fn fused_dense_in_custody(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    batch_id: &str,
    prepared: &[Qwen35PreparedPrefillSession],
    plan: GenerateBatchPrefillPlan,
    backend: Qwen35PrefillBatchBackend,
    owned_sessions: &mut Vec<(String, Qwen35RequestSessionState)>,
) -> Result<Qwen35PrefillBatchResult, String> {
    let contract = build_qwen35_fused_dense_prefill_batch_contract(prepared, plan)?;

    // Worker API seam for the real dense implementation:
    //
    //   prefill_suffix_batch(&mut [&mut RequestSession])
    //
    // The serial-reference worker below owns the correctness oracle: every
    // session has isolated KV, DeltaNet recurrent state, conversation tokens,
    // and logits. The fused worker must preserve the same ownership contract.
    //
    // Do not call qwen35::forward_prefill_batch over concatenated session
    // tokens here. That function batches rows inside ONE causal sequence and
    // ONE DeltaNetState; using it across independent request sessions would
    // leak KV/DN state and produce numerically plausible but wrong continuations.
    //
    // The next implementation step is an arch-level dense-Qwen35 session batch
    // worker that accepts per-session KV/DN/logits handles and writes one
    // independent result row per session.
    qwen35_save_active_session(m, gpu)?;
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 config missing".to_string())?;
    let weights = m
        .q35_weights
        .as_ref()
        .ok_or_else(|| "qwen35 weights missing".to_string())?;
    let boundary_cuts = qwen35_fused_prefill_boundary_cuts(prepared)?;
    for spec in &contract.sessions {
        let state = match m.q35_registry.sessions.remove(spec.id) {
            Some(state) => state,
            None => match qwen35_allocate_session_state(m, gpu, &spec.id) {
                Ok(state) => state,
                Err(e) => {
                    return Err(e);
                }
            },
        };
        let cap = state.kv_cache().physical_cap;
        if state.cursor.seq_pos + spec.tokens.len() > cap {
            let id = spec.id.to_string();
            let seq_pos = state.cursor.seq_pos;
            m.q35_registry.sessions.insert(id.clone(), state);
            return Err(format!(
                "generate_batch_prefill exceeds loaded KV budget for session {}: seq_pos={} + prefill={} > physical_cap={}",
                id,
                seq_pos,
                spec.tokens.len(),
                cap
            ));
        }
        owned_sessions.push((spec.id.to_string(), state));
    }

    if let Some(boundary_cuts) = boundary_cuts {
        let mut progress = vec![0usize; contract.sessions.len()];
        let mut boundary_checkpoints_by_session = vec![Vec::new(); contract.sessions.len()];
        let mut shape_total_tokens = 0usize;
        for &cut in &boundary_cuts {
            let active_indices: Vec<usize> = contract
                .sessions
                .iter()
                .enumerate()
                .filter_map(|(idx, spec)| {
                    let end = spec.tokens.len().min(cut);
                    (progress[idx] < end).then_some(idx)
                })
                .collect();
            if active_indices.len() < 2 {
                let scratch = m.q35_scratch.as_ref().ok_or_else(|| {
                    "qwen35 scratch missing; fused dense serial boundary segment is pp=1 only"
                        .to_string()
                })?;
                for &idx in &active_indices {
                    let start = progress[idx];
                    let end = contract.sessions[idx].tokens.len().min(cut);
                    let state = &mut owned_sessions[idx].1;
                    let segment_tokens = match qwen35_prefill_owned_session_serial_segment(
                        gpu,
                        weights,
                        config,
                        scratch,
                        state,
                        &contract.sessions[idx].tokens[start..end],
                    ) {
                        Ok(tokens) => tokens,
                        Err(err) => {
                            return Err(err);
                        }
                    };
                    shape_total_tokens += segment_tokens;
                    progress[idx] = end;
                    for mut boundary in prepared[idx]
                        .boundary_checkpoints
                        .iter()
                        .filter(|boundary| boundary.prefix_len == end)
                        .cloned()
                    {
                        let hook = Qwen35PrefillCheckpointHook {
                            batch_id,
                            session_id: contract.sessions[idx].id,
                            source_state_handle: contract.sessions[idx].id,
                            logical_position: prepared[idx].cached_prefix_tokens + end,
                            kind: Qwen35PrefillCheckpointKind::SemanticBoundary {
                                boundary: &boundary.boundary,
                                boundary_index: boundary.boundary_index,
                            },
                            prefix_hash: &boundary.hash,
                        };
                        let checkpoint_id_for_error = qwen35_prefill_checkpoint_session_id(hook);
                        let checkpoint_id = emit_qwen35_owned_prefill_checkpoint(
                            &mut m.q35_registry.sessions,
                            gpu,
                            hook,
                            state,
                        )
                        .map_err(|e| {
                            format!(
                                "qwen35 session {} failed to create fused semantic boundary checkpoint {}: {}",
                                contract.sessions[idx].id, checkpoint_id_for_error, e
                            )
                        })?;
                        boundary.checkpoint_id = Some(checkpoint_id);
                        boundary_checkpoints_by_session[idx].push(boundary);
                    }
                }
                continue;
            }
            let worker_result = {
                let scratch = m.q35_scratch.as_mut().ok_or_else(|| {
                    "qwen35 scratch missing; fused dense prefill is pp=1 only".to_string()
                })?;
                let needs_scratch = scratch
                    .prefill_batch
                    .as_ref()
                    .map(|pbs| pbs.max_batch < contract.total_tokens)
                    .unwrap_or(true);
                if needs_scratch {
                    if let Some(existing) = scratch.prefill_batch.take() {
                        existing.free_gpu(gpu);
                    }
                    let max_batch = std::env::var("HIPFIRE_PREFILL_MAX_BATCH")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .filter(|&v| v >= 2)
                        .unwrap_or(qwen35::default_prefill_max_batch(config))
                        .max(contract.total_tokens);
                    scratch.prefill_batch = Some(
                        qwen35::PrefillBatchScratch::new_without_tree_tape(gpu, config, max_batch)
                            .map_err(|e| {
                                format!("allocate qwen35 fused dense prefill scratch: {e:?}")
                            })?,
                    );
                }
                let pbs_max_batch = scratch.prefill_batch.as_ref().unwrap().max_batch;
                if pbs_max_batch < contract.total_tokens {
                    return Err(format!(
                        "qwen35 fused dense prefill scratch max_batch={pbs_max_batch} is smaller than required fused rows {}; increase HIPFIRE_PREFILL_MAX_BATCH or restart the daemon",
                        contract.total_tokens,
                    ));
                }
                let pbs = scratch.prefill_batch.as_ref().unwrap();
                let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = owned_sessions
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(idx, (_, state))| {
                        let end = contract.sessions[idx].tokens.len().min(cut);
                        (progress[idx] < end).then(|| qwen35::DensePrefillSessionBatchRow {
                            tokens: &contract.sessions[idx].tokens[progress[idx]..end],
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
                    })
                    .collect();
                qwen35::forward_prefill_dense_session_batch(
                    gpu, weights, config, &mut rows, scratch, pbs,
                )
            };
            let shape = match worker_result {
                Ok(shape) => shape,
                Err(e) => {
                    return Err(format!(
                        "qwen35 fused dense boundary prefill-session batch backend failed: {e:?}; \
                         use HIPFIRE_QWEN35_PREFILL_SESSION_BATCH=auto or serial"
                    ));
                }
            };
            shape_total_tokens += shape.total_tokens;
            for idx in active_indices {
                let start = progress[idx];
                let end = contract.sessions[idx].tokens.len().min(cut);
                let state = &mut owned_sessions[idx].1;
                state.cursor.seq_pos += end - start;
                state
                    .cursor
                    .conversation_tokens
                    .extend_from_slice(&contract.sessions[idx].tokens[start..end]);
                progress[idx] = end;
                for mut boundary in prepared[idx]
                    .boundary_checkpoints
                    .iter()
                    .filter(|boundary| boundary.prefix_len == end)
                    .cloned()
                {
                    let hook = Qwen35PrefillCheckpointHook {
                        batch_id,
                        session_id: contract.sessions[idx].id,
                        source_state_handle: contract.sessions[idx].id,
                        logical_position: prepared[idx].cached_prefix_tokens + end,
                        kind: Qwen35PrefillCheckpointKind::SemanticBoundary {
                            boundary: &boundary.boundary,
                            boundary_index: boundary.boundary_index,
                        },
                        prefix_hash: &boundary.hash,
                    };
                    let checkpoint_id_for_error = qwen35_prefill_checkpoint_session_id(hook);
                    let checkpoint_id =
                        emit_qwen35_owned_prefill_checkpoint(&mut m.q35_registry.sessions, gpu, hook, state).map_err(|e| {
                            format!(
                                "qwen35 session {} failed to create fused semantic boundary checkpoint {}: {}",
                                contract.sessions[idx].id, checkpoint_id_for_error, e
                            )
                        })?;
                    boundary.checkpoint_id = Some(checkpoint_id);
                    boundary_checkpoints_by_session[idx].push(boundary);
                }
            }
        }
        let mut sessions = Vec::with_capacity(owned_sessions.len());
        for (idx, (id, mut state)) in std::mem::take(owned_sessions).into_iter().enumerate() {
            state.prefilled_generated_suffix_len = 0;
            let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
            let prefix_hash = compute_qwen35_prefix_hash(
                m.arch_id,
                m.q35_kv_mode.as_deref(),
                contract.sessions[idx].state_kinds,
                contract.sessions[idx].assistant_prefix,
                contract.sessions[idx].max_think_tokens,
                &state.cursor.conversation_tokens,
            );
            state.prefix_hash = Some(prefix_hash.clone());
            sessions.push(Qwen35PrefillSessionResult {
                id: id.clone(),
                prefill_tokens: contract.sessions[idx].tokens.len(),
                logical_position,
                cached_prefix_tokens: contract.sessions[idx].cached_prefix_tokens,
                prefix_hash,
                debug_sample_token: None,
                boundary_checkpoints: std::mem::take(&mut boundary_checkpoints_by_session[idx]),
            });
            m.q35_registry.sessions.insert(id, state);
        }
        return Ok(Qwen35PrefillBatchResult {
            mode: "qwen35_fused_dense_prefill_boundary_chunked",
            plan,
            backend,
            total_prefill_tokens: shape_total_tokens,
            sessions,
        });
    }

    let worker_result = {
        let scratch = m.q35_scratch.as_mut().ok_or_else(|| {
            "qwen35 scratch missing; fused dense prefill is pp=1 only".to_string()
        })?;
        let needs_scratch = scratch
            .prefill_batch
            .as_ref()
            .map(|pbs| pbs.max_batch < contract.total_tokens)
            .unwrap_or(true);
        if needs_scratch {
            if let Some(existing) = scratch.prefill_batch.take() {
                existing.free_gpu(gpu);
            }
            let max_batch = std::env::var("HIPFIRE_PREFILL_MAX_BATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v >= 2)
                .unwrap_or(qwen35::default_prefill_max_batch(config))
                .max(contract.total_tokens);
            scratch.prefill_batch = Some(
                qwen35::PrefillBatchScratch::new_without_tree_tape(gpu, config, max_batch)
                    .map_err(|e| format!("allocate qwen35 fused dense prefill scratch: {e:?}"))?,
            );
        }
        let pbs_max_batch = scratch.prefill_batch.as_ref().unwrap().max_batch;
        if pbs_max_batch < contract.total_tokens {
            return Err(format!(
                "qwen35 fused dense prefill scratch max_batch={pbs_max_batch} is smaller than required fused rows {}; increase HIPFIRE_PREFILL_MAX_BATCH or restart the daemon",
                contract.total_tokens,
            ));
        }
        let pbs = scratch.prefill_batch.as_ref().unwrap();
        let mut rows: Vec<qwen35::DensePrefillSessionBatchRow<'_>> = owned_sessions
            .iter_mut()
            .zip(contract.sessions.iter())
            .map(|((_, state), spec)| qwen35::DensePrefillSessionBatchRow {
                tokens: spec.tokens,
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
    };

    let shape = match worker_result {
        Ok(shape) => shape,
        Err(e) => {
            return Err(format!(
                "qwen35 fused dense prefill-session batch backend failed: {e:?}; \
                 use HIPFIRE_QWEN35_PREFILL_SESSION_BATCH=auto or serial"
            ));
        }
    };

    let mut sessions = Vec::with_capacity(owned_sessions.len());
    for ((id, mut state), spec) in std::mem::take(owned_sessions)
        .into_iter()
        .zip(contract.sessions.iter())
    {
        state.cursor.seq_pos += spec.tokens.len();
        state
            .cursor
            .conversation_tokens
            .extend_from_slice(spec.tokens);
        state.prefilled_generated_suffix_len = if spec.replay_as_generated_suffix {
            spec.tokens.len()
        } else {
            0
        };
        let logical_position = state.cursor.seq_pos + state.kv_cache().compact_offset;
        let debug_sample_token = if spec.replay_as_generated_suffix
            && std::env::var_os("HIPFIRE_GENERATE_BATCH_PREFILL_DEBUG_SAMPLE").is_some()
        {
            let scratch = m.q35_scratch.as_ref().ok_or_else(|| {
                "qwen35 scratch missing; fused dense debug sampling unavailable".to_string()
            })?;
            let mut rng_state = hipfire_runtime::sampler::initial_rng_state();
            let cfg = SamplerConfig {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 20,
                repeat_window: 0,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                blocked_tokens: Vec::new(),
            };
            Some(sampler::sample(
                gpu,
                &state.logits,
                &scratch.sample_buf,
                &scratch.repeat_buf,
                config.vocab_size,
                spec.tokens,
                &cfg,
                &mut rng_state,
            ))
        } else {
            None
        };
        let prefix_hash = compute_qwen35_prefix_hash(
            m.arch_id,
            m.q35_kv_mode.as_deref(),
            spec.state_kinds,
            spec.assistant_prefix,
            spec.max_think_tokens,
            &state.cursor.conversation_tokens,
        );
        state.prefix_hash = Some(prefix_hash.clone());
        sessions.push(Qwen35PrefillSessionResult {
            id: id.clone(),
            prefill_tokens: spec.tokens.len(),
            logical_position,
            cached_prefix_tokens: spec.cached_prefix_tokens,
            prefix_hash,
            debug_sample_token,
            boundary_checkpoints: Vec::new(),
        });
        m.q35_registry.sessions.insert(id, state);
    }

    Ok(Qwen35PrefillBatchResult {
        mode: match contract.input_kind {
            Qwen35FusedDensePrefillInputKind::FullPrompt => "qwen35_fused_dense_prefill",
            Qwen35FusedDensePrefillInputKind::GeneratedSuffixReplay => {
                "qwen35_fused_dense_suffix_replay"
            }
        },
        plan,
        backend,
        total_prefill_tokens: shape.total_tokens,
        sessions,
    })
}

/// Serial reference suffix prefill: one token at a time via the per-token
/// forward — the correctness baseline the batched kernels are checked against
/// and the fallback when no fused kernel applies.
pub fn qwen35_prefill_suffix_batch_serial_reference(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    batch_id: &str,
    prepared: &[Qwen35PreparedPrefillSession],
    plan: GenerateBatchPrefillPlan,
    backend: Qwen35PrefillBatchBackend,
) -> Result<Qwen35PrefillBatchResult, String> {
    // Reference implementation: exact serial activation/prefill over isolated
    // per-session KV + DeltaNet state. This is the correctness oracle for the
    // future fused dense-Qwen35 path. Do not replace this with concatenating
    // sessions into one `forward_prefill_batch` call: that would share one
    // DeltaNet recurrent state and one causal sequence across independent
    // requests.
    let mut total_prefill_tokens = 0usize;
    let mut results = Vec::with_capacity(prepared.len());
    for session in prepared {
        qwen35_activate_session(m, gpu, &session.id)?;
        let mut boundary_checkpoints = Vec::new();
        let prefilled = if session.boundary_checkpoints.is_empty()
            || session.replay_as_generated_suffix
        {
            qwen35_prefill_active_session(
                m,
                gpu,
                &session.tokens,
                session.replay_as_generated_suffix,
            )?
        } else {
            let mut prefilled = 0usize;
            let mut boundaries = session.boundary_checkpoints.clone();
            boundaries.sort_by_key(|boundary| boundary.prefix_len);
            for mut boundary in boundaries {
                if boundary.prefix_len <= prefilled || boundary.prefix_len > session.tokens.len() {
                    continue;
                }
                let segment = &session.tokens[prefilled..boundary.prefix_len];
                prefilled += qwen35_prefill_active_session(m, gpu, segment, false)?;
                let logical_position = qwen35_active_logical_position(m)?;
                // `prefix_len` indexes `tokens`, which start after any attached
                // prefix; the session's position counts that prefix too.
                if logical_position != session.cached_prefix_tokens + boundary.prefix_len {
                    return Err(format!(
                        "qwen35 semantic boundary checkpoint position mismatch for session {}: boundary_len={} logical_position={}",
                        session.id,
                        session.cached_prefix_tokens + boundary.prefix_len,
                        logical_position
                    ));
                }
                let hook = Qwen35PrefillCheckpointHook {
                    batch_id,
                    session_id: &session.id,
                    source_state_handle: &session.id,
                    logical_position,
                    kind: Qwen35PrefillCheckpointKind::SemanticBoundary {
                        boundary: &boundary.boundary,
                        boundary_index: boundary.boundary_index,
                    },
                    prefix_hash: &boundary.hash,
                };
                let checkpoint_id_for_error = qwen35_prefill_checkpoint_session_id(hook);
                let checkpoint_id = emit_qwen35_prefill_checkpoint(
                    m,
                    gpu,
                    loaded_model_state_arena_backend(m),
                    hook,
                )
                .map_err(|e| {
                    format!(
                        "qwen35 session {} failed to create semantic boundary checkpoint {}: {}",
                        session.id, checkpoint_id_for_error, e
                    )
                })?;
                qwen35_activate_session(m, gpu, &session.id)?;
                boundary.checkpoint_id = Some(checkpoint_id);
                boundary_checkpoints.push(boundary);
            }
            if prefilled < session.tokens.len() {
                prefilled +=
                    qwen35_prefill_active_session(m, gpu, &session.tokens[prefilled..], false)?;
            }
            prefilled
        };
        let logical_position = qwen35_active_logical_position(m)?;
        let debug_sample_token = if session.replay_as_generated_suffix
            && std::env::var_os("HIPFIRE_GENERATE_BATCH_PREFILL_DEBUG_SAMPLE").is_some()
        {
            let config = m
                .q35_config
                .as_ref()
                .ok_or_else(|| "qwen35 config missing".to_string())?;
            let scratch = m.q35_scratch.as_ref().ok_or_else(|| {
                "qwen35 scratch missing; PP batch-prefill is not supported".to_string()
            })?;
            let mut rng_state = hipfire_runtime::sampler::initial_rng_state();
            let cfg = SamplerConfig {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 20,
                repeat_window: 0,
                repeat_penalty: 1.0,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                blocked_tokens: Vec::new(),
            };
            Some(sampler::sample(
                gpu,
                &scratch.logits,
                &scratch.sample_buf,
                &scratch.repeat_buf,
                config.vocab_size,
                &session.tokens,
                &cfg,
                &mut rng_state,
            ))
        } else {
            None
        };
        qwen35_save_active_session(m, gpu)?;
        let prefix_hash = {
            let saved = m.q35_registry.sessions.get(&session.id).ok_or_else(|| {
                format!("qwen35 session {} missing after prefill save", session.id)
            })?;
            compute_qwen35_prefix_hash(
                m.arch_id,
                m.q35_kv_mode.as_deref(),
                &session.state_kinds,
                &session.assistant_prefix,
                session.max_think_tokens,
                &saved.cursor.conversation_tokens,
            )
        };
        if let Some(saved) = m.q35_registry.sessions.get_mut(&session.id) {
            saved.prefix_hash = Some(prefix_hash.clone());
        }
        total_prefill_tokens += prefilled;
        results.push(Qwen35PrefillSessionResult {
            id: session.id.clone(),
            prefill_tokens: prefilled,
            logical_position,
            cached_prefix_tokens: session.cached_prefix_tokens,
            prefix_hash,
            debug_sample_token,
            boundary_checkpoints,
        });
    }

    Ok(Qwen35PrefillBatchResult {
        mode: "serial_prefill",
        plan,
        backend,
        total_prefill_tokens,
        sessions: results,
    })
}

/// One session of a batch prefill, made resident (allocated, forked from its
/// checkpoint, or found) and rendered into the tokens it still needs prefilled.
fn qwen35_prepare_batch_prefill_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    arena_backend: SequenceStateArenaBackend,
    session: &GenerateBatchPrefillSession,
) -> Result<Qwen35PreparedPrefillSession, String> {
    if !generate_state_kinds_include_required(
        &session.state_handle.state_kinds,
        SequenceStatePageKind::Kv,
    ) {
        return Err(format!(
            "generate_batch_prefill session {} missing attention_kv state kind",
            session.id
        ));
    }
    if !generate_state_kinds_include_required(
        &session.state_handle.state_kinds,
        SequenceStatePageKind::DeltaNet,
    ) {
        return Err(format!(
            "generate_batch_prefill session {} missing deltanet_recurrent state kind",
            session.id
        ));
    }

    // Size a session about to be created, or forked from a checkpoint, to what
    // this request can reach — prompt + max_tokens — instead of the model's full
    // context. Only a prompt starting at position zero renders independently of
    // the active slot, so only that case renders here; the tokens are reused
    // below. KVarN only, because only KVarN can grow a forked session later.
    let mut pre_rendered: Option<Vec<u32>> = None;
    if let (Some(max_tokens), Some(_)) = (session.max_tokens, session.prompt.as_ref()) {
        let starts_at_zero = session.state_handle.runtime_state_handle.is_some()
            || (session.state_handle.logical_position == 0
                && session.state_handle.cached_prefix_tokens == 0);
        let kvarn = m
            .q35_kv_mode
            .as_deref()
            .is_some_and(|k| k.starts_with("kvarn"));
        if starts_at_zero
            && kvarn
            && !sequence_state_arena_is_session_resident(arena_backend, m, &session.id)
        {
            let tokens = qwen35_materialize_batch_prefill_prompt(m, session)?;
            let group = hipfire_runtime::kv::KvCache::KVARN_GROUP;
            let cap = (tokens.len() + max_tokens).div_ceil(group) * group;
            m.q35_registry.kv_caps.insert(session.id.clone(), cap);
            pre_rendered = Some(tokens);
        }
    }

    if let Some(runtime_state_handle) = session.state_handle.runtime_state_handle.as_deref() {
        sequence_state_arena_fork_session_state(
            arena_backend,
            m,
            gpu,
            SequenceStateForkRequest {
                source_session_id: runtime_state_handle,
                dest_session_id: &session.id,
                requested_prefix_hash: session.state_handle.prefix_hash.as_ref(),
            },
        )
        .map_err(|e| {
            format!(
                "generate_batch_prefill session {} failed to attach checkpoint {}: {}",
                session.id, runtime_state_handle, e
            )
        })?;
    }

    let resident = sequence_state_arena_is_session_resident(arena_backend, m, &session.id);
    if !resident
        && (session.state_handle.logical_position > 0
            || session.state_handle.cached_prefix_tokens > 0)
    {
        return Err(format!(
            "generate_batch_prefill session {} references cached state at logical_position={} cached_prefix_tokens={} but no resident session exists",
            session.id,
            session.state_handle.logical_position,
            session.state_handle.cached_prefix_tokens
        ));
    }

    let created = sequence_state_arena_activate_session(arena_backend, m, gpu, &session.id)?;
    // Consumed by the allocation or fork above if one happened; a session that
    // was already resident allocated nothing, so drop the unused entry.
    m.q35_registry.kv_caps.remove(&session.id);
    let mut boundary_checkpoints = Vec::new();
    // Absolute prompt position this call's tokens start at.
    let mut start = 0usize;
    let tokens: Vec<u32> = if session.prompt.is_some() {
        let full_tokens = match pre_rendered.take() {
            Some(tokens) => tokens,
            None => qwen35_materialize_batch_prefill_prompt(m, session)?,
        };
        // The boundaries an attached session checkpoints past its prefix. Without
        // this only a cold request ever minted, so a conversation that attached at
        // step N had nothing to attach to at step N+1 and re-prefilled everything
        // since its first turn.
        //
        // Only the LAST boundary: an attached session is continuing a
        // conversation, and where it ends is the only place the next step
        // attaches. Checkpointing every boundary had 16 concurrent attaches mint
        // ~40 checkpoints, past the resident limit, evicting the shared prefix
        // they had all just attached to.
        //
        // Plus any boundary the server asked for (`checkpoint_at`): the deepest
        // one this session shares with a sibling in the batch, which the sibling
        // waits to attach.
        let attached_boundaries = |m: &LoadedModel, prefix_len: usize| {
            let past: Vec<_> = qwen35_semantic_boundary_checkpoints(m, session, &full_tokens)?
                .into_iter()
                .filter(|boundary| boundary.prefix_len > prefix_len)
                .collect();
            let last = past.iter().map(|b| b.prefix_len).max();
            Ok::<_, String>(
                past.into_iter()
                    .filter(|b| {
                        Some(b.prefix_len) == last || session.checkpoint_at.contains(&b.prefix_len)
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let cold_boundaries = |m: &LoadedModel| {
            Ok::<_, String>(cap_cold_boundaries(
                qwen35_semantic_boundary_checkpoints(m, session, &full_tokens)?,
                cold_mint_max(),
            ))
        };
        // Absolute boundary positions; rebased onto this call's tokens below.
        let boundaries = if session.state_handle.runtime_state_handle.is_some() {
            let prefix_len = session
                .state_handle
                .prefix_hash
                .as_ref()
                .map(|hash| hash.prefix_len)
                .unwrap_or(session.state_handle.cached_prefix_tokens);
            if prefix_len > full_tokens.len() {
                return Err(format!(
                    "generate_batch_prefill prompt session {} cached prefix length {} exceeds rendered token length {}",
                    session.id,
                    prefix_len,
                    full_tokens.len()
                ));
            }
            start = prefix_len;
            attached_boundaries(m, prefix_len)?
        } else if session.prefill_until.is_some()
            && !created
            && session.state_handle.logical_position > 0
        {
            // A later slice of a sliced prefill: the session holds the prompt up to
            // `logical_position`; continue it. The boundaries are chosen over the
            // whole prompt exactly as the first slice chose them (an attached
            // session reports its attach point as `cached_prefix_tokens`), so the
            // slices together mint what one unsliced prefill would have.
            start = session.state_handle.logical_position;
            let resident = sequence_state_arena_active_logical_position(arena_backend, m)?;
            if resident != start || start > full_tokens.len() {
                return Err(format!(
                    "generate_batch_prefill prompt session {} continues at logical_position={} but is resident at {} (prompt is {} tokens)",
                    session.id,
                    start,
                    resident,
                    full_tokens.len()
                ));
            }
            let cached = session.state_handle.cached_prefix_tokens;
            let all = if cached > 0 {
                attached_boundaries(m, cached)?
            } else {
                cold_boundaries(m)?
            };
            all.into_iter().filter(|b| b.prefix_len > start).collect()
        } else if session.state_handle.logical_position != 0
            || session.state_handle.cached_prefix_tokens != 0
        {
            return Err(format!(
                "generate_batch_prefill prompt session {} must start at logical_position=0 cached_prefix_tokens=0 in the first slice",
                session.id
            ));
        } else {
            sequence_state_arena_reset_active_session(arena_backend, m, gpu)?;
            cold_boundaries(m)?
        };
        let end = session.prefill_until.map_or(full_tokens.len(), |until| {
            until.clamp(start, full_tokens.len())
        });
        // Stored relative to the tokens prefilled here; the hash keeps the absolute
        // length a later request will look up by.
        boundary_checkpoints = boundaries
            .into_iter()
            .filter(|b| b.prefix_len <= end)
            .map(|mut b| {
                b.prefix_len -= start;
                b
            })
            .collect();
        full_tokens[start..end].to_vec()
    } else {
        let current_position = sequence_state_arena_active_logical_position(arena_backend, m)?;
        if created && session.state_handle.logical_position != 0 {
            return Err(format!(
                "generate_batch_prefill suffix session {} is new but logical_position={} (expected 0)",
                session.id, session.state_handle.logical_position
            ));
        }
        if !created && current_position != session.state_handle.logical_position {
            return Err(format!(
                "generate_batch_prefill session {} logical_position mismatch: request={} resident={}",
                session.id, session.state_handle.logical_position, current_position
            ));
        }
        session.suffix_tokens.clone().unwrap_or_default()
    };

    Ok(Qwen35PreparedPrefillSession {
        id: session.id.clone(),
        tokens,
        // Where `tokens` start: checkpoints land at this plus their offset. For a
        // later slice that is the slice start, not the attached prefix.
        cached_prefix_tokens: if start > 0 {
            start
        } else {
            session.state_handle.cached_prefix_tokens
        },
        replay_as_generated_suffix: session.suffix_tokens.is_some(),
        state_kinds: session.state_handle.state_kinds.clone(),
        assistant_prefix: session.assistant_prefix.clone(),
        max_think_tokens: session.max_think_tokens,
        boundary_checkpoints,
    })
}

/// Drive a multi-session `generate_batch_prefill` request serially: materialize
/// each session's prompt, prefill it, save its state, and emit per-session +
/// batch done events. The non-fused multi-session prefill entry point.
pub fn run_generate_batch_prefill_serial_qwen35(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchPrefillEnvelope,
    pflash_active: bool,
) -> Result<(), String> {
    if !is_qwen35_family_arch_id(m.arch_id) {
        return Err(format!(
            "generate_batch_prefill currently supports qwen35/qwen35-moe only (arch_id={})",
            m.arch_id
        ));
    }
    if m.pp > 1 {
        return Err(
            "generate_batch_prefill does not support pipeline-parallel models yet".to_string(),
        );
    }
    // Drafter, not `DflashState` — see `batch_executor::has_draft_model`. The n-gram path
    // carries a DflashState with no drafter, and refusing it here (while the probe admits
    // it) would turn a fallback into `fail_all` for the whole cycle.
    // Drafter-loaded models are admitted; the batched prefill does not speculate.
    if m.eviction.is_some() {
        return Err(
            "generate_batch_prefill does not support CASK/TriAttention eviction yet".to_string(),
        );
    }
    if pflash_active {
        return Err("generate_batch_prefill does not support PFlash compression yet".to_string());
    }
    // Hierarchical KV (HIPFIRE_KV_HIERARCHICAL=1) is supported here: the dispatcher
    // `qwen35_prefill_suffix_batch` forces the SerialReference backend for it, so
    // every session is prefilled per-token via `qwen35_prefill_active_session` (which
    // honours kv_cache_attention_dispatch + the idle_compact hook). No guard needed —
    // we route rather than refuse. (Fused batched-attention backends bypass the
    // per-token dispatch and cannot populate the hot ring; the override avoids them.)
    let arena_backend = loaded_model_state_arena_backend(m);

    let t0 = Instant::now();
    let mut prepared = Vec::with_capacity(envelope.sessions.len());
    for session in &envelope.sessions {
        // One session's problem -- a checkpoint it can no longer attach, history
        // that will not render, a cursor out of step -- is its own. Report it and
        // prefill the rest: failing the call failed every request in the batch.
        // Whatever this session left resident goes with the batch's release.
        match qwen35_prepare_batch_prefill_session(m, gpu, arena_backend, session) {
            Ok(session) => prepared.push(session),
            Err(message) => {
                let line = serde_json::json!({
                    "type": "generate_batch_prefill_session_error",
                    "id": envelope.id,
                    "batch_id": envelope.batch_id,
                    "session_id": session.id,
                    "attached": session.state_handle.runtime_state_handle,
                    "message": message,
                });
                let _ = writeln!(stdout, "{line}");
                let _ = stdout.flush();
            }
        }
    }
    if prepared.is_empty() {
        let done = serde_json::json!({
            "type": "generate_batch_prefill_done",
            "id": envelope.id,
            "batch_id": envelope.batch_id,
            "sessions": 0,
        });
        let _ = writeln!(stdout, "{done}");
        let _ = stdout.flush();
        return Ok(());
    }

    // Planned on the sessions that made it: a fused backend needs at least two,
    // and one that failed above leaves fewer than the envelope had.
    let plan = plan_generate_batch_prefill_qwen35(m.arch_id, prepared.len());
    let requested_backend = std::env::var("HIPFIRE_QWEN35_PREFILL_SESSION_BATCH").ok();
    let fused_dense_supported = validate_qwen35_fused_dense_prefill_model_capability(m);
    let fused_grouped_moe_supported =
        validate_qwen35_fused_grouped_moe_prefill_model_capability(m, prepared.len());
    let backend = select_qwen35_prefill_batch_backend(
        plan,
        requested_backend.as_deref(),
        fused_dense_supported,
        fused_grouped_moe_supported,
    )?;
    let started = serde_json::json!({
        "type": "generate_batch_prefill_started",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": prepared.len(),
        "mode": "serial_prefill",
        "plan": plan.as_str(),
        "backend": backend.as_str(),
    });
    let _ = writeln!(stdout, "{started}");
    let _ = stdout.flush();

    let result = qwen35_prefill_suffix_batch(m, gpu, &envelope.batch_id, &prepared, plan, backend)?;
    let mint_final_checkpoints = qwen35_final_checkpoints_enabled();
    for session in &result.sessions {
        let checkpoint_id = if mint_final_checkpoints {
            let hook = Qwen35PrefillCheckpointHook {
                batch_id: &envelope.batch_id,
                session_id: &session.id,
                source_state_handle: &session.id,
                logical_position: session.logical_position,
                kind: Qwen35PrefillCheckpointKind::Final,
                prefix_hash: &session.prefix_hash,
            };
            let checkpoint_id_for_error = qwen35_prefill_checkpoint_session_id(hook);
            Some(
                emit_qwen35_prefill_checkpoint(m, gpu, arena_backend, hook).map_err(|e| {
                    format!(
                        "generate_batch_prefill session {} failed to create checkpoint {}: {}",
                        session.id, checkpoint_id_for_error, e
                    )
                })?,
            )
        } else {
            None
        };
        let mut line = qwen35_generate_batch_prefill_session_done_json(
            envelope,
            session,
            checkpoint_id.as_deref(),
            &result,
        );
        // The decode loop is driven from the server, which otherwise has no way to
        // know where this session's KV ends and would decode past it.
        if let Some(cap) = crate::session::qwen35_session_kv_capacity(m, &session.id) {
            line["kv_capacity"] = serde_json::json!(cap);
        }
        let _ = writeln!(stdout, "{line}");
        let _ = stdout.flush();
    }

    // Bound the resident set. One-shot requests release their own session, so
    // this is normally a no-op; it catches the sessions nothing releases —
    // parked by cooperative preemption, or stranded by a prefill error.
    //
    // The sessions just prefilled are about to decode and are never candidates.
    // Counted in, any batch over the limit (8) lost its oldest sessions here and
    // the whole batch failed at its first decode step (`resident=0`).
    //
    // Nor are the checkpoints this call attached: a wide batch mints a boundary
    // checkpoint per session before the server can release the ones its prefix
    // index drops, and oldest-first then took the shared prefix every session
    // had just forked from — so the NEXT batch re-prefilled it from scratch.
    let in_use: Vec<&str> = envelope
        .sessions
        .iter()
        .flat_map(|s| {
            std::iter::once(s.id.as_str()).chain(s.state_handle.runtime_state_handle.as_deref())
        })
        .collect();
    match crate::session::qwen35_evict_sessions_over_limit(
        m,
        gpu,
        crate::session::resident_session_limit_value(),
        &in_use,
    ) {
        Ok(0) => {}
        Ok(n) => tracing::debug!("evicted {n} resident session(s) over the limit"),
        // Eviction is a safety net, never a reason to fail a served request.
        Err(e) => tracing::warn!("resident-session eviction failed: {e}"),
    }

    {
        // Pool accounting, per prefill. This is what located the DeltaNet FP16
        // strand: `free_buffers`/`free_bytes` climbing every request while
        // `total_new` sat frozen means buffers are being returned to a pool that
        // never allocated them — an unpooled alloc paired with a pooled free.
        // Debug level: useful the next time residency drifts, silent otherwise.
        // Which sizes a batch allocated, not just how much: with HIPFIRE_ALLOC_REPORT=1
        // this named per-session prefill scratch as the bulk of a batch's memory.
        if hip_bridge::alloc_stats::enabled() {
            tracing::debug!("{}", gpu.alloc_report(12));
        }
        let (p, mailbox) = gpu.pool_stats();
        tracing::debug!(
            "pool after batch prefill: new={} reused={} allocated={:.1}MB free_buffers={} \
             free={:.1}MB buckets={} mailbox={}",
            p.total_new,
            p.total_reused,
            p.total_allocated as f64 / 1e6,
            p.free_buffers,
            p.free_bytes as f64 / 1e6,
            p.buckets,
            mailbox,
        );
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let worker = loaded_model_worker_runtime_view(m);
    let done = qwen35_generate_batch_prefill_done_json(
        envelope,
        &result,
        elapsed_ms,
        sequence_state_arena_resident_session_count(arena_backend, m),
        model_worker_runtime_view_json(&worker),
    );
    let _ = writeln!(stdout, "{done}");
    let _ = stdout.flush();
    Ok(())
}

#[cfg(test)]
mod cold_mint_tests {
    use super::cap_cold_boundaries;

    #[test]
    fn a_cold_mint_keeps_the_shared_head_and_the_conversation_end() {
        let all: Vec<usize> = (0..45).collect();
        assert_eq!(cap_cold_boundaries(all.clone(), 4), vec![0, 1, 2, 44]);
        assert_eq!(cap_cold_boundaries(all.clone(), 1), vec![44]);
        assert_eq!(cap_cold_boundaries(all.clone(), 0).len(), 45, "0 = no cap");
        assert_eq!(cap_cold_boundaries(vec![7, 9], 4), vec![7, 9]);
    }
}
