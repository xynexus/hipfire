// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Continuous batching for a registered backend that owns its sessions
//! (`ServingBackend::session_backend` + `ServingBackend::batch_backend`).
//!
//! Every per-arch question is answered by the backend: session bookkeeping
//! (activate / park / fork / checkpoint / release) through the generic
//! `sequence_state_arena_*` wrappers, which ask its `SessionServingBackend`
//! first, and execution through its `BatchServingBackend`. What lives here is
//! the daemon protocol — prompt rendering, prefix hashes and boundary
//! checkpoints, greedy token selection, and the event stream — shared with the
//! qwen35 and lfm2 executors.
//!
//! Prefill is serial per session (each one already runs the arch's batched
//! single-sequence forward); decode advances every session in ONE forward.
//! Greedy and non-speculative: a backend with a speculative head serves lone
//! requests on the legacy path, and the server routes by concurrency
//! (`BatchExecutor::spec_batch_threshold`).

use std::time::Instant;

use hipfire_generate::{
    compute_qwen35_prefix_hash, generate_prefix_hash_json, prefix_hash_preflight_done_json,
    GenerateBatchDecodeEnvelope, GenerateBatchPrefillEnvelope, GenerateBatchPrefillSession,
    PrefixHashPreflightEnvelope, Qwen35DecodeTokenOutcome, Qwen35SemanticBoundaryCheckpoint,
};
use hipfire_state::{
    generate_state_kinds_include_required, model_worker_runtime_view_json,
    SequenceStateArenaBackend, SequenceStateCheckpointRequest, SequenceStateForkRequest,
    SequenceStatePageKind, SequenceStatePrefixHash,
};

use crate::model::LoadedModel;
use crate::qwen35_prefill::{
    cap_cold_boundaries, cold_mint_max, qwen35_materialize_batch_prefill_prompt,
    qwen35_prefix_hash_candidates, qwen35_semantic_boundary_checkpoints,
};
use crate::session::{
    loaded_model_state_arena_backend, loaded_model_worker_runtime_view,
    sequence_state_arena_activate_session, sequence_state_arena_active_logical_position,
    sequence_state_arena_checkpoint_session_state, sequence_state_arena_fork_session_state,
    sequence_state_arena_is_session_resident, sequence_state_arena_reset_active_session,
    sequence_state_arena_resident_session_count,
};

const MODE: &str = "backend_serial_prefill";
const BACKEND: &str = "backend_owned_batch";
/// Checkpoint session ids start with this, so eviction can budget them apart
/// from live request sessions.
pub const CHECKPOINT_PREFIX: &str = "backend-checkpoint:";

pub fn has_batch_backend(m: &LoadedModel) -> bool {
    m.registered_backend
        .as_ref()
        .is_some_and(|b| b.backend.batch_backend_ref().is_some())
}

fn batch_backend(
    m: &mut LoadedModel,
) -> Result<&mut dyn hipfire_runtime::arch::BatchServingBackend, String> {
    m.registered_backend
        .as_mut()
        .and_then(|b| b.backend.batch_backend())
        .ok_or_else(|| "the loaded backend has no batched execution".to_string())
}

fn batch_backend_ref(
    m: &LoadedModel,
) -> Result<&dyn hipfire_runtime::arch::BatchServingBackend, String> {
    m.registered_backend
        .as_ref()
        .and_then(|b| b.backend.batch_backend_ref())
        .ok_or_else(|| "the loaded backend has no batched execution".to_string())
}

pub fn probe(m: &LoadedModel) -> Result<(), String> {
    if m.pp != 1 {
        return Err(format!(
            "generate_batch_prefill requires pipeline_parallel=1, got pp={}",
            m.pp
        ));
    }
    if !has_batch_backend(m) {
        return Err("the loaded backend has no batched execution".to_string());
    }
    // An attached speculative head (MTP) is NOT a refusal: the batched path
    // never speculates, and the server sends lone requests to the speculative
    // legacy path by concurrency (`spec_batch_threshold`).
    Ok(())
}

pub fn emit_ready(stdout: &mut dyn std::io::Write, envelope: &GenerateBatchPrefillEnvelope) {
    let line = serde_json::json!({
        "type": "generate_batch_prefill_ready",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": envelope.session_count,
        "supported": true,
        "mode": MODE,
        "reason": "backend_owned_batch_available",
    });
    let _ = writeln!(stdout, "{line}");
    let _ = stdout.flush();
}

fn prefix_hash(
    m: &LoadedModel,
    session: &GenerateBatchPrefillSession,
    tokens: &[u32],
) -> SequenceStatePrefixHash {
    compute_qwen35_prefix_hash(
        m.arch_id,
        m.q35_kv_mode.as_deref(),
        &session.state_handle.state_kinds,
        &session.assistant_prefix,
        session.max_think_tokens,
        tokens,
    )
}

pub fn prefix_hash_preflight(
    m: &LoadedModel,
    stdout: &mut dyn std::io::Write,
    envelope: &PrefixHashPreflightEnvelope,
) -> Result<(), String> {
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

struct Prepared {
    id: String,
    tokens: Vec<u32>,
    cached_prefix_tokens: usize,
    /// Relative to `tokens`.
    boundaries: Vec<Qwen35SemanticBoundaryCheckpoint>,
}

struct PrefillResult {
    id: String,
    prefill_tokens: usize,
    logical_position: usize,
    cached_prefix_tokens: usize,
    prefix_hash: SequenceStatePrefixHash,
    allocation_epoch: u64,
    kv_capacity: usize,
    boundaries: Vec<Qwen35SemanticBoundaryCheckpoint>,
}

/// Attach / activate / reset one session and work out what it must prefill —
/// the arch-free half of `qwen35_prepare_batch_prefill_session`.
fn prepare(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    arena: SequenceStateArenaBackend,
    session: &GenerateBatchPrefillSession,
) -> Result<Prepared, String> {
    for (kind, label) in [
        (SequenceStatePageKind::Kv, "attention_kv"),
        (SequenceStatePageKind::DeltaNet, "deltanet_recurrent"),
    ] {
        if !generate_state_kinds_include_required(&session.state_handle.state_kinds, kind) {
            return Err(format!(
                "generate_batch_prefill session {} missing {label} state kind",
                session.id
            ));
        }
    }
    // Size a session about to be created (or forked into) to what this request
    // can reach, prompt + max_tokens, instead of the model's full context — as
    // qwen35 does. Only a prompt rendered from position zero is independent of
    // the active slot, so only then; the tokens are reused below.
    let mut pre_rendered = None;
    if let (Some(max_tokens), Some(_)) = (session.max_tokens, session.prompt.as_ref()) {
        let from_zero = session.state_handle.runtime_state_handle.is_some()
            || (session.state_handle.logical_position == 0
                && session.state_handle.cached_prefix_tokens == 0);
        if from_zero && !sequence_state_arena_is_session_resident(arena, m, &session.id) {
            let tokens = qwen35_materialize_batch_prefill_prompt(m, session)?;
            batch_backend(m)?.reserve_session_capacity(&session.id, tokens.len() + max_tokens);
            pre_rendered = Some(tokens);
        }
    }
    if let Some(handle) = session.state_handle.runtime_state_handle.as_deref() {
        sequence_state_arena_fork_session_state(
            arena,
            m,
            gpu,
            SequenceStateForkRequest {
                source_session_id: handle,
                dest_session_id: &session.id,
                requested_prefix_hash: session.state_handle.prefix_hash.as_ref(),
            },
        )
        .map_err(|e| {
            format!(
                "generate_batch_prefill session {} failed to attach checkpoint {handle}: {e}",
                session.id
            )
        })?;
    }
    let resident = sequence_state_arena_is_session_resident(arena, m, &session.id);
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
    let created = sequence_state_arena_activate_session(arena, m, gpu, &session.id)?;
    let mut boundaries = Vec::new();
    let tokens = if session.prompt.is_some() {
        let full = match pre_rendered.take() {
            Some(tokens) => tokens,
            None => qwen35_materialize_batch_prefill_prompt(m, session)?,
        };
        if session.state_handle.runtime_state_handle.is_some() {
            let prefix_len = session
                .state_handle
                .prefix_hash
                .as_ref()
                .map(|h| h.prefix_len)
                .unwrap_or(session.state_handle.cached_prefix_tokens);
            if prefix_len > full.len() {
                return Err(format!(
                    "generate_batch_prefill prompt session {} cached prefix length {prefix_len} exceeds rendered token length {}",
                    session.id,
                    full.len()
                ));
            }
            // As qwen35: past the attached prefix, only the conversation's last
            // boundary plus any the server asked for (`checkpoint_at`).
            let past: Vec<_> = qwen35_semantic_boundary_checkpoints(m, session, &full)?
                .into_iter()
                .filter(|b| b.prefix_len > prefix_len)
                .collect();
            let last = past.iter().map(|b| b.prefix_len).max();
            boundaries = past
                .into_iter()
                .filter(|b| {
                    Some(b.prefix_len) == last || session.checkpoint_at.contains(&b.prefix_len)
                })
                .map(|mut b| {
                    b.prefix_len -= prefix_len;
                    b
                })
                .collect();
            full[prefix_len..].to_vec()
        } else if session.state_handle.logical_position != 0
            || session.state_handle.cached_prefix_tokens != 0
        {
            return Err(format!(
                "generate_batch_prefill prompt session {} must start at logical_position=0 cached_prefix_tokens=0 in the first slice",
                session.id
            ));
        } else {
            sequence_state_arena_reset_active_session(arena, m, gpu)?;
            boundaries = cap_cold_boundaries(
                qwen35_semantic_boundary_checkpoints(m, session, &full)?,
                cold_mint_max(),
            );
            full
        }
    } else {
        let current = sequence_state_arena_active_logical_position(arena, m)?;
        if created && session.state_handle.logical_position != 0 {
            return Err(format!(
                "generate_batch_prefill suffix session {} is new but logical_position={} (expected 0)",
                session.id, session.state_handle.logical_position
            ));
        }
        if !created && current != session.state_handle.logical_position {
            return Err(format!(
                "generate_batch_prefill session {} logical_position mismatch: request={} resident={current}",
                session.id, session.state_handle.logical_position
            ));
        }
        session.suffix_tokens.clone().unwrap_or_default()
    };
    Ok(Prepared {
        id: session.id.clone(),
        tokens,
        cached_prefix_tokens: session.state_handle.cached_prefix_tokens,
        boundaries,
    })
}

/// Prefill the active session's `tokens`, forking a checkpoint at each
/// boundary on the way.
fn prefill_with_boundaries(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    arena: SequenceStateArenaBackend,
    batch_id: &str,
    p: &mut Prepared,
) -> Result<(), String> {
    let start = sequence_state_arena_active_logical_position(arena, m)?;
    let cap = batch_backend_ref(m)?
        .session_kv_capacity(&p.id)
        .ok_or_else(|| format!("generate_batch_prefill session {} is not resident", p.id))?;
    if start + p.tokens.len() > cap {
        return Err(format!(
            "generate_batch_prefill session {} exceeds its KV capacity: logical_position={start} + prefill={} > {cap}",
            p.id,
            p.tokens.len()
        ));
    }
    p.boundaries.sort_by_key(|b| b.prefix_len);
    let mut done = 0usize;
    for b in p.boundaries.iter_mut() {
        if b.prefix_len <= done || b.prefix_len > p.tokens.len() {
            continue;
        }
        batch_backend(m)?.prefill_active(gpu, &p.tokens[done..b.prefix_len])?;
        done = b.prefix_len;
        let position = sequence_state_arena_active_logical_position(arena, m)?;
        if position != start + done {
            return Err(format!(
                "generate_batch_prefill session {} boundary logical_position mismatch: expected={} resident={position}",
                p.id,
                start + done
            ));
        }
        let checkpoint_id = format!(
            "{CHECKPOINT_PREFIX}{batch_id}:{}:boundary:{}:{position}",
            p.id, b.boundary_index
        );
        sequence_state_arena_checkpoint_session_state(
            arena,
            m,
            gpu,
            SequenceStateCheckpointRequest {
                source_session_id: &p.id,
                dest_session_id: &checkpoint_id,
                expected_logical_position: position,
                requested_prefix_hash: None,
                checkpoint_prefix_hash: Some(&b.hash),
            },
        )
        .map_err(|e| {
            format!(
                "generate_batch_prefill session {} failed to create boundary checkpoint {checkpoint_id}: {e}",
                p.id
            )
        })?;
        sequence_state_arena_activate_session(arena, m, gpu, &p.id)?;
        b.checkpoint_id = Some(checkpoint_id);
    }
    if done < p.tokens.len() {
        batch_backend(m)?.prefill_active(gpu, &p.tokens[done..])?;
    }
    Ok(())
}

fn session_done_json(
    envelope: &GenerateBatchPrefillEnvelope,
    r: &PrefillResult,
) -> serde_json::Value {
    let mut line = serde_json::json!({
        "type": "generate_batch_prefill_session_done",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "session_id": r.id,
        "prefill_tokens": r.prefill_tokens,
        "logical_position": r.logical_position,
        "cached_prefix_tokens": r.cached_prefix_tokens,
        "kv_capacity": r.kv_capacity,
        "state_handle": {
            "id": r.id,
            "kind": "backend_owned_session",
            "runtime_state": "resident",
            "runtime_state_handle": r.id,
            "session_id": r.id,
            "checkpoint_runtime_state": "resident_only",
            "logical_position": r.logical_position,
            "cached_prefix_tokens": r.cached_prefix_tokens,
            "prefix_hash": generate_prefix_hash_json(&r.prefix_hash),
            "prefix_len": r.prefix_hash.prefix_len,
            "allocation_epoch": r.allocation_epoch,
        },
        "mode": MODE,
        "plan": "serial_exact",
        "backend": BACKEND,
    });
    let checkpoints: Vec<_> = r
        .boundaries
        .iter()
        .filter_map(|c| {
            c.checkpoint_id.as_ref().map(|id| {
                serde_json::json!({
                    "checkpoint_id": id,
                    "checkpoint_runtime_state": "attachable",
                    "runtime_state": "resident",
                    "runtime_state_handle": id,
                    "logical_position": c.hash.prefix_len,
                    "cached_prefix_tokens": c.hash.prefix_len,
                    "prefix_hash": generate_prefix_hash_json(&c.hash),
                    "prefix_len": c.hash.prefix_len,
                    "boundary": c.boundary,
                    "boundary_index": c.boundary_index,
                })
            })
        })
        .collect();
    if !checkpoints.is_empty() {
        line["state_handle"]["prefix_checkpoints"] = serde_json::json!(checkpoints);
    }
    line
}

fn session_error_json(
    envelope: &GenerateBatchPrefillEnvelope,
    session: &GenerateBatchPrefillSession,
    message: &str,
) -> serde_json::Value {
    serde_json::json!({
        "type": "generate_batch_prefill_session_error",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "session_id": session.id,
        "attached": session.state_handle.runtime_state_handle,
        "message": message,
    })
}

pub fn prefill(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchPrefillEnvelope,
    pflash_active: bool,
) -> Result<(), String> {
    probe(m)?;
    if pflash_active {
        return Err("generate_batch_prefill does not support PFlash compression yet".to_string());
    }
    let arena = loaded_model_state_arena_backend(m);
    let t0 = Instant::now();
    let started = serde_json::json!({
        "type": "generate_batch_prefill_started",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": envelope.session_count,
        "mode": MODE,
        "plan": "serial_exact",
        "backend": BACKEND,
    });
    let _ = writeln!(stdout, "{started}");
    let _ = stdout.flush();

    let mut results = Vec::with_capacity(envelope.sessions.len());
    for session in &envelope.sessions {
        // One session's failure is its own (as qwen35): report it, prefill the
        // rest. What it left resident goes with the batch's release.
        let r = (|| -> Result<PrefillResult, String> {
            let mut p = prepare(m, gpu, arena, session)?;
            prefill_with_boundaries(m, gpu, arena, &envelope.batch_id, &mut p)?;
            let logical_position = sequence_state_arena_active_logical_position(arena, m)?;
            let bb = batch_backend_ref(m)?;
            let tokens = bb
                .session_tokens(&p.id)
                .ok_or("prefilled session vanished")?
                .to_vec();
            let kv_capacity = bb.session_kv_capacity(&p.id).unwrap_or(0);
            let allocation_epoch = crate::session::sequence_state_arena_page_descriptors(arena, m)
                .iter()
                .find(|d| d.session_id == p.id)
                .map_or(0, |d| d.allocation_epoch);
            // Left in the slot: the next session's activation parks it, and a
            // session that then decodes alone keeps its warm MTP head.
            Ok(PrefillResult {
                prefix_hash: prefix_hash(m, session, &tokens),
                id: p.id,
                prefill_tokens: p.tokens.len(),
                logical_position,
                cached_prefix_tokens: session
                    .state_handle
                    .prefix_hash
                    .as_ref()
                    .map(|h| h.prefix_len)
                    .unwrap_or(p.cached_prefix_tokens),
                allocation_epoch,
                kv_capacity,
                boundaries: p.boundaries,
            })
        })();
        match r {
            Ok(r) => results.push(r),
            Err(message) => {
                let line = session_error_json(envelope, session, &message);
                let _ = writeln!(stdout, "{line}");
                let _ = stdout.flush();
            }
        }
    }

    for r in &results {
        let line = session_done_json(envelope, r);
        let _ = writeln!(stdout, "{line}");
        let _ = stdout.flush();
    }

    // Bound the resident set (the qwen35 safety net): never this batch's
    // sessions nor the checkpoints it attached.
    let in_use: Vec<&str> = envelope
        .sessions
        .iter()
        .flat_map(|s| {
            std::iter::once(s.id.as_str()).chain(s.state_handle.runtime_state_handle.as_deref())
        })
        .collect();
    match crate::session::registered_evict_sessions_over_limit(
        m,
        gpu,
        crate::session::resident_session_limit_value(),
        &in_use,
        CHECKPOINT_PREFIX,
    ) {
        Ok(0) => {}
        Ok(n) => tracing::debug!("evicted {n} resident session(s) over the limit"),
        Err(e) => tracing::warn!("resident-session eviction failed: {e}"),
    }

    let worker = loaded_model_worker_runtime_view(m);
    let done = serde_json::json!({
        "type": "generate_batch_prefill_done",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": results.len(),
        "prefill_tokens": results.iter().map(|s| s.prefill_tokens).sum::<usize>(),
        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        "mode": MODE,
        "plan": "serial_exact",
        "backend": BACKEND,
        "resident_sessions": sequence_state_arena_resident_session_count(arena, m),
        "model_worker": model_worker_runtime_view_json(&worker),
    });
    let _ = writeln!(stdout, "{done}");
    let _ = stdout.flush();
    Ok(())
}

pub fn decode_step(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    stdout: &mut dyn std::io::Write,
    envelope: &GenerateBatchDecodeEnvelope,
) -> Result<(), String> {
    probe(m)?;
    let arena = loaded_model_state_arena_backend(m);
    // No park first: `session_logits` serves the active session too, and a lone
    // session left in the slot keeps its pending speculation.
    let im_end_token = {
        let tokenizer = m
            .tokenizer
            .as_ref()
            .ok_or_else(|| "generate_batch_decode_step requires a tokenizer".to_string())?;
        match tokenizer.encode("<|im_end|>").as_slice() {
            [t] => Some(*t),
            _ => None,
        }
    };
    let eos = m
        .registered_backend
        .as_ref()
        .map(|b| b.backend.eos_token())
        .ok_or("no registered backend")?;
    let t0 = Instant::now();
    // Sampler scratch, only when a session samples. The penalty window is the
    // legacy path's 128 tokens; unset top_p / top_k take the legacy defaults.
    const WINDOW: usize = 128;
    let profile = m
        .registered_backend
        .as_ref()
        .map(|b| b.profile.sampler.clone());
    let default_top_p = profile.as_ref().and_then(|s| s.top_p).unwrap_or(0.8);
    let default_top_k = profile.as_ref().and_then(|s| s.top_k).unwrap_or(20);
    let resolved: Vec<Option<(f32, f32, usize)>> = envelope
        .sessions
        .iter()
        .map(|s| {
            s.sampling.map(|sp| {
                (
                    sp.temperature,
                    sp.top_p.unwrap_or(default_top_p),
                    sp.top_k.unwrap_or(default_top_k),
                )
            })
        })
        .collect();
    // The two-stage lm_head masks every row outside its shortlist, sized from
    // this; the legacy path sets it per request. Here the forward serves every
    // session, so it gets the most permissive (greedy when none samples).
    // ponytail: the first token's logits came from prefill, under the previous
    // policy.
    let lm = resolved.iter().flatten().fold(
        hipfire_runtime::llama::LmheadSampling {
            temperature: 0.0,
            top_k: 1,
            top_p: 0.0,
            needs_full_logits: false,
        },
        |mut a, &(t, p, k)| {
            a.temperature = a.temperature.max(t);
            a.top_p = a.top_p.max(p);
            a.top_k = if k == 0 || a.top_k == 0 {
                0
            } else {
                a.top_k.max(k)
            };
            a
        },
    );
    hipfire_runtime::llama::set_lmhead_sampling(lm);
    let scratch = if envelope.sessions.iter().any(|s| s.sampling.is_some()) {
        Some((
            gpu.alloc_owned(&[2], hipfire_rdna::DType::F32)
                .map_err(|e| format!("batch sample_buf: {e:?}"))?,
            gpu.alloc_owned(&[WINDOW], hipfire_rdna::DType::F32)
                .map_err(|e| format!("batch repeat_buf: {e:?}"))?,
        ))
    } else {
        None
    };
    // Each session commits one token per step. A lone session may commit more:
    // while its backend reports a step cost no forward (a speculative draft
    // was already verified), the next token is free too, so the step goes on
    // until a token needs a forward, a stop, or the budget.
    let lone = envelope.sessions.len() == 1;
    let mut committed: Vec<Vec<u32>> = vec![Vec::new(); envelope.sessions.len()];
    let mut texts: Vec<String> = vec![String::new(); envelope.sessions.len()];
    let mut finals: Vec<Option<Qwen35DecodeTokenOutcome>> = vec![None; envelope.sessions.len()];
    loop {
        let mut outcomes = Vec::with_capacity(envelope.sessions.len());
        {
            let bb = batch_backend_ref(m)?;
            let vocab = bb.batch_vocab_size();
            for (i, session) in envelope.sessions.iter().enumerate() {
                let sid = &session.session_id;
                let position = session.logical_position + committed[i].len();
                let cap = bb.session_kv_capacity(sid).unwrap_or(0);
                let history = bb.session_tokens(sid).ok_or_else(|| {
                    format!("decode session {sid} is not resident for batched decode")
                })?;
                if history.len() != position {
                    return Err(format!(
                        "decode session {sid} logical_position mismatch: expected={position} resident={}",
                        history.len()
                    ));
                }
                // A step writes one KV row at `position`.
                if position >= cap {
                    return Err(format!(
                        "decode session {sid} at logical_position={position} is past its KV capacity {cap}"
                    ));
                }
                let logits = bb
                    .session_logits(sid)
                    .ok_or_else(|| format!("decode session {sid} has no logits"))?;
                let sampled = match (&session.sampling, &scratch, resolved[i]) {
                    (
                        Some(sp),
                        Some((sample_buf, repeat_buf)),
                        Some((temperature, top_p, top_k)),
                    ) => {
                        let cfg = hipfire_runtime::sampler::SamplerConfig {
                            temperature,
                            top_p,
                            top_k,
                            repeat_penalty: sp.repeat_penalty,
                            repeat_window: WINDOW,
                            presence_penalty: sp.presence_penalty,
                            frequency_penalty: sp.frequency_penalty,
                            blocked_tokens: Vec::new(),
                        };
                        // Stateless: the caller's seed (else the session id) and position
                        // seed each draw, so nothing travels between steps.
                        // ponytail: penalties see the last 128 tokens including the
                        // prompt; the legacy path counts generated tokens only.
                        let mut rng = match sp.seed {
                            Some(seed) => rng_state(seed, position),
                            None => rng_state(sid, position),
                        };
                        Some(hipfire_runtime::sampler::sample(
                            gpu, logits, sample_buf, repeat_buf, vocab, history, &cfg, &mut rng,
                        ))
                    }
                    _ => None,
                };
                outcomes.push(crate::qwen35_decode::decode_token_outcome(
                    m,
                    gpu,
                    logits,
                    vocab,
                    eos,
                    session
                        .max_tokens_remaining
                        .saturating_sub(committed[i].len()),
                    im_end_token,
                    history,
                    session.max_think_tokens,
                    session.ignore_eos,
                    sampled,
                )?);
            }
        }
        let steps: Vec<(&str, u32)> = envelope
            .sessions
            .iter()
            .zip(&outcomes)
            .map(|(s, o)| (s.session_id.as_str(), o.token))
            .collect();
        batch_backend(m)?.decode_batch(gpu, &steps)?;
        for (i, o) in outcomes.into_iter().enumerate() {
            committed[i].push(o.token);
            texts[i].push_str(&o.text);
            finals[i] = Some(o);
        }
        let o = finals[0].as_ref().expect("one outcome per session");
        let room = batch_backend_ref(m)?
            .session_kv_capacity(&envelope.sessions[0].session_id)
            .is_some_and(|cap| envelope.sessions[0].logical_position + committed[0].len() < cap);
        // A lone session also runs on through steps that cost a forward, up to
        // LONE_RUN tokens a call: each return to the server costs ~5 ms, which
        // was 11% of greedy and 23% of sampled decode (fewer drafts accepted,
        // so more returns). A request arriving meanwhile waits for the call.
        // ponytail: fixed run length; end the run early on a waiter if 8
        // tokens (~100 ms) of join latency ever matters.
        const LONE_RUN: usize = 8;
        let more = batch_backend_ref(m)?.last_step_free() || committed[0].len() < LONE_RUN;
        if !(lone && !o.stop && room && more) {
            break;
        }
    }
    for (i, session) in envelope.sessions.iter().enumerate() {
        let o = finals[i].as_ref().expect("one outcome per session");
        let line = serde_json::json!({
            "type": "generate_batch_decode_step_session_done",
            "id": envelope.id,
            "batch_id": envelope.batch_id,
            "session_id": session.id,
            "runtime_state_handle": session.session_id,
            "token": committed[i][0],
            "tokens": committed[i],
            "text": texts[i],
            "stop": o.stop,
            "finish_reason": o.finish_reason(),
            "logical_position": session.logical_position + committed[i].len(),
        });
        let _ = writeln!(stdout, "{line}");
    }
    let worker = loaded_model_worker_runtime_view(m);
    let done = serde_json::json!({
        "type": "generate_batch_decode_step_done",
        "id": envelope.id,
        "batch_id": envelope.batch_id,
        "sessions": envelope.session_count,
        "backend": BACKEND,
        "chunk_count": 1,
        "chunk_size": envelope.sessions.len(),
        "cached_prefix_tokens": envelope.cached_prefix_tokens,
        "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
        "resident_sessions": sequence_state_arena_resident_session_count(arena, m),
        "model_worker": model_worker_runtime_view_json(&worker),
    });
    let _ = writeln!(stdout, "{done}");
    let _ = stdout.flush();
    Ok(())
}

/// A per-draw sampler seed from the session and position: never 0 (the
/// xorshift's dead state), different across requests and steps.
fn rng_state(session: impl std::hash::Hash, position: usize) -> u32 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (session, position).hash(&mut h);
    (h.finish() as u32) | 1
}
