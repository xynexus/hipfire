// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Per-request session-state and model-worker lifecycle for the daemon.
//!
//! Two tightly-interwoven concerns kept together because they call each other
//! and share the allocation-epoch state:
//!   - **Qwen3.5 session state** — `Qwen35RequestSessionState` plus the
//!     allocate/save/activate/fork/checkpoint/reset and prefix-hash-validation
//!     helpers that manage multi-turn KV/DeltaNet state per session id.
//!   - **Sequence-state arena + worker view** — the arch-agnostic
//!     `sequence_state_arena_*` dispatch, model-worker id/park/activate, and the
//!     resident-worker status JSON the daemon reports.
//!
//! Extracted verbatim from the former `main.rs` monolith (no behavior change);
//! items called from `main.rs` are `pub`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "arch-lfm2moe")]
use hipfire_arch_lfm2moe as lfm2moe;
use hipfire_arch_qwen35::qwen35;
use hipfire_arch_qwen35::qwen35::{DeltaNetState, LayerType};
use hipfire_mixer::{MixerKind, MixerProfile};
use hipfire_model::{
    is_qwen35_family_arch_id, is_qwen35_moe_arch_id, parse_model_worker_id, AcceleratorDeviceInfo,
    AcceleratorInventory, ModelWorkerId, ARCH_ID_LFM2_MOE, ARCH_ID_MINIMAX_M2, ARCH_ID_NEMOTRON_H,
};
use hipfire_runtime::arch::SessionServingBackend;
use hipfire_runtime::kv;
use hipfire_runtime::sequence_state::SequenceState;
use hipfire_state::{
    describe_sequence_state_descriptors, model_worker_runtime_view_json,
    parsed_handle_may_target_loaded_state, qwen35_sequence_state_handle, qwen35_state_handle_kind,
    select_lru_sequence_state_eviction_candidates, validate_checkpoint_logical_position,
    validate_checkpoint_prefix_hash, validate_checkpoint_source_resident, DescribedSequenceState,
    ModelWorkerRuntimeView, ParsedSequenceStateHandle, SequenceStateArenaBackend,
    SequenceStateArenaOperation, SequenceStateCheckpointRequest, SequenceStateEvictionCandidate,
    SequenceStateForkRequest, SequenceStateHandle, SequenceStatePageDescriptor,
    SequenceStatePageKind, SequenceStatePrefixHash,
};

use crate::events::write_error;
use crate::memory::{
    kv_cache_bytes, loaded_model_memory_view, minimax_state_bytes, tensor_bytes, tensor_vec_bytes,
};
use crate::model::{LoadedModel, ResidentSession};

/// Copy one logits row between a saved session and the active scratch: the
/// tensor's own size, not its buffer's. The pool hands back any free buffer at
/// least as large as asked, so two `[vocab]` rows can sit in buffers of different
/// sizes, and copying the scratch buffer's capacity read past a fresh snapshot's
/// end. A worker's first prefill after `hipfire start` panicked on it: a small
/// model's freed buffers had left an oversized block for the 27B's scratch logits.
pub(crate) fn copy_logits(
    gpu: &hipfire_rdna::Gpu,
    dst: &hipfire_rdna::GpuTensor,
    src: &hipfire_rdna::GpuTensor,
) -> hipfire_rdna::HipResult<()> {
    debug_assert_eq!((&dst.shape, dst.dtype), (&src.shape, src.dtype));
    gpu.memcpy_dtod_auto(&dst.buf, &src.buf, src.byte_size())
}

/// Synthetic session id used by the legacy single-session `generate` path (the
/// pre-multi-session code that didn't supply its own session id).
pub const QWEN35_LEGACY_SESSION_ID: &str = "__legacy_generate__";
#[cfg(feature = "arch-lfm2moe")]
pub const LFM2_LEGACY_SESSION_ID: &str = "__legacy_generate__";
/// Worker id assigned when a load message carries no explicit `worker_id`.
pub const DEFAULT_MODEL_WORKER_ID: &str = "__default__";
static QWEN35_STATE_ALLOCATION_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Generic per-arch session bookkeeping: resident sessions keyed by id, the
/// active session id, and the allocation epoch. The qwen35 and lfm2 rich serving
/// paths carry an identical-shaped registry over their own per-session state `S`
/// (`Qwen35RequestSessionState` / `Lfm2RequestSessionState`); unifying the three
/// common fields here is S0 of the `SessionServingBackend` hoist (the future trait
/// operates on one shape). Arch-specific extras (e.g. qwen35's
/// `q35_active_prefilled_generated_suffix_len`) intentionally stay separate.
pub struct SessionRegistry<S> {
    pub sessions: std::collections::HashMap<String, S>,
    pub active_session_id: Option<String>,
    pub allocation_epoch: u64,
    /// KV positions a session about to be allocated or forked should hold, keyed
    /// by session id and consumed when that happens. Absent = the model's full
    /// `physical_cap`. Set by the batch prefill once it knows prompt + max_tokens.
    pub kv_caps: std::collections::HashMap<String, usize>,
    /// Batched n-gram speculation (`qwen35_batch_spec`), per session id: the
    /// drafter (history = the session's committed tokens) and its acceptance.
    pub spec_sessions:
        std::collections::HashMap<String, crate::qwen35_batch_spec::BatchSpecSession>,
    /// Committed tokens not yet fed into the session's KV/DeltaNet state: a
    /// verify that rejected a draft restores the pre-step state and the accepted
    /// tokens ride the next step as rows instead of a second forward. The
    /// session's logical position is `seq_pos + compact_offset + pending`, and
    /// its `logits` are stale until they are fed — every decode path must feed
    /// them first (`qwen35_decode::flush_spec_pending`).
    pub spec_pending: std::collections::HashMap<String, Vec<u32>>,
}

// Manual `Default` (not derived) so it does not impose `S: Default` — the
// per-session state types are not `Default`-constructible.
impl<S> Default for SessionRegistry<S> {
    fn default() -> Self {
        Self {
            sessions: std::collections::HashMap::new(),
            active_session_id: None,
            allocation_epoch: 0,
            kv_caps: std::collections::HashMap::new(),
            spec_sessions: std::collections::HashMap::new(),
            spec_pending: std::collections::HashMap::new(),
        }
    }
}

/// The active session's generation cursor: absolute token position + the full
/// conversation token history (for repeat penalty). C1a groups the former
/// `LoadedModel::{seq_pos, conversation_tokens}` working-copy fields into one
/// value so it can be relocated into the per-session state in C1b. Unlike
/// accessor methods, `m.active.cursor.seq_pos` stays a **disjoint field borrow**, so it
/// does not conflict with the long-lived borrows of other `m` fields (tokenizer,
/// `sequence_state`) that the generation loop holds across cursor mutations.
#[derive(Clone, Debug, Default)]
pub struct SessionCursor {
    pub seq_pos: usize,
    pub conversation_tokens: Vec<u32>,
}

/// Monotonic epoch stamped onto each allocated session state, so a stale handle
/// referencing freed/reallocated state can be detected and rejected.
pub fn next_qwen35_state_allocation_epoch() -> u64 {
    QWEN35_STATE_ALLOCATION_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// Saved Qwen3.5 multi-turn state for one session id: the KV cache, DeltaNet
/// linear-attention state, last-position logits, and the bookkeeping (KV cursor,
/// conversation tokens, prefix hash, prefilled-suffix length) needed to swap a
/// session out of and back into the single resident model slot. `allocation_epoch`
/// stamps the generation so stale handles are rejected.
pub struct Qwen35RequestSessionState {
    /// This session's generation cursor (C1b: same `SessionCursor` type the
    /// active slot carries, so the swap moves one value and C1b's elimination of
    /// the working copy is a straight reuse of the resident session's cursor).
    pub cursor: SessionCursor,
    pub prefix_hash: Option<SequenceStatePrefixHash>,
    /// Unified per-sequence decode state (KV cache + DeltaNet recurrent state),
    /// keyed by the qwen35 hybrid MixerProfile. P2c: replaces the former separate
    /// `kv_cache: KvCache` + `dn_state: DeltaNetState` fields. Simple read sites
    /// use the `kv_cache()`/`dn_state()` accessors; disjoint-borrow hot-path
    /// sites access `sequence_state.kv` / `sequence_state.recurrent` directly.
    pub sequence_state: SequenceState,
    pub logits: hipfire_rdna::GpuTensor,
    pub prefilled_generated_suffix_len: usize,
    pub allocation_epoch: u64,
}

impl Qwen35RequestSessionState {
    /// Return this session's device memory to the pool.
    ///
    /// Dropping the session frees nothing: `KvCache`, `DeltaNetState` and
    /// `GpuTensor` have no `Drop` (a `Drop` cannot reach `&mut Gpu`), so the
    /// codebase frees explicitly through `free_gpu(self, gpu)` — the same idiom
    /// `layered_kv`, `dflash`, `cask` and `moe::grouped` use. Every buffer here
    /// is owned by this session alone: `fork_from` deep-clones via
    /// `clone_kv_cache`/`clone_dn_state`/`clone_gpu_tensor`, and
    /// `take_from_loaded` moves the active state out, so nothing aliases.
    ///
    /// The buffers go back to the pool's free lists, so the next session reuses
    /// them and resident memory plateaus; `gpu.drain_pool()` is what would hand
    /// them back to the driver.
    pub fn free_gpu(self, gpu: &mut hipfire_rdna::Gpu) {
        if let Some(kv) = self.sequence_state.kv {
            kv.free_gpu(gpu);
        }
        if let Some(recurrent) = self.sequence_state.recurrent {
            if let Ok(dn) = recurrent.into_any().downcast::<DeltaNetState>() {
                dn.free_gpu(gpu);
            }
        }
        let _ = gpu.free_tensor(self.logits);
    }

    /// The session's KV cache (a qwen35 session always has one). For single
    /// reads/mutations; sites needing KV **and** DeltaNet simultaneously must
    /// use the disjoint `sequence_state.kv` / `sequence_state.recurrent` fields
    /// directly (a method borrows all of `self`).
    pub fn kv_cache(&self) -> &kv::KvCache {
        self.sequence_state
            .kv()
            .expect("qwen35 session always has KV")
    }
    /// Mutable KV cache (single-access only — see [`Self::kv_cache`]).
    pub fn kv_cache_mut(&mut self) -> &mut kv::KvCache {
        self.sequence_state
            .kv_mut()
            .expect("qwen35 session always has KV")
    }
    /// The session's DeltaNet recurrent state (concrete downcast).
    pub fn dn_state(&self) -> &DeltaNetState {
        self.sequence_state
            .recurrent_as::<DeltaNetState>()
            .expect("qwen35 session recurrent state is DeltaNetState")
    }
    /// Mutable DeltaNet recurrent state (single-access only).
    pub fn dn_state_mut(&mut self) -> &mut DeltaNetState {
        self.sequence_state
            .recurrent_as_mut::<DeltaNetState>()
            .expect("qwen35 session recurrent state is DeltaNetState")
    }

    /// Deep-copy one GPU tensor (fresh device allocation + device-to-device
    /// copy) — used to snapshot session state without aliasing the live buffers.
    pub fn clone_gpu_tensor(
        gpu: &mut hipfire_rdna::Gpu,
        tensor: &hipfire_rdna::GpuTensor,
        label: &str,
    ) -> Result<hipfire_rdna::GpuTensor, String> {
        let buffer_size = tensor.buf.size();
        gpu.bind_thread()
            .map_err(|e| format!("clone qwen35 checkpoint {label} bind gpu: {e:?}"))?;
        // From the POOL, not hip.malloc: every request that attaches to a checkpoint
        // clones its state through here, and with ROCr's fragment allocator off a
        // direct buffer's release is a real hipFree (~10 ms, it synchronises the
        // device). Released sessions are freed mid-decode now, so 64-session decode
        // lost ~6% to those frees.
        let mut cloned = gpu
            .alloc_tensor(&[buffer_size], hipfire_rdna::DType::Raw)
            .map_err(|e| {
                // Include shape/dtype: a byte count alone cannot say whether an
                // oversized clone is a geometry bug (wrong head count, wrong
                // max_seq) or genuine pressure.
                format!(
                    "clone qwen35 checkpoint {label} alloc: {e:?} (shape={:?} dtype={:?} bytes={})",
                    tensor.shape, tensor.dtype, buffer_size
                )
            })?;
        gpu.hip
            .memcpy_dtod_at(&cloned.buf, 0, &tensor.buf, 0, buffer_size)
            .map_err(|e| format!("clone qwen35 checkpoint {label} copy: {e:?}"))?;
        cloned.shape = tensor.shape.clone();
        cloned.dtype = tensor.dtype;
        Ok(cloned)
    }

    /// [`clone_gpu_tensor`] over a slice of tensors (e.g. the per-layer KV
    /// vectors), returning a freshly-allocated `Vec`.
    pub fn clone_gpu_tensor_vec(
        gpu: &mut hipfire_rdna::Gpu,
        tensors: &[hipfire_rdna::GpuTensor],
        label: &str,
    ) -> Result<Vec<hipfire_rdna::GpuTensor>, String> {
        tensors
            .iter()
            .enumerate()
            .map(|(i, tensor)| Self::clone_gpu_tensor(gpu, tensor, &format!("{label}[{i}]")))
            .collect()
    }

    pub fn clone_kv_cache(
        gpu: &mut hipfire_rdna::Gpu,
        kv: &kv::KvCache,
    ) -> Result<kv::KvCache, String> {
        Ok(kv::KvCache {
            k_gpu: Self::clone_gpu_tensor_vec(gpu, &kv.k_gpu, "kv.k_gpu")?,
            v_gpu: Self::clone_gpu_tensor_vec(gpu, &kv.v_gpu, "kv.v_gpu")?,
            k_scales: Self::clone_gpu_tensor_vec(gpu, &kv.k_scales, "kv.k_scales")?,
            v_scales: Self::clone_gpu_tensor_vec(gpu, &kv.v_scales, "kv.v_scales")?,
            kv_dim: kv.kv_dim,
            max_seq: kv.max_seq,
            physical_cap: kv.physical_cap,
            n_kv_heads: kv.n_kv_heads,
            head_dim: kv.head_dim,
            quantized: kv.quantized,
            quant_q8: kv.quant_q8,
            quant_int8: kv.quant_int8,
            quant_hfq4: kv.quant_hfq4,
            quant_asym4: kv.quant_asym4,
            quant_asym3: kv.quant_asym3,
            quant_asym2: kv.quant_asym2,
            boundary_layers: kv.boundary_layers,
            givens_cos: kv
                .givens_cos
                .as_ref()
                .map(|tensor| Self::clone_gpu_tensor(gpu, tensor, "kv.givens_cos"))
                .transpose()?,
            givens_sin: kv
                .givens_sin
                .as_ref()
                .map(|tensor| Self::clone_gpu_tensor(gpu, tensor, "kv.givens_sin"))
                .transpose()?,
            quant_fwht: kv.quant_fwht,
            layer_is_boundary: kv.layer_is_boundary.clone(),
            compact_offset: kv.compact_offset,
            quant_kvarn: kv.quant_kvarn,
            kvarn_bits: kv.kvarn_bits,
            k_window: Self::clone_gpu_tensor_vec(gpu, &kv.k_window, "kv.k_window")?,
            // Read-side scratch is lazily re-allocated on first KVarN attention.
            kvarn_shadow: None,
            kvarn_tiles: None,
            hier: None,
            pages: None,
        })
    }

    pub fn clone_dn_state(
        gpu: &mut hipfire_rdna::Gpu,
        dn: &DeltaNetState,
    ) -> Result<DeltaNetState, String> {
        Ok(DeltaNetState {
            s_matrices: Self::clone_gpu_tensor_vec(gpu, &dn.s_matrices, "dn.s_matrices")?,
            s_scales: Self::clone_gpu_tensor_vec(gpu, &dn.s_scales, "dn.s_scales")?,
            conv_states: Self::clone_gpu_tensor_vec(gpu, &dn.conv_states, "dn.conv_states")?,
            s_ef_residual: Self::clone_gpu_tensor_vec(gpu, &dn.s_ef_residual, "dn.s_ef_residual")?,
            quant: dn.quant,
        })
    }

    /// A paged fork was just taken from this session: the pages behind what it
    /// has written are the fork's too, so it must not write below them again.
    pub fn mark_shared_through(&mut self) {
        if self.kv_cache().pages.is_some() {
            let floor = self.cursor.seq_pos;
            self.sequence_state.shared_floor = self.sequence_state.shared_floor.max(floor);
        }
    }

    /// Deep-copy an existing saved session into a new independent one (KV +
    /// DeltaNet + logits cloned), for branching a conversation without
    /// disturbing the source.
    pub fn fork_from(
        gpu: &mut hipfire_rdna::Gpu,
        source: &Qwen35RequestSessionState,
    ) -> Result<Self, String> {
        Self::fork_from_capped(gpu, source, None)
    }

    /// [`Self::fork_from`] mapping only `cap` positions (paged sources; at least
    /// what is sealed) instead of the source's whole capacity.
    pub fn fork_from_capped(
        gpu: &mut hipfire_rdna::Gpu,
        source: &Qwen35RequestSessionState,
        cap: Option<usize>,
    ) -> Result<Self, String> {
        let src_kv = source.kv_cache();
        // A paged source shares the pages behind what it has already written; the
        // rest is copied. Pooled caches are deep-copied as before.
        let kv = if src_kv.pages.is_some() {
            src_kv
                .fork_paged(
                    gpu,
                    source.cursor.seq_pos,
                    cap.unwrap_or(src_kv.physical_cap),
                )
                .map_err(|e| format!("fork paged KV: {e}"))?
        } else {
            Self::clone_kv_cache(gpu, src_kv)?
        };
        let dn = Self::clone_dn_state(gpu, source.dn_state())?;
        let mut sequence_state = SequenceState::new(
            source.sequence_state.profile.clone(),
            Some(kv),
            Some(Box::new(dn)),
        );
        // A paged fork shares what the source had written. The caller marks the
        // source too (`mark_shared_through`).
        if src_kv.pages.is_some() {
            sequence_state.shared_floor = source.cursor.seq_pos;
        }
        Ok(Self {
            cursor: source.cursor.clone(),
            prefix_hash: source.prefix_hash.clone(),
            sequence_state,
            logits: Self::clone_gpu_tensor(gpu, &source.logits, "logits")?,
            prefilled_generated_suffix_len: source.prefilled_generated_suffix_len,
            allocation_epoch: next_qwen35_state_allocation_epoch(),
        })
    }

    /// Re-home this session's KVarN cache into one holding `physical_cap`
    /// positions ([`kv::KvCache::grow_kvarn`]); a no-op if it already does.
    pub fn grow_kv_cache(
        &mut self,
        gpu: &mut hipfire_rdna::Gpu,
        physical_cap: usize,
        is_kv_layer: &[bool],
    ) -> Result<(), String> {
        let old = self
            .sequence_state
            .kv
            .as_ref()
            .ok_or_else(|| "qwen35 session has no KV cache".to_string())?;
        if physical_cap <= old.physical_cap {
            return Ok(());
        }
        if old.pages.is_some() {
            return self
                .sequence_state
                .kv
                .as_mut()
                .expect("checked above")
                .grow_paged(gpu, physical_cap)
                .map_err(|e| format!("grow paged session KV to {physical_cap}: {e}"));
        }
        // Sessions are only sized below full for KVarN (see the batch prefill),
        // so no other mode can reach here needing to grow.
        if !old.quant_kvarn {
            return Err("growing a session's KV is implemented for KVarN only".to_string());
        }
        let grown = old
            .grow_kvarn(gpu, physical_cap, is_kv_layer)
            .map_err(|e| format!("grow session KV to {physical_cap}: {e}"))?;
        if let Some(old) = self.sequence_state.kv.replace(grown) {
            old.free_gpu(gpu);
        }
        Ok(())
    }

    /// Move the active model's live KV/DeltaNet/logits state out into an owned
    /// session snapshot (the "park" half of a session swap), leaving the slot
    /// ready to receive another session.
    pub fn take_from_loaded(
        m: &mut LoadedModel,
        gpu: &mut hipfire_rdna::Gpu,
    ) -> Result<Self, String> {
        if m.active.sequence_state.is_none() {
            return Err("qwen35 session missing decode state".to_string());
        }
        let scratch = m
            .q35_scratch
            .as_ref()
            .ok_or_else(|| "qwen35 session missing scratch/logits".to_string())?;
        let logits = gpu
            .alloc_tensor(&scratch.logits.shape, scratch.logits.dtype)
            .map_err(|e| format!("alloc qwen35 session logits snapshot: {e:?}"))?;
        // On success `logits` is moved into `Self` and freed via the eviction
        // path; free it here on the memcpy-error branch (the only path between the
        // alloc and the move) so a failed snapshot copy doesn't strand it.
        if let Err(e) = copy_logits(gpu, &logits, &scratch.logits) {
            let _ = gpu.free_tensor(logits);
            return Err(format!("save qwen35 session logits snapshot: {e:?}"));
        }
        Ok(Self {
            // Move the whole active cursor into the parked snapshot (the slot's
            // `m.active.cursor` is overwritten by the next restore).
            cursor: std::mem::take(&mut m.active.cursor),
            prefix_hash: None,
            sequence_state: m
                .active
                .sequence_state
                .take()
                .expect("checked is_none above"),
            logits,
            prefilled_generated_suffix_len: m.active.q35_active_prefilled_generated_suffix_len,
            allocation_epoch: next_qwen35_state_allocation_epoch(),
        })
    }

    /// Install this saved session back into the active model slot (the
    /// "activate" half of a session swap), restoring its KV/DeltaNet/logits and
    /// the KV cursor so generation resumes mid-conversation.
    pub fn restore_into_loaded(
        self,
        m: &mut LoadedModel,
        gpu: &mut hipfire_rdna::Gpu,
    ) -> Result<(), String> {
        let allocation_epoch = self.allocation_epoch;
        if let Some(scratch) = m.q35_scratch.as_ref() {
            copy_logits(gpu, &scratch.logits, &self.logits)
                .map_err(|e| format!("restore qwen35 session logits snapshot: {e:?}"))?;
        }
        // Free the snapshot. `GpuTensor` has no `Drop`, so letting `self.logits`
        // fall out of scope orphaned the allocation — ~970 KiB per call at a
        // 248320 vocab. Harmless-ish when this ran once per session swap; not
        // harmless now that the march loop parks a stream every token.
        let _ = gpu.free_tensor(self.logits);
        // Install the saved session as the active resident slot in one move (C2b)
        // — replaces the former field-by-field spread of cursor / sequence_state /
        // suffix-len into `m.active`.
        m.active = ResidentSession {
            cursor: self.cursor,
            sequence_state: Some(self.sequence_state),
            q35_active_prefilled_generated_suffix_len: self.prefilled_generated_suffix_len,
            #[cfg(feature = "arch-lfm2moe")]
            lfm2moe_state: None,
        };
        // Prefix hash metadata is kept with saved Qwen35 request sessions; the
        // loaded singleton path computes it when checkpointable prefill sessions
        // are saved back into the session map.
        m.q35_registry.allocation_epoch = allocation_epoch;
        Ok(())
    }

    pub fn reset(&mut self, gpu: &mut hipfire_rdna::Gpu) {
        self.cursor.seq_pos = 0;
        self.cursor.conversation_tokens.clear();
        self.prefix_hash = None;
        self.prefilled_generated_suffix_len = 0;
        for s in &self.dn_state().s_matrices {
            let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
        }
        for s in &self.dn_state().s_scales {
            let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
        }
        for s in &self.dn_state().conv_states {
            let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
        }
        self.kv_cache_mut().compact_offset = 0;
    }
}

#[cfg(feature = "arch-lfm2moe")]
pub struct Lfm2RequestSessionState {
    /// This session's generation cursor (C1b — see `Qwen35RequestSessionState`).
    pub cursor: SessionCursor,
    pub prefix_hash: Option<SequenceStatePrefixHash>,
    pub state: lfm2moe::lfm2moe::Lfm2MoeState,
    pub dflash_target_hidden_host: Option<Vec<f32>>,
    pub allocation_epoch: u64,
}

#[cfg(feature = "arch-lfm2moe")]
impl Lfm2RequestSessionState {
    pub fn new(
        gpu: &mut hipfire_rdna::Gpu,
        config: &lfm2moe::config::Lfm2MoeConfig,
        max_seq: usize,
        physical_cap: usize,
    ) -> Result<Self, String> {
        let state = lfm2moe::lfm2moe::Lfm2MoeState::new_with_physical_cap(
            gpu,
            config,
            max_seq,
            physical_cap,
        )
        .map_err(|e| format!("lfm2 session state allocation failed: {e}"))?;
        Ok(Self {
            cursor: SessionCursor::default(),
            prefix_hash: None,
            state,
            dflash_target_hidden_host: None,
            allocation_epoch: next_qwen35_state_allocation_epoch(),
        })
    }

    pub fn take_from_loaded(m: &mut LoadedModel) -> Result<Self, String> {
        let state = m
            .active
            .lfm2moe_state
            .take()
            .ok_or_else(|| "lfm2 active session missing state".to_string())?;
        Ok(Self {
            cursor: SessionCursor {
                seq_pos: state.n_tokens,
                conversation_tokens: std::mem::take(&mut m.active.cursor.conversation_tokens),
            },
            prefix_hash: None,
            state,
            dflash_target_hidden_host: m
                .lfm2_dflash
                .as_mut()
                .map(|df| std::mem::take(&mut df.target_hidden_host)),
            allocation_epoch: m.lfm2_registry.allocation_epoch,
        })
    }

    pub fn restore_into_loaded(self, m: &mut LoadedModel) {
        // Install the saved lfm2 session as the active resident slot in one move
        // (C2b) — replaces the former cursor/state field spread into `m.active`.
        m.active = ResidentSession {
            cursor: self.cursor,
            sequence_state: None,
            q35_active_prefilled_generated_suffix_len: 0,
            lfm2moe_state: Some(self.state),
        };
        if let Some(df) = m.lfm2_dflash.as_mut() {
            df.target_hidden_host = self.dflash_target_hidden_host.unwrap_or_default();
        }
        m.lfm2_registry.allocation_epoch = self.allocation_epoch;
    }

    pub fn reset(&mut self, gpu: &mut hipfire_rdna::Gpu) -> Result<(), String> {
        self.state.reset(gpu)?;
        self.cursor.seq_pos = 0;
        self.cursor.conversation_tokens.clear();
        self.prefix_hash = None;
        if let Some(hidden) = self.dflash_target_hidden_host.as_mut() {
            hidden.clear();
        }
        Ok(())
    }

    fn clone_device_buffer(
        gpu: &mut hipfire_rdna::Gpu,
        buf: &hip_bridge::DeviceBuffer,
        label: &str,
    ) -> Result<hip_bridge::DeviceBuffer, String> {
        let buffer_size = buf.size();
        gpu.bind_thread()
            .map_err(|e| format!("clone lfm2 checkpoint {label} bind gpu: {e:?}"))?;
        let dst = gpu
            .hip
            .malloc(buffer_size)
            .map_err(|e| format!("clone lfm2 checkpoint {label} alloc: {e:?}"))?;
        gpu.hip
            .memcpy_dtod_at(&dst, 0, buf, 0, buffer_size)
            .map_err(|e| format!("clone lfm2 checkpoint {label} copy: {e:?}"))?;
        Ok(dst)
    }

    fn clone_state(
        gpu: &mut hipfire_rdna::Gpu,
        state: &lfm2moe::lfm2moe::Lfm2MoeState,
    ) -> Result<lfm2moe::lfm2moe::Lfm2MoeState, String> {
        Ok(lfm2moe::lfm2moe::Lfm2MoeState {
            kv: Qwen35RequestSessionState::clone_kv_cache(gpu, &state.kv)?,
            conv_states: Qwen35RequestSessionState::clone_gpu_tensor_vec(
                gpu,
                &state.conv_states,
                "lfm2.conv_states",
            )?,
            pos_buf: Self::clone_device_buffer(gpu, &state.pos_buf, "lfm2.pos_buf")?,
            graph_warmed_up: false,
            max_seq: state.max_seq,
            n_tokens: state.n_tokens,
            h: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.h, "lfm2.h")?,
            tmp: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.tmp, "lfm2.tmp")?,
            fa_q: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.fa_q, "lfm2.fa_q")?,
            fa_k: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.fa_k, "lfm2.fa_k")?,
            fa_v: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.fa_v, "lfm2.fa_v")?,
            fa_attn_out: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.fa_attn_out,
                "lfm2.fa_attn_out",
            )?,
            conv_bcx: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.conv_bcx,
                "lfm2.conv_bcx",
            )?,
            conv_y: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.conv_y, "lfm2.conv_y")?,
            ffn_tmp: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.ffn_tmp,
                "lfm2.ffn_tmp",
            )?,
            ffn_x_rot: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.ffn_x_rot,
                "lfm2.ffn_x_rot",
            )?,
            dense_gate: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.dense_gate,
                "lfm2.dense_gate",
            )?,
            dense_up: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.dense_up,
                "lfm2.dense_up",
            )?,
            dense_act: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.dense_act,
                "lfm2.dense_act",
            )?,
            router_logits: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.router_logits,
                "lfm2.router_logits",
            )?,
            topk_indices: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.topk_indices,
                "lfm2.topk_indices",
            )?,
            topk_weights: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.topk_weights,
                "lfm2.topk_weights",
            )?,
            gate_batch: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.gate_batch,
                "lfm2.gate_batch",
            )?,
            up_batch: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.up_batch,
                "lfm2.up_batch",
            )?,
            rot_batch: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.rot_batch,
                "lfm2.rot_batch",
            )?,
            down_expanded: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.down_expanded,
                "lfm2.down_expanded",
            )?,
            final_norm_buf: Qwen35RequestSessionState::clone_gpu_tensor(
                gpu,
                &state.final_norm_buf,
                "lfm2.final_norm_buf",
            )?,
            logits: Qwen35RequestSessionState::clone_gpu_tensor(gpu, &state.logits, "lfm2.logits")?,
        })
    }

    pub fn fork_from(
        gpu: &mut hipfire_rdna::Gpu,
        source: &Lfm2RequestSessionState,
    ) -> Result<Self, String> {
        Ok(Self {
            cursor: source.cursor.clone(),
            prefix_hash: source.prefix_hash.clone(),
            state: Self::clone_state(gpu, &source.state)?,
            dflash_target_hidden_host: source.dflash_target_hidden_host.clone(),
            allocation_epoch: next_qwen35_state_allocation_epoch(),
        })
    }
}

/// Build the model's active `SequenceState` from raw KV + DeltaNet parts (e.g.
/// tearing down a transient spec-decode `ModelSlot` back into the model). The
/// hybrid profile is derived from the loaded qwen35 config.
pub(crate) fn put_qwen35_state_into_model(m: &mut LoadedModel, kv: kv::KvCache, dn: DeltaNetState) {
    let profile = m
        .q35_config
        .as_ref()
        .map(|c| qwen35_mixer_profile(&c.layer_types))
        .expect("qwen35 config present when installing active state");
    m.active.sequence_state = Some(SequenceState::new(profile, Some(kv), Some(Box::new(dn))));
}

/// Take the model's active state out as raw KV + DeltaNet parts (e.g. to build a
/// transient spec-decode `ModelSlot`). Leaves `m.active.sequence_state == None`.
pub(crate) fn take_qwen35_state_from_model(
    seq: &mut Option<SequenceState>,
) -> (kv::KvCache, DeltaNetState) {
    let (kv, recurrent) = seq
        .take()
        .expect("qwen35 active state present")
        .into_parts();
    let kv = kv.expect("qwen35 active state has KV");
    let dn = *recurrent
        .expect("qwen35 active state has DeltaNet")
        .into_any()
        .downcast::<DeltaNetState>()
        .expect("qwen35 active recurrent state is DeltaNetState");
    (kv, dn)
}

pub fn qwen35_session_resident(m: &LoadedModel, session_id: &str) -> bool {
    m.q35_registry.active_session_id.as_deref() == Some(session_id)
        || m.q35_registry.sessions.contains_key(session_id)
}

pub fn qwen35_request_session_count(m: &LoadedModel) -> usize {
    let saved = m
        .q35_registry
        .sessions
        .keys()
        .filter(|id| id.as_str() != QWEN35_LEGACY_SESSION_ID)
        .count();
    let active = usize::from(
        m.q35_registry
            .active_session_id
            .as_deref()
            .is_some_and(|id| id != QWEN35_LEGACY_SESSION_ID),
    );
    saved + active
}

pub fn qwen35_state_page_descriptors(m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    let mut descriptors = Vec::new();
    let placement = format!("hip:arch{}:device0", m.arch_id);
    let mut push_session = |session_id: &str, session: &Qwen35RequestSessionState, role: &str| {
        if session_id == QWEN35_LEGACY_SESSION_ID {
            return;
        }
        let logical_position = session.cursor.seq_pos + session.kv_cache().compact_offset;
        let handle = qwen35_sequence_state_handle(session_id, session.allocation_epoch);
        let owns_pages = session.allocation_epoch != 0;
        let kv_bytes = session
            .kv_cache()
            .k_gpu
            .iter()
            .chain(session.kv_cache().v_gpu.iter())
            .chain(session.kv_cache().k_scales.iter())
            .chain(session.kv_cache().v_scales.iter())
            .map(|tensor| tensor.buf.size())
            .sum::<usize>();
        descriptors.push(SequenceStatePageDescriptor {
            session_id: session_id.to_string(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::Kv,
            label: "qwen35.kv_cache".to_string(),
            logical_position,
            resident_bytes: kv_bytes,
            allocation_epoch: session.allocation_epoch,
            owns_pages,
            shape: vec![
                session.kv_cache().k_gpu.len(),
                session.kv_cache().physical_cap,
                session.kv_cache().n_kv_heads,
                session.kv_cache().head_dim,
            ],
            placement: placement.clone(),
            role: role.to_string(),
        });
        let dn_bytes = session
            .dn_state()
            .s_matrices
            .iter()
            .chain(session.dn_state().s_scales.iter())
            .chain(session.dn_state().conv_states.iter())
            .map(|tensor| tensor.buf.size())
            .sum::<usize>();
        descriptors.push(SequenceStatePageDescriptor {
            session_id: session_id.to_string(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::DeltaNet,
            label: "qwen35.deltanet_state".to_string(),
            logical_position,
            resident_bytes: dn_bytes,
            allocation_epoch: session.allocation_epoch,
            owns_pages,
            shape: vec![
                session.dn_state().s_matrices.len(),
                session.dn_state().s_scales.len(),
                session.dn_state().conv_states.len(),
            ],
            placement: placement.clone(),
            role: role.to_string(),
        });
        descriptors.push(SequenceStatePageDescriptor {
            session_id: session_id.to_string(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::Logits,
            label: "qwen35.logits_snapshot".to_string(),
            logical_position,
            resident_bytes: session.logits.buf.size(),
            allocation_epoch: session.allocation_epoch,
            owns_pages,
            shape: session.logits.shape.clone(),
            placement: placement.clone(),
            role: role.to_string(),
        });
        descriptors.push(SequenceStatePageDescriptor {
            session_id: session_id.to_string(),
            handle,
            kind: SequenceStatePageKind::BackendPrivate,
            label: "qwen35.prefix_metadata".to_string(),
            logical_position,
            resident_bytes: session
                .prefix_hash
                .as_ref()
                .map(|hash| hash.value.len() + hash.algorithm.len() + std::mem::size_of::<usize>())
                .unwrap_or(0),
            allocation_epoch: session.allocation_epoch,
            owns_pages,
            shape: vec![usize::from(session.prefix_hash.is_some())],
            placement: "host".to_string(),
            role: role.to_string(),
        });
    };
    for (session_id, session) in &m.q35_registry.sessions {
        push_session(session_id, session, "resident");
    }
    if let Some(active_id) = m.q35_registry.active_session_id.as_deref() {
        if active_id != QWEN35_LEGACY_SESSION_ID {
            let compact_offset = m.kv_cache().map(|kv| kv.compact_offset).unwrap_or(0);
            let logical_position = m.active.cursor.seq_pos + compact_offset;
            let allocation_epoch = m.q35_registry.allocation_epoch;
            let owns_pages = allocation_epoch != 0;
            let handle = qwen35_sequence_state_handle(active_id, allocation_epoch);
            descriptors.push(SequenceStatePageDescriptor {
                session_id: active_id.to_string(),
                handle: handle.clone(),
                kind: SequenceStatePageKind::Kv,
                label: "qwen35.kv_cache.active".to_string(),
                logical_position,
                resident_bytes: m
                    .kv_cache()
                    .map(|kv| {
                        kv.k_gpu
                            .iter()
                            .chain(kv.v_gpu.iter())
                            .chain(kv.k_scales.iter())
                            .chain(kv.v_scales.iter())
                            .map(|tensor| tensor.buf.size())
                            .sum::<usize>()
                    })
                    .unwrap_or(0),
                shape: m
                    .kv_cache()
                    .map(|kv| vec![kv.k_gpu.len(), kv.physical_cap, kv.n_kv_heads, kv.head_dim])
                    .unwrap_or_default(),
                allocation_epoch,
                owns_pages,
                placement: placement.clone(),
                role: "active".to_string(),
            });
            descriptors.push(SequenceStatePageDescriptor {
                session_id: active_id.to_string(),
                handle: handle.clone(),
                kind: SequenceStatePageKind::DeltaNet,
                label: "qwen35.deltanet_state.active".to_string(),
                logical_position,
                resident_bytes: m
                    .dn_state()
                    .map(|dn| {
                        dn.s_matrices
                            .iter()
                            .chain(dn.s_scales.iter())
                            .chain(dn.conv_states.iter())
                            .map(|tensor| tensor.buf.size())
                            .sum::<usize>()
                    })
                    .unwrap_or(0),
                shape: m
                    .dn_state()
                    .map(|dn| vec![dn.s_matrices.len(), dn.s_scales.len(), dn.conv_states.len()])
                    .unwrap_or_default(),
                allocation_epoch,
                owns_pages,
                placement: placement.clone(),
                role: "active".to_string(),
            });
            descriptors.push(SequenceStatePageDescriptor {
                session_id: active_id.to_string(),
                handle: handle.clone(),
                kind: SequenceStatePageKind::Logits,
                label: "qwen35.logits_snapshot.active".to_string(),
                logical_position,
                resident_bytes: m
                    .q35_scratch
                    .as_ref()
                    .map(|scratch| scratch.logits.buf.size())
                    .unwrap_or(0),
                shape: m
                    .q35_scratch
                    .as_ref()
                    .map(|scratch| scratch.logits.shape.clone())
                    .unwrap_or_default(),
                allocation_epoch,
                owns_pages,
                placement,
                role: "active".to_string(),
            });
            descriptors.push(SequenceStatePageDescriptor {
                session_id: active_id.to_string(),
                handle,
                kind: SequenceStatePageKind::BackendPrivate,
                label: "qwen35.prefix_metadata.active".to_string(),
                logical_position,
                resident_bytes: 0,
                allocation_epoch,
                owns_pages,
                shape: Vec::new(),
                placement: "host".to_string(),
                role: "active".to_string(),
            });
        }
    }
    descriptors
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_session_resident(m: &LoadedModel, session_id: &str) -> bool {
    m.lfm2_registry.active_session_id.as_deref() == Some(session_id)
        || m.lfm2_registry.sessions.contains_key(session_id)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_request_session_count(m: &LoadedModel) -> usize {
    let saved = m
        .lfm2_registry
        .sessions
        .keys()
        .filter(|id| id.as_str() != LFM2_LEGACY_SESSION_ID)
        .count();
    let active = usize::from(
        m.lfm2_registry
            .active_session_id
            .as_deref()
            .is_some_and(|id| id != LFM2_LEGACY_SESSION_ID),
    );
    saved + active
}

#[cfg(feature = "arch-lfm2moe")]
fn lfm2_push_state_descriptors(
    m: &LoadedModel,
    descriptors: &mut Vec<SequenceStatePageDescriptor>,
    session_id: &str,
    state: &lfm2moe::lfm2moe::Lfm2MoeState,
    logical_position: usize,
    allocation_epoch: u64,
    role: &str,
) {
    if session_id == LFM2_LEGACY_SESSION_ID {
        return;
    }
    let placement = format!("hip:arch{}:device0", m.arch_id);
    let handle = SequenceStateHandle {
        id: session_id.to_string(),
        kind: "lfm2_session".to_string(),
        generation: allocation_epoch,
    };
    descriptors.push(SequenceStatePageDescriptor {
        session_id: session_id.to_string(),
        handle: handle.clone(),
        kind: SequenceStatePageKind::Kv,
        label: "lfm2.kv_cache".to_string(),
        logical_position,
        resident_bytes: kv_cache_bytes(&state.kv),
        allocation_epoch,
        owns_pages: true,
        shape: vec![
            state.kv.k_gpu.len(),
            state.kv.physical_cap,
            state.kv.n_kv_heads,
            state.kv.head_dim,
        ],
        placement: placement.clone(),
        role: role.to_string(),
    });
    let conv_shape = m
        .lfm2moe_config
        .as_ref()
        .map(|cfg| {
            vec![
                state.conv_states.len(),
                cfg.hidden_size,
                cfg.conv_kernel_size - 1,
            ]
        })
        .unwrap_or_else(|| vec![state.conv_states.len()]);
    descriptors.push(SequenceStatePageDescriptor {
        session_id: session_id.to_string(),
        handle: handle.clone(),
        kind: SequenceStatePageKind::BackendPrivate,
        label: "lfm2.short_conv_state".to_string(),
        logical_position,
        resident_bytes: tensor_vec_bytes(&state.conv_states),
        allocation_epoch,
        owns_pages: true,
        shape: conv_shape,
        placement: placement.clone(),
        role: role.to_string(),
    });
    descriptors.push(SequenceStatePageDescriptor {
        session_id: session_id.to_string(),
        handle,
        kind: SequenceStatePageKind::Logits,
        label: "lfm2.logits".to_string(),
        logical_position,
        resident_bytes: tensor_bytes(&state.logits),
        allocation_epoch,
        owns_pages: true,
        shape: state.logits.shape.clone(),
        placement,
        role: role.to_string(),
    });
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_session_page_descriptors(m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    let mut descriptors = Vec::new();
    for (session_id, session) in &m.lfm2_registry.sessions {
        lfm2_push_state_descriptors(
            m,
            &mut descriptors,
            session_id,
            &session.state,
            session.state.n_tokens + session.state.kv.compact_offset,
            session.allocation_epoch,
            "resident",
        );
    }
    if let (Some(active_id), Some(state)) = (
        m.lfm2_registry.active_session_id.as_deref(),
        m.active.lfm2moe_state.as_ref(),
    ) {
        lfm2_push_state_descriptors(
            m,
            &mut descriptors,
            active_id,
            state,
            state.n_tokens + state.kv.compact_offset,
            m.lfm2_registry.allocation_epoch,
            "active",
        );
    }
    descriptors
}

#[cfg(not(feature = "arch-lfm2moe"))]
pub fn lfm2_request_session_count(_m: &LoadedModel) -> usize {
    0
}

#[cfg(not(feature = "arch-lfm2moe"))]
pub fn lfm2_session_page_descriptors(_m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    Vec::new()
}

pub fn backend_owned_session_id(m: &LoadedModel) -> &'static str {
    match m.arch_id {
        ARCH_ID_MINIMAX_M2 => "minimax:active",
        ARCH_ID_LFM2_MOE => "lfm2:active",
        ARCH_ID_NEMOTRON_H => "nemotron:active",
        _ => "backend-owned:active",
    }
}

fn backend_owned_sequence_state_handle(m: &LoadedModel) -> SequenceStateHandle {
    SequenceStateHandle {
        id: backend_owned_session_id(m).to_string(),
        kind: "backend_owned_session".to_string(),
        generation: 0,
    }
}

pub fn backend_owned_state_page_descriptors(m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    match m.arch_id {
        ARCH_ID_MINIMAX_M2 => minimax_state_page_descriptors(m),
        ARCH_ID_LFM2_MOE => lfm2_state_page_descriptors(m),
        ARCH_ID_NEMOTRON_H => nemotron_state_page_descriptors(m),
        _ => Vec::new(),
    }
}

pub fn minimax_state_page_descriptors(m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    let Some(state) = m.minimax_state.as_ref() else {
        return Vec::new();
    };
    let session_id = backend_owned_session_id(m).to_string();
    let handle = backend_owned_sequence_state_handle(m);
    let logical_position = m.active.cursor.seq_pos;
    let placement = format!("hip:arch{}:device0", m.arch_id);
    let kv_bytes = kv_cache_bytes(&state.kv);
    let logits_bytes = tensor_bytes(&state.logits);
    let private_bytes = minimax_state_bytes(state)
        .saturating_sub(kv_bytes)
        .saturating_sub(logits_bytes);
    vec![
        SequenceStatePageDescriptor {
            session_id: session_id.clone(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::Kv,
            label: "minimax.kv_cache".to_string(),
            logical_position,
            resident_bytes: kv_bytes,
            allocation_epoch: handle.generation,
            owns_pages: false,
            shape: vec![
                state.kv.k_gpu.len(),
                state.kv.physical_cap,
                state.kv.n_kv_heads,
                state.kv.head_dim,
            ],
            placement: placement.clone(),
            role: "active_backend_owned".to_string(),
        },
        SequenceStatePageDescriptor {
            session_id: session_id.clone(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::Logits,
            label: "minimax.logits".to_string(),
            logical_position,
            resident_bytes: logits_bytes,
            allocation_epoch: handle.generation,
            owns_pages: false,
            shape: state.logits.shape.clone(),
            placement: placement.clone(),
            role: "active_backend_owned".to_string(),
        },
        SequenceStatePageDescriptor {
            session_id,
            handle,
            kind: SequenceStatePageKind::BackendPrivate,
            label: "minimax.decode_scratch".to_string(),
            logical_position,
            resident_bytes: private_bytes,
            allocation_epoch: 0,
            owns_pages: false,
            shape: vec![1],
            placement,
            role: "active_backend_owned".to_string(),
        },
    ]
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_state_page_descriptors(m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    let Some(state) = m.active.lfm2moe_state.as_ref() else {
        return Vec::new();
    };
    let session_id = backend_owned_session_id(m).to_string();
    let handle = backend_owned_sequence_state_handle(m);
    let logical_position = m.active.cursor.seq_pos;
    let placement = format!("hip:arch{}:device0", m.arch_id);
    let conv_bytes = tensor_vec_bytes(&state.conv_states);
    let conv_shape = m
        .lfm2moe_config
        .as_ref()
        .map(|cfg| {
            vec![
                state.conv_states.len(),
                cfg.hidden_size,
                cfg.conv_kernel_size - 1,
            ]
        })
        .unwrap_or_else(|| vec![state.conv_states.len()]);
    vec![
        SequenceStatePageDescriptor {
            session_id: session_id.clone(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::Kv,
            label: "lfm2.kv_cache".to_string(),
            logical_position,
            resident_bytes: kv_cache_bytes(&state.kv),
            allocation_epoch: handle.generation,
            owns_pages: false,
            shape: vec![
                state.kv.k_gpu.len(),
                state.kv.physical_cap,
                state.kv.n_kv_heads,
                state.kv.head_dim,
            ],
            placement: placement.clone(),
            role: "active_backend_owned".to_string(),
        },
        SequenceStatePageDescriptor {
            session_id: session_id.clone(),
            handle: handle.clone(),
            kind: SequenceStatePageKind::BackendPrivate,
            label: "lfm2.short_conv_state".to_string(),
            logical_position,
            resident_bytes: conv_bytes,
            allocation_epoch: handle.generation,
            owns_pages: false,
            shape: conv_shape,
            placement: placement.clone(),
            role: "active_backend_owned".to_string(),
        },
        SequenceStatePageDescriptor {
            session_id,
            handle,
            kind: SequenceStatePageKind::Logits,
            label: "lfm2.logits".to_string(),
            logical_position,
            resident_bytes: tensor_bytes(&state.logits),
            allocation_epoch: 0,
            owns_pages: false,
            shape: state.logits.shape.clone(),
            placement,
            role: "active_backend_owned".to_string(),
        },
    ]
}

#[cfg(not(feature = "arch-lfm2moe"))]
pub fn lfm2_state_page_descriptors(_m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    Vec::new()
}

pub fn nemotron_state_page_descriptors(m: &LoadedModel) -> Vec<SequenceStatePageDescriptor> {
    let Some(model) = m.nemotron_backend.as_ref() else {
        return Vec::new();
    };
    let session_id = backend_owned_session_id(m).to_string();
    let handle = backend_owned_sequence_state_handle(m);
    let logical_position = m.active.cursor.seq_pos;
    let placement = format!("hip:arch{}:device0", m.arch_id);
    let mut descriptors = Vec::new();
    let mut push = |kind: SequenceStatePageKind,
                    label: &str,
                    resident_bytes: usize,
                    shape: Vec<usize>,
                    placement: String| {
        descriptors.push(SequenceStatePageDescriptor {
            session_id: session_id.clone(),
            handle: handle.clone(),
            kind,
            label: label.to_string(),
            logical_position,
            resident_bytes,
            allocation_epoch: handle.generation,
            owns_pages: false,
            shape,
            placement,
            role: "active_backend_owned".to_string(),
        });
    };
    if let Some((bytes, shape)) = model.attention_kv_state_summary() {
        push(
            SequenceStatePageKind::Kv,
            "nemotron.attention_kv",
            bytes,
            shape,
            placement.clone(),
        );
    }
    if let Some((bytes, shape)) = model.mamba_ssm_state_summary() {
        push(
            SequenceStatePageKind::MambaSsm,
            "nemotron.mamba_ssm",
            bytes,
            shape,
            placement.clone(),
        );
    }
    if let Some((bytes, shape)) = model.mamba_conv_state_summary() {
        push(
            SequenceStatePageKind::MambaConv,
            "nemotron.mamba_conv",
            bytes,
            shape,
            placement.clone(),
        );
    }
    let (bytes, shape) = model.logits_state_summary();
    push(
        SequenceStatePageKind::Logits,
        "nemotron.logits",
        bytes,
        shape,
        placement,
    );
    descriptors
}

/// Stable worker id for a loaded model, derived from its arch/pp/kv-mode parts.
pub fn loaded_model_worker_id(m: &LoadedModel) -> ModelWorkerId {
    ModelWorkerId::from_runtime_parts(m.arch_id, m.pp, m.q35_kv_mode.as_deref())
}

pub fn loaded_model_state_arena_backend(m: &LoadedModel) -> SequenceStateArenaBackend {
    if let Some(s) = registered_sessions_ref(m) {
        return s.state_arena_backend();
    }
    SequenceStateArenaBackend::for_worker_parts(m.arch_id, m.pp)
}

/// A registered backend that owns its sessions (`ServingBackend::session_backend`).
/// Every session op below asks it FIRST, so a family that implements
/// `SessionServingBackend` on its backend needs no `arch_id` arm here.
fn registered_sessions(m: &mut LoadedModel) -> Option<&mut dyn SessionServingBackend> {
    m.registered_backend.as_mut()?.backend.session_backend()
}

fn registered_sessions_ref(m: &LoadedModel) -> Option<&dyn SessionServingBackend> {
    m.registered_backend.as_ref()?.backend.session_backend_ref()
}

/// Assemble the full runtime view the daemon reports for the active worker:
/// worker id, context limits, arena backend, resident-session descriptors, and
/// the memory view.
pub fn loaded_model_worker_runtime_view(m: &LoadedModel) -> ModelWorkerRuntimeView {
    let state_arena_backend = loaded_model_state_arena_backend(m);
    let state_arena_operations =
        loaded_model_state_arena_operations(m, state_arena_backend).to_vec();
    let resident_sessions = sequence_state_arena_resident_session_count(state_arena_backend, m);
    let state_page_descriptors = sequence_state_arena_page_descriptors(state_arena_backend, m);
    let memory = loaded_model_memory_view(m, &state_page_descriptors);
    ModelWorkerRuntimeView {
        worker_id: loaded_model_worker_id(m),
        max_seq: m.max_seq,
        physical_cap: m.physical_cap,
        max_resident_workers: 1,
        resident_workers: 1,
        state_arena_backend,
        state_arena_operations,
        resident_sessions,
        state_page_descriptors,
        memory,
    }
}

fn loaded_model_state_arena_operations(
    m: &LoadedModel,
    state_arena_backend: SequenceStateArenaBackend,
) -> &'static [SequenceStateArenaOperation] {
    if state_arena_backend == SequenceStateArenaBackend::BackendOwned
        && ((m.arch_id == ARCH_ID_LFM2_MOE && m.pp == 1) || registered_sessions_ref(m).is_some())
    {
        &[
            SequenceStateArenaOperation::AttachCheckpoint,
            SequenceStateArenaOperation::ForkCheckpoint,
            SequenceStateArenaOperation::ReleaseState,
            SequenceStateArenaOperation::DescribeState,
        ]
    } else {
        state_arena_backend.supported_operations()
    }
}

/// Extract the requested `worker_id` from a message, defaulting to
/// [`DEFAULT_MODEL_WORKER_ID`] when absent.
pub fn message_worker_id(msg: &serde_json::Value) -> String {
    parse_model_worker_id(msg, DEFAULT_MODEL_WORKER_ID).value
}

/// Park the currently-active model worker: save its live session out to the
/// resident-session map so a different worker/session can take the slot.
pub fn park_active_model(
    model: &mut Option<LoadedModel>,
    gpu: &mut hipfire_rdna::Gpu,
    active_worker_id: &str,
    resident_models: &mut std::collections::HashMap<String, LoadedModel>,
) -> Result<(), String> {
    if let Some(m) = model.as_mut() {
        if is_qwen35_family_arch_id(m.arch_id) && m.pp == 1 {
            qwen35_save_active_session(m, gpu)?;
        }
        #[cfg(feature = "arch-lfm2moe")]
        if m.arch_id == ARCH_ID_LFM2_MOE && m.pp == 1 {
            lfm2_save_active_session(m)?;
        }
    }
    if let Some(m) = model.take() {
        resident_models.insert(active_worker_id.to_string(), m);
    }
    Ok(())
}

pub fn validate_qwen35_fused_grouped_moe_prefill_model_capability(
    m: &LoadedModel,
    session_count: usize,
) -> Result<(), String> {
    if !is_qwen35_moe_arch_id(m.arch_id) {
        return Err(format!(
            "qwen35 grouped-MoE fused prefill-session batch worker requires arch_id=6, got {}",
            m.arch_id
        ));
    }
    if session_count < 2 {
        return Err(
            "qwen35 grouped-MoE fused prefill-session batch worker requires at least two sessions"
                .to_string(),
        );
    }
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 grouped-MoE fused prefill requires qwen35 config".to_string())?;
    if config.num_experts == 0 {
        return Err("qwen35 grouped-MoE fused prefill requires routed experts".to_string());
    }
    if !config.has_shared_expert {
        return Err("qwen35 grouped-MoE fused prefill requires a shared expert".to_string());
    }
    if config.num_experts_per_tok != 8
        && !(config.paged_experts && config.num_experts_per_tok == 10)
    {
        return Err(format!(
            "grouped MoE session fused prefix currently requires K_TOP=8, or paged K_TOP=10, got {}",
            config.num_experts_per_tok
        ));
    }
    if m.q35_scratch.is_none() {
        return Err("qwen35 grouped-MoE fused prefill requires qwen35 scratch".to_string());
    }
    // The fused body refuses these weights per layer at execution; checked here,
    // `auto` picks serial instead of failing every batch that selects fused.
    if let Some(weights) = m.q35_weights.as_ref() {
        let unsupported = weights.layers.iter().any(|layer| {
            matches!(layer, qwen35::LayerWeights::DeltaNetMoe(l)
                if !qwen35::grouped_moe_prefix_supports_attention(l))
        });
        if unsupported {
            return Err(
                "grouped MoE session fused prefix does not support this model's DeltaNet-MoE attention weight format"
                    .to_string(),
            );
        }
    }
    if config.paged_experts {
        if let Some(weights) = m.q35_weights.as_ref() {
            qwen35::validate_paged_moe_decode_expert_cache(weights, config)?;
        }
    }
    // KVarN reaches the fused body only while the gate allows it. Hoisting that
    // to selection time is what makes the gate's kill switch safe: with the check
    // living only inside the fused body, turning the gate off made batch >= 4
    // requests FAIL ("must use Q8 KV state ...") instead of degrading to
    // SerialReference the way batch 1-3 already does.
    //
    // Deliberately narrow. It rejects exactly the case that regressed — KVarN
    // with the gate off — and leaves every other mode's routing untouched, so
    // this cannot change which backend a Q8 or `auto` deployment selects.
    if m.q35_kv_mode
        .as_deref()
        .is_some_and(|mode| mode.starts_with("kvarn"))
        && !qwen35::qwen35_kvarn_fused_batch_enabled()
    {
        return Err(
            "qwen35 grouped-MoE fused prefill-session batch is disabled for KVarN KV \
             (HIPFIRE_QWEN35_KVARN_FUSED_BATCH=0); routing to SerialReference"
                .to_string(),
        );
    }
    Ok(())
}

/// Model-level gate for the fused **dense** prefill-session batch body.
///
/// This is the same weights contract the fused kernel enforces internally,
/// hoisted to backend-selection time so an ineligible model routes to
/// `SerialReference` instead of reaching the kernel. Mirrors
/// [`validate_qwen35_fused_grouped_moe_prefill_model_capability`] above and
/// `validate_qwen35_fused_dense_decode_model_capability` on the decode side,
/// which already consults the same contract.
pub fn validate_qwen35_fused_dense_prefill_model_capability(m: &LoadedModel) -> Result<(), String> {
    let weights = m
        .q35_weights
        .as_ref()
        .ok_or_else(|| "qwen35 fused dense prefill requires qwen35 weights".to_string())?;
    qwen35::validate_dense_prefill_session_batch_fused_prefix_full_precision_weights(weights)
        .map_err(|e| format!("qwen35 fused dense prefill unsupported weights: {e}"))?;
    // The dense fused prefix has no FP16 DeltaNet arm and refuses FP16 state per-session
    // at execution — correctly, since running FP16 state through FP32 code is a wrong
    // answer rather than a slow one. But that refusal lands INSIDE the batch operation,
    // where it is fatal to every session in the cycle, while `auto` selects the backend
    // from this capability check, which looked only at weights. The result is a hard
    // failure where the contract promises a fallback.
    //
    // The family default has been FP16 since f5b32ea32, so this is the common case, not
    // the corner. Refusing here makes `select_qwen35_prefill_batch_backend` pick
    // SerialReference — the same shape as the AWQ and dtype refusals beside it.
    if let Some(dn) = m.dn_state() {
        use hipfire_arch_qwen35::qwen35::StateQuant;
        if !matches!(dn.quant, StateQuant::FP32 | StateQuant::FP16) {
            return Err(format!(
                "qwen35 fused dense prefill has FP32 and FP16 routed DeltaNet arms only, \
                 loaded state is {:?}",
                dn.quant
            ));
        }
    }
    Ok(())
}

/// Make the requested worker the active one, parking whatever was active first
/// — the single-resident-slot worker swap.
pub fn activate_model_worker(
    worker_id: &str,
    active_worker_id: &mut String,
    model: &mut Option<LoadedModel>,
    gpu: &mut hipfire_rdna::Gpu,
    resident_models: &mut std::collections::HashMap<String, LoadedModel>,
) -> Result<bool, String> {
    if active_worker_id == worker_id {
        return Ok(model.is_some());
    }
    if !resident_models.contains_key(worker_id) {
        return Ok(false);
    }
    park_active_model(model, gpu, active_worker_id, resident_models)?;
    if let Some(m) = resident_models.remove(worker_id) {
        *active_worker_id = worker_id.to_string();
        *model = Some(m);
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Build the `resident_worker_status` JSON the daemon emits: which workers are
/// resident, their runtime views, and accelerator inventory.
pub fn resident_worker_status_json(
    active_worker_id: &str,
    model: Option<&LoadedModel>,
    resident_models: &std::collections::HashMap<String, LoadedModel>,
) -> serde_json::Value {
    let mut workers = Vec::new();
    let mut total_model_weight_bytes = 0usize;
    let mut total_runtime_state_bytes = 0usize;
    let mut total_resident_bytes = 0usize;
    let mut total_evictable_state_bytes = 0usize;
    if let Some(m) = model {
        let worker = loaded_model_worker_runtime_view(m);
        total_model_weight_bytes += worker.memory.model_weight_bytes;
        total_runtime_state_bytes += worker.memory.runtime_state_bytes;
        total_resident_bytes += worker.memory.total_resident_bytes;
        total_evictable_state_bytes += worker.memory.evictable_state_bytes;
        let mut value = model_worker_runtime_view_json(&worker);
        value["worker_key_id"] = serde_json::json!(active_worker_id);
        value["active"] = serde_json::json!(true);
        value["model_path"] = serde_json::json!(m.model_path);
        workers.push(value);
    }
    for (worker_id, m) in resident_models {
        let worker = loaded_model_worker_runtime_view(m);
        total_model_weight_bytes += worker.memory.model_weight_bytes;
        total_runtime_state_bytes += worker.memory.runtime_state_bytes;
        total_resident_bytes += worker.memory.total_resident_bytes;
        total_evictable_state_bytes += worker.memory.evictable_state_bytes;
        let mut value = model_worker_runtime_view_json(&worker);
        value["worker_key_id"] = serde_json::json!(worker_id);
        value["active"] = serde_json::json!(false);
        value["model_path"] = serde_json::json!(m.model_path);
        workers.push(value);
    }
    serde_json::json!({
        "type": "worker_status",
        "resident_workers": workers.len(),
        "active_worker_key_id": active_worker_id,
        "total_model_weight_bytes": total_model_weight_bytes,
        "total_runtime_state_bytes": total_runtime_state_bytes,
        "total_resident_bytes": total_resident_bytes,
        "total_evictable_state_bytes": total_evictable_state_bytes,
        "workers": workers,
    })
}

pub fn daemon_accelerator_inventory(gpu: &mut hipfire_rdna::Gpu) -> AcceleratorInventory {
    let hip_runtime = gpu
        .hip
        .runtime_version()
        .ok()
        .map(|(major, minor)| format!("HIP {major}.{minor}"));
    let selected_device = gpu.device_id;
    let count = gpu.hip.device_count().unwrap_or(0).max(0);
    let mut devices = Vec::new();

    for ordinal in 0..count {
        let device_id = ordinal.to_string();
        if let Err(err) = gpu.hip.set_device(ordinal) {
            devices.push(AcceleratorDeviceInfo {
                kind: "hip".to_string(),
                device_id,
                ordinal: Some(ordinal as usize),
                available: false,
                selected: ordinal == selected_device,
                reason: Some(err.to_string()),
                ..Default::default()
            });
            continue;
        }

        let arch = gpu.hip.get_arch(ordinal).ok();
        let integrated = gpu.hip.is_integrated_device(ordinal).ok();
        let total_memory_bytes = gpu.hip.get_vram_info().ok().map(|(_, total)| total as u64);
        let mut device = AcceleratorDeviceInfo::hip(
            device_id,
            ordinal as usize,
            arch,
            total_memory_bytes,
            integrated,
            hip_runtime.clone(),
        );
        device.selected = ordinal == selected_device;
        devices.push(device);
    }

    if let Err(err) = gpu.hip.set_device(selected_device) {
        tracing::warn!(
            "failed to restore HIP device {} after inventory probe: {}",
            selected_device,
            err
        );
    }

    devices.extend(hipfire_npu::xdna_inventory_devices_from_env());

    AcceleratorInventory::from_devices("daemon", devices)
}

pub fn resident_state_reservation_budget_bytes() -> usize {
    std::env::var("HIPFIRE_DAEMON_RESIDENT_STATE_BUDGET_MB")
        .or_else(|_| std::env::var("HIPFIRE_SERVER_RESIDENT_STATE_BUDGET_MB"))
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(16 * 1024 * 1024 * 1024)
}

pub fn describe_loaded_model_sequence_state(
    worker_id: &str,
    m: &LoadedModel,
    handle: &ParsedSequenceStateHandle,
) -> Option<DescribedSequenceState> {
    if !parsed_handle_may_target_loaded_state(handle) {
        return None;
    }
    let arena_backend = loaded_model_state_arena_backend(m);
    let descriptors = describe_sequence_state_descriptors(
        sequence_state_arena_page_descriptors(arena_backend, m),
        handle,
    )?;
    let state_arena_owns_pages = descriptors.iter().any(|descriptor| descriptor.owns_pages);
    let reserved_bytes = descriptors
        .iter()
        .map(|descriptor| descriptor.resident_bytes)
        .sum();
    Some(DescribedSequenceState {
        worker_id: worker_id.to_string(),
        handle: descriptors[0].handle.clone(),
        state_arena_owns_pages,
        reserved_bytes,
        state_page_descriptors: descriptors,
    })
}

pub fn describe_loaded_sequence_state(
    active_worker_id: &str,
    model: Option<&LoadedModel>,
    resident_models: &HashMap<String, LoadedModel>,
    handle: &ParsedSequenceStateHandle,
) -> Option<DescribedSequenceState> {
    if let Some(m) = model {
        if let Some(described) = describe_loaded_model_sequence_state(active_worker_id, m, handle) {
            return Some(described);
        }
    }
    for (worker_id, m) in resident_models {
        if let Some(described) = describe_loaded_model_sequence_state(worker_id, m, handle) {
            return Some(described);
        }
    }
    None
}

pub fn release_loaded_model_sequence_state_handles(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    handles: &[ParsedSequenceStateHandle],
) -> Result<(usize, usize), String> {
    let arena_backend = loaded_model_state_arena_backend(m);
    let mut released = 0usize;
    let mut released_bytes = 0usize;
    let mut released_session_ids = HashSet::new();
    for handle in handles {
        if !parsed_handle_may_target_loaded_state(handle)
            || released_session_ids.contains(&handle.id)
        {
            continue;
        }
        let Some(descriptors) = describe_sequence_state_descriptors(
            sequence_state_arena_page_descriptors(arena_backend, m),
            handle,
        ) else {
            continue;
        };
        let descriptor_bytes = descriptors
            .iter()
            .map(|descriptor| descriptor.resident_bytes)
            .sum::<usize>();
        let session_ids = vec![handle.id.clone()];
        let session_released =
            sequence_state_arena_release_sessions(arena_backend, m, gpu, &session_ids)?;
        if session_released > 0 {
            released += session_released;
            released_bytes = released_bytes.saturating_add(descriptor_bytes);
            released_session_ids.insert(handle.id.clone());
        }
    }
    Ok((released, released_bytes))
}

pub fn release_loaded_sequence_state_handles(
    model: &mut Option<LoadedModel>,
    resident_models: &mut HashMap<String, LoadedModel>,
    gpu: &mut hipfire_rdna::Gpu,
    handles: &[ParsedSequenceStateHandle],
) -> Result<(usize, usize), String> {
    let mut released = 0usize;
    let mut released_bytes = 0usize;
    if let Some(m) = model.as_mut() {
        let (count, bytes) = release_loaded_model_sequence_state_handles(m, gpu, handles)?;
        released += count;
        released_bytes = released_bytes.saturating_add(bytes);
    }
    for m in resident_models.values_mut() {
        let (count, bytes) = release_loaded_model_sequence_state_handles(m, gpu, handles)?;
        released += count;
        released_bytes = released_bytes.saturating_add(bytes);
    }
    Ok((released, released_bytes))
}

/// Drop the named saved sessions (freeing their GPU state); returns how many
/// were actually resident.
pub fn qwen35_release_sessions(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_ids: &[String],
) -> Result<usize, String> {
    if !is_qwen35_family_arch_id(m.arch_id) || m.pp != 1 {
        return Err(format!(
            "release_sessions currently supports single-GPU qwen35/qwen35-moe only (arch_id={} pp={})",
            m.arch_id, m.pp
        ));
    }

    let mut released = 0usize;
    for session_id in session_ids {
        if session_id == QWEN35_LEGACY_SESSION_ID {
            continue;
        }
        if m.q35_registry.active_session_id.as_deref() == Some(session_id.as_str()) {
            qwen35_save_active_session(m, gpu)?;
        }
        if let Some(state) = m.q35_registry.sessions.remove(session_id) {
            // Removing the entry only drops the handle; the device memory has to
            // be handed back explicitly or it leaks for the model's lifetime.
            state.free_gpu(gpu);
            released += 1;
        }
    }

    if m.q35_registry.active_session_id.is_none() {
        let created = qwen35_activate_session(m, gpu, QWEN35_LEGACY_SESSION_ID)?;
        if created {
            qwen35_reset_active_session(m, gpu)?;
        }
    }

    // What stays resident is the first thing to know when device memory climbs.
    let (pool, _) = gpu.pool_stats();
    tracing::debug!(
        "qwen35 release: freed {released}, {} session(s) resident ({} checkpoint(s)); pool cached {} MiB in {} buffers, {} MiB ever allocated",
        m.q35_registry.sessions.len(),
        m.q35_registry
            .sessions
            .keys()
            .filter(|k| k.starts_with("qwen35-checkpoint:"))
            .count(),
        pool.free_bytes >> 20,
        pool.free_buffers,
        pool.total_allocated >> 20,
    );
    tracing::trace!(
        "qwen35 resident non-checkpoint sessions: {:?}",
        m.q35_registry
            .sessions
            .keys()
            .filter(|k| !k.starts_with("qwen35-checkpoint:"))
            .collect::<Vec<_>>()
    );

    Ok(released)
}

/// Absolute logical position (token count) of the active qwen35 session — the
/// resume point for the next prefill/decode.
pub fn qwen35_active_logical_position(m: &LoadedModel) -> Result<usize, String> {
    let compact_offset = m
        .kv_cache()
        .ok_or_else(|| "qwen35 active session missing KV cache".to_string())?
        .compact_offset;
    Ok(m.active.cursor.seq_pos + compact_offset)
}

/// Logical positions a resident qwen35 session can hold: its own KV `physical_cap`
/// (not the model's — a session's cache is what the kernels index) plus any
/// compacted-away prefix. `None` if the session is not resident.
pub fn qwen35_session_kv_capacity(m: &LoadedModel, session_id: &str) -> Option<usize> {
    let kv = if m.q35_registry.active_session_id.as_deref() == Some(session_id) {
        m.kv_cache()?
    } else {
        m.q35_registry.sessions.get(session_id)?.kv_cache()
    };
    Some(kv.physical_cap + kv.compact_offset)
}

/// Per-layer token-mixer profile for a qwen3.5 hybrid stack: `FullAttention`
/// layers are KV-backed [`MixerKind::FullAttn`], `LinearAttention` layers are
/// recurrent [`MixerKind::DeltaNet`] (no KV). The KV allocator consumes
/// [`MixerProfile::kv_layer_mask`] to skip the recurrent layers — the neutral
/// replacement for the hand-rolled `layer_types == FullAttention` mask. See
/// docs/plans/2026-06-23-seam-finish-and-mamba2.md (P2b).
pub(crate) fn qwen35_mixer_profile(layer_types: &[LayerType]) -> MixerProfile {
    MixerProfile::new(
        layer_types
            .iter()
            .map(|t| match t {
                LayerType::FullAttention => MixerKind::FullAttn,
                LayerType::LinearAttention => MixerKind::DeltaNet,
            })
            .collect(),
    )
}

/// Allocate (or reuse) the resident session-state slot for a session id,
/// parking any other active session first; the entry point that makes a session
/// the live one before prefill.
/// Page-backed KVarN session caches; `HIPFIRE_KV_PAGED=0` keeps pooled buffers.
fn paged_kv_enabled() -> bool {
    !matches!(
        std::env::var("HIPFIRE_KV_PAGED").as_deref(),
        Ok("0" | "off" | "false" | "no")
    )
}

pub fn qwen35_allocate_session_state(
    m: &LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_id: &str,
) -> Result<Qwen35RequestSessionState, String> {
    // Read, not taken: the batch prefill that set it clears it once the session
    // is activated.
    let physical_cap = m
        .q35_registry
        .kv_caps
        .get(session_id)
        .map_or(m.physical_cap, |&cap| cap.min(m.physical_cap));
    let config = m
        .q35_config
        .as_ref()
        .ok_or_else(|| "qwen35 config missing".to_string())?;
    let kv_mode = m
        .q35_kv_mode
        .as_deref()
        .ok_or_else(|| "qwen35 KV mode missing; reload model before batch prefill".to_string())?;
    // Checked before anything is allocated, so a missing quant leaks nothing.
    let dn_quant = m.q35_state_quant.ok_or_else(|| {
        "qwen35 DeltaNet state quant missing; reload model before batch prefill".to_string()
    })?;
    // What this session is actually sized for. Printed unconditionally because
    // the per-mode constructor banners are inconsistent — asym/q8 report
    // `physical_cap=N / max_seq=N`, kvarn reports neither — so an over-sized KV
    // was invisible on the mode operators are meant to use.
    tracing::info!(
        "session KV: mode={kv_mode} max_seq={} physical_cap={physical_cap}",
        m.max_seq,
    );
    let kv_cache = match kv_mode {
        "fp32" | "f32" => {
            let is_kv_layer = qwen35_mixer_profile(&config.layer_types).kv_layer_mask();
            kv::KvCache::new_gpu_filtered(
                gpu,
                &is_kv_layer,
                config.n_kv_heads,
                config.head_dim,
                m.max_seq,
            )
            .map_err(|e| format!("{e}"))?
        }
        "q8" => kv::KvCache::new_gpu_q8_capped(
            gpu,
            config.n_layers,
            config.n_kv_heads,
            config.head_dim,
            m.max_seq,
            physical_cap,
        )
        .map_err(|e| format!("{e}"))?,
        "asym4" | "turbo4" => kv::KvCache::new_gpu_asym4_capped(
            gpu,
            config.n_layers,
            config.n_kv_heads,
            config.head_dim,
            m.max_seq,
            physical_cap,
        )
        .map_err(|e| format!("{e}"))?,
        "asym2" | "turbo2" => kv::KvCache::new_gpu_asym2_capped(
            gpu,
            config.n_layers,
            config.n_kv_heads,
            config.head_dim,
            m.max_seq,
            physical_cap,
        )
        .map_err(|e| format!("{e}"))?,
        "asym3" | "turbo3" | "turbo" if config.head_dim == 256 => {
            kv::KvCache::new_gpu_asym3_capped(
                gpu,
                config.n_layers,
                config.n_kv_heads,
                config.head_dim,
                m.max_seq,
                physical_cap,
            )
            .map_err(|e| format!("{e}"))?
        }
        // UNREACHABLE, and kept only because removing a KV constructor arm wants a
        // GPU gate. `load.rs:854` normalises `auto` and `""` to kvarn before
        // `q35_kv_mode` is assigned (its only producer is `load.rs:2938`), and this
        // function reads the mode from nowhere else. These two arms predate that
        // normalisation and now DISAGREE with it: a new caller that hands a raw
        // config value straight here would silently get a deprecated mode. See the
        // `kv_cache = "auto"` entry in BUGS.md.
        "auto" | "" if config.head_dim == 256 => kv::KvCache::new_gpu_asym3_capped(
            gpu,
            config.n_layers,
            config.n_kv_heads,
            config.head_dim,
            m.max_seq,
            physical_cap,
        )
        .map_err(|e| format!("{e}"))?,
        "auto" | "" => kv::KvCache::new_gpu_q8_capped(
            gpu,
            config.n_layers,
            config.n_kv_heads,
            config.head_dim,
            m.max_seq,
            physical_cap,
        )
        .map_err(|e| format!("{e}"))?,
        "asym3" | "turbo3" | "turbo" => {
            return Err(format!(
                "qwen35 batch-prefill KV mode {kv_mode} requires head_dim=256 (got {})",
                config.head_dim
            ));
        }
        // KVarN. Without this arm a kvarn-loaded model fell through to `other`
        // (see below) — and note the kvarn constructor's own banner does NOT
        // print physical_cap/max_seq the way the asym/q8 ones do, so without the
        // trace above there is no way to see what context a kvarn session was
        // sized for.
        // and silently got an asym3 session cache — a DIFFERENT quant from the
        // one it was loaded with, and one the load-time deprecation gate now
        // refuses outright. That mismatch was visible in the log as two "KV
        // cache:" lines per session (kvarn at load, asym3 here).
        //
        // There is no speed argument for resolving a second time: qwen35's
        // batched-prefill chain takes kvarn as its FIRST arm and fuses attention
        // into the KV write, so kvarn is batched here exactly as q8/asym are.
        // The separate ladder is a leftover from when the choice was fp16 vs
        // asym3 and only the rotated modes had a batched masked kernel.
        // Filtered like the fp32 arm and the load-time cache: only full-attention
        // layers read KV. Unfiltered, every DeltaNet layer (48 of 64 on the 27B)
        // carried a full-length KV that nothing touches — 4x the session's memory.
        "kvarn" | "kvarn2" | "kvarn4" | "kvarn8" => {
            let mask = qwen35_mixer_profile(&config.layer_types).kv_layer_mask();
            let bits = crate::load::kvarn_bits_from_mode(kv_mode);
            // Page-backed where the device can map memory: grows in place and lets a
            // fork share the prefix it was forked at. Falls back to pooled buffers.
            let paged = if paged_kv_enabled() {
                kv::KvCache::new_gpu_kvarn_paged(
                    gpu,
                    &mask,
                    config.n_kv_heads,
                    config.head_dim,
                    m.max_seq,
                    physical_cap,
                    bits,
                )
                .map_err(|e| format!("{e}"))?
            } else {
                None
            };
            match paged {
                Some(kv) => kv,
                None => kv::KvCache::new_gpu_kvarn_capped_filtered(
                    gpu,
                    &mask,
                    config.n_kv_heads,
                    config.head_dim,
                    m.max_seq,
                    physical_cap,
                    bits,
                )
                .map_err(|e| format!("{e}"))?,
            }
        }
        other => {
            tracing::warn!("batch-prefill KV cache: unrecognized '{other}', defaulting to asym3");
            kv::KvCache::new_gpu_asym3_capped(
                gpu,
                config.n_layers,
                config.n_kv_heads,
                config.head_dim,
                m.max_seq,
                physical_cap,
            )
            .map_err(|e| format!("{e}"))?
        }
    };
    // Each later step frees what the earlier ones allocated when it fails: these
    // fail under OOM, which the runner retries, so a leak here compounds.
    let dn_state = match DeltaNetState::new_with_quant(gpu, config, dn_quant) {
        Ok(dn) => dn,
        Err(e) => {
            kv_cache.free_gpu(gpu);
            return Err(format!("DeltaNetState::new_with_quant: {e:?}"));
        }
    };
    let logits = match gpu.alloc_tensor(&[config.vocab_size], hipfire_rdna::DType::F32) {
        Ok(t) => t,
        Err(e) => {
            kv_cache.free_gpu(gpu);
            dn_state.free_gpu(gpu);
            return Err(format!("alloc qwen35 session logits snapshot: {e:?}"));
        }
    };
    let sequence_state = SequenceState::new(
        qwen35_mixer_profile(&config.layer_types),
        Some(kv_cache),
        Some(Box::new(dn_state)),
    );
    Ok(Qwen35RequestSessionState {
        cursor: SessionCursor::default(),
        prefix_hash: None,
        sequence_state,
        logits,
        prefilled_generated_suffix_len: 0,
        allocation_epoch: next_qwen35_state_allocation_epoch(),
    })
}

/// Snapshot the active session's live state back into the resident-session map
/// without giving up the slot (checkpoint without swap).
pub fn qwen35_save_active_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
) -> Result<(), String> {
    if let Some(active_id) = m.q35_registry.active_session_id.take() {
        let session = Qwen35RequestSessionState::take_from_loaded(m, gpu)
            .map_err(|e| format!("failed to save active qwen35 session: {e}"))?;
        m.q35_registry.sessions.insert(active_id, session);
        m.q35_registry.allocation_epoch = 0;
    }
    Ok(())
}

/// Restore a saved session into the active slot (parking the current one),
/// resuming its multi-turn KV/DeltaNet state.
pub fn qwen35_activate_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_id: &str,
) -> Result<bool, String> {
    if m.q35_registry.active_session_id.as_deref() == Some(session_id) {
        return Ok(false);
    }
    let existed = m.q35_registry.sessions.contains_key(session_id);
    qwen35_save_active_session(m, gpu)?;
    let session = match m.q35_registry.sessions.remove(session_id) {
        Some(session) => session,
        None => qwen35_allocate_session_state(m, gpu, session_id)?,
    };
    session.restore_into_loaded(m, gpu)?;
    m.q35_registry.active_session_id = Some(session_id.to_string());
    Ok(!existed)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_save_active_session(m: &mut LoadedModel) -> Result<(), String> {
    if let Some(active_id) = m.lfm2_registry.active_session_id.take() {
        let mut session = Lfm2RequestSessionState::take_from_loaded(m)
            .map_err(|e| format!("failed to save active lfm2 session: {e}"))?;
        session.cursor.seq_pos = session.state.n_tokens;
        m.lfm2_registry.sessions.insert(active_id, session);
        m.lfm2_registry.allocation_epoch = 0;
    }
    Ok(())
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_allocate_session_state(
    m: &LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
) -> Result<Lfm2RequestSessionState, String> {
    let config = m
        .lfm2moe_config
        .as_ref()
        .ok_or_else(|| "lfm2 config missing".to_string())?;
    Lfm2RequestSessionState::new(gpu, config, m.max_seq, m.physical_cap)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_activate_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_id: &str,
) -> Result<bool, String> {
    if m.lfm2_registry.active_session_id.as_deref() == Some(session_id) {
        return Ok(false);
    }
    let existed = m.lfm2_registry.sessions.contains_key(session_id);
    lfm2_save_active_session(m)?;
    let session = match m.lfm2_registry.sessions.remove(session_id) {
        Some(session) => session,
        None => lfm2_allocate_session_state(m, gpu)?,
    };
    session.restore_into_loaded(m);
    m.lfm2_registry.active_session_id = Some(session_id.to_string());
    Ok(!existed)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_reset_active_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
) -> Result<(), String> {
    let state = m
        .active
        .lfm2moe_state
        .as_mut()
        .ok_or_else(|| "lfm2 active session missing state".to_string())?;
    state.reset(gpu)?;
    if let Some(df) = m.lfm2_dflash.as_mut() {
        df.target_hidden_host.clear();
    }
    m.active.cursor.seq_pos = 0;
    m.active.cursor.conversation_tokens.clear();
    Ok(())
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_active_logical_position(m: &LoadedModel) -> Result<usize, String> {
    let state = m
        .active
        .lfm2moe_state
        .as_ref()
        .ok_or_else(|| "lfm2 active session missing state".to_string())?;
    Ok(state.n_tokens + state.kv.compact_offset)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_release_sessions(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_ids: &[String],
) -> Result<usize, String> {
    if m.arch_id != ARCH_ID_LFM2_MOE || m.pp != 1 {
        return Err(format!(
            "release_sessions for LFM2 requires arch_id=11 pp=1 (arch_id={} pp={})",
            m.arch_id, m.pp
        ));
    }
    let mut released = 0usize;
    for session_id in session_ids {
        if session_id == LFM2_LEGACY_SESSION_ID {
            continue;
        }
        if m.lfm2_registry.active_session_id.as_deref() == Some(session_id.as_str()) {
            lfm2_save_active_session(m)?;
        }
        if let Some(session) = m.lfm2_registry.sessions.remove(session_id) {
            // Same contract as the qwen35 path: dropping the entry frees no
            // device memory, so hand the state back explicitly.
            session.state.free_gpu(gpu);
            released += 1;
        }
    }
    if m.lfm2_registry.active_session_id.is_none() {
        let created = lfm2_activate_session(m, gpu, LFM2_LEGACY_SESSION_ID)?;
        if created {
            lfm2_reset_active_session(m, gpu)?;
        }
    }
    Ok(released)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_validate_prefix_hash(
    m: &LoadedModel,
    source_session_id: &str,
    requested: Option<&SequenceStatePrefixHash>,
) -> Result<(), String> {
    validate_checkpoint_source_resident(
        source_session_id,
        m.lfm2_registry.sessions.contains_key(source_session_id),
    )?;
    let source = m
        .lfm2_registry
        .sessions
        .get(source_session_id)
        .expect("source residency was validated");
    validate_checkpoint_prefix_hash(source_session_id, source.prefix_hash.as_ref(), requested)
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_fork_session_state(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateForkRequest<'_>,
) -> Result<(), String> {
    lfm2_save_active_session(m)?;
    lfm2_validate_prefix_hash(m, request.source_session_id, request.requested_prefix_hash)?;
    if request.source_session_id == request.dest_session_id {
        return Ok(());
    }
    validate_checkpoint_source_resident(
        request.source_session_id,
        m.lfm2_registry
            .sessions
            .contains_key(request.source_session_id),
    )?;
    let source = m
        .lfm2_registry
        .sessions
        .get(request.source_session_id)
        .expect("source residency was validated");
    let forked = Lfm2RequestSessionState::fork_from(gpu, source)?;
    m.lfm2_registry
        .sessions
        .insert(request.dest_session_id.to_string(), forked);
    Ok(())
}

#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_checkpoint_session_state(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateCheckpointRequest<'_>,
) -> Result<(), String> {
    if request.source_session_id == request.dest_session_id {
        return Ok(());
    }
    lfm2_save_active_session(m)?;
    {
        validate_checkpoint_source_resident(
            request.source_session_id,
            m.lfm2_registry
                .sessions
                .contains_key(request.source_session_id),
        )?;
        let source = m
            .lfm2_registry
            .sessions
            .get(request.source_session_id)
            .expect("source residency was validated");
        let logical_position = source.state.n_tokens + source.state.kv.compact_offset;
        validate_checkpoint_logical_position(
            request.source_session_id,
            request.expected_logical_position,
            logical_position,
        )?;
    }
    if let Some(prefix_hash) = request.checkpoint_prefix_hash {
        if let Some(source) = m.lfm2_registry.sessions.get_mut(request.source_session_id) {
            source.prefix_hash = Some(prefix_hash.clone());
        }
    }
    lfm2_fork_session_state(
        m,
        gpu,
        SequenceStateForkRequest {
            source_session_id: request.source_session_id,
            dest_session_id: request.dest_session_id,
            requested_prefix_hash: request.requested_prefix_hash,
        },
    )
}

/// Fork a saved session into a new session id (deep-copying its state), so a
/// conversation can branch without disturbing the original.
pub fn qwen35_fork_session_state(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateForkRequest<'_>,
) -> Result<(), String> {
    qwen35_fork_session_state_impl(m, gpu, request, false)
}

/// `as_checkpoint`: the fork is a prefix checkpoint -- nothing is ever decoded
/// into it, it is only forked FROM -- so it maps just its sealed prefix, not the
/// source's capacity (prompt + that request's max_tokens). Mapping the source's
/// capacity gave every checkpoint up to 8K positions of never-written KV pages.
fn qwen35_fork_session_state_impl(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateForkRequest<'_>,
    as_checkpoint: bool,
) -> Result<(), String> {
    if request.source_session_id == request.dest_session_id {
        return Ok(());
    }
    let source_is_active =
        m.q35_registry.active_session_id.as_deref() == Some(request.source_session_id);
    if !source_is_active {
        qwen35_validate_prefix_hash(m, request.source_session_id, request.requested_prefix_hash)?;
    }
    qwen35_save_active_session(m, gpu)?;
    if source_is_active {
        if let Err(err) =
            qwen35_validate_prefix_hash(m, request.source_session_id, request.requested_prefix_hash)
        {
            let _ = qwen35_activate_session(m, gpu, request.source_session_id);
            return Err(err);
        }
    }
    validate_checkpoint_source_resident(
        request.source_session_id,
        m.q35_registry
            .sessions
            .contains_key(request.source_session_id),
    )?;
    let source = m
        .q35_registry
        .sessions
        .get(request.source_session_id)
        .expect("source residency was validated");
    let group = hipfire_runtime::kv::KvCache::KVARN_GROUP;
    let checkpoint_cap =
        as_checkpoint.then(|| (source.cursor.seq_pos.max(1)).div_ceil(group) * group);
    let source_is_checkpoint = request.source_session_id.starts_with("qwen35-checkpoint:");
    let mut forked = Qwen35RequestSessionState::fork_from_capped(gpu, source, checkpoint_cap)?;
    // Being forked from is a use. Eviction is oldest-first by this epoch, so without
    // the touch a prefix every request attaches to — minted first, hence oldest — was
    // the first thing evicted, and each request then re-prefilled it in full.
    if let Some(source) = m.q35_registry.sessions.get_mut(request.source_session_id) {
        source.allocation_epoch = next_qwen35_state_allocation_epoch();
        source.mark_shared_through();
    }
    // A checkpoint maps only its prefix; the request attaching to it needs room to
    // decode: its own capacity (the batch prefill sets it), else the full one.
    let dest_cap = m
        .q35_registry
        .kv_caps
        .remove(request.dest_session_id)
        .or_else(|| source_is_checkpoint.then_some(m.physical_cap));
    if let Some(cap) = dest_cap {
        let config = m
            .q35_config
            .as_ref()
            .ok_or_else(|| "qwen35 config missing".to_string())?;
        let is_kv_layer = qwen35_mixer_profile(&config.layer_types).kv_layer_mask();
        if let Err(e) = forked.grow_kv_cache(gpu, cap.min(m.physical_cap), &is_kv_layer) {
            forked.free_gpu(gpu);
            return Err(e);
        }
    }
    m.q35_registry
        .sessions
        .insert(request.dest_session_id.to_string(), forked);
    Ok(())
}

/// Checkpoint a session at a validated logical position / prefix hash, after
/// verifying the request matches the resident state (guards against stale or
/// mismatched checkpoint requests).
pub fn qwen35_checkpoint_session_state(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateCheckpointRequest<'_>,
) -> Result<(), String> {
    if request.source_session_id == request.dest_session_id {
        return Ok(());
    }
    qwen35_save_active_session(m, gpu)?;
    {
        validate_checkpoint_source_resident(
            request.source_session_id,
            m.q35_registry
                .sessions
                .contains_key(request.source_session_id),
        )?;
        let source = m
            .q35_registry
            .sessions
            .get(request.source_session_id)
            .expect("source residency was validated");
        let logical_position = source.cursor.seq_pos + source.kv_cache().compact_offset;
        validate_checkpoint_logical_position(
            request.source_session_id,
            request.expected_logical_position,
            logical_position,
        )?;
    }
    if let Some(prefix_hash) = request.checkpoint_prefix_hash {
        if let Some(source) = m.q35_registry.sessions.get_mut(request.source_session_id) {
            source.prefix_hash = Some(prefix_hash.clone());
        }
    }
    qwen35_fork_session_state_impl(
        m,
        gpu,
        SequenceStateForkRequest {
            source_session_id: request.source_session_id,
            dest_session_id: request.dest_session_id,
            requested_prefix_hash: request.requested_prefix_hash,
        },
        true,
    )
}

/// Check a request's claimed prefix hash against the session's recorded hash —
/// the prefix-cache safety check that prevents resuming on a divergent prompt.
pub fn qwen35_validate_prefix_hash(
    m: &LoadedModel,
    source_session_id: &str,
    requested: Option<&SequenceStatePrefixHash>,
) -> Result<(), String> {
    validate_checkpoint_source_resident(
        source_session_id,
        m.q35_registry.sessions.contains_key(source_session_id),
    )?;
    let source = m
        .q35_registry
        .sessions
        .get(source_session_id)
        .expect("source residency was validated");
    validate_checkpoint_prefix_hash(source_session_id, source.prefix_hash.as_ref(), requested)
}

/// Reset the active session's KV cursor to cold (rewind to position 0) without
/// freeing the allocation — a cheap O(1) restart for a fresh turn.
/// Rewind the resident qwen35 session to a fresh state, IN PLACE.
///
/// This used to be `take_from_loaded` → `reset` → `restore_into_loaded`, which
/// round-tripped the whole session through a parked snapshot just to zero it.
/// That was expensive and leaky: `take_from_loaded` allocates a
/// `[vocab_size] f32` logits tensor and memcpys the scratch logits into it,
/// `restore_into_loaded` memcpys them straight back and drops the tensor
/// **without freeing it** — `GpuTensor` has no `Drop` — so every reset orphaned
/// a device allocation. `steer_capture` resets twice per call, so it leaked two.
///
/// Doing it in place is equivalent and allocation-free. Field by field, against
/// the old path:
///
/// * `cursor.seq_pos = 0` and `conversation_tokens.clear()` — the old path moved
///   the cursor out with `mem::take`, reset it, and moved it back; net identical.
/// * `q35_active_prefilled_generated_suffix_len = 0` — the resident-slot half of
///   the snapshot's `prefilled_generated_suffix_len`.
/// * the DeltaNet memsets and `kv.compact_offset = 0` — the same buffers, which
///   travelled through the round trip untouched.
/// * `prefix_hash = None` in the old `reset` was a **no-op**: `take_from_loaded`
///   constructs the snapshot with `prefix_hash: None` in the first place, so
///   there was never a stale hash to clear. Nothing to port.
/// * the logits snapshot was copied out and straight back unchanged — pure
///   waste, and the leak.
///
/// The error surface shrinks on purpose. Of the old four failure modes, only
/// "missing decode state" is a real precondition; "missing scratch/logits", the
/// tensor alloc and the memcpy existed **solely** to serve the snapshot. Removing
/// the snapshot removes them, which is the point: a rewind should not be able to
/// fail on an allocation.
pub fn qwen35_reset_active_session(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
) -> Result<(), String> {
    if m.active.sequence_state.is_none() {
        return Err(
            "failed to reset qwen35 session: qwen35 session missing decode state".to_string(),
        );
    }
    // A fork's pages below its floor are shared: re-home them before writing
    // from position 0 again, or the next prefill overwrites a checkpoint.
    if let Some(state) = m.active.sequence_state.as_mut() {
        state
            .rewind_kv_to(gpu, 0)
            .map_err(|e| format!("failed to reset qwen35 session: re-home shared KV: {e}"))?;
    }
    // Disjoint fields of `m.active`: the cursor and the sequence state.
    m.active.cursor.seq_pos = 0;
    m.active.cursor.conversation_tokens.clear();
    m.active.q35_active_prefilled_generated_suffix_len = 0;
    if let Some(state) = m.active.sequence_state.as_mut() {
        if let Some(dn) = state.recurrent_as::<qwen35::DeltaNetState>() {
            for s in &dn.s_matrices {
                let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
            }
            for s in &dn.s_scales {
                let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
            }
            for s in &dn.conv_states {
                let _ = gpu.hip.memset(&s.buf, 0, s.buf.size());
            }
        }
        if let Some(kv) = state.kv_mut() {
            kv.compact_offset = 0;
        }
    }
    Ok(())
}

// ── Sequence-state arena dispatch ──────────────────────────────────────────
// The `sequence_state_arena_*` functions below are thin arch-agnostic wrappers:
// each selects the backend for the loaded arch and forwards to the matching
// `qwen35_*` session op (or the generic arena), so the request loop can manage
// session state without branching on `arch_id` at every call site.

/// Error unless the given arena backend supports `op` on this build — the guard
/// every `sequence_state_arena_*` wrapper calls before dispatching.
pub fn ensure_sequence_state_arena_backend_supported(
    arena_backend: SequenceStateArenaBackend,
    m: &LoadedModel,
    op: &str,
) -> Result<(), String> {
    arena_backend.require_supported(m.arch_id, m.pp, op)
}

/// Ceiling on resident request sessions before the oldest are evicted.
///
/// Shared by the qwen35 and LFM2 evictors — it used to be named `qwen35_*`,
/// which read as a family-specific limit being misapplied once the LFM2 path
/// started calling it.
///
/// Honours the scheduler's own `HIPFIRE_SCHED_RESIDENT_STATE_MAX` so there is
/// one knob, not two — `resident_state_limit` in `/health` reports the same
/// value. Reading the env directly avoids a `hipfire-scheduler` dependency here
/// for a single integer.
pub fn resident_session_limit_value() -> usize {
    resident_session_limit()
}

/// Which sessions to evict to get back to `limit`, oldest first.
///
/// Split out from [`qwen35_evict_sessions_over_limit`] so the choice is
/// testable without a GPU or a loaded model — the exclusions and the
/// how-many-to-take arithmetic are where this can go wrong, not the release.
///
/// `sessions` is `(session_id, allocation_epoch)`. The active session and the
/// legacy slot are never candidates: the first is in use, the second is the
/// fallback the model returns to after a release.
///
/// Family-agnostic on purpose. `QWEN35_LEGACY_SESSION_ID` and
/// `LFM2_LEGACY_SESSION_ID` are the same string, and every registry keys its
/// sessions by id with an `allocation_epoch`, so both families' evictors call
/// this one chooser rather than growing a second copy that drifts.
fn eviction_victims(sessions: &[(String, u64)], active: Option<&str>, limit: usize) -> Vec<String> {
    let candidates: Vec<SequenceStateEvictionCandidate> = sessions
        .iter()
        .filter(|(id, _)| id != QWEN35_LEGACY_SESSION_ID && active != Some(id.as_str()))
        .map(|(id, epoch)| SequenceStateEvictionCandidate {
            handle: SequenceStateHandle {
                id: id.clone(),
                kind: qwen35_state_handle_kind(id).to_string(),
                generation: *epoch,
            },
            // Not consulted: the selection is count-based, so costing each
            // session would add a descriptor walk per prefill for nothing.
            resident_bytes: 0,
            last_touched_ms: *epoch,
        })
        .collect();
    if candidates.len() <= limit {
        return Vec::new();
    }
    let over = candidates.len() - limit;
    // `target_bytes: 0` means "every candidate, oldest first" — reuse the tested
    // ordering (epoch, then bytes, then id/generation) rather than sorting here.
    select_lru_sequence_state_eviction_candidates(candidates, 0)
        .into_iter()
        .take(over)
        .map(|c| c.handle.id)
        .collect()
}

/// [`eviction_victims`] for qwen35, where two kinds of state share the registry
/// and need different budgets. Prefix checkpoints are a cache: `checkpoint_limit`
/// of them, oldest out first. Request sessions are live — every one belongs to a
/// request the server is still running, parking, or about to release — so they
/// get only `session_limit`, a leak guard for ones nothing releases (a prefill
/// error, an abandoned park). A single budget over both evicted live sessions
/// whenever a batch outgrew it: the sessions of the prefill groups already run
/// are not "in use" by the next group's call, and with 48+ sessions the shared
/// prefix checkpoint went too, so every session re-prefilled the whole prompt
/// (a 64-session, 8K-prefix batch took 53 minutes, then failed).
fn qwen35_eviction_victims(
    sessions: &[(String, u64)],
    active: Option<&str>,
    checkpoint_limit: usize,
    session_limit: usize,
) -> Vec<String> {
    let (checkpoints, requests): (Vec<_>, Vec<_>) = sessions
        .iter()
        .cloned()
        .partition(|(id, _)| id.starts_with("qwen35-checkpoint:"));
    let mut victims = eviction_victims(&checkpoints, active, checkpoint_limit);
    victims.extend(eviction_victims(&requests, active, session_limit));
    victims
}

/// Leak guard on resident qwen35 request sessions (see
/// [`qwen35_eviction_victims`]). Well above any batch the server forms
/// (`HIPFIRE_SERVER_PREFILL_BATCH_MAX`) plus the requests it parks.
fn resident_request_session_limit() -> usize {
    std::env::var("HIPFIRE_SCHED_RESIDENT_SESSION_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(256)
        .max(1)
}

fn resident_session_limit() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("HIPFIRE_SCHED_RESIDENT_STATE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            // For qwen35 this budgets prefix checkpoints only; request sessions
            // have their own leak guard (`resident_request_session_limit`). The
            // server indexes up to 16, but a prefill mints one per session before
            // the server releases what it drops, so the budget has to hold the
            // index plus a full batch (`HIPFIRE_SERVER_PREFILL_BATCH_MAX`, 64).
            .unwrap_or(96)
            .clamp(1, 256)
    })
}

/// Evict the oldest parked sessions until at most `limit` remain, freeing their
/// device memory. Returns how many were evicted.
///
/// One-shot requests release their own session, so in the steady state there is
/// nothing here to evict. This bounds the paths that *don't* release: a session
/// parked by cooperative preemption whose client never comes back, and the
/// prefill-error path that skips the release. Without it those accumulate with
/// nothing to stop them — `resident_state_limit` was reported but never
/// enforced anywhere.
///
/// Never evicts the active session or the legacy slot.
///
/// ponytail: ordered by `allocation_epoch` (creation), not last use — so this is
/// FIFO, which coincides with LRU exactly as long as nothing re-activates a
/// parked session. Nothing does today: no production caller sets a
/// `session_id`, so every session is created, used once and dropped. Give
/// `Qwen35RequestSessionState` a touch timestamp and feed that in instead the
/// moment multi-turn session reuse becomes reachable.
/// ponytail: sessions of a batch the server parked (preempted) are still
/// candidates — the daemon cannot see them. Have the server pass its parked ids
/// if a preemption ever stacks over the limit.
pub fn qwen35_evict_sessions_over_limit(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    limit: usize,
    in_use: &[&str],
) -> Result<usize, String> {
    if !is_qwen35_family_arch_id(m.arch_id) || m.pp != 1 {
        return Ok(0);
    }
    let active = m.q35_registry.active_session_id.clone();
    let sessions: Vec<(String, u64)> = m
        .q35_registry
        .sessions
        .iter()
        .filter(|(id, _)| !in_use.contains(&id.as_str()))
        .map(|(id, session)| (id.clone(), session.allocation_epoch))
        .collect();
    let victims = qwen35_eviction_victims(
        &sessions,
        active.as_deref(),
        limit,
        resident_request_session_limit(),
    );
    if victims.is_empty() {
        return Ok(0);
    }
    tracing::debug!(
        "evicting {} resident qwen35 session(s) over limit {}: {:?}",
        victims.len(),
        limit,
        victims
    );
    qwen35_release_sessions(m, gpu, &victims)
}

/// LFM2 sibling of [`qwen35_evict_sessions_over_limit`].
///
/// `SequenceStateAllocatorPolicy::for_backend` reports `LruCheckpoint` for
/// `BackendOwned` too, and `lfm2_generate_batch_prefill` parks a resident
/// session per request exactly as the qwen35 path does — but nothing enforced
/// the limit here, so `resident_state_limit` was advertised and unenforced for
/// this family (issue #385, seen on the sibling the original fix did not
/// reach). Same chooser, same limit knob, same safety-net semantics.
#[cfg(feature = "arch-lfm2moe")]
pub fn lfm2_evict_sessions_over_limit(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    limit: usize,
) -> Result<usize, String> {
    if m.arch_id != ARCH_ID_LFM2_MOE || m.pp != 1 {
        return Ok(0);
    }
    let active = m.lfm2_registry.active_session_id.clone();
    let sessions: Vec<(String, u64)> = m
        .lfm2_registry
        .sessions
        .iter()
        .map(|(id, session)| (id.clone(), session.allocation_epoch))
        .collect();
    let victims = eviction_victims(&sessions, active.as_deref(), limit);
    if victims.is_empty() {
        return Ok(0);
    }
    tracing::debug!(
        "evicting {} resident lfm2 session(s) over limit {}: {:?}",
        victims.len(),
        limit,
        victims
    );
    lfm2_release_sessions(m, gpu, &victims)
}

/// [`qwen35_evict_sessions_over_limit`] for a registered backend that owns its
/// sessions: prefix checkpoints (ids starting with `checkpoint_prefix`) get
/// `limit`, live request sessions the request leak guard. Never the active
/// session, the legacy slot, or `in_use`.
pub fn registered_evict_sessions_over_limit(
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    limit: usize,
    in_use: &[&str],
    checkpoint_prefix: &str,
) -> Result<usize, String> {
    let Some(s) = registered_sessions_ref(m) else {
        return Ok(0);
    };
    let mut active = None;
    let mut sessions: Vec<(String, u64)> = Vec::new();
    for d in s.state_page_descriptors() {
        if d.role == "active" {
            active = Some(d.session_id.clone());
        }
        if !in_use.contains(&d.session_id.as_str())
            && !sessions.iter().any(|(id, _)| *id == d.session_id)
        {
            sessions.push((d.session_id, d.allocation_epoch));
        }
    }
    let (checkpoints, requests): (Vec<_>, Vec<_>) = sessions
        .into_iter()
        .partition(|(id, _)| id.starts_with(checkpoint_prefix));
    let mut victims = eviction_victims(&checkpoints, active.as_deref(), limit);
    victims.extend(eviction_victims(
        &requests,
        active.as_deref(),
        resident_request_session_limit(),
    ));
    if victims.is_empty() {
        return Ok(0);
    }
    tracing::debug!(
        "evicting {} resident session(s) over limit {limit}: {victims:?}",
        victims.len()
    );
    registered_sessions(m)
        .expect("checked above")
        .release_sessions(gpu, &victims)
}

pub fn sequence_state_arena_resident_session_count(
    arena_backend: SequenceStateArenaBackend,
    m: &LoadedModel,
) -> usize {
    if let Some(s) = registered_sessions_ref(m) {
        return s.request_session_count();
    }
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_request_session_count(m),
        SequenceStateArenaBackend::BackendOwned => {
            #[cfg(feature = "arch-lfm2moe")]
            if m.arch_id == ARCH_ID_LFM2_MOE {
                let count = lfm2_request_session_count(m);
                if count > 0 {
                    return count;
                }
            }
            usize::from(!sequence_state_arena_page_descriptors(arena_backend, m).is_empty())
        }
        SequenceStateArenaBackend::Unsupported => 0,
    }
}

pub fn sequence_state_arena_page_descriptors(
    arena_backend: SequenceStateArenaBackend,
    m: &LoadedModel,
) -> Vec<SequenceStatePageDescriptor> {
    if let Some(s) = registered_sessions_ref(m) {
        return s.state_page_descriptors();
    }
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_state_page_descriptors(m),
        SequenceStateArenaBackend::BackendOwned => {
            #[cfg(feature = "arch-lfm2moe")]
            if m.arch_id == ARCH_ID_LFM2_MOE && lfm2_request_session_count(m) > 0 {
                return lfm2_session_page_descriptors(m);
            }
            backend_owned_state_page_descriptors(m)
        }
        SequenceStateArenaBackend::Unsupported => Vec::new(),
    }
}

pub fn sequence_state_arena_is_session_resident(
    arena_backend: SequenceStateArenaBackend,
    m: &LoadedModel,
    session_id: &str,
) -> bool {
    if let Some(s) = registered_sessions_ref(m) {
        return s
            .state_page_descriptors()
            .iter()
            .any(|d| d.session_id == session_id);
    }
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_session_resident(m, session_id),
        SequenceStateArenaBackend::BackendOwned => {
            #[cfg(feature = "arch-lfm2moe")]
            if m.arch_id == ARCH_ID_LFM2_MOE && lfm2_request_session_count(m) > 0 {
                return lfm2_session_resident(m, session_id);
            }
            session_id == backend_owned_session_id(m)
        }
        SequenceStateArenaBackend::Unsupported => false,
    }
}

pub fn sequence_state_arena_release_sessions(
    arena_backend: SequenceStateArenaBackend,
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_ids: &[String],
) -> Result<usize, String> {
    if let Some(s) = registered_sessions(m) {
        return s.release_sessions(gpu, session_ids);
    }
    #[cfg(feature = "arch-lfm2moe")]
    if arena_backend == SequenceStateArenaBackend::BackendOwned && m.arch_id == ARCH_ID_LFM2_MOE {
        return lfm2_release_sessions(m, gpu, session_ids);
    }
    ensure_sequence_state_arena_backend_supported(arena_backend, m, "release_sessions")?;
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_release_sessions(m, gpu, session_ids),
        SequenceStateArenaBackend::BackendOwned => {
            unreachable!("backend-owned arena rejected above")
        }
        SequenceStateArenaBackend::Unsupported => unreachable!("unsupported arena rejected above"),
    }
}

pub fn sequence_state_arena_activate_session(
    arena_backend: SequenceStateArenaBackend,
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session_id: &str,
) -> Result<bool, String> {
    if let Some(s) = registered_sessions(m) {
        return s.activate_session(gpu, session_id);
    }
    ensure_sequence_state_arena_backend_supported(arena_backend, m, "activate_session")?;
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_activate_session(m, gpu, session_id),
        SequenceStateArenaBackend::BackendOwned => {
            unreachable!("backend-owned arena rejected above")
        }
        SequenceStateArenaBackend::Unsupported => unreachable!("unsupported arena rejected above"),
    }
}

pub fn sequence_state_arena_reset_active_session(
    arena_backend: SequenceStateArenaBackend,
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
) -> Result<(), String> {
    if let Some(s) = registered_sessions(m) {
        return s.reset_active_session(gpu);
    }
    ensure_sequence_state_arena_backend_supported(arena_backend, m, "reset_active_session")?;
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_reset_active_session(m, gpu),
        SequenceStateArenaBackend::BackendOwned => {
            unreachable!("backend-owned arena rejected above")
        }
        SequenceStateArenaBackend::Unsupported => unreachable!("unsupported arena rejected above"),
    }
}

pub fn sequence_state_arena_active_logical_position(
    arena_backend: SequenceStateArenaBackend,
    m: &LoadedModel,
) -> Result<usize, String> {
    if let Some(s) = registered_sessions_ref(m) {
        return s.active_logical_position();
    }
    ensure_sequence_state_arena_backend_supported(arena_backend, m, "active_logical_position")?;
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_active_logical_position(m),
        SequenceStateArenaBackend::BackendOwned => {
            unreachable!("backend-owned arena rejected above")
        }
        SequenceStateArenaBackend::Unsupported => unreachable!("unsupported arena rejected above"),
    }
}

pub fn sequence_state_arena_fork_session_state(
    arena_backend: SequenceStateArenaBackend,
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateForkRequest<'_>,
) -> Result<(), String> {
    if let Some(s) = registered_sessions(m) {
        return s.fork_session_state(gpu, request);
    }
    #[cfg(feature = "arch-lfm2moe")]
    if arena_backend == SequenceStateArenaBackend::BackendOwned && m.arch_id == ARCH_ID_LFM2_MOE {
        return lfm2_fork_session_state(m, gpu, request);
    }
    ensure_sequence_state_arena_backend_supported(arena_backend, m, "fork_session_state")?;
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => qwen35_fork_session_state(m, gpu, request),
        SequenceStateArenaBackend::BackendOwned => {
            unreachable!("backend-owned arena rejected above")
        }
        SequenceStateArenaBackend::Unsupported => unreachable!("unsupported arena rejected above"),
    }
}

pub fn sequence_state_arena_checkpoint_session_state(
    arena_backend: SequenceStateArenaBackend,
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    request: SequenceStateCheckpointRequest<'_>,
) -> Result<(), String> {
    if let Some(s) = registered_sessions(m) {
        return s.checkpoint_session_state(gpu, request);
    }
    #[cfg(feature = "arch-lfm2moe")]
    if arena_backend == SequenceStateArenaBackend::BackendOwned && m.arch_id == ARCH_ID_LFM2_MOE {
        return lfm2_checkpoint_session_state(m, gpu, request);
    }
    ensure_sequence_state_arena_backend_supported(arena_backend, m, "checkpoint_session_state")?;
    match arena_backend {
        SequenceStateArenaBackend::Qwen35Wrapped => {
            qwen35_checkpoint_session_state(m, gpu, request)
        }
        SequenceStateArenaBackend::BackendOwned => {
            unreachable!("backend-owned arena rejected above")
        }
        SequenceStateArenaBackend::Unsupported => unreachable!("unsupported arena rejected above"),
    }
}

/// Restore a session into the active slot, emitting a protocol error event
/// (rather than panicking) if the restore fails.
pub fn qwen35_restore_or_error(
    stdout: &mut dyn std::io::Write,
    id: &str,
    m: &mut LoadedModel,
    gpu: &mut hipfire_rdna::Gpu,
    session: Qwen35RequestSessionState,
) {
    if let Err(e) = session.restore_into_loaded(m, gpu) {
        write_error(
            stdout,
            id,
            &format!("failed to restore qwen35 request session: {e}"),
        );
    }
}

fn session_op_unsupported(arch_id: u32, op: &str) -> String {
    format!("{op}: rich session protocol unsupported for arch_id={arch_id} (qwen35/lfm2 only)")
}

/// The arch's default ("legacy") session id used when a generate request omits an
/// explicit `session_id`. qwen35 and lfm2 use different legacy ids; returns the
/// qwen35 legacy id as a harmless default for other arches (callers gate on
/// session support before using it). Lets the daemon resolve the default without
/// an `if is_qwen35 {} else if is_lfm2 {}` branch at the call site.
pub fn loaded_model_default_session_id(m: &LoadedModel) -> &'static str {
    #[cfg(feature = "arch-lfm2moe")]
    if m.arch_id == ARCH_ID_LFM2_MOE {
        return LFM2_LEGACY_SESSION_ID;
    }
    let _ = m;
    QWEN35_LEGACY_SESSION_ID
}

/// C0 of the SessionServingBackend hoist
/// (docs/plans/2026-06-29-session-serving-backend.md): the rich session protocol
/// implemented on `LoadedModel`, dispatching by `arch_id` to the existing per-arch
/// `qwen35_*` / `lfm2_*` functions. This gives the daemon ONE
/// `&mut dyn SessionServingBackend` session-op surface — collapsing the
/// `if is_qwen35 {} else if is_lfm2 {}` ladder at the call sites (S4) — without
/// relocating session state off the single resident slot. The per-arch backend
/// impls + state relocation land with the per-session-slot restructure
/// (docs/plans/2026-06-29-concurrent-session-execution.md, C1+).
impl SessionServingBackend for LoadedModel {
    fn state_arena_backend(&self) -> SequenceStateArenaBackend {
        loaded_model_state_arena_backend(self)
    }

    fn state_page_descriptors(&self) -> Vec<SequenceStatePageDescriptor> {
        sequence_state_arena_page_descriptors(loaded_model_state_arena_backend(self), self)
    }

    fn request_session_count(&self) -> usize {
        if let Some(s) = registered_sessions_ref(self) {
            return s.request_session_count();
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_request_session_count(self);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_request_session_count(self);
        }
        0
    }

    fn active_logical_position(&self) -> Result<usize, String> {
        if let Some(s) = registered_sessions_ref(self) {
            return s.active_logical_position();
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_active_logical_position(self);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_active_logical_position(self);
        }
        Err(session_op_unsupported(
            self.arch_id,
            "active_logical_position",
        ))
    }

    fn activate_session(
        &mut self,
        gpu: &mut hipfire_rdna::Gpu,
        session_id: &str,
    ) -> Result<bool, String> {
        if let Some(s) = registered_sessions(self) {
            return s.activate_session(gpu, session_id);
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_activate_session(self, gpu, session_id);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_activate_session(self, gpu, session_id);
        }
        Err(session_op_unsupported(self.arch_id, "activate_session"))
    }

    fn save_active_session(&mut self, gpu: &mut hipfire_rdna::Gpu) -> Result<(), String> {
        if let Some(s) = registered_sessions(self) {
            return s.save_active_session(gpu);
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_save_active_session(self, gpu);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            // lfm2 save is GPU-free (host-side cursor snapshot).
            return lfm2_save_active_session(self);
        }
        Err(session_op_unsupported(self.arch_id, "save_active_session"))
    }

    fn reset_active_session(&mut self, gpu: &mut hipfire_rdna::Gpu) -> Result<(), String> {
        if let Some(s) = registered_sessions(self) {
            return s.reset_active_session(gpu);
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_reset_active_session(self, gpu);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_reset_active_session(self, gpu);
        }
        Err(session_op_unsupported(self.arch_id, "reset_active_session"))
    }

    fn release_sessions(
        &mut self,
        gpu: &mut hipfire_rdna::Gpu,
        session_ids: &[String],
    ) -> Result<usize, String> {
        if let Some(s) = registered_sessions(self) {
            return s.release_sessions(gpu, session_ids);
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_release_sessions(self, gpu, session_ids);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_release_sessions(self, gpu, session_ids);
        }
        Err(session_op_unsupported(self.arch_id, "release_sessions"))
    }

    fn fork_session_state(
        &mut self,
        gpu: &mut hipfire_rdna::Gpu,
        request: SequenceStateForkRequest<'_>,
    ) -> Result<(), String> {
        if let Some(s) = registered_sessions(self) {
            return s.fork_session_state(gpu, request);
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_fork_session_state(self, gpu, request);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_fork_session_state(self, gpu, request);
        }
        Err(session_op_unsupported(self.arch_id, "fork_session_state"))
    }

    fn checkpoint_session_state(
        &mut self,
        gpu: &mut hipfire_rdna::Gpu,
        request: SequenceStateCheckpointRequest<'_>,
    ) -> Result<(), String> {
        if let Some(s) = registered_sessions(self) {
            return s.checkpoint_session_state(gpu, request);
        }
        if is_qwen35_family_arch_id(self.arch_id) {
            return qwen35_checkpoint_session_state(self, gpu, request);
        }
        #[cfg(feature = "arch-lfm2moe")]
        if self.arch_id == ARCH_ID_LFM2_MOE {
            return lfm2_checkpoint_session_state(self, gpu, request);
        }
        Err(session_op_unsupported(
            self.arch_id,
            "checkpoint_session_state",
        ))
    }
}

#[cfg(test)]
mod eviction_tests {
    // A logits row the pool put in a larger buffer copies into and out of an
    // exact-size snapshot: the copy is the row, not the buffer. Copying the larger
    // buffer's capacity read past the snapshot -- the first-prefill panic.
    #[test]
    #[ignore = "needs a GPU"]
    fn a_logits_row_copies_whatever_buffer_the_pool_gave_it() {
        use hipfire_rdna::{DType, Gpu};
        let mut gpu = Gpu::init().expect("Gpu::init");
        const VOCAB: usize = 248_320;
        // Leave a larger free buffer in the bucket a [VOCAB] F32 row falls in.
        let roomy = gpu.alloc_tensor(&[VOCAB + 10_000], DType::F32).unwrap();
        gpu.free_tensor(roomy).unwrap();
        let scratch = gpu.alloc_tensor(&[VOCAB], DType::F32).unwrap();
        let snapshot = gpu.alloc_tensor(&[VOCAB], DType::F32).unwrap();
        assert!(
            scratch.buf.size() > snapshot.buf.size(),
            "precondition: the scratch got the roomier pooled buffer ({} vs {})",
            scratch.buf.size(),
            snapshot.buf.size()
        );
        super::copy_logits(&gpu, &snapshot, &scratch).expect("save");
        super::copy_logits(&gpu, &scratch, &snapshot).expect("restore");
        gpu.free_tensor(scratch).unwrap();
        gpu.free_tensor(snapshot).unwrap();
    }

    use super::{
        eviction_victims, qwen35_eviction_victims, LFM2_LEGACY_SESSION_ID, QWEN35_LEGACY_SESSION_ID,
    };

    #[test]
    fn live_request_sessions_are_not_evicted_to_make_room_for_checkpoints() {
        // 40 live request sessions and 3 checkpoints, checkpoint budget 2: only
        // the oldest checkpoint goes. The live sessions are under their guard.
        let mut sessions: Vec<(String, u64)> =
            (0..40).map(|i| (format!("req-{i}"), 100 + i)).collect();
        for (i, epoch) in [(0, 5u64), (1, 50), (2, 200)] {
            sessions.push((format!("qwen35-checkpoint:b:{i}"), epoch));
        }
        assert_eq!(
            qwen35_eviction_victims(&sessions, None, 2, 256),
            vec!["qwen35-checkpoint:b:0".to_string()]
        );
        // The leak guard still bounds request sessions, oldest first.
        assert_eq!(
            qwen35_eviction_victims(&sessions, None, 8, 38),
            vec!["req-0".to_string(), "req-1".to_string()]
        );
    }

    fn s(id: &str, epoch: u64) -> (String, u64) {
        (id.to_string(), epoch)
    }

    #[test]
    fn nothing_is_evicted_at_or_under_the_limit() {
        let sessions = vec![s("a", 1), s("b", 2)];
        assert!(eviction_victims(&sessions, None, 2).is_empty());
        assert!(eviction_victims(&sessions, None, 8).is_empty());
        assert!(eviction_victims(&[], None, 8).is_empty());
    }

    #[test]
    fn evicts_only_the_overflow_oldest_first() {
        // Deliberately out of insertion order: the epoch decides, not the order
        // the registry happened to yield.
        let sessions = vec![s("newest", 40), s("oldest", 10), s("mid", 20), s("new", 30)];
        assert_eq!(
            eviction_victims(&sessions, None, 2),
            vec!["oldest".to_string(), "mid".to_string()],
            "exactly the two oldest, leaving the limit resident"
        );
    }

    #[test]
    fn both_families_legacy_slots_are_the_same_excluded_id() {
        // `eviction_victims` is shared by the qwen35 and lfm2 evictors and
        // excludes the legacy slot by comparing against QWEN35_LEGACY_SESSION_ID
        // alone. That is only safe while the two constants are the same string —
        // give LFM2 its own id and the shared chooser silently starts evicting
        // the slot LFM2 falls back to after a release.
        assert_eq!(
            LFM2_LEGACY_SESSION_ID, QWEN35_LEGACY_SESSION_ID,
            "the shared chooser excludes one legacy id; teach it both before \
             these diverge"
        );
        let sessions = vec![
            s(LFM2_LEGACY_SESSION_ID, 1),
            s("a", 2),
            s("b", 3),
            s("c", 4),
        ];
        let victims = eviction_victims(&sessions, None, 1);
        assert_eq!(victims, vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn the_active_session_is_never_evicted_even_when_oldest() {
        let sessions = vec![s("active", 1), s("b", 2), s("c", 3)];
        // 'active' is excluded from the candidate set entirely, so only b and c
        // can be chosen and only one is over a limit of 1.
        assert_eq!(
            eviction_victims(&sessions, Some("active"), 1),
            vec!["b".to_string()]
        );
    }

    #[test]
    fn the_legacy_slot_is_never_evicted() {
        // The legacy session is what a release falls back to; evicting it would
        // free state the model is about to re-activate.
        let sessions = vec![s(QWEN35_LEGACY_SESSION_ID, 1), s("b", 2), s("c", 3)];
        let victims = eviction_victims(&sessions, None, 1);
        assert!(
            !victims.iter().any(|v| v == QWEN35_LEGACY_SESSION_ID),
            "legacy slot must never be a victim, got {victims:?}"
        );
        assert_eq!(victims, vec!["b".to_string()]);
    }

    #[test]
    fn a_limit_of_zero_evicts_every_eligible_session() {
        let sessions = vec![s("a", 1), s(QWEN35_LEGACY_SESSION_ID, 2), s("c", 3)];
        let victims = eviction_victims(&sessions, None, 0);
        assert_eq!(victims, vec!["a".to_string(), "c".to_string()]);
    }
}
