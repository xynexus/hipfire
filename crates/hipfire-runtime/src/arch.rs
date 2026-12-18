// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! The bring-up contract for a hipfire architecture. Implement this
//! trait in your arch crate (e.g. `hipfire-arch-qwen35`) to plug a
//! model into the runtime. Generation, sampling, eviction, spec
//! decode, paging, prompt framing, and EOS filtering all live in
//! the runtime crate; the arch contributes only the model-specific
//! pieces.
//!
//! Default impls cover the Qwen3.5 family conventions. Override only
//! what diverges for your arch.
//!
//! # Worked examples
//!
//! - `crates/hipfire-arch-template/` — minimum-viable stub, ~50 lines of
//!   trait-impl with explanatory comments. Copy-paste this directory
//!   as a starting point for a new arch.
//! - `crates/hipfire-arch-qwen35/src/arch.rs` — full production impl
//!   for the Qwen3.5 hybrid DeltaNet + MoE family. Read this for the
//!   bar: how `config_from_hfq` walks the JSON metadata, how
//!   `load_weights` drives the weight pager, how `new_state` allocates
//!   GPU scratch.
//! - `crates/hipfire-arch-llama/src/arch.rs` — second impl, dense
//!   LLaMA / Mistral / plain-Qwen3 family. Demonstrates the trait at
//!   facade-stage (forward body still in `hipfire-runtime::llama`,
//!   PR 14 will physically split).
//!
//! # Why forward isn't on the trait
//!
//! Forward-pass dispatch is intentionally NOT routed through this
//! trait. Reasons:
//!   1. Forward signatures vary heavily across arches (number of
//!      buffers, KV layout, hybrid-vs-dense paths, vision conditioning,
//!      MoE expert management). Forcing one trait shape would either
//!      bloat the contract or hide essential parameters behind opaque
//!      slots.
//!   2. Forward dispatch is hot-path. Static dispatch via concrete-type
//!      function calls keeps the call graph fully inlinable; dyn-trait
//!      dispatch in the inner loop costs measurable tok/s on small
//!      models.
//!   3. The trait's job is BRING-UP scaffolding (load → instantiate →
//!      generation-loop wiring), not runtime polymorphism. Once an arch
//!      is loaded, the daemon/CLI knows the concrete type at compile
//!      time.

use crate::hfq::HfqFile;
use crate::tool_call::{Gemma4OutputEvent, Gemma4OutputState};
use hipfire_generate::eos_filter::{EosFilter, EosFilterConfig, FilterAction};
use hipfire_rdna::{Gpu, GpuTensor};
use hipfire_state::{
    SequenceStateArenaBackend, SequenceStateCheckpointRequest, SequenceStateForkRequest,
    SequenceStatePageDescriptor,
};
use std::time::Instant;

/// Bring-up contract for a hipfire architecture.
///
/// Implementors live in their own arch crate (`hipfire-arch-<name>`)
/// and provide the three required types (Config / Weights / State)
/// plus five required methods. The four optional override hooks let
/// an arch deviate from Qwen3.5 family defaults without growing a
/// per-`arch_id` `match` ladder in the daemon.
///
/// # Required: associated types
///
/// - `Config` — model-shape constants parsed from HFQ metadata.
///   Cheap to clone, sent across threads. Example: `Qwen35Config`
///   in `hipfire-arch-qwen35` carries dim, n_layers, head counts,
///   MoE topology, RoPE params.
/// - `Weights` — GPU-resident model weights. Owns `WeightTensor`
///   handles plus any host-side metadata for the weight pager.
/// - `State` — GPU-resident per-decode scratch (KV cache, attention
///   workspace, recurrent state for hybrid archs).
///
/// # Required: methods
///
/// See per-method docs below.
///
/// # Optional: override hooks
///
/// `loop_guard_overrides`, `sampler_overrides`, `prompt_frame_overrides`,
/// `eos_filter_overrides`. Default impls match Qwen3.5 conventions.
/// Override per-arch when the arch's prompt format / sampling
/// requirements / end-of-turn markers diverge.
pub trait Architecture: Send + 'static {
    type Weights;
    type State;
    type Config: Clone + Send + 'static;

    /// Canonical arch_id marker for this family. Existing IDs:
    /// 0 = LLaMA / Mistral, 1 = plain Qwen3 / Qwen2,
    /// 5 = Qwen3.5 dense, 6 = Qwen3.5/3.6 MoE.
    ///
    /// The actual id loaded at runtime is `HfqFile::arch_id` and may
    /// differ from this canonical marker for families that span
    /// multiple ids (e.g. `Llama::arch_id() == 0` but covers both 0
    /// and 1; the dense-vs-Qwen3-norm distinction is read off the HFQ
    /// metadata inside `config_from_hfq`).
    fn arch_id() -> u32;

    /// Human-readable arch tag for logs and CLI dispatch (e.g. `"qwen35"`,
    /// `"llama"`).
    fn name() -> &'static str;

    /// Parse model-shape constants out of `hfq.metadata_json`.
    ///
    /// Returns a typed `Config` or an error string. Implementations
    /// generally use `serde_json` to walk the metadata blob and branch
    /// on `hfq.arch_id` for variants within the family (e.g. dense vs
    /// MoE, with-vs-without DeltaNet).
    ///
    /// # Worked example: Qwen3.5
    ///
    /// `hipfire_arch_qwen35::qwen35::config_from_hfq` parses the
    /// metadata, branches `arch_id == 5` (dense) vs `arch_id == 6`
    /// (MoE) for expert-count fields, fills defaults for missing
    /// keys (e.g. `partial_rotary_factor`), and returns a
    /// `Qwen35Config` with the full per-layer shape.
    fn config_from_hfq(hfq: &HfqFile) -> Result<Self::Config, String>;

    /// Load model weights from an HFQ file into GPU memory.
    ///
    /// PR 8 note: signature changed from `&mut HfqFile` (PR 7
    /// scaffold) to `&HfqFile`. The mmap-backed HfqFile is read-only
    /// at the syscall level and Qwen35::load_weights only reads
    /// tensor data. Weight-pager state mutations happen on the
    /// returned Weights object via interior mutability
    /// (`RefCell<WeightPager>`), not on the file.
    ///
    /// # Worked example: Qwen3.5
    ///
    /// `hipfire_arch_qwen35::qwen35::load_weights` walks every layer's
    /// QKV / output / FFN / norm tensors, hands each to
    /// `WeightTensor::from_hfq_tensor` (which dispatches on the
    /// HFQ quant_type to upload Q4F16G64 / F16 / F32 to GPU), and
    /// assembles per-layer `LayerWeights` arrays. The weight pager
    /// (lazy load + LRU eviction for >VRAM models) is wired through
    /// `WeightTensor` and is not arch-specific.
    fn load_weights(
        hfq: &mut HfqFile,
        cfg: &Self::Config,
        gpu: &mut Gpu,
    ) -> Result<Self::Weights, String>;

    /// Allocate per-decode GPU scratch for this arch.
    ///
    /// Returns the `State` object the daemon's generation loop holds
    /// for the lifetime of a session. Sized by `cfg`.
    ///
    /// # Worked examples
    ///
    /// - Hybrid LA + FA (`DeltaNetState::new` in
    ///   `hipfire-arch-qwen35`) — KV cache for FA layers, recurrent
    ///   state buffers for DeltaNet (LA) layers, plus shared
    ///   attention scratch.
    /// - Dense FA-only (`ForwardScratch::new` in
    ///   `hipfire-runtime::llama`) — KV cache plus attention
    ///   workspace; no recurrent state.
    fn new_state(gpu: &mut Gpu, cfg: &Self::Config) -> Result<Self::State, String>;

    // Forward pass shapes are arch-specific; declare the surface but
    // don't constrain types in this trait — concrete arch crates
    // expose their own typed forward methods. The runtime's generic
    // generation loop holds an `impl Architecture`-bound model and
    // uses arch crate-specific call sites.
    //
    // Future PRs may tighten the forward signatures once we see what
    // the qwen35 / qwen35-vl / llama splits actually need. For PR 7
    // the trait is intentionally minimal — just enough scaffolding for
    // a canary arch crate to implement and the runtime to type-check.

    /// Override loop-guard config for this arch. Default is None on
    /// every field, falling back to runtime/env defaults.
    ///
    /// Override when a base or instruct-tuned model legitimately
    /// emits short repeating sequences (e.g. structured output, code
    /// boilerplate) that the default n-gram threshold would falsely
    /// flag. See `LoopGuardOverrides` for fields.
    fn loop_guard_overrides(_cfg: &Self::Config) -> LoopGuardOverrides {
        LoopGuardOverrides::default()
    }

    /// Override sampler config for this arch. Default is empty on
    /// `blocked_tokens`, None on `repeat_penalty`.
    ///
    /// Override to add arch-specific blocked tokens (e.g. a special
    /// `<tool_call>` opener that the model emits in attractor loops)
    /// or to set a per-arch default `repeat_penalty`.
    fn sampler_overrides(_cfg: &Self::Config) -> SamplerOverrides {
        SamplerOverrides::default()
    }

    /// Override prompt framing for this arch. Default assumes ChatML
    /// (`<|im_start|>` / `<|im_end|>` markers).
    ///
    /// Override `raw: Some(true)` for a non-ChatML completion model.
    fn prompt_frame_overrides(_cfg: &Self::Config) -> PromptFrameOverrides {
        PromptFrameOverrides::default()
    }

    /// Override EOS handling for this arch. Default uses ChatML
    /// `<|im_end|>` plus the `<think>` strip policy from runtime.
    ///
    /// Override to add arch-specific stop sequences (e.g. Gemma's
    /// `<end_of_turn>`) and matching `holdback_prefixes` so the
    /// stream doesn't leak the marker bytes to the visible output.
    fn eos_filter_overrides(_cfg: &Self::Config) -> EosFilterOverrides {
        EosFilterOverrides::default()
    }
}

/// Per-arch overrides for the loop-guard n-gram blocker.
///
/// The generation loop guard (`hipfire_generate::loop_guard`) detects
/// repeated n-grams in the recent decode window and blocks the
/// repeating token before sampler draws it. Defaults come from env
/// (`HIPFIRE_NGRAM_THRESHOLD`, `HIPFIRE_NGRAM_WINDOW`); per-arch
/// overrides take precedence.
#[derive(Debug, Clone, Default)]
pub struct LoopGuardOverrides {
    /// If `Some`, replace the env-derived n-gram threshold (count of
    /// repeats before block fires). Lower = more aggressive blocking.
    pub ngram_threshold: Option<usize>,
    /// If `Some`, replace the env-derived window length (recent-token
    /// span the n-gram detector scans).
    pub ngram_window: Option<usize>,
}

/// Per-arch overrides for the sampler.
///
/// `hipfire-generate` owns sampler policy. `hipfire_runtime::sampler` owns
/// top-p / top-k / repeat-penalty execution mechanics. Per-arch overrides add
/// to (don't replace) the runtime config.
#[derive(Debug, Clone, Default)]
pub struct SamplerOverrides {
    /// Checkpoint-recommended temperature used when the request leaves it unset.
    pub temperature: Option<f32>,
    /// Checkpoint-recommended nucleus cutoff used when the request leaves it unset.
    pub top_p: Option<f32>,
    /// Checkpoint-recommended candidate cutoff used when the request leaves it unset.
    pub top_k: Option<usize>,
    /// Tokens to add to `SamplerConfig::blocked_tokens` for this arch
    /// (e.g. arch-specific `<tool_call>` opener IDs that the model
    /// emits in attractor loops). Appended to the runtime list, not
    /// replacing it.
    pub blocked_tokens: Vec<u32>,
    /// If `Some`, override the repeat penalty for this arch. Use
    /// sparingly — `1.05` is the user-validated default floor; values
    /// >1.3 cause MQ4/MQ6 gibberish at low temperature.
    pub repeat_penalty: Option<f32>,
}

/// Per-arch overrides for prompt framing.
///
/// `hipfire-prompt` owns the `<|im_start|>` / `<|im_end|>`
/// scaffolding plus `<think>` injection for thinking-mode models.
#[derive(Debug, Clone, Default)]
pub struct PromptFrameOverrides {
    /// If `Some`, override the assistant prefix scheme. `Some(true)`
    /// disables ChatML framing entirely (raw completion, no
    /// `<|im_start|>assistant`); `Some(false)` forces ChatML even if
    /// the runtime would otherwise auto-detect raw.
    pub raw: Option<bool>,
}

/// Per-arch overrides for EOS / end-of-turn filtering.
///
/// `hipfire_generate::eos_filter` owns visible-stream EOS detection.
/// The default implementation handles ChatML `<|im_end|>` plus
/// `<think>` strip; per-arch overrides extend to additional markers.
#[derive(Debug, Clone, Default)]
pub struct EosFilterOverrides {
    /// Byte sequences that signal end-of-turn for this arch. Streaming
    /// stops (and the marker is not emitted) when the decoded byte
    /// stream contains any sequence here.
    /// Example: a profile whose terminators share a textual prefix.
    pub stop_at: Vec<Vec<u8>>,
    /// Byte prefixes the streamer holds back until disambiguated.
    /// Required so a partial decode of a `stop_at` marker doesn't leak
    /// its initial bytes (e.g. holding back `<end_` until we see
    /// either `<end_of_turn>` to stop or `<end_of_something_else>` to
    /// flush).
    pub holdback_prefixes: Vec<Vec<u8>>,
    /// If `Some`, override whether to strip `<think>...</think>` blocks
    /// from the visible stream. Default is on for thinking-mode arches.
    pub strip_think: Option<bool>,
}

// ── Serving seam (de-qwen-ification) ────────────────────────────────
// See docs/plans/2026-06-19-daemon-family-seam.md. The daemon's per-arch
// `generate_*` functions and the `LoadedModel` Option-soup are being
// migrated behind an object-safe serving trait so new families integrate
// without editing the 18k-line daemon at ~1000 sites.
//
// P0 (this): `ArchCaps` + `SimpleAr` — the stable keystone a new dense
// arch implements. The full `ServingBackend` boxed trait + `GenerateCtx`
// land in P2, once the daemon extraction pins the exact context surface.

/// Optional fast-path capabilities a serving backend advertises.
///
/// The daemon checks these instead of branching on `arch_id` (e.g.
/// `if caps.dflash { ... }` rather than `if is_qwen35_family_arch_id(id) { ... }`).
/// A backend that lacks a path leaves the flag `false` and the daemon falls
/// back to the plain autoregressive loop ([`SimpleAr`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArchCaps {
    /// DDTree / DFlash speculative decode (draft + tree verify).
    pub dflash: bool,
    /// Multi-token-prediction head (e.g. DeepSeek V4, qwen35 MTP).
    pub mtp: bool,
    /// Pipeline-parallel multi-GPU serving (`pp > 1`).
    pub pipeline_parallel: bool,
    /// Grouped-MoE batched prefill/decode fast path.
    pub grouped_moe_batch: bool,
    /// Vision conditioning (image tokens spliced into the decoder input).
    pub vision: bool,
    /// Paged KV cache (block-table allocator) rather than a flat buffer.
    pub paged_kv: bool,
}

/// Plain autoregressive serving surface.
///
/// A dense, full-attention-only family (gemma3 text, llama, plain qwen2)
/// implements **only** this; the daemon drives the shared
/// prefill → sample → stream → decode_step loop (sampler, EOS filter,
/// loop-guard, penalties all stay daemon-side and are reused by every arch).
/// Families with a bespoke loop (qwen35 DFlash/MTP, deepseek4 MTP, VL splice)
/// override the full serving entry point instead (P2's `ServingBackend`).
///
/// Object-safe by construction: methods take `&mut self`, `&mut Gpu`, slices
/// and scalars, and hand back the logits tensor by reference for the daemon's
/// sampler — no associated types, no generics, no `Self`-by-value. So the
/// daemon can hold `Box<dyn SimpleAr>`.
///
/// The dyn boundary here is **coarse** — one virtual call per prefill and per
/// decode step (i.e. per token), not per layer. The per-layer forward stays
/// monomorphized inside the implementor, so this does not reintroduce the
/// inner-loop dyn cost the [`Architecture`] docs warn about.
pub trait SimpleAr {
    /// Run the prompt through the model, populating the KV cache and leaving
    /// the final-position logits available via [`SimpleAr::logits`]. `tokens`
    /// is the full prompt (already framed/templated by the daemon).
    fn prefill(&mut self, gpu: &mut Gpu, tokens: &[u32]) -> Result<(), String>;

    /// Advance one autoregressive step: feed `token` at absolute position
    /// `pos`, updating the KV cache and refreshing [`SimpleAr::logits`].
    fn decode_step(&mut self, gpu: &mut Gpu, token: u32, pos: usize) -> Result<(), String>;

    /// The most recent step's logits (`[vocab_size]`), for the daemon sampler.
    fn logits(&self) -> &GpuTensor;

    /// Vocabulary length (logits width), so the daemon sizes its sampler.
    fn vocab_size(&self) -> usize;
}

/// Why a serving run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StopReason {
    /// Hit the model's EOS / end-of-turn token.
    #[default]
    Eos,
    /// Reached `GenerateCtx::max_tokens`.
    MaxTokens,
    /// Matched a `GenerateCtx::stop_sequences` entry.
    StopSequence,
    /// The caller asked for this request to stop (`abort` / `force_answer`).
    Aborted,
}

/// Result of a [`ServingBackend::serve`] run.
#[derive(Debug, Clone, Copy, Default)]
pub struct ServeOutcome {
    pub prompt_tokens: usize,
    pub tokens_generated: usize,
    pub stop_reason: StopReason,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
}

/// Optional timing data measured by the caller before entering
/// [`decode_loop_with_timing`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeLoopTiming {
    pub prefill_ms: Option<f64>,
}

/// Serving-infra parameters the daemon owns and hands to a backend's `serve`
/// loop — the decoupled, object-safe replacement for `generate()`'s 28-arg
/// surface. **Prompt framing is done daemon-side before `serve`** (chat
/// template, think-mode, tools, system prompt all resolved into `prompt`), so
/// those daemon/prompt types stay out of this ctx. Per-arch fast-path state
/// (pflash/MTP/drafter) is NOT here either — it lives in the backend, gated by
/// [`ArchCaps`]. Visible tokens stream to `sink`.
pub struct GenerateCtx<'a> {
    /// Request id (echoed in streamed events).
    pub id: &'a str,
    /// The fully-framed prompt text (post chat-template / think-mode).
    pub prompt: &'a str,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_tokens: usize,
    pub repeat_penalty: f32,
    pub repeat_window: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub max_think_tokens: usize,
    /// Visible-stream stop sequences (in addition to EOS).
    pub stop_sequences: &'a [String],
    /// OpenAI `ignore_eos`: EOS / terminator tokens are decoded and emitted as
    /// text instead of stopping, and the single-token attractor stop is off, so
    /// the reply runs to `max_tokens` (or a `stop_sequences` match).
    pub ignore_eos: bool,
    /// Prefixes held by the shared EOS filter until a possible stop marker is
    /// disambiguated across token/UTF-8 boundaries.
    pub output_holdback_prefixes: &'a [Vec<u8>],
    /// Whether the shared legacy `<think>` filter is active. Native channel
    /// grammars use `output_protocol` instead.
    pub strip_think: bool,
    pub output_protocol: OutputProtocol,
    /// Raw encoded image bytes for a multimodal request — one entry per image,
    /// in prompt order (empty for a text-only request). A video is decoded to a
    /// stack of frames upstream, each frame appearing here as one image. The
    /// backend decodes + preprocesses each; the `caps().vision` flag says whether
    /// a backend can consume them.
    pub images: &'a [&'a [u8]],
    /// Visible-token streaming sink (the daemon's JSONL stdout writer).
    pub sink: &'a mut dyn std::io::Write,
}

/// Text marking where one [`GenerateCtx::images`] entry sits in a vision prompt
/// (the HF processor convention). The serving layer prepends one per image to
/// the user turn; the backend expands each into its own token layout.
pub const IMAGE_PLACEHOLDER: &str = "<image>";

/// Object-safe serving handle the daemon holds per loaded model
/// (`Box<dyn ServingBackend>`), replacing the per-arch `generate_*` dispatch and
/// the `LoadedModel` Option-soup. It is **one output strategy among several**:
/// dense-AR families run the shared `run_simple_ar` loop over their [`SimpleAr`];
/// families with a bespoke loop (qwen35 DFlash/MTP, the VL splice,
/// block-diffusion) override [`ServingBackend::serve`] directly. The dyn
/// boundary is per-request, so it costs nothing in the per-token/per-layer hot
/// path.
pub trait ServingBackend: Send {
    /// Loaded `HfqFile::arch_id` (e.g. 5/6 qwen35, 12 gemma3, 13 gemma3-vl).
    fn arch_id(&self) -> u32;
    /// Optional fast-path capabilities the daemon checks instead of branching
    /// on `arch_id`.
    fn caps(&self) -> ArchCaps;
    /// The model's EOS / end-of-turn token id.
    fn eos_token(&self) -> u32;
    /// Run one full generation, streaming visible tokens to `ctx.sink`. `tok`
    /// is the daemon-owned tokenizer (kept out of the backend to avoid a
    /// self-borrow conflict when delegating to [`run_simple_ar`]).
    fn serve(
        &mut self,
        gpu: &mut Gpu,
        tok: &crate::tokenizer::Tokenizer,
        ctx: &mut GenerateCtx,
    ) -> Result<ServeOutcome, String>;
    /// Reset multi-turn session state (e.g. the KV-cache cursor) for a session.
    fn reset_session(&mut self, gpu: &mut Gpu, session_id: &str) -> Result<(), String>;
    /// Release GPU resources (consumes the boxed backend on unload).
    fn unload(self: Box<Self>, gpu: &mut Gpu);

    /// Optional evaluation view for plain autoregressive backends. Keeping this
    /// on the boxed seam lets capability consumers avoid downcasts or a second
    /// typed slot in `LoadedModel`.
    fn kld_forward(&mut self) -> Option<&mut dyn crate::kld_eval::ChunkScoredForward> {
        None
    }

    /// The backend's own multi-session surface, when it owns its session
    /// pages. The daemon's session ops try this before any per-arch registry,
    /// so a family gets sessions by implementing the trait, not by adding an
    /// `arch_id` arm to the daemon.
    fn session_backend(&mut self) -> Option<&mut dyn SessionServingBackend> {
        None
    }

    /// Read-only form of [`Self::session_backend`] (counts, descriptors).
    fn session_backend_ref(&self) -> Option<&dyn SessionServingBackend> {
        None
    }

    /// The backend's cross-request batched forward over its own sessions
    /// (continuous batching), when it has one. The daemon's batch executor
    /// drives it; session bookkeeping still goes through
    /// [`Self::session_backend`].
    fn batch_backend(&mut self) -> Option<&mut dyn BatchServingBackend> {
        None
    }

    /// Read-only form of [`Self::batch_backend`].
    fn batch_backend_ref(&self) -> Option<&dyn BatchServingBackend> {
        None
    }

    /// Attach an imported weight-site adapter (a `.lora.hfq` from `hipfire lora
    /// convert`). `None`: this backend takes no weight-site adapters (residual
    /// steer adapters go through `hipfire_steer` instead). `id` / `scale`
    /// override the file's.
    fn lora_attach(
        &mut self,
        _gpu: &mut Gpu,
        _path: &std::path::Path,
        _id: Option<&str>,
        _scale: Option<f32>,
    ) -> Option<Result<String, String>> {
        None
    }

    /// Set an attached weight-site adapter's intensity: `Some(false)` when no
    /// such adapter, `None` when the backend takes none.
    fn lora_set_scale(&mut self, _id: &str, _scale: f32) -> Option<bool> {
        None
    }

    /// Detach a weight-site adapter (same `Option<bool>` reading as above).
    fn lora_detach(&mut self, _gpu: &mut Gpu, _id: &str) -> Option<bool> {
        None
    }

    /// Attached weight-site adapters, `(id, scale)`.
    fn lora_list(&mut self) -> Vec<(String, f32)> {
        Vec::new()
    }

    /// Routed-expert pager counters, for per-request statistics; `None` when
    /// the model's experts are not paged.
    fn expert_pager_stats(&self) -> Option<crate::weight_pager::ModulePagerStats> {
        None
    }

    /// One short slice of background work, run by the daemon only while it has
    /// no request to serve (e.g. paging routed experts in ahead of first use).
    /// Returns whether more remains; the daemon stops calling once it is false.
    fn idle_work(&mut self, _gpu: &mut Gpu) -> bool {
        false
    }
}

/// Shape metadata returned alongside a boxed backend. This is deliberately
/// host-only: status, admission, and intervention routing can inspect a model
/// without recovering its concrete architecture type.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelShapeProfile {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub intermediate_size: usize,
}

/// Prompt and generation policy paired with a factory-loaded backend.
///
/// `bos_token` is an optional literal override for upstream Jinja templates
/// whose tokenizer metadata exposes a cosmetic/noncanonical BOS decoding.
#[derive(Clone, Debug, Default)]
pub struct PromptGenerationProfile {
    pub prompt: PromptFrameOverrides,
    pub sampler: SamplerOverrides,
    pub loop_guard: LoopGuardOverrides,
    pub eos_filter: EosFilterOverrides,
    /// Registry-selected output grammar. The shared decode loop uses this to
    /// separate visible text, hidden reasoning, and structured tool calls
    /// without architecture-id branches in the daemon.
    pub output_protocol: OutputProtocol,
    pub bos_token: Option<&'static str>,
    /// Refuse a missing or failed embedded Jinja render instead of silently
    /// substituting the shared ChatML/plain approximation.
    pub require_official_template: bool,
}

/// Structured-output grammar selected by a registered backend profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputProtocol {
    #[default]
    Plain,
    Gemma4Native,
}

/// One generic resident slot: the coarse-grained serving object plus all
/// architecture policy needed by the serving layer.
pub struct FactoryLoadedBackend {
    pub backend: Box<dyn ServingBackend>,
    pub family: &'static str,
    pub shape: ModelShapeProfile,
    pub profile: PromptGenerationProfile,
    pub physical_cap: usize,
}

/// Load-time inputs shared by every registered factory. Physical context is
/// explicit so a family with a very large advertised context cannot silently
/// allocate it in full during bring-up.
pub struct ServingFactoryOptions<'a> {
    pub max_seq: usize,
    pub kv_mode: &'a str,
    /// Parsed heterogeneous CASK package selected by the shared component
    /// resolver. Registered families validate their own per-layer geometry.
    pub triattn: Option<&'a crate::triattn::TriAttnArtifact>,
    pub cask_budget: usize,
    pub cask_beta: usize,
    pub physical_cap: Option<usize>,
    /// The resolved `mtp_mode` setting (`auto` / `off` / `on`). A family that
    /// ships an MTP sidecar decides attachment from it: `off` never loads one,
    /// `on` refuses to load without one, `auto` uses one when present.
    pub mtp_mode: &'a str,
    /// The resolved `mtp_k` setting: MTP draft tokens per verify, for a family
    /// whose head drafts a chain.
    pub mtp_k: usize,
    /// The DFlash drafter the shared component resolver picked, for a family
    /// whose factory says [`ServingFactory::takes_draft`].
    pub draft: Option<&'a std::path::Path>,
}

/// Object-safe architecture construction seam. Implementations live beside
/// their typed config/weights/state and register through inventory; the daemon
/// performs a data lookup instead of adding an `arch_id` branch.
pub trait ServingFactory: Sync + 'static {
    fn arch_id(&self) -> u32;
    fn family(&self) -> &'static str;
    fn load(
        &self,
        hfq: &mut HfqFile,
        gpu: &mut Gpu,
        options: &ServingFactoryOptions<'_>,
    ) -> Result<FactoryLoadedBackend, String>;
    /// Whether `load` attaches `options.draft`. A factory that does not is
    /// refused a draft by the loader instead of silently dropping it.
    fn takes_draft(&self) -> bool {
        false
    }
}

#[doc(hidden)]
pub struct ServingFactoryEntry {
    pub factory: &'static dyn ServingFactory,
}

inventory::collect!(ServingFactoryEntry);

/// Resolve the single registered factory for an on-disk architecture id.
/// Duplicate registrations are an explicit error rather than link-order
/// dependent behavior.
pub fn serving_factory(arch_id: u32) -> Result<Option<&'static dyn ServingFactory>, String> {
    let mut matches = inventory::iter::<ServingFactoryEntry>
        .into_iter()
        .filter(|entry| entry.factory.arch_id() == arch_id);
    let Some(first) = matches.next() else {
        return Ok(None);
    };
    if matches.next().is_some() {
        return Err(format!(
            "multiple serving factories registered for arch_id={arch_id}"
        ));
    }
    Ok(Some(first.factory))
}

/// Register a serving-heavy architecture factory without adding it to the
/// leaf/offline `hipfire-arch-api` capability crate.
#[macro_export]
macro_rules! register_serving_factory {
    ($factory:path) => {
        $crate::arch::__private_inventory::submit! {
            $crate::arch::ServingFactoryEntry {
                factory: &$factory as &'static dyn $crate::arch::ServingFactory,
            }
        }
    };
}

#[doc(hidden)]
pub use inventory as __private_inventory;

/// Rich, **stateful** serving surface for the multi-session arches — qwen3.5
/// (5/6) and lfm2-moe (11) — layered on top of [`ServingBackend`]. Where the
/// `SimpleAr`/`run_simple_ar` tier is stateless one-shot generation, this tier
/// adds the multi-turn session protocol: resident-session swap, prefix-hash
/// prompt-cache, semantic checkpoints, and session fork — the operations the
/// daemon previously drove through the duplicated per-arch `qwen35_*` / `lfm2_*`
/// free functions over `&mut LoadedModel`.
///
/// # Hoist (S1 of docs/plans/2026-06-29-session-serving-backend.md)
///
/// This trait is the keystone the two arches will implement (S2/S3), so the
/// daemon dispatches one `&mut dyn SessionServingBackend` instead of an
/// `if is_qwen35 {} else if is_lfm2 {}` ladder (S4). The shared session-state
/// arena (`hipfire_state::GenericSequenceStateArena`) and the request/handle/
/// descriptor types it consumes already exist — the method param types here are
/// those existing `hipfire_state` types, not new ones.
///
/// # Ownership taxonomy
///
/// [`SessionServingBackend::state_arena_backend`] reports how this backend's
/// pages are owned ([`SequenceStateArenaBackend::Qwen35Wrapped`] vs
/// [`SequenceStateArenaBackend::BackendOwned`]); the scheduler/batcher reads it
/// for cross-session accounting. **Both ownership modes expose the full session
/// op set on this trait** (activate/save/reset/fork/checkpoint/release) — the
/// `BackendOwned` arches (lfm2/minimax/nemotron) are not limited to describe-only
/// at the trait level.
///
/// # Object-safe
///
/// All methods take `&self`/`&mut self`, `&mut Gpu`, slices, and the borrowed
/// `hipfire_state` request structs, returning owned values — so the daemon can
/// hold `Box<dyn SessionServingBackend>` and the dyn boundary is per-request, not
/// per-token.
///
/// Prefill/materialize orchestration (`run_generate_batch_prefill_serial`) and
/// the DFlash spec-decode fast path are NOT on this trait yet — they are the
/// driver surface, refined in S2/S3 as the per-arch bodies move onto the backend.
///
/// # Not bound to [`ServingBackend`]
///
/// Intentionally a standalone trait, not `: ServingBackend`. On today's
/// single-resident-slot daemon the session state (incl. the shared `seq_pos` /
/// `conversation_tokens` cursor) lives in `LoadedModel`, so the C0 hoist
/// implements this trait on `LoadedModel` (dispatching by `arch_id`) — and
/// `LoadedModel` is not itself a `ServingBackend`. Once the per-session-slot
/// restructure (docs/plans/2026-06-29-concurrent-session-execution.md, C1) moves
/// session state into per-arch backends, those backends implement both traits;
/// keeping them unbound avoids forcing a `ServingBackend` impl onto `LoadedModel`
/// now.
pub trait SessionServingBackend {
    /// How this backend's sequence-state pages are owned, for the scheduler's
    /// cross-session accounting (`Qwen35Wrapped` = arena-managed, `BackendOwned`
    /// = the backend owns its pages).
    fn state_arena_backend(&self) -> SequenceStateArenaBackend;

    /// Per-page descriptors for the resident state, for the worker runtime view /
    /// arena `describe`. Mirrors the per-arch `*_state_page_descriptors`.
    fn state_page_descriptors(&self) -> Vec<SequenceStatePageDescriptor>;

    /// Number of resident sessions (the registry's session count).
    fn request_session_count(&self) -> usize;

    /// Absolute logical token position of the active session — the resume point
    /// for the next prefill/decode.
    fn active_logical_position(&self) -> Result<usize, String>;

    /// Restore a saved session into the active slot (parking the current one).
    /// Returns `true` if the session id was newly created (no saved state).
    fn activate_session(&mut self, gpu: &mut Gpu, session_id: &str) -> Result<bool, String>;

    /// Snapshot the active session back into the resident map without giving up
    /// the slot (checkpoint without swap).
    fn save_active_session(&mut self, gpu: &mut Gpu) -> Result<(), String>;

    /// Reset the active session's multi-turn state (KV cursor, conv tokens, …).
    fn reset_active_session(&mut self, gpu: &mut Gpu) -> Result<(), String>;

    /// Release the named sessions; returns how many resident sessions were freed.
    fn release_sessions(&mut self, gpu: &mut Gpu, session_ids: &[String]) -> Result<usize, String>;

    /// Fork a (validated) source session into a new id, deep-copying its state so
    /// a conversation can branch without disturbing the original.
    fn fork_session_state(
        &mut self,
        gpu: &mut Gpu,
        request: SequenceStateForkRequest<'_>,
    ) -> Result<(), String>;

    /// Checkpoint a session at a validated logical position / prefix hash (guards
    /// against stale or mismatched checkpoint requests), then fork it.
    fn checkpoint_session_state(
        &mut self,
        gpu: &mut Gpu,
        request: SequenceStateCheckpointRequest<'_>,
    ) -> Result<(), String>;
}

/// Continuous-batching execution over a backend's OWN sessions (the ones
/// [`SessionServingBackend`] manages). Greedy and non-speculative: sampling,
/// stops and the think budget are the daemon's; this only moves tokens through
/// the forward and keeps each session's last-row logits.
pub trait BatchServingBackend {
    /// Append `tokens` to the ACTIVE session and run them through the forward
    /// from its current position, leaving the last row's logits as that
    /// session's logits. Never resets: a fresh prompt resets first through
    /// [`SessionServingBackend::reset_active_session`].
    fn prefill_active(&mut self, gpu: &mut Gpu, tokens: &[u32]) -> Result<(), String>;

    /// Every token a resident session has committed (its logical position is
    /// the length).
    fn session_tokens(&self, session_id: &str) -> Option<&[u32]>;

    /// A resident session's last-row logits, `[vocab]` f32 (active or parked).
    fn session_logits(&self, session_id: &str) -> Option<&GpuTensor>;

    /// Size the NEXT allocation of `session_id` (its creation, or a fork into
    /// it) to `positions` instead of the model's full context. A backend may
    /// round up or ignore it; [`Self::session_kv_capacity`] is the truth.
    fn reserve_session_capacity(&mut self, session_id: &str, positions: usize);

    /// Positions a resident session can hold.
    fn session_kv_capacity(&self, session_id: &str) -> Option<usize>;

    /// Logits row width.
    fn batch_vocab_size(&self) -> usize;

    /// Advance every `(session_id, token)` by one position in ONE forward
    /// (row b = session b at its own position). Each session's logits become
    /// its new last row. A lone session may stay in the active slot (its
    /// speculation carries to its next step); several are left parked.
    fn decode_batch(&mut self, gpu: &mut Gpu, steps: &[(&str, u32)]) -> Result<(), String>;

    /// Whether the last single-session [`Self::decode_batch`] cost no trunk
    /// forward (a speculative draft already verified it), so the caller may
    /// commit another token in the same step.
    fn last_step_free(&self) -> bool {
        false
    }
}

const _: Option<&dyn BatchServingBackend> = None;

// Object-safety guard: the daemon will hold `Box<dyn SessionServingBackend>`
// (S4). Naming the `dyn` type here forces a compile error at the trait
// definition if a method is ever made non-dispatchable, instead of at the S4
// boundary.
const _: Option<&dyn SessionServingBackend> = None;

/// Shared dense-AR serving loop: tokenize the (pre-framed) prompt → prefill →
/// decode, streaming JSONL `token` events to `ctx.sink` and a final
/// `done`, stopping on EOS / `max_tokens` / a `stop_sequences` match. Every
/// `SimpleAr` backend's `ServingBackend::serve` delegates here, so the loop
/// lives in ONE place instead of per-arch `generate_*` copies.
///
/// Sampling uses the shared sampler and remains greedy when temperature is zero.
pub fn run_simple_ar(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    eos: u32,
    ctx: &mut GenerateCtx,
) -> Result<ServeOutcome, String> {
    run_simple_ar_with_terminators(gpu, backend, tok, &[eos], ctx)
}

/// Multi-terminator form of [`run_simple_ar`]. This is required by checkpoints
/// whose generation metadata declares more than one EOS id (for example Gemma 4
/// instruction models use `[1, 106, 50]`). The explicit set augments the
/// tokenizer's own `eos_id`/`eot_id` pair instead of replacing it.
pub fn run_simple_ar_with_terminators(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    terminators: &[u32],
    ctx: &mut GenerateCtx,
) -> Result<ServeOutcome, String> {
    let ids = tok.encode(ctx.prompt);
    if ids.is_empty() {
        return Err("run_simple_ar: empty prompt after tokenize".to_string());
    }
    // Timed here so `done` reports a real prefill_ms / prefill_tok_s / ttft_ms.
    // Without it the loop's ttft was only the first decode step: Flash-Next
    // reported ttft_ms 1-8 for prefills that took up to 41 s.
    let t0 = std::time::Instant::now();
    backend.prefill(gpu, &ids)?;
    let _ = gpu.hip.device_synchronize();
    let timing = DecodeLoopTiming {
        prefill_ms: Some(t0.elapsed().as_secs_f64() * 1000.0),
    };
    decode_loop_with_timing_terminators(
        gpu,
        backend,
        tok,
        terminators,
        ctx,
        ids.len(),
        ids.len(),
        timing,
    )
}

/// Shared post-prefill greedy decode loop: from the just-prefilled
/// `backend.logits()`, argmax → stream a JSONL `token` event → `decode_step`,
/// until EOS / `max_tokens` / a `stop_sequences` match, then a final `done`.
///
/// Split out of [`run_simple_ar`] so backends whose **prefill** differs from the
/// plain token-stream path — e.g. the gemma3-vl image-embedding splice, which
/// feeds projected vision rows via `forward_step_with_embed` — can run their own
/// prefill and still share this one streaming/stop loop. `start_pos` is the
/// absolute KV position after prefill; `prompt_tokens` is reported back in the
/// [`ServeOutcome`] (the two differ when image rows expand the prompt).
///
/// Token selection: GPU-argmax greedy when `penalty <= 1.0` (no host download),
/// else a host-side argmax that divides each recently-committed token's logit by
/// `penalty` once **per occurrence** in the trailing `window` — the same scheme
/// the gemma3-vl bring-up example uses. Per-occurrence (not presence) penalty is
/// what breaks the single-token / short-cycle attractors greedy falls into on
/// out-of-distribution input (e.g. several near-identical video slices → an
/// `ình` loop): a token repeated N times is suppressed by `penalty^N`.
/// Sample the next token via the shared GPU sampler ([`crate::sampler::sample`]):
/// temperature + top-p nucleus + repeat/presence/frequency penalties, per the
/// [`crate::sampler::SamplerConfig`] built from the request's `GenerateCtx`. At
/// `temperature == 0` this is greedy argmax (so a temp-0 gate run is unchanged);
/// `temperature > 0` gets real sampling — the P3.3 upgrade that lets non-greedy
/// archs ride the seam without a bespoke loop.
#[allow(clippy::too_many_arguments)]
fn pick_next(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    vocab: usize,
    sample_buf: &GpuTensor,
    repeat_buf: &GpuTensor,
    cfg: &crate::sampler::SamplerConfig,
    history: &[u32],
    rng_state: &mut u32,
) -> Result<u32, String> {
    Ok(crate::sampler::sample(
        gpu,
        backend.logits(),
        sample_buf,
        repeat_buf,
        vocab,
        history,
        cfg,
        rng_state,
    ))
}

/// Pick the highest-scoring token that the grammar still allows.
///
/// Only called at constrained positions, where the legal set is a handful of tokens —
/// so this is one logits download plus a vocab scan, not a per-step cost. Returns
/// `None` when nothing is legal (the grammar has painted itself into a corner), leaving
/// the sampled token alone rather than wedging the decode.
///
/// `vocab` is the DECODED vocab (see [`decode_loop_with_grammar`]); the raw BPE strings
/// never match a continuation containing a space or newline.
fn constrained_pick(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    vocab: &[String],
    grammar: &dyn crate::tool_grammar::ToolGrammar,
) -> Option<u32> {
    let logits = gpu.download_f32(backend.logits()).ok()?;
    // Via the mask, not `is_token_allowed` per entry: the latter rebuilds the
    // continuation list for every vocab token, which is the naive form measured at
    // 8.6ms/token with ONE candidate — and value sets make the list far longer.
    let mut mask = vec![false; vocab.len()];
    crate::tool_grammar::token_mask(grammar, vocab, &mut mask);
    let mut best: Option<(u32, f32)> = None;
    for (id, &allowed) in mask.iter().enumerate() {
        if id >= logits.len() {
            break;
        }
        if !allowed {
            continue;
        }
        let score = logits[id];
        if best.is_none_or(|(_, b)| score > b) {
            best = Some((id as u32, score));
        }
    }
    best.map(|(id, _)| id)
}

fn emit_output_bytes(
    sink: &mut dyn std::io::Write,
    id: &str,
    protocol: OutputProtocol,
    native: &mut Option<Gemma4OutputState>,
    bytes: &[u8],
) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    match protocol {
        OutputProtocol::Plain => {
            if !text.is_empty() {
                let event = serde_json::json!({ "type": "token", "id": id, "text": text });
                let _ = writeln!(sink, "{event}");
                let _ = sink.flush();
            }
            false
        }
        OutputProtocol::Gemma4Native => native
            .as_mut()
            .map(|state| emit_gemma4_output_events(sink, id, state.observe(text)))
            .unwrap_or(false),
    }
}

fn emit_gemma4_output_events(
    sink: &mut dyn std::io::Write,
    id: &str,
    events: Vec<Gemma4OutputEvent>,
) -> bool {
    let mut emitted_tool_calls = false;
    for event in events {
        let envelope = match event {
            Gemma4OutputEvent::Visible(text) => {
                serde_json::json!({ "type": "token", "id": id, "text": text })
            }
            Gemma4OutputEvent::Reasoning(text) => {
                serde_json::json!({ "type": "reasoning", "id": id, "text": text })
            }
            Gemma4OutputEvent::ToolCalls(calls) => {
                emitted_tool_calls = true;
                let calls = calls
                    .into_iter()
                    .map(|call| {
                        serde_json::json!({
                            "name": call.name,
                            "arguments": call.arguments,
                        })
                    })
                    .collect::<Vec<_>>();
                serde_json::json!({ "type": "tool_calls", "id": id, "calls": calls })
            }
        };
        let _ = writeln!(sink, "{envelope}");
    }
    let _ = sink.flush();
    emitted_tool_calls
}

#[derive(Debug, PartialEq, Eq)]
enum DecodedNext {
    Terminator(String),
    Content(String),
}

fn decode_next(tok: &crate::tokenizer::Tokenizer, token: u32, terminators: &[u32]) -> DecodedNext {
    let decoded = tok.decode(&[token]);
    if terminators.contains(&token) || tok.is_terminator(token) {
        DecodedNext::Terminator(decoded)
    } else {
        DecodedNext::Content(decoded)
    }
}

/// Shared post-prefill decode loop: from the just-prefilled `backend.logits()`,
/// pick the next token → stream a JSONL `token` event → `decode_step`, until EOS
/// / `max_tokens` / a `stop_sequences` match / a single-token attractor, then a
/// final `done`. Sampling goes through the shared GPU sampler (see [`pick_next`]):
/// temperature + top-p + repeat/presence/frequency penalties from `ctx`. At
/// `ctx.temperature == 0` this is greedy argmax; `> 0` samples — so every seam
/// arch (qwen2, gemma3, …) gets full sampling without a bespoke loop (P3.3).
/// Marker a reasoning model emits to end its think block. Plain text in every
/// family we serve (MiniCPM5, Qwen3.5, zaya1 all use `<think>` / `</think>`).
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
/// What we inject to force closure. The leading newline keeps the marker off the
/// end of a half-written word; the trailing blank line matches the framing the
/// chat templates use between reasoning and answer.
const THINK_CLOSE_FORCED: &str = "\n</think>\n\n";

/// Whether a framed prompt leaves the model *inside* a think block — i.e. the last
/// `<think>` is not followed by a `</think>`. Templates open the block in the
/// generation prompt (`enable_thinking=true`), so this is how the decode loop knows
/// it starts mid-thought.
fn prompt_opens_think(prompt: &str) -> bool {
    match prompt.rfind(THINK_OPEN) {
        Some(open) => !prompt[open..].contains(THINK_CLOSE),
        None => false,
    }
}

/// Enforces the thinking-token budget by *forcing* `</think>` once it is spent.
///
/// Without this, a long think simply runs into `max_tokens` and the request returns
/// no answer at all — the reasoning is truncated mid-sentence. Forcing the closing
/// marker instead makes the model transition to answering with the reasoning it has,
/// which is how a think budget is normally implemented.
///
/// ponytail: text-level detection over decoded fragments rather than a token-id
/// matcher — `</think>` is plain text in every family we serve, and this stays
/// correct across their differing tokenizations. Swap to a token matcher if a family
/// ever emits the marker as a single special token.
#[derive(Debug)]
struct ThinkBudget {
    budget: usize,
    open: bool,
    tokens: usize,
    scan: String,
    fired: bool,
}

impl ThinkBudget {
    /// `budget <= 1` disables enforcement: 0 means none was requested, and 1 is the
    /// serving layer's "thinking disabled" sentinel (see `reasoning_effort_budget`).
    ///
    /// An empty `prompt` means the caller already consumed the framed tokens during
    /// prefill (the serving path does this) — there the budget itself is the signal,
    /// since a budget > 1 is only set when the template was rendered with thinking
    /// enabled. A non-empty prompt is inspected directly.
    fn new(budget: usize, prompt: &str) -> Self {
        Self {
            budget,
            open: budget > 1 && (prompt.is_empty() || prompt_opens_think(prompt)),
            tokens: 0,
            scan: String::new(),
            fired: false,
        }
    }

    /// Observe one decoded token's text. Returns true exactly once — on the step where
    /// the budget is spent and the caller must inject [`THINK_CLOSE_FORCED`].
    fn observe(&mut self, frag: &str) -> bool {
        if self.budget <= 1 || self.fired {
            return false;
        }
        self.scan.push_str(frag);
        // The model closed on its own: nothing to force, ever.
        if self.scan.contains(THINK_CLOSE) {
            self.fired = true;
            self.open = false;
            return false;
        }
        if !self.open && self.scan.contains(THINK_OPEN) {
            self.open = true;
            self.tokens = 0;
        }
        // Keep the scan window bounded but long enough to span a marker split across
        // several tokens, trimming only on a char boundary.
        if self.scan.len() > 64 {
            let want = self.scan.len() - 16;
            let start = (want..=self.scan.len())
                .find(|&i| self.scan.is_char_boundary(i))
                .unwrap_or(self.scan.len());
            self.scan.drain(..start);
        }
        if !self.open {
            return false;
        }
        self.tokens += 1;
        if self.tokens >= self.budget {
            self.fired = true;
            self.open = false;
            return true;
        }
        false
    }
}

pub fn decode_loop(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    eos: u32,
    ctx: &mut GenerateCtx,
    start_pos: usize,
    prompt_tokens: usize,
) -> Result<ServeOutcome, String> {
    decode_loop_with_terminators(gpu, backend, tok, &[eos], ctx, start_pos, prompt_tokens)
}

/// Multi-terminator form of [`decode_loop`].
pub fn decode_loop_with_terminators(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    terminators: &[u32],
    ctx: &mut GenerateCtx,
    start_pos: usize,
    prompt_tokens: usize,
) -> Result<ServeOutcome, String> {
    decode_loop_with_timing_terminators(
        gpu,
        backend,
        tok,
        terminators,
        ctx,
        start_pos,
        prompt_tokens,
        DecodeLoopTiming::default(),
    )
}

/// Like [`decode_loop`], but includes optional caller-measured prefill timing in
/// the terminal `done` envelope.
pub fn decode_loop_with_timing(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    eos: u32,
    ctx: &mut GenerateCtx,
    start_pos: usize,
    prompt_tokens: usize,
    timing: DecodeLoopTiming,
) -> Result<ServeOutcome, String> {
    decode_loop_with_timing_terminators(
        gpu,
        backend,
        tok,
        &[eos],
        ctx,
        start_pos,
        prompt_tokens,
        timing,
    )
}

/// Multi-terminator form of [`decode_loop_with_timing`].
#[allow(clippy::too_many_arguments)]
pub fn decode_loop_with_timing_terminators(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    terminators: &[u32],
    ctx: &mut GenerateCtx,
    start_pos: usize,
    prompt_tokens: usize,
    timing: DecodeLoopTiming,
) -> Result<ServeOutcome, String> {
    decode_loop_inner(
        gpu,
        backend,
        tok,
        terminators,
        ctx,
        start_pos,
        prompt_tokens,
        timing,
        None,
        &[],
    )
}

/// [`decode_loop_with_timing_terminators`] with grammar-guided decoding: `grammar`
/// constrains sampling to tokens that keep the model on a legal tool-call path, so a
/// malformed call is unreachable rather than merely unlikely.
///
/// Costs nothing while the grammar is free — which is most of a generation (prose, code,
/// parameter bodies). Only structural positions (markers, tool and parameter names) pay
/// for the vocab scan.
///
/// `decoded_vocab` must be the vocab as [`crate::tokenizer::Tokenizer::decode`] renders
/// it — real bytes, indexed by token id — NOT `Tokenizer::vocab()`, whose canonical BPE
/// strings spell a space `Ġ` and a newline `Ċ`. The grammar is advanced with decoded
/// text, so masking against raw strings silently fails to match any continuation
/// containing whitespace or non-ASCII. Building it is O(vocab), so callers cache it
/// (`Model::decoded_vocab`). An empty slice disables the constraint.
#[allow(clippy::too_many_arguments)]
pub fn decode_loop_with_grammar(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    terminators: &[u32],
    ctx: &mut GenerateCtx,
    start_pos: usize,
    prompt_tokens: usize,
    timing: DecodeLoopTiming,
    grammar: &mut dyn crate::tool_grammar::ToolGrammar,
    decoded_vocab: &[String],
) -> Result<ServeOutcome, String> {
    decode_loop_inner(
        gpu,
        backend,
        tok,
        terminators,
        ctx,
        start_pos,
        prompt_tokens,
        timing,
        Some(grammar),
        decoded_vocab,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_loop_inner(
    gpu: &mut Gpu,
    backend: &mut dyn SimpleAr,
    tok: &crate::tokenizer::Tokenizer,
    terminators: &[u32],
    ctx: &mut GenerateCtx,
    start_pos: usize,
    prompt_tokens: usize,
    timing: DecodeLoopTiming,
    mut grammar: Option<&mut dyn crate::tool_grammar::ToolGrammar>,
    decoded_vocab: &[String],
) -> Result<ServeOutcome, String> {
    let vocab = backend.vocab_size();
    let window = if ctx.repeat_window == 0 {
        64
    } else {
        ctx.repeat_window
    };

    // P3.3: drive the shared GPU sampler (temperature + top-p + penalties) from
    // the request ctx, instead of greedy argmax. `repeat_buf` caps the penalty
    // window the kernel reads; `sample_buf` is the 2-slot reduction scratch.
    // RAII scratch: `alloc_owned` returns these to the pool on drop (every early
    // `?` return in the loop below + the normal return), instead of leaking one
    // `repeat_buf` (+ `sample_buf`) per generate request the way `alloc_tensor`
    // (no matching `free_tensor`) did.
    let sample_buf = gpu
        .alloc_owned(&[2], hipfire_rdna::DType::F32)
        .map_err(|e| format!("decode_loop sample_buf: {e:?}"))?;
    let repeat_buf = gpu
        .alloc_owned(&[window.max(64)], hipfire_rdna::DType::F32)
        .map_err(|e| format!("decode_loop repeat_buf: {e:?}"))?;
    let cfg = crate::sampler::SamplerConfig {
        temperature: ctx.temperature,
        top_p: ctx.top_p,
        top_k: ctx.top_k,
        repeat_penalty: ctx.repeat_penalty,
        repeat_window: window,
        presence_penalty: ctx.presence_penalty,
        frequency_penalty: ctx.frequency_penalty,
        blocked_tokens: Vec::new(),
    };
    let mut rng_state: u32 = crate::sampler::initial_rng_state();

    let mut pos = start_pos;
    let mut committed: Vec<u32> = Vec::new();
    // Bytes of the decoded `committed` stream already handed to the output filter.
    let mut bytes_emitted: usize = 0;
    let decode_t0 = Instant::now();
    let mut first_token_ms: Option<f64> = None;
    let mut next = pick_next(
        gpu,
        backend,
        vocab,
        &sample_buf,
        &repeat_buf,
        &cfg,
        &committed,
        &mut rng_state,
    )?;
    let mut generated = 0usize;
    let mut stop = StopReason::MaxTokens;
    let mut output_filter = EosFilter::new(EosFilterConfig {
        strip_think: ctx.strip_think,
        stop_at: ctx
            .stop_sequences
            .iter()
            .filter(|stop| !stop.is_empty())
            .map(|stop| stop.as_bytes().to_vec())
            .collect(),
        holdback_prefixes: ctx.output_holdback_prefixes.to_vec(),
    });
    let mut native_output = matches!(ctx.output_protocol, OutputProtocol::Gemma4Native)
        .then(Gemma4OutputState::default);
    let mut emitted_tool_calls = false;
    // Thinking-token budget: when spent, `</think>` is injected here rather than
    // letting `max_tokens` truncate mid-thought and return no answer.
    let mut think_budget = ThinkBudget::new(ctx.max_think_tokens, ctx.prompt);
    let mut forced_tokens: std::collections::VecDeque<u32> = std::collections::VecDeque::new();

    while generated < ctx.max_tokens {
        // Two cancellation wires converge here, at the top of the loop — the
        // KV-safe chokepoint: every committed token's K/V has already been
        // written by `decode_step` in the prior iteration, and the pending
        // `next` sample is not yet written, so breaking drops only that unwritten
        // sample and leaves the cache and `pos` exactly as a natural stop would.
        // Ordered BEFORE the forced/grammar pick so a popped forced token or a
        // constrained pick is not consumed and then discarded.
        //
        // (1) In-band abort (M3): a reader thread accepts an abort frame while
        // this executor is busy and records it, id-scoped, in `cancel`. This is
        // the cancellation point for every backend that runs the generic loop —
        // the gemma3 family and all factory/registered ones never reach
        // `emit_filter_action`, so checking only there let aborts be ignored.
        if crate::cancel::is_cancelled(ctx.id) {
            stop = StopReason::Aborted;
            break;
        }
        // (2) Cooperative cancel (#205): a SIGUSR1 handler — which, being a
        // signal handler, can only touch an AtomicBool, not the `cancel` Mutex —
        // sets GENERATION_CANCEL. The adapter raises it on a client disconnect so
        // an abandoned generation stops without killing the worker. Treated as a
        // natural stop (generated < max_tokens → "stop" finish_reason).
        if crate::take_generation_cancel() {
            stop = StopReason::MaxTokens;
            break;
        }
        // A forced token replaces this step's sample; it still gets emitted,
        // committed and fed to `decode_step`, so the KV cache stays consistent.
        if let Some(forced) = forced_tokens.pop_front() {
            next = forced;
        } else if let Some(g) = grammar.as_deref() {
            // Grammar-constrained position: the sampled token may be off-path, so pick
            // the best legal one instead. Skipped entirely while the grammar is free.
            if !g.is_free() {
                if let Some(legal) = constrained_pick(gpu, backend, decoded_vocab, g) {
                    next = legal;
                }
            }
        }
        // Stop on explicit EOS or any tokenizer-declared terminator. Feed the
        // decoded terminator only to the native state machine so a structural
        // close token can complete a tool call; it is never emitted as text.
        let frag = match decode_next(tok, next, terminators) {
            DecodedNext::Terminator(marker) if ctx.ignore_eos => marker,
            DecodedNext::Terminator(marker) => {
                if matches!(ctx.output_protocol, OutputProtocol::Gemma4Native) {
                    if let Some(state) = native_output.as_mut() {
                        emitted_tool_calls |=
                            emit_gemma4_output_events(ctx.sink, ctx.id, state.observe(&marker));
                    }
                }
                stop = StopReason::Eos;
                break;
            }
            DecodedNext::Content(frag) => frag,
        };
        // Safety net for a single-token attractor that slips past the penalty
        // (or when penalty is off): if the same token would extend a run of 12,
        // stop rather than emit a wall of garbage.
        if !ctx.ignore_eos
            && committed.len() >= 11
            && committed[committed.len() - 11..].iter().all(|&t| t == next)
        {
            break;
        }
        // Feed the filter the REAL bytes this token contributes, taken as a delta
        // of the decoded byte stream — not `frag`, which is a single-token lossy
        // decode. A UTF-8 codepoint whose bytes BPE splits across two tokens
        // (routine for CJK, emoji and accented text) becomes U+FFFD when each
        // token is decoded alone, and the raw bytes are gone before `EosFilter`'s
        // hold-back machinery ever sees them. `decode_bytes` exists for exactly
        // this ("for incremental UTF-8 streaming", tokenizer.rs) and this loop was
        // the one place not using it.
        //
        // `committed` is pushed/popped rather than reordered: two `break` paths
        // below exit before the real `committed.push(next)`, and moving it would
        // change what `pick_next`'s penalties see.
        committed.push(next);
        let all_bytes = tok.decode_bytes(&committed);
        committed.pop();
        let new_bytes = all_bytes.get(bytes_emitted..).unwrap_or(&[]).to_vec();
        bytes_emitted = all_bytes.len();
        let filter_action = output_filter.observe(&new_bytes);
        let stop_after_emit = matches!(
            filter_action,
            FilterAction::Stop | FilterAction::StopEmit(_)
        );
        match filter_action {
            FilterAction::Emit(bytes) | FilterAction::StopEmit(bytes) => {
                emitted_tool_calls |= emit_output_bytes(
                    ctx.sink,
                    ctx.id,
                    ctx.output_protocol,
                    &mut native_output,
                    &bytes,
                );
            }
            FilterAction::Hold | FilterAction::Stop => {}
        }
        if stop_after_emit {
            stop = StopReason::StopSequence;
            break;
        }
        if first_token_ms.is_none() {
            first_token_ms = Some(decode_t0.elapsed().as_secs_f64() * 1000.0);
        }
        generated += 1;
        committed.push(next);
        if let Some(g) = grammar.as_deref_mut() {
            g.advance(&frag);
        }
        if think_budget.observe(&frag) {
            forced_tokens.extend(tok.encode(THINK_CLOSE_FORCED));
        }
        // The last allowed token is out: feeding it would buy a sample nobody
        // reads (a whole decode step -- with MTP a draft + verify). The backend
        // is then left as after an EOS stop, its last token unfed.
        if generated >= ctx.max_tokens {
            break;
        }

        backend.decode_step(gpu, next, pos)?;
        pos += 1;
        next = pick_next(
            gpu,
            backend,
            vocab,
            &sample_buf,
            &repeat_buf,
            &cfg,
            &committed,
            &mut rng_state,
        )?;
    }

    if !matches!(stop, StopReason::StopSequence) {
        let pending = output_filter.flush_pending();
        emitted_tool_calls |= emit_output_bytes(
            ctx.sink,
            ctx.id,
            ctx.output_protocol,
            &mut native_output,
            &pending,
        );
    }
    if let Some(state) = native_output.as_mut() {
        emitted_tool_calls |= emit_gemma4_output_events(ctx.sink, ctx.id, state.finish());
    }

    let _ = gpu.hip.device_synchronize();
    let decode_ms = decode_t0.elapsed().as_secs_f64() * 1000.0;
    let decode_secs = (decode_ms / 1000.0).max(1.0e-9);
    let decode_tok_s = generated as f64 / decode_secs;
    let prefill_tok_s = timing
        .prefill_ms
        .map(|ms| prompt_tokens as f64 / (ms / 1000.0).max(1.0e-9));
    let ttft_ms = match (timing.prefill_ms, first_token_ms) {
        (Some(prefill), Some(first)) => Some(prefill + first),
        (None, Some(first)) => Some(first),
        _ => None,
    };
    let finish_reason = if emitted_tool_calls {
        "tool_calls"
    } else {
        match stop {
            StopReason::MaxTokens if generated >= ctx.max_tokens => "length",
            StopReason::MaxTokens => "stop",
            // An abort is a stop as far as the OpenAI-shaped vocabulary goes;
            // `aborted` below is what distinguishes it, since a caller needs to
            // know whether their cancel landed or the run finished on its own.
            StopReason::Eos | StopReason::StopSequence | StopReason::Aborted => "stop",
        }
    };
    let done = serde_json::json!({
        "type": "done",
        "id": ctx.id,
        "tokens": generated,
        "tok_s": decode_tok_s,
        "prefill_tokens": prompt_tokens,
        "prefill_ms": timing.prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "ttft_ms": ttft_ms,
        "finish_reason": finish_reason,
        "aborted": matches!(stop, StopReason::Aborted),
    });
    let _ = writeln!(ctx.sink, "{done}");
    let _ = ctx.sink.flush();

    Ok(ServeOutcome {
        prompt_tokens,
        tokens_generated: generated,
        stop_reason: stop,
        prefill_ms: timing.prefill_ms,
        decode_ms: Some(decode_ms),
        ttft_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::{decode_next, prompt_opens_think, DecodedNext, ThinkBudget};
    use crate::tokenizer::Tokenizer;

    // Templates open the think block in the generation prompt, so the decode loop
    // starts mid-thought. A pre-closed (thinking-disabled) frame must not count.
    #[test]
    fn prompt_open_think_detection_matches_the_template_frames() {
        assert!(prompt_opens_think("<|im_start|>assistant\n<think>\n")); // enable_thinking=true
        assert!(!prompt_opens_think(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n" // enable_thinking=false
        ));
        assert!(!prompt_opens_think("<|im_start|>assistant\n")); // undefined -> no block
                                                                 // a completed earlier turn must not leave it "open"
        assert!(!prompt_opens_think("<think>\nold\n</think>\n\nanswer"));
    }

    #[test]
    fn think_budget_forces_closure_once_the_budget_is_spent() {
        let mut b = ThinkBudget::new(3, "<|im_start|>assistant\n<think>\n");
        assert!(!b.observe("reason"));
        assert!(!b.observe(" more"));
        assert!(b.observe(" done"), "3rd token spends the budget -> force");
        // fires exactly once, never again
        assert!(!b.observe("after"));
        assert!(!b.observe("after"));
    }

    #[test]
    fn think_budget_stays_out_of_the_way_when_it_should() {
        // budget 0 (none requested) and 1 (thinking disabled) are both no-ops
        for budget in [0, 1] {
            let mut b = ThinkBudget::new(budget, "<think>\n");
            for _ in 0..10 {
                assert!(!b.observe("tok"), "budget {budget} must never force");
            }
        }
        // model closed on its own -> nothing to force even past the budget
        let mut b = ThinkBudget::new(2, "<think>\n");
        assert!(!b.observe("brief </think> answer"));
        assert!(!b.observe("more"));
        assert!(!b.observe("more"));
        // thinking never opened (template emitted no block) -> no forcing
        let mut b = ThinkBudget::new(2, "<|im_start|>assistant\n");
        assert!(!b.observe("plain"));
        assert!(!b.observe("answer"));
    }

    // The serving path prefills the framed tokens and passes an empty prompt, so the
    // budget itself has to carry the signal there — otherwise enforcement silently
    // never engages, which is exactly the bug this whole path had.
    #[test]
    fn think_budget_engages_when_the_prompt_was_consumed_by_prefill() {
        let mut b = ThinkBudget::new(2, "");
        assert!(!b.observe("reasoning"));
        assert!(b.observe("more"), "empty prompt + budget must still force");
        // but a disabled budget stays disabled even with an empty prompt
        let mut b = ThinkBudget::new(1, "");
        for _ in 0..5 {
            assert!(!b.observe("tok"));
        }
    }

    // The marker can arrive split across several tokens; detection is over the
    // accumulated text, and the scan window must not drop it.
    #[test]
    fn think_budget_detects_a_marker_split_across_tokens() {
        let mut b = ThinkBudget::new(50, "<think>\n");
        for frag in ["<", "/th", "ink", ">"] {
            assert!(!b.observe(frag));
        }
        // closed -> budget no longer applies
        for _ in 0..60 {
            assert!(!b.observe("answer "));
        }
    }

    /// A UTF-8 codepoint whose bytes BPE splits across two tokens must survive
    /// streaming. The AR decode loop used to hand the output filter
    /// `tok.decode(&[token])` per token, and that path is
    /// `from_utf8_lossy(decode_bytes(..))` — so half a codepoint became U+FFFD
    /// before `EosFilter`'s UTF-8 hold-back could ever buffer it. The raw bytes
    /// were gone; the filter's machinery could not recover them.
    ///
    /// The loop now streams the DELTA of `decode_bytes(&committed)`. This pins
    /// both halves: that the per-token decode really does destroy the codepoint,
    /// and that the delta really does preserve it.
    #[test]
    fn split_codepoint_survives_byte_delta_but_not_per_token_decode() {
        // GPT-2 byte-level BPE needs all 256 byte symbols present, so build the
        // standard byte->char map: printable bytes map to themselves, the other
        // 68 map to U+0100 + sequential offset. Token id == byte value.
        let mut vocab = serde_json::Map::new();
        let mut n = 0u32;
        for b in 0u32..256 {
            let printable = (0x21..=0x7E).contains(&b)
                || (0xA1..=0xAC).contains(&b)
                || (0xAE..=0xFF).contains(&b);
            let ch = if printable {
                char::from_u32(b).unwrap()
            } else {
                let c = char::from_u32(256 + n).unwrap();
                n += 1;
                c
            };
            vocab.insert(ch.to_string(), serde_json::json!(b));
        }
        let json = serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "decoder": {"type": "ByteLevel"},
            "added_tokens": []
        })
        .to_string();
        let tok = Tokenizer::from_hf_json(&json).unwrap();

        // The fixture is what we think it is: the two tokens ARE "é".
        assert_eq!(
            tok.decode_bytes(&[0xC3, 0xA9]),
            "é".as_bytes(),
            "fixture broken"
        );

        // The old path: each token decoded alone loses the codepoint entirely.
        let per_token: String = [0xC3u32, 0xA9].iter().map(|&t| tok.decode(&[t])).collect();
        assert_ne!(per_token, "é");
        assert!(
            per_token.contains('\u{FFFD}'),
            "expected the lossy decode to produce U+FFFD, got {per_token:?}"
        );

        // The fix: stream the delta of the decoded byte stream.
        let mut committed: Vec<u32> = Vec::new();
        let mut bytes_emitted = 0usize;
        let mut streamed: Vec<u8> = Vec::new();
        for token in [0xC3u32, 0xA9] {
            committed.push(token);
            let all = tok.decode_bytes(&committed);
            streamed.extend_from_slice(all.get(bytes_emitted..).unwrap_or(&[]));
            bytes_emitted = all.len();
        }
        assert_eq!(streamed, "é".as_bytes());
        assert_eq!(String::from_utf8(streamed).unwrap(), "é");
    }

    #[test]
    fn metadata_terminators_are_never_classified_as_visible_content() {
        let json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {"<unk>": 0, "</s>": 1, "x": 2, "<end_of_turn>": 50, "<end_of_message>": 106},
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": "</s>", "special": true},
                {"id": 50, "content": "<end_of_turn>", "special": true},
                {"id": 106, "content": "<end_of_message>", "special": true}
            ]
        })
        .to_string();
        let tok = Tokenizer::from_hf_json(&json).unwrap();
        let terminators = [1, 106, 50];

        for token in terminators {
            assert!(matches!(
                decode_next(&tok, token, &terminators),
                DecodedNext::Terminator(_)
            ));
        }
        assert_eq!(
            decode_next(&tok, 2, &terminators),
            DecodedNext::Content("x".to_string())
        );
    }
}
