// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Serving seam for `qwen4_exp` (arch_id 26): `SimpleAr` + `ServingBackend` on
//! [`Qwen4ExpBackend`], registered through [`ServingFactory`] so the daemon does
//! a data lookup rather than growing another `arch_id` branch.
//!
//! **Prefill is per-token.** The trunk has no batched prefill: `decode_step_into`
//! advances exactly one position, and the recurrent halves (Gated DeltaNet state,
//! the PLE conv ring) are sequential by construction. `prefill` therefore replays
//! the prompt one token at a time, which is correct but O(prompt) launches. A
//! batched path is the obvious next perf item and is NOT a correctness gap.
//!
//! ## The two tables the trunk reads on the host
//!
//! `decode_step_into` gathers the token embedding and the PLE n-gram rows from
//! host memory. They are very different problems:
//!
//! * the token embedding is `[vocab, hidden]` — 2.5 GB at the shipped geometry,
//!   large but holdable, and read once per token;
//! * the n-gram table is **102 GB**, 41% of the parameters, and one token touches
//!   exactly `heads_per_ngram` rows of it.
//!
//! The second is handled by reading rows out of the artifact on demand
//! ([`crate::ngram_rows`]), chosen by SIZE rather than configuration: a fixture's
//! table is held, the shipped one is streamed. `examples/serve_fixture` forces the
//! streamed path on a small artifact and requires BIT-IDENTICAL logits, because a
//! wrong shard split or row offset yields a perfectly plausible embedding.
//!
//! Still outstanding: weights are dequantised to f32 at load, so an oq4 model
//! costs what an f32 one does. Fitting the shipped checkpoint needs them to stay
//! quantised behind `hipfire_runtime::weights::WeightTensor`.

use crate::arch::{load_ngram_table, HfqTensorReader, Qwen4Exp};
use crate::attn_gpu::QsaKvMode;
use crate::config::Qwen4ExpConfig;
use crate::ngram::NgramHasher;
use crate::ngram_rows::{HfqShardRows, NgramRows, ResidentRows};
use crate::prefill_gpu::{prefill_chunk_into, BatchScratch};
use crate::trunk_gpu::{decode_step_into, TensorReader, TrunkScratch, TrunkState, TrunkWeights};
use hipfire_arch_api::ARCH_ID_QWEN4EXP;
use hipfire_rdna::{Gpu, GpuTensor};
use hipfire_runtime::arch::{
    run_simple_ar, ArchCaps, Architecture, FactoryLoadedBackend, GenerateCtx, ModelShapeProfile,
    OutputProtocol, PromptGenerationProfile, ServeOutcome, ServingBackend, ServingFactory,
    ServingFactoryOptions, SimpleAr,
};
use hipfire_runtime::arch::{BatchServingBackend, SessionServingBackend};
use hipfire_runtime::hfq::HfqFile;
use hipfire_runtime::tokenizer::Tokenizer;
use hipfire_state::{
    validate_checkpoint_logical_position, validate_checkpoint_prefix_hash,
    validate_checkpoint_source_resident, SequenceStateArenaBackend, SequenceStateCheckpointRequest,
    SequenceStateForkRequest, SequenceStateHandle, SequenceStatePageDescriptor,
    SequenceStatePageKind, SequenceStatePrefixHash,
};
use std::collections::HashMap;

/// Above this, n-gram rows are STREAMED from the artifact instead of held.
///
/// 8 GiB is far above any fixture and far below the shipped 102 GB, so it
/// separates the two cases without needing to know which model this is. It is a
/// performance choice, not a correctness one: both paths are differenced and
/// produce identical rows.
const NGRAM_HOST_BUDGET_BYTES: u64 = 8 << 30;

const GIB: f64 = (1u64 << 30) as f64;

/// Memory the expert cache leaves for the rest of a load: the dense trunk
/// (~10 GB at oq4), KV and scratch at max_seq, and the host page cache the
/// on-drive n-gram reads go through.
const EXPERT_CACHE_RESERVE_BYTES: u64 = 24 << 30;

/// Expert-cache budget: the whole module table when it fits in `free` minus
/// [`EXPERT_CACHE_RESERVE_BYTES`], else as much of it as does, never below the
/// pager's 8 GiB LRU default. An LRU that holds the table never evicts.
///
/// The old fixed 8 GiB assumed "~160 GB of experts on a 124 GB box". At oq4
/// the table is 58 GiB, and with the fragment allocator off it costs about
/// that — so the default held ~14% of the experts and missed ~25% of accesses
/// forever, where holding all of them decays to ~2% (pager profile, 2026-09).
fn fit_expert_budget(need: u64, free: u64) -> u64 {
    let floor = hipfire_runtime::weight_pager::ResidencyPolicy::DEFAULT_EXPERT_LRU_BYTES;
    free.saturating_sub(EXPERT_CACHE_RESERVE_BYTES)
        .min(need)
        .max(floor)
}

/// How this backend gets n-gram embedding rows.
///
/// The choice is made by SIZE, not by configuration: a fixture's table is a few
/// MB and reading it once is cheaper than a pread per row, while the shipped
/// model's is 102 GB and holding it is impossible. Both paths produce identical
/// rows — `examples/serve_fixture` differences them on the same artifact.
enum NgramSource {
    /// No PLE block in this model.
    None,
    /// The whole table on the host.
    Resident(Vec<f32>),
    /// Rows read out of the artifact's shard tensors on demand. Owns its OWN
    /// `HfqFile` handle: the factory only borrows the caller's, and the loader's
    /// copy is gone long before the first token.
    Streamed {
        hfq: Box<HfqFile>,
        hasher: Box<NgramHasher>,
        layer: usize,
    },
}

/// A loaded Qwen3.8-Flash-Next model: GPU-resident trunk weights and per-layer
/// state (KV cache for the sparse-attention layers, DeltaNet recurrent state and
/// conv ring for the rest), plus the two host-side tables the trunk still reads.
pub struct Qwen4ExpBackend {
    cfg: Qwen4ExpConfig,
    weights: TrunkWeights,
    state: TrunkState,
    scratch: TrunkScratch,
    /// `[vocab, hidden]`, host-side — `decode_step_into` gathers one row per step.
    embed: Vec<f32>,
    /// Where the PLE n-gram rows come from — resident for a small table, streamed
    /// from the artifact for one that cannot be held.
    ngram: NgramSource,
    /// Every token committed so far. The trunk takes the full history because the
    /// PLE hash reads an n-gram window, not just the current token.
    history: Vec<u32>,
    eos: u32,
    /// The routed-expert pager, when this artifact carries a module table.
    ///
    /// Held so `unload` can free what it paged in. The expert stacks hold their
    /// own `Arc` clones, so this is not what keeps it alive — it is the handle
    /// for the teardown the stacks deliberately do not do.
    pager: Option<crate::moe_gpu::ExpertPager>,
    /// Expert warm-up is backing off memory pressure until then (`idle_work`).
    warm_resume: Option<std::time::Instant>,
    /// Every expert was resident and the decode tables built: what is left of
    /// the idle work is the prefill's weight copies.
    warmed: bool,
    /// Chunk-wide scratch for the batched prefill, allocated on first use so a
    /// backend that only ever decodes never pays for it.
    batch: Option<BatchScratch>,
    /// Upper bound on a prefill chunk (`PREFILL_CHUNK`, capped by `max_seq`).
    chunk_rows: usize,
    /// Sequence capacity the state was built for (KV caches, positions).
    max_seq: usize,
    /// MTP speculative decode, when a head is attached (`attach_mtp`).
    mtp: Option<Box<MtpState>>,
    /// A DFlash block drafter, when one is attached (`attach_dflash`). It
    /// drafts the chain the MTP verify checks, in place of the head's chain.
    draft: Option<Box<crate::dflash::DraftState>>,
    /// How every sparse-attention layer (and the MTP head's) stores K/V.
    kv_mode: QsaKvMode,
    /// Every resident session. `state` / `history` / the scratch logits above are
    /// the ACTIVE session's slot; the rest are parked here (batching plan, P1).
    sessions: Sessions,
    /// `[rows, max rank]` f32 scratch every attached LoRA site shares.
    lora_t: Option<GpuTensor>,
    /// Embedding deltas merged into `embed`: `(id, scale applied, [(a, b)])`,
    /// kept so a scale change or detach can take them back out.
    lora_embed: Vec<(String, f32, Vec<(Vec<f32>, Vec<f32>)>)>,
}

/// The session the single-session serving path runs in, and the one a slot falls
/// back to when every other session is released. Never released itself.
pub const DEFAULT_SESSION: &str = "__legacy_generate__";

/// A session out of the slot: everything a later `activate` must restore.
struct ParkedSession {
    state: TrunkState,
    history: Vec<u32>,
    /// `[vocab]` — the slot's last-row logits when it was parked, so a request
    /// that prefilled earlier can decode without re-running the forward.
    logits: GpuTensor,
    prefix_hash: Option<SequenceStatePrefixHash>,
    epoch: u64,
}

#[derive(Default)]
struct Sessions {
    parked: HashMap<String, ParkedSession>,
    /// The session in the slot, if any: `(id, prefix_hash, allocation epoch)`.
    active: Option<(String, Option<SequenceStatePrefixHash>, u64)>,
    next_epoch: u64,
    /// Positions a session about to be ALLOCATED needs (prompt + max_tokens),
    /// consumed when its state is built. Absent = the model's `max_seq`.
    reserved: HashMap<String, usize>,
    /// The last lone-session batch step was a speculative HIT: its logits came
    /// from a verify already run, at no trunk forward.
    last_free: bool,
    /// The session the MTP head cache (and a pending `due` prompt tail)
    /// describes; `None` when it describes nothing.
    mtp_owner: Option<String>,
}

impl Sessions {
    fn epoch(&mut self) -> u64 {
        self.next_epoch += 1;
        self.next_epoch
    }
}

/// Counters for MTP speculation. A `verify` is one 2-row trunk forward; each
/// one is followed by exactly one `hit` (the draft was the next token, so that
/// step cost no forward) or one `miss` (rolled back), except a verify still
/// pending when generation stopped.
#[derive(Clone, Copy, Debug, Default)]
pub struct MtpStats {
    pub verifies: u64,
    pub hits: u64,
    pub misses: u64,
}

/// A verify's second row: the trunk has already run `draft` at `pos`.
struct Pending {
    /// Position of the verify's row 0.
    pos0: usize,
    /// The chain verified as rows 1..=k.
    drafts: Vec<u32>,
    /// The row the next step should consume.
    next: usize,
    /// Draft confidences (`HIPFIRE_QWEN4EXP_MTP_LOG` only; diagnostic).
    probs: Vec<f32>,
}

/// `HIPFIRE_QWEN4EXP_MTP_LOG=<file>`: one JSON line per verify with each
/// draft's top-1 probability and how many drafts the history accepted.
fn mtp_log(p: &Pending, accepted: usize) {
    static F: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    let f = F.get_or_init(|| {
        let path = std::env::var("HIPFIRE_QWEN4EXP_MTP_LOG").ok()?;
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()
            .map(std::sync::Mutex::new)
    });
    if let Some(f) = f {
        use std::io::Write;
        // `t`: microseconds since the first logged verify, so a log gives the
        // served wall time per round by width (host + GPU, as a client sees it).
        static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let t = T0
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_micros();
        let _ = writeln!(
            f.lock().unwrap(),
            "{{\"p\":{:?},\"acc\":{accepted},\"t\":{t}}}",
            p.probs
        );
    }
}

/// Everything MTP speculation holds. Boxed: it is ~3 GB of head on the GPU and
/// a backend without one should not carry the fields.
struct MtpState {
    head: crate::mtp_gpu::MtpWeightsGpu,
    /// A chained draft below this confidence is dropped and ends the chain.
    /// It is the head's calibration, so the sidecar carries it
    /// (`mtp_draft_min_prob` in its metadata); [`MTP_TAU_STOCK`] without.
    tau: f32,
    scratch: crate::mtp_gpu::MtpScratchGpu,
    /// The head's OWN attention cache — it is a full QSA layer.
    cache: crate::attn_gpu::QsaCache,
    /// `[vocab]` — the head's draft logits through the shared `lm_head`.
    logits: GpuTensor,
    /// `[1]` i32 — the draft's argmax, so 4 bytes cross to the host, not 1 MB.
    pick: GpuTensor,
    /// Chunk-wide scratch for writing the head cache over a prompt.
    hb: BatchScratch,
    /// Two-row scratch for verifies (a separate one: the prefill scratch's
    /// all-position logits would be 512 x vocab for a 2-row forward).
    vb: BatchScratch,
    ckpt: crate::prefill_gpu::Row0Checkpoint,
    /// The head's output stream, copied as the next chained step's input.
    chain: GpuTensor,
    /// The draft scores a shortlist of the trunk's `lm_coarse` exactly instead
    /// of reading the whole 0.68 GB Q8_0 head per step.
    coarse: bool,
    /// The draft's own 1-bit (sign) tier: half the bytes of the 2-bit one per
    /// draft step, and the draft only needs its argmax inside the rescored
    /// shortlist (Flash-Next MTP_K=7: 45.3 -> 45.85 tok/s). The trunk's verify,
    /// which must be exact, keeps the 2-bit `lm_coarse`.
    /// `HIPFIRE_QWEN4EXP_MTP_DRAFT_BITS=2` is the debug way back.
    draft_tier: Option<hipfire_rdna::lmhead_twostage::LmheadCoarse>,
    pending: Option<Pending>,
    /// Head-cache rows HITs still owe: `(first verify row, first position,
    /// tokens)`, consecutive. Written by [`Qwen4ExpBackend::mtp_flush_owed`] as
    /// one batched `mtp_cache_rows` before anything reads the head cache or
    /// overwrites the verify rows (one per HIT cost a head forward each).
    owed: Option<(usize, usize, Vec<u32>)>,
    /// `(pos0, rows)` of the prefill's last chunk, whose head rows
    /// ([`Qwen4ExpBackend::mtp_prefill_rows`]) are still to be written.
    due: Option<(usize, usize)>,
    /// Test hook: drafts by absolute position instead of the head's.
    script: Option<Vec<u32>>,
    stats: MtpStats,
}

impl MtpState {
    fn free(self, gpu: &mut Gpu) {
        let Self {
            head,
            scratch,
            cache,
            logits,
            pick,
            hb,
            vb,
            ckpt,
            chain,
            coarse: _,
            draft_tier,
            pending: _,
            owed: _,
            due: _,
            script: _,
            stats: _,
            tau: _,
        } = self;
        let _ = gpu.free_tensor(chain);
        if let Some(c) = draft_tier {
            let _ = gpu.free_tensor(c.q4);
            let _ = gpu.free_tensor(c.scales);
        }
        head.free(gpu);
        scratch.free(gpu);
        cache.free(gpu);
        let _ = gpu.free_tensor(logits);
        let _ = gpu.free_tensor(pick);
        hb.free(gpu);
        vb.free(gpu);
        ckpt.free(gpu);
    }
}

/// Which forward a step takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    /// The rows go through the batched prefill scratch.
    Batch { all_logits: bool },
    /// `[token, draft]` through the verify scratch, with a row-0 checkpoint.
    Verify,
}

/// Tokens per batched prefill chunk. Every routed expert hit in a chunk is read
/// once for the whole chunk, so bigger amortises the expert sweep further. With
/// the MoE, QSA attention and cache writes batched over the chunk, 2048 beats
/// 512 on a 4.5K-token prompt (warm 23.5 -> 21.8 s, cold 50.4 -> 44.6 s on
/// gfx1151). 4096 since the gate_up tile kernel dequantizes each weight
/// fragment once per 64 token rows: a 2760-token prompt as one chunk 4266 ->
/// 4092 ms, and the expert GEMM at 4096 rows is 16.3 ms against 2 x 10.1 ms at
/// 2048 (`bench_moe_tiles`). The scratch is f32 and sized for every routed row: 4.1 GB
/// on Flash-Next at 4096 rows.
const PREFILL_CHUNK: usize = 4096;
/// Rows of the MTP head's batch scratch (its prompt-cache pass runs in pieces).
const MTP_CACHE_ROWS: usize = 512;

/// [`PREFILL_CHUNK`], or `HIPFIRE_QWEN4EXP_PREFILL_CHUNK` (debug override, for
/// sweeping the chunk size).
fn prefill_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v: &usize| v >= 16)
            .unwrap_or(PREFILL_CHUNK)
    })
}

/// How the head folds the token embedding into the trunk's streams: the
/// reading that measured 60.9% acceptance on the shipped 180B.
const MTP_FUSION: crate::mtp::Fusion = crate::mtp::Fusion::BroadcastAllStreams;

/// Shortlist size of the draft head's two-stage lm_head;
/// `HIPFIRE_QWEN4EXP_MTP_COARSE_TOPK=0` keeps the full GEMV. 128: with the
/// 1-bit draft tier, 64 rows lost draft hits on Qwen4-35B-A3B (MTP_K=7 1-bit
/// 64 / 2-bit 64 / 1-bit 128: 67.3 / 67.1 / 68.9 tok/s, the last with the
/// 2-bit tier's acceptance); the extra 64 rescored rows are ~0.3 MB.
fn mtp_coarse_topk() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_MTP_COARSE_TOPK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

/// Coarse tier of a Q8_0 `[vocab, hidden]` head, built once on the host from
/// the resident blocks: 2-bit for the trunk, 1-bit when `draft_only`. None for
/// any other dtype or on failure: the reader falls back as before.
fn build_q8_coarse(
    gpu: &mut Gpu,
    w: &hipfire_runtime::weights::WeightTensor,
    draft_only: bool,
) -> Option<hipfire_rdna::lmhead_twostage::LmheadCoarse> {
    if w.gpu_dtype != hipfire_rdna::DType::Q8_0 || w.k % 32 != 0 {
        return None;
    }
    let (vocab, hidden) = (w.m, w.k);
    let nb = hidden / 32;
    let bytes = gpu.download_raw(&w.buf, vocab * nb * 34).ok()?;
    // 2-bit: the coarse tier only has to keep the argmax inside the top-K the
    // Q8 pass rescores exactly; at 2 bits it reads half the bytes of the 4-bit
    // tier per draft step (Flash-Next served +3-4%, acceptance unchanged).
    // HIPFIRE_QWEN4EXP_MTP_COARSE_BITS=4 is the diagnostic way back.
    let bits = if draft_only {
        1
    } else {
        std::env::var("HIPFIRE_QWEN4EXP_MTP_COARSE_BITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
    };
    let built = hipfire_rdna::lmhead_twostage::build_lmhead_coarse_rows(
        gpu,
        vocab,
        hidden,
        bits,
        |v, dst| {
            let row = &bytes[v * nb * 34..(v + 1) * nb * 34];
            for b in 0..nb {
                let blk = &row[b * 34..(b + 1) * 34];
                let s = hipfire_runtime::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    dst[b * 32 + i] = (blk[2 + i] as i8) as f32 * s;
                }
            }
        },
    );
    match built {
        Ok(c) => {
            eprintln!(
                "qwen4_exp: MTP draft head two-stage (coarse q{bits} [{vocab}, {hidden}], top-K {})",
                mtp_coarse_topk()
            );
            Some(c)
        }
        Err(e) => {
            eprintln!("qwen4_exp: MTP draft head coarse tier failed ({e}); full GEMV");
            None
        }
    }
}

/// `HIPFIRE_QWEN4EXP_PER_TOKEN_PREFILL=1` — DEBUG A/B only: prefill through the
/// per-token decode step, the pre-batching path, to difference against it.
fn per_token_prefill() -> bool {
    std::env::var("HIPFIRE_QWEN4EXP_PER_TOKEN_PREFILL").as_deref() == Ok("1")
}

impl Qwen4ExpBackend {
    /// Build a backend from an artifact. The [`ServingFactory`] below is a thin
    /// wrapper over this, so the daemon path and any direct driver construct the
    /// SAME object — a test that exercises one is exercising the other.
    /// Load with the family's default KV (`kv_cache=auto` = KVarN-8).
    pub fn load(gpu: &mut Gpu, hfq: &mut HfqFile, max_seq: usize) -> Result<Self, String> {
        Self::load_with_kv(gpu, hfq, max_seq, QsaKvMode::from_setting("auto"))
    }

    /// [`Self::load`] with the sparse-attention KV storage chosen explicitly.
    pub fn load_with_kv(
        gpu: &mut Gpu,
        hfq: &mut HfqFile,
        max_seq: usize,
        kv: QsaKvMode,
    ) -> Result<Self, String> {
        Self::load_inner(gpu, hfq, max_seq, NGRAM_HOST_BUDGET_BYTES, kv)
    }

    /// [`Self::load`] with the resident/streamed threshold overridden.
    ///
    /// Exists so a test can force the STREAMED path on a small artifact and
    /// difference it against the resident one. Without that, the streaming row
    /// addressing (shard split, row-in-shard, element offset) would only ever run
    /// on the 102 GB model, where a wrong row is an indistinguishable-looking
    /// embedding rather than a failure.
    /// Routed-expert paging counters, or `None` when this model is not paged.
    ///
    /// Exists so a check can prove it is not passing VACUOUSLY: "paged and
    /// resident agree" means nothing if the paged run never actually paged.
    pub fn expert_pager_stats(&self) -> Option<hipfire_runtime::weight_pager::ModulePagerStats> {
        // Registered is NOT the same as used. A bf16 artifact carries a module
        // table like any other, but bf16 has no per-expert device form, so every
        // layer declines the pager and loads resident. Reporting stats then would
        // read as "paged, 0 cold loads" — which is what a silent fallback bug
        // looks like, so the honest answer is `None`.
        if !self.weights.layers.iter().any(|l| l.moe.gate_up.is_paged()) {
            return None;
        }
        let p = self.pager.as_ref()?;
        Some(p.lock().ok()?.module_stats())
    }

    /// Open a routed-expert pager over `hfq`, or `None` when it has no module
    /// table to page from.
    ///
    /// `PerExpertNative` rather than the indexed-MoE default: this arch's
    /// `moe_forward` calls `weight_gemv` once per routed expert with a
    /// `WeightTensor`, so it needs each expert in the layout that dispatch reads
    /// — not the block-interleaved form the indexed kernels want.
    fn build_expert_pager(
        gpu: &Gpu,
        hfq: &HfqFile,
    ) -> Result<Option<crate::moe_gpu::ExpertPager>, String> {
        use hipfire_runtime::weight_pager::{
            ExpertResidentLayout, PagerConfig, ResidencyPolicy, WeightPager,
        };
        if hfq.modules().is_empty() {
            return Ok(None);
        }
        // Debug escape hatch, not a user knob. Paged and resident must produce
        // identical logits, and that is only checkable if the resident path can
        // still be reached on an artifact that carries a module table — which,
        // since the quantizer emits one, is now every artifact.
        if matches!(
            std::env::var("HIPFIRE_QWEN4EXP_PAGED_EXPERTS")
                .ok()
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        ) {
            return Ok(None);
        }
        // The env var is a debug override of the budget; otherwise hold every
        // routed expert when they fit (`fit_expert_budget`).
        let residency = ResidencyPolicy::expert_lru(Some(
            std::env::var("HIPFIRE_QWEN4EXP_EXPERT_CACHE_BYTES")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .filter(|b| *b > 0)
                .unwrap_or_else(|| {
                    let need = hipfire_runtime::weight_pager::module_table_resident_bytes(
                        hfq,
                        ExpertResidentLayout::PerExpertNative,
                    );
                    let free = hipfire_rdna::pool::admissible_free(&gpu.hip, gpu.integrated)
                        .map_or(0, |f| f as u64);
                    let b = fit_expert_budget(need, free);
                    eprintln!(
                        "qwen4_exp: expert cache {:.1} GiB (table {:.1} GiB, admissible {:.1} GiB)",
                        b as f64 / GIB,
                        need as f64 / GIB,
                        free as f64 / GIB
                    );
                    b
                }),
        ));
        let mut pager = WeightPager::with_env_transport(
            hfq.path(),
            PagerConfig {
                expert_layout: ExpertResidentLayout::PerExpertNative,
                residency,
                trace: matches!(
                    std::env::var("HIPFIRE_QWEN4EXP_EXPERT_CACHE_TRACE")
                        .ok()
                        .as_deref(),
                    Some("1" | "true" | "on" | "yes")
                ),
            },
        )
        .map_err(|e| format!("qwen4_exp: open expert module pager: {e}"))?;
        let n = pager
            .register_expert_modules(hfq.modules().iter().cloned())
            .map_err(|e| format!("qwen4_exp: register expert modules: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        // Registered, not necessarily used — whether a layer takes the pager
        // depends on its quant type having a per-expert device form. Worded so it
        // does not claim more than it knows.
        eprintln!("qwen4_exp: module table: {n} routed expert modules available to page");
        Ok(Some(std::sync::Arc::new(std::sync::Mutex::new(pager))))
    }

    pub fn load_with_ngram_budget(
        gpu: &mut Gpu,
        hfq: &mut HfqFile,
        max_seq: usize,
        ngram_host_budget: u64,
    ) -> Result<Self, String> {
        Self::load_inner(
            gpu,
            hfq,
            max_seq,
            ngram_host_budget,
            QsaKvMode::from_setting("auto"),
        )
    }

    fn load_inner(
        gpu: &mut Gpu,
        hfq: &mut HfqFile,
        max_seq: usize,
        ngram_host_budget: u64,
        kv_mode: QsaKvMode,
    ) -> Result<Self, String> {
        let cfg = Qwen4Exp::config_from_hfq(hfq)?;
        // PAGED ROUTED EXPERTS, when the artifact was repacked with a module
        // table. Presence of the table IS the switch: routed experts are 97.3%
        // of this trunk, so an artifact that carries the table was repacked in
        // order to be paged, and one that does not cannot be. There is nothing
        // for a flag to choose between.
        let pager = Self::build_expert_pager(gpu, hfq)?;
        let weights = {
            let reader = HfqTensorReader { hfq };
            TrunkWeights::upload_paged(gpu, &cfg, &reader, pager.as_ref())
                .map_err(|e| format!("qwen4_exp: {e:?}"))?
        };
        let max_seq = max_seq.min(cfg.max_position).max(1);
        let state = TrunkState::with_kv(gpu, &cfg, max_seq, kv_mode)
            .map_err(|e| format!("qwen4_exp state: {e:?}"))?;
        let scratch = TrunkScratch::new(gpu, &cfg, max_seq)
            .map_err(|e| format!("qwen4_exp scratch: {e:?}"))?;

        let reader = HfqTensorReader { hfq };
        let embed = reader.read("model.language_model.embed_tokens.weight")?;
        // Resident when the table fits the host budget, streamed when it does not.
        // This is what lets the shipped checkpoint load at all: its table is 102 GB.
        let ngram = match cfg.ngram.as_ref() {
            None => NgramSource::None,
            Some(n) if Self::ngram_bytes(n) <= ngram_host_budget => {
                NgramSource::Resident(load_ngram_table(&reader, &cfg)?)
            }
            Some(n) => {
                // Re-open the artifact so the backend owns a handle that outlives
                // the factory's borrow. `HfqShardRows::new` validates the shard
                // encoding up front, so an unsupported one is refused here rather
                // than on the first token.
                let path = hfq.path().to_path_buf();
                let own = HfqFile::open(&path).map_err(|e| {
                    format!(
                        "qwen4_exp: reopening {} for streamed n-gram rows: {e}",
                        path.display()
                    )
                })?;
                let hasher = NgramHasher::from_config(n, cfg.vocab as u64, cfg.eos_token_id);
                HfqShardRows::new(&own, &hasher, n.layer_idx)?;
                NgramSource::Streamed {
                    hfq: Box::new(own),
                    hasher: Box::new(hasher),
                    layer: n.layer_idx,
                }
            }
        };
        let eos = cfg.eos_token_id;
        Ok(Self {
            cfg,
            weights,
            state,
            scratch,
            embed,
            ngram,
            history: Vec::new(),
            eos,
            pager,
            warm_resume: None,
            warmed: false,
            batch: None,
            chunk_rows: prefill_chunk().min(max_seq),
            max_seq,
            mtp: None,
            draft: None,
            kv_mode,
            sessions: Sessions {
                active: Some((DEFAULT_SESSION.to_string(), None, 0)),
                ..Sessions::default()
            },
            lora_t: None,
            lora_embed: Vec::new(),
        })
    }

    /// Attach an imported weight-site adapter (`hipfire lora convert`). Deltas
    /// on `o_proj` / GDN `out_proj` / the shared expert's `down` run as runtime
    /// sites after those projections; embedding deltas merge into the host
    /// table (permanently: `detach_lora` cannot take those back). An adapter
    /// naming any other weight is refused whole, before anything changes.
    pub fn attach_lora(
        &mut self,
        gpu: &mut Gpu,
        adapter: &hipfire_steer::lora::LoraAdapter,
    ) -> Result<String, String> {
        use crate::lora::{plan, upload_site, Site};
        use crate::trunk_gpu::TokenMixer;
        use hipfire_steer::lora::LoraTarget;
        let embed_name = "model.language_model.embed_tokens.weight";
        let (sites, embed) = plan(adapter, embed_name)?;
        let (hidden, vocab) = (self.cfg.hidden, self.embed.len() / self.cfg.hidden.max(1));
        // Validate every delta against the weight it lands on first.
        let dims = |l: usize, s: Site| -> Option<(usize, usize)> {
            let lw = self.weights.layers.get(l)?;
            let w = match (s, &lw.mixer) {
                (Site::AttnOut, TokenMixer::Qsa(q)) => &q.o_proj,
                (Site::GdnOut, TokenMixer::Gdn(g)) => &g.out_proj,
                (Site::SharedDown, _) => &lw.moe.shared_down,
                (Site::PleKey, _) => &lw.ple.as_ref()?.key_proj,
                (Site::PleValue, _) => &lw.ple.as_ref()?.value_proj,
                (Site::ExpertDown(e), _) if e < self.cfg.moe.num_experts => {
                    return Some((hidden, self.cfg.moe.intermediate));
                }
                (Site::ExpertGateUp(e), _) if e < self.cfg.moe.num_experts => {
                    return Some((2 * self.cfg.moe.intermediate, hidden));
                }
                _ => return None,
            };
            Some((w.m, w.k))
        };
        for &(l, s, i) in &sites {
            let d = &adapter.deltas[i];
            let out_side = matches!(d.target, LoraTarget::WeightOut { .. });
            let (m, k) = dims(l, s).ok_or_else(|| format!("lora: layer {l} has no {s:?}"))?;
            let (din, dout) = (d.a[0].len(), d.b[0].len());
            let want_in = if out_side { m } else { k };
            if din != want_in
                || dout != m
                || d.a.iter().any(|v| v.len() != din)
                || d.b.iter().any(|v| v.len() != dout)
            {
                return Err(format!(
                    "lora: layer {l} {s:?}: delta {dout}x{din} does not fit the weight {m}x{k}"
                ));
            }
        }
        for &i in &embed {
            let d = &adapter.deltas[i];
            if d.a[0].len() != hidden || d.b[0].len() != vocab {
                return Err(format!(
                    "lora: embedding delta does not fit [{vocab}, {hidden}]"
                ));
            }
        }
        let rank = sites
            .iter()
            .map(|&(_, _, i)| adapter.deltas[i].rank())
            .max()
            .unwrap_or(0);
        let mut touched = std::collections::BTreeSet::new();
        let mut experts: std::collections::BTreeMap<usize, Vec<crate::lora::ExpertDelta>> =
            Default::default();
        for &(l, s, i) in &sites {
            let d = &adapter.deltas[i];
            let out_side = matches!(d.target, LoraTarget::WeightOut { .. });
            match s {
                Site::ExpertDown(e) | Site::ExpertGateUp(e) => {
                    let gu = matches!(s, Site::ExpertGateUp(_));
                    experts
                        .entry(l)
                        .or_default()
                        .push((e, gu, &d.a, &d.b, out_side));
                    continue;
                }
                _ => {}
            }
            let site = upload_site(gpu, &adapter.id, adapter.scale, &d.a, &d.b, out_side)
                .map_err(|e| format!("lora: upload: {e:?}"))?;
            let lw = &mut self.weights.layers[l];
            match (s, &mut lw.mixer) {
                (Site::AttnOut, TokenMixer::Qsa(q)) => q.lora.push(site),
                (Site::GdnOut, TokenMixer::Gdn(g)) => g.lora.push(site),
                (Site::SharedDown, _) => {
                    lw.moe.lora.push(site);
                    touched.insert(l);
                }
                (Site::PleKey, _) => lw.ple.as_mut().expect("validated").klora.push(site),
                (Site::PleValue, _) => lw.ple.as_mut().expect("validated").vlora.push(site),
                _ => unreachable!("validated above"),
            }
        }
        for (l, ds) in &experts {
            self.weights.layers[*l]
                .moe
                .elora
                .attach(gpu, &adapter.id, adapter.scale, ds)
                .map_err(|e| format!("lora: upload: {e:?}"))?;
            touched.insert(*l);
        }
        for l in touched {
            self.scratch.moe.drop_table(gpu, l);
        }
        self.rebuild_moe_tables(gpu);
        if !embed.is_empty() {
            let pairs: Vec<(Vec<f32>, Vec<f32>)> = embed
                .iter()
                .flat_map(|&i| {
                    let d = &adapter.deltas[i];
                    d.a.iter().cloned().zip(d.b.iter().cloned())
                })
                .collect();
            merge_embed(&mut self.embed, hidden, &pairs, adapter.scale);
            self.lora_embed
                .push((adapter.id.clone(), adapter.scale, pairs));
        }
        self.rebind_lora_scratch(gpu, rank)?;
        Ok(format!(
            "lora {:?}: {} runtime sites, {} embedding deltas merged",
            adapter.id,
            sites.len(),
            embed.len()
        ))
    }

    /// Every site's deltas, mutable, for scale changes and removal.
    fn lora_sites_mut(&mut self) -> Vec<&mut crate::lora::SiteLoras> {
        use crate::trunk_gpu::TokenMixer;
        let mut v = Vec::new();
        for lw in &mut self.weights.layers {
            match &mut lw.mixer {
                TokenMixer::Qsa(q) => v.push(&mut q.lora),
                TokenMixer::Gdn(g) => v.push(&mut g.lora),
            }
            v.push(&mut lw.moe.lora);
            v.extend(lw.moe.elora.all_mut());
            if let Some(p) = lw.ple.as_mut() {
                v.push(&mut p.klora);
                v.push(&mut p.vlora);
            }
        }
        v
    }

    /// Set adapter `id`'s intensity (0 disables, 1 nominal). False if unknown.
    pub fn set_lora_scale(&mut self, id: &str, scale: f32) -> bool {
        let mut hit = false;
        for s in self.lora_sites_mut() {
            hit |= s.set_scale(id, scale);
        }
        let hidden = self.cfg.hidden;
        for (eid, applied, pairs) in self.lora_embed.iter_mut().filter(|e| e.0 == id) {
            let _ = eid;
            merge_embed(&mut self.embed, hidden, pairs, scale - *applied);
            *applied = scale;
            hit = true;
        }
        hit
    }

    /// Remove adapter `id`: its runtime sites, and its embedding merge undone.
    pub fn detach_lora(&mut self, gpu: &mut Gpu, id: &str) -> bool {
        let mut hit = false;
        let mut freed_shared = Vec::new();
        for (l, lw) in self.weights.layers.iter_mut().enumerate() {
            match &mut lw.mixer {
                crate::trunk_gpu::TokenMixer::Qsa(q) => hit |= q.lora.remove(gpu, id),
                crate::trunk_gpu::TokenMixer::Gdn(g) => hit |= g.lora.remove(gpu, id),
            }
            if let Some(p) = lw.ple.as_mut() {
                hit |= p.klora.remove(gpu, id);
                hit |= p.vlora.remove(gpu, id);
            }
            let shared = lw.moe.lora.remove(gpu, id);
            let routed = lw.moe.elora.remove(gpu, id);
            if shared || routed {
                hit = true;
                freed_shared.push(l);
            }
        }
        let hidden = self.cfg.hidden;
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.lora_embed)
            .into_iter()
            .partition(|e| e.0 == id);
        self.lora_embed = keep;
        for (_, applied, pairs) in gone {
            merge_embed(&mut self.embed, hidden, &pairs, -applied);
            hit = true;
        }
        for l in freed_shared {
            self.scratch.moe.drop_table(gpu, l);
        }
        self.rebuild_moe_tables(gpu);
        hit
    }

    /// Rebuild dropped expert tables now: traffic alone rebuilds one layer a
    /// forward pass, leaving the layers on mixed routes for dozens of tokens.
    fn rebuild_moe_tables(&mut self, gpu: &mut Gpu) {
        if let Err(e) = crate::moe_gpu::build_all_moe_tables(
            gpu,
            &self.cfg,
            &self.weights.layers,
            &mut self.scratch.moe,
        ) {
            eprintln!("qwen4_exp: expert table rebuild after a LoRA change failed: {e:?}");
        }
    }

    /// Attached adapter ids.
    pub fn lora_ids(&mut self) -> Vec<String> {
        let mut ids: Vec<String> = self
            .lora_sites_mut()
            .iter()
            .flat_map(|s| s.ids().map(String::from).collect::<Vec<_>>())
            .collect();
        ids.extend(self.lora_embed.iter().map(|e| e.0.clone()));
        ids.sort();
        ids.dedup();
        ids
    }

    /// (Re)size the shared scratch for the largest rank and the largest row
    /// count a forward hands one site (a prefill chunk), and point every site
    /// at it.
    fn rebind_lora_scratch(&mut self, gpu: &mut Gpu, rank: usize) -> Result<(), String> {
        let rank = self
            .lora_sites_mut()
            .iter()
            .map(|s| s.max_rank())
            .max()
            .unwrap_or(0)
            .max(rank);
        if rank == 0 {
            return Ok(());
        }
        let rows = self.chunk_rows.max(512);
        if let Some(t) = self.lora_t.take() {
            let _ = gpu.free_tensor(t);
        }
        let (t, cap) =
            crate::lora::scratch(gpu, rows, rank).map_err(|e| format!("lora scratch: {e:?}"))?;
        for s in self.lora_sites_mut() {
            s.bind_scratch(&t, cap);
        }
        self.lora_t = Some(t);
        Ok(())
    }

    /// Host bytes the n-gram table would occupy if held resident.
    fn ngram_bytes(n: &crate::config::NgramConfig) -> u64 {
        let (_, _, padded) = hipfire_arch_qwen4exp_spec::ngram_head_layout(
            n.vocab_size_base,
            n.heads(),
            n.divisible_by,
        );
        padded * n.head_dim() as u64 * 4
    }

    pub fn config(&self) -> &Qwen4ExpConfig {
        &self.cfg
    }

    /// Device dtype the ROUTED EXPERTS are resident in.
    ///
    /// Worth surfacing because the difference is invisible from the logits: an
    /// artifact whose experts were dequantised to f32 serves exactly as well and
    /// costs ~8x the memory. On the shipped geometry the experts are 97.3% of the
    /// trunk, so this one value decides whether the model fits.
    /// One row of the trunk's embedding table, `[hidden]`.
    ///
    /// The MTP head shares it (`mtp_use_dedicated_embeddings` is false), so the
    /// probe and any future drafter need the same rows the trunk gathers.
    pub fn embed_row(&self, token: u32) -> &[f32] {
        let h = self.cfg.hidden;
        let o = token as usize * h;
        &self.embed[o..o + h]
    }

    /// The uploaded trunk weights, for building a calibration capture map.
    pub fn weights(&self) -> &TrunkWeights {
        &self.weights
    }

    /// Apply the trunk's `lm_head` to an arbitrary collapsed hidden.
    ///
    /// The MTP head shares this head (`mtp_use_dedicated_embeddings` is false),
    /// so a draft's logits must come from the same matrix the trunk uses — a
    /// separate copy would drift and make acceptance meaningless.
    pub fn logits_of(&self, gpu: &mut Gpu, hidden: &GpuTensor) -> Result<Vec<f32>, String> {
        hipfire_runtime::weights::weight_gemv(
            gpu,
            &self.weights.lm_head,
            hidden,
            self.scratch.logits(),
        )
        .map_err(|e| format!("qwen4_exp lm_head: {e:?}"))?;
        gpu.download_f32(self.scratch.logits())
            .map_err(|e| format!("qwen4_exp logits download: {e:?}"))
    }

    /// Last-position logits, `[vocab]`.
    pub fn trunk_logits(&self) -> &GpuTensor {
        self.scratch.logits()
    }

    /// The trunk's wide residual and collapsed hidden from the last step.
    ///
    /// Exposed for the MTP probe: the head reads the wide stream, and its own
    /// output is compared against the collapsed one.
    pub fn trunk_states(&self) -> (&GpuTensor, &GpuTensor) {
        (self.scratch.wide(), self.scratch.collapsed())
    }

    pub fn routed_expert_dtype(&self) -> Option<hipfire_rdna::DType> {
        self.weights.layers.first().map(|l| l.moe.gate_up.dtype())
    }

    /// Run `history[pos0..]` through the trunk, leaving the last position's
    /// logits on the GPU. One row takes the decode step; more take the batched
    /// layer-major forward (`prefill_gpu`). `all_logits` forces the batched path
    /// and also keeps every row's logits in the batch scratch.
    ///
    /// `self` is destructured so the n-gram provider (which borrows `ngram`) and
    /// the mutable trunk state are disjoint borrows rather than two of `self`.
    fn forward(&mut self, gpu: &mut Gpu, pos0: usize, all_logits: bool) -> Result<(), String> {
        self.run_rows(gpu, pos0, Rows::Batch { all_logits })
    }

    fn run_rows(&mut self, gpu: &mut Gpu, pos0: usize, mode: Rows) -> Result<(), String> {
        let all_logits = matches!(mode, Rows::Batch { all_logits: true } | Rows::Verify);
        let Self {
            cfg,
            weights,
            state,
            scratch,
            embed,
            ngram,
            history,
            eos,
            // Reached through the expert stacks, not from here.
            pager: _,
            warm_resume: _,
            warmed: _,
            batch,
            chunk_rows,
            max_seq: _,
            mtp,
            draft: _,
            kv_mode: _,
            sessions: _,
            lora_t: _,
            lora_embed: _,
        } = self;
        let resident;
        let streamed;
        let rows: Option<&dyn NgramRows> = match ngram {
            NgramSource::None => None,
            NgramSource::Resident(t) => {
                resident = ResidentRows { table: t };
                Some(&resident)
            }
            NgramSource::Streamed { hfq, hasher, layer } => {
                streamed = HfqShardRows::new(hfq, hasher, *layer)?;
                Some(&streamed)
            }
        };
        let n = history.len() - pos0;
        let _trace_rows = hipfire_runtime::dispatch::moe_telemetry::trace_rows(pos0..pos0 + n);
        if mode == Rows::Verify {
            let m = mtp.as_mut().ok_or("qwen4_exp verify without an MTP head")?;
            return prefill_chunk_into(
                gpu,
                cfg,
                weights,
                state,
                scratch,
                &mut m.vb,
                embed,
                rows,
                history,
                pos0,
                *eos,
                true,
                Some(&mut m.ckpt),
            )
            .map_err(|e| format!("qwen4_exp verify: {e:?}"));
        }
        if n == 1 && !all_logits {
            return decode_step_into(
                gpu, cfg, weights, state, scratch, embed, rows, history, pos0, *eos,
            )
            .map_err(|e| format!("qwen4_exp decode: {e:?}"));
        }
        if batch.is_none() {
            *batch = Some(
                BatchScratch::new(gpu, cfg, *chunk_rows)
                    .map_err(|e| format!("qwen4_exp prefill scratch: {e:?}"))?,
            );
        }
        let b = batch.as_mut().expect("just allocated");
        prefill_chunk_into(
            gpu, cfg, weights, state, scratch, b, embed, rows, history, pos0, *eos, all_logits,
            None,
        )
        .map_err(|e| format!("qwen4_exp prefill: {e:?}"))
    }

    /// Attach an MTP head (read from `sidecar`, a `<Model>--mtp.<quant>.hfq`).
    /// From then on `decode_step` speculates: see [`Self::spec_decode_step`].
    /// `drafts` (the `mtp_k` setting) is the chain each verify checks, 1..=7.
    pub fn attach_mtp(
        &mut self,
        gpu: &mut Gpu,
        sidecar: &std::path::Path,
        drafts: usize,
    ) -> Result<(), String> {
        let mut hfq = HfqFile::open(sidecar)
            .map_err(|e| format!("qwen4_exp mtp: open {}: {e}", sidecar.display()))?;
        let head = {
            let reader = HfqTensorReader { hfq: &mut hfq };
            crate::mtp_gpu::MtpWeightsGpu::upload(gpu, &self.cfg, &reader)
                .map_err(|e| format!("qwen4_exp mtp: upload head: {e:?}"))?
        };
        self.attach_mtp_weights(gpu, head, drafts)?;
        let own = serde_json::from_str::<serde_json::Value>(&hfq.metadata_json)
            .ok()
            .and_then(|v| v.get("mtp_draft_min_prob")?.as_f64());
        if let (Some(t), None, Some(m)) = (own, mtp_tau_env(), self.mtp.as_mut()) {
            m.tau = t as f32;
            eprintln!("qwen4_exp: MTP chain cutoff {t} (the sidecar's own)");
        }
        Ok(())
    }

    /// [`Self::attach_mtp`] for a head already on the GPU (tests build one from
    /// synthetic weights).
    pub fn attach_mtp_weights(
        &mut self,
        gpu: &mut Gpu,
        head: crate::mtp_gpu::MtpWeightsGpu,
        drafts: usize,
    ) -> Result<(), String> {
        let e = |e: hipfire_rdna::HipError| format!("qwen4_exp mtp state: {e:?}");
        let cfg = &self.cfg;
        // The verify's rows: the token plus its drafts, within the small-batch
        // kernels' 8 rows.
        let rows = drafts.clamp(1, 7) + 1;
        let state = MtpState {
            head,
            tau: mtp_tau_env().unwrap_or(MTP_TAU_STOCK),
            scratch: crate::mtp_gpu::MtpScratchGpu::new(gpu, cfg, self.max_seq).map_err(e)?,
            cache: crate::attn_gpu::QsaCache::with_kv(gpu, cfg, self.max_seq, self.kv_mode)
                .map_err(e)?,
            logits: gpu
                .zeros(&[cfg.vocab], hipfire_rdna::DType::F32)
                .map_err(e)?,
            pick: gpu.zeros(&[2], hipfire_rdna::DType::F32).map_err(e)?,
            // The head's prompt-cache rows run in pieces (`mtp_cache_rows`): a
            // full chunk's scratch here cost 4.1 GB on Flash-Next, which then kept
            // only 110 of its 514 bf16 weight copies.
            hb: BatchScratch::new(gpu, cfg, self.chunk_rows.min(MTP_CACHE_ROWS)).map_err(e)?,
            vb: BatchScratch::new(gpu, cfg, rows).map_err(e)?,
            ckpt: crate::prefill_gpu::Row0Checkpoint::new(gpu, cfg, &self.state, rows)
                .map_err(e)?,
            chain: gpu
                .zeros(
                    &[cfg.gated_residual.count * cfg.hidden],
                    hipfire_rdna::DType::F32,
                )
                .map_err(e)?,
            coarse: mtp_coarse_topk() > 0 && {
                if self.weights.lm_coarse.is_none() {
                    self.weights.lm_coarse = build_q8_coarse(gpu, &self.weights.lm_head, false);
                }
                self.weights.lm_coarse.is_some()
            },
            draft_tier: (mtp_coarse_topk() > 0
                && std::env::var("HIPFIRE_QWEN4EXP_MTP_DRAFT_BITS").as_deref() != Ok("2"))
            .then(|| build_q8_coarse(gpu, &self.weights.lm_head, true))
            .flatten(),
            pending: None,
            owed: None,
            due: None,
            script: None,
            stats: MtpStats::default(),
        };
        if let Some(old) = self.mtp.replace(Box::new(state)) {
            old.free(gpu);
        }
        Ok(())
    }

    /// Speculation counters, when a head is attached.
    pub fn mtp_stats(&self) -> Option<MtpStats> {
        self.mtp.as_ref().map(|m| m.stats)
    }

    /// TEST HOOK: draft `script[pos]` for absolute position `pos` instead of
    /// asking the head. A script of the true continuation makes every verify a
    /// hit, a wrong one makes every verify a miss — the two paths a random
    /// test head would otherwise exercise only by chance.
    #[doc(hidden)]
    pub fn set_draft_script(&mut self, script: Option<Vec<u32>>) {
        if let Some(m) = self.mtp.as_mut() {
            m.script = script;
        }
    }

    /// Write the head's cache over the prompt rows `pos0 .. pos0+n` of the
    /// chunk just run. Row t pairs the trunk's wide state at t with the
    /// embedding of token t+1, so the LAST prompt row is left for the first
    /// draft, which is the first point that token is known.
    fn mtp_prefill_rows(&mut self, gpu: &mut Gpu, pos0: usize, n: usize) -> Result<(), String> {
        let total = self.history.len();
        let k = n.min(total.saturating_sub(1).saturating_sub(pos0));
        let Some(m) = self.mtp.as_mut() else {
            return Ok(());
        };
        if k == 0 {
            return Ok(());
        }
        if let Some(b) = self.batch.as_ref().filter(|_| n > 1) {
            let _rows = hipfire_runtime::dispatch::moe_telemetry::trace_rows(pos0..pos0 + n);
            crate::prefill_gpu::finish_last_layer(gpu, &self.cfg, &self.weights, b, n)
                .map_err(|e| format!("qwen4_exp last layer: {e:?}"))?;
        }
        let width = self.cfg.gated_residual.count * self.cfg.hidden;
        // A one-row chunk took the decode path, which leaves its wide state in
        // the trunk scratch rather than the batch scratch.
        let wide = match (n, self.batch.as_ref()) {
            (1, _) | (_, None) => self.scratch.wide().sub_offset(0, width),
            (_, Some(b)) => b.wide_rows(&self.cfg, k),
        };
        if let Some(path) = mtp_dump_path() {
            mtp_dump_rows(
                gpu,
                path,
                pos0,
                &self.history[pos0..pos0 + 1 + k],
                &wide,
                k * width,
            )?;
        }
        let mut embeds = Vec::with_capacity(k * self.cfg.hidden);
        for &t in &self.history[pos0 + 1..pos0 + 1 + k] {
            let h = self.cfg.hidden;
            embeds.extend_from_slice(&self.embed[t as usize * h..(t as usize + 1) * h]);
        }
        crate::prefill_gpu::mtp_cache_rows(
            gpu,
            &self.cfg,
            &m.head,
            &m.hb,
            &mut m.cache,
            &wide,
            &embeds,
            pos0,
            k,
            MTP_FUSION,
        )
        .map_err(|e| format!("qwen4_exp mtp prefill: {e:?}"))
    }

    /// One generated token with speculation. Exact under ANY sampler: every
    /// logit row the caller sees comes from the trunk over the true history.
    ///
    /// * VERIFY — chain the head `k` steps (each on its own output stream and
    ///   the token it just drafted) for `d1..dk`, run `[token, d1..dk]` as one
    ///   (k+1)-row forward, hand back row 0's logits, keep rows 1..k pending.
    /// * HIT — the caller's next token IS the next draft: its row already ran,
    ///   so its logits are ready and this step costs no trunk forward at all.
    /// * MISS — restore the state checkpointed after the last matching row,
    ///   then verify the real token.
    fn spec_decode_step(&mut self, gpu: &mut Gpu, token: u32, pos: usize) -> Result<(), String> {
        let vocab = self.cfg.vocab;
        let width = self.cfg.gated_residual.count * self.cfg.hidden;
        let hidden = self.cfg.hidden;
        let ge = |e: hipfire_rdna::HipError| format!("qwen4_exp mtp: {e:?}");
        let m = self.mtp.as_mut().expect("spec_decode_step needs a head");

        if let Some(mut p) = m.pending.take() {
            let i = p.next;
            let n = p.drafts.len() + 1;
            if pos != p.pos0 + i {
                return Err(format!(
                    "qwen4_exp mtp: step at {pos} while rows from {} were pending",
                    p.pos0 + i
                ));
            }
            if p.drafts[i - 1] == token {
                m.stats.hits += 1;
                let lg = m.vb.all_logits().expect("a verify leaves logits");
                gpu.memcpy_dtod_auto(
                    &self.scratch.logits().buf,
                    &lg.sub_offset(i * vocab, vocab).buf,
                    vocab * 4,
                )
                .map_err(ge)?;
                // The head drafted pos from its own stream, not the trunk's;
                // its cache at pos-1 is rewritten from the trunk row that now
                // stands, batched with the other HITs of this verify.
                match m.owed.as_mut() {
                    Some((_, p0, toks)) if *p0 + toks.len() == pos - 1 => toks.push(token),
                    _ => {
                        debug_assert!(m.owed.is_none(), "owed head rows not contiguous");
                        m.owed = Some((i - 1, pos - 1, vec![token]));
                    }
                }
                if !mtp_batch_hits() {
                    self.mtp_flush_owed(gpu)?;
                }
                let m = self.mtp.as_mut().expect("spec_decode_step needs a head");
                if i + 1 < n {
                    p.next = i + 1;
                    m.pending = Some(p);
                } else {
                    mtp_log(&p, n - 1);
                }
                return Ok(());
            }
            // Rows 0..i matched the history; row i's draft did not.
            m.stats.misses += 1;
            self.mtp_flush_owed(gpu)?;
            let m = self.mtp.as_mut().expect("spec_decode_step needs a head");
            mtp_log(&p, i - 1);
            m.ckpt
                .restore(gpu, &mut self.state, pos, i, n)
                .map_err(ge)?;
            self.history.truncate(pos);
            gpu.memcpy_dtod_auto(
                &self.scratch.wide().buf,
                &m.vb.wide_row(&self.cfg, i - 1).buf,
                width * 4,
            )
            .map_err(ge)?;
        }

        self.mtp_flush_owed(gpu)?;
        let m = self.mtp.as_mut().expect("spec_decode_step needs a head");
        // Chain length: what the checkpoint holds, and what still fits.
        let cap = self.state.capacity().unwrap_or(self.max_seq);
        let k = (m.ckpt.rows - 1).min(cap.saturating_sub(pos + 1)).max(1);
        let mut drafts: Vec<u32> = Vec::with_capacity(k);
        let mut probs: Vec<f32> = Vec::new();
        let tau = m.tau;
        // Fixed drafts skip the head: a test script, or a prompt-lookup match.
        // A prompt-lookup continuation, taken past the head's first draft when
        // the two agree on it.
        let pld = match m.script {
            Some(_) => None,
            None => pld_drafts(&self.history, token, k),
        };
        let mut fixed: Option<Vec<u32>> = m.script.as_ref().map(|s| {
            (0..k)
                .map(|j| s.get(pos + 1 + j).copied().unwrap_or(0))
                .collect()
        });
        if let (None, Some(d), Some(t)) = (&fixed, self.draft.as_mut(), self.scratch.taps.as_ref())
        {
            fixed = d
                .draft(
                    gpu,
                    &self.cfg,
                    &self.weights,
                    &self.embed,
                    t,
                    token,
                    pos,
                    k,
                    self.eos,
                )?
                .filter(|v| !v.is_empty());
        }
        match fixed {
            Some(f) => {
                drafts = f;
                // The scripted path skips the head, so keep its cache complete here.
                let e = self.embed[token as usize * hidden..(token as usize + 1) * hidden].to_vec();
                let wide = self.scratch.wide().sub_offset(0, width);
                crate::prefill_gpu::mtp_cache_rows(
                    gpu,
                    &self.cfg,
                    &m.head,
                    &m.hb,
                    &mut m.cache,
                    &wide,
                    &e,
                    pos - 1,
                    1,
                    MTP_FUSION,
                )
                .map_err(|e| format!("qwen4_exp mtp fill: {e:?}"))?;
            }
            None => {
                // Step j drafts pos+1+j at head position pos-1+j. Step 0 reads the
                // trunk's stream at pos-1 (the pairing the head was trained on);
                // later steps read the head's own output stream, as a chained MTP
                // does. Their cache writes at pos.. are provisional: a HIT rewrites
                // each from the trunk row, and a position is only attended after
                // it has been rewritten or redrafted.
                let mut prev = token;
                for j in 0..k {
                    let src = if j == 0 || mtp_chain_trunk() {
                        self.scratch.wide()
                    } else {
                        gpu.memcpy_dtod_auto(&m.chain.buf, &m.scratch.wide().buf, width * 4)
                            .map_err(ge)?;
                        &m.chain
                    };
                    let g_emb = gpu
                        .upload_f32(
                            &self.embed[prev as usize * hidden..(prev as usize + 1) * hidden],
                            &[hidden],
                        )
                        .map_err(ge)?;
                    let r = crate::mtp_gpu::mtp_decode_step(
                        gpu,
                        &self.cfg,
                        &m.head,
                        &mut m.cache,
                        &mut m.scratch,
                        src,
                        &g_emb,
                        pos - 1 + j,
                        MTP_FUSION,
                    );
                    gpu.free_tensor(g_emb).map_err(ge)?;
                    r.map_err(ge)?;
                    let tier = m.draft_tier.as_ref().or(self.weights.lm_coarse.as_ref());
                    match tier.filter(|_| m.coarse) {
                        Some(c) => {
                            hipfire_rdna::lmhead_twostage::lmhead_twostage_serve_q8(
                                gpu,
                                &self.weights.lm_head.buf,
                                c,
                                &m.scratch.collapsed,
                                &m.logits,
                                vocab,
                                hidden,
                                mtp_coarse_topk(),
                            )
                            .map_err(|e| format!("qwen4_exp mtp draft head: {e}"))?;
                        }
                        None => hipfire_runtime::weights::weight_gemv(
                            gpu,
                            &self.weights.lm_head,
                            &m.scratch.collapsed,
                            &m.logits,
                        )
                        .map_err(ge)?,
                    }
                    let gate = tau > 0.0 || mtp_log_on();
                    if gate {
                        gpu.argmax_prob_f32_grid(&m.logits, &m.pick, vocab)
                    } else {
                        gpu.argmax_f32_grid(&m.logits, &m.pick, vocab)
                    }
                    .map_err(ge)?;
                    // The verify gathers each row's n-gram embedding rows from the
                    // streamed table with blocking reads, the GPU idle meanwhile.
                    // Start the reads for the row this step fed in, while the GPU
                    // runs the step (the last draft's row is read cold).
                    let before = if j == 0 {
                        Vec::new()
                    } else {
                        [&[token][..], &drafts[..j - 1]].concat()
                    };
                    ngram_prefetch(
                        &self.ngram,
                        &self.cfg,
                        self.eos,
                        &self.history,
                        &before,
                        prev,
                    );
                    let pk = gpu.download_f32(&m.pick).map_err(ge)?;
                    prev = pk[0].to_bits();
                    // Calibrated: a draft below `tau` is accepted under ~half the
                    // time, less than the verify row it would cost. Drop it and
                    // stop the chain (the first draft always stands).
                    if gate && j > 0 && pk[1] < tau {
                        break;
                    }
                    drafts.push(prev);
                    if gate {
                        probs.push(pk[1]);
                    }
                    if let Some(p) = pld.as_ref().filter(|p| j == 0 && p[0] == prev) {
                        drafts.extend_from_slice(&p[1..]);
                        break;
                    }
                    if gate && pk[1] < tau {
                        break;
                    }
                    if prev == self.eos {
                        break;
                    }
                }
            }
        }
        // Every verify row's n-gram rows, again (WILLNEED on a cached page is
        // ~free): a chain that ran to its cap or to EOS never fed its last
        // draft through a step, and fixed drafts (DFlash, prompt lookup,
        // script) skip the loop, so those rows were read cold in the verify.
        let seq = if verify_prefetch() {
            [&[token][..], &drafts].concat()
        } else {
            Vec::new()
        };
        for j in 0..seq.len() {
            ngram_prefetch(
                &self.ngram,
                &self.cfg,
                self.eos,
                &self.history,
                &seq[..j],
                seq[j],
            );
        }
        m.stats.verifies += 1;
        self.history.push(token);
        self.history.extend_from_slice(&drafts);
        m.pending = Some(Pending {
            pos0: pos,
            drafts,
            next: 1,
            probs,
        });
        self.run_rows(gpu, pos, Rows::Verify)?;
        // The caller wants THIS position's logits: row 0.
        let m = self.mtp.as_ref().expect("still attached");
        let lg = m.vb.all_logits().expect("a verify leaves logits");
        gpu.memcpy_dtod_auto(
            &self.scratch.logits().buf,
            &lg.sub_offset(0, vocab).buf,
            vocab * 4,
        )
        .map_err(ge)
    }

    /// Write the head-cache rows HITs owe (see `MtpState::owed`) in one call.
    fn mtp_flush_owed(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        let Some(m) = self.mtp.as_mut() else {
            return Ok(());
        };
        let Some((r0, p0, toks)) = m.owed.take() else {
            return Ok(());
        };
        let (hidden, n) = (self.cfg.hidden, toks.len());
        let width = self.cfg.gated_residual.count * hidden;
        let e: Vec<f32> = toks
            .iter()
            .flat_map(|&t| {
                self.embed[t as usize * hidden..(t as usize + 1) * hidden]
                    .iter()
                    .copied()
            })
            .collect();
        let wide =
            m.vb.wide_rows(&self.cfg, r0 + n)
                .sub_offset(r0 * width, n * width);
        crate::prefill_gpu::mtp_cache_rows(
            gpu,
            &self.cfg,
            &m.head,
            &m.hb,
            &mut m.cache,
            &wide,
            &e,
            p0,
            n,
            MTP_FUSION,
        )
        .map_err(|e| format!("qwen4_exp mtp fill: {e:?}"))
    }

    /// Positions the active session's state can hold (a batch session is sized
    /// to its request; the legacy session to `max_seq`).
    fn active_cap(&self) -> usize {
        self.state.capacity().unwrap_or(self.max_seq)
    }

    /// The active sequence's confirmed length. A verify puts its drafts in
    /// `history` ahead of confirmation; they count only once a step hits them.
    fn committed_len(&self) -> usize {
        self.mtp
            .as_ref()
            .and_then(|m| m.pending.as_ref())
            .map_or(self.history.len(), |p| p.pos0 + p.next)
    }

    /// Undo a pending verify's unconfirmed rows: the state and history return
    /// to `committed_len()`. The caller's logits (the last confirmed row's)
    /// are untouched.
    fn settle_pending(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.mtp_flush_owed(gpu)?;
        let Some(m) = self.mtp.as_mut() else {
            return Ok(());
        };
        let Some(p) = m.pending.take() else {
            return Ok(());
        };
        let (keep, at) = (p.next, p.pos0 + p.next);
        m.ckpt
            .restore(gpu, &mut self.state, at, keep, p.drafts.len() + 1)
            .map_err(|e| format!("qwen4_exp mtp: {e:?}"))?;
        self.history.truncate(at);
        Ok(())
    }

    /// Drop speculation state at a sequence boundary.
    fn mtp_reset(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.pending = None;
            m.owed = None;
            m.due = None;
            m.cache.reset();
        }
        // Every caller starts or swaps a sequence: the drafter's per-position
        // features no longer describe the slot.
        if let Some(t) = self.scratch.taps.as_mut() {
            t.invalidate();
        }
    }

    /// `(draft calls, microseconds in them)` of an attached DFlash drafter.
    pub fn dflash_stats(&self) -> Option<(u64, u64)> {
        self.draft.as_ref().map(|d| (d.calls, d.micros))
    }

    /// Attach a DFlash drafter (a `<Model>--dflash.<quant>.hfq`). It replaces
    /// the MTP head's draft chain; the verify is unchanged.
    pub fn attach_dflash(
        &mut self,
        gpu: &mut Gpu,
        sidecar: &std::path::Path,
    ) -> Result<(), String> {
        // ponytail: the verify scratch and row-0 checkpoint live in MtpState,
        // so a drafter needs the head attached. Hoist them out if a drafter
        // ever ships for a model with no head.
        if self.mtp.is_none() {
            return Err(
                "qwen4_exp: a DFlash drafter needs the MTP head attached (mtp_mode=on)".into(),
            );
        }
        let (d, taps) = crate::dflash::DraftState::attach(gpu, sidecar, &self.cfg, self.max_seq)?;
        if let Some(old) = self.draft.replace(Box::new(d)) {
            old.free(gpu);
        }
        self.scratch.taps = Some(taps);
        Ok(())
    }

    /// Override the prefill chunk size (capped at `PREFILL_CHUNK`). For tests: a
    /// small chunk puts a chunk boundary inside a short prompt.
    pub fn set_prefill_chunk(&mut self, gpu: &mut Gpu, rows: usize) {
        self.chunk_rows = rows.clamp(1, prefill_chunk());
        if let Some(b) = self.batch.take() {
            b.free(gpu);
        }
    }

    /// Restart the sequence and run `tokens` from position 0, in chunks.
    /// `at_chunk(pos0, n, backend)` runs after each chunk — the scorer reads the
    /// chunk's logits there, before the next chunk overwrites them.
    fn prefill_chunks(
        &mut self,
        gpu: &mut Gpu,
        tokens: &[u32],
        all_logits: bool,
        at_chunk: &mut dyn FnMut(&mut Gpu, usize, usize, &Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("qwen4_exp prefill: empty prompt".to_string());
        }
        self.ensure_active(gpu)?;
        // Replay from scratch: the recurrent state is a function of the whole
        // prefix, so a prefill must start from a reset trunk, not from whatever
        // the previous request left behind.
        self.history.clear();
        self.mtp_reset();
        self.state
            .reset(gpu)
            .map_err(|e| format!("qwen4_exp reset: {e:?}"))?;
        let chunk = if per_token_prefill() && !all_logits {
            1
        } else {
            self.chunk_rows
        };
        // The head's prompt cache pairs row t with token t+1, so the whole
        // prompt must be in `history` before a chunk's head rows are written.
        self.history.extend_from_slice(tokens);
        for (c, part) in tokens.chunks(chunk).enumerate() {
            let pos0 = c * chunk;
            let end = pos0 + part.len();
            // The trunk sees exactly the history up to this chunk's end.
            let rest = self.history.split_off(end);
            let r = self.forward(gpu, pos0, all_logits);
            self.history.extend(rest);
            r?;
            if !all_logits {
                // The last chunk's head rows wait for the first decode step
                // (26-34 ms the first token need not wait for); the next
                // chunk overwrites an earlier one's.
                match self.mtp.as_mut() {
                    Some(m) if end == tokens.len() => m.due = Some((pos0, part.len())),
                    _ => self.mtp_prefill_rows(gpu, pos0, part.len())?,
                }
            }
            hipfire_runtime::prefill_progress::report(end, tokens.len());
            at_chunk(gpu, pos0, part.len(), self)?;
        }
        Ok(())
    }
}

impl SimpleAr for Qwen4ExpBackend {
    fn prefill(&mut self, gpu: &mut Gpu, tokens: &[u32]) -> Result<(), String> {
        // `lm_head_rows` goes two-stage only with a coarse tier, and until now
        // only `attach_mtp` built one: with drafting off `lmhead_twostage` was
        // silently ignored (Qwen4 plain decode: 2.5 ms of a 17 ms token). Built
        // on the first request whose sampler a shortlist can serve.
        self.ensure_lm_coarse(gpu);
        self.prefill_chunks(gpu, tokens, false, &mut |_, _, _, _| Ok(()))
    }

    fn decode_step(&mut self, gpu: &mut Gpu, token: u32, pos: usize) -> Result<(), String> {
        self.ensure_active(gpu)?;
        if let Some((pos0, n)) = self.mtp.as_mut().and_then(|m| m.due.take()) {
            self.mtp_prefill_rows(gpu, pos0, n)?;
        }
        // Speculate when a head is attached and the verify's second row fits.
        if self.mtp.is_some() && pos >= 1 && pos + 1 < self.active_cap() {
            return self.spec_decode_step(gpu, token, pos);
        }
        self.mtp_flush_owed(gpu)?;
        if let Some(m) = self.mtp.as_mut() {
            // Out of room to speculate: a pending draft can no longer be
            // honoured, so undo it before taking the plain step.
            if let Some(p) = m.pending.take() {
                // Keep the rows the history has confirmed, drop the rest.
                let keep = p.next;
                let at = p.pos0 + keep;
                m.ckpt
                    .restore(gpu, &mut self.state, at, keep, p.drafts.len() + 1)
                    .map_err(|e| format!("qwen4_exp mtp: {e:?}"))?;
                self.history.truncate(at);
                if !(at == pos && p.drafts[keep - 1] == token) {
                    m.stats.misses += 1;
                } else {
                    m.stats.hits += 1;
                }
            }
        }
        self.history.push(token);
        self.forward(gpu, pos, false)
    }

    fn logits(&self) -> &GpuTensor {
        self.scratch.logits()
    }

    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }
}

impl ServingBackend for Qwen4ExpBackend {
    fn arch_id(&self) -> u32 {
        ARCH_ID_QWEN4EXP
    }

    fn caps(&self) -> ArchCaps {
        // MTP when a head is attached; nothing else. Cross-request batching is
        // not an `ArchCaps` flag: it is `batch_backend` below plus the spec
        // crate's `ContinuousBatching`. A capability claimed here that the
        // trunk cannot honour is worse than one that is simply absent.
        ArchCaps {
            mtp: self.mtp.is_some(),
            ..ArchCaps::default()
        }
    }

    fn eos_token(&self) -> u32 {
        self.eos
    }

    fn serve(
        &mut self,
        gpu: &mut Gpu,
        tok: &Tokenizer,
        ctx: &mut GenerateCtx,
    ) -> Result<ServeOutcome, String> {
        let eos = self.eos;
        run_simple_ar(gpu, self, tok, eos, ctx)
    }

    fn expert_pager_stats(&self) -> Option<hipfire_runtime::weight_pager::ModulePagerStats> {
        Qwen4ExpBackend::expert_pager_stats(self)
    }

    /// Page routed experts in while idle, 64 modules (~0.1 s) per call, never
    /// evicting: a cold 4.5K prefill otherwise spends ~22 s paging them.
    ///
    /// Paced by memory pressure: pinning ~58 GiB of GTT makes the kernel reclaim
    /// page cache, and filling it flat out stalled tasks enough (PSI) for the
    /// host's memory guard to unload the model. A step that stalls anything
    /// more than 2% of its wall time pauses the warm-up for 2 s.
    fn idle_work(&mut self, gpu: &mut Gpu) -> bool {
        use hipfire_runtime::weight_pager::memory_stall_us;
        use std::time::{Duration, Instant};
        if self.expert_pager_stats().is_none() {
            return false;
        }
        if self.warm_resume.is_some_and(|t| Instant::now() < t) {
            return true;
        }
        let (t0, stall0) = (Instant::now(), memory_stall_us());
        if self.warmed {
            // One layer a step, paced as below.
            let more = match crate::moe_gpu::build_moe_tm(gpu, &self.cfg, &mut self.weights.layers)
            {
                Ok(more) => more,
                Err(e) => {
                    eprintln!("qwen4_exp: prefill expert copies: {e:?}");
                    false
                }
            };
            if !more {
                self.warmed = false;
                let n = &self.weights.layers;
                let gu = n.iter().filter(|l| l.moe.gate_up_tm.is_some()).count();
                let dn = n.iter().filter(|l| l.moe.down_tm.is_some()).count();
                eprintln!("qwen4_exp: prefill expert copies for {gu} layers (down: {dn})");
            } else if let (Some(a), Some(b)) = (stall0, memory_stall_us()) {
                let wall = t0.elapsed().as_micros().max(1) as u64;
                if b.saturating_sub(a) * 50 > wall {
                    self.warm_resume = Some(Instant::now() + Duration::from_secs(2));
                }
            }
            return more;
        }
        let Some(pager) = self.pager.as_ref() else {
            return false;
        };
        let Ok(mut p) = pager.lock() else {
            return false;
        };
        match p.warm_step(gpu, 64) {
            Ok(0) => {
                eprintln!(
                    "qwen4_exp: expert warm-up done, {} of {} modules resident",
                    p.resident_module_count(),
                    p.registered_module_count()
                );
                drop(p);
                match crate::moe_gpu::build_all_moe_tables(
                    gpu,
                    &self.cfg,
                    &self.weights.layers,
                    &mut self.scratch.moe,
                ) {
                    Ok(n) => eprintln!("qwen4_exp: expert tables built for {n} layers"),
                    Err(e) => eprintln!("qwen4_exp: expert tables: {e:?}"),
                }
                self.warmed = true;
                true
            }
            Ok(_) => {
                if let (Some(a), Some(b)) = (stall0, memory_stall_us()) {
                    let wall = t0.elapsed().as_micros().max(1) as u64;
                    if b.saturating_sub(a) * 50 > wall {
                        self.warm_resume = Some(Instant::now() + Duration::from_secs(2));
                    }
                }
                true
            }
            Err(e) => {
                eprintln!("qwen4_exp: expert warm-up stopped: {e}");
                false
            }
        }
    }

    /// Makes arch 26 scorable by the daemon's `kld_eval` (the multi-arch PPL/KLD
    /// path `hipfire eval` drives). Without this the daemon reported "this
    /// architecture cannot produce logits" for a model that decodes fine.
    fn kld_forward(&mut self) -> Option<&mut dyn hipfire_runtime::kld_eval::ChunkScoredForward> {
        if per_token_prefill() {
            // The blanket `SimpleAr` walk: one decode step per position. Kept as
            // the A/B reference for the batched scorer below.
            return Some(self);
        }
        // SAFETY: `BatchedScorer` is `#[repr(transparent)]` over this exact type,
        // so the two references have the same layout and the same lifetime.
        Some(unsafe { &mut *(self as *mut Self as *mut BatchedScorer) })
    }

    fn session_backend(&mut self) -> Option<&mut dyn SessionServingBackend> {
        Some(self)
    }

    fn session_backend_ref(&self) -> Option<&dyn SessionServingBackend> {
        Some(self)
    }

    fn batch_backend(&mut self) -> Option<&mut dyn BatchServingBackend> {
        Some(self)
    }

    fn batch_backend_ref(&self) -> Option<&dyn BatchServingBackend> {
        Some(self)
    }

    fn lora_attach(
        &mut self,
        gpu: &mut Gpu,
        path: &std::path::Path,
        id: Option<&str>,
        scale: Option<f32>,
    ) -> Option<Result<String, String>> {
        let r = hipfire_lora_hfq::read_lora_any(path).and_then(|mut a| {
            if let Some(id) = id {
                a.id = id.to_string();
            }
            if let Some(s) = scale {
                a.scale = s;
            }
            if self.lora_ids().contains(&a.id) {
                return Err(format!("lora: adapter {:?} is already attached", a.id));
            }
            self.attach_lora(gpu, &a)
        });
        Some(r)
    }

    fn lora_set_scale(&mut self, id: &str, scale: f32) -> Option<bool> {
        Some(self.set_lora_scale(id, scale))
    }

    fn lora_detach(&mut self, gpu: &mut Gpu, id: &str) -> Option<bool> {
        Some(self.detach_lora(gpu, id))
    }

    fn lora_list(&mut self) -> Vec<(String, f32)> {
        let mut v: Vec<(String, f32)> = self
            .lora_sites_mut()
            .iter()
            .flat_map(|s| s.scales())
            .collect();
        v.extend(self.lora_embed.iter().map(|e| (e.0.clone(), e.1)));
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v.dedup_by(|a, b| a.0 == b.0);
        v
    }

    fn reset_session(&mut self, gpu: &mut Gpu, _session_id: &str) -> Result<(), String> {
        self.history.clear();
        self.mtp_reset();
        self.state
            .reset(gpu)
            .map_err(|e| format!("qwen4_exp reset: {e:?}"))
    }

    fn unload(self: Box<Self>, gpu: &mut Gpu) {
        let m = *self;
        m.weights.free(gpu);
        if let Some(t) = m.lora_t {
            let _ = gpu.free_tensor(t);
        }
        m.state.free(gpu);
        for (_, p) in m.sessions.parked {
            p.state.free(gpu);
            let _ = gpu.free_tensor(p.logits);
        }
        m.scratch.free(gpu);
        if let Some(b) = m.batch {
            b.free(gpu);
        }
        if let Some(s) = m.mtp {
            s.free(gpu);
        }
        if let Some(d) = m.draft {
            d.free(gpu);
        }
        // The expert stacks deliberately free nothing — the pager owns those
        // buffers, and it outlives any one of them.
        if let Some(pager) = m.pager {
            if let Ok(mut p) = pager.lock() {
                p.free_all(gpu);
            }
        }
    }
}

/// Teacher-forced scoring through the BATCHED forward: every row's logits from
/// one layer-major pass per chunk, instead of the blanket `SimpleAr` walk's one
/// decode step per position.
///
/// A newtype because the blanket `impl<T: SimpleAr> ChunkScoredForward for T`
/// already covers the backend itself and cannot be specialised.
#[repr(transparent)]
pub struct BatchedScorer(Qwen4ExpBackend);

impl hipfire_runtime::kld_eval::ChunkScoredForward for BatchedScorer {
    fn forward_chunk_scored(
        &mut self,
        gpu: &mut Gpu,
        chunk: &[u32],
        scoring_start: usize,
        at_scored: &mut dyn FnMut(&hipfire_runtime::kld_eval::ScoredWindow<'_>),
    ) -> Result<(), String> {
        let n = chunk.len();
        if n < 2 {
            return Ok(());
        }
        let vocab = self.0.cfg.vocab;
        // Row p predicts chunk[p + 1], so the last token is a label only.
        self.0
            .prefill_chunks(gpu, &chunk[..n - 1], true, &mut |gpu, pos0, rows, be| {
                let (lo, hi) = (scoring_start.max(pos0), pos0 + rows);
                if lo >= hi {
                    return Ok(());
                }
                let all = be
                    .batch
                    .as_ref()
                    .and_then(|b| b.all_logits())
                    .ok_or("qwen4_exp scorer: batched forward left no logits")?;
                let view = all.sub_offset((lo - pos0) * vocab, (hi - lo) * vocab);
                let logits = gpu
                    .download_f32(&view)
                    .map_err(|e| format!("qwen4_exp scorer: download logits: {e:?}"))?;
                at_scored(&hipfire_runtime::kld_eval::ScoredWindow {
                    j0: lo - scoring_start,
                    logits: &logits,
                    vocab,
                    nexts: &chunk[lo + 1..hi + 1],
                });
                Ok(())
            })
    }

    fn kld_vocab_size(&self) -> usize {
        self.0.cfg.vocab
    }

    fn final_position_logits(&mut self, gpu: &mut Gpu, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.0.prefill(gpu, tokens)?;
        gpu.download_f32(self.0.logits())
            .map_err(|e| format!("qwen4_exp final logits: {e:?}"))
    }
}

/// `E[v, :] += scale · Σ_j b_j[v] · a_j` over the `(a [hidden], b [vocab])` pairs.
fn merge_embed(embed: &mut [f32], hidden: usize, pairs: &[(Vec<f32>, Vec<f32>)], scale: f32) {
    for (a, b) in pairs {
        for (v, &bv) in b.iter().enumerate() {
            if bv != 0.0 {
                for (e, &av) in embed[v * hidden..(v + 1) * hidden].iter_mut().zip(a) {
                    *e += scale * bv * av;
                }
            }
        }
    }
}

/// The MTP sidecar for `model`: a sibling `<Model>--mtp.<quant>.hfq`, where
/// `<Model>` is the model's human-readable name (left of its `--`). Several
/// quants of the head resolve to the lexically first, so the pick is stable.
pub fn mtp_sidecar(model: &std::path::Path) -> Option<std::path::PathBuf> {
    let name = model.file_name()?.to_str()?;
    let stem = name.split_once("--")?.0;
    let prefix = format!("{stem}--mtp.");
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(model.parent()?)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".hfq"))
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

pub struct Qwen4ExpServingFactory;

pub static QWEN4EXP_SERVING_FACTORY: Qwen4ExpServingFactory = Qwen4ExpServingFactory;

impl ServingFactory for Qwen4ExpServingFactory {
    fn arch_id(&self) -> u32 {
        Qwen4Exp::arch_id()
    }

    fn family(&self) -> &'static str {
        Qwen4Exp::name()
    }

    fn takes_draft(&self) -> bool {
        true
    }

    fn load(
        &self,
        hfq: &mut HfqFile,
        gpu: &mut Gpu,
        options: &ServingFactoryOptions<'_>,
    ) -> Result<FactoryLoadedBackend, String> {
        let max_seq = options.max_seq;
        let kv = QsaKvMode::from_setting(options.kv_mode);
        let mut backend = Qwen4ExpBackend::load_with_kv(gpu, hfq, max_seq, kv)?;
        eprintln!(
            "qwen4_exp: sparse-attention KV = {kv:?} (kv_cache={})",
            options.kv_mode
        );
        // `auto` attaches a head when one sits next to the model. It used to
        // refuse (2026-11-27: a 2-row verify cost 2.08 decode steps, so 1.71
        // tokens a verify lost to plain decode); the verify has been several
        // times cheaper since, and both served models of this family run it.
        match (options.mtp_mode, mtp_sidecar(hfq.path())) {
            ("on" | "auto", Some(side)) => {
                backend.attach_mtp(gpu, &side, options.mtp_k)?;
                eprintln!(
                    "qwen4_exp: MTP speculative decode ON ({}, {} drafts a verify)",
                    side.display(),
                    options.mtp_k.clamp(1, 7)
                );
            }
            ("on", None) => {
                return Err(format!(
                    "mtp_mode=on but no MTP sidecar next to {} (expected <Model>--mtp.<quant>.hfq)",
                    hfq.path().display()
                ));
            }
            _ => {}
        }
        if let Some(side) = options.draft {
            backend.attach_dflash(gpu, side)?;
            eprintln!("qwen4_exp: DFlash drafter ON ({})", side.display());
        }
        let cfg = backend.config();
        let shape = ModelShapeProfile {
            hidden_size: cfg.hidden,
            num_layers: cfg.layers,
            vocab_size: cfg.vocab,
            intermediate_size: cfg.moe.intermediate,
        };
        let profile = PromptGenerationProfile {
            output_protocol: OutputProtocol::Plain,
            ..Default::default()
        };
        let physical_cap = max_seq.min(cfg.max_position).max(1);
        let _ = options.triattn;
        Ok(FactoryLoadedBackend {
            backend: Box::new(backend),
            family: self.family(),
            shape,
            profile,
            physical_cap,
        })
    }
}

hipfire_runtime::register_serving_factory!(QWEN4EXP_SERVING_FACTORY);

#[cfg(test)]
mod tests {
    #[test]
    fn expert_budget_holds_the_table_when_it_fits_else_what_fits() {
        const G: u64 = 1 << 30;
        // oq4 on halo: 58 GiB table, ~105 GiB admissible -> all of it.
        assert_eq!(super::fit_expert_budget(58 * G, 105 * G), 58 * G);
        // A table bigger than free-minus-reserve gets what fits.
        assert_eq!(super::fit_expert_budget(95 * G, 105 * G), 81 * G);
        // Never below the 8 GiB LRU default, even with nothing reported free.
        assert_eq!(super::fit_expert_budget(58 * G, 0), 8 * G);
    }

    use super::mtp_sidecar;

    #[test]
    fn mtp_sidecar_is_the_canonical_role_sibling() {
        let dir = std::env::temp_dir().join(format!("q4x-mtp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let touch = |n: &str| std::fs::write(dir.join(n), b"").unwrap();
        touch("Flash-180B--oq4.hfq");
        touch("Flash-180B--oq4.25++.hfq");
        touch("Other-9B--mtp.oq8.hfq"); // another model's head
        touch("Flash-180B.mtp.hfq"); // legacy dotted form: not ours to read
        let base = dir.join("Flash-180B--oq4.hfq");
        assert_eq!(mtp_sidecar(&base), None, "no canonical sidecar yet");
        touch("Flash-180B--mtp.oq8.hfq");
        touch("Flash-180B--mtp.oq4.hfq");
        assert_eq!(
            mtp_sidecar(&base),
            Some(dir.join("Flash-180B--mtp.oq4.hfq"))
        );
        // A dotted-name model has no `--` boundary, so nothing is guessed.
        assert_eq!(mtp_sidecar(&dir.join("Flash-180B.oq4.hfq")), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

// ── Sessions (batching plan P1) ─────────────────────────────────────────────
//
// The slot (`state`, `history`, the scratch logits) holds the ACTIVE session;
// every other resident session is a `ParkedSession`. Activating swaps buffers by
// ownership — nothing is copied but the [vocab] logits row — so a swap costs
// microseconds and each session keeps its own GPU allocation.
//
// `save_active_session` PARKS the active session and leaves the slot empty,
// matching lfm2's semantics the daemon is written against (save, then fork or
// release, then re-activate). A slot left empty is refilled with
// `DEFAULT_SESSION` by the next prefill/decode rather than forwarded through.

fn err<E: std::fmt::Debug>(what: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("qwen4_exp {what}: {e:?}")
}

impl Qwen4ExpBackend {
    /// A state for session `id`: its reserved capacity if one was asked for
    /// (at least `min_cap`, rounded to a KVarN block), else `max_seq`. f32 KV
    /// stores K/V per head at a `max_seq` stride, so a fork between two sizes
    /// would misplace rows: under f32 every session takes `max_seq`.
    fn new_state(&mut self, gpu: &mut Gpu, id: &str, min_cap: usize) -> Result<TrunkState, String> {
        let reserved = self.sessions.reserved.remove(id);
        // A fork with no reservation (a boundary checkpoint) inherits its
        // source's capacity: falling back to `max_seq` made every checkpoint
        // hold the whole context (GBs each at a 256K max_seq).
        let cap = match (self.kv_mode, reserved) {
            (QsaKvMode::Kvarn { .. }, Some(r)) => r.max(min_cap).div_ceil(128) * 128,
            (QsaKvMode::Kvarn { .. }, None) if min_cap > 0 => min_cap,
            _ => self.max_seq,
        }
        .min(self.max_seq);
        TrunkState::with_kv(gpu, &self.cfg, cap, self.kv_mode).map_err(err("state"))
    }

    /// Positions a resident session can hold.
    fn session_cap(&self, id: &str) -> Option<usize> {
        let state = match &self.sessions.active {
            Some((a, ..)) if a == id => &self.state,
            _ => &self.sessions.parked.get(id)?.state,
        };
        Some(state.capacity().unwrap_or(self.max_seq))
    }

    fn snapshot_logits(&self, gpu: &mut Gpu) -> Result<GpuTensor, String> {
        let src = self.scratch.logits();
        let t = gpu
            .alloc_tensor(&[self.cfg.vocab], hipfire_rdna::DType::F32)
            .map_err(err("logits snapshot"))?;
        gpu.memcpy_dtod_auto(&t.buf, &src.buf, self.cfg.vocab * 4)
            .map_err(err("logits snapshot"))?;
        Ok(t)
    }

    /// Move the active session out of the slot into `parked`.
    fn park_active(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.sessions.active.is_none() {
            return Ok(());
        }
        // A parked state must be the committed sequence: undo a verify's
        // drafts the history has not confirmed (the logits row stands).
        self.settle_pending(gpu)?;
        let Some((id, prefix_hash, epoch)) = self.sessions.active.take() else {
            return Ok(());
        };
        let logits = self.snapshot_logits(gpu)?;
        // The head cache stays: it is this session's until another one takes
        // the slot (`activate_session`), so a park-and-return (a checkpoint
        // mint, a release of others) does not cost the session its drafts.
        let parked = ParkedSession {
            state: std::mem::replace(&mut self.state, TrunkState::parked()),
            history: std::mem::take(&mut self.history),
            logits,
            prefix_hash,
            epoch,
        };
        if let Some(old) = self.sessions.parked.insert(id, parked) {
            old.state.free(gpu);
            let _ = gpu.free_tensor(old.logits);
        }
        Ok(())
    }

    /// Fill an empty slot with `DEFAULT_SESSION` (the single-session path).
    fn ensure_active(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        if self.sessions.active.is_none() {
            self.activate_session(gpu, DEFAULT_SESSION)?;
        }
        Ok(())
    }

    fn free_parked(gpu: &mut Gpu, p: ParkedSession) {
        p.state.free(gpu);
        let _ = gpu.free_tensor(p.logits);
    }

    fn page_descriptors_for(
        &self,
        id: &str,
        state: &TrunkState,
        position: usize,
        epoch: u64,
        role: &str,
    ) -> Vec<SequenceStatePageDescriptor> {
        let (kv, recurrent) = state.resident_bytes();
        let handle = SequenceStateHandle {
            id: id.to_string(),
            kind: "backend_owned_session".to_string(),
            generation: epoch,
        };
        let page = |kind, label: &str, bytes| SequenceStatePageDescriptor {
            session_id: id.to_string(),
            handle: handle.clone(),
            kind,
            label: label.to_string(),
            logical_position: position,
            resident_bytes: bytes,
            allocation_epoch: epoch,
            owns_pages: true,
            shape: vec![self.max_seq],
            placement: format!("hip:arch{ARCH_ID_QWEN4EXP}:device0"),
            role: role.to_string(),
        };
        vec![
            page(SequenceStatePageKind::Kv, "qwen4_exp.qsa_kv", kv),
            page(
                SequenceStatePageKind::DeltaNet,
                "qwen4_exp.gdn_ple",
                recurrent,
            ),
            page(
                SequenceStatePageKind::Logits,
                "qwen4_exp.logits",
                self.cfg.vocab * 4,
            ),
        ]
    }
}

impl SessionServingBackend for Qwen4ExpBackend {
    fn state_arena_backend(&self) -> SequenceStateArenaBackend {
        SequenceStateArenaBackend::BackendOwned
    }

    fn state_page_descriptors(&self) -> Vec<SequenceStatePageDescriptor> {
        let mut out = Vec::new();
        if let Some((id, _, epoch)) = self.sessions.active.as_ref() {
            out.extend(self.page_descriptors_for(
                id,
                &self.state,
                self.committed_len(),
                *epoch,
                "active",
            ));
        }
        for (id, p) in &self.sessions.parked {
            out.extend(self.page_descriptors_for(id, &p.state, p.history.len(), p.epoch, "parked"));
        }
        out
    }

    fn request_session_count(&self) -> usize {
        self.sessions.parked.len() + usize::from(self.sessions.active.is_some())
    }

    fn active_logical_position(&self) -> Result<usize, String> {
        match self.sessions.active {
            Some(_) => Ok(self.committed_len()),
            None => Err("qwen4_exp: no active session".to_string()),
        }
    }

    fn activate_session(&mut self, gpu: &mut Gpu, session_id: &str) -> Result<bool, String> {
        if self
            .sessions
            .active
            .as_ref()
            .is_some_and(|a| a.0 == session_id)
        {
            return Ok(false);
        }
        self.park_active(gpu)?;
        let (created, prefix_hash, epoch) = match self.sessions.parked.remove(session_id) {
            Some(p) => {
                self.state = p.state;
                self.history = p.history;
                let dst = self.scratch.logits();
                gpu.memcpy_dtod_auto(&dst.buf, &p.logits.buf, self.cfg.vocab * 4)
                    .map_err(err("logits restore"))?;
                let _ = gpu.free_tensor(p.logits);
                (false, p.prefix_hash, p.epoch)
            }
            None => {
                self.state = self.new_state(gpu, session_id, 0)?;
                self.history.clear();
                (true, None, self.sessions.epoch())
            }
        };
        // The MTP head's cache belongs to the sequence that last held the slot;
        // verify is exact, so a cold head only costs acceptance until it refills.
        if self.sessions.mtp_owner.as_deref() != Some(session_id) {
            self.mtp_reset();
            self.sessions.mtp_owner = Some(session_id.to_string());
        }
        self.sessions.active = Some((session_id.to_string(), prefix_hash, epoch));
        Ok(created)
    }

    fn save_active_session(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.park_active(gpu)
    }

    fn reset_active_session(&mut self, gpu: &mut Gpu) -> Result<(), String> {
        self.ensure_active(gpu)?;
        self.history.clear();
        self.mtp_reset();
        if let Some(a) = self.sessions.active.as_mut() {
            a.1 = None;
        }
        self.state.reset(gpu).map_err(err("reset"))
    }

    fn release_sessions(&mut self, gpu: &mut Gpu, session_ids: &[String]) -> Result<usize, String> {
        let mut released = 0;
        for id in session_ids {
            if id == DEFAULT_SESSION {
                continue;
            }
            if self.sessions.active.as_ref().is_some_and(|a| &a.0 == id) {
                self.park_active(gpu)?;
            }
            if let Some(p) = self.sessions.parked.remove(id) {
                Self::free_parked(gpu, p);
                released += 1;
            }
            if self.sessions.mtp_owner.as_ref() == Some(id) {
                self.sessions.mtp_owner = None;
            }
        }
        if self.sessions.active.is_none() && self.activate_session(gpu, DEFAULT_SESSION)? {
            self.reset_active_session(gpu)?;
        }
        Ok(released)
    }

    fn fork_session_state(
        &mut self,
        gpu: &mut Gpu,
        request: SequenceStateForkRequest<'_>,
    ) -> Result<(), String> {
        self.park_active(gpu)?;
        let src_id = request.source_session_id;
        validate_checkpoint_source_resident(src_id, self.sessions.parked.contains_key(src_id))?;
        let src = &self.sessions.parked[src_id];
        validate_checkpoint_prefix_hash(
            src_id,
            src.prefix_hash.as_ref(),
            request.requested_prefix_hash,
        )?;
        if src_id == request.dest_session_id {
            return Ok(());
        }
        let src_cap = self.sessions.parked[src_id]
            .state
            .capacity()
            .unwrap_or(self.max_seq);
        let mut state = self.new_state(gpu, request.dest_session_id, src_cap)?;
        let src = &self.sessions.parked[src_id];
        state.copy_from(gpu, &src.state).map_err(err("fork"))?;
        let logits = gpu
            .alloc_tensor(&[self.cfg.vocab], hipfire_rdna::DType::F32)
            .map_err(err("fork logits"))?;
        gpu.memcpy_dtod_auto(&logits.buf, &src.logits.buf, self.cfg.vocab * 4)
            .map_err(err("fork logits"))?;
        let forked = ParkedSession {
            state,
            history: src.history.clone(),
            logits,
            prefix_hash: src.prefix_hash.clone(),
            epoch: self.sessions.epoch(),
        };
        if let Some(old) = self
            .sessions
            .parked
            .insert(request.dest_session_id.to_string(), forked)
        {
            Self::free_parked(gpu, old);
        }
        Ok(())
    }

    fn checkpoint_session_state(
        &mut self,
        gpu: &mut Gpu,
        request: SequenceStateCheckpointRequest<'_>,
    ) -> Result<(), String> {
        if request.source_session_id == request.dest_session_id {
            return Ok(());
        }
        self.park_active(gpu)?;
        let src_id = request.source_session_id;
        validate_checkpoint_source_resident(src_id, self.sessions.parked.contains_key(src_id))?;
        let src = self
            .sessions
            .parked
            .get_mut(src_id)
            .expect("residency was validated");
        validate_checkpoint_logical_position(
            src_id,
            request.expected_logical_position,
            src.history.len(),
        )?;
        if let Some(h) = request.checkpoint_prefix_hash {
            src.prefix_hash = Some(h.clone());
        }
        self.fork_session_state(
            gpu,
            SequenceStateForkRequest {
                source_session_id: src_id,
                dest_session_id: request.dest_session_id,
                requested_prefix_hash: request.requested_prefix_hash,
            },
        )
    }
}

fn mtp_log_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HIPFIRE_QWEN4EXP_MTP_LOG").is_some())
}

/// The draft chain stops at the first draft whose top-1 probability is below
/// this, so `mtp_k` becomes a cap: confident spans draft deep, uncertain ones
/// stop early. The head is calibrated (p >= 0.9 accepted ~95% at every depth,
/// p < 0.5 under 40%). Flash-Next oq4, 6 prompts, cap 7: 0.85 best (harmonic
/// mean 40.4 tok/s vs 37.7 for a fixed chain of 2; 0.8 40.2, 0.92 39.7).
/// `HIPFIRE_QWEN4EXP_MTP_TAU=0` restores the fixed chain.
/// EXPERIMENT (MTP-head distillation data): `HIPFIRE_QWEN4EXP_MTP_DUMP=<file>`
/// appends, per prefill chunk, the trunk's final wide rows the head reads.
fn mtp_dump_path() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    P.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_MTP_DUMP").ok())
        .as_deref()
}

/// Record: u64 pos0, u64 k, (k+1) u32 token ids (positions pos0..=pos0+k), then
/// k rows of the wide state as bf16 (round to nearest even).
fn mtp_dump_rows(
    gpu: &mut Gpu,
    path: &str,
    pos0: usize,
    ids: &[u32],
    wide: &GpuTensor,
    n: usize,
) -> Result<(), String> {
    use std::io::Write;
    let v = gpu
        .download_f32(&wide.sub_offset(0, n))
        .map_err(|e| format!("mtp dump: {e:?}"))?;
    let mut buf = Vec::with_capacity(16 + ids.len() * 4 + n * 2);
    buf.extend_from_slice(&(pos0 as u64).to_le_bytes());
    buf.extend_from_slice(&((ids.len() - 1) as u64).to_le_bytes());
    for &t in ids {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    for x in &v[..n] {
        let b = x.to_bits();
        let r = (b + 0x7fff + ((b >> 16) & 1)) >> 16;
        buf.extend_from_slice(&(r as u16).to_le_bytes());
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(&buf))
        .map_err(|e| format!("mtp dump {path}: {e}"))
}

/// Start reading (WILLNEED) the streamed n-gram rows of the position whose
/// token is `tok`, preceded by `history` then `after`: the rows the trunk's PLE
/// layer will gather for it. A no-op for a resident or absent table.
/// `HIPFIRE_QWEN4EXP_NGRAM_PREFETCH=0` is the debug A/B.
fn ngram_prefetch(
    src: &NgramSource,
    cfg: &Qwen4ExpConfig,
    eos: u32,
    history: &[u32],
    after: &[u32],
    tok: u32,
) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_NGRAM_PREFETCH").map_or(true, |v| v != "0")
    });
    let (NgramSource::Streamed { hfq, hasher, layer }, Some(ng), true) =
        (src, cfg.ngram.as_ref(), on)
    else {
        return;
    };
    let ctx_len = ng.ngram_size - 1;
    let tail: Vec<u32> = history
        .iter()
        .chain(after)
        .rev()
        .take(ctx_len)
        .copied()
        .collect();
    let mut preds = vec![Some(eos); ctx_len - tail.len()];
    preds.extend(tail.iter().rev().map(|&v| Some(v)));
    if let Ok(rows) = HfqShardRows::new(hfq, hasher, *layer) {
        rows.prefetch(&hasher.rows(tok, &preds), ng.head_dim());
    }
}

/// `HIPFIRE_QWEN4EXP_MTP_BATCH_HITS=0` writes each HIT's head-cache row at
/// once instead of batching them (`MtpState::owed`); diagnostic A/B only.
fn mtp_batch_hits() -> bool {
    static B: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *B.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_MTP_BATCH_HITS").map_or(true, |v| v != "0"))
}

/// Prompt lookup (Saxena 2023): when the last 4 or 3 tokens (`history` +
/// `token`) occurred earlier, the tokens that followed that last occurrence
/// (at least 2, at most `k`). The chain uses it only past a first draft the
/// head agrees with: alone it lost on fresh text (served code/proof/prose
/// 98.8/92.8/86.3 -> 93.4/91.4/83.7), where 3-4-token matches are common and
/// their continuations wrong.
/// `HIPFIRE_QWEN4EXP_PLD=0` turns it off.
fn pld_drafts(history: &[u32], token: u32, k: usize) -> Option<Vec<u32>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_PLD").as_deref() != Ok("0")) {
        return None;
    }
    let mut ctx = history.to_vec();
    ctx.push(token);
    for n in [4usize, 3] {
        if ctx.len() <= n {
            continue;
        }
        let (hay, suf) = ctx.split_at(ctx.len() - n);
        let Some(start) = (0..hay.len().saturating_sub(n - 1))
            .rev()
            .find(|&i| &hay[i..i + n] == suf)
        else {
            continue;
        };
        let cont = &ctx[start + n..(start + n + k).min(hay.len())];
        if cont.len() >= 2 {
            return Some(cont.to_vec());
        }
    }
    None
}

/// `HIPFIRE_QWEN4EXP_MTP_CHAIN=trunk`: chained draft steps re-read the trunk's
/// stream at `pos - 1` (with the latest draft's embedding) instead of the
/// head's own output stream. Offline, reply rows, agreement at depth 2 / 3 / 4:
/// Qwen4-35B-A3B 0.52 / 0.29 / 0.21 on its own stream, 0.59 / 0.40 / 0.32 on the
/// trunk's; Flash-Next's head is the other way round (served hmean 40.8 -> 34.2).
fn mtp_chain_trunk() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_MTP_CHAIN").as_deref() == Ok("trunk"))
}

/// The chain cutoff for a head that does not carry its own: the stock heads of
/// this family are over-confident past the first draft. 0.9 since Flash-Next's
/// trunk went trellis (verify rows cost more relative to the serial step):
/// served code 49.2 -> 56.1, held-out hmean 62.9 -> 63.7 against 0.85.
const MTP_TAU_STOCK: f32 = 0.9;

/// `HIPFIRE_QWEN4EXP_MTP_TAU`: debug override of the chain cutoff (0 = a fixed
/// chain of `mtp_k` drafts).
fn mtp_tau_env() -> Option<f32> {
    static T: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("HIPFIRE_QWEN4EXP_MTP_TAU")
            .ok()
            .and_then(|v| v.parse().ok())
    })
}

// ── Continuous batching (plan 2026-11-27, P2/P3) ────────────────────────────
//
// The daemon's batch executor prefills each session through the single-sequence
// batched forward (`prefill_active`, appending from the session's position) and
// advances every decoding session together (`decode_batch`). Greedy only: the
// MTP head is never consulted here, and every slot activation drops its cache.

impl Qwen4ExpBackend {
    /// Build the `lm_head` coarse tier on first use when `lmhead_twostage` asks
    /// for one (only `attach_mtp` built it before).
    fn ensure_lm_coarse(&mut self, gpu: &mut Gpu) {
        if self.weights.lm_coarse.is_none()
            && hipfire_runtime::llama::lmhead_twostage_shortlist().is_some()
        {
            self.weights.lm_coarse = build_q8_coarse(gpu, &self.weights.lm_head, false);
        }
    }

    fn batch_scratch(&mut self, gpu: &mut Gpu) -> Result<&mut BatchScratch, String> {
        if self.batch.is_none() {
            self.batch = Some(
                BatchScratch::new(gpu, &self.cfg, self.chunk_rows)
                    .map_err(|e| format!("qwen4_exp prefill scratch: {e:?}"))?,
            );
        }
        Ok(self.batch.as_mut().expect("just allocated"))
    }

    /// B >= 2: every named session (all parked) through one forward.
    fn decode_parked_rows(&mut self, gpu: &mut Gpu, steps: &[(&str, u32)]) -> Result<(), String> {
        let mut taken: Vec<(String, ParkedSession)> = Vec::with_capacity(steps.len());
        for &(id, tok) in steps {
            if taken.iter().any(|(t, _)| t == id) {
                self.sessions.parked.extend(taken);
                return Err(format!(
                    "qwen4_exp batched decode: session {id} named twice"
                ));
            }
            match self.sessions.parked.remove(id) {
                Some(mut p) => {
                    p.history.push(tok);
                    taken.push((id.to_string(), p));
                }
                None => {
                    self.sessions.parked.extend(taken);
                    return Err(format!(
                        "qwen4_exp batched decode: session {id} is not resident"
                    ));
                }
            }
        }
        let n = taken.len();
        let vocab = self.cfg.vocab;
        let r = (|| -> Result<(), String> {
            if let Some((id, p)) = taken
                .iter()
                .find(|(_, p)| p.history.len() > p.state.capacity().unwrap_or(self.max_seq))
            {
                return Err(format!(
                    "qwen4_exp batched decode: session {id} at {} is past its capacity",
                    p.history.len() - 1
                ));
            }
            let logits = gpu
                .alloc_tensor(&[n * vocab], hipfire_rdna::DType::F32)
                .map_err(err("batched logits"))?;
            let r = (|| -> Result<(), String> {
                self.batch_scratch(gpu)?;
                let Self {
                    cfg,
                    weights,
                    scratch,
                    embed,
                    ngram,
                    eos,
                    batch,
                    ..
                } = self;
                let resident;
                let streamed;
                let rows: Option<&dyn NgramRows> = match ngram {
                    NgramSource::None => None,
                    NgramSource::Resident(t) => {
                        resident = ResidentRows { table: t };
                        Some(&resident)
                    }
                    NgramSource::Streamed { hfq, hasher, layer } => {
                        streamed = HfqShardRows::new(hfq, hasher, *layer)?;
                        Some(&streamed)
                    }
                };
                let (mut states, histories): (Vec<&mut TrunkState>, Vec<&[u32]>) = taken
                    .iter_mut()
                    .map(|(_, p)| (&mut p.state, p.history.as_slice()))
                    .unzip();
                crate::prefill_gpu::decode_rows_multi(
                    gpu,
                    cfg,
                    weights,
                    &mut states,
                    scratch,
                    batch.as_mut().expect("allocated above"),
                    embed,
                    rows,
                    &histories,
                    *eos,
                    &logits,
                )
                .map_err(|e| format!("qwen4_exp batched decode: {e:?}"))?;
                for (i, (_, p)) in taken.iter().enumerate() {
                    gpu.memcpy_dtod_at_auto(
                        &p.logits.buf,
                        0,
                        &logits.buf,
                        i * vocab * 4,
                        vocab * 4,
                    )
                    .map_err(err("batched logits"))?;
                }
                Ok(())
            })();
            let _ = gpu.free_tensor(logits);
            r
        })();
        if r.is_err() {
            // The forward may have advanced some states: their sessions no
            // longer match their histories, so they are dropped, not reparked.
            for (_, p) in taken {
                Self::free_parked(gpu, p);
            }
            return r;
        }
        self.sessions.parked.extend(taken);
        r
    }
}

impl BatchServingBackend for Qwen4ExpBackend {
    fn prefill_active(&mut self, gpu: &mut Gpu, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.ensure_active(gpu)?;
        self.ensure_lm_coarse(gpu);
        // A continuing prefill (the next segment after a boundary checkpoint)
        // keeps the head cache it built: write the previous segment's owed
        // tail rows now, before this segment's forward overwrites them.
        self.settle_pending(gpu)?;
        if let Some((pos0, n)) = self.mtp.as_mut().and_then(|m| m.due.take()) {
            self.mtp_prefill_rows(gpu, pos0, n)?;
        }
        let start = self.history.len();
        let cap = self.state.capacity().unwrap_or(self.max_seq);
        if start + tokens.len() > cap {
            return Err(format!(
                "qwen4_exp prefill: logical_position={start} + prefill={} > capacity={cap}",
                tokens.len()
            ));
        }
        self.history.extend_from_slice(tokens);
        let chunk = self.chunk_rows;
        for (c, part) in tokens.chunks(chunk).enumerate() {
            let pos0 = start + c * chunk;
            let end = pos0 + part.len();
            let rest = self.history.split_off(end);
            let r = self.forward(gpu, pos0, false);
            self.history.extend(rest);
            if let Err(e) = r {
                // A partial chunk left the state past the history: the
                // session cannot be continued.
                self.history.truncate(pos0);
                return Err(e);
            }
            // The MTP head's prompt rows, as `prefill_chunks`: a session that
            // decodes alone speculates from a warm head. The last chunk's rows
            // wait for the first decode step.
            match self.mtp.as_mut() {
                Some(m) if end == start + tokens.len() => m.due = Some((pos0, part.len())),
                Some(_) => self.mtp_prefill_rows(gpu, pos0, part.len())?,
                None => {}
            }
            hipfire_runtime::prefill_progress::report(end - start, tokens.len());
        }
        Ok(())
    }

    fn session_tokens(&self, session_id: &str) -> Option<&[u32]> {
        match &self.sessions.active {
            Some((id, ..)) if id == session_id => Some(&self.history[..self.committed_len()]),
            _ => self
                .sessions
                .parked
                .get(session_id)
                .map(|p| p.history.as_slice()),
        }
    }

    fn session_logits(&self, session_id: &str) -> Option<&GpuTensor> {
        match &self.sessions.active {
            Some((id, ..)) if id == session_id => Some(self.scratch.logits()),
            _ => self.sessions.parked.get(session_id).map(|p| &p.logits),
        }
    }

    fn last_step_free(&self) -> bool {
        self.sessions.last_free
    }

    fn reserve_session_capacity(&mut self, session_id: &str, positions: usize) {
        self.sessions
            .reserved
            .insert(session_id.to_string(), positions);
    }

    fn session_kv_capacity(&self, session_id: &str) -> Option<usize> {
        self.session_cap(session_id)
    }

    fn batch_vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    fn decode_batch(&mut self, gpu: &mut Gpu, steps: &[(&str, u32)]) -> Result<(), String> {
        self.sessions.last_free = false;
        match steps {
            [] => Ok(()),
            // One row: the single-session decode step, speculating through the
            // MTP head when one is attached (draft + verify, exact). The
            // session stays in the slot afterwards, so its pending drafts and
            // head cache carry to its next step; whatever takes the slot next
            // parks it, which settles them.
            [(id, tok)] => {
                self.activate_session(gpu, id)?;
                let pos = self.committed_len();
                let cap = self.active_cap();
                if pos >= cap {
                    return Err(format!(
                        "qwen4_exp batched decode: session {id} at {pos} is past its capacity {cap}"
                    ));
                }
                let spec = self.mtp.is_some() && pos >= 1 && pos + 1 < cap;
                let verifies = |b: &Self| b.mtp.as_ref().map_or(0, |m| m.stats.verifies);
                let v0 = verifies(self);
                SimpleAr::decode_step(self, gpu, *tok, pos)?;
                self.sessions.last_free = spec && verifies(self) == v0;
                Ok(())
            }
            _ => {
                self.park_active(gpu)?;
                // The rows forward overwrites the head's inputs: no session
                // owns the head cache after it.
                self.mtp_reset();
                self.sessions.mtp_owner = None;
                self.decode_parked_rows(gpu, steps)
            }
        }
    }
}

/// `HIPFIRE_QWEN4EXP_VERIFY_PREFETCH=0`: skip the pre-verify n-gram prefetch
/// of every verify row (diagnostic A/B only).
fn verify_prefetch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HIPFIRE_QWEN4EXP_VERIFY_PREFETCH").as_deref() != Ok("0"))
}
