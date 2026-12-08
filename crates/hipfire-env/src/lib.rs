// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! The single declaration point for every hipfire environment variable.
//!
//! This is the Rust equivalent of a C header that declares `NAME` + a real
//! description and is consumed twice: once by the code that reads the variable,
//! once by `hipfire help env`. [`env_vars!`] expands each entry into both a
//! named constant (used at the read site) and an element of [`ALL`] (walked by
//! the CLI), so the two can never disagree.
//!
//! # Why a central table and not `inventory`
//!
//! The workspace already uses `inventory` for architecture registration, where
//! collecting only what is linked into the binary is exactly right. Env-var
//! documentation wants the opposite: `hipfire help env` must list every
//! variable regardless of which feature-gated arch crates a given build pulled
//! in. A distributed slice would silently shorten the list per build config, so
//! the table is central.
//!
//! # Adding a variable
//!
//! Add a line to [`env_vars!`] with a description a user can act on — what it
//! changes, accepted values, and the default — then read it through the
//! constant. `std::env::var` is denied by `clippy.toml` outside this file; the
//! lint message points here.
//!
//! # Migration status
//!
//! Crates opt into enforcement by adding `[lints] workspace = true` to their
//! `Cargo.toml`, which is only valid once all of that crate's reads go through
//! this table. So the set of opted-in crates is the migration progress, and
//! `rg -L 'workspace = true' crates/*/Cargo.toml` shows what is left.

use std::str::FromStr;

/// Who a variable is for. `hipfire help env` shows [`Tier::User`] by default
/// and requires `--all` for [`Tier::Developer`], which keeps bench/probe knobs
/// out of the user-facing listing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Documented, supported, safe for an operator to set.
    User,
    /// Diagnostics, benchmarks, and bring-up switches. Unsupported.
    Developer,
}

/// One declared environment variable.
#[derive(Debug, Clone, Copy)]
pub struct EnvVar {
    pub name: &'static str,
    pub description: &'static str,
    pub tier: Tier,
}

impl EnvVar {
    /// Raw value, or `None` when unset.
    //
    // The one sanctioned `std::env::var` call in the workspace. Anything else
    // adding this `allow` is visible to `rg 'allow\(clippy::disallowed_methods\)'`.
    #[allow(clippy::disallowed_methods)]
    pub fn get(&self) -> Option<String> {
        std::env::var(self.name).ok()
    }

    /// Whether the variable is present at all, regardless of value. Use for
    /// presence-only switches where `FOO=0` should still count as set.
    #[allow(clippy::disallowed_methods)]
    pub fn is_set(&self) -> bool {
        std::env::var_os(self.name).is_some()
    }

    /// Common on/off spelling: `1` / `true` / `on` / `yes`, case-insensitive.
    /// Anything else — including unset — is false.
    pub fn flag(&self) -> bool {
        self.get().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
    }

    /// Inverse of [`Self::flag`]'s spelling: `0` / `false` / `off` / `no`.
    /// Distinct from `!flag()` because unset must mean "not explicitly off".
    pub fn is_off(&self) -> bool {
        self.get().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            )
        })
    }

    /// Parse the value, falling back to `default` when unset or unparseable.
    /// Centralises the `.and_then(|v| v.parse().ok()).unwrap_or(..)` chain that
    /// was previously copy-pasted at every read site.
    pub fn parse_or<T: FromStr>(&self, default: T) -> T {
        self.get()
            .and_then(|v| v.trim().parse::<T>().ok())
            .unwrap_or(default)
    }

    /// Parse the value, or `None` when unset or unparseable.
    pub fn parse<T: FromStr>(&self) -> Option<T> {
        self.get()?.trim().parse::<T>().ok()
    }
}

/// The user's home directory, or `None` when `HOME` is unset or empty.
///
/// `HOME` is not a hipfire variable, so it is deliberately NOT in [`env_vars!`]
/// — that table is `HIPFIRE_`-prefixed by invariant (see the test below), and a
/// standard POSIX variable has no business in `hipfire help env`. But
/// `clippy.toml` denies `std::env::var` workspace-wide, so a crate cannot opt
/// into enforcement while reading `HOME` directly. This is the sanctioned
/// reader: one more `allow` in the one file that is allowed to have them,
/// rather than an exception scattered across call sites.
#[allow(clippy::disallowed_methods)]
pub fn home_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// `HF_HUB_CACHE` — HuggingFace's hub cache directory, or `None` when unset or
/// empty.
///
/// Same reasoning as [`home_dir`]: a HuggingFace variable is not a hipfire
/// variable, so it does not belong in [`env_vars!`] (`HIPFIRE_`-prefixed by
/// invariant) or in `hipfire help env`. But `clippy.toml` denies `std::env::var`
/// workspace-wide, so a crate that resolves an HF cache path cannot opt into
/// enforcement without a sanctioned reader. Precedence between this and
/// [`hf_home`] is the caller's policy, not this crate's.
#[allow(clippy::disallowed_methods)]
pub fn hf_hub_cache() -> Option<std::path::PathBuf> {
    std::env::var_os("HF_HUB_CACHE")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// `HF_HOME` — HuggingFace's home directory, or `None` when unset or empty.
/// The hub cache lives in its `hub/` subdirectory. See [`hf_hub_cache`].
#[allow(clippy::disallowed_methods)]
pub fn hf_home() -> Option<std::path::PathBuf> {
    std::env::var_os("HF_HOME")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// Declare env vars once; expand into constants **and** the [`ALL`] table.
///
/// The two expansions are the point: a read site that names the constant and a
/// CLI that walks `ALL` cannot drift apart, and a variable cannot be documented
/// without being declared or vice versa.
macro_rules! env_vars {
    ($(
        $(#[$meta:meta])*
        $konst:ident = $name:literal, $tier:ident, $desc:literal;
    )*) => {
        $(
            $(#[$meta])*
            #[doc = concat!("`", $name, "` — ", $desc)]
            pub const $konst: EnvVar = EnvVar {
                name: $name,
                description: $desc,
                tier: Tier::$tier,
            };
        )*

        /// Every declared variable, in declaration order.
        pub const ALL: &[EnvVar] = &[$($konst),*];
    };
}

env_vars! {
    // ── Tokenizer / prompt (hipfire-model) ──────────────────────────────────
    NORMALIZE_PROMPT = "HIPFIRE_NORMALIZE_PROMPT", User,
        "Normalise prompts before tokenizing: CRLF to LF, NBSP to space, strip \
         trailing line whitespace, collapse 3+ blank lines. Set 0/false/off/no \
         to disable. Default on.";

    PROMPT_HEAT_JSON = "HIPFIRE_PROMPT_HEAT_JSON", Developer,
        "Emit the prompt heat-class dump as JSON instead of a table. Set 1. \
         Diagnostic for BPE merge-rank distribution of a prompt.";

    PROMPT_HEAT_LIMIT = "HIPFIRE_PROMPT_HEAT_LIMIT", Developer,
        "Maximum tokens listed in the prompt heat dump. Default 64.";

    KERNEL_TRACE = "HIPFIRE_KERNEL_TRACE", Developer,
        "Log a per-kernel dispatch histogram. Counted in `Gpu::ensure_kernel`, \
         the universal dispatch chokepoint, so it catches every launch; off by \
         default at the cost of one relaxed atomic load. Also enables the \
         gate-reason diagnostics that say WHY a batched path was declined \
         (batched-FA, MoE grouped GEMM, prefill_batch_pbs_eligible). Exists \
         because a measurement can name a path it never took: bench_prefill \
         reported `pp512 t/s` from a per-token warm-pass for five arches.";

    // ── Serving (hipfire-server) ────────────────────────────────────────────
    SERVER_AGING_MS = "HIPFIRE_SERVER_AGING_MS", User,
        "Milliseconds after which a queued request is served ahead of fresher, more \
         urgent ones, and a running batch stops admitting other work so it can be. \
         Keeps low-priority work (a swarm's band-255 research) from waiting forever \
         behind a steady stream of higher-priority requests. Default 60000; 0 \
         restores strict priority order.";

    SERVER_TIME_SLICE_MS = "HIPFIRE_SERVER_TIME_SLICE_MS", User,
        "Milliseconds one model's running batch may keep admitting new requests \
         while another resident model has requests of the same or higher priority \
         waiting. Past it the batch stops admitting, finishes what it has, and the \
         waiting model runs. Default 20000; 0 disables (a batch admits for as long \
         as its own model has work).";

    DAEMON_REPLY_DEADLINE_S = "HIPFIRE_DAEMON_REPLY_DEADLINE_S", User,
        "Seconds `hipfire serve` lets its inference worker go without replying to a \
         model load, prefill or generate before it treats the worker as wedged, kills \
         it, and respawns it on the next request. Default 1800: a fused prefill says \
         nothing until it finishes. 0 waits forever.";

    DAEMON_STEP_DEADLINE_S = "HIPFIRE_DAEMON_STEP_DEADLINE_S", User,
        "Seconds `hipfire serve` lets one batched decode step go without a reply \
         before it treats the inference worker as wedged, kills it, and respawns it \
         on the next request. Default 60; a healthy step answers in well under a \
         second. 0 falls back to HIPFIRE_DAEMON_REPLY_DEADLINE_S.";

    // ── DeltaNet state (hipfire-arch-qwen35) ────────────────────────────────
    DN_STATE_FP16 = "HIPFIRE_DN_STATE_FP16", Developer,
        "Store DeltaNet recurrent state as FP16, halving per-sequence state. \
         Storage only; arithmetic stays FP32. OPT-IN: unset means FP32, which \
         remains the numerical oracle. \
         \
         This line previously read `DEFAULT since 2026-08-12; set 0 to opt out`, \
         which was never true of the code: `default_state_quant` gates on \
         `DN_STATE_FP16.flag()`, and `flag()` is false when unset. Its own \
         comment says the opposite of the old doc — `Opt in per-deployment; do \
         not move the default on the capacity number alone, which one branch \
         briefly did`. A doc claiming a default the code does not have is worse \
         than no doc: it tells you to set `0` to change behaviour that is \
         already off, and it is why FP16 state was believed live when it was not. \
         \
         The capacity argument for moving the default is real (FP32 state is \
         60 MiB per session on a 35B-A3B, ~9x its KV, and OOMs at width 64) and \
         so is the throughput: measured +5.5% on Qwen3.8-27B spec decode, \
         63.90 -> 67.42 tok/s at B=10 with a byte-identical token stream. What \
         `default_state_quant` asks for before flipping is a teacher-forced \
         FP32-vs-FP16 KLD sweep on more than one model.";

    KVARN_WINDOW_F16 = "HIPFIRE_KVARN_WINDOW_F16", Developer,
        "DEBUG OVERRIDE ONLY — the user-facing option is the `kv_window_precision` \
         config field (docs/config-schema.toml); this exists to develop the \
         remaining consumers. `1` forces f16, `0` pins f32, unset \
         lets `KvCache::kvarn_window_f16_status` decide. The window holds the \
         trailing partial block and each value is read by exactly ONE dot \
         product before being quantised to 4-bit on flush, so f16 is ~900x \
         tighter than the fate of the data it holds (measured Q.K rel err: f16 \
         2.07e-4, bf16 1.67e-3, the 4-bit it becomes 1.88e-1). f16 beats bf16 \
         here because K is bounded, so mantissa outweighs exponent range. \
         Default is still f32 because `Gpu::kvarn_attend` stages the window with \
         a 4-bytes/element dtod blit and gathers tiles from it as f32; forcing \
         `1` before those are converted overruns the buffer. Worth ~4 MiB and \
         ~0.1% of bandwidth on a 16-KV-layer 27B, more on a full-attention model.";

    // ── lm_head (hipfire-runtime, hipfire-quantize) ─────────────────────────
    LMHEAD_TWOSTAGE = "HIPFIRE_LMHEAD_TWOSTAGE", Developer,
        "Two-stage lm_head decode: coarse Q4 shortlist then bf16 rescore. \
         Presets `q4` or `1`; or `<bits>,<topk>` explicitly. Unset disables it \
         and the exact full-precision gemv runs.";

    NO_COARSE_LMHEAD = "HIPFIRE_NO_COARSE_LMHEAD", Developer,
        "Set to any value to stop the quantizer emitting the `<embed>.coarse.weight` \
         shortlist tier. Redundant since 2026-09-04: emission is now OFF by default \
         because nothing reads the sidecar, and `--coarse-lmhead` opts back in. Still \
         honoured, and it beats the flag.";

    // ── Dispatch diagnostics (hipfire-dispatch) ─────────────────────────────
    DUMP_HIDDEN = "HIPFIRE_DUMP_HIDDEN", Developer,
        "Path prefix for hidden-state and router-logit dumps written during \
         decode. Unset disables dumping. Diagnostic only — it forces device \
         synchronisation and is slow.";

    // ── Quantizer: threading and diagnostics (hipfire-quantize) ─────────────
    QUANT_THREADS = "HIPFIRE_QUANT_THREADS", User,
        "Rayon worker threads for the quantizer. `--threads` wins over this; \
         unset uses the default pool size. Lower it when a quantize run has to \
         share the machine with serving traffic.";

    QUANT_DIAG_PATH = "HIPFIRE_QUANT_DIAG_PATH", Developer,
        "`.hfq` artifact the `#[ignore]`d quantizer diagnostic tests open \
         (metadata dump, weight-distribution sample, tensor inventory, block \
         range). Defaults to a local DeepSeek V4 path that will not exist on \
         another machine, so set it when running those tests.";

    // ── Quantizer: per-layer treatment (hipfire-quantize) ───────────────────
    NO_CLIP_LAYERS = "HIPFIRE_NO_CLIP_LAYERS", Developer,
        "Comma-separated tensor-name suffixes to EXCLUDE from clip search, e.g. \
         `down_proj,o_proj`. Unset keeps the uniform behaviour of clipping every \
         tensor. Only meaningful where clipping is lossy — on a bf16 or oq8++ \
         tier it matters, on an oq4++ tier it is close to a no-op.";

    OUTLIERS_BY_LAYER = "HIPFIRE_OUTLIERS_BY_LAYER", Developer,
        "Per-layer outlier budget for `oq<BITS>++`, as comma-separated \
         `<suffix>=<frac>` entries with an optional bare `<frac>` fallback. \
         `OqPlusCompact` stores the count implicitly in the block length \
         (`130 + 2*N_out`), so varying it per tensor needs no format change.";

    OQ8_ROUTER = "HIPFIRE_OQ8_ROUTER", Developer,
        "Set 1 to promote the MoE router (`mlp.gate`, `mlp.shared_expert_gate`) \
         to OQ8 W8A16 under any Opus format. The router is precision-sensitive \
         and tiny, so the bit cost is negligible.";

    FORCE_PRESERVE_EXPERTS = "HIPFIRE_FORCE_PRESERVE_EXPERTS", Developer,
        "Comma-separated `layer:expert` pairs to treat as calibration- \
         undercovered, e.g. `0:3,0:5,1:7`. Normally that set comes from the \
         calibration sidecar's coverage admission, so there is no way to \
         exercise the undercovered path without a real calibration; this forces \
         it. Two uses: testing the undercovered-expert format end to end on a \
         tiny fixture, and A/B-ing what a given expert costs at a different \
         precision on a real model without recalibrating.";

    UNDERCOVERED_EXPERTS_SOURCE = "HIPFIRE_UNDERCOVERED_EXPERTS_SOURCE", Developer,
        "Set 1 to keep calibration-undercovered routed experts at SOURCE \
         precision (BF16/F16) under an Opus expert target, which is what the \
         quantizer did before 2026-08-13. The default now emits them as Oq8G256 \
         (true W8) instead: source precision leaves the artifact unpageable, \
         because the paged MoE decode takes only OQ routed dtypes and rejects \
         BF16 at load — that is what blocks the 122B. W8 keeps the same runtime \
         dtype as the OqPlusCompact majority, so the layer stays uniform. This \
         is the A/B knob for the quality half of that trade.";

    NO_EXPERT_AWQ = "HIPFIRE_NO_EXPERT_AWQ", Developer,
        "Set 1 to suppress per-expert AWQ smoothing so routed experts fall back \
         to plain MQ4/MQ8. An A/B knob for measuring the expert-AWQ quality \
         delta; dense tensors are unaffected.";

    AWQ_F1_ONLY = "HIPFIRE_AWQ_F1_ONLY", Developer,
        "Set 1 to restrict AWQ to the F1 whitelist (attention input projections \
         and gate/up only), excluding the F2 additions (o_proj / wo / out_proj / \
         down_proj / w_down). Produces an F1-equivalent quant for A/B comparison \
         against the same binary's F2 output. Unset applies the full F2 list.";

    MINIMAX_DOWN_FORMAT = "HIPFIRE_MINIMAX_DOWN_FORMAT", Developer,
        "Promote ONLY the MiniMax expert `w2` (down) tensors to this format \
         (`mq6`, `mq4`, `mq3-lloyd`), leaving `w1`/`w3` at the base format. The \
         forward dispatches each on its own dtype, so they may differ.";

    CALIB_ALLOW_EVAL_CORPUS = "HIPFIRE_CALIB_ALLOW_EVAL_CORPUS", Developer,
        "Set 1 to allow calibrating on the frozen evaluation slice under \
         `benchmarks/quality-baselines/`, which is otherwise refused. Doing so \
         trains on the test set: it inflates every quality number and produces \
         an inverted-U budget curve, because a calibration that has seen \
         exactly the evaluated tokens scores best. The only honest use is \
         deliberately measuring the size of that effect.";

    CALIB_SEQ_LEN = "HIPFIRE_CALIB_SEQ_LEN", Developer,
        "Split the calibration token stream into independent sequences of this \
         length instead of one long sequence. Attention is O(seq²), so a single \
         long sequence makes capture superlinear in the token budget (8192 -> \
         32768 tokens measured 747s -> 10659s). A Hessian is a sum of per-row \
         outer products and does not care whether rows came from one context or \
         many, and KLD references are built at n_ctx=2048, so 2048 matches the \
         evaluation distribution. Unset keeps the single-sequence behaviour.";

    LDLQ_DAMP = "HIPFIRE_LDLQ_DAMP", Developer,
        "Damping for the OQ4 `--ldlq` pass as a fraction of the Hessian's mean \
         diagonal (default 0.01). A routed expert's own Hessian sees only the \
         tokens routed to it, so it wants far more than a dense tensor's: \
         published per-expert GPTQ recipes use 1.0.";

    LDLQ_STRICT = "HIPFIRE_LDLQ_STRICT", Developer,
        "Set 1 to REFUSE to emit a `++` artifact whose LDLQ pass did not cover \
         every eligible tensor, instead of warning. A `++` name promises \
         Hessian/LDLQ error feedback throughout, and a partial pass is \
         indistinguishable downstream from a complete one — the same \
         mislabelled-artifact failure `qtip3++` is refused over. Default is warn \
         only because several tiny-matrix families sit at missing=1 on tensors \
         nobody has explained yet; flip it once they are understood.";

    LDLQ_SKIP_EXPERT_LEAVES = "HIPFIRE_LDLQ_SKIP_EXPERT_LEAVES", Developer,
        "Comma-separated routed-expert leaf names (e.g. `down_proj,w2`) whose \
         tensors skip `--ldlq` even when the calibration carries a Hessian for \
         them. Exists so ONE calibration artifact can produce both arms of a \
         per-expert-Hessian comparison, which keeps the arms differing only in \
         the thing under test instead of in their capture.";

    CALIB_IMATRIX_ONLY = "HIPFIRE_CALIB_IMATRIX_ONLY", Developer,
        "Comma-separated substrings whose tensors capture only an imatrix \
         (diagonal) rather than a full [K,K] Hessian, overriding the arch \
         default of `.experts.`. Empty string captures a full Hessian for \
         everything. `.gate_up_proj` blocks the expensive K=hidden expert \
         gate/up (which pools instead) while capturing per-expert `down_proj`, \
         whose K is the MoE intermediate width and so stays affordable. \
         Raises GPU residency during capture — one [K,K] f32 per captured \
         tensor. See `docs/quant-formats/moe-expert-hessians.md`.";

    POOLED_EXPERT_HESSIAN = "HIPFIRE_POOLED_EXPERT_HESSIAN", Developer,
        "Set 1 to let a routed MoE expert's gate/up projection borrow the \
         LAYER-POOLED Hessian under `--ldlq` when it has none of its own. \
         Routed experts are captured imatrix-only, so `--ldlq` otherwise logs \
         `ldlq: skip` and RTN-quantizes every one of them. Only gate/up borrow: \
         they read the layer-shared FFN input, while `down_proj`/`w2` read that \
         expert's own SwiGLU intermediate, whose per-expert bases measured \
         near-orthogonal. The donor must match K exactly. See \
         `docs/quant-formats/moe-expert-hessians.md`.";

    GPTQ_DAMPING = "HIPFIRE_GPTQ_DAMPING", Developer,
        "Sequential GPTQ error-feedback damping for the MQ2 Lloyd path. At 0 \
         (the default) the pass is a no-op and output is byte-identical to \
         plain `quantize_mq2g256_lloyd_weighted`.";

    // ── Opus compact residency (hipfire-runtime) ────────────────────────────
    OQ_COMPACT_RESIDENT = "HIPFIRE_OQ_COMPACT_RESIDENT", Developer,
        "Keep OqPlusCompact (qt=36) weights compact in VRAM. DEFAULT ON as of \
         2026-08-20: oq4.25++ is a mixed-precision format (4-bit bulk + sparse \
         int8 outlier overlay, one kernel decodes both), so expanding it to one \
         int8 per weight at load doubles the bytes every decode streams and \
         changes no weight value. Set 0/off to opt back out to the expansion — \
         needed only if a call site has no compact arm, which refuses loudly \
         rather than corrupting.";
    OQ_COMPACT_RESIDENT_ONLY_K = "HIPFIRE_OQ_COMPACT_RESIDENT_ONLY_K", Developer,
        "Diagnostic bisection filter for HIPFIRE_OQ_COMPACT_RESIDENT. Comma-separated \
         list of K (input-dim) values; when set, ONLY tensors whose K appears in the \
         list stay compact-resident and every other OqPlusCompact tensor takes the \
         expanded path. Exists to localize the compact-vs-expanded logit divergence \
         to a projection class by bisecting over shapes — the load-time hook sees \
         (qt, data, m, k) but not the tensor name, so K is the available handle. \
         Empty or unset means no filter.";

    OQ_COMPACT_RESIDENT_ONLY_M = "HIPFIRE_OQ_COMPACT_RESIDENT_ONLY_M", Developer,
        "Companion to HIPFIRE_OQ_COMPACT_RESIDENT_ONLY_K: a comma-separated list of \
         M (output-dim) values. Both filters must admit a tensor for it to stay \
         compact-resident, so setting both narrows to a single (M, K) projection \
         class — the finest grain available at a load hook that sees the shape but \
         never the tensor name. Empty or unset means no filter.";

    LLOYD_K3 = "HIPFIRE_LLOYD_K3", Developer,
        "Set 1 to encode MQ2-Lloyd with a ternary 3-level codebook (\"MQ1.58\") \
         instead of 4 levels. Reuses the same kernel and block layout.";

    TIER_RATIO = "HIPFIRE_TIER_RATIO", Developer,
        "Fraction of tensors placed in the high tier by the tiered MQ router. \
         `--tier-ratio` wins over this. Default 0.30.";

    FP8_SRC_STATS = "HIPFIRE_FP8_SRC_STATS", Developer,
        "Set 1 to print min/max/mean/absmean/zero/non-finite statistics for each \
         tensor dequantized from an FP8 E4M3 `--tensor-source` archive. Diagnostic \
         for `--tensor-format` repairs of natively-FP8 models (DeepSeek V4, \
         MiniMax-M2), where a wrong scale pairing yields plausible bytes but \
         garbage weights.";

    // ── Quantizer: research-format opt-in gates (hipfire-quantize) ──────────
    ALLOW_MQ2 = "HIPFIRE_ALLOW_MQ2", Developer,
        "Set 1 to allow `--format mq2`, equivalent to `--allow-mq2`. Gated \
         because the uniform 4-level codebook collapses at every model size \
         validated locally (0.8B/4B/9B Qwen 3.5 produced mojibake on all four \
         coherence-gate prompts).";

    ALLOW_MQ2_LLOYD = "HIPFIRE_ALLOW_MQ2_LLOYD", Developer,
        "Set 1 to allow the Lloyd-Max MQ2 formats, equivalent to \
         `--allow-mq2-lloyd`. Research-only: better than uniform MQ2 but still \
         text-collapse.";

    ALLOW_MQ3_LLOYD = "HIPFIRE_ALLOW_MQ3_LLOYD", Developer,
        "Set 1 to allow the Lloyd-Max MQ3 formats, equivalent to \
         `--allow-mq3-lloyd`. Research-only: 8-entry codebook + 3-bit indices \
         (112 B/group, +7.7% over uniform MQ3).";

    ALLOW_MQ4_LLOYD = "HIPFIRE_ALLOW_MQ4_LLOYD", Developer,
        "Set 1 to allow the Lloyd-Max MQ4 format, equivalent to \
         `--allow-mq4-lloyd`. Research-only: 16-entry codebook + 4-bit indices \
         (160 B/group, +17.6% over uniform MQ4), quality not yet validated.";

    ALLOW_UNIT_IMATRIX = "HIPFIRE_ALLOW_UNIT_IMATRIX", Developer,
        "Set 1 to let the GPTQ-all formats run WITHOUT `--imatrix`, using unit \
         column weights. Intended for DeepSeek V4, where no imatrix exists yet; \
         quality is strictly worse than a real imatrix.";

    // ── Quantizer: QTIP trellis (hipfire-quantize) ──────────────────────────
    QTIP_BEAM = "HIPFIRE_QTIP_BEAM", Developer,
        "Beam width for the QTIP trellis encoder. Default 128. Lower trades \
         quality for a large encode speedup on big models — the beam search is \
         the offline bottleneck. `--beam` sets this, so the `.hfq`-requantize \
         and direct-source paths agree.";

    QTIP_COND = "HIPFIRE_QTIP_COND", Developer,
        "Hessian conditioning for the QTIP trellis: `weighted`, `greedy`, or \
         `beamldlq`. All three need `--hessian`; without one the tensor falls \
         back to the plain unweighted beam, which is also the unset default.";

    QTIP_CODEBOOK = "HIPFIRE_QTIP_CODEBOOK", Developer,
        "Set `3inst` to use the 3INST computed codebook instead of 1MAD. The \
         encoder codebook, artifact quant type and decode kernel all derive from \
         this one read, so they cannot drift apart — a 3INST block under a 1MAD \
         kernel would dequantize to noise with every structural check passing.";

    QTIP_HESSIAN = "HIPFIRE_QTIP_HESSIAN", Developer,
        "Path to a Hessian sidecar enabling LDLQ error feedback for the QTIP \
         and roughquant simulation paths. Unset disables LDLQ.";

    QTIP_LM_HEAD = "HIPFIRE_QTIP_LM_HEAD", Developer,
        "Set 1 to trellis-quantize the lm_head as well. Off by default because \
         the head is output-sensitive and usually wants a higher tier.";

    QTIP_CPU_ENCODE = "HIPFIRE_QTIP_CPU_ENCODE", Developer,
        "Set 1 to force the CPU beam encoder even when the GPU encoder is \
         available. Conditioning arms otherwise swap the ENCODER and the \
         conditioning at once, so a conditioned arm could lose on the encoder \
         change alone — this holds the encoder fixed across arms.";

    QTIP_ROWROT = "HIPFIRE_QTIP_ROWROT", Developer,
        "Set 1 (simulation trellis only) to also rotate each column's rows with \
         an FWHT-256, spreading row outliers the way the input rotation spreads \
         column ones. Ignored for the served qtip4-real format.";

    QTIP_SIM_SCALAR = "HIPFIRE_QTIP_SIM_SCALAR", Developer,
        "Set 1 to make the `qtip4-sim8` / `qtip4-simg` simulation arms encode \
         with the plain scalar OQ4-G256 codec instead of the trellis. With \
         `HIPFIRE_QTIP_ROWROT` it simulates a two-sided-rotated scalar 4-bit \
         weight; `=2` also documents ROWROT's row-normalized form.";

    QTIP_BBT_ALPHA = "HIPFIRE_QTIP_BBT_ALPHA", Developer,
        "BBT spectral influence exponent (SpectralLLM): per-channel scaling by \
         spectral activation energy from the calibration Hessian before the \
         trellis, math-invariant. 0.5 is the paper default; unset disables BBT.";

    QTIP_EVAL_ST = "HIPFIRE_QTIP_EVAL_ST", Developer,
        "Path to a `model.safetensors` for the QTIP real-weight quality-gate \
         tests. Unset skips them rather than failing.";

    GPU_CHOLESKY = "HIPFIRE_GPU_CHOLESKY", Developer,
        "Set 1 to run the LDLQ Cholesky factorization on the GPU. Measured \
         quality-neutral but 34x SLOWER than the CPU path end to end: the \
         trailing update is faster on device, but ~4500 block iterations each \
         pay two device syncs and a ~4 MB panel round-trip. Off by default; \
         needs the `gpu` feature.";

    LOWRANK_R = "HIPFIRE_LOWRANK_R", Developer,
        "Rank of a low-rank correction of the quantization error added back into \
         the emitted weight (LQER / CALDERA residual probe). Simulates W4 plus a \
         2-WMMA UV correction. 0 (the default) disables it.";

    // ── Quantizer: roughquant simulation sweeps (hipfire-quantize) ──────────
    RQ_PROTECT_FRAC = "HIPFIRE_RQ_PROTECT_FRAC", Developer,
        "roughquant-sim: fraction of columns kept at full precision, the rest \
         crushed to a uniform grid and baked back to bf16. Default 0.015. \
         Saliency is diag(H) when a Hessian exists, else the column L2 norm.";

    RQ_BULK_BITS = "HIPFIRE_RQ_BULK_BITS", Developer,
        "roughquant-sim: uniform bit-width for the unprotected bulk. Default 2.";

    RQ_GROUP = "HIPFIRE_RQ_GROUP", Developer,
        "roughquant-sim: quantization group size for the bulk. Default 256.";

    RQ2_PROTECT_FRAC = "HIPFIRE_RQ2_PROTECT_FRAC", Developer,
        "roughquant2-sim (PCA rotation): fraction of highest-energy columns kept \
         at full precision. Default 0.015. Tensors without a Hessian, or whose \
         eigensolve fails, stay at the staged bf16.";

    RQ2_BULK_BITS = "HIPFIRE_RQ2_BULK_BITS", Developer,
        "roughquant2-sim: trellis bit-width for the rotated bulk. Default 3.";

    RQ2_DAMP = "HIPFIRE_RQ2_DAMP", Developer,
        "roughquant2-sim: Hessian ridge before the eigensolve, as a fraction of \
         the diagonal mean. Default 0.01.";

    RQ2_SHARE_RESID = "HIPFIRE_RQ2_SHARE_RESID", Developer,
        "roughquant2-sim: set 1 to force one SHARED residual-stream rotation \
         across true residual readers (the foldable ResQ-U_A design) instead of \
         a per-weight rotation. Weights reading internal activations keep their \
         own. Tests whether foldability preserves the win.";

    RQ2_Q8_EMBED = "HIPFIRE_RQ2_Q8_EMBED", Developer,
        "roughquant2-sim: set 1 to simulate Q8 on embed/lm_head instead of \
         leaving them bf16. Without it the mq4 comparison is confounded — mq4 \
         uses Q8 there, worth ~20% of params on a tied-embedding 0.8B.";

    RQ3_PROTECT_FRAC = "HIPFIRE_RQ3_PROTECT_FRAC", Developer,
        "roughquant3-sim (permutation + protection): protected fraction. Default \
         0.03. A permutation folds for free, so this is the foldable analog of \
         roughquant2 minus the channel-mixing decorrelation.";

    RQ3_BULK_BITS = "HIPFIRE_RQ3_BULK_BITS", Developer,
        "roughquant3-sim: trellis bit-width for the bulk. Default 3.";

    RQ3_Q8_EMBED = "HIPFIRE_RQ3_Q8_EMBED", Developer,
        "roughquant3-sim: set 1 to simulate Q8 on embed/lm_head for an honest \
         mq4 comparison. Same purpose as the roughquant2 switch.";

    RQ4_PROTECT_FRAC = "HIPFIRE_RQ4_PROTECT_FRAC", Developer,
        "roughquant4-sim / roughquant-real / roughquant5: fraction of residual \
         channels kept exact, in reader COLUMNS and writer ROWS alike. Defaults \
         0.03 for roughquant4 and roughquant-real, 0.05 for roughquant5.";

    RQ4_BULK_BITS = "HIPFIRE_RQ4_BULK_BITS", Developer,
        "roughquant4-sim: trellis bit-width for the bulk. Default 3.";

    RQ4_BULK = "HIPFIRE_RQ4_BULK", Developer,
        "roughquant4-sim bulk codec: `mq4` for the real mq4 format (with a \
         protected fraction of 0 this is the plain-mq4 baseline), `void` to zero \
         the bulk, anything else for QTIP at the configured bulk bit-width.";

    RQ4_MQ_BITS = "HIPFIRE_RQ4_MQ_BITS", Developer,
        "roughquant4-sim: uniform bit-width for the mq bulk (4 = mq4, 5, 6 = \
         mq6). Default 4. With protect_frac 0 this is a fair FWHT uniform-N-bit \
         anchor on the same machinery.";

    RQ4_OBS_DAMP = "HIPFIRE_RQ4_OBS_DAMP", Developer,
        "roughquant4-sim: Hessian ridge for OBS saliency, as a fraction of the \
         diagonal mean. Default 0.01. Only read when saliency is `obs`.";

    RQ4_PROTECT_Q8 = "HIPFIRE_RQ4_PROTECT_Q8", Developer,
        "roughquant4-sim: set 1 to protect at 8-bit per-channel Q8 rather than \
         bf16, so the reported bit cost is honest.";

    RQ4_SALIENCY = "HIPFIRE_RQ4_SALIENCY", Developer,
        "roughquant4-sim channel-importance metric: `diag` (E[x^2], activation \
         energy, the default), `wnorm` (||W[:,c]||^2), `product` \
         (||W[:,c]||^2 * E[x^2], output-error contribution), `obs`, or `random` \
         for the chance-level control.";

    RQ4_RANDOM_SEED = "HIPFIRE_RQ4_RANDOM_SEED", Developer,
        "Seed for the `random` saliency control, so the chance-level baseline is \
         reproducible. Default 1234567.";

    RQ4_DUMP_RANK = "HIPFIRE_RQ4_DUMP_RANK", Developer,
        "roughquant4-sim: set 1 to print the residual-channel saliency ranking \
         as `RANK<tab>channel<tab>energy` and exit without quantizing. Used to \
         pick ablation-oracle targets sampled across the diag spectrum.";

    RQ4_INVERT = "HIPFIRE_RQ4_INVERT", Developer,
        "roughquant4-sim: set 1 to invert the selection so the VOIDED set is the \
         top-ranked channels instead of the bottom. With a high protect_frac \
         this separates \"the metric finds outliers\" from \"the metric ranks the \
         tail correctly\".";

    RQ4_VOID_ONLY = "HIPFIRE_RQ4_VOID_ONLY", Developer,
        "roughquant4-sim: comma-separated residual channel indices to ablate, \
         overriding protect_frac and saliency selection. Isolates the marginal \
         KLD damage of specific channels — the gold-standard per-channel \
         importance signal to validate diag(H) against.";

    RQ4_Q8_EMBED = "HIPFIRE_RQ4_Q8_EMBED", Developer,
        "roughquant4-sim: set 1 to simulate Q8 on embed/lm_head for an honest \
         mq4 comparison. Same purpose as the roughquant2 switch.";

    MIXED_BPW_RANK = "HIPFIRE_MIXED_BPW_RANK", Developer,
        "Set 1 to dump the `--mixed-bpw` sensitivity ranking and exit before \
         quantizing. Separates a bad RANKING from a bad SEARCH when the \
         allocator loses to hand-picked promotions — the two need different \
         fixes and the dump costs only the sensitivity pass.";

    MIXED_BPW_FULL_H = "HIPFIRE_MIXED_BPW_FULL_H", Developer,
        "Set 1 to rank `--mixed-bpw` candidates by the FULL Hessian output error \
         `tr(dW H dW^T)` instead of its diagonal (imatrix) approximation. Off by \
         default because it was measured not to matter: it reorders 38 of 113 \
         tensors by at most 3 places and does not move o_proj out of the bottom \
         third, for several minutes of extra work. Any tr(dW H dW^T) is \
         layer-local, and o_proj matters through error propagated downstream.";

    MIXED_BPW_GAMMA = "HIPFIRE_MIXED_BPW_GAMMA", Developer,
        "Path to a `calib_gamma` JSON table of per-tensor output-gradient energy. \
         Multiplies the `--mixed-bpw` sensitivity, supplying the K-FAC output \
         factor the H-side objective omits. A tensor absent from the table \
         scores 0 rather than keeping an unscaled score, which would let it \
         dominate. Unset leaves the objective input-covariance only.";

    // ── Quantizer: MiniMax expert precision (hipfire-quantize) ──────────────
    // Presence-only switches: these are read with `is_set`, so `=0` still counts
    // as set. That is the pre-existing `var_os` behaviour, kept deliberately.
    MINIMAX_EXPERT_MQ6 = "HIPFIRE_MINIMAX_EXPERT_MQ6", Developer,
        "Set (to any value) to emit MiniMax routed experts as MQ6 — the oracle \
         check against the MQ4 baseline. Equivalent to `--format mq6` for the \
         experts alone.";

    MINIMAX_EXPERT_MQ2L = "HIPFIRE_MINIMAX_EXPERT_MQ2L", Developer,
        "Set (to any value) to emit MiniMax routed experts as MQ2-Lloyd, the \
         sub-4-bit hipx target. Equivalent to `--format mq2-lloyd` for the \
         experts alone.";

    MINIMAX_EXPERT_MQ3L = "HIPFIRE_MINIMAX_EXPERT_MQ3L", Developer,
        "Set (to any value) to emit MiniMax routed experts as MQ3-Lloyd. \
         Equivalent to `--format mq3-lloyd` for the experts alone.";

    MINIMAX_PROMOTE_MQ4 = "HIPFIRE_MINIMAX_PROMOTE_MQ4", Developer,
        "Comma-separated MiniMax layer ranges (`12-45,50`, inclusive) whose \
         experts are forced UP to MQ4 regardless of the base `--format`. The \
         forward dispatches expert dtype per layer, so a model can carry an \
         MQ2-Lloyd base with MQ4 on the quant-sensitive middle layers.";

    MINIMAX_PROMOTE_MQ6 = "HIPFIRE_MINIMAX_PROMOTE_MQ6", Developer,
        "Comma-separated MiniMax layer ranges forced UP to MQ6. Same form and \
         mechanism as `HIPFIRE_MINIMAX_PROMOTE_MQ4`.";

    // ── Diagnostics fixtures (hipfire-quantize) ─────────────────────────────
    HFHS_REAL = "HIPFIRE_HFHS_REAL", Developer,
        "Path to a real `.hessian.bin` for the `hfhs_diag` opt-in smoke test. \
         Unset skips that test rather than failing it. Renamed from the bare \
         `HFHS_REAL` so it fits the HIPFIRE_ prefix the table requires.";

    // ── Lossless BF16 recodings (hipfire-runtime) ───────────────────────────
    BF16L3_RESIDENT = "HIPFIRE_BF16L3_RESIDENT", Developer,
        "Extend LUT3 residency to EVERY Bf16Lut3 tensor. A LUT3 lm_head is already resident by DEFAULT — it is the only large pure-GEMV consumer, served by `gemv_bf16l3_xf32`, worth tg128 90.05 -> 101.45 with byte-identical output. Set to `0` to opt out entirely, head included. Setting it to anything else also packs layer weights, which is rarely wanted: there is no BF16L3 GEMM, so they are decoded at load anyway. Huffman is never resident (bit-serial). Gather reads decode explicitly — a lookup takes one arbitrary row and BF16L3's escape plane needs a block walk.";

    BF16_WEIGHTS = "HIPFIRE_BF16_WEIGHTS", Developer,
        "Set `f32` to force F16 weights to upcast to F32 at load instead of \
         staying native. Native F16 lets `weight_gemm` take the batched \
         `gemm_f16_x_f32_wmma` path; the upcast falls back to a per-token GEMV. \
         Rollback switch for that change.";

    // ── Quantizer: Opus container layout (hipfire-quantize) ─────────────────
    OQ_RAGGED_Q8 = "HIPFIRE_OQ_RAGGED_Q8", Developer,
        "Set (to any value) to emit Opus tensors whose K is not a multiple of \
         256 as Q8 rather than zero-padding them to a 256 group. The GPU serving \
         loaders assert `K % 256 == 0`, so padded ragged Opus tensors load only \
         on the NPU-native path; this keeps such artifacts GPU-loadable. Default \
         stays padded-Opus.";
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_prefixed() {
        let mut seen = std::collections::BTreeSet::new();
        for v in ALL {
            assert!(
                v.name.starts_with("HIPFIRE_"),
                "{} is not HIPFIRE_-prefixed",
                v.name
            );
            assert!(seen.insert(v.name), "duplicate declaration for {}", v.name);
        }
    }

    #[test]
    fn descriptions_say_more_than_the_name() {
        for v in ALL {
            // Guards against the generated-boilerplate problem the scanner had:
            // 704 of 705 entries restated the variable name as a sentence.
            assert!(
                v.description.len() > 40,
                "{} needs a description a user can act on",
                v.name
            );
            assert!(
                !v.description.contains(v.name),
                "{} description just restates the name",
                v.name
            );
        }
    }

    #[test]
    fn flag_and_is_off_spellings() {
        // Exercised through a variable that is certainly unset.
        const ABSENT: EnvVar = EnvVar {
            name: "HIPFIRE_DEFINITELY_NOT_SET_IN_TESTS",
            description: "test-only",
            tier: Tier::Developer,
        };
        assert!(!ABSENT.flag());
        assert!(!ABSENT.is_off(), "unset must not read as explicitly off");
        assert!(!ABSENT.is_set());
        assert_eq!(ABSENT.parse_or(7usize), 7);
        assert_eq!(ABSENT.parse::<usize>(), None);
    }
}
