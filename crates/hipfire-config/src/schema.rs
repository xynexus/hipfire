// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire - see LICENSE and NOTICE in the project root.

//! Config schema metadata shared by CLI, daemon operator APIs, TUI/WebUI, and
//! generated docs.

use serde::Serialize;

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigScope {
    Global,
    Host,
    Node,
    Pool,
    Model,
    Runtime,
    Eval,
    Training,
    Request,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigMutability {
    Static,
    LoadTime,
    RuntimeReloadable,
    RequestOnly,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RestartImpact {
    None,
    ReloadModel,
    RestartDaemon,
    RestartService,
    ReconnectClients,
}

/// What must already be on disk for a [`ConfigType::Path`] value to be usable.
///
/// Checked at startup and by `doctor`, never in the resolver: the resolver is
/// pure and runs in tests and the settings editor, where touching the
/// filesystem would be both wrong and slow. Existence is also TOCTOU — it says
/// the path was there at boot, not that it will be there at use — which is why
/// a failure here is a warning and never fatal.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PathExistence {
    /// An input: the path itself must already exist. A missing one is a typo or
    /// an unmounted volume, and finding out at load time means finding out
    /// after the expensive part.
    Exists,
    /// An output: hipfire creates the path on first use, so it need not exist —
    /// but its PARENT must, because nothing here creates a directory tree. A
    /// root under a parent that does not exist fails on first write, long after
    /// the config was read.
    ParentExists,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConfigType {
    Bool,
    U8,
    U16,
    U32,
    U64,
    I32,
    F64,
    String,
    Path {
        existence: PathExistence,
    },
    Enum {
        values: &'static [&'static str],
    },
    Json,
    /// A value that may be any ONE of several domains — a closed set of
    /// sentinels OR an open one, e.g. `ngram_store_root`'s "ram"/"none"/"off"
    /// or a directory path.
    ///
    /// Arms are tried in order and the first that accepts wins, so ORDER IS
    /// SEMANTIC: an open arm (`String`, `Path`, `Json`) accepts nearly
    /// anything, so it must come last or it swallows the sentinels behind it.
    OneOf {
        arms: &'static [ConfigType],
    },
}

/// Split a `dflash_draft` value into (mode, explicit drafter path).
///
/// One setting answers both questions, because they were never independent: a
/// mode with no drafter to apply it to is half a decision, and naming a drafter
/// while leaving the mode `off` is a contradiction the operator has to notice.
/// So a PATH implies `on` — naming one is asking for it.
///
/// Empty is `off`: an unset string is not a path, and the field's own default
/// says off.
pub fn dflash_draft_setting(value: &str) -> (&str, Option<&str>) {
    match value.trim() {
        "" | "off" => ("off", None),
        "auto" => ("auto", None),
        "on" => ("on", None),
        path => ("on", Some(path)),
    }
}

/// Config keys that have been renamed, as `(old, new)`.
///
/// An old key is honoured and reported, not dropped. Dropping is what this
/// codebase keeps getting wrong — a setting that reads fine and does nothing is
/// worse than one that errors, because nothing ever says so.
///
/// The n-gram family took the `ngram_spec_` prefix of its own enable flag, so
/// the speculative-decode knobs are greppable as one group. `dflash_ngram_block`
/// became `dflash_no_repeat_ngram`: it BANS the token after a repeated n-gram
/// (`sampler::apply_ngram_block`), the opposite of what the `ngram_spec` family
/// does with n-grams, and "block" everywhere else here means the block of B
/// speculative tokens.
pub const RENAMED_KEYS: &[(&str, &str)] = &[
    ("ngram_store_root", "ngram_spec_store_root"),
    ("ngram_scope", "ngram_spec_scope"),
    ("ngram_store_mb", "ngram_spec_store_mb"),
    ("ngram_orders", "ngram_spec_orders"),
    ("ngram_chain_floor", "ngram_spec_chain_floor"),
    ("ngram_max_spine", "ngram_spec_max_spine"),
    ("ngram_promote_count", "ngram_spec_promote_count"),
    ("ngram_write_target", "ngram_spec_write_target"),
    ("dflash_ngram_block", "dflash_no_repeat_ngram"),
    // `dflash_mode` and `dflash_draft` were one question asked twice: the mode
    // and the drafter it applies to. The values carry over unchanged, and a path
    // now says "on" by naming what to use.
    ("dflash_mode", "dflash_draft"),
    // The verify block and its controller are properties of SPECULATION, not of
    // the DFlash drafter: `spec_step_dflash` is the shared verify engine, and
    // both settings apply with no drafter loaded at all. `HIPFIRE_DFLASH_BLOCK`
    // keeps working through these entries (the env layer resolves old names).
    ("dflash_adaptive_b", "spec_adaptive_block"),
    ("dflash_block", "spec_block"),
];

/// Sentinel values of [`NGRAM_STORE_ROOT_RAM`] meaning "keep tables in RAM".
///
/// Declared here so the domain has ONE home. It used to live only in
/// `NgramSetup::persists()` and in this field's prose description, with nothing
/// binding the two.
pub const NGRAM_STORE_ROOT_RAM: &[&str] = &["", "ram", "none", "off"];

#[derive(Debug, Clone, Copy, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", content = "condition", rename_all = "snake_case")]
pub enum Requirement {
    Optional,
    Required,
    RequiredWhen(&'static str),
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ConfigField {
    pub key: &'static str,
    #[serde(rename = "type")]
    pub ty: ConfigType,
    pub requirement: Requirement,
    pub default: Option<&'static str>,
    pub scopes: &'static [ConfigScope],
    pub mutability: ConfigMutability,
    pub owner: &'static str,
    pub description: &'static str,
    pub validation: Option<&'static str>,
    pub secret: bool,
    pub restart_impact: RestartImpact,
    pub env: &'static [&'static str],
}

const GLOBAL_RUNTIME: &[ConfigScope] = &[ConfigScope::Global, ConfigScope::Runtime];
const GLOBAL_MODEL_RUNTIME: &[ConfigScope] = &[
    ConfigScope::Global,
    ConfigScope::Model,
    ConfigScope::Runtime,
];
const GLOBAL_MODEL_REQUEST: &[ConfigScope] = &[
    ConfigScope::Global,
    ConfigScope::Model,
    ConfigScope::Request,
];

macro_rules! field {
    (
        $key:literal,
        $ty:expr,
        $requirement:expr,
        $default:expr,
        $scopes:expr,
        $mutability:expr,
        $description:literal
        $(, validation: $validation:literal)?
        $(, env: [$($env:literal),* $(,)?])?
    ) => {
        ConfigField {
            key: $key,
            ty: $ty,
            requirement: $requirement,
            default: $default,
            scopes: $scopes,
            mutability: $mutability,
            owner: "hipfire-config",
            description: $description,
            validation: field!(@validation $($validation)?),
            secret: false,
            restart_impact: RestartImpact::None,
            env: field!(@env $($($env),*)?),
        }
    };
    (@validation $validation:literal) => {
        Some($validation)
    };
    (@validation) => {
        None
    };
    (@env $($env:literal),*) => {
        &[$($env),*]
    };
    (@env) => {
        &[]
    };
}

pub static CONFIG_FIELDS: &[ConfigField] = &[
    field!(
        "host",
        ConfigType::String,
        Requirement::Optional,
        Some("127.0.0.1"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Bind host for the OpenAI-compatible HTTP server. Defaults to loopback; set to 0.0.0.0 to expose on all interfaces.",
        validation: "valid IP address or hostname"
    ),
    field!(
        "port",
        ConfigType::U16,
        Requirement::Optional,
        Some("11435"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Bind port for the OpenAI-compatible HTTP server."
    ),
    field!(
        "cors_allowed_origins",
        ConfigType::Json,
        Requirement::Optional,
        Some("[]"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Browser origins allowed to call the HTTP API cross-origin. Empty disables CORS (same-origin only); [\"*\"] allows any origin; otherwise an explicit allowlist such as [\"http://localhost:8080\"].",
        validation: "JSON array of origin strings, or [\"*\"]"
    ),
    field!(
        "admin_user",
        ConfigType::String,
        Requirement::Optional,
        Some("admin"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Username for the /admin console login. The password is set separately with `hipfire admin set-password` (argon2id hash stored in ~/.hipfire/admin.passwd, never in config)."
    ),
    field!(
        "api_auth_mode",
        ConfigType::Enum {
            values: &["auto", "off", "optional", "required"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "API credential policy. auto allows anonymous API calls only on loopback and requires credentials on non-loopback binds; off, optional, and required are explicit overrides.",
        validation: "one of: auto, off, optional, required"
    ),
    field!(
        "unsafe_allow_unauthenticated_remote",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Explicit acknowledgement required before off or optional API authentication may bind to a non-loopback address."
    ),
    field!(
        "sdapi_output_root",
        ConfigType::String,
        Requirement::Optional,
        Some("/tmp/hipfire-sdapi"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Root directory for images saved by the SD API compatibility routes (save_images: true). Client-supplied outdir_* override_settings are ignored; every SD API image write stays under this root."
    ),
    field!(
        "sdapi_max_dimension",
        ConfigType::U32,
        Requirement::Optional,
        Some("4096"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Upper bound on any single SD API dimension (width/height and their highres/firstphase variants). Requests above it get a 400. The admin's DoS ceiling; clients may request smaller, never larger."
    ),
    field!(
        "sdapi_max_steps",
        ConfigType::U32,
        Requirement::Optional,
        Some("200"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Upper bound on SD API step counts (steps and hr_second_pass_steps)."
    ),
    field!(
        "sdapi_max_batch_size",
        ConfigType::U32,
        Requirement::Optional,
        Some("8"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Upper bound on SD API batch_size."
    ),
    field!(
        "sdapi_max_n_iter",
        ConfigType::U32,
        Requirement::Optional,
        Some("16"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Upper bound on SD API n_iter."
    ),
    field!(
        "sdapi_max_total_batches",
        ConfigType::U32,
        Requirement::Optional,
        Some("32"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Upper bound on batch_size × n_iter (total images generated per request)."
    ),
    field!(
        "models_dir",
        ConfigType::Path {
            existence: PathExistence::Exists,
        },
        Requirement::Optional,
        None,
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Primary local model root. When unset, Hipfire uses ~/.hipfire/models."
    ),
    field!(
        "models_network_dir",
        ConfigType::Path {
            existence: PathExistence::Exists,
        },
        Requirement::Optional,
        None,
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Optional extra read-only model root (e.g. an NFS share such as /srv/hipfire). When set, the network-facing server routes resolve model identifiers within this root in addition to models_dir. Unset by default; local CLI/eval callers are unaffected."
    ),
    field!(
        "default_model",
        ConfigType::String,
        Requirement::Optional,
        None,
        GLOBAL_RUNTIME,
        ConfigMutability::LoadTime,
        "Model tag, alias, or path to use when a request omits the model."
    ),
    field!(
        "default_image_model",
        ConfigType::String,
        Requirement::Optional,
        None,
        GLOBAL_RUNTIME,
        ConfigMutability::LoadTime,
        "Diffusion model the /sdapi/v1 image routes use when neither the request nor the client's sd_model_checkpoint option names one. Independent of default_model, which serves chat."
    ),
    field!(
        "prewarm_priority",
        ConfigType::U32,
        Requirement::Optional,
        Some("0"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Startup background prewarm priority for a model. Set per model under model_overrides; 0 disables prewarm, higher values load earlier."
    ),
    field!(
        "max_seq",
        ConfigType::U32,
        Requirement::Optional,
        Some("8192"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Maximum context/KV-cache capacity allocated at model load."
    ),
    field!(
        "max_tokens",
        ConfigType::U32,
        Requirement::Optional,
        Some("512"),
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Default maximum number of generated tokens per request."
    ),
    field!(
        "temperature",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.3"),
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Default sampling temperature.",
        validation: "0.0.."
    ),
    field!(
        "top_p",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.8"),
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Default nucleus sampling probability.",
        validation: "0.0..=1.0"
    ),
    field!(
        "repeat_penalty",
        ConfigType::F64,
        Requirement::Optional,
        Some("1.05"),
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Default repeat penalty for generated text.",
        validation: "0.0.."
    ),
    field!(
        "resource_lock_enabled",
        ConfigType::Bool,
        Requirement::Optional,
        Some("true"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Whether hipfire serve asks the daemon to acquire physical accelerator resource locks at startup."
    ),
    field!(
        "resource_lock_gpus",
        ConfigType::Json,
        Requirement::Optional,
        Some("[\"auto\"]"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "GPU resources to lease before HIP initialization. [\"auto\"] maps to the daemon's detected/visible HIP device."
    ),
    field!(
        "resource_lock_npus",
        ConfigType::Json,
        Requirement::Optional,
        Some("[]"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "NPU resources to lease before accelerator initialization. [] disables NPU leases; [\"auto\"] leases every detected NPU."
    ),
    field!(
        "resource_lock_wait_ms",
        ConfigType::U32,
        Requirement::Optional,
        Some("0"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Milliseconds to wait for busy resource leases during daemon startup; 0 fails fast."
    ),
    field!(
        "scheduler_system_memory_budget_bytes",
        ConfigType::U64,
        Requirement::Optional,
        Some("0"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "System-memory budget claimed by the residency scheduler. 0 disables the budget guard."
    ),
    field!(
        "scheduler_system_memory_headroom_bytes",
        ConfigType::U64,
        Requirement::Optional,
        Some("0"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "System-memory headroom preserved by residency admission. 0 disables the headroom guard."
    ),
    field!(
        "scheduler_vram_budget_bytes",
        ConfigType::U64,
        Requirement::Optional,
        Some("0"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "VRAM budget claimed by the residency scheduler. 0 disables the budget guard."
    ),
    field!(
        "scheduler_vram_headroom_bytes",
        ConfigType::U64,
        Requirement::Optional,
        Some("0"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "VRAM headroom preserved by residency admission. 0 disables the headroom guard."
    ),
    field!(
        "heatguard",
        ConfigType::Enum {
            values: &["auto", "off"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_RUNTIME,
        ConfigMutability::Static,
        "Cooperate with heatguard, the host's thermal and memory guard \
         (/run/heatguard). `auto` follows it whenever it publishes: as host memory \
         runs short the server drops prefix checkpoints, then unloads idle model \
         workers and answers new model loads with 503 + Retry-After, instead of \
         being killed; while the host runs hot it defers low-priority, training \
         and image work. A missing or stale heatguard means no pressure. `off` \
         ignores it. See docs/HEATGUARD.md."
    ),
    field!(
        "sampler_rng",
        ConfigType::Enum {
            values: &["fixed", "random"]
        },
        Requirement::Optional,
        Some("fixed"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Sampler RNG seeding. 'fixed' reproduces today's behaviour (every temperature>0 request starts from the same constant, so identical prompts give identical output); 'random' seeds each stream from entropy so concurrent requests are independent. Greedy decode never consults the RNG and is unaffected either way."
    ),
    field!(
        "model_residency_mode",
        ConfigType::Enum {
            values: &["auto", "full", "qwen_moe_modules"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Model residency strategy selected by the scheduler."
    ),
    field!(
        "kv_cache",
        ConfigType::Enum {
            values: &["auto", "q8", "asym2", "asym3", "asym4", "kvarn2", "kvarn", "kvarn4", "kvarn8"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "KV-cache precision and memory policy. NOTE: q8 and asym2/asym3/asym4 are \
         DEPRECATED and the model loader REFUSES them unless HIPFIRE_KV_ALLOW_DEPRECATED=1 — \
         single-tier KVarN strictly dominates them (better PPL+KLD at iso-memory, both \
         short and long ctx; see docs/plans/2026-07-12-hot-cold-hierarchical-kv-implementation.md \
         and NEXT-STEPS Phase D). Prefer kvarn. They remain accepted values only so an \
         existing config still resolves and gets named by a diagnostic rather than \
         silently rewritten; see DEPRECATED_KV_MODES."
    ),
    field!(
        "lora_adapter",
        ConfigType::String,
        Requirement::Optional,
        Some("\"\""),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Absolute path of a weight-site adapter (`.lora.hfq`, from `hipfire lora \
         convert`) attached when the model loads, for its whole residency. Set it \
         in a `model_overrides` entry: an adapter is specific to its base model. \
         Empty attaches none. Supported on qwen4_exp (Qwen4 / Qwen3.8-Flash-Next) \
         for attention o_proj, DeltaNet out_proj, shared-expert down and embedding \
         targets; an adapter naming other weights is refused whole and the model \
         loads without it (logged as an ERROR)."
    ),
    field!(
        "weight_patch",
        ConfigType::String,
        Requirement::Optional,
        Some("\"\""),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Absolute path of a weight patch (from `hipfire-quantize --patch-only`) laid \
         over the model file when it loads: the patch's tensors replace the model's, \
         at no run-time cost and without changing the file. Set it in a \
         `model_overrides` entry: a patch fits exactly one model file, and the load \
         fails if it does not fit. Empty loads the model as stored. Do not also \
         attach the same adapter through `lora_adapter`: it would apply twice."
    ),
    field!(
        "lmhead_twostage",
        ConfigType::String,
        Requirement::Optional,
        Some("\"\""),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Two-stage lm_head decode: a coarse shortlist pass then a full-precision \
         rescore. `q2` (2-bit tier) or `q4`; append `:<K>` to set the shortlist \
         width. Empty disables it and the exact full-vocab GEMV runs. \
         \
         On Qwen3.8-27B it is a NET LOSS, for two reasons worth knowing before \
         enabling it. (1) Under spec decode it never runs at all: the two-stage \
         site is the batch-1 lowered decode forward, and verify scores B tokens \
         through the batched path. (2) Under plain decode it does run and decode \
         gets 2.7% faster (14.7 -> 15.1 tok/s) — exactly the predicted saving, \
         since the coarse tier cuts a 675 MB head to 318 MB and that head is only \
         4.4% of a 15.46 GB model — but the tier is BUILT AT RUNTIME because the \
         artifact carries none, costing ~4.2 s charged to TTFT. Breakeven is \
         ~2350 tokens in one generation; at 160 tokens it is 25% worse \
         end-to-end. Quantize with a coarse tier (or cache the built one) and \
         this becomes a free 2.7%. \
         \
         On Qwen3.8-Flash-Next (Q8_0 head, MTP on) it is a WIN, set per model: \
         the MTP draft head already builds a 2-bit tier, and with this set every \
         verify row reads that tier once for all rows (one 159 MB pass instead \
         of 675 MB) and rescores its own shortlist exactly. The tier's `q2`/`q4` \
         prefix is ignored there; only the shortlist width applies. Greedy \
         output is token-identical in the measured runs."
    ),
    field!(
        "oq_compact_multicol_wide",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Wide (8-lane, dwordx4) compact multicol decode GEMV. Needs K % 1024 == 0; \
         the narrow kernel is the fallback where that does not hold. Measured \
         24.3 -> 55.5 tok/s on Qwen3.8-27B (gfx1151), which makes it the single \
         largest decode lever on that model — and it defaults OFF while it is \
         proven against the narrow kernel on more shapes. Was reachable only as \
         HIPFIRE_OQ_COMPACT_MULTICOL_WIDE, so the engine's headline throughput \
         depended on knowing an env var."
    ),
    field!(
        "qwen35_paged_experts",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Stream qwen3.5-MoE routed experts from host memory instead of keeping \
         every expert resident. Lets a routed-expert artifact larger than the \
         host's headroom load at all; costs a host-to-GPU fetch on an expert \
         cache miss. Defaults OFF so existing deployments keep full residency.",
        env: ["HIPFIRE_QWEN35_PAGED_EXPERTS"]
    ),
    field!(
        "qwen35_final_checkpoints",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Mint a Final checkpoint for every prefilled qwen3.5 session. OFF by \
         default: the checkpoint is a deep clone of the session state, nothing \
         can attach to it (the reuse path needs a runtime_state_handle no \
         production caller sets), and releasing the request session does not \
         free it — so every request retained a second session's worth of KV \
         until the host ran out. Semantic boundary checkpoints were already \
         opt-in; this makes Final consistent with them. Turn on only when \
         developing state-handle reuse.",
        env: ["HIPFIRE_QWEN35_FINAL_CHECKPOINTS"]
    ),
    field!(
        "qwen35_expert_cache_mb",
        ConfigType::U32,
        Requirement::Optional,
        Some("8192"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Resident budget in MiB for the paged routed-expert cache. Only \
         meaningful with qwen35_paged_experts. Larger trades host memory for \
         fewer expert fetches.",
        env: ["HIPFIRE_QWEN35_EXPERT_CACHE_MB"]
    ),
    field!(
        "load_mem_check",
        ConfigType::Bool,
        Requirement::Optional,
        Some("true"),
        GLOBAL_RUNTIME,
        ConfigMutability::LoadTime,
        "Refuse a load whose estimated resident size will not fit in \
         MemAvailable. On a unified-memory host an over-large load does not \
         fail the loader — it invokes the OOM killer on whatever else is \
         running, so turn this off only when the estimate is known to \
         over-count (e.g. paged experts, which it does not model).",
        env: ["HIPFIRE_LOAD_MEM_CHECK"]
    ),
    field!(
        "load_mem_reserve_gib",
        ConfigType::U32,
        Requirement::Optional,
        Some("4"),
        GLOBAL_RUNTIME,
        ConfigMutability::LoadTime,
        "GiB the load check leaves free for the rest of the system. Enough to \
         keep the session's supervisor processes alive so a too-large load \
         fails as a refusal rather than a reaping.",
        env: ["HIPFIRE_LOAD_MEM_RESERVE_GIB"]
    ),
    field!(
        "deltanet_state_precision",
        ConfigType::Enum {
            values: &["fp16", "fp32"]
        },
        Requirement::Optional,
        Some("fp16"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Storage dtype for the Gated DeltaNet recurrent state (the S matrices). \
         Defaults to fp16 as of 2026-08-27. Measured on Qwen3.8-27B--oq4.25++: \
         generation is BYTE-IDENTICAL to fp32 across code/prose/numbers/JSON \
         prompts, and spec-decode acceptance IMPROVES — tau 3.682 -> 4.103 \
         (+11.4%), decode 14.5-16.8 -> 18.9-19.1 tok/s. tau is deterministic and \
         reproduced exactly across repeats, so that is signal, not run noise. \
         Plain AR decode is flat, so the win is specific to speculative decode: \
         the drafter sees the verify path's hidden states and agrees with the \
         fp16 ones more often, while the verifier's committed tokens are \
         unchanged. fp32 remains available as the diffing oracle — losing the \
         ability to compare against it is how quantised state hid for months. \
         NOTE fp16 narrows once per LAUNCH, so a batched call is not identical \
         to the same tokens issued one at a time; fp32 has no narrowing and is \
         identical either way. That asymmetry is real but was MEASURED not to \
         drive the spec-decode/AR divergence (docs/bugs/2026-08-27-spec-decode-\
         ar-divergence.md)."
    ),
    field!(
        "kv_window_precision",
        ConfigType::Enum {
            values: &["auto", "f16", "f32"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Storage dtype for the KVarN recent window (the trailing partial block held \
         unquantised before flush). `auto` picks the narrowest dtype every consumer \
         supports. Each value in the window is read by exactly ONE dot product per \
         decode step before being quantised to 4-bit on flush, so f16 is ~900x tighter \
         than the fate of the data it holds (measured Q.K rel err: f16 2.07e-4, bf16 \
         1.67e-3, the 4-bit it becomes 1.88e-1); f16 beats bf16 because K is bounded, so \
         mantissa outweighs exponent range. `auto` still resolves to f32 while \
         Gpu::kvarn_attend stages the window with a 4-bytes/element dtod blit and gathers \
         tiles from it as f32 — the fallback is announced at load. Worth ~4 MiB and ~0.1% \
         of bandwidth on a 16-KV-layer 27B, more on a full-attention model."
    ),
    field!(
        "kv_adaptive",
        ConfigType::Enum {
            values: &["off", "auto"]
        },
        Requirement::Optional,
        Some("off"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Adaptive KV-cache policy."
    ),
    field!(
        "flash_mode",
        ConfigType::Enum {
            values: &["auto", "always", "never"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Flash-attention selection policy."
    ),
    field!(
        "max_resident_workers",
        ConfigType::U32,
        Requirement::Optional,
        Some("2"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "How many model workers may stay resident at once, counting the active \
         one. Switching models PARKS the previous worker with its weights still \
         on the GPU so switching back is instant; beyond this many, the \
         least-recently-used parked worker is unloaded. This is a COUNT, not a \
         byte budget — two large models can still exhaust the pool, which is why \
         a load that does not fit evicts parked workers regardless of this value. \
         `1` keeps only the active worker (no warm spares); `0` is treated as `1`."
    ),
    field!(
        "dflash_draft",
        // Enum arm FIRST: an open arm accepts nearly anything and would swallow
        // the words behind it. (`off`/`auto`/`on` also fail the Path arm because
        // a config path must be absolute, but the order is the rule regardless.)
        ConfigType::OneOf {
            arms: &[
                ConfigType::Enum {
                    values: &["off", "auto", "on"],
                },
                ConfigType::Path {
                    existence: PathExistence::Exists,
                },
            ],
        },
        Requirement::Optional,
        Some("off"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "DFlash speculative decode. `off` never loads a drafter; `auto` uses one \
         if discovery finds it (`~/.hipfire/drafts`, next to the model, the \
         models dir); `on` requires one and fails the load if none is found. An \
         absolute PATH names the drafter explicitly, overriding discovery and any \
         embedded component — and implies `on`, because naming a drafter is \
         asking for it. Set it per model under `model_overrides` to pin a \
         drafter the naming convention would not find."
    ),
    field!(
        "spec_adaptive_block",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Let the dspark cost-model controller pick the speculative verify block \
         per window instead of using a fixed width. Named `spec_`, not `dflash_`, \
         because the controller is drafter-agnostic by construction — it consumes \
         only accept depth, proposal count and wall time — and it drives the \
         drafter-free n-gram path too. Was `dflash_adaptive_b`, whose default said \
         `true` while both load sites hardcoded `false`, so it applied to nothing. \
         Default is now `false`, which is what the code actually did and what \
         measurement supports on both paths. With a DFlash drafter, max_block is \
         clamped to the TRAINED block, which already is the in-range optimum, so \
         there is no upside to find and the ramp costs ~25% decode. On the \
         drafter-free n-gram path the honest answer is NOT YET KNOWN, and the \
         earlier claim here that it cost 10-30% has been WITHDRAWN: that \
         comparison was invalid. Speculative decode on this stack does not \
         reproduce plain autoregressive output, so two runs at different block \
         widths generate DIFFERENT token sequences, and their tok/s are not \
         measuring the same work. On the one comparison that was valid -- a warm \
         second request where both arms emitted a byte-identical sequence -- the \
         controller matched the fixed block (338.7 vs 343.9 tok/s) with better \
         verify efficiency (0.78 vs 0.58). It stays off pending a benchmark that \
         holds the output constant; see \
         docs/bugs/2026-09-01-spec-decode-not-output-equivalent-to-ar.md."
    ),
    field!(
        "spec_block",
        ConfigType::U32,
        Requirement::Optional,
        Some("0"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Pin the speculative verify block to a fixed width; 0 means auto. Auto is \
         the trained block for a DFlash drafter, and the spine's own length on the \
         drafter-free n-gram path. A pin also suppresses `spec_adaptive_block`. \
         Named `spec_`, not `dflash_`: this sizes the shared verify engine and \
         applies with no drafter loaded. Replaces the raw `HIPFIRE_DFLASH_BLOCK` \
         env read, which outranked config silently — env is a resolution layer, \
         not a bypass. Values below 2 mean no speculation and are rejected as a \
         likely mistake; write 0 for auto. Worth pinning because B and tau \
         interact and the trained B is not necessarily the throughput optimum: at \
         B=8 with tau 2.42 on Qwen3.8-27B/DFlash2, five of eight drafted positions \
         are discarded every cycle and the draft phase is charged for all of them \
         (52 ms), while a rejection also pays the replay (67-336 ms). Shrinking B \
         cuts both terms without touching per-position acceptance; a batched \
         verify costs about one weight sweep whether B is 3 or 8.",
        validation: "0, or 2..=32"
    ),
    field!(
        "expert_warmup",
        ConfigType::Bool,
        Requirement::Optional,
        Some("true"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Page a paged-expert model's routed experts in while the daemon is idle \
         after load, 64 modules at a time between requests, so the first requests \
         do not pay for it. Only fills the expert cache's free space; it never \
         evicts. qwen4_exp only. On Qwen3.8-Flash-Next-180B--oq4 the whole table \
         (58.6 GiB) is resident after load and a cold 4.5K-token prefill spends \
         ~22 s paging experts without it. A request that arrives mid-warm waits \
         for at most one 64-module step."
    ),
    field!(
        "prefill_weight_copies",
        ConfigType::Bool,
        Requirement::Optional,
        Some("true"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Keep a second copy of weights in the layout the batched prefill wants, \
         built while the daemon is idle, so a prefill does not unpack them each \
         time. Opus and trellis projections are kept as bf16; qwen4_exp's routed \
         experts as tile-major 4-bit, which needs `expert_warmup`. Costs memory \
         (Qwen3.8-27B: 49 GB), so a model's copies are only made where 18 GiB \
         would stay free. Saves ~5% of a 2.7K-token prefill on Qwen3.8-27B."
    ),
    field!(
        "moe_trace",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Record every MoE routing decision of every generate request, for offline \
         expert-scheduling and cache analysis. Each request writes \
         `~/.hipfire/moe_traces/<time>-<request>.bin` (per routed row: u32 position, \
         u16 layer, u16 k, k u16 experts, k u16 weights scaled by 65535) and a \
         `.json` beside it with the request's statistics: model, session, wall \
         time, positions, experts touched per layer, weight by rank, and the \
         expert pager's hits/cold loads/evictions. Covers qwen3.5-MoE and \
         qwen4_exp decode and prefill; rows of the multi-session batched executor \
         are counted but not written. Costs a device-to-host copy of the top-k \
         per layer per token: ~4% decode on Qwen3.5-35B-A3B (gfx1151, 57.6 vs \
         60.0 tok/s), none measurable in prefill, so leave it off for \
         benchmarks. Files are never pruned: 40 bytes per token per layer at \
         top-8 (~1.6 KB per token on a 40-layer model)."
    ),
    field!(
        "ngram_spec",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Opt-in drafter-free n-gram speculative decode; ignored while a DFlash drafter is loaded."
    ),
    field!(
        "ngram_spec_store_root",
        ConfigType::OneOf {
            arms: &[
                ConfigType::Enum {
                    values: NGRAM_STORE_ROOT_RAM,
                },
                ConfigType::Path {
                    existence: PathExistence::ParentExists,
                },
            ],
        },
        Requirement::Optional,
        Some(""),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Root directory for persistent n-gram tables; empty/ram/none/off = RAM only."
    ),
    field!(
        "ngram_spec_scope",
        ConfigType::String,
        Requirement::Optional,
        Some(""),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Tokenizer scope name for n-gram tables; empty = derive from model file."
    ),
    field!(
        "ngram_spec_store_mb",
        ConfigType::U32,
        Requirement::Optional,
        Some("256"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Size in MiB of a newly created n-gram table; this is the fixed budget."
    ),
    field!(
        "ngram_spec_orders",
        ConfigType::String,
        Requirement::Optional,
        Some("8,7,6,5,4,3,2"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "n-gram probe orders, longest first, comma-separated."
    ),
    field!(
        "ngram_spec_chain_floor",
        ConfigType::U8,
        Requirement::Optional,
        Some("8"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Minimum winning order to keep extending an n-gram chain; 0 disables."
    ),
    field!(
        "ngram_spec_min_acceptance",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.0"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Suppress drafting from an n-gram whose MEASURED acceptance is confidently below \
         this, judged by the lower bound of a Wilson interval rather than the raw rate. \
         0 disables. Exists because observation count is a weak proxy for acceptance and \
         at the top end an actively misleading one: on a 400k-token Rust replay, precision \
         peaks at 62.9% for grams seen 9-16 times and FALLS to 56.7% for 17+, the largest \
         bucket. Measured effect at 0.20 (the knee): accepted/step 2.10 -> 1.81, \
         drafted/step 6.31 -> 3.74, verify efficiency 33.3% -> 48.5% — trading 14% of \
         accepted tokens for 41% fewer drafted. Whether that is a win depends on what a \
         wasted draft slot costs on your part, the same axis ngram_spec_chain_floor \
         describes, so it ships off.",
        validation: "0.0..=1.0"
    ),
    field!(
        "ngram_spec_min_acceptance_proposals",
        ConfigType::U32,
        Requirement::Optional,
        Some("8"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Proposals an n-gram needs before `ngram_spec_min_acceptance` may suppress it. \
         Below this the confidence interval is too wide to act on and the gram drafts \
         normally, so no gram is condemned on a short streak."
    ),
    field!(
        "ngram_spec_max_spine",
        ConfigType::U32,
        Requirement::Optional,
        Some("16"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Maximum n-gram draft spine length."
    ),
    field!(
        "ngram_spec_promote_count",
        ConfigType::U16,
        Requirement::Optional,
        Some("3"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Observations before an n-gram is persisted; gates writes, not drafting."
    ),
    field!(
        "ngram_spec_write_target",
        ConfigType::Enum {
            values: &["user", "topic", "none"]
        },
        Requirement::Optional,
        Some("user"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Which n-gram store the write path feeds."
    ),
    field!(
        "dflash_no_repeat_ngram",
        ConfigType::Json,
        Requirement::Optional,
        Some("\"auto\""),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "DFlash n-gram blocking policy; accepts boolean or auto."
    ),
    field!(
        "mtp_mode",
        ConfigType::Enum {
            values: &["auto", "off", "on"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Multi-token prediction sidecar mode."
    ),
    field!(
        "mtp_k",
        ConfigType::U32,
        Requirement::Optional,
        Some("3"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Number of MTP candidate tokens to consider."
    ),
    field!(
        "thinking",
        ConfigType::Enum {
            values: &["off", "on"]
        },
        Requirement::Optional,
        Some("off"),
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Reasoning/thinking display policy for compatible models."
    ),
    field!(
        "reasoning_effort",
        ConfigType::Enum {
            values: &["none", "minimal", "low", "medium", "high", "xhigh"]
        },
        Requirement::Optional,
        None,
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Effort (and so the thinking budget) a request runs at when it names none and \
         leaves thinking on. Unset: unbudgeted, and a template that reads \
         `reasoning_effort` uses its own default -- Qwen3.8-27B's is `xhigh`. Set per model."
    ),
    field!(
        "gpu_slab_load",
        ConfigType::Enum {
            values: &["auto", "off", "on"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "GPU slab loading policy for model weights."
    ),
    field!(
        "jinja_chat",
        ConfigType::Enum {
            values: &["auto", "off", "on"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Render prompts with the model's Jinja chat template instead of the hand-rolled \
         ChatFrame scaffold. `auto` (the default) lets the model's architecture decide, \
         which is not one answer: Qwen3.5 uses the scaffold — \
         templates/eval/DURABILITY-2026-06-09.md records Jinja as not yet \
         flip-the-default ready there, pending cache-under-jinja wiring and a `| tojson` \
         tool-render skew fix — while every other family renders the template it ships. \
         `on` is worth setting per model under `model_overrides` where tool calling \
         matters: with the scaffold the template's `{% if tools %}` branch never fires, \
         so the model is never told a tool exists and improvises call syntax as free \
         text. `off` forces the scaffold. A model shipping no chat template always gets \
         the scaffold. Was reachable only as HIPFIRE_JINJA_CHAT, which still overrides \
         this when set."
    ),
    field!(
        "chat_template_file",
        ConfigType::Path {
            existence: PathExistence::Exists,
        },
        Requirement::Optional,
        None,
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Jinja chat template to use instead of the one embedded in the artifact. Takes \
         effect only when `jinja_chat` is on, since the template drives prompt rendering \
         only there — otherwise it feeds stop-policy profiling alone. Set it per model \
         under `model_overrides` to fix one model without touching the rest. Was \
         reachable only as HIPFIRE_CHAT_TEMPLATE_FILE, which still overrides this."
    ),
    field!(
        "prompt_normalize",
        ConfigType::Bool,
        Requirement::Optional,
        Some("true"),
        GLOBAL_MODEL_REQUEST,
        ConfigMutability::RequestOnly,
        "Whether prompts are normalized before tokenization."
    ),
    field!(
        "cask_auto_attach",
        ConfigType::Bool,
        Requirement::Optional,
        Some("true"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Whether compatible CASK/TriAttention sidecars may auto-attach."
    ),
    field!(
        "cask_sidecar",
        ConfigType::Path {
            existence: PathExistence::Exists,
        },
        Requirement::RequiredWhen("cask == true && cask_auto_attach == false"),
        None,
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Explicit CASK/TriAttention sidecar path."
    ),
    field!(
        "cask",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Enable CASK/TriAttention behavior where supported."
    ),
    field!(
        "cask_budget",
        ConfigType::U32,
        Requirement::Optional,
        Some("512"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "CASK token or block budget."
    ),
    field!(
        "cask_beta",
        ConfigType::U32,
        Requirement::Optional,
        Some("128"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "CASK beta control value."
    ),
    field!(
        "cask_core_frac",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.5"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Fraction of CASK core candidates to keep.",
        validation: "0.0..=1.0"
    ),
    field!(
        "cask_fold_m",
        ConfigType::U32,
        Requirement::Optional,
        Some("2"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "CASK fold factor."
    ),
    field!(
        "mmq_screen",
        ConfigType::Enum {
            values: &["auto", "off", "on"]
        },
        Requirement::Optional,
        Some("auto"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "MMQ safety screening mode."
    ),
    field!(
        "mmq_screen_threshold",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.10"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "MMQ screening rejection threshold.",
        validation: "0.0..=1.0"
    ),
    field!(
        "prefill_compression",
        ConfigType::Enum {
            values: &["off", "auto", "on"]
        },
        Requirement::Optional,
        Some("off"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Long-context prefill compression mode."
    ),
    field!(
        "prefill_threshold",
        ConfigType::U32,
        Requirement::Optional,
        Some("32768"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Context length threshold for prefill compression."
    ),
    field!(
        "prefill_keep_ratio",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.05"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Fraction of prefill blocks to keep under compression.",
        validation: "0.0..=1.0"
    ),
    field!(
        "prefill_alpha",
        ConfigType::F64,
        Requirement::Optional,
        Some("0.85"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Prefill compression scoring alpha.",
        validation: "0.0..=1.0"
    ),
    field!(
        "prefill_min_keep",
        ConfigType::U32,
        Requirement::Optional,
        Some("2048"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Minimum tokens or blocks retained during prefill compression."
    ),
    field!(
        "prefill_sink",
        ConfigType::U32,
        Requirement::Optional,
        Some("256"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Prefix sink size retained during prefill compression."
    ),
    field!(
        "prefill_recent",
        ConfigType::U32,
        Requirement::Optional,
        Some("1024"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Recent context size retained during prefill compression."
    ),
    field!(
        "prefill_block",
        ConfigType::U32,
        Requirement::Optional,
        Some("128"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Block size used by prefill compression."
    ),
    field!(
        "prefill_drafter",
        ConfigType::Path {
            existence: PathExistence::Exists,
        },
        Requirement::RequiredWhen("prefill_compression != 'off' && prefill_drafter_device >= 0"),
        None,
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Optional drafter artifact for prefill compression."
    ),
    field!(
        "prefill_drafter_device",
        ConfigType::I32,
        Requirement::Optional,
        Some("-1"),
        &[
            ConfigScope::Global,
            ConfigScope::Host,
            ConfigScope::Node,
            ConfigScope::Model
        ],
        ConfigMutability::LoadTime,
        "Preferred accelerator device for the prefill drafter."
    ),
    field!(
        "prefill_profile",
        ConfigType::Bool,
        Requirement::Optional,
        Some("false"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Emit prefill compression profiling details."
    ),
    field!(
        "prefill_sparse_threshold",
        ConfigType::U32,
        Requirement::Optional,
        Some("32768"),
        GLOBAL_MODEL_RUNTIME,
        ConfigMutability::LoadTime,
        "Context threshold for sparse prefill behavior."
    ),
    ConfigField {
        key: "model_overrides",
        ty: ConfigType::Json,
        requirement: Requirement::Optional,
        default: Some("{}"),
        scopes: &[ConfigScope::Global, ConfigScope::Model],
        mutability: ConfigMutability::LoadTime,
        owner: "hipfire-config",
        description: "Sparse per-model override map layered on top of global config.",
        validation: Some("object keyed by model tag"),
        secret: false,
        restart_impact: RestartImpact::ReloadModel,
        env: &[],
    },
];

pub fn config_schema() -> &'static [ConfigField] {
    CONFIG_FIELDS
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{config_schema, Requirement};

    #[test]
    fn config_schema_keys_are_unique() {
        let fields = config_schema();
        let mut seen = BTreeSet::new();
        for field in fields {
            assert!(seen.insert(field.key), "duplicate config key {}", field.key);
        }
    }

    #[test]
    fn config_schema_has_conditional_required_fields() {
        assert!(config_schema()
            .iter()
            .any(|field| matches!(field.requirement, Requirement::RequiredWhen(_))));
    }
}
