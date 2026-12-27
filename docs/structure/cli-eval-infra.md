# CLI, evaluation, speculative decoding and shared infrastructure

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

The 25 crates in this group fall into four layers. The first is kernel selection: hipfire-dispatch owns per-family choices, and hipfire-dispatch-tests checks them without a GPU. The second is speculative decoding: hipfire-specdecode is the shared core, the ngram crate is a real drafter-free strategy, and the dspark crate holds the most real code, while the dflash, ddtree and mtp crates are dead P0 scaffolds (11, 11 and 10 lines, no dependents). The third is shared contracts: hipfire-config, hipfire-env, hipfire-model, hipfire-prompt, hipfire-generate, hipfire-state, hipfire-mixer, hipfire-evidence, hipfire-lock and hipfire-build-info define settings, identities, request types, sequence state, provenance and locking that the daemon, server and arch crates depend on. The fourth is operator and evaluation surfaces: hipfire-cli (the binary) embeds the TUI, monitor, eval and atlas, and hipfire-eval, hipfire-coherence and hipfire-atlas measure models. redline is an isolated HIP-free research engine with no workspace dependents. scripts/, tests/ and tools/ hold the non-crate tooling, split by the AGENTS rule that gates live in tests/ and experiments or oracles in scripts/ and tools/.

The main duplication themes are: flock logic in hipfire-cli/commands/lock.rs against hipfire-lock; ChatML literals and MD5 or argmax/sampling helpers scattered through arch crates and runtime examples despite hipfire-prompt being declared the single source; two verifier traits (SpecDecodeTarget in hipfire-specdecode, SpecTarget in hipfire-specdecode-dspark); and direct std::env reads (about 315 files) that bypass the hipfire-env registry the crate exists to enforce. Several doc comments overstate or lag the code: hipfire-specdecode claims SpecPair and ModelSlot<T> live there, but they are not in this crate, and hipfire-specdecode-dspark's Cargo description says scaffold while it holds about 3,100 LOC.

## Units

- [`crates/hipfire-dispatch`](#crateshipfire-dispatch)
- [`crates/hipfire-dispatch-tests`](#crateshipfire-dispatch-tests)
- [`crates/hipfire-cli`](#crateshipfire-cli)
- [`crates/hipfire-eval`](#crateshipfire-eval)
- [`crates/hipfire-model`](#crateshipfire-model)
- [`crates/hipfire-config`](#crateshipfire-config)
- [`crates/hipfire-generate`](#crateshipfire-generate)
- [`crates/hipfire-prompt`](#crateshipfire-prompt)
- [`crates/hipfire-specdecode`](#crateshipfire-specdecode)
- [`crates/hipfire-specdecode-ngram`](#crateshipfire-specdecode-ngram)
- [`crates/hipfire-specdecode-dspark`](#crateshipfire-specdecode-dspark)
- [`crates/hipfire-specdecode-dflash`](#crateshipfire-specdecode-dflash)
- [`crates/hipfire-specdecode-ddtree`](#crateshipfire-specdecode-ddtree)
- [`crates/hipfire-specdecode-mtp`](#crateshipfire-specdecode-mtp)
- [`crates/hipfire-monitor`](#crateshipfire-monitor)
- [`crates/hipfire-tui`](#crateshipfire-tui)
- [`crates/hipfire-state`](#crateshipfire-state)
- [`crates/hipfire-lock`](#crateshipfire-lock)
- [`crates/hipfire-env`](#crateshipfire-env)
- [`crates/hipfire-evidence`](#crateshipfire-evidence)
- [`crates/hipfire-coherence`](#crateshipfire-coherence)
- [`crates/hipfire-atlas`](#crateshipfire-atlas)
- [`crates/hipfire-mixer`](#crateshipfire-mixer)
- [`crates/hipfire-build-info`](#crateshipfire-build-info)
- [`crates/redline`](#cratesredline)
- [`scripts/`](#scripts)
- [`tests/`](#tests)
- [`tools/`](#tools)

## crates/hipfire-dispatch

*size: 16335 (incl. tests); confidence: high*

Unified kernel dispatch layer: one entry point per kernel family (GEMV, GEMM, attention, fused QKV, MoE, KV tier, rotation) so models never match on DType. Selection is resolved from quant format, arch capabilities and feature flags at init. Also hosts a pipeline/ (decode step pipeline and superops), tables/ (per-family selection tables), and moe_telemetry.

**Key modules**

- `crates/hipfire-dispatch/src/families/`: per-kernel-family dispatch: attention (1420 LOC), gemv, gemm, fused_qkv, moe (1057), kv_tier, rotation
- `crates/hipfire-dispatch/src/tables/`: static selection tables keyed by arch/quant/shape for each family
- `crates/hipfire-dispatch/src/pipeline/`: mod.rs (2601 LOC) decode-step pipeline, steps.rs, superop.rs fused step sequences
- `crates/hipfire-dispatch/src/model_ext/`: per-model extensions (qwen35, deepseek4)
- `crates/hipfire-dispatch/src/types.rs`: DType/quant and dispatch enums (851 LOC)
- `crates/hipfire-dispatch/src/context.rs, traits.rs, resource/`: dispatch context and resource handles
- `crates/hipfire-dispatch/src/tests.rs, coverage_tests.rs`: in-crate unit tests (~2800 LOC)

**Usage and entry points**

Library only (no binary). Consumed by arch crates (hipfire-arch-qwen35/gemma3/zaya/minimax/nemotron/...), hipfire-runtime, hipfire-serving-core, hipfire-specdecode-dspark. Functions named *_for_arch() and predicates like is_batchable_la(), should_use_mmq() per the sibling test crate's doc.

**Used by:** `hipfire-arch-deepseek4`, `hipfire-arch-gemma3`, `hipfire-arch-gemma3-vl`, `hipfire-arch-gemma4`, `hipfire-arch-lfm2moe`, `hipfire-arch-minimax`, `hipfire-arch-nemotron`, `hipfire-arch-qwen2`, `hipfire-arch-qwen35`, `hipfire-arch-zaya`, `hipfire-dispatch-tests`, `hipfire-runtime`, `hipfire-serving-core`, `hipfire-specdecode-dspark`

**Design intent**

Centralizes kernel-selection policy so arch crates express capabilities, not kernel names; the module doc states selection is resolved at init time. Split into tables (data) vs families (logic) vs pipeline (sequencing). The lib.rs carries a long clippy allow-list, suggesting the code predates a lint cleanup.

**Possible duplication**

- Dispatch-family selection rules exist both as the tables/ data and as per-family logic in families/; also in crates/hipfire-dispatch/src/families/mod.rs vs crates/hipfire-dispatch/src/tables/mod.rs (inferred: two representations of the same decisions; not verified line-by-line)
- Attention tests repeated in the crate and in the test crate; also in crates/hipfire-dispatch/src/coverage_tests.rs and crates/hipfire-dispatch-tests/src/*.rs (both test kernel selection per family/arch)

**Legacy or possibly dead**

- lib.rs gates tests.rs and coverage_tests.rs under cfg(test)

**Documentation gaps**

- no crate-level README; module-level doc in lib.rs only
- tables vs families boundary not documented

## crates/hipfire-dispatch-tests

*size: 1243; confidence: high*

Test-only crate that verifies kernel-dispatch decisions per model family x arch x quant x cache-format, with no GPU required. Exercises _for_arch() functions, is_batchable_la(), should_use_mmq(), DType predicates and ArchCaps gates.

**Key modules**

- `crates/hipfire-dispatch-tests/src/{qwen35,qwen2,llama,deepseek4}.rs`: one test module per model family
- `crates/hipfire-dispatch-tests/src/arch_caps.rs`: ArchCaps capability-gate tests (22 #[test])
- `crates/hipfire-dispatch-tests/src/dtype.rs`: DType predicate tests
- `crates/hipfire-dispatch-tests/tests/golden.rs`: integration test that expects fixtures/golden token streams and shells out to scripts/golden-capture.sh

**Usage and entry points**

cargo test only; no public API (lib.rs gates modules on cfg(test)).

**Depends on:** `hipfire-dispatch`

**Design intent**

Keep dispatch regression coverage out of the production crate while still compiling without HIP. Tests are grouped by model family to mirror dispatch's organization.

**Possible duplication**

- Family-level dispatch assertions overlap with the in-crate coverage tests; also in crates/hipfire-dispatch/src/coverage_tests.rs

**Legacy or possibly dead**

- golden.rs refers to scripts/golden-capture.sh, which I did not confirm exists in scripts/

**Documentation gaps**

- golden fixture regeneration process not documented here

## crates/hipfire-cli

*size: 15574; confidence: high*

The `hipfire` operator binary: a clap frontend that embeds the server/daemon and provides TUI launch (no-arg mode), daemon lifecycle, chat, download, quantize, eval, bench, doctor, lock, config/env docs generation, and interop/import/export tooling.

**Key modules**

- `crates/hipfire-cli/src/main.rs`: clap Command enum (about 50 subcommands) and dispatch
- `crates/hipfire-cli/src/commands/daemon.rs (949)`: start/stop/restart/status and internal `daemon` run
- `crates/hipfire-cli/src/commands/diffusion.rs (2561)`: diffusion model commands (largest command module)
- `crates/hipfire-cli/src/commands/doctor.rs (1670)`: environment and install diagnostics
- `crates/hipfire-cli/src/commands/interop.rs (804)`: import, export, repack, lora, artifact, calibrate, two-pass, npu subcommands
- `crates/hipfire-cli/src/commands/lock.rs (820)`: lock acquire/release/status/kill over hipfire-lock flock
- `crates/hipfire-cli/src/commands/gen_*.rs`: generators for config schema, docs, env docs and model-support tables

**Usage and entry points**

Binary `hipfire`. Subcommands include: start, stop, restart, status, serve, daemon, chat, download, induct, import, export, repack, lora, artifact, calibrate, two-pass, npu, jobs, list, inspect, quantize, qat, convert, eval, monitor, atlas, steer, hneurons-probe, hfq, bench, doctor, env, host-profile, collect-artifacts, optimize, model, lock, detect, gen-docs. Running with no args opens the TUI.

**Depends on:** `hipfire-config`, `hipfire-env`, `hipfire-build-info`, `hipfire-eval`, `hipfire-lock`, `hipfire-monitor`, `hipfire-tui`, `hipfire-model`, `hipfire-atlas`

**Design intent**

Thin operator surface: it owns argument parsing and process orchestration, and delegates to hipfire-server, hipfire-tui, hipfire-eval, hipfire-config, hipfire-lock, and hipfire-env. The AGENTS invariant keeps format conversion in hipfire-coexistence, but the CLI exposes import/export via interop.rs, so the CLI also hosts conversion surfaces.

**Possible duplication**

- Lock handling in the CLI duplicates logic in the lock crate; also in crates/hipfire-cli/src/commands/lock.rs vs crates/hipfire-lock/src/lib.rs (both do flock/LOCK_EX and holder-line management) (checked: the CLI uses `hipfire-lock`; only `clear_stale_holder` has a local non-blocking probe)
- Daemon process management in several places; also in crates/hipfire-cli/src/commands/daemon.rs vs crates/hipfire-tui/src/hipfire/status.rs and crates/hipfire-eval/src/executor_daemon.rs

**Legacy or possibly dead**

- Passthrough subcommands (Atlas, Steer, HneuronsProbe, Hfq) forward to other binaries via commands/tools.rs
- Convert and Qat commands live in quantize.rs; several other commands are thin wrappers

**Documentation gaps**

- docs/CLI.md and docs/help exist; not checked against the clap enum

## crates/hipfire-eval

*size: 25181; confidence: high*

Evaluation runner adapter: a stable CLI, manifest, JSONL, dataset provenance, comparison and evidence-artifact contract. Scores models through daemon-backed executors, example binaries, or explicit skips.

**Key modules**

- `crates/hipfire-eval/src/lib.rs (8441)`: framework: CLI, manifest, JSONL and driver wiring
- `crates/hipfire-eval/src/executor_daemon.rs (2661)`: daemon-backed scoring
- `crates/hipfire-eval/src/executor_examples.rs (5368)`: fallback to hipfire example binaries for specialized gates
- `crates/hipfire-eval/src/executor_tinyquant.rs, executor_diffusion.rs, executor_mock.rs`: tiny-fixture, diffusion and mock executors
- `crates/hipfire-eval/src/datasets.rs (1585), evidence.rs (966), performance.rs, quality.rs, rocprof.rs`: dataset provenance, evidence artifacts, metrics, rocprof hook

**Usage and entry points**

Binary hipfire-eval (run_from_env); invoked from hipfire-cli as `hipfire eval`. Per the AGENTS invariant it runs directly and must not be wrapped in `hipfire lock`.

**Depends on:** `hipfire-config`, `hipfire-evidence`, `hipfire-coherence`, `hipfire-generate`, `hipfire-model`

**Used by:** `hipfire-cli`

**Design intent**

Separate the evidence contract from execution backends: each executor emits rows or explicit skips. The AGENTS doc says model admission evidence belongs in hipfire-eval batteries first.

**Possible duplication**

- Daemon-spawn logic appears in several places; also in crates/hipfire-eval/src/executor_daemon.rs vs crates/hipfire-eval/src/server_client.rs and crates/hipfire-cli/src/commands/daemon.rs
- Evidence hashing and provenance helpers overlap with the evidence crate; also in crates/hipfire-eval/src/evidence.rs vs crates/hipfire-evidence/src/lib.rs

**Legacy or possibly dead**

- executor_examples.rs and executor_tinyquant.rs are large fallback paths; the lib.rs doc says some gates still skip explicitly

**Documentation gaps**

- relationship between the executors and the eval battery docs not checked

## crates/hipfire-model

*size: 8436; confidence: high*

Model artifact identity (HFQ metadata parsing, identity helpers) and model-source contracts, plus the generated model-support tables (ARCH_ROWS, QUANT_TABLE, GATE_TABLE) and tokenizer and embedding helpers.

**Key modules**

- `crates/hipfire-model/src/lib.rs (4445)`: HfqMetadata, artifact identity, arch-id constants and predicates
- `crates/hipfire-model/src/tokenizer.rs (3038)`: tokenizer support
- `crates/hipfire-model/src/model_support_generated.rs`: generated from docs/model-support.toml via `hipfire gen-model-support`
- `crates/hipfire-model/src/embedding.rs`: embedding helpers

**Usage and entry points**

Library; exports ARCH_ID_* constants, is_qwen35_dense_arch_id/is_qwen35_moe_arch_id, parse_model_worker_id, accelerator_inventory_json, HfqMetadata.

**Depends on:** `hipfire-hash (inferred from usage)`

**Used by:** `hipfire-cli`, `hipfire-eval`, `hipfire-generate`, `hipfire-state`, `hipfire-specdecode`, `hipfire-specdecode-ngram`, `hipfire-prompt-adjacent crates: hipfire-daemon, hipfire-daemon-protocol, hipfire-runtime, hipfire-server, hipfire-serving-core, hipfire-quantize, hipfire-npu, hipfire-train, hipfire-steer-harness, plus arch crates`

**Design intent**

Centralizes arch-id and artifact identity so the daemon, state and generate crates agree. The AGENTS note on arch_id centralization and the generated table imply a single source of truth in docs/model-support.toml.

**Possible duplication**

- Tokenizer code overlaps with the runtime tokenizer; also in crates/hipfire-model/src/tokenizer.rs vs crates/hipfire-runtime (not inspected in depth)
- HFQ magic b"HFQM" is redefined in several places; also in crates/hipfire-model (HfqMetadata) vs crates/hipfire-quantize/src/hessian_io.rs:42 and crates/hipfire-quantize/src/tools/dspark_convert.rs:186

**Legacy or possibly dead**

- docs/memory note on arch-id replacement suggests ArchId representation is in flux

**Documentation gaps**

- relationship to hipfire-arch-api/hipfire-archs not documented here

## crates/hipfire-config

*size: 5092; confidence: high*

Shared CLI/server configuration and local path helpers. Every setting is a schema field here; the crate resolves layers (defaults, env, CLI, model overrides), and provides a config editor snapshot used by the TUI and CLI.

**Key modules**

- `crates/hipfire-config/src/schema.rs (1403)`: typed setting declarations (name, type, domain, default); generates docs/config-schema.{json,toml,md}
- `crates/hipfire-config/src/resolve.rs (751)`: pure layered resolution, including resolve_for_model
- `crates/hipfire-config/src/editor.rs (748)`: config editor snapshot, edit operations, value cycling
- `crates/hipfire-config/src/lib.rs (2190)`: load_config_bundle(), path helpers, RENAMED_KEYS handling

**Usage and entry points**

Library. load_config_bundle(); resolve_for_model(); apply_config_edit(). Consumed by the CLI config and env commands, the daemon, and the TUI config screen.

**Used by:** `hipfire-arch-qwen35`, `hipfire-cli`, `hipfire-daemon`, `hipfire-eval`, `hipfire-model-adjacent: hipfire-runtime`, `hipfire-server`, `hipfire-serving-core`, `hipfire-steer-harness`, `hipfire-tui`

**Design intent**

Schema is the only place a setting is declared, per the AGENTS config section. Env is a resolution layer (config_layer_from_env), not a bypass. Values out of domain are warned, not rejected. Renamed keys must go in RENAMED_KEYS.

**Possible duplication**

- TUI config model may duplicate config editor logic; also in crates/hipfire-tui/src/hipfire/config.rs (651) vs crates/hipfire-config/src/editor.rs (748)
- Env reads are everywhere (about 315 files call std::env::var); also in crates/hipfire-env/src/lib.rs central table vs scattered reads, see the crates tree

**Legacy or possibly dead**

- RENAMED_KEYS is the sanctioned shim for old key names

**Documentation gaps**

- docs/config-schema.md is generated; the schema-to-TOML round-trip is not verified here

## crates/hipfire-generate

*size: 3812; verified against the code*

Typed generation request, event and batch-plan contracts (lib.rs, 2874 lines), plus the shared sampler policy, EOS filter and loop guard. `GenerateTextRequest::from_openai_chat_messages` converts OpenAI-style chat messages to prompt messages via hipfire-prompt. The crate is pure Rust: no GPU calls.

**Key modules**

- `crates/hipfire-generate/src/lib.rs`: `GenerationSamplingPolicy`, `GenerateTextRequest` (with `with_*` builders), `GenerationEvent` (`TokenEvent`, `ToolCallsEvent`, `DoneEvent`, `ErrorEvent`), OpenAI chat-completion JSON builders, `GenerateBatchPrefill*`/`GenerateBatchDecode*` envelopes with `validate_generate_batch_*`, prefix-hash preflight, and the qwen35 prefill/decode batch result and checkpoint types
- `crates/hipfire-generate/src/sampler.rs`: `SamplerConfig` (policy values) and `collect_unclosed_attractor_blocks` (token-history guard); the GPU/CPU sampling execution is not here
- `crates/hipfire-generate/src/eos_filter.rs`: `EosFilter`/`EosFilterConfig`; consumes decoded bytes and returns `FilterAction::{Emit, Hold, Stop}` (hold-back, `<think>` strip, end-of-turn suppression)
- `crates/hipfire-generate/src/loop_guard.rs`: `LoopGuard` (`new`, `off`, `check`); counts 8-gram (`NGRAM_K`) repeats over a rolling token window and returns a stop reason

**Usage and entry points**

Library only. `hipfire-cli` uses `GenerateTextRequest`/`GenerationSamplingPolicy` in `commands/chat.rs` and `commands/bench.rs`; the daemon and daemon-protocol crates share the same request/event vocabulary.

**Depends on:** `hipfire-model`, `hipfire-prompt`, `hipfire-state` (plus serde, serde_json, twox-hash)

**Used by:** `hipfire-cli`, `hipfire-daemon`, `hipfire-daemon-adapter`, `hipfire-daemon-protocol`, `hipfire-eval`, `hipfire-runtime`, `hipfire-server`, `hipfire-serving-core`, `hipfire-steer-harness`

**Design intent**

Gives daemon, server and eval one request/event vocabulary. Per-arch behavior comes from `loop_guard_overrides` and `eos_filter_overrides` on the arch trait in `crates/hipfire-runtime/src/arch.rs` (`LoopGuardOverrides`, `EosFilterOverrides`); the guard and filter here only take the resolved values.

**Possible duplication**

- Loop-guard predicate in two places: `crates/hipfire-generate/src/loop_guard.rs` vs `LoopGuardMirror` in `crates/hipfire-detect/src/ngram.rs`. The mirror is an observational detector (warns, never fails) for the coherence bank; it takes its constants from hipfire-detect's own `loop_guard_constants`, so the two can drift. (checked)
- `crates/hipfire-generate/src/sampler.rs` (161 lines) vs `crates/hipfire-runtime/src/sampler.rs` (1267 lines). Not duplicates: the generate module holds policy values and history guards; the runtime one runs the GPU-dispatched sampling kernels, and its header says so. (checked)

**Documentation gaps**

- the Cargo description mentions only request, event and batch-plan contracts; the sampler, EOS filter and loop guard are not mentioned

## crates/hipfire-prompt

*size: 2972; confidence: high*

ChatML prompt framing: single source of truth for assembling the token sequence fed to the model (system/user/assistant turns, optional think tag). Replaces three near-copies that lived in the daemon for AR, PFlash and DFlash paths.

**Key modules**

- `crates/hipfire-prompt/src/lib.rs`: framing functions and OpenAI-chat-to-prompt conversion (openai_chat_messages_to_prompt_messages, openai_chat_last_user_prompt)
- `crates/hipfire-prompt/tests/`: framing tests

**Usage and entry points**

Library. Used by hipfire-generate, hipfire-daemon, hipfire-server, hipfire-runtime, hipfire-model.

**Used by:** `hipfire-daemon`, `hipfire-daemon-protocol`, `hipfire-generate`, `hipfire-model`, `hipfire-runtime`, `hipfire-server`, `hipfire-serving-core`

**Design intent**

Single byte-exact ChatML layout shared by all decode paths, so whitespace conventions cannot drift between AR, PFlash and DFlash.

**Possible duplication**

- ChatML literal <|im_start|> framing is still duplicated in many places; also in crates/hipfire-runtime/src/tool_call.rs, crates/hipfire-arch-qwen35/src/pflash.rs, crates/hipfire-arch-qwen35/src/speculative.rs, crates/hipfire-detect/src/special_leak.rs, crates/hipfire-atlas/src/schema.rs, and many examples in crates/hipfire-runtime/examples/

**Legacy or possibly dead**

- module doc says the three daemon copies were replaced, but the literal still appears in the files above (inferred stale or intentional)

## crates/hipfire-specdecode

*size: 837; confidence: high*

Arch-agnostic speculative-decode core: the SpecDecodeTarget trait plus shared policy, math, metrics and stats used by the strategy crates.

**Key modules**

- `crates/hipfire-specdecode/src/target.rs`: SpecDecodeTarget trait (model boundary)
- `crates/hipfire-specdecode/src/policy.rs (275)`: KvMode and policy types
- `crates/hipfire-specdecode/src/math.rs, metrics.rs, stats.rs`: sampling math, acceptance metrics, stats

**Usage and entry points**

Library. Re-exports target, policy, math, metrics, stats.

**Used by:** `hipfire-arch-gemma3`, `hipfire-arch-llama`, `hipfire-arch-qwen35`, `hipfire-serving-core`, `hipfire-specdecode-ddtree`, `hipfire-specdecode-dflash`, `hipfire-specdecode-dspark`, `hipfire-specdecode-mtp`

**Design intent**

Shared speculative-decode seam kept free of arch and GPU types. The lib.rs doc also promises SpecPair, SpecStepResult, ModelSlotConfig, HiddenStateRingBuffer and ModelSlot<T>, but those names are not in this crate's sources (SpecPair found only in crates/hipfire-arch-qwen35/src/speculative.rs:1083), so the doc claims more than the code.

**Possible duplication**

- Two verifier-boundary traits; also in crates/hipfire-specdecode/src/target.rs (SpecDecodeTarget) vs crates/hipfire-specdecode-dspark/src/spec.rs:155 (SpecTarget)
- KvMode-like and SpecPair types live in arch-qwen35 instead of the shared crate; also in crates/hipfire-arch-qwen35/src/speculative.rs:1083

**Legacy or possibly dead**

- doc vs code mismatch noted above

**Documentation gaps**

- the lib.rs doc describes items that do not exist in this crate

## crates/hipfire-specdecode-ngram

*size: 2553; verified against the code*

Drafter-free n-gram speculative decode: builds a draft spine from token statistics with no model, no sidecar weights and no GPU. Tiers, probed most specific first: `Tier::Hot` (session RAM), `User`, `Topic`, `Base`; the three non-hot tiers are mmap-backed fixed-size cold block stores. Intended wiring: try n-gram first and fall back to the drafter on a miss.

**Key modules**

- `crates/hipfire-specdecode-ngram/src/lib.rs (1709)`: `NgramSpec` (`new`, `observe`, `draft`, `record_acceptance`, `attach_user`/`attach_topic`/`attach_base`, `merge`), `NgramConfig`, `NgramStats`, `SessionScope`/`ScopeLayout`, `fingerprint`
- `crates/hipfire-specdecode-ngram/src/hot.rs (218)`: hot RAM tier
- `crates/hipfire-specdecode-ngram/src/cold.rs (626)`: `ColdStore`, memory-mapped (memmap2) read-write or read-only; shared tables open read-only
- `crates/hipfire-specdecode-ngram/examples/replay_real.rs`: replay example (needs the dev-dependencies hipfire-model and hipfire-runtime for a tokenizer)

**Usage and entry points**

Library: `NgramSpec::draft` returns a spine (`Option<&[u32]>`) or `None` to fall through. The real consumer is `hipfire-serving-core` (`qwen35_batch_spec.rs`, `model.rs`, `generate.rs`), gated by `batch_ngram_spec_enabled()` and the `ngram_spec_*` config family (`ngram_store_root` etc. in `crates/hipfire-config/src/schema.rs`). `hipfire-arch-qwen35` uses it only in the `ngram_replay_sweep` example (dev-dependency, to gate on `acceptance_lower_bound`).

**Depends on:** `memmap2` only (hipfire-model and hipfire-runtime are dev-dependencies for the example)

**Used by:** `hipfire-serving-core` (dependency); `hipfire-arch-qwen35` (dev-dependency only)

**Design intent**

No GPU and no sidecar weights; deliberately not generic over `SpecDecodeTarget` (the one strategy crate that is not). Scope is keyed on the tokenizer, not the model. Shared writable tables would be a continuation oracle that leaks text, so shared tiers are read-only. Defaults (orders 2..8, `max_spine = 16`, chain floor 8) come from a replay sweep recorded in the crate docs.

**Possible duplication**

- Prompt-lookup-decoding matcher: `crates/hipfire-arch-qwen35/src/speculative.rs` has its own `PldMatcher` (`ngram_lens` {5,4,3}, `max_extract`, `min_extract`) feeding the `pld_spine` argument of `spec_step_dflash`. It is a single-session suffix matcher over one history; this crate is the tiered, persistent, statistics-based replacement. They do overlap in purpose. `hipfire-specdecode` only mentions n-gram/PLD matchers in its lib.rs doc and contains none. (checked)

**Documentation gaps**

- cold-store sizing and eviction are covered in `cold.rs` but not summarised at crate level

## crates/hipfire-specdecode-dspark

*size: 3108; verified against the code*

DSpark speculative-decode strategy: the transparent spec seam (`SpecTarget`, `Speculator`, `MtpDrafter`, `MtpSpeculator`) and the arch-agnostic DSpark drafter core (`DsparkDrafter`, `DsparkBody`, `BlockController`). Moved here from hipfire-runtime. The Cargo description still calls it a scaffold, but it contains real code (about 3100 LOC).

**Key modules**

- `crates/hipfire-specdecode-dspark/src/spec.rs (1083)`: `SpecTarget` trait (verifier GPU state, borrowed per window), `Speculator`, `MtpDrafter`, `MtpSpeculator<A>`, `accept_greedy_prefix`
- `crates/hipfire-specdecode-dspark/src/dspark_core.rs (1458)`: `DsparkConfig`, `DsparkWeights`, `DsparkBody` trait, `DsparkDrafter` (implements `MtpDrafter`), `build_dspark_speculator`
- `crates/hipfire-specdecode-dspark/src/dspark_block_controller.rs (537)`: `BlockController`, a cost-model draft-block controller; per its doc it is also driven by serving-core's DFlash decode loop

**Usage and entry points**

Library. An arch crate implements `SpecTarget` and a `DsparkBody` to get DSpark: `hipfire-arch-llama` has both (`spec_impl.rs`, `dspark_body.rs` with `Qwen3DsparkBody`); `hipfire-arch-gemma3` implements `SpecTarget` (`spec_impl.rs`). `hipfire-serving-core` drives it. A config key for the controller exists in `crates/hipfire-config/src/schema.rs`.

**Depends on:** `hipfire-specdecode`, `hipfire-dispatch`, `hipfire-runtime`, `hip-bridge`, `hipfire-rdna`

**Used by:** `hipfire-arch-gemma3`, `hipfire-arch-llama`, `hipfire-serving-core`

**Design intent**

Arch implements only the verifier and body traits, so drafter logic stays generic. The lib.rs doc states `spec::SpecTarget` is intentionally separate from `hipfire_specdecode`'s `SpecDecodeTarget`.

**Possible duplication**

- Two verifier traits: `crates/hipfire-specdecode-dspark/src/spec.rs:155` (`SpecTarget`, takes `&mut Gpu` and downcasts to a concrete slot) vs `crates/hipfire-specdecode/src/target.rs:31` (`SpecDecodeTarget`, a narrow arch-agnostic view with vocab, layers, KV geometry, lm_head). Different shapes and documented as intentionally separate, but the two seams do not share a boundary. (checked)

**Legacy or possibly dead**

- The Cargo description says scaffold but the code is substantial: stale description. The crate also depends on `hipfire-runtime`, which contradicts the lib.rs claim of avoiding the whole runtime.

**Documentation gaps**

- no crate-level doc linking to the NPU drafter scripts `tools/npu/dspark_ref.py` and `tools/npu/dspark_heads_npu.py`

## crates/hipfire-specdecode-dflash

*size: 11; confidence: high*

dflash (draft-flash) strategy: intended to host the draft-flash verify graph extracted from hipfire-arch-qwen35::speculative. Only a P0 scaffold in this tree.

**Key modules**

- `crates/hipfire-specdecode-dflash/src/lib.rs`: 11-line doc-only stub: says strategy code lands in P3

**Usage and entry points**

None in this crate. DFlash is in practice implemented in hipfire-arch-qwen35/src/speculative.rs (about 6000+ LOC by grep).

**Depends on:** `hipfire-specdecode`

**Design intent**

Extraction staging: the strategy is meant to be generic over SpecDecodeTarget once moved out of arch-qwen35.

**Possible duplication**

- DFlash verify logic lives in arch-qwen35 instead of this crate; also in crates/hipfire-arch-qwen35/src/speculative.rs

**Legacy or possibly dead**

- Dead scaffold: no dependents, the doc says P0. Its dependency on hipfire-specdecode is not used

**Documentation gaps**

- docs/specdecode-extraction-plan.md is the intended tracker; not read

## crates/hipfire-specdecode-ddtree

*size: 11; confidence: high*

ddtree (draft-decode-tree) strategy: tree-path draft/verify, intended to be extracted from hipfire-arch-qwen35::speculative. P0 scaffold only.

**Key modules**

- `crates/hipfire-specdecode-ddtree/src/lib.rs`: 11-line doc-only stub

**Usage and entry points**

None.

**Depends on:** `hipfire-specdecode`

**Design intent**

Same extraction plan as dflash: generic over SpecDecodeTarget.

**Possible duplication**

- DDTree logic lives in arch-qwen35 instead; also in crates/hipfire-arch-qwen35/src/speculative.rs

**Legacy or possibly dead**

- Dead scaffold, no dependents

## crates/hipfire-specdecode-mtp

*size: 10; confidence: high*

MTP (multi-token prediction) strategy: intended to be extracted from hipfire-arch-qwen35::{mtp_spec,mtp_head}. P0 scaffold only.

**Key modules**

- `crates/hipfire-specdecode-mtp/src/lib.rs`: 10-line doc-only stub

**Usage and entry points**

None.

**Depends on:** `hipfire-specdecode`

**Design intent**

Extraction staging, as for dflash and ddtree.

**Possible duplication**

- MTP spec code lives in arch-qwen35 (mtp_spec.rs, mtp_head.rs) and duplicates argmax/sample helpers; also in crates/hipfire-arch-qwen35/src/mtp_spec.rs:245 (sample_from_logits) vs crates/hipfire-arch-qwen35/src/mtp_compose.rs:633 (argmax_u32)

**Legacy or possibly dead**

- Dead scaffold, no dependents

## crates/hipfire-monitor

*size: 3085; confidence: high*

Standalone terminal system monitor (ratatui-style rendering and polling state) backed by hipfire-sysinfo, which reads /proc and sysfs without initializing HIP. Embeddable inside hipfire-tui.

**Key modules**

- `crates/hipfire-monitor/src/lib.rs (3082)`: the whole crate: run_standalone, rendering, polling, state
- `crates/hipfire-monitor/src/main.rs`: 3-line binary wrapper

**Usage and entry points**

Binary hipfire-monitor; library run_standalone(). Also exposed as `hipfire monitor` from hipfire-cli.

**Depends on:** `hipfire-sysinfo`

**Used by:** `hipfire-cli`

**Design intent**

Owns only rendering and polling state; telemetry is delegated to hipfire-sysinfo, so it runs with no GPU init.

**Possible duplication**

- Telemetry and sysinfo collection overlap with hipfire-sysinfo; also in crates/hipfire-monitor/src/lib.rs vs crates/hipfire-sysinfo (imported as a dependency)

**Documentation gaps**

- sysinfo crate boundary not read

## crates/hipfire-tui

*size: 4082; confidence: high*

Operator TUI (ratatui and crossterm) launched by bare `hipfire`. Screens for status, config, model registry, jobs and chat, plus a training screen. Talks to the daemon and server via the hipfire/ adapter module.

**Key modules**

- `crates/hipfire-tui/src/app.rs (563)`: app state and input handling
- `crates/hipfire-tui/src/ui.rs (1457)`: rendering
- `crates/hipfire-tui/src/hipfire/`: adapter: config.rs (651), registry.rs (483), status.rs (394), chat.rs, jobs.rs, training.rs

**Usage and entry points**

pub fn run() in lib.rs; launched by `hipfire` with no args. README.md exists in crate.

**Depends on:** `hipfire-config`, `hipfire-lock`, `hipfire-monitor`

**Used by:** `hipfire-cli`

**Design intent**

TUI is a view over the same config, daemon status and job state; the hipfire/ module wraps those so UI code does not touch the daemon directly.

**Possible duplication**

- Config model and daemon status parsing duplicate parts of the config and daemon crates; also in crates/hipfire-tui/src/hipfire/config.rs vs crates/hipfire-config/src/editor.rs; crates/hipfire-tui/src/hipfire/status.rs vs crates/hipfire-cli/src/commands/daemon.rs

**Documentation gaps**

- README.md in the crate not read

## crates/hipfire-state

*size: 2622; verified against the code*

Sequence-state handles, descriptors and reservation helpers: `SequenceStateHandle`, `SessionStateReservation`, `SequenceStatePageDescriptor`, allocator and LRU-eviction policy, worker memory/health JSON, and canonical state-kind labels per family (qwen35 KV/DeltaNet, LFM2, MiniMax, Nemotron-H). Accounting and wire contracts only; no GPU buffers.

**Key modules**

- `crates/hipfire-state/src/lib.rs (2622)`: single file with handles, request types (`SequenceStateCheckpointRequest`, `...ForkRequest`, `...ReservationRequest`, `...ReleaseRequest`), `sequence_state_reservation_plan`, `SequenceStateAllocatorPolicy`, `select_lru_sequence_state_eviction_candidates`, `ModelWorkerRuntimeView` and `runtime_workers_health_json`, checkpoint validators

**Usage and entry points**

Library. State-kind helpers: `canonical_generate_state_kind_hash_label`, `qwen35_kv_deltanet_state_kind_labels`, `lfm2_state_kind_labels`, `minimax_state_kind_labels`, `nemotron_h_state_kind_labels`.

**Depends on:** `hipfire-model`

**Used by:** `hipfire-arch-qwen4exp`, `hipfire-daemon`, `hipfire-generate`, `hipfire-runtime`, `hipfire-scheduler`, `hipfire-server`, `hipfire-serving-core`

**Design intent**

Describes sequence state (KV and recurrent) in one shared shape so the scheduler and daemon can reserve, hash, evict and report it. Per-family labels are data, not logic.

**Possible duplication**

- hipfire-state vs `crates/hipfire-mixer/src/lib.rs`: not the same thing. State holds runtime accounting (handles, page descriptors, reservations, eviction); mixer holds a per-layer `MixerKind`/`MixerProfile` taxonomy with no buffer layouts. They are complementary, though neither refers to the other and the mixer never depends on state. (checked)

**Documentation gaps**

- the crate has no top-level doc comment explaining how it relates to hipfire-mixer

## crates/hipfire-lock

*size: 326; confidence: high*

Single flock(2) file-lock primitive that backs all hipfire mutexes: the daemon singleton lock and the GPU lock. Lockfile contents are only a holder line; the kernel releases the lock when the fd closes.

**Key modules**

- `crates/hipfire-lock/src/lib.rs (326)`: FlockGuard and shared path helpers

**Usage and entry points**

Library: FlockGuard; shell callers use `hipfire lock {acquire,release,status}`. Used by hipfire-cli, hipfire-daemon, hipfire-daemon-adapter, hipfire-server, hipfire-tui and hipfire-coexistence.

**Used by:** `hipfire-cli`, `hipfire-coexistence`, `hipfire-daemon-adapter`, `hipfire-daemon`, `hipfire-server`, `hipfire-tui`

**Design intent**

AGENTS invariant: one lock primitive, no sentinel files or pidfiles. The lib doc says the lockfile is never unlinked.

**Possible duplication**

- Lock acquire/release logic duplicated in the CLI; also in crates/hipfire-cli/src/commands/lock.rs (lines around 520-545 do their own flock LOCK_EX|LOCK_NB probe) vs crates/hipfire-lock/src/lib.rs (checked: the CLI uses `hipfire-lock`; only `clear_stale_holder` has a local non-blocking probe)
- flock is also called directly in other crates; also in crates/hipfire-quantize/src/cli.rs and crates/hipfire-coexistence/src/calibrate.rs, both outside this group

## crates/hipfire-env

*size: 767; confidence: high*

Single declaration point for every hipfire environment variable. A macro (env_vars!) expands each entry into a named constant (used at the read site) and an entry in ALL (walked by `hipfire help env`), so the two cannot disagree.

**Key modules**

- `crates/hipfire-env/src/lib.rs`: env_vars! macro and the ALL table

**Usage and entry points**

Library; the constants are read at use sites across the workspace. `hipfire env` and `hipfire help env` in hipfire-cli, and scripts/gen docs for docs/env-vars.md.

**Used by:** `hipfire-arch-qwen35`, `hipfire-cli`, `hipfire-daemon-adapter`, `hipfire-model`, `hipfire-quantize`, `hipfire-runtime`, `hipfire-server`

**Design intent**

AGENTS config section: env is a resolution layer, not a bypass. This crate is the registry for the debug-only HIPFIRE_* vars.

**Possible duplication**

- About 315 files read std::env::var directly, outside the registry; also in any crate; e.g. crates/hipfire-config/src/lib.rs (config_layer_from_env) vs scattered direct reads

**Legacy or possibly dead**

- Direct env reads that bypass the registry contradict its purpose

## crates/hipfire-evidence

*size: 3134; confidence: high*

Evidence provenance and hashing helpers for eval and gate tooling: standard evidence artifact specs, provenance records, and stable hashes (hipfire-hash).

**Key modules**

- `crates/hipfire-evidence/src/lib.rs (3134)`: STANDARD_EVIDENCE_ARTIFACT_SPECS, provenance and hashing helpers

**Usage and entry points**

Library used by hipfire-eval and hipfire-serving-core; also hipfire-runtime, hipfire-daemon and hipfire-sysinfo.

**Depends on:** `hipfire-hash`, `hipfire-model`

**Used by:** `hipfire-daemon`, `hipfire-eval`, `hipfire-runtime`, `hipfire-serving-core`, `hipfire-sysinfo`

**Design intent**

Shared provenance contract so eval and runtime evidence records use the same spec list and hash.

**Possible duplication**

- Evidence hashing overlaps with eval-side helpers; also in crates/hipfire-evidence/src/lib.rs vs crates/hipfire-eval/src/evidence.rs
- Hash helpers in several crates; also in crates/hipfire-evidence (stable_hash_bytes) vs crates/hipfire-hash/src/lib.rs (stable_hash_file_fallback) vs crates/hipfire-runtime/src/calibration/contracts.rs:212 (stable_hash)

## crates/hipfire-coherence

*size: 710; confidence: high*

Coherence detector orchestration: wires the hipfire-detect DetectorBank (attractor, ngram, think, toolcall, special-leak, EOS, timing, whitespace checks) into a coherence report with a serialized verdict and prompt MD5.

**Key modules**

- `crates/hipfire-coherence/src/lib.rs`: detector policy and report serialization

**Usage and entry points**

Library used by hipfire-eval and hipfire-runtime; gate scripts under tests/ (coherence-gate*.sh) call the eval side.

**Depends on:** `hipfire-detect`

**Used by:** `hipfire-eval`, `hipfire-runtime`

**Design intent**

Policy and reporting only; the detectors live in hipfire-detect (not in this group).

**Possible duplication**

- Detector logic is in hipfire-detect; this crate is a thin orchestration layer; also in crates/hipfire-detect/src/report.rs:173 (prompt_md5) vs crates/hipfire-runtime/examples/pflash_niah_bench.rs:65 (md5_hex)

**Documentation gaps**

- hipfire-detect is outside this group

## crates/hipfire-atlas

*size: 1202; verified against the code*

Kernel Atlas: typed measurement schema (`AtlasRow`, `ATLAS_SCHEMA`) plus JSONL read/write, legacy stdout parsers, ASCII fit rendering, suggestions, task bundles and an eval runner for the bench corpus. The lib doc describes three layers: collection (bench binaries emit rows via `--emit-atlas`), analysis, advisor (future). The CLI is labelled transitional in its own doc.

**Key modules**

- `crates/hipfire-atlas/src/schema.rs (158)`: `AtlasRow`, `load_row`, `load_rows`, `truncate_jsonl`
- `crates/hipfire-atlas/src/cli.rs (279)`: the `hipfire-atlas` command line as a module
- `crates/hipfire-atlas/src/parse.rs (282)`: legacy stdout parsers (`bench_rows_from_output`, `dflash_row_from_output`)
- `crates/hipfire-atlas/src/suggest.rs, profile_report.rs, render.rs, task.rs, eval.rs`: suggestions, rocprof report types (`AtlasProfileReport`, `AtlasRocprofKernel`), fit view, `TaskBundle`, task eval
- `crates/hipfire-atlas/src/bin/hipfire-atlas.rs`: 8-line binary calling `hipfire_atlas::cli::main`

**Usage and entry points**

Binary `hipfire-atlas` with subcommands `read`, `count`, `head`, `parse-bench`, `parse-dflash`, `render-fit`, `suggest`, `task`, `task-pytorch`, `eval`. `hipfire atlas ...` is a passthrough in hipfire-cli that calls `hipfire_atlas::cli::main_with_args` in-process (`crates/hipfire-cli/src/commands/tools.rs`). `AtlasRow` is emitted by `crates/hipfire-runtime/examples/bench_qwen35_speed.rs`.

**Depends on:** serde, serde_json, regex (no hipfire crates)

**Used by:** `hipfire-cli`; `hipfire-runtime` (dev-dependency, for the bench example only)

**Design intent**

Collection in Rust (no stdout scraping); the CLI and lib docs say the project direction is Python-first for the Atlas analyzer, so the Rust CLI is a compatibility bridge and should not grow.

**Possible duplication**

- Analysis in Python and Rust: `scripts/adhoc/kernel_atlas.py` (3536 lines, pandas-style ranking) vs `crates/hipfire-atlas/src/suggest.rs` (96 lines) and `render.rs`. Overlapping purpose, very different depth. (checked)

**Legacy or possibly dead**

- The lib and CLI docs point at `scripts/kernel_atlas.py` "on the HIPa branch", but the file in this tree is `scripts/adhoc/kernel_atlas.py`: stale path.
- `parse.rs` is a documented migration bridge for captures from binaries not yet wired with `--emit-atlas`.

**Documentation gaps**

- `docs/methodology/kernel-atlas-architecture.md`, referenced by the lib doc, does not exist in this tree

## crates/hipfire-mixer

*size: 249; verified against the code*

Per-layer token-mixer taxonomy for the family seam (P2 of `docs/plans/2026-06-23-seam-finish-and-mamba2.md`): `MixerKind` (with `uses_kv`, `is_recurrent`, `uses_short_conv`, `tag`) and `MixerProfile` (`new`, `uniform`, `needs_kv_cache`, `has_recurrent_state`, `is_hybrid`, `kv_layer_mask`, `kv_layer_indices`). It is a taxonomy keystone only; per-layer state buffers and layouts are deliberately not defined here yet.

**Key modules**

- `crates/hipfire-mixer/src/lib.rs (249)`: `MixerKind`, `MixerProfile`

**Usage and entry points**

Library (serde only). Serving code asks `profile.needs_kv_cache()` instead of branching on `arch_id`; a pure-SSM model reports false.

**Depends on:** serde only

**Used by:** `hipfire-arch-nemotron`, `hipfire-arch-zaya`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Replaces the monolithic KV-cache-shaped state with a per-layer mixer list, per the seam plan. Buffers migrate in later phases (P3-P5, P7) onto existing `KvCache`/`DeltaNetState` allocations.

**Possible duplication**

- Overlap with hipfire-state: none in code. Mixer classifies layers; state accounts for pages and reservations. (checked)
- Old KV and DeltaNet state still live in `crates/hipfire-runtime/src/kv` (`KvCache`) and `hipfire-arch-qwen35` (`DeltaNetState`), as the lib doc says. (checked)

**Legacy or possibly dead**

- Transitional by design: the old `KvCache`/`DeltaNetState` shapes remain until the per-arch migration phases land.

**Documentation gaps**

- none beyond the missing link to hipfire-state

## crates/hipfire-build-info

*size: 55; confidence: high*

Build-time Git-derived version string (VERSION) embedded by build.rs via vergen-gitcl, matching the master-version CI workflow, with a fallback to CARGO_PKG_VERSION.

**Key modules**

- `crates/hipfire-build-info/src/lib.rs`: VERSION constant
- `crates/hipfire-build-info/build.rs`: vergen-gitcl hook

**Usage and entry points**

Library; the --version flag of hipfire binaries.

**Used by:** `hipfire-cli`, `hipfire-daemon-adapter`, `hipfire-daemon`, `hipfire-server`

**Design intent**

One version identity for all binaries.

## crates/redline

*size: 2584; verified against the code*

Direct-KMD GPU compute engine for AMD RDNA GPUs: bypasses the HIP runtime by dlopen-ing `libdrm_amdgpu.so` (DRM ioctls, PM4 packets) and driving user-mode AQL queues through `/dev/kfd`, with HSACO loading. Research and proof-of-concept status.

**Key modules**

- `crates/redline/src/kfd.rs (638), dispatch.rs (617), drm.rs (323), device.rs (288)`: KFD/AQL queue, dispatch, libdrm FFI and device layers
- `crates/redline/src/pm4.rs (162), queue.rs (200), hsaco.rs (283)`: PM4 packets, queues, code-object loading
- `crates/redline/examples/`: 16 standalone binaries: `poc_*`, `test_aql_dispatch`, `test_chain_dispatch`, `test_dispatch_api`, `bench_dispatch`, `chain_debug`
- `crates/redline/*.md`: BARRIER_RESEARCH.md, PHASE1_STATUS.md, PHASE2_RESULT.md, PHASE3_NONGEMV.md, RESEARCH_AQL.md

**Usage and entry points**

Library (`device`, `dispatch`, `drm`, `hsaco`, `kfd`, `pm4`, `queue`; `RedlineError`) with no binary. Dependencies are libc and libloading only. The examples run standalone on hardware.

**Design intent**

Alternate HIP-free dispatch path to measure whether bypassing HIP's per-launch overhead helps. PHASE2_RESULT.md records the experiment and recommends pivoting Phase 3 to hipGraph capture/replay; docs/architectural-review-2026-07-03.md says its docs recommend abandonment and asks for an explicit archive-or-delete decision.

**Possible duplication**

- Dispatch and queue logic vs `crates/hip-bridge` (dlopen of the HIP/HSA runtime) and `crates/hsa-bridge` (the HSA wrapper built in Phase 2). They are alternate launch paths for the same job. `crates/hipfire-rocm` is not a dispatch path (backend contracts and evidence adapters). (checked)

**Legacy or possibly dead**

- No workspace crate depends on redline (it is only a workspace member); `hipfire-rdna` merely mentions it in a comment and doc. Phase docs mark it as research; the lib.rs architecture diagram lists `memory.rs` and `sync.rs`, which do not exist, so that diagram is stale.

**Documentation gaps**

- lib.rs diagram and the "What we replace" table name modules that were never created (`Memory`, `Sync`)

## scripts/

*size: n/a (111 top-level entries); verified against the code*

Reusable shell and Python workflows: benches, quant and calibration runners, LDS GEMM probes, MI300X helpers, oracles and reference captures (flux2, qwen, paroquant), RoughQuant sweeps, install and update helpers. Deliberately outside the formal test gate directory; `scripts/README.md` says pass/fail entrypoints belong in `tests/`.

**Key modules**

- `scripts/AGENTS.md` and `scripts/README.md`: rules (GPU scripts must take the gpu lock unless they drive a daemon path; Python only for experiments/oracles)
- `scripts/lib/kld_daemon.sh`: shared KLD daemon helper
- `scripts/governance/apply_spdx_headers.py`: SPDX header maintenance
- `scripts/adhoc/` (97 entries): one-off probes, captures, sweeps, and `kernel_atlas.py`; `scripts/experiments/`, `scripts/dflash2/`, `scripts/krea2-parity/`: further subdirectories
- `scripts/hipfire-memguard.sh, install-hooks.sh, install.ps1, force-update.ps1, compile-kernels.sh/.ps1, write-kernel-hashes.sh, serve-restart.sh`: install, update and kernel build helpers
- `scripts/pkill-safe.sh`, `scripts/probe_commits.sh`: referenced from the root AGENTS.md
- `scripts/flux2_*.py/.sh, lds_*.sh/.hip, awq_*.sh, roughquant_*, hneurons_*, mi300x_*.sh`: experiment and bench families by theme
- `scripts/depreciated/`: one deprecated Python script (`collect_hessian.py`)

**Usage and entry points**

Run directly; referenced from the root AGENTS.md and skills (`scripts/pkill-safe.sh`, `scripts/probe_commits.sh`, `scripts/compile-kernels.sh`).

**Design intent**

Experiments and benches live here so tests/ holds only enforcement wrappers.

**Possible duplication**

- Many `lds_*` runners and summary/compare scripts around the same LDS GEMM probe (`lds_gemm_780m_test_jig.sh`, `lds_direct_ab_780m_test_jig.sh`, `lds_gemm_standalone_matrix.sh`). Each targets a different probe (`.hip` files), so they are parallel rather than identical. (checked)
- Several `awq_*` sweep wrappers (`awq_alpha_sweep.sh`, `awq_f1_vs_f2.sh`, `awq_f2_alpha_sweep_wait.sh`) are one-off variants of the same sweep. (checked)
- Several `flux2_*` oracle and sensitivity scripts for different pipeline stages (dit, vae, text, perstep); different targets, not copies. (checked)

**Legacy or possibly dead**

- `scripts/depreciated/collect_hessian.py` (sic); its test `test_collect_hessian.py` lives in `tests/depreciated/`
- `scripts/hf_reference.py` hard-codes a user-specific model path and is a one-off

**Documentation gaps**

- no per-script index; `scripts/README.md` gives the policy only

## tests/

*size: n/a (56 entries); confidence: high*

Enforcement wrappers and CI or smoke gates (56 entries): no-GPU CI, tiny-* fixture gates, coherence gates, speed and serving gates, plus test_*.py unit tests of Python tools.

**Key modules**

- `tests/no-gpu-ci.sh`: no-GPU CI wrapper, required before handing off workflow changes per AGENTS
- `tests/tiny-*-gate.sh, tiny-*-baselines.txt`: fixture gates with baseline files
- `tests/coherence-gate*.sh, opus-compact-gate.sh, speed-gate.sh, pflash-gate.sh, pp-gate.sh`: quality and perf gates
- `tests/smoke/, tests/harness/, tests/harness.sh`: smoke and harness scripts
- `tests/test_*.py`: unit tests of Python tooling (astrea, kernel_atlas, induct_model, precommit policy)
- `tests/orphaned/`: about 25 smoke and stress scripts not wired into gates
- `tests/depreciated/`: one deprecated Python test

**Usage and entry points**

Run directly; tests/tiny-affected-gate.sh is the automatic GPU front tier per AGENTS.

**Design intent**

Tests stay thin: they wrap binaries and compare against baselines, and do not self-lock (the tiny-* gates self-lock per memory notes).

**Possible duplication**

- Overlapping smoke-server variants; also in tests/orphaned/smoke-server-prefill-batch.sh vs tests/orphaned/smoke-server-prefix-boundary-reuse.sh vs tests/smoke/smoke-generate-batch-prefill.sh
- Two coherence gate families; also in tests/coherence-gate.sh vs tests/coherence-gate-dflash.sh vs tests/coherence-gate-deepseek4-mtp.sh

**Legacy or possibly dead**

- tests/orphaned/ (about 25 scripts, not wired to gates)
- tests/depreciated/test_collect_hessian.py
- tests/orphaned/test-kernelsQA.sh sits next to test-kernels.sh (near-duplicate names)

**Documentation gaps**

- tests/README.md and tests/AGENTS.md should be read before editing

## tools/

*size: n/a (4 top-level entries, 73 under tools/npu); verified against the code*

Standalone Python and NPU tooling. Top level: `oq_compact_group_sweep.py` (a numpy port of the OqPlusCompact quantizer for group-size sweeps), `qwen35_layer0_oracle.py` and `qwen35_full_forward_oracle.py` (independent numpy Qwen3.5 forwards), and `tools/npu/` for XDNA NPU kernels.

**Key modules**

- `tools/npu/build_*.py`: MLIR-AIE build scripts per NPU kernel (qwen35, qwen3, dflash; there is no build script for dspark)
- `tools/npu/*.cc`: bf16 AIE kernels (rmsnorm, rope, softmax, attention, silu_mul, etc.)
- `tools/npu/dflash_ref.py, dspark_ref.py, dflash_int8_sim.py, dspark_heads_npu.py`: reference, simulation and NPU-head scripts
- `tools/npu/test_*.py`: NPU kernel tests
- `tools/npu/aiecost/`: a Python package (`python -m`) for the AIE2/AIE2P latency cost model (docs/npu/aie2-cost-model-plan.md)
- `tools/npu/triton_xdna/`: Triton-XDNA experiments
- `tools/npu/npuenv.sh`: environment setup for the NPU toolchain

**Usage and entry points**

Run as Python or shell tools; the npu-kernel-build skill (`.claude/skills/npu-kernel-build/SKILL.md`) drives the NPU builds. `hipfire-arch-qwen35/build.rs`, `hipfire-xdna` examples and `hipfire-runtime/examples/dflash_ref_dump.rs` refer to these paths.

**Design intent**

Holds the Python-allowed experiment and oracle tier (AGENTS allows Python for oracles and diagnostics) for NPU kernels, outside production crates.

**Possible duplication**

- Qwen-family NPU build scripts repeat the same pattern (`build_qwen35_rope.py` 201 lines, `build_qwen3_dflash_rope.py` 130, `build_qwen3_headnorm_rope.py` 241), with large textual differences, so they are per-kernel variants, not copies. (checked)
- Parallel .cc kernels for related ops: `rope_rotate_bf16.cc`, `dflash_rope_bf16.cc`, `qwen3_headnorm_rope_bf16.cc`; each fuses a different op set. (checked)
- Oracles in two places: `tools/qwen35_*_oracle.py` (numpy, from safetensors, checked against the runtime) vs `scripts/hf_reference.py` and `scripts/dump_hf_hidden_states.py` (torch/HF reference dumps). Different methods, complementary rather than duplicate. (checked)

**Legacy or possibly dead**

- No `__pycache__` directories are present in this tree.

**Documentation gaps**

- there is no `tools/npu/README.md`; docs live under docs/npu/

## Cross-cutting notes

- Scaffold crates with no dependents: hipfire-specdecode-dflash, -ddtree and -mtp are 10 to 11 line doc stubs. The real DFlash, DDTree and MTP implementations are still in hipfire-arch-qwen35/src/speculative.rs and mtp_spec.rs, so the extraction is incomplete.
- Lock logic: checked. `hipfire-cli/src/commands/lock.rs` uses `hipfire-lock` throughout; the only local flock call is a non-blocking probe in `clear_stale_holder` that clears a dead holder line. Minor, not a second lock primitive.
- ChatML framing is supposed to converge on hipfire-prompt, but the <|im_start|> literal still appears in hipfire-runtime, hipfire-arch-qwen35 (pflash.rs, speculative.rs), and hipfire-detect (hipfire-atlas does not: the apparent match was `trim_start`).
- Env reads: about 315 files call std::env::var directly, though hipfire-env is documented as the single declaration point and config resolution as the layer.
- HFQM magic (b"HFQM") is redefined in hipfire-quantize (hessian_io.rs, tools/dspark_convert.rs) outside the hipfire-model owner.
- Hashing helpers appear in hipfire-evidence (stable_hash_bytes), hipfire-hash (stable_hash_file_fallback), hipfire-runtime calibration/contracts.rs (stable_hash) and hipfire-detect (prompt_md5), plus MD5 copies in examples.
- hipfire-state (handles, reservations, eviction, state-kind labels) and hipfire-mixer (per-layer mixer taxonomy) are complementary, not duplicate (checked); the old KvCache and DeltaNetState are still referenced per hipfire-mixer's doc.
- Loop guard exists in hipfire-generate/src/loop_guard.rs and in hipfire-detect (LoopGuardMirror, consumed by hipfire-coherence); the mirror is observational and keeps its own constants (checked).
- Dead or stale paths: tests/orphaned/ (about 25 scripts not wired to gates), tests/depreciated/ and scripts/depreciated/ (collect_hessian), redline (no workspace dependents, phase research docs; its own docs recommend pivoting away), and near-duplicate script names such as tests/orphaned/test-kernelsQA.sh beside test-kernels.sh.
- Passthrough subcommands in hipfire-cli (Atlas, Steer, HneuronsProbe, Hfq) forward to other binaries, so CLI coverage is partly indirect.
- Verifiable-only-by-inference: the 'dependents' lists were built from Cargo.toml grep and are complete for direct path deps only. Code-level duplication claims are from targeted grep, not full reads.
