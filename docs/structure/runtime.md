# Runtime

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

Only one unit was mapped, crates/hipfire-runtime (about 59k lines under src/, plus 167 files in examples/). It is the shared, arch-agnostic layer between the hardware crates (hipfire-rdna, hip-bridge, hipfire-dispatch) and the per-family hipfire-arch-* crates, and it is consumed by the daemon, CLI and server. 38 other crates list it in their Cargo.toml (the arch crates, hipfire-archs, hipfire-cli, hipfire-daemon, hipfire-server, hipfire-serving-core, the hipfire-specdecode-* crates, hipfire-train, hipfire-coexistence, hipfire-diffusion and others); hipfire-arch-api is a deliberate leaf that does not depend on it.

## Units

- [`crates/hipfire-runtime`](#crateshipfire-runtime)

## crates/hipfire-runtime

*verified against the code*

Arch-agnostic inference runtime for RDNA GPUs. It owns HFQ/GGUF/safetensors model loading, shared transformer and LLaMA scratch and KV primitives, sampling, speculative decode (DFlash, DDTree, MTP, CASK and TriAttention eviction), demand paging (weight_pager, cpu_router), multi-GPU/TP/EP plumbing, and the calibration engine. The Architecture trait (named in the lib.rs header) and the ServingBackend trait are both defined in src/arch.rs and implemented by the sibling hipfire-arch-* crates.

**Key modules**

- `crates/hipfire-runtime/src/lib.rs`: Module tree (cask, cpu_router, ddtree, dflash, triattn and weight_pager are gated on the `deltanet` feature); process-global GENERATION_CANCEL flag with a SIGUSR1 handler (install_generation_cancel_handler, take/reset_generation_cancel).
- `crates/hipfire-runtime/src/arch.rs`: Bring-up contract: Architecture trait, SimpleAr, ServingBackend, ServingFactory (registered through `inventory`, see ServingFactoryEntry), SessionServingBackend, BatchServingBackend, ArchCaps. 1723 lines.
- `crates/hipfire-runtime/src/hfq.rs`: HFQ/HFQM container reader and writer, tensor index, packed and bf16 decode helpers. 4524 lines, the largest file.
- `crates/hipfire-runtime/src/hfq_cli.rs and src/bin/hfq.rs`: hfq artefact CLI with subcommands list, extract, meta-set, meta-get and rearch. The bin is a thin wrapper around hfq_cli::main; `hipfire hfq` (hipfire-cli commands/tools.rs) calls hfq_cli::main_with_args. Read-only component access lives in hfq_compose.rs and HFQM v2 module metadata in hfq_modules.rs; composition and writing live in hipfire-hfq-tooling.
- `crates/hipfire-runtime/src/weights.rs`: Generic GPU weight and embedding types (WeightTensor, LayerWeights, EmbeddingFormat) and GEMV, rotation and rmsnorm-fusion ops.
- `crates/hipfire-runtime/src/kv.rs, kv_hier.rs, kv_adaptive.rs, layered_kv.rs`: KvCache with KvQuantMode and paged layers; deferred-hierarchical KV enabled by the HIPFIRE_KV_HIERARCHICAL=1 env var; runtime VRAM-fit precision downshift; per-layer logical KV plan over physical allocations.
- `crates/hipfire-runtime/src/llama.rs, llama_spec.rs, llama_calibration.rs`: Dense LLaMA/Qwen3-family implementation (4290 lines, mostly generic per the memory notes), its speculative verify primitives, and its calibration collector for arch_id 0 and 1.
- `crates/hipfire-runtime/src/dflash.rs, dflash2.rs, ddtree.rs, cask.rs, triattn.rs`: Speculative decode and KV eviction: DFlash draft forward (3184 lines), DFlash2 CPU reference math (grouped dynamic causal conv and candidate selector), DDTree tree verification, CASK and TriAttention scoring.
- `crates/hipfire-runtime/src/sampler.rs, tool_call.rs, tool_grammar.rs, loop_guard.rs, eos_filter.rs, tokenizer.rs`: Logit sampling and seeds; per-arch tool-call parsers; grammar-guided tool decoding. loop_guard (a thin LoopGuard wrapper adding from_config over hipfire-generate), eos_filter (hipfire-generate) and tokenizer (hipfire-model) are compatibility shims.
- `crates/hipfire-runtime/src/weight_pager.rs, cpu_router.rs, multi_gpu.rs, tp_shard.rs, ep.rs, mtp_mirror.rs`: Residency and demand paging for MoE and dense weights (3897 lines), CPU router replica that predicts active experts for the pager, pipeline-parallel bands, tensor-parallel ShardConfig (pure CPU description), expert-parallel executor, cross-device MTP weight mirroring.
- `crates/hipfire-runtime/src/calibration.rs and calibration/`: Model-agnostic calibration collector (Hessian and imatrix via calib_* kernels), plus calibration/layer_stream.rs (3991 lines; LayerStreamEngine, CalibrationSession, DaemonCalibration), contracts.rs, source.rs, stream.rs, boundary.rs, expert_capture.rs, residual_probe.rs, schedule.rs. The daemon's Calibrate request drives DaemonCalibration (hipfire-daemon src/lib.rs). The root AGENTS.md places the forward-pass calibration engine here so the daemon and hipfire-coexistence drive one implementation.
- `crates/hipfire-runtime/src/quant.rs, oq4_arch.rs, oq8_arch.rs, oq_moe.rs`: CPU block dequant codecs for HFQ tensor types, and arch-packing transforms that turn portable OQ4/OQ8 layouts into device layouts. oq8_arch.rs is 1025 lines.
- `crates/hipfire-runtime/src/host_profile.rs, src/bin/hipfire_host_profile.rs`: Measured host capability runner for eval reports (CPU copy bandwidth, model storage, optional HIP copy bandwidth; 1461 lines; run_from_env, run_from_args), with a standalone hipfire-host-profile bin; `hipfire host-profile` calls run_from_args. It calls hipfire_sysinfo::collect_default_host_profile for the static profile.
- `crates/hipfire-runtime/src/config.rs, gate_env.rs, logging.rs, load_progress.rs, prefill_progress.rs, cancel.rs`: Typed env resolution (RuntimeConfig, HIPFIRE_* read once), gate hermeticity pins for the tiny gates, tracing setup, load and prefill progress sinks (load_progress reads hipfire-config), cooperative per-request cancel (request, is_cancelled, stop_kind, clear).
- `crates/hipfire-runtime/src/dispatch.rs, transformer.rs, transformer_loader.rs, sequence_state.rs, moe/, model_source.rs, safetensors_source.rs, kld_eval.rs, lmhead_quality.rs, speed_bench.rs, exec_trace.rs`: Not in the first pass. Process-global accessors over hipfire-dispatch kernel families; shared batched-prefill composition seam; mechanical HFQ tensor loader used by arch crates; unified per-sequence decode state; family-neutral MoE substrate (moe/grouped.rs); concrete HFQ/safetensors source opening; the ChunkScoredForward KLD seam (any SimpleAr arch is scorable); two-stage lm_head quality counters; shared speed-bench harness; executor trace.

**Usage and entry points**

Binaries: hfq (src/bin/hfq.rs) and hipfire-host-profile (src/bin/hipfire_host_profile.rs). Consumers: the arch crates (Architecture and ServingFactory inventory registration), hipfire-daemon (for example hipfire_runtime::dispatch::moe_telemetry, weight_pager::ModulePagerStats in moe_trace.rs, sampler::SamplerRng and calibration::layer_stream::DaemonCalibration), hipfire-cli (`hipfire hfq`, `hipfire host-profile`, built with default-features off), and hipfire-server. The process-global GENERATION_CANCEL flag is set by SIGUSR1. 167 files in examples/ (infer_qwen35, infer_qwen3, perplexity, collect_artifacts, dflash_spec_demo, test_*, parity_*, bench_* and triattn_* programs) (infer_qwen35, infer_qwen3, perplexity, collect_artifacts, dflash_spec_demo, test_* and triattn_* gates), only those with a [[example]] block in Cargo.toml carry required-features; the rest build under any feature set. The public surface is the pub mod list in lib.rs. RuntimeConfig in config.rs still reads about two dozen HIPFIRE_* env vars itself (once, cached); load_progress.rs reads hipfire-config.

**Design intent**

The arch-agnostic hot path, sitting below the arch crates, which keep tensor-name construction and typed forward code. Cargo features (arch-*, deltanet, experimental-examples) let downstream consumers trim arches. Arch crates depend on hipfire-runtime; to avoid a cargo cycle, this crate lists the arch crates only as dev-dependencies (for its examples). AGENTS.md rules: no Python in the hot path, RDNA2/3/4 portability, format conversion belongs in hipfire-coexistence, and the calibration forward engine lives here. Inferred: Architecture is a static-dispatch trait for the hot loop, and ServingBackend is a dyn surface for the daemon.

**Possible duplication**

- Dequant codecs in quant.rs (dequant_q8f16, dequant_oq8g256, dequant_q4k); also crates/hipfire-quantize/src/codecs.rs (dequant_oq8g256 takes extra signs1/signs2 args, so it is a different, sign-aware variant), crates/hipfire-quantize/src/cli.rs (dequant_q8f16_host) and crates/hipfire-train/src/loader.rs (dequant_q8f16_parallel, a parallel variant). Partly overlapping by purpose, not identical; a possible consolidation candidate (checked).
- Host profiling in host_profile.rs (1461 lines) and crates/hipfire-sysinfo/src/host_profile.rs (518 lines). Not a copy: sysinfo collects the static HostProfile (KFD/sysfs/libdrm), and the runtime file imports collect_default_host_profile from it and adds the measured runner (bandwidth, storage, HIP copy) plus argument parsing (checked).
- DFlash2: the structs Dflash2Conv and Dflash2Selector are defined in src/dflash.rs, while the CPU reference math lives in src/dflash2.rs. This is a split, not a copy (checked).

**Legacy or possibly dead**

- loop_guard.rs, eos_filter.rs and tokenizer.rs are compatibility shims kept for source-compatible callers.
- src/bf16_loader.rs (199 lines) is declared `scaffold only` in its header and nothing else in crates/ references it; it is dead, and its header still names the removed collect_imatrix/collect_hessian bins.
- Cargo.toml comments refer to removed collect_hessian and collect_imatrix scaffolds.
- crates/hipfire-runtime/AGENTS.md says `hipfire gpu-lock`; the root AGENTS.md says `hipfire lock` (gpu-lock is only an alias there).

**Documentation gaps**

- kv_adaptive.rs has no module docs beyond a pointer to docs/plans/2026-05-31-adaptive-kv-design.md.
- Cargo.toml feature comments are long and partly explain a cargo cycle workaround; that belongs in a design note.
- No single map from the Architecture trait to the arch crates. hipfire-archs and hipfire-arch-template exist and may fill that role.

## Cross-cutting notes

- Compatibility shims: loop_guard and eos_filter point at hipfire-generate, tokenizer at hipfire-model; retire once callers move.
- Host profiling is layered, not duplicated: hipfire-sysinfo collects, the runtime measures (checked).
- Env var reads (config.rs, HIPFIRE_* gates) sit alongside the rule that settings go through hipfire-config; the overlap between these two needs a doc.
- Calibration: calibration.rs (CalibCollector) and calibration/* hold the generic engine; llama_calibration.rs is a consumer of CalibCollector for arch_id 0/1, not a second engine (checked).
