# Runtime

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

Only one unit was mapped, crates/hipfire-runtime (about 60k lines under src/ and about 112k including examples). It is the shared, arch-agnostic layer between the hardware crates (hipfire-rdna, hip-bridge, hipfire-dispatch) and the per-family hipfire-arch-* crates, and it is consumed by the daemon, CLI and server. Roughly 60 crates depend on it, directly or through the arch crates.

## Units

- [`crates/hipfire-runtime`](#crateshipfire-runtime)

## crates/hipfire-runtime

*confidence: medium*

Arch-agnostic inference runtime for RDNA GPUs. It owns HFQ/GGUF/safetensors model loading, shared transformer and LLaMA scratch and KV primitives, sampling, speculative decode (DFlash, DDTree, MTP, CASK and TriAttention eviction), demand paging (weight_pager, cpu_router), multi-GPU/TP/EP plumbing, and the calibration engine. Per its lib.rs header, it defines the Architecture and ServingBackend contracts that the sibling hipfire-arch-* crates implement.

**Key modules**

- `crates/hipfire-runtime/src/lib.rs`: Module tree; process-global GENERATION_CANCEL flag with a SIGUSR1 handler (install_generation_cancel_handler, take/reset_generation_cancel).
- `crates/hipfire-runtime/src/arch.rs`: Bring-up contract: Architecture trait (arch_id, config_from_hfq, load_weights, new_state, overrides), SimpleAr, ServingBackend, ServingFactory registry, SessionServingBackend, BatchServingBackend, ArchCaps. 1723 lines.
- `crates/hipfire-runtime/src/hfq.rs`: HFQ/HFQM container reader and writer, tensor index, packed and bf16 decode helpers. 4524 lines, the largest file.
- `crates/hipfire-runtime/src/hfq_cli.rs and src/bin/hfq.rs`: hfq artefact inspect and edit CLI (split and merge sidecars). The bin is a thin wrapper around hfq_cli::main.
- `crates/hipfire-runtime/src/weights.rs`: Generic GPU weight and embedding types (WeightTensor, LayerWeights, EmbeddingFormat) and GEMV, rotation and rmsnorm-fusion ops.
- `crates/hipfire-runtime/src/kv.rs, kv_hier.rs, kv_adaptive.rs, layered_kv.rs`: KvCache with KvQuantMode and paged layers; deferred-hierarchical KV behind HIPFIRE_KV_HIERARCHICAL; runtime VRAM-fit precision downshift; per-layer logical KV plan over physical allocations.
- `crates/hipfire-runtime/src/llama.rs, llama_spec.rs, llama_calibration.rs`: Dense LLaMA/Qwen3-family implementation (4290 lines, mostly generic per the memory notes), its speculative verify primitives, and its calibration collector for arch_id 0 and 1.
- `crates/hipfire-runtime/src/dflash.rs, dflash2.rs, ddtree.rs, cask.rs, triattn.rs`: Speculative decode and KV eviction: DFlash draft forward (3184 lines), DFlash2 CPU reference math, DDTree tree verification, CASK and TriAttention scoring.
- `crates/hipfire-runtime/src/sampler.rs, tool_call.rs, tool_grammar.rs, loop_guard.rs, eos_filter.rs, tokenizer.rs`: Logit sampling and seeds; per-arch tool-call parsers; grammar-guided tool decoding. loop_guard, eos_filter and tokenizer are compatibility re-exports of code that lives in hipfire-generate or the tokenizer.
- `crates/hipfire-runtime/src/weight_pager.rs, cpu_router.rs, multi_gpu.rs, tp_shard.rs, ep.rs, mtp_mirror.rs`: Residency and demand paging for MoE and dense weights (3897 lines), CPU router replica, pipeline-parallel bands, tensor-parallel shard config, expert-parallel executor, cross-device MTP weight mirroring.
- `crates/hipfire-runtime/src/calibration.rs and calibration/`: Model-agnostic calibration collector (Hessian and imatrix via calib_* kernels), plus calibration/layer_stream.rs (3991 lines), contracts.rs, source.rs, stream.rs, boundary.rs, expert_capture.rs. AGENTS.md places the forward-pass calibration engine here so the daemon and hipfire-coexistence drive one implementation.
- `crates/hipfire-runtime/src/quant.rs, oq4_arch.rs, oq8_arch.rs, oq_moe.rs`: CPU block dequant codecs for HFQ tensor types, and arch-packing transforms that turn portable OQ4/OQ8 layouts into device layouts. oq8_arch.rs is 1025 lines.
- `crates/hipfire-runtime/src/host_profile.rs, src/bin/hipfire_host_profile.rs`: Host capability measurement for eval reports (1461 lines), with a standalone hipfire-host-profile bin. Its core is also present in hipfire-sysinfo.
- `crates/hipfire-runtime/src/config.rs, gate_env.rs, logging.rs, load_progress.rs, prefill_progress.rs, cancel.rs`: Typed env resolution (HIPFIRE_* read once), gate hermeticity pins, tracing setup, load and prefill progress sinks, cooperative cancel.

**Usage and entry points**

Binaries: hfq (src/bin/hfq.rs) and hipfire-host-profile. Consumers: the arch crates (Architecture and ServingFactory inventory registration) and hipfire-daemon (for example hipfire_runtime::dispatch::moe_telemetry, hfq::HfqMemTensor, weight_pager::ModulePagerStats); hipfire-cli and hipfire-server also depend on it. About 60 examples in examples/ (infer_qwen35, infer_qwen3, perplexity, collect_artifacts, dflash_spec_demo, test_* and triattn_* gates), gated by required-features. The public surface is the pub mod list in lib.rs. Config is read through hipfire-config, and env is a resolution layer.

**Design intent**

The arch-agnostic hot path, sitting below the arch crates, which keep tensor-name construction and typed forward code. Cargo features (arch-*, deltanet, experimental-examples) let downstream consumers trim arches. Arch crates list hipfire-runtime as dev-dependencies to avoid a cargo cycle. AGENTS.md rules: no Python in the hot path, RDNA2/3/4 portability, format conversion belongs in hipfire-coexistence, and the calibration forward engine lives here. Inferred: Architecture is a static-dispatch trait for the hot loop, and ServingBackend is a dyn surface for the daemon.

**Possible duplication**

- Dequant codec function names (dequant_q8f16, dequant_oq8g256, dequant_q4k) in quant.rs; also in crates/hipfire-quantize/src/codecs.rs and crates/hipfire-quantize/src/cli.rs, and crates/hipfire-train/src/loader.rs. Matched by name only; bodies not compared.
- Host capability profiling in host_profile.rs (1461 lines); also in crates/hipfire-sysinfo/src/host_profile.rs (518 lines, exports collect_default_host_profile). The runtime copy adds run_from_env and CLI argument parsing. Overlap not fully diffed.
- DFlash2 types; also in Dflash2Conv and Dflash2Selector are defined in src/dflash.rs, while the CPU reference lives in src/dflash2.rs. This is a split, not a copy.

**Legacy or possibly dead**

- loop_guard.rs, eos_filter.rs and tokenizer.rs are compatibility re-export shims kept for source-compatible callers.
- src/bf16_loader.rs is described as a scaffold (Tier 1 foundation); its current use was not checked.
- Cargo.toml comments refer to removed collect_hessian and collect_imatrix scaffolds.
- crate AGENTS.md says hipfire gpu-lock, while the root AGENTS.md says hipfire lock.

**Documentation gaps**

- kv_adaptive.rs has no module docs beyond a pointer to docs/plans/2026-05-31-adaptive-kv-design.md.
- Cargo.toml feature comments are long and partly explain a cargo cycle workaround; that belongs in a design note.
- No single map from the Architecture trait to the arch crates. hipfire-archs and hipfire-arch-template exist and may fill that role.

## Cross-cutting notes

- Compatibility re-export shims (loop_guard, eos_filter, tokenizer) point at hipfire-generate and should be retired once callers move.
- Host profiling is split between the runtime and hipfire-sysinfo.
- Env var reads (config.rs, HIPFIRE_* gates) sit alongside the rule that settings go through hipfire-config; the overlap between these two needs a doc.
- Calibration lives in two places: calibration.rs with calibration/*, and llama_calibration.rs for the dense family.
