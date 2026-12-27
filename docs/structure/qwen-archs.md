# Qwen3.5 and Qwen4 / Flash-Next architectures

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These five units form two architecture families. Qwen3.5 (dense and MoE, arch ids 5/6) is served by hipfire-arch-qwen35 with its vision variant hipfire-arch-qwen35-vl, and has an offline spec crate hipfire-arch-qwen35-spec. Qwen3.8-Flash-Next (qwen4_exp, arch id 26) is served by hipfire-arch-qwen4exp with an offline spec crate hipfire-arch-qwen4exp-spec. The pattern is consistent: a lean -spec crate (identity, tensor manifest, quant policy, depends only on hipfire-arch-api) is linked by the quantizer and hipfire-arch-specs, while the serving crate owns GPU weights, forward passes, and the Architecture trait impl. Serving is consumed by hipfire-serving-core and hipfire-daemon through direct function calls rather than trait dispatch for the qwen35 family, and through ServingBackend/ServingFactory for qwen4exp.

Stated intent is documented in several places: qwen35's lib.rs says speculative.rs and pflash.rs are transitional and should move into hipfire-runtime; qwen4exp's Cargo.toml justifies copying GDN plumbing instead of threading a flag through qwen35's driver. Both lib.rs doc comments contain stale statements (qwen4exp says forward is 'not yet' implemented; qwen35-vl says it wraps hipfire-arch-qwen35 but does not depend on it), so the in-code docs lag the code.

Cross-cutting duplication is the main documentation concern: top-k selection exists in at least five places across qwen35, qwen4exp, runtime and other arches; RoPE table builders are duplicated between qwen35 and qwen4exp; the MTP head and the manifest layer_classes/normalize_prefix helpers exist separately for each family. Qwen35 and qwen4exp both reimplement GDN/gated-norm plumbing on top of hipfire-rdna, deliberately for qwen4exp.

## Units

- [`crates/hipfire-arch-qwen35`](#crateshipfire-arch-qwen35)
- [`crates/hipfire-arch-qwen35-vl`](#crateshipfire-arch-qwen35-vl)
- [`crates/hipfire-arch-qwen35-spec`](#crateshipfire-arch-qwen35-spec)
- [`crates/hipfire-arch-qwen4exp`](#crateshipfire-arch-qwen4exp)
- [`crates/hipfire-arch-qwen4exp-spec`](#crateshipfire-arch-qwen4exp-spec)

## crates/hipfire-arch-qwen35

*size: ~72k across src/examples/tests (speculative.rs 13.8k, qwen35/mod.rs 7.5k, loading.rs 7.1k, prefill_batch.rs 7.3k); confidence: high*

Qwen3.5 architecture (dense and MoE, hybrid DeltaNet plus full attention): implements the hipfire_runtime Architecture trait, owns the forward pass, weight loading, KV/DeltaNet state layout, and the qwen35-specific speculative-decoding glue (speculative.rs, MTP head/spec/compose, pflash prompt compression). Also hosts the NPU SwiGLU FFI (xdna1_ffi.rs) and the layer-stream calibration source adapter (calibration_stream.rs).

**Key modules**

- `src/arch.rs`: Architecture trait impl (config_from_hfq -> load_weights -> new_state); forward dispatch deliberately not routed through the trait.
- `src/qwen35/mod.rs`: Module hub: config, layout, state, loading, moe_decode, lowered, ep, decode_layers, prefill_chunk, prefill_lowered, prefill_batch, telemetry, feature_report.
- `src/qwen35/loading.rs (7.1k lines)`: Weight loading from HFQ/safetensors, incl. rope cos/sin table builders.
- `src/qwen35/decode_layers.rs, moe_decode.rs, lowered.rs, ep.rs`: Per-token decode path: dense layers, MoE decode, lowered executor, expert-parallel.
- `src/qwen35/prefill_batch.rs, prefill_lowered.rs, prefill_chunk.rs`: Batched and chunked prefill paths (BATCHED_PREFILL_ROWS).
- `src/speculative.rs (13.8k lines)`: Target+draft slots on a shared Gpu; DFlash/DDTree speculative loop glue.
- `src/mtp_head.rs, mtp_spec.rs, mtp_compose.rs, mtp_probe.rs`: Native MTP head and MTP-only greedy spec-decode loop; mtp_compose adds DFlash+MTP tree (spec_step_dflash_mtp_tree).
- `src/pflash.rs`: Speculative prefill compression: drafter scores source blocks and keeps top spans plus anchors.
- `src/calibration_stream.rs`: Qwen3.5 source-layout adapter for the family-neutral layer-stream calibration engine.
- `src/xdna1_ffi.rs`: dlopen bindings to libhipfire_xdna1.so (bf16 SwiGLU, rope handles).
- `src/ffn_bf16.rs, paro_la_gates_codec.rs`: BF16 FFN path and ParoQuant-LA gate codec.

**Usage and entry points**

Public: hipfire_arch_qwen35::Qwen35 (re-exported arch), spec_step_dflash_mtp_tree, mtp_compose/mtp_head/mtp_spec/pflash/speculative modules. Callers are not trait-routed: hipfire-serving-core (generate.rs ~36 refs, load.rs, qwen35_decode.rs, qwen35_prefill.rs, qwen35_batch_spec.rs) and hipfire-daemon (handlers/lifecycle.rs, handlers/generate.rs, state.rs) call qwen35::forward_* directly. Examples: test_qwen35_load_multi, test_qwen35_state_multi, mtp_head_smoke (all require feature deltanet), plus ngram_replay_sweep, test_mixed_moe_prefill, load_calibration_layer, inspect_calibration_source. Features: deltanet (default), ffn_bf16, npu-kernels (build.rs builds xclbins via tools/npu/build_qwen35_swiglu.py, soft-fails without toolchain).

**Depends on:** `hipfire-runtime`, `hipfire-rdna`, `hipfire-dispatch`, `hipfire-kld`, `hipfire-cpu`, `hipfire-model`, `hipfire-npu`, `hipfire-rocm`, `hip-bridge`, `hipfire-specdecode`, `hipfire-steer`, `hipfire-config`, `hipfire-env`, `hipfire-primitives`

**Used by:** `hipfire-arch-dots-ocr`, `hipfire-arch-minimax`, `hipfire-arch-qwen2`, `hipfire-arch-qwen35-spec (no: spec does not depend on it, the reverse is listed in Cargo)`, `hipfire-arch-qwen35-vl (Cargo edge)`, `hipfire-arch-specs`, `hipfire-coexistence`, `hipfire-daemon`, `hipfire-runtime (Cargo edge)`, `hipfire-serving-core`

**Design intent**

lib.rs says the crate owns the qwen35-specific pieces: speculative.rs and pflash.rs are documented as future moves back into hipfire-runtime per docs/plans/engine-modularization.prd Phase 2, but are coupled to qwen35 symbols today. The crate is a canary for the Architecture trait (PR 8). Static dispatch on forward functions is chosen for hot-path reasons. Dependency direction arch-qwen35 -> hipfire-runtime is intentional.

**Possible duplication**

- Top-k selection over logits; also in hipfire-arch-qwen35/src/mtp_compose.rs topk_indices vs hipfire-runtime/src/calibration.rs topk_logits and hipfire-runtime/src/ddtree.rs topk_from_logits; also hipfire-arch-nemotron/src/moe.rs topk_indices and hipfire-arch-qwen4exp (qsa topk_by_threshold) (Four-plus reimplementations; top-k here returns Vec<u32> while others return (id,logit) pairs.)
- RoPE cos/sin table construction; also in hipfire-arch-qwen35/src/qwen35/loading.rs rope_cs_halfsplit_bf16 vs hipfire-arch-qwen4exp/src/rope.rs inv_freq/cos_sin (Different output dtype (bf16 u16 vs f32); not verified identical semantics.)
- MTP head implementation; also in hipfire-arch-qwen35/src/mtp_head.rs vs hipfire-arch-qwen4exp/src/mtp.rs and mtp_gpu.rs (Two independent MTP heads for different families.)

**Legacy or possibly dead**

- lib.rs and arch.rs doc comments name the speculative.rs/pflash.rs move as future work, so the current location is transitional.
- qwen35-vl arch.rs doc refers to 'daemon.rs and infer_vl.rs' call sites, which may be stale names given hipfire-daemon's current layout (not verified).
- speculative.rs doc describes a Phase 1 'spec_loop once Phase 2 lands' that may be stale; not verified.
- calibration_stream.rs is an adapter for a family-neutral engine now in hipfire_runtime::calibration per AGENTS.md.

**Documentation gaps**

- Module-level docs for qwen35/decode_layers.rs, prefill_batch.rs and loading.rs are absent in the first 10 lines checked.
- No nested AGENTS.md found for this crate in the reviewed scope (not exhaustively checked).
- Overlap between the Cargo.toml 'dependents' list (hipfire-arch-qwen35-spec, hipfire-arch-qwen35-vl appear as dependents in grep) and the actual dependency direction should be double-checked.

## crates/hipfire-arch-qwen35-vl

*size: ~1.9k (src ~1.5k, tests ~0.4k); confidence: medium*

Qwen3.5-VL vision-language architecture: a SigLIP-2 style ViT tower and spatial merger producing visual tokens spliced into the prompt between vision_start/vision_end markers, plus PNG/JPEG decode and smart-resize/patch extraction. Gated behind deltanet, becoming a no-op stub otherwise.

**Key modules**

- `src/qwen35_vl.rs (1.0k lines)`: Vision config (vision_config_from_hfq), weights, GPU vision_forward, rope table builders for the vision grid.
- `src/image.rs (352)`: Image preprocessing: decode (png/jpeg via the image crate), smart-resize, patch extraction, from-bytes entry.
- `src/arch.rs`: Qwen35Vl Architecture impl for config_from_hfq -> load_weights -> new_state bring-up triple.
- `tests/channel_order.rs, tests/image_from_bytes.rs`: Channel-order and image decoding tests.

**Usage and entry points**

Public: hipfire_arch_qwen35_vl::Qwen35Vl, modules arch, image, qwen35_vl. Used by hipfire-serving-core (generate_vl.rs, tiny_harness.rs calls qwen35_vl::vision_config_from_hfq and VisionWeights) and hipfire-daemon (vl request path). Forward is called directly, not through the trait (per lib.rs).

**Depends on:** `hipfire-runtime`, `hipfire-rdna`, `hip-bridge`

**Used by:** `hipfire-arch-dots-ocr`, `hipfire-daemon`, `hipfire-runtime (Cargo edge)`, `hipfire-serving-core`

**Design intent**

Per lib.rs, the image helpers live here (not in runtime) so the runtime stays arch-agnostic; the vl crate deliberately keeps its own arch impl and gating mirrors hipfire-arch-qwen35 (PR 8/9). Feature gating preserves --no-default-features builds.

**Possible duplication**

- Rope table construction for the vision grid; also in hipfire-arch-qwen35-vl/src/qwen35_vl.rs rope_table_* vs hipfire-diffusion/src/qwen21.rs rope_tables and hipfire-diffusion/src/flux3.rs rope_table (different models, similar concept) (Inferred similarity only; not compared line by line.)

**Legacy or possibly dead**

- lib.rs doc says the crate 'wraps the Qwen3.5 text decoder (in hipfire-arch-qwen35)', but its Cargo.toml does NOT depend on hipfire-arch-qwen35 (only hipfire-runtime, hip-bridge, hipfire-rdna); the doc is stale or describes a runtime-level composition.

**Documentation gaps**

- Cargo.toml/lib.rs mismatch on whether text decoding is wrapped via hipfire-arch-qwen35.
- No public API docs on the vision_forward signature were read.

## crates/hipfire-arch-qwen35-spec

*size: ~1.2k; confidence: high*

Lean offline spec for the Qwen3.5 family (dense arch_id 5, MoE arch_id 6): identity types Qwen35Spec and Qwen35MoeSpec, the Ingest quant-policy and tensor manifest. Has no runtime or kernel dependencies so the quantizer can link it.

**Key modules**

- `src/lib.rs (936)`: Qwen35Spec/Qwen35MoeSpec identity and quant policy; ToyModel fixture config.json generator used by tiny-quant golden baselines; tests.
- `src/manifest.rs (269)`: layer_classes (by layer_types), qwen35_manifest(layers, experts, layer_types), normalize_prefix.

**Usage and entry points**

Consumed through hipfire-arch-specs (registry of arch specs) which uses it as _ and the quantizer. Public: Qwen35Spec, Qwen35MoeSpec, manifest::qwen35_manifest.

**Depends on:** `hipfire-arch-api`, `serde_json (dev/tests and ToyModel)`

**Used by:** `hipfire-arch-specs (Cargo edge)`, `hipfire-arch-qwen35-spec (self)`

**Design intent**

Separate offline spec crate so the quantizer and CPU-only tooling avoid the GPU stack; arch-specs comment notes qwen35-vl is covered here rather than getting its own spec, to avoid ArchId(5) registering twice.

**Possible duplication**

- layer_classes and normalize_prefix tensor-name classification; also in hipfire-arch-qwen4exp-spec/src/manifest.rs layer_classes and normalize_prefix (Same concept with same names in the sibling Qwen-family spec crates; Qwen4Exp version takes geometry struct.)

**Documentation gaps**

- No design doc cited from the crate; intent is inferred from lib.rs and arch-specs comments.

## crates/hipfire-arch-qwen4exp

*size: ~25k (src ~20k, examples ~2.6k); confidence: medium*

Serving architecture for Qwen3.8-Flash-Next (model_type qwen4_exp, arch id 26): hybrid Gated DeltaNet plus sparse attention indexer (QSA), 4-wide hyper-connection residual, PLE, hashed n-gram embedding table, MoE with shared expert, embedded MTP head, DFlash drafter hooks, LoRA, and a vision tower. The offline half lives in the -spec sibling.

**Key modules**

- `src/serving.rs (2.9k)`: Qwen4ExpBackend implementing ServingBackend, SimpleAr, SessionServingBackend and ServingFactory (Qwen4ExpServingFactory); continuous batching and MTP stats.
- `src/prefill_gpu.rs (3.4k), trunk_gpu.rs (1.6k), moe_gpu.rs (1.6k), attn_gpu.rs (1.0k), hc_gpu.rs, ple_gpu.rs, mtp_gpu.rs, vision_gpu.rs`: GPU forward path for prefill, trunk, MoE, attention, hyper-connections, PLE, MTP and vision.
- `src/gdn.rs, gdn_cpu.rs`: GatedDeltaNet decode step (drives hipfire-rdna kernels directly) and its CPU reference.
- `src/attn.rs, qsa.rs, rope.rs`: Attention, QSA sparse-block indexer (pool_block, score_block, select), RoPE/mRoPE tables.
- `src/hc.rs, ple.rs, moe.rs, ngram.rs, ngram_store.rs, ngram_rows.rs`: CPU reference modules for hyper-connections, per-layer embeddings, MoE routing, n-gram hashing and sharded storage.
- `src/weights.rs, config.rs, arch.rs, trunk.rs`: Weight plan/expectations, config parsing, Architecture impl (arch_id 26), trunk orchestration.
- `src/mtp.rs, dflash.rs, lora.rs, vision.rs`: CPU MTP head (shape-inferred, explicitly unverified against reference), DFlash target side, LoRA import, vision tower.
- `examples/ (9 files)`: Parity harnesses (gpu vs cpu for gdn, moe, hc, ple, qsa, indexer, trunk, mtp, vision), serve_fixture, serve_real, calibrate_qwen4exp, perplexity_qwen4exp, greedy_qwen4exp, spec_decode_mtp, mtp_serve_fixture.

**Usage and entry points**

Public API re-exports from lib.rs: config types, gdn_decode_step, GdnState/GdnWeights, gated_rmsnorm_sigmoid, grouped_rmsnorm, MoeLayer, NgramHasher, NgramStore, QsaParams, qsa_select, weights::plan. Serving: Qwen4ExpServingFactory, Qwen4ExpBackend, BatchedScorer (kld_eval::ChunkScoredForward), mtp_sidecar. Registered via hipfire-archs and hipfire-arch-specs; daemon and serving-core reach it through batch_executor.rs and load.rs. Examples are the main runnable entry points.

**Depends on:** `hipfire-kvquant`, `hipfire-arch-api`, `hipfire-arch-qwen4exp-spec`, `hipfire-runtime`, `hipfire-rdna (deltanet feature)`, `hipfire-state`, `hipfire-quant-format`, `hipfire-steer`, `hipfire-lora-hfq`, `hipfire-primitives`, `hipfire-model (dev)`

**Used by:** `hipfire-arch-qwen4exp-spec (Cargo edge reversed for spec)`, `hipfire-archs`, `hipfire-arch-specs`, `hipfire-rdna (dev/example edge and kernels.rs)`, `hipfire-train (dev example fn_gdn_blockap)`

**Design intent**

lib.rs says config parsing, weights and forward were first 'not yet' and are now present. The Cargo comment says the GDN layer drives hipfire-rdna kernels directly rather than threading a flag through qwen35's driver (8 gated_norm_f32 call sites on shipping hot paths), so Qwen4Exp deliberately duplicates the qwen35 GDN plumbing. Spec/serving split follows the arch-api pattern; hipfire-runtime does not depend on this crate.

**Possible duplication**

- GatedDeltaNet decode and gated RMSNorm; also in hipfire-arch-qwen4exp/src/gdn.rs and hc.rs gated_rmsnorm_sigmoid vs hipfire-rdna/src/dispatch/gated.rs gated_norm_f32 and gdn_decode_prep_f32 in dispatch/fused.rs; qwen35 uses the same rdna kernels (Cargo.toml says the duplication is deliberate for GDN plumbing, but the CPU gated norm is a separate reimplementation.)
- RoPE inv_freq/cos_sin; also in hipfire-arch-qwen4exp/src/rope.rs vs hipfire-arch-qwen35/src/qwen35/loading.rs rope_cs_halfsplit_bf16 (Not diffed for semantic equivalence.)
- Top-k selection; also in hipfire-arch-qwen4exp/src/qsa.rs topk_by_threshold vs hipfire-runtime/src/calibration.rs topk_logits / ddtree.rs topk_from_logits (Different selection rule (threshold).)
- MTP head; also in hipfire-arch-qwen4exp/src/mtp.rs and mtp_gpu.rs vs hipfire-arch-qwen35/src/mtp_head.rs (Separate implementations for different architectures.)
- Prime / n-gram hash layout; also in hipfire-arch-qwen4exp-spec/src/lib.rs nth_prime_after and ngram_head_layout vs hipfire-arch-qwen4exp/src/ngram.rs NgramHasher (Spec-side layout and serving-side hashing are split across both crates by design.)

**Legacy or possibly dead**

- lib.rs doc still says the crate is 'Config parsing is in place; weights and the forward pass are not yet' which conflicts with the existence of trunk_gpu, prefill_gpu and serving.rs; the doc is stale.
- mtp.rs is explicitly unverified (shape-inferred); upstream drops mtp.* weights on load.
- The lib.rs doc points to docs/plans/2026-08-29-qwen4exp-flash-next-scope.md for the staged plan; the plan's current status was not checked.

**Documentation gaps**

- lib.rs crate doc is out of date (says weights and forward pass are not yet implemented).
- Cargo.toml comments and lib.rs disagree on what is implemented; no doc describes the current vs planned split for serving.rs.
- No nested AGENTS.md in this crate was checked.

## crates/hipfire-arch-qwen4exp-spec

*size: ~1.8k; confidence: high*

Offline spec for Qwen3.8-Flash-Next (qwen4_exp, arch id 26): identity, tensor-name manifest classifying the real checkpoint's 1658 tensor names, the Ingest quant policy, and fixtures. Depends only on hipfire-arch-api so the quantizer links it without GPU code.

**Key modules**

- `src/lib.rs (1.2k)`: Qwen4ExpSpec identity and quant policy, ngram_head_layout/ngram_head_layout_at, nth_prime_after (prime-based n-gram head sizing), fixture tests and real-checkpoint name tests.
- `src/manifest.rs (538)`: layer_classes (takes layer_types and geometry), qwen4exp_manifest(layer_types, Qwen4ExpGeometry), normalize_prefix.
- `examples/classify.rs`: Tensor-name classifier harness.

**Usage and entry points**

Public: Qwen4ExpSpec, manifest::qwen4exp_manifest, ngram_head_layout, nth_prime_after. Consumed by hipfire-arch-specs, hipfire-train (Cargo edge), hipfire-quantize via arch-specs, and the serving crate hipfire-arch-qwen4exp (re-exports spec items).

**Depends on:** `hipfire-arch-api`, `serde_json (dev only)`

**Used by:** `hipfire-arch-qwen4exp`, `hipfire-arch-specs`, `hipfire-train`

**Design intent**

Doc comment says semantics were read from the vendored reference at third_party/transformers-qwen4_exp, not inferred from the checkpoint. Dev-dep serde_json is chosen to read fixture config so the manifest validation test is not circular. Design keeps the quantizer's dependency set minimal (CPU-only).

**Possible duplication**

- layer_classes and normalize_prefix; also in hipfire-arch-qwen35-spec/src/manifest.rs (Parallel structure, different geometry.)

**Documentation gaps**

- Doc comments describe real checkpoint geometry; no separate doc other than docs/plans/2026-08-29-qwen4exp-flash-next-scope.md (referenced, not read).

## Cross-cutting notes

- Top-k selection reimplemented: hipfire-arch-qwen35/src/mtp_compose.rs topk_indices, hipfire-runtime/src/calibration.rs topk_logits, hipfire-runtime/src/ddtree.rs topk_from_logits, hipfire-arch-qwen4exp/src/qsa.rs topk_by_threshold, hipfire-arch-nemotron/src/moe.rs topk_indices (and hipfire-runtime/examples/pp_parity_chatml.rs top_k).
- RoPE cos/sin construction duplicated: hipfire-arch-qwen35/src/qwen35/loading.rs rope_cs_halfsplit_bf16 vs hipfire-arch-qwen4exp/src/rope.rs inv_freq and cos_sin (not diffed for equivalence).
- Tensor-name classification helpers with identical names in both spec crates: hipfire-arch-qwen35-spec/src/manifest.rs and hipfire-arch-qwen4exp-spec/src/manifest.rs (layer_classes, normalize_prefix).
- GDN and gated RMSNorm: qwen4exp deliberately calls hipfire-rdna kernels (gated_norm_f32, gdn_decode_prep_f32) directly; qwen4exp hc.rs also carries a CPU gated_rmsnorm_sigmoid reimplementation.
- Two MTP heads for different families: hipfire-arch-qwen35/src/mtp_head.rs and hipfire-arch-qwen4exp/src/mtp.rs (qwen4exp version is explicitly shape-inferred and unverified against reference).
- Stale in-code docs: qwen4exp lib.rs 'weights and forward not yet'; qwen35-vl lib.rs claims dependence on hipfire-arch-qwen35 that is absent in Cargo.toml; qwen35-vl arch.rs references daemon.rs/infer_vl.rs names that may no longer exist.
