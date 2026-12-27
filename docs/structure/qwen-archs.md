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

*size: ~1.9k (src ~1.5k, tests ~0.4k); verified against the code*

Qwen3.5-VL vision-language architecture: a SigLIP-2 style ViT tower and spatial merger producing visual tokens spliced into the prompt between vision_start/vision_end markers, plus PNG/JPEG decode and smart-resize/patch extraction. Gated behind the `deltanet` feature (default on), compiling to an empty crate otherwise. It holds only the vision side; the text decoder is `hipfire-arch-qwen35`, composed by the caller.

**Key modules**

- `src/qwen35_vl.rs (1.0k lines)`: `VisionConfig`/`vision_config_from_hfq`, `VisionWeights`/`load_vision_weights`, `fast_pos_embed_interpolate`, `compute_vision_rope_cos_sin` (vision-grid rope), and GPU `vision_forward(gpu, weights, config, patches, grid_h, grid_w) -> Vec<f32>`.
- `src/image.rs (352)`: `smart_resize`, `load_and_preprocess` (path), `load_and_preprocess_from_bytes`, `extract_patches` (png/jpeg via the image crate).
- `src/arch.rs`: `Qwen35Vl` `Architecture` impl (Config = VisionConfig, Weights = VisionWeights, State = (); arch_id() returns 5) for the config_from_hfq -> load_weights -> new_state triple.
- `tests/channel_order.rs, tests/image_from_bytes.rs`: Channel-order and image decoding tests.

**Usage and entry points**

Public: `hipfire_arch_qwen35_vl::Qwen35Vl`, modules `arch`, `image`, `qwen35_vl`. hipfire-serving-core is the real consumer: `load.rs` loads the tower through `<Qwen35Vl as Architecture>` when vision tensors (`model.visual.patch_embed.proj.weight`) are present, `model.rs` holds `vision_config`/`vision_weights`, `generate_vl.rs` calls `image::extract_patches` and `qwen35_vl::vision_forward`, `tiny_harness.rs` builds synthetic towers. hipfire-daemon lists the crate in Cargo.toml but has no source reference to it; it reaches vision through serving-core. Runtime examples (infer, infer_vl, fixture_golden) use it as a dev-dependency. `vision_forward` is called directly, not through the trait.

**Depends on:** `hipfire-runtime`, `hipfire-rdna`, `hip-bridge`

**Used by:** `hipfire-serving-core`, `hipfire-daemon (Cargo edge only)`, `hipfire-runtime (dev-dependency, examples)`. `hipfire-arch-dots-ocr` and `hipfire-arch-gemma3-vl` only mention it in comments (they mirror its code); neither depends on it.

**Design intent**

Per lib.rs, the image helpers live here (not in runtime) so the runtime stays arch-agnostic; the crate has its own `Architecture` impl so vision bring-up can be tested without the text decoder, and gating mirrors hipfire-arch-qwen35 (PR 8/9). The `deltanet` feature keeps --no-default-features builds working.

**Possible duplication**

- Rope table construction for the vision grid; also in hipfire-arch-qwen35-vl/src/qwen35_vl.rs rope_table_* vs hipfire-diffusion/src/qwen21.rs rope_tables and hipfire-diffusion/src/flux3.rs rope_table (different models, similar concept) (checked: different models with different grids and theta handling; not real duplication.)

**Legacy or possibly dead**

- lib.rs doc says the crate 'wraps the Qwen3.5 text decoder (in hipfire-arch-qwen35)', but Cargo.toml has no dependency on hipfire-arch-qwen35 (only hipfire-runtime, hip-bridge, hipfire-rdna). The composition happens in hipfire-serving-core (load.rs uses both `Qwen35` and `Qwen35Vl`), so the lib.rs wording is misleading.
- lib.rs and arch.rs docs name `daemon.rs` and `infer_vl.rs` call sites; `infer_vl.rs` exists only as a hipfire-runtime example, and the live call sites are in hipfire-serving-core (generate_vl.rs, load.rs).

**Documentation gaps**

- Cargo.toml/lib.rs mismatch on whether text decoding is wrapped via hipfire-arch-qwen35 (see above).
- `vision_forward` has no doc on its output layout and prints progress with `eprintln!` on every call.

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

*size: ~25k (src ~20k, examples ~2.6k); verified against the code*

Serving architecture for Qwen3.8-Flash-Next (model_type qwen4_exp, arch id 26): hybrid Gated DeltaNet plus sparse attention indexer (QSA), 4-wide hyper-connection residual, PLE, hashed n-gram embedding table, MoE with shared expert, embedded MTP head, DFlash drafter hooks, LoRA, and a vision tower. The offline half lives in the -spec sibling.

**Key modules**

- `src/serving.rs (2.9k)`: `Qwen4ExpBackend` implementing `ServingBackend`, `SimpleAr`, `SessionServingBackend` and `BatchServingBackend` (continuous batching); `Qwen4ExpServingFactory` registered with `register_serving_factory!`; `MtpStats`, `BatchedScorer`, `mtp_sidecar`.
- `src/prefill_gpu.rs (3.4k), trunk_gpu.rs (1.6k), moe_gpu.rs (1.6k), attn_gpu.rs (1.0k), hc_gpu.rs, ple_gpu.rs, mtp_gpu.rs, vision_gpu.rs`: GPU forward path for prefill, trunk, MoE, attention, hyper-connections, PLE, MTP and vision.
- `src/gdn.rs, gdn_cpu.rs`: GatedDeltaNet decode step (drives hipfire-rdna kernels directly) and its CPU reference.
- `src/attn.rs, qsa.rs, rope.rs`: Attention, QSA sparse-block indexer (pool_block, score_block, select), RoPE/mRoPE tables.
- `src/hc.rs, ple.rs, moe.rs, ngram.rs, ngram_store.rs, ngram_rows.rs`: CPU reference modules for hyper-connections, per-layer embeddings, MoE routing, n-gram hashing and sharded storage.
- `src/weights.rs, config.rs, arch.rs, trunk.rs`: Weight plan/expectations, config parsing, Architecture impl (arch_id 26), trunk orchestration.
- `src/mtp.rs, dflash.rs, lora.rs, vision.rs`: CPU MTP head (shape-inferred, explicitly unverified against reference), DFlash drafter state/forward hookup (`DraftState`, built on hipfire_runtime::dflash), LoRA import, CPU vision tower reference.
- `examples/ (23 files)`: parity harnesses (`parity_*_gpu_vs_cpu` for gdn, moe, hc, ple, indexer, qsa_attn, trunk, mtp, vision, plus `parity_qsa_kvarn`), `serve_fixture`, `serve_real`, `calibrate_qwen4exp`, `perplexity_qwen4exp`, `greedy_qwen4exp`, `routing_trace_qwen4exp`, `spec_decode_mtp`, `mtp_serve_fixture`, `mtp_probe`, `pager_probe`, `load_hfq_decode`, `manifest_real`, `parse_metadata`.
- `tests/`: `real_config.rs`, `real_weights.rs`, `reference_oracle.rs` (with `tests/oracle/` and config/shape JSON fixtures).

**Usage and entry points**

Public API re-exports from lib.rs: config types, gdn_decode_step, GdnState/GdnWeights, gated_rmsnorm_sigmoid, grouped_rmsnorm, MoeLayer, NgramHasher, NgramStore, QsaParams, qsa_select, weights::plan. Serving: Qwen4ExpServingFactory, Qwen4ExpBackend, BatchedScorer (kld_eval::ChunkScoredForward), mtp_sidecar. The serving factory registers itself via `hipfire_runtime::register_serving_factory!`; hipfire-archs only links the crate (`use hipfire_arch_qwen4exp as _;`) so the registration is not dropped. hipfire-serving-core's `batch_executor.rs` drives it through `ServingBackend::batch_backend` (arch 26) and it has no Cargo or source reference to this crate, nor does the daemon. hipfire-arch-specs registers only the `-spec` crate. Examples and tests here are the runnable entry points.

**Depends on:** `hipfire-kvquant`, `hipfire-arch-api`, `hipfire-arch-qwen4exp-spec`, `hipfire-runtime`, `hipfire-rdna (deltanet feature)`, `hipfire-state`, `hipfire-quant-format`, `hipfire-steer`, `hipfire-lora-hfq`, `hipfire-primitives`, `hipfire-model (regular dependency, used by examples)`

**Used by:** `hipfire-archs` (link edge), `hipfire-rdna (dev-dependency; examples/parity_qwen4exp_kernels.rs uses the CPU modules as oracle)`. The `-spec` crate, hipfire-arch-specs and hipfire-train depend only on `hipfire-arch-qwen4exp-spec`, not on this crate.

**Design intent**

lib.rs says config parsing, weights and forward were first 'not yet' and are now present. The Cargo comment says the GDN layer drives hipfire-rdna kernels directly rather than threading a flag through qwen35's driver (8 gated_norm_f32 call sites on shipping hot paths), so Qwen4Exp deliberately duplicates the qwen35 GDN plumbing. Spec/serving split follows the arch-api pattern; hipfire-runtime does not depend on this crate (stated in Cargo.toml).

**Possible duplication**

- GatedDeltaNet decode and gated RMSNorm; also in hipfire-arch-qwen4exp/src/gdn.rs and hc.rs gated_rmsnorm_sigmoid vs hipfire-rdna/src/dispatch/gated.rs gated_norm_f32 and gdn_decode_prep_f32 in dispatch/fused.rs; qwen35 uses the same rdna kernels (checked: both call the same rdna kernels; Cargo.toml says duplicating the GDN driver is deliberate, and the CPU gated norm in hc.rs is a reference oracle for the rdna kernel, used by hipfire-rdna/examples/parity_qwen4exp_kernels.rs.)
- RoPE inv_freq/cos_sin; also in hipfire-arch-qwen4exp/src/rope.rs vs hipfire-arch-qwen35/src/qwen35/loading.rs rope_cs_halfsplit_bf16 (checked: same purpose, different output dtype and layout; not shared code.)
- Top-k selection; also in hipfire-arch-qwen4exp/src/qsa.rs topk_by_threshold vs hipfire-runtime/src/calibration.rs topk_logits / ddtree.rs topk_from_logits (checked: threshold-based selection, a different rule; its CPU oracle role is referenced in hipfire-rdna/src/dispatch/deepseek4.rs.)
- MTP head; also in hipfire-arch-qwen4exp/src/mtp.rs and mtp_gpu.rs vs hipfire-arch-qwen35/src/mtp_head.rs (checked: different architectures; the qwen4exp head is CPU plus mtp_gpu.rs and shape-inferred, the qwen35 one is separate.)
- Prime / n-gram hash layout; also in hipfire-arch-qwen4exp-spec/src/lib.rs nth_prime_after and ngram_head_layout vs hipfire-arch-qwen4exp/src/ngram.rs NgramHasher (checked: not duplication; the spec crate owns layout and primes, the serving crate re-exports them and does the hashing.)

**Legacy or possibly dead**

- lib.rs doc still says the crate is 'Config parsing is in place; weights and the forward pass are not yet' which conflicts with the existence of trunk_gpu, prefill_gpu and serving.rs; the doc is stale (confirmed lib.rs line 8-9).
- mtp.rs is explicitly unverified (shape-inferred); upstream drops mtp.* weights on load.
- The lib.rs doc points to docs/plans/2026-08-29-qwen4exp-flash-next-scope.md for the staged plan; that plan file exists in docs/plans/.

**Documentation gaps**

- lib.rs crate doc is out of date (says weights and forward pass are not yet implemented).
- No doc describes the current vs planned split for serving.rs.
- No nested AGENTS.md exists in this crate.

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
- Stale in-code docs: qwen4exp lib.rs 'weights and forward not yet'; qwen35-vl lib.rs claims dependence on hipfire-arch-qwen35 that is absent in Cargo.toml; qwen35-vl docs reference daemon.rs/infer_vl.rs, and infer_vl exists only as a hipfire-runtime example (verified).
