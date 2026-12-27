# Other model architectures

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These 28 units are 14 arch families, each split into a serving crate (hipfire-arch-<family>, depends on hipfire-runtime/hipfire-rdna/hipfire-dispatch and implements the Architecture or ServingBackend traits with GPU forward passes, calibration, and examples) and a lean offline spec crate (hipfire-arch-<family>-spec, depends only on hipfire-arch-api, holds ArchId identity and the Ingest quant-policy so the quantizer can link it without the GPU stack). The spec/runtime pairing is a deliberate boundary: both share an ArchId and the registry (hipfire-arch-specs / hipfire-serving-core) merges them. The spec crates are near-identical boilerplate, which is by design: hipfire-arch-template-spec exists as a copy-paste starting point.

Serving crates are of two shapes. Full families (deepseek4, lfm2moe, zaya, nemotron, gemma4, gemma3, minimax, embeddinggemma) carry their own forward pass and examples. Thin composition crates (idefics3 over llama + gemma3-vl; dots-ocr over qwen2; llama as a re-export of hipfire-runtime::llama; cohere2 as mostly a calibration adapter) reuse other families. Gemma3 is the backbone for embeddinggemma, gemma3-vl and idefics3-era code. Confidence is medium overall: I read module trees, lib.rs headers, Cargo.toml and reverse dependencies, but did not read the forward or calibration bodies line by line.

## Units

- [`crates/hipfire-arch-deepseek4`](#crateshipfire-arch-deepseek4)
- [`crates/hipfire-arch-deepseek4-spec`](#crateshipfire-arch-deepseek4-spec)
- [`crates/hipfire-arch-lfm2moe`](#crateshipfire-arch-lfm2moe)
- [`crates/hipfire-arch-lfm2moe-spec`](#crateshipfire-arch-lfm2moe-spec)
- [`crates/hipfire-arch-zaya`](#crateshipfire-arch-zaya)
- [`crates/hipfire-arch-zaya-spec`](#crateshipfire-arch-zaya-spec)
- [`crates/hipfire-arch-embeddinggemma`](#crateshipfire-arch-embeddinggemma)
- [`crates/hipfire-arch-embeddinggemma-spec`](#crateshipfire-arch-embeddinggemma-spec)
- [`crates/hipfire-arch-nemotron`](#crateshipfire-arch-nemotron)
- [`crates/hipfire-arch-nemotron-spec`](#crateshipfire-arch-nemotron-spec)
- [`crates/hipfire-arch-gemma4`](#crateshipfire-arch-gemma4)
- [`crates/hipfire-arch-gemma4-spec`](#crateshipfire-arch-gemma4-spec)
- [`crates/hipfire-arch-gemma3`](#crateshipfire-arch-gemma3)
- [`crates/hipfire-arch-gemma3-spec`](#crateshipfire-arch-gemma3-spec)
- [`crates/hipfire-arch-gemma3-vl`](#crateshipfire-arch-gemma3-vl)
- [`crates/hipfire-arch-gemma3-vl-spec`](#crateshipfire-arch-gemma3-vl-spec)
- [`crates/hipfire-arch-dots-ocr`](#crateshipfire-arch-dots-ocr)
- [`crates/hipfire-arch-dots-ocr-spec`](#crateshipfire-arch-dots-ocr-spec)
- [`crates/hipfire-arch-minimax`](#crateshipfire-arch-minimax)
- [`crates/hipfire-arch-minimax-spec`](#crateshipfire-arch-minimax-spec)
- [`crates/hipfire-arch-cohere2`](#crateshipfire-arch-cohere2)
- [`crates/hipfire-arch-cohere2-spec`](#crateshipfire-arch-cohere2-spec)
- [`crates/hipfire-arch-llama`](#crateshipfire-arch-llama)
- [`crates/hipfire-arch-llama-spec`](#crateshipfire-arch-llama-spec)
- [`crates/hipfire-arch-qwen2`](#crateshipfire-arch-qwen2)
- [`crates/hipfire-arch-qwen2-spec`](#crateshipfire-arch-qwen2-spec)
- [`crates/hipfire-arch-idefics3`](#crateshipfire-arch-idefics3)
- [`crates/hipfire-arch-idefics3-spec`](#crateshipfire-arch-idefics3-spec)

## crates/hipfire-arch-deepseek4

*size: 16592 (src+examples); verified against the code*

Serving/runtime crate for DeepSeek V4 Flash (arch_id 9). Implements hybrid attention+MoE with Hyper-Connections (4 residual streams, Sinkhorn mixing), a compressed-KV indexer, tail-only RoPE, DSML tool-call parsing, grammar-constrained sampling, and speculative decode. Largest unit in this group.

**Key modules**

- `crates/hipfire-arch-deepseek4/src/forward.rs`: 9.4k-line forward pass (Hyper-Connections, indexer, MoE). Dominant file in the crate.
- `crates/hipfire-arch-deepseek4/src/arch.rs`: Architecture trait impl (DeepseekV4), config and weight load, ~1.6k lines.
- `crates/hipfire-arch-deepseek4/src/deepseek4.rs`: Model/state types and public re-exports.
- `crates/hipfire-arch-deepseek4/src/grammar.rs`: Grammar-constrained decoding (1.2k lines).
- `crates/hipfire-arch-deepseek4/src/dsml.rs`: DSML tool-call parser/serializer.
- `crates/hipfire-arch-deepseek4/src/spec_decode.rs`: Speculative decode integration.
- `crates/hipfire-arch-deepseek4/src/sampling.rs`: Sampler.
- `crates/hipfire-arch-deepseek4/src/kld.rs`: KLD evaluation hook.

**Usage and entry points**

Library crate; `DeepseekV4` implements `Architecture` (`arch_id() == 9`). It is not dispatched through a registry object: `crates/hipfire-serving-core/src/load.rs` loads it into loose resident slots (`deepseek4_weights`/`deepseek4_config`/`deepseek4_state`/`deepseek4_pbs` on the model struct) and `crates/hipfire-serving-core/src/generate_arch.rs` calls `forward::*`, `sampling::{Xorshift, sample_token}`, `grammar::{ToolSchema, Matcher}`, `dsml::*` and `spec_decode::logits_argmax` directly (chat, tool calls, grammar-masked sampling). The daemon's calibrate handler (`crates/hipfire-daemon/src/handlers/calibrate.rs`) wraps it as `kld::DeepseekV4KldForward`. Examples: `deepseek4_chat` (interactive chat with the DeepSeek template, MTP speculative decode, `HIPFIRE_DEEPSEEK4_*` env knobs), `ep_deepseek4` (expert-parallel greedy decode across `--tp` GPUs, see `docs/plans/ship6-deepseek4-ep.md`), `dump_hfq_dtypes`. `crates/hipfire-runtime/examples/profile_prefill_deepseek4.rs` and `fixture_golden.rs` use it as a dev-dependency.

**Depends on:** `hipfire-runtime`, `hip-bridge`, `hipfire-rdna`, `hipfire-dispatch` (it does not depend on `hipfire-arch-deepseek4-spec`)

**Used by:** `hipfire-daemon`, `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency only. `hipfire-arch-specs` pulls the `-spec` crate, not this one, and `hipfire-arch-qwen4exp` only mentions it in a Cargo comment.

**Design intent**

Runtime half of the family: `hipfire-arch-deepseek4-spec` holds identity and quant policy (it is consumed through `hipfire-arch-specs`, with no Cargo edge from this crate). `hipfire-runtime` depends on this crate only for dev examples, so the crate can use `hipfire_runtime` without a cycle. GPU kernels live in `hipfire-rdna` (`dispatch/deepseek4.rs`) and `kernels/src/deepseek4_*.hip`. The in-crate `deepseek4.rs` holds `DeepseekV4Config/Weights/State`; `lib.rs` credits antirez/ds4 as the reference implementation.

**Possible duplication**

- MoE top-k bias-aware routing: `deepseek4_moe_topk_bias_aware[_batched]` kernels (`kernels/src/deepseek4_moe_topk_bias_aware*.hip`, dispatched from `hipfire-rdna/src/dispatch/deepseek4.rs`) are DeepSeek-specific (two-score semantics). lfm2moe and minimax reference the same routing family in their forward files; only the glue is per crate (checked at the kernel names, routing math not diffed).
- `rope_yarn_corr_dim` (`forward.rs:4977`) exists only in this crate (matches ds4's function of the same name); no duplicate found (checked)

**Legacy or possibly dead**

- Tail-only RoPE and Hyper-Connections are live: `forward.rs` implements them and `deepseek4.rs` carries `hc_mult`/`hc_sinkhorn_iters`.
- `spec_decode.rs` module doc says it is a skeleton and that `mtp_forward` is a stub (M3 in `docs/plans/deepseek4-mtp-requant-2026-05-20.md`). That is stale: `forward::mtp_forward`, `mtp_forward_ep` and `mtp_forward_batched` exist with real bodies, and `deepseek4_chat` and `hipfire-serving-core/src/generate_arch.rs` call `speculative_decode_step_with_pbs[_grammar]`. The referenced plan file `docs/plans/deepseek4-mtp-requant-2026-05-20.md` is not in the tree.

## crates/hipfire-arch-deepseek4-spec

*size: 661; confidence: high*

Offline identity and Ingest quant-policy for DeepSeek-V4 (arch_id 9). No GPU deps; the quantizer links it. Overrides importance/requires for MLA-compressor tensors.

**Key modules**

- `crates/hipfire-arch-deepseek4-spec/src/lib.rs`: 661 lines: Arch identity, Ingest role/importance/requires overrides, register_arch call.

**Usage and entry points**

Linked by the quantizer and the arch registry (hipfire-arch-specs). No binaries.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-specs`, `quantizer (per workspace)`

**Design intent**

Quantizer-side identity so it can classify tensors without the GPU stack. Its serving sibling (hipfire-arch-deepseek4) declares the same ArchId and the registry merges them.

**Possible duplication**

- Identical Arch+Ingest boilerplate (id, family, role delegating to transformer_role, importance via default_importance, requires); also in All ~14 *-spec crates, e.g. crates/hipfire-arch-lfm2moe-spec/src/lib.rs, crates/hipfire-arch-zaya-spec/src/lib.rs, crates/hipfire-arch-template-spec/src/lib.rs (Intentional template pattern; the repetition is the design, not an accident.)

## crates/hipfire-arch-lfm2moe

*size: 11527 (src+examples); verified against the code*

LFM2.5-8B-A1B (arch_id 11), a hybrid of LIV short-conv mixers (18 layers) and GQA attention (6 layers) with a sigmoid-bias top-4 MoE FFN or dense SwiGLU for early layers. Includes a DFlash speculative drafter path.

**Key modules**

- `crates/hipfire-arch-lfm2moe/src/forward.rs`: 2.2k-line forward pass (free functions decode_step, decode_step_capture).
- `crates/hipfire-arch-lfm2moe/src/lfm2moe.rs`: State and weights types (Lfm2MoeState, Lfm2MoeWeights).
- `crates/hipfire-arch-lfm2moe/src/config.rs`: Lfm2MoeConfig and MixerKind parsing from layer_types.
- `crates/hipfire-arch-lfm2moe/src/dflash.rs`: DFlash drafter support (888 lines).
- `crates/hipfire-arch-lfm2moe/src/calibration.rs`: Calibration hook.
- `crates/hipfire-arch-lfm2moe/src/arch.rs`: Lfm2Backend Architecture impl.

**Usage and entry points**

Library crate. `Lfm2Backend` (`src/arch.rs`) implements `SimpleAr` + `ServingBackend`, not `Architecture`, and the only user is the `seam_generate` example; the daemon does not construct it. Serving goes through loose `lfm2moe_config`/`lfm2moe_weights`/`lfm2moe_state` slots in `hipfire-serving-core` (`load.rs` calls `Lfm2MoeConfig::from_hfq` and `Lfm2MoeWeights::load`; `lfm2_prefill.rs` and `hipfire-daemon/src/handlers/diag.rs` call `forward::decode_step`). The arch.rs module doc says DFlash and CASK are not yet on the seam. DFlash load and contract checks (`validate_dflash_contract`, `Lfm2DflashTargetSnapshot`) are called from `load.rs`. The daemon calibrate handler (`handlers/calibrate.rs`) uses `calibration::Lfm2MoeCalibBackend` and `kld::Lfm2MoeKldForward`. 13 examples: infer_lfm2moe, seam_generate, kld_logits, graph_parity_lfm2moe, prefill_parity_lfm2moe, dump_lfm2moe_hidden_states, and 7 `lfm2_dflash_*` eval/fit/teacher tools. `assets/chat_template.jinja` ships the chat template.

**Depends on:** `hipfire-arch-lfm2moe-spec`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`

**Used by:** `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Serving crate with a spec split. `lib.rs` documents that routing reuses `deepseek4_moe_topk_bias_aware` and the only new kernel is `conv1d_gated_decode_f32` for the LIV short-conv layers. Forward is free functions (`decode_step`, `decode_step_capture`, `decode_step_with_graph`, batched `prefill_batch*`). The `deltanet` feature is default and only forwards to `hipfire-rdna`/`hipfire-runtime`.

**Possible duplication**

- Forward-pass structure (decode_step free functions, state/weights split) mirrors hipfire-arch-minimax; also in crates/hipfire-arch-minimax/src/forward.rs (checked: stated as intentional in the lib.rs doc; the mixers differ, LIV conv plus GQA here against attention-only in minimax)
- Sigmoid-bias top-k MoE routing; also in crates/hipfire-arch-minimax/src/forward.rs and crates/hipfire-arch-deepseek4/src/forward.rs (checked at the kernel level: all call the deepseek4_moe_topk_bias_aware kernels; routing glue is per crate)

**Legacy or possibly dead**

- `NEXT-STEPS.md` is stale: it says prefill is per-token and DFlash is out of scope, but `forward.rs` has batched `prefill_batch*` and `dflash.rs` exists. Last touched 2026-06-15.
- `lib.rs` doc lists only the kernels of the original port; the MQ6 expert path and DFlash are not mentioned there.
- Large fit/eval examples (lfm2_dflash_fit_norm.rs 1.8k lines, fit_down, fit_fc) look like one-off DFlash drafter-fitting tools; not traced for current use.

## crates/hipfire-arch-lfm2moe-spec

*size: 284; confidence: high*

Offline identity and Ingest policy for LFM2.5 (arch_id 11, dense and MoE). Uses the shared transformer prior, which covers the short-conv mixer.

**Key modules**

- `crates/hipfire-arch-lfm2moe-spec/src/lib.rs`: 284 lines of identity and Ingest policy.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-specs`, `hipfire-arch-lfm2moe`

**Design intent**

Quantizer-side identity so LFM2.5 can be classified offline.

**Possible duplication**

- Same Arch+Ingest boilerplate as other spec crates; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-zaya

*size: 9012 (src+examples); verified against the code*

Zyphra ZAYA1 (arch_id 16): uniform hybrid blocks of CCA attention plus EDA/MoD-routed MoE, joined by learned fp32 residual rescaling. Has an f32 CPU reference path, a GPU path, a resident calibration collector, and a source-layout adapter for the family-neutral layer-stream calibration engine (the engine itself lives in `hipfire-runtime`).

**Key modules**

- `crates/hipfire-arch-zaya/src/gpu.rs`: 3.6k-line GPU forward path.
- `crates/hipfire-arch-zaya/src/calibration_stream.rs`: 2.4k-line ZAYA adapter (`ZayaCalibrationAdapter`, `ZayaStreamedCalibrationLayer`) for the layer-stream engine in `hipfire_runtime::calibration::{stream,layer_stream}`; registered with `hipfire_runtime::register_calibration_adapter!`. The boundary row between layers is widened to carry the EDA router state, so resume works.
- `crates/hipfire-arch-zaya/src/lib.rs`: 627 lines; module root with `ZayaConfig`, `HalfLayerKind` (even half-layer = attention, odd = MoE) and the layout doc comment. Its "Z0 ... later loop iterations" wording is stale; the GPU path, loader and serving impl exist.
- `crates/hipfire-arch-zaya/src/cpu.rs`: CPU reference path (565 lines).
- `crates/hipfire-arch-zaya/src/ingest.rs`: Offline safetensors to canonical ZAYA1 name remap (80 raw half-layers to 40 blocks); the only part `hipfire-coexistence` calls (379 lines).
- `crates/hipfire-arch-zaya/src/weights.rs`: Weight loader (257 lines).
- `crates/hipfire-arch-zaya/src/arch.rs`: `ZayaModel` with `SimpleAr` + `ServingBackend` impls (no `Architecture` impl), 134 lines.
- `crates/hipfire-arch-zaya/src/calibration.rs`: Calibration glue (130 lines).

**Usage and entry points**

`hipfire-serving-core` loads it in `load.rs` (`ZayaConfig::from_json`, `ZayaModel::from_hfq`) into the `zaya_backend` slot, and `tiny_harness.rs` drives `zaya::calibration::collect_calibration_artifacts`; `hipfire-runtime/examples/collect_artifacts.rs` does the same. Examples: generate (SimpleAr greedy smoke), eval (coherence over prompts), kld (bf16 vs quantized candidates), bench, tok_time, gpu_golden and cpu_golden (cosine vs golden hidden states).

**Depends on:** `hipfire-arch-zaya-spec`, `hipfire-mixer`, `hipfire-model`, `hipfire-primitives`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`, `hipfire-kvquant`

**Used by:** `hipfire-coexistence` (only `ingest`), `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency. `hipfire-arch-specs` depends on `hipfire-arch-zaya-spec`, not this crate.

**Design intent**

Runtime half of the family. `hipfire-mixer` and `hipfire-primitives` are in Cargo.toml but no `hipfire_mixer`/`hipfire_primitives` path appears in `src/` or `examples/`, so they look like unused dependencies. `hipfire-kvquant` is used once (`lowrank::jacobi_eig` in `gpu.rs`). `hipfire-coexistence` depends on the crate only for `ingest` (name remap, `ZAYA_ARCH_ID`) in its safetensors import/export, which fits the offline-tooling rule; the daemon-free calibration CLI reaches the adapter through the runtime registry.

**Possible duplication**

- calibration_stream.rs is a per-family adapter, not an engine; also in crates/hipfire-arch-gemma4/src/calibration_stream.rs, crates/hipfire-arch-gemma3/src/calibration_stream.rs, crates/hipfire-arch-cohere2/src/calibration_stream.rs (checked: each implements `CalibrationEmbedding`/`CalibrationLayer`/`CalibrationFinalizer`/`CalibrationFamilyAdapter` against the shared engine and registers via `register_calibration_adapter!`; the per-family layer math differs, so the shared part is already factored into hipfire-runtime)
- Calibration module exists per arch; also in crates/hipfire-arch-zaya/src/calibration.rs, crates/hipfire-arch-minimax/src/calibration.rs, crates/hipfire-arch-lfm2moe/src/calibration.rs, crates/hipfire-arch-embeddinggemma/src/calibration.rs (checked for zaya and lfm2moe: each builds a capture-name map for its own weight structs and feeds `hipfire_runtime::calibration`; not the same code)

**Legacy or possibly dead**

- `lib.rs` and `cpu.rs` say the upstream source is vendored at `third_party/zyphra-transformers`; that directory does not exist in the tree (`third_party/` holds only `transformers-qwen4_exp`).

## crates/hipfire-arch-zaya-spec

*size: 542; confidence: high*

Offline identity and Ingest policy for ZAYA1 (arch_id 16).

**Key modules**

- `crates/hipfire-arch-zaya-spec/src/lib.rs`: 542 lines of identity and Ingest policy.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-zaya`, `hipfire-arch-specs`

**Design intent**

Offline classification for ZAYA tensors.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-embeddinggemma

*size: 7889 (src+examples); verified against the code*

Text-embedding encoder (arch_id 19): bidirectional Gemma-3 backbone with mean pooling and Matryoshka Dense heads, L2-normalised output. Serves pooled embeddings, not logits.

**Key modules**

- `crates/hipfire-arch-embeddinggemma/src/npu_opus.rs`: 4k-line `NpuOpusProjector`, a `LinearProjector` that runs resident attention/FFN stages on the XDNA NPU through `hipfire-xdna` (Linux only, `cfg(target_os = "linux")`). Largest file in the crate.
- `crates/hipfire-arch-embeddinggemma/src/forward.rs`: 948-line encoder forward with bidirectional masked attention; reuses `hipfire_arch_gemma3::forward::embed_token` and the gemma3 backbone. Public: `embed_forward`, `embed_forward_with_projector`, `embed_batch_forward_with_projector`, `LinearProjector`/`GpuLinearProjector`.
- `crates/hipfire-arch-embeddinggemma/src/config.rs`: Config and PoolingMode/DenseHead types.
- `crates/hipfire-arch-embeddinggemma/src/weights.rs`: `EmbeddingGemmaWeights`; wraps `hipfire_arch_gemma3` weight loading and adds the dense heads.
- `crates/hipfire-arch-embeddinggemma/src/calibration.rs`: Calibration collection, used by `hipfire-runtime/examples/collect_artifacts.rs`.

**Usage and entry points**

Library crate with no `Architecture`/`ServingBackend` impl. `hipfire-serving-core` loads it (`load.rs`, `EmbeddingGemmaState` in `model.rs`, `pooling::embed_batch_embeddinggemma`); `hipfire-daemon` serves `DaemonRequest::Embed` (and rerank) from it, which `hipfire-server` exposes as `POST /v1/embeddings` and `POST /v1/rerank`. The NPU projector is created in `load_embeddinggemma_npu_projector` (`load.rs`) and is enabled by `HIPFIRE_EMBED_RESIDENT_LAYER` (default: only when the artifact's storage requires the NPU), with `HIPFIRE_EMBED_NPU_BATCH` and `HIPFIRE_EMBED_NPU_CACHE` as knobs (read directly from env there). Examples: embed_e2e, embed_e2e_npu_opus, quality_compare, npu_opus_hfp_verify, npu_opus_shared_verify, npu_resident_ffn_verify_egemma.

**Depends on:** `hipfire-arch-gemma3`, `hipfire-runtime`, `hipfire-rdna`, `hip-bridge`, `hipfire-xdna` (Linux only); `hipfire-primitives` is a dev-dependency. No Cargo edge to `hipfire-arch-embeddinggemma-spec`.

**Used by:** `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency (`examples/collect_artifacts.rs`). `hipfire-arch-specs` pulls the `-spec` crate, not this one.

**Design intent**

Gemma-3 encoder with three deltas (bidirectional attention, mean pooling, Matryoshka Dense heads plus L2 norm). Depends on the gemma3 crate for the shared backbone. The `lib.rs` and Cargo.toml "Phase 1 ... Phase 2 follow-on" notes are stale: weights, forward, the serving seam and the NPU path all exist.

**Possible duplication**

- rope_base_for_layer(layer_idx) per-layer RoPE base; also in crates/hipfire-arch-gemma3/src/config.rs:89 and crates/hipfire-arch-embeddinggemma/src/config.rs:117 (checked: `is_global_layer` and `rope_base_for_layer` are line-for-line identical, but one lives on `Gemma3Config` and the other on `EmbeddingGemmaConfig`, so it is a real, small duplicate)

**Legacy or possibly dead**

- The npu_opus_* / npu_resident_* verify examples are NPU bring-up checks. The NPU path itself is wired into serving (`npu_projector`), so it is not dead.

## crates/hipfire-arch-embeddinggemma-spec

*size: 115; confidence: high*

Offline identity and Ingest policy for embeddinggemma (arch_id 19).

**Key modules**

- `crates/hipfire-arch-embeddinggemma-spec/src/lib.rs`: 115 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-embeddinggemma`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-nemotron

*size: 7668 (src+examples); verified against the code*

nemotron_h (arch_id 14) and Mamba-2 (arch_id 15) hybrid: flat residual blocks of Mamba-2 SSM (M), GQA attention (*), dense ReLU2 MLP (-), or routed MoE (E), selected by hybrid_override_pattern. Includes CPU `ssd_chunked` and, in `hipfire-rdna`, GPU chunk-scan kernels that only the examples in this crate call.

**Key modules**

- `crates/hipfire-arch-nemotron/src/model.rs`: 772-line model assembly.
- `crates/hipfire-arch-nemotron/src/lib.rs`: 773 lines; config and block taxonomy.
- `crates/hipfire-arch-nemotron/src/block_gpu.rs`: GPU per-block forward (551 lines).
- `crates/hipfire-arch-nemotron/src/ssd.rs`: Mamba-2 SSD chunk scan (415 lines).
- `crates/hipfire-arch-nemotron/src/moe.rs`: Routed MoE FFN (333 lines).
- `crates/hipfire-arch-nemotron/src/loader.rs`: Weight loader (301 lines).
- `crates/hipfire-arch-nemotron/src/attn.rs`: GQA attention mixer.
- `crates/hipfire-arch-nemotron/src/mlp.rs`: Dense MLP.

**Usage and entry points**

`NemotronModel` (`src/model.rs`) implements `SimpleAr` + `ServingBackend` in `src/arch.rs` (no `Architecture` impl; `ServingBackend::arch_id` returns `ARCH_ID_NEMOTRON_H`). `hipfire-serving-core/src/load.rs` loads both arch 14 and arch 15 (`ARCH_ID_MAMBA2`) into the `nemotron_backend` slot; the daemon names it in `handlers/lifecycle.rs`, `diag.rs` and `calibrate.rs` (KLD via `kld.rs`, built on `hipfire-kld`). 24 examples, almost all GPU-vs-CPU parity tests and benches (test_block_gpu, test_model_gpu, test_ssd_chunk_gpu, test_ssd_chunk_wmma_gpu, bench_ssd_chunk_wmma, bench_prefill_hfq_gpu, test_moe_gpu, bisect_nano4b).

**Depends on:** `hipfire-arch-nemotron-spec`, `hipfire-mixer`, `hipfire-model`, `hipfire-primitives`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`, `hipfire-kld`

**Used by:** `hipfire-daemon`, `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency. `hipfire-arch-specs` pulls `hipfire-arch-nemotron-spec`, not this crate.

**Design intent**

One runtime crate for both nemotron_h (14) and pure Mamba-2 (15), since they share block taxonomy and SSD code; the spec crate carries both ids. `lib.rs` uses `hipfire_mixer::{MixerKind, MixerProfile}` for its taxonomy; zaya declares `hipfire-mixer` but does not use it, so nemotron is the actual consumer here. Per-block GPU math is in `block_gpu.rs`, which calls `gpu.mamba2_ssd_decode_*` and `mamba2_ssd_seq_*` (f32 or Q8 state).

**Possible duplication**

- Mamba-2 SSD chunk scan has plain (`mamba2_ssd_chunk_f32`) and WMMA (`mamba2_ssd_chunk_wmma`) GPU variants plus the CPU `ssd_chunked` reference in `src/ssd.rs`; also in examples test_ssd_chunk_gpu.rs vs test_ssd_chunk_wmma_gpu.rs (checked: they are a reference, a floor kernel and a WMMA kernel, validated against each other; nothing in this crate's `src/` calls either chunk kernel, `block_gpu.rs` prefill uses `mamba2_ssd_seq_*`. Whether another crate calls them was not found by grep)

**Legacy or possibly dead**

- `lib.rs` doc comment and the Cargo.toml description say "N0 ... config + block taxonomy only"; stale, since the loader, blocks, model, serving seam and calibration exist.
- Many numbered bring-up examples (bisect_nano4b, gemv_probe, hfq_vs_f32) look like one-off debugging.

## crates/hipfire-arch-nemotron-spec

*size: 551; confidence: high*

Offline identity and Ingest policy for Nemotron-H (14) and Mamba-2 (15).

**Key modules**

- `crates/hipfire-arch-nemotron-spec/src/lib.rs`: 551 lines; two identities in one crate.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-nemotron`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity for both SSM families.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-gemma4

*size: 5696 (src+examples); verified against the code*

Gemma 4 text runtime (arch_id 24, dense text path). Config, weights, a reference and a lowered forward, a `ServingFactory`, and a source-layout adapter for the layer-stream calibration engine. The "phase-gated; serving registration lands later" wording in `lib.rs` is stale: the serving factory is registered.

**Key modules**

- `crates/hipfire-arch-gemma4/src/forward.rs`: 1988-line forward pass.
- `crates/hipfire-arch-gemma4/src/calibration_stream.rs`: 1.2k-line Gemma 4 adapter for the family-neutral layer-stream engine in hipfire-runtime (registered with `register_calibration_adapter!`), not an engine.
- `crates/hipfire-arch-gemma4/src/arch.rs`: `Gemma4` (`Architecture`, arch_id 24), `Gemma4Backend` (`SimpleAr` + `ServingBackend`), `Gemma4ServingFactory` registered via `hipfire_runtime::register_serving_factory!`, and the `generation_eos_ids_from_hfq` helper (407 lines). `HIPFIRE_GEMMA4_MAX_SEQ` (default 2048) is read directly from env in the factory.
- `crates/hipfire-arch-gemma4/src/config.rs`: Gemma4Config and per-layer plan (460 lines).
- `crates/hipfire-arch-gemma4/src/weights.rs`: Weight loader (458 lines).

**Usage and entry points**

The daemon path is `hipfire_runtime::arch::serving_factory(arch_id)` in `hipfire-serving-core/src/load.rs`, which finds `GEMMA4_SERVING_FACTORY` (inventory registration). `hipfire-archs` force-links the crate (`use hipfire_arch_gemma4 as _`) so the registration survives. `hipfire-serving-core/src/tiny_harness.rs` drives `Gemma4::config_from_hfq`, `load_dense_weights`, `lower_dense_forward` and `forward_step` directly. Examples (parity/capture tools): parity_layer_transitions, dense_reference_lowered_parity, parity_bf16_linear_rocblas, bf16_capture, gemma4_capture.

**Depends on:** `hipfire-runtime`, `hipfire-model`, `hipfire-rdna`, `hipfire-dispatch`, `hip-bridge` (no Cargo edge to `hipfire-arch-gemma4-spec`, and none to `hipfire-arch-gemma3`)

**Used by:** `hipfire-archs`, `hipfire-serving-core`, `hipfire-coexistence` (Cargo edge only; no source file in coexistence references `hipfire_arch_gemma4`), and `hipfire-runtime` as a dev-dependency. `hipfire-arch-specs` pulls the `-spec` crate, not this one.

**Design intent**

Serving crate; the spec half is `hipfire-arch-gemma4-spec`. The coexistence dependency is a Cargo edge with no code use, so it neither breaks nor exercises the offline-tooling rule; whether it keeps the calibration adapter linked into `hipfire-coexistence calibrate` was not verified (that file explicitly force-links only gemma3 and qwen35).

**Possible duplication**

- Gemma-family config and forward structure; also in crates/hipfire-arch-gemma3/src/config.rs and crates/hipfire-arch-gemma3/src/forward.rs (checked: gemma4 does not import gemma3 at all, only a comment mentions it, so the two forwards are independent implementations; line-level overlap not diffed)
- calibration_stream.rs; also in crates/hipfire-arch-gemma3/src/calibration_stream.rs and crates/hipfire-arch-zaya/src/calibration_stream.rs (checked: per-family adapters over the shared hipfire-runtime layer-stream engine, not copies of an engine)

**Legacy or possibly dead**

- `lib.rs` phase-gating doc ("Phase 2 contributes the core tensor layout ... serving registration land only at later frozen gates") is stale: forward, serving factory and calibration adapter are present.

## crates/hipfire-arch-gemma4-spec

*size: 553; confidence: high*

Offline Gemma 4 identity, ingest policy, and deterministic toy fixtures (arch_id 24). Standard, text and unified wrapper names resolve to one identity.

**Key modules**

- `crates/hipfire-arch-gemma4-spec/src/lib.rs`: 553 lines; identity, Ingest, and toy fixtures.

**Usage and entry points**

Quantizer and arch registry; tests use the toy fixtures.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-gemma4`, `hipfire-arch-specs`

**Design intent**

Offline identity for Gemma 4.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-gemma3

*size: 5532 (src+examples); confidence: high*

Gemma3 text decoder (arch_id 12): GQA, per-head QK-norm, four norms per layer, GeGLU, dual-theta sliding-window attention. Also the shared backbone for embeddinggemma, gemma3-vl and idefics3-era code. Has a DSpark speculative-decode impl and calibration.

**Key modules**

- `crates/hipfire-arch-gemma3/src/forward.rs`: 1.4k-line forward pass.
- `crates/hipfire-arch-gemma3/src/calibration_stream.rs`: 1.1k-line streamed calibration.
- `crates/hipfire-arch-gemma3/src/calibration.rs`: 616-line calibration glue.
- `crates/hipfire-arch-gemma3/src/config.rs`: Gemma3Config, config_from_hfq and config_from_metadata_json, rope_base_for_layer.
- `crates/hipfire-arch-gemma3/src/spec_impl.rs`: Speculative decode (DSpark) impl (400 lines).
- `crates/hipfire-arch-gemma3/src/weights.rs`: load_weights and load_weights_prefixed (prefixed form used by VL).
- `crates/hipfire-arch-gemma3/src/arch.rs`: Gemma3 and Gemma3Backend.

**Usage and entry points**

Architecture trait via registry; examples infer_gemma3, spec_parity, dspark_labels_gemma3, load_calibration_layer_gemma3.

**Depends on:** `hipfire-arch-gemma3-spec`, `hipfire-runtime`, `hipfire-model`, `hipfire-specdecode-dspark`, `hipfire-dispatch`, `hipfire-rdna`, `hipfire-steer`, `hipfire-hneurons`

**Used by:** `hipfire-arch-embeddinggemma`, `hipfire-arch-gemma3-vl`, `hipfire-arch-idefics3`, `hipfire-arch-specs`, `hipfire-coexistence`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Backbone crate for the Gemma family: the VL, embedding and idefics paths reuse its decoder rather than copying it.

**Possible duplication**

- rope_base_for_layer; also in crates/hipfire-arch-embeddinggemma/src/config.rs:117 (Same method name and purpose in two crates.)

## crates/hipfire-arch-gemma3-spec

*size: 275; confidence: high*

Offline identity and Ingest policy for Gemma-3 (arch_id 12).

**Key modules**

- `crates/hipfire-arch-gemma3-spec/src/lib.rs`: 275 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-gemma3`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-gemma3-vl

*size: 1975 (src+examples); confidence: high*

Gemma3 multimodal (arch_id 13): SigLIP vision tower, multimodal projector (avg-pool then norm then projection), and splice of image embeddings into the gemma3 text decoder.

**Key modules**

- `crates/hipfire-arch-gemma3-vl/src/arch.rs`: Gemma3VlBackend (496 lines).
- `crates/hipfire-arch-gemma3-vl/src/forward.rs`: vision_forward (303 lines).
- `crates/hipfire-arch-gemma3-vl/src/vision.rs`: SigLIP weights (248 lines); also re-exported as the shared tower for idefics3.
- `crates/hipfire-arch-gemma3-vl/src/projector.rs`: Multimodal projector (174 lines).
- `crates/hipfire-arch-gemma3-vl/src/image.rs`: Preprocess and patchify (142 lines).
- `crates/hipfire-arch-gemma3-vl/src/loader.rs`: load_vl and LoadedVl.
- `crates/hipfire-arch-gemma3-vl/src/config.rs`: Gemma3VlConfig and SigLipConfig.

**Usage and entry points**

Architecture trait via registry. No binaries; example infer_gemma3_vl.rs.

**Depends on:** `hipfire-arch-gemma3-vl-spec`, `hipfire-arch-gemma3`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`

**Used by:** `hipfire-arch-idefics3`, `hipfire-arch-specs`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Vision-language split: SigLIP plus projector here, text decoder in gemma3. The doc comment (V1) says 'config only', which is stale.

**Possible duplication**

- preprocess_image and preprocess_image_bytes (image decode and resize); also in crates/hipfire-arch-gemma3-vl/src/image.rs:23 and crates/hipfire-arch-dots-ocr/src/image.rs:381 and :390, and crates/hipfire-arch-idefics3/src/image.rs (Lanczos tiling) (Three image pipelines with similar names and different outputs (Vec<f32> vs PreprocessedImage).)
- vision_forward (ViT encoder forward); also in crates/hipfire-arch-gemma3-vl/src/forward.rs:115 and crates/hipfire-arch-dots-ocr/src/dots_ocr.rs:972 and crates/hipfire-arch-qwen35-vl/src/qwen35_vl.rs:585 (Module doc says the SigLIP forward reuses qwen35-vl vision kernels. Dots-ocr has its own 42-block tower.)

## crates/hipfire-arch-gemma3-vl-spec

*size: 389; confidence: high*

Offline identity and Ingest policy for the Gemma-3 multimodal family (arch_id 13). SigLIP tensors fall through to the generic roles.

**Key modules**

- `crates/hipfire-arch-gemma3-vl-spec/src/lib.rs`: 389 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-gemma3-vl`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-dots-ocr

*size: 4142 (src+examples); confidence: high*

dots.ocr layout-analysis VLM (arch_id 8). Text side delegates to hipfire-arch-qwen2. Owns the 42-block DotsVisionTransformer, image preprocessing and vision-specific RoPE.

**Key modules**

- `crates/hipfire-arch-dots-ocr/src/dots_ocr.rs`: 1.76k lines: vision tower and vision_forward.
- `crates/hipfire-arch-dots-ocr/src/image.rs`: 739-line image preprocessing.
- `crates/hipfire-arch-dots-ocr/src/rope.rs`: Vision RoPE (375 lines).
- `crates/hipfire-arch-dots-ocr/src/arch.rs`: DotsOcr Architecture impl (169 lines), text path delegates to qwen2.

**Usage and entry points**

Architecture trait via registry; examples ocr_e2e, infer_dots_ocr, dump_proj_weight. README.md present.

**Depends on:** `hipfire-arch-dots-ocr-spec`, `hipfire-arch-qwen2`, `hipfire-runtime`, `hipfire-model`, `hipfire-rdna`

**Used by:** `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Text-decoder reuse of qwen2 plus a custom vision tower is the intended split.

**Possible duplication**

- Image preprocessing; also in crates/hipfire-arch-gemma3-vl/src/image.rs and crates/hipfire-arch-idefics3/src/image.rs (Three separate pipelines.)
- vision_forward; also in crates/hipfire-arch-gemma3-vl/src/forward.rs (Two ViT forwards.)

## crates/hipfire-arch-dots-ocr-spec

*size: 351; confidence: high*

Offline identity and Ingest policy for dots.ocr (arch_id 8). Shared transformer prior.

**Key modules**

- `crates/hipfire-arch-dots-ocr-spec/src/lib.rs`: 351 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-dots-ocr`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-minimax

*size: 3878 (src+examples); verified against the code*

MiniMax-M2 (arch_id 10): Mixtral-style MoE with GQA, per-layer QK-norm, partial rotate_half RoPE, and sigmoid+bias 256-expert top-k routing with no shared expert.

**Key modules**

- `crates/hipfire-arch-minimax/src/forward.rs`: 1.8k-line forward pass.
- `crates/hipfire-arch-minimax/src/minimax.rs`: 1.2k-line model and state types, with re-exports.
- `crates/hipfire-arch-minimax/src/calibration.rs`: Calibration (187 lines).
- `crates/hipfire-arch-minimax/src/kld.rs`: KLD hook (80 lines).
- `crates/hipfire-arch-minimax/src/arch.rs`: `MiniMaxM2` zero-sized marker with an `Architecture` impl (arch_id 10, 65 lines); the forward is deliberately not on the trait.

**Usage and entry points**

`hipfire-serving-core/src/load.rs` calls `MiniMaxM2::config_from_hfq` / `load_weights` and builds `MiniMaxState::new_with_max_seq` into the `minimax_config`/`minimax_weights`/`minimax_state` slots; generation calls the free functions `forward::decode_step`, `decode_step_with_graph` and batched `forward_batch` directly. `forward_ep` backs expert-parallel runs. The daemon's `handlers/calibrate.rs` wraps `kld::MiniMaxKldForward`. Examples: infer_minimax, ep_minimax (expert-parallel greedy decode across `--tp` GPUs), dump_minimax_hidden_states.

**Depends on:** `hipfire-arch-minimax-spec`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`

**Used by:** `hipfire-daemon`, `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency. `hipfire-arch-specs` pulls `hipfire-arch-minimax-spec`, not this crate (which has no Cargo edge to it).

**Design intent**

MoE serving crate with no new kernels (`lib.rs`): reuses qwen35 GQA and `rope_partial_*`, the deepseek4 bias-aware top-k routing, and the grouped MQ4 MoE kernels. The lfm2moe forward was ported from it (lfm2moe `lib.rs` says so), and `minimax.rs` in turn says its on-disk layout mirrors `lfm2moe.rs`.

**Possible duplication**

- Sigmoid+bias top-k MoE routing; also in crates/hipfire-arch-lfm2moe and crates/hipfire-arch-deepseek4 (checked at the kernel level: all three call the same deepseek4_moe_topk_bias_aware kernels; routing glue is per crate)
- calibration.rs and kld.rs per arch; also in crates/hipfire-arch-lfm2moe/src/calibration.rs, crates/hipfire-arch-lfm2moe/src/kld.rs, crates/hipfire-arch-deepseek4/src/kld.rs (checked for kld.rs: minimax and deepseek4 each adapt loose resident slots to `ChunkScoredForward` and say they mirror `qwen35::forward_chunk_scored`; the glue is small and per arch)

## crates/hipfire-arch-minimax-spec

*size: 238; confidence: high*

Offline identity and Ingest policy for MiniMax-M2 (arch_id 10).

**Key modules**

- `crates/hipfire-arch-minimax-spec/src/lib.rs`: 238 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-minimax`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-cohere2

*size: 2517 (src+examples); verified against the code*

Cohere2-MoE/BLS (arch_id 25): serving backend, resident (full-model) forward and native layer-stream calibration adapter in one crate. Config covers layer kinds and MLP kinds.

**Key modules**

- `crates/hipfire-arch-cohere2/src/calibration_stream.rs`: 1.9k lines, most of the crate, and two things in one file: `Cohere2CalibrationAdapter`/`Cohere2StreamedCalibrationLayer` for the shared layer-stream engine (registered with `register_calibration_adapter!`), and the resident serving forward (`Cohere2ResidentWeights`, `Cohere2ResidentState`, `forward_resident_token`, all `pub(crate)`, from about line 1335).
- `crates/hipfire-arch-cohere2/src/arch.rs`: `Cohere2Backend` (`SimpleAr` + `ServingBackend`, arch id 25, default `ArchCaps`, optional layered eviction) and `Cohere2ServingFactory` registered via `register_serving_factory!` (268 lines). No `Architecture` impl.
- `crates/hipfire-arch-cohere2/src/config.rs`: Cohere2Config, Cohere2LayerKind, Cohere2MlpKind (253 lines).

**Usage and entry points**

The daemon reaches it through `hipfire_runtime::arch::serving_factory` in `hipfire-serving-core/src/load.rs`, which holds a link anchor (`use hipfire_arch_cohere2 as _`) so the inventory registrations survive. Example `resident_parity` compares two arch-25 resident artifacts over the same teacher-forced tokens.

**Depends on:** `hipfire-runtime`, `hipfire-model`, `hipfire-rdna`, `hip-bridge` (no Cargo edge to `hipfire-arch-cohere2-spec`)

**Used by:** `hipfire-serving-core`; `hipfire-coexistence` lists it in Cargo.toml but no source file there references `hipfire_arch_cohere2`. `hipfire-arch-specs` pulls the `-spec` crate, not this one.

**Design intent**

Serving backend plus calibration adapter that share the resident forward code, which is why the forward sits in `calibration_stream.rs` instead of its own module. The coexistence edge is Cargo-only (no code use found), so it is not an offline-tooling rule violation; it is at most an unused dependency.

**Possible duplication**

- calibration_stream.rs; also in crates/hipfire-arch-gemma3/src/calibration_stream.rs, crates/hipfire-arch-gemma4/src/calibration_stream.rs, crates/hipfire-arch-zaya/src/calibration_stream.rs (checked: all are per-family adapters over the one engine in hipfire-runtime; only cohere2 also embeds a serving forward in the same file)

**Legacy or possibly dead**

- No separate forward module: the forward is inside `calibration_stream.rs` (see above). `lib.rs` has a single doc line, so there is no crate-level doc.

## crates/hipfire-arch-cohere2-spec

*size: 207; confidence: high*

Offline identity and Ingest policy for Cohere2-MoE/BLS, with a deterministic fixture.

**Key modules**

- `crates/hipfire-arch-cohere2-spec/src/lib.rs`: 207 lines.

**Usage and entry points**

Quantizer and arch registry; BLS Mini Code 1.0 fixture.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-cohere2`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-llama

*size: 2914 (src+examples); verified against the code*

LLaMA, Mistral and plain Qwen3 (arch_id 0, and the legacy Qwen3/Qwen2 id 1 per `docs/architecture-ids.md`). Re-exports the generic LLaMA forward from hipfire-runtime::llama (`pub use hipfire_runtime::llama`), plus the Qwen3 DSpark drafter body, a `SpecTarget` impl for `LlamaBackend`, and a `register_arch!` capability entry (`BatchedPrefill`).

**Key modules**

- `crates/hipfire-arch-llama/src/arch.rs`: `Llama` (`Architecture`; `arch_id()` returns 0 while the runtime id on the file may be 0 or 1) and `LlamaBackend` (`SimpleAr` + `ServingBackend`, carries `hfq.arch_id`), 268 lines. No serving factory; the daemon builds `LlamaBackend::new` in `hipfire-serving-core/src/load.rs`.
- `crates/hipfire-arch-llama/src/dspark_body.rs`: Qwen3-8B DSpark drafter sidecar loader (`load_qwen3_dspark`) and 5-layer block-attention drafter forward (`build_qwen3_dspark_body`, `dspark_qwen3_block_forward`), 1.3k lines. It is the drafter, not the target-side verify.
- `crates/hipfire-arch-llama/src/spec_impl.rs`: `impl SpecTarget for LlamaBackend` (target-side verify, one batched forward, `commit_prefix` is a no-op), 459 lines.
- `crates/hipfire-arch-llama/src/caps.rs`: `register_arch!(LLAMA, BatchedPrefill)` on `LLAMA_ARCH_ID` (77 lines); merges with the `-spec` crate's `Ingest` in the registry.

**Usage and entry points**

`hipfire-serving-core/src/load.rs` calls `<Llama as Architecture>::{config_from_hfq, load_weights, new_state}` and `LlamaBackend::new(hfq.arch_id, ...)`, then `maybe_load_dspark`/`load_dspark_state` look for a `<stem>-<quant>.dspark.hfq` sidecar and call `dspark_body::{load_qwen3_dspark, build_qwen3_dspark_body}` (arch 0/1 only). `hipfire-arch-idefics3` builds on `Llama`/`LlamaBackend` for its text decoder. Examples: qwen3_dspark_parity, qwen3_dspark_load_smoke.

**Depends on:** `hipfire-arch-llama-spec`, `hipfire-arch-api`, `hipfire-specdecode-dspark`, `hipfire-runtime`, `hipfire-rdna`

**Used by:** `hipfire-arch-idefics3`, `hipfire-daemon`, `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency (`hipfire-arch-specs` pulls only the `-spec` crate)

**Design intent**

Thin serving crate over a generic runtime forward: the LLaMA-family forward stays in `hipfire-runtime/src/llama.rs` because `hipfire-arch-qwen35`'s pflash drafter branch reaches into the same primitives, so moving it here would force a qwen35-to-llama Cargo edge (explained in the `lib.rs` module doc). Idefics3 reuses the backend for its text decoder.

**Possible duplication**

- `impl SpecTarget` in hipfire-arch-llama/src/spec_impl.rs and in crates/hipfire-arch-gemma3/src/spec_impl.rs (checked: not duplicates. Both implement the same `hipfire_specdecode_dspark::spec::SpecTarget` trait for different targets: llama verifies a block in one batched forward, gemma3 is a per-token baseline with no speedup because of sliding-window attention. The DSpark drafter body exists only in llama's `dspark_body.rs`)
- Qwen2/Qwen3 dense forward also exists in hipfire-arch-qwen2; also in crates/hipfire-arch-qwen2/src/qwen2.rs (checked: plain Qwen3 runs on `hipfire_runtime::llama`; Qwen2 has its own `forward_step` because it needs QKV bias, no q/k-norm and `weight * x` RMSNorm, per the qwen2 `lib.rs` doc. They share the GQA/SwiGLU/RoPE shape but not code, and qwen2 does not call the llama path)

**Legacy or possibly dead**

- `lib.rs` doc says arch_id 1 is "plain Qwen3 / Qwen2"; `docs/architecture-ids.md` row 1 is `ARCH_ID_QWEN3_QWEN2_LEGACY`, owned by hipfire-arch-llama. `hipfire-arch-qwen2` serves id 7, so there is no runtime collision, but `hipfire-arch-qwen2-spec` declares `ArchId(1)`, the llama-owned legacy id, not 7 (see the qwen2 section).
- `lib.rs` ("LLaMA-arch-only forward functions ... can be physically moved here") describes a future move that has not happened.

## crates/hipfire-arch-llama-spec

*size: 236; confidence: high*

Offline identity and Ingest policy for the Llama family (arch_id 0). Explicitly has no runtime or GPU deps.

**Key modules**

- `crates/hipfire-arch-llama-spec/src/lib.rs`: 236 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-llama`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-qwen2

*size: 3139 (src+examples); verified against the code*

Plain Qwen2 dense decoder (arch_id 7): GQA, RMSNorm, SwiGLU, 1-D RoPE, attention bias on QKV. Validated against Qwen2-1.5B-Instruct. Text side of dots.ocr.

**Key modules**

- `crates/hipfire-arch-qwen2/src/qwen2.rs`: 2.3k-line state, loader and forward_step.
- `crates/hipfire-arch-qwen2/src/arch.rs`: Qwen2 and Qwen2Backend (286 lines).

**Usage and entry points**

`Qwen2` implements `Architecture` (arch_id 7), `Qwen2Backend` implements `SimpleAr` + `ServingBackend`, and `Qwen2ServingFactory` is registered with `register_serving_factory!`, so the daemon loads it through `hipfire_runtime::arch::serving_factory` in `hipfire-serving-core/src/load.rs`. `hipfire-serving-core` also uses `qwen2::Qwen2State` (`memory.rs`) and `tiny_harness.rs`; `hipfire-arch-dots-ocr` imports `qwen2::{Qwen2Config, Qwen2Weights}` for its text decoder. Examples: infer_qwen2 (prefill plus greedy decode against the committed reference), inspect_hfq. README.md is a short status page.

**Depends on:** `hipfire-runtime`, `hipfire-dispatch`, `hip-bridge`, `hipfire-rdna` (no Cargo edge to `hipfire-arch-qwen2-spec`)

**Used by:** `hipfire-arch-dots-ocr`, `hipfire-archs` (link anchor), `hipfire-daemon`, `hipfire-serving-core`, and `hipfire-runtime` as a dev-dependency. `hipfire-arch-specs` pulls the `-spec` crate, not this one.

**Design intent**

Dense-family serving crate kept separate from qwen35 and llama because of QKV bias, no q/k-norm and standard (non `+1`) RMSNorm (`lib.rs`, "Relation to plain Qwen3"). dots.ocr reuses its config and weights. Id mismatch: this crate serves arch_id 7 (`ARCH_ID_QWEN2`), but `hipfire-arch-qwen2-spec` registers `ArchId(1)`, which `docs/architecture-ids.md` assigns to the llama-owned legacy Qwen3/Qwen2 id; nothing registers a spec at id 7.

**Possible duplication**

- Dense GQA+RMSNorm+SwiGLU+RoPE forward; also in crates/hipfire-arch-llama (plain Qwen3 via hipfire-runtime::llama) and crates/hipfire-arch-qwen35 (checked at the doc level: same dense shape, three separate implementations because of the deltas listed above; qwen2's `forward_step` is its own 2.3k-line file, not a call into either; line-level diff not done)

**Legacy or possibly dead**

- `lib.rs` bring-up status note ('rev 3') is a tracking note, and the Cargo.toml comment ("skeleton ... config_from_hfq and load_weights are stubs") is plainly stale: both are implemented. The lib.rs claim that DFlash, CASK, VL, top-p and multi-GPU are "refused on this path" predates the serving-factory registration and was not rechecked.

## crates/hipfire-arch-qwen2-spec

*size: 363; confidence: high*

Offline identity and Ingest policy for Qwen2/Qwen3 dense (arch_id 1).

**Key modules**

- `crates/hipfire-arch-qwen2-spec/src/lib.rs`: 363 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-qwen2`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## crates/hipfire-arch-idefics3

*size: 585; confidence: high*

Idefics3 VLM (arch_id 27: Granite-Docling, SmolVLM). Lanczos tiling, SigLIP tower shared with gemma3-vl, pixel-shuffle connector, image rows spliced into a plain LLaMA decoder.

**Key modules**

- `crates/hipfire-arch-idefics3/src/arch.rs`: Idefics3Backend and serving factory (272 lines); ServingBackend impl.
- `crates/hipfire-arch-idefics3/src/image.rs`: Lanczos tiling and pixel-shuffle prep (200 lines).
- `crates/hipfire-arch-idefics3/src/config.rs`: Idefics3Config (95 lines).

**Usage and entry points**

ServingBackend and ServingFactory (IDEFICS3_SERVING_FACTORY) via registry. No examples.

**Depends on:** `hipfire-arch-llama`, `hipfire-arch-gemma3-vl`, `hipfire-arch-api`, `hipfire-runtime`, `hipfire-rdna`, `hipfire-arch-idefics3-spec`

**Used by:** `hipfire-archs`, `hipfire-arch-specs`

**Design intent**

Composes two existing families rather than adding a new forward.

**Possible duplication**

- SigLIP tower and image handling; also in crates/hipfire-arch-gemma3-vl (vision.rs, image.rs) (Intentionally shared via crate dependency; the Lanczos image path is separate from gemma3-vl preprocess_image.)

## crates/hipfire-arch-idefics3-spec

*size: 48; confidence: high*

Offline identity and Ingest policy for Idefics3 (arch_id 27). Text decoder is LLaMA, so the shared prior applies.

**Key modules**

- `crates/hipfire-arch-idefics3-spec/src/lib.rs`: 48 lines.

**Usage and entry points**

Quantizer and arch registry.

**Depends on:** `hipfire-arch-api`

**Used by:** `hipfire-arch-idefics3`, `hipfire-arch-specs`

**Design intent**

Quantizer-side identity.

**Possible duplication**

- Arch+Ingest boilerplate; also in crates/hipfire-arch-template-spec/src/lib.rs (Template pattern.)

## Cross-cutting notes

- Spec/runtime split repeated for every family: 14 *-spec crates are the same Arch+Ingest boilerplate, which is intentional (hipfire-arch-template-spec is the copy source). Checked for these ten runtime crates: only `hipfire-arch-llama` has a Cargo edge to its `-spec` crate; the others (deepseek4, lfm2moe, zaya, embeddinggemma, nemotron, gemma4, minimax, cohere2, qwen2) do not, and `hipfire-arch-specs` depends only on the `-spec` crates. The two halves are joined by `ArchId`, not by Cargo.
- Three image preprocessing pipelines with similar names: crates/hipfire-arch-gemma3-vl/src/image.rs (preprocess_image, patchify_rgb8), crates/hipfire-arch-dots-ocr/src/image.rs (preprocess_image, preprocess_image_bytes), and crates/hipfire-arch-idefics3/src/image.rs (Lanczos tiling). They return different types (Vec<f32> vs PreprocessedImage).
- Two ViT forwards: vision_forward in crates/hipfire-arch-gemma3-vl/src/forward.rs and in crates/hipfire-arch-dots-ocr/src/dots_ocr.rs, plus crates/hipfire-arch-qwen35-vl/src/qwen35_vl.rs. gemma3-vl's module doc says it reuses qwen35-vl kernels.
- Sigmoid+bias top-k MoE routing (kernel deepseek4_moe_topk_bias_aware) is used by lfm2moe, minimax and deepseek4 (checked in their `lib.rs`/`forward.rs`); the routing glue is per crate.
- calibration.rs and calibration_stream.rs appear in most arch crates (zaya, gemma3, gemma4, cohere2, minimax, lfm2moe, embeddinggemma). Checked for zaya, gemma4 and cohere2: `calibration_stream.rs` is a per-family source-layout adapter over the shared layer-stream engine in `hipfire_runtime::calibration::{stream,layer_stream}`, registered through `register_calibration_adapter!`, not a reimplemented engine. The 1.0k to 2.4k lines are family-specific layer math.
- rope_base_for_layer is defined in both crates/hipfire-arch-gemma3/src/config.rs:89 and crates/hipfire-arch-embeddinggemma/src/config.rs:117.
- DSpark speculative decode: hipfire-arch-llama holds the Qwen3 drafter body (dspark_body.rs) and a `SpecTarget` impl (spec_impl.rs); hipfire-arch-gemma3 holds only a `SpecTarget` impl (spec_impl.rs). Checked: different targets of one trait, not duplicates.
- Arch ids: no collision, but one mismatch. `hipfire-arch-llama-spec` is `ArchId(0)`; `hipfire-arch-qwen2-spec` is `ArchId(1)` (the legacy Qwen3/Qwen2 id that `docs/architecture-ids.md` assigns to hipfire-arch-llama), while the `hipfire-arch-qwen2` runtime crate serves id 7. The llama crate's doc text about Qwen2/Qwen3 predates the qwen2 split.
- Stale doc comments: hipfire-arch-nemotron/src/lib.rs says only N0 (config/taxonomy) has landed, but ssd.rs, block_gpu.rs and model.rs exist. hipfire-arch-gemma4/src/lib.rs describes phase gating that is behind the code (the serving factory and calibration adapter exist). Same pattern in hipfire-arch-zaya (Z0), hipfire-arch-embeddinggemma (Phase 1), hipfire-arch-deepseek4 spec_decode.rs ("skeleton"), hipfire-arch-lfm2moe/NEXT-STEPS.md and the hipfire-arch-qwen2 Cargo.toml comment. hipfire-arch-gemma3-vl/src/lib.rs says 'V1: config only', but vision and forward exist.
- Offline-tooling rule check: hipfire-coexistence lists hipfire-arch-zaya, hipfire-arch-gemma4, hipfire-arch-gemma3, hipfire-arch-cohere2 and hipfire-arch-qwen35 in Cargo.toml. Checked in its sources: it uses `hipfire_arch_zaya::ingest` (safetensors import/export name remap) and force-links gemma3 and qwen35 for their calibration adapters (`calibrate.rs`); no source file references gemma4 or cohere2, so those two are Cargo-only edges. The AGENTS.md rule is that the daemon must not depend on coexistence; the reverse direction is not prohibited, so no violation was found.
- Examples are a large share of many crates (lfm2moe 7 lfm2_dflash_* eval/fit tools, nemotron 24 parity-test and bench tools, embeddinggemma npu_* verify tools). Many look like one-off experiment harnesses, which could be a documentation and cleanup target.
