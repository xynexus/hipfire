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

*size: 16592 (src+examples); confidence: medium*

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

Library crate; consumed through the Architecture trait by the serving registry (hipfire-serving-core load.rs, hipfire-daemon). Examples: examples/deepseek4_chat.rs, examples/ep_deepseek4.rs, examples/dump_hfq_dtypes.rs.

**Depends on:** `hipfire-arch-deepseek4-spec`, `hipfire-runtime`, `hipfire-rdna`, `hipfire-dispatch`

**Used by:** `hipfire-arch-qwen4exp (per Cargo grep)`, `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Runtime half of a spec/runtime split: the -spec crate holds identity and quant policy, this crate adds GPU forward. Kernel-level work is delegated to hipfire-dispatch and hipfire-rdna.

**Possible duplication**

- MoE top-k sigmoid+bias routing (deepseek4_moe_topk_bias_aware kernel use); also in crates/hipfire-arch-lfm2moe/src/lfm2moe.rs and crates/hipfire-arch-minimax (same sigmoid+expert-bias top-k family) (Kernel is shared, routing logic is reimplemented per crate. Inferred from doc comments; not fully traced.)
- RoPE YaRN correction-dim helper rope_yarn_corr_dim; also in crates/hipfire-arch-deepseek4/src/forward.rs only seen; other RoPE helpers exist in crates/hipfire-arch-qwen35/src/qwen35/loading.rs (rope_cs_halfsplit_bf16) (Different RoPE variants; likely not a true duplicate.)

**Legacy or possibly dead**

- Tail-only RoPE and Hyper-Connections are described in lib.rs doc; not verified as live paths.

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

*size: 11527 (src+examples); confidence: medium*

LFM2.5-8B-A1B (arch_id 11), a hybrid of LIV short-conv mixers (18 layers) and GQA attention (6 layers) with a sigmoid-bias top-4 MoE FFN or dense SwiGLU for early layers. Includes a DFlash speculative drafter path.

**Key modules**

- `crates/hipfire-arch-lfm2moe/src/forward.rs`: 2.2k-line forward pass (free functions decode_step, decode_step_capture).
- `crates/hipfire-arch-lfm2moe/src/lfm2moe.rs`: State and weights types (Lfm2MoeState, Lfm2MoeWeights).
- `crates/hipfire-arch-lfm2moe/src/config.rs`: Lfm2MoeConfig and MixerKind parsing from layer_types.
- `crates/hipfire-arch-lfm2moe/src/dflash.rs`: DFlash drafter support (888 lines).
- `crates/hipfire-arch-lfm2moe/src/calibration.rs`: Calibration hook.
- `crates/hipfire-arch-lfm2moe/src/arch.rs`: Lfm2Backend Architecture impl.

**Usage and entry points**

Library crate via the Architecture trait. Examples: infer_lfm2moe, seam_generate, kld_logits, graph_parity_lfm2moe, prefill_parity_lfm2moe, dump_lfm2moe_hidden_states, and a set of lfm2_dflash_* eval/fit tools (~12 examples, several >600 lines).

**Depends on:** `hipfire-arch-lfm2moe-spec`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`

**Used by:** `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Serving crate with a spec split. Lib doc describes a conv1d_gated_decode kernel added for LIV layers.

**Possible duplication**

- Forward-pass structure (decode_step free functions, state/weights split) mirrors hipfire-arch-minimax; also in crates/hipfire-arch-minimax/src/forward.rs (Stated as intentional in the lib.rs doc.)
- Sigmoid-bias top-k MoE routing; also in crates/hipfire-arch-minimax/src/minimax.rs and crates/hipfire-arch-deepseek4 (Kernel is shared; routing glue is per crate.)

**Legacy or possibly dead**

- NEXT-STEPS.md is a status note that may be stale.
- Large fit/eval examples (lfm2_dflash_fit_norm.rs 1.8k lines, fit_down, fit_fc) look like one-off experiment tools.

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

*size: 9012 (src+examples); confidence: medium*

Zyphra ZAYA1 (arch_id 16): uniform hybrid blocks of CCA attention plus EDA/MoD-routed MoE, joined by learned fp32 residual rescaling. Has CPU and GPU paths plus a streamed calibration engine.

**Key modules**

- `crates/hipfire-arch-zaya/src/gpu.rs`: 3.6k-line GPU forward path.
- `crates/hipfire-arch-zaya/src/calibration_stream.rs`: 2.4k-line streamed calibration engine.
- `crates/hipfire-arch-zaya/src/lib.rs`: 627 lines; module root with the layout doc comment.
- `crates/hipfire-arch-zaya/src/cpu.rs`: CPU reference path (565 lines).
- `crates/hipfire-arch-zaya/src/ingest.rs`: Ingest/weight-conversion logic (379 lines).
- `crates/hipfire-arch-zaya/src/weights.rs`: Weight loader (257 lines).
- `crates/hipfire-arch-zaya/src/arch.rs`: Architecture trait impl (134 lines).
- `crates/hipfire-arch-zaya/src/calibration.rs`: Calibration glue (130 lines).

**Usage and entry points**

Architecture trait via registry. Examples: generate, eval, kld, bench, tok_time, gpu_golden and cpu_golden (golden-output comparison).

**Depends on:** `hipfire-arch-zaya-spec`, `hipfire-mixer`, `hipfire-model`, `hipfire-primitives`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`, `hipfire-kvquant`

**Used by:** `hipfire-arch-specs`, `hipfire-coexistence`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Runtime half of the spec split. Uses hipfire-mixer and hipfire-kvquant, so ZAYA relies on shared mixer/KV infrastructure more than most arch crates. hipfire-coexistence depends on it, which is worth checking against the offline-tooling rule.

**Possible duplication**

- calibration_stream.rs (2.4k lines) is a streamed calibration engine that parallels per-arch calibration_stream files; also in crates/hipfire-arch-gemma4/src/calibration_stream.rs, crates/hipfire-arch-gemma3/src/calibration_stream.rs, crates/hipfire-arch-cohere2/src/calibration_stream.rs (Filenames match; I did not verify the overlap in content.)
- Calibration module exists per arch; also in crates/hipfire-arch-zaya/src/calibration.rs, crates/hipfire-arch-minimax/src/calibration.rs, crates/hipfire-arch-lfm2moe/src/calibration.rs, crates/hipfire-arch-embeddinggemma/src/calibration.rs (Same file name in every crate; not traced.)

**Legacy or possibly dead**

- Stale wording in lib.rs: 'the upstream convert_zaya_weights_to_hf.py ... vendored at third_party/zyphra-transformers' references a vendored path not checked here.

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

*size: 7889 (src+examples); confidence: medium*

Text-embedding encoder (arch_id 19): bidirectional Gemma-3 backbone with mean pooling and Matryoshka Dense heads, L2-normalised output. Serves pooled embeddings, not logits.

**Key modules**

- `crates/hipfire-arch-embeddinggemma/src/npu_opus.rs`: 4k-line NPU projector (NpuOpusProjector) for offloading FFN/attention to XDNA NPU via hipfire-xdna. Largest file in the crate.
- `crates/hipfire-arch-embeddinggemma/src/forward.rs`: 948-line encoder forward with bidirectional masked attention.
- `crates/hipfire-arch-embeddinggemma/src/config.rs`: Config and PoolingMode/DenseHead types.
- `crates/hipfire-arch-embeddinggemma/src/weights.rs`: Weight loader including dense heads.
- `crates/hipfire-arch-embeddinggemma/src/calibration.rs`: Calibration glue.

**Usage and entry points**

Library crate. Examples: embed_e2e, embed_e2e_npu_opus, quality_compare, npu_opus_hfp_verify, npu_opus_shared_verify, npu_resident_ffn_verify_egemma.

**Depends on:** `hipfire-arch-embeddinggemma-spec`, `hipfire-arch-gemma3`, `hipfire-runtime`, `hipfire-rdna`, `hipfire-xdna`, `hipfire-primitives`

**Used by:** `hipfire-arch-specs`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Gemma-3 encoder with three deltas (bidirectional attention, pooling, heads). Depends on the gemma3 crate for the shared backbone.

**Possible duplication**

- rope_base_for_layer(layer_idx) per-layer RoPE base; also in crates/hipfire-arch-gemma3/src/config.rs:89 and crates/hipfire-arch-embeddinggemma/src/config.rs:117 (Same concept in two configs; embeddinggemma reuses the gemma3 backbone, so this is a candidate for sharing.)

**Legacy or possibly dead**

- Several npu_opus_* / npu_resident_* verify examples suggest experimental NPU paths.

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

*size: 7668 (src+examples); confidence: medium*

nemotron_h (arch_id 14) and Mamba-2 (arch_id 15) hybrid: flat residual blocks of Mamba-2 SSM (M), GQA attention (*), dense ReLU2 MLP (-), or routed MoE (E), selected by hybrid_override_pattern. Includes an SSD chunk kernel path.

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

Architecture trait via registry; hipfire-daemon depends on it. Many bench and test examples (test_block_gpu, test_ssd_chunk_gpu, test_ssd_chunk_wmma_gpu, bench_ssd_chunk_wmma, bench_prefill_hfq_gpu, test_moe_gpu, bisect_nano4b).

**Depends on:** `hipfire-arch-nemotron-spec`, `hipfire-mixer`, `hipfire-model`, `hipfire-primitives`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`, `hipfire-kld`

**Used by:** `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Serves both nemotron_h and Mamba-2 from one crate, because they share block taxonomy and SSD code. Shares hipfire-mixer with zaya.

**Possible duplication**

- Mamba-2 SSD chunk scan has a WMMA variant and a plain variant; also in crates/hipfire-arch-nemotron/src/ssd.rs and examples test_ssd_chunk_gpu.rs vs test_ssd_chunk_wmma_gpu.rs (Two kernel paths; check which one is live.)

**Legacy or possibly dead**

- lib.rs doc comment describes N0 status, which is stale.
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

*size: 5696 (src+examples); confidence: medium*

Gemma 4 text runtime (arch_id 24). Core tensor layout, config, weights, forward, and a streamed calibration engine. Phase-gated; some serving registration is still pending per the lib.rs doc.

**Key modules**

- `crates/hipfire-arch-gemma4/src/forward.rs`: 1988-line forward pass.
- `crates/hipfire-arch-gemma4/src/calibration_stream.rs`: 1.2k-line streamed calibration engine.
- `crates/hipfire-arch-gemma4/src/arch.rs`: Gemma4 and Gemma4Backend (407 lines); generation_eos_ids_from_hfq helper.
- `crates/hipfire-arch-gemma4/src/config.rs`: Gemma4Config and per-layer plan (460 lines).
- `crates/hipfire-arch-gemma4/src/weights.rs`: Weight loader (458 lines).

**Usage and entry points**

Architecture trait via registry (hipfire-arch-specs / hipfire-archs). Examples: parity_layer_transitions, dense_reference_lowered_parity, parity_bf16_linear_rocblas, bf16_capture, gemma4_capture.

**Depends on:** `hipfire-arch-gemma4-spec`, `hipfire-runtime`, `hipfire-model`, `hipfire-rdna`, `hipfire-dispatch`

**Used by:** `hipfire-arch-specs`, `hipfire-archs`, `hipfire-coexistence`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Serving crate with spec split. hipfire-coexistence depends on it, which is worth checking against the offline-tooling rule.

**Possible duplication**

- Gemma-family config and forward structure; also in crates/hipfire-arch-gemma3/src/config.rs and crates/hipfire-arch-gemma3/src/forward.rs (Gemma 4 is a separate crate, not a reuse of gemma3. Overlap not traced.)
- calibration_stream.rs; also in crates/hipfire-arch-gemma3/src/calibration_stream.rs and crates/hipfire-arch-zaya/src/calibration_stream.rs (Filename match only; not verified.)

**Legacy or possibly dead**

- lib.rs phase-gating doc (Phase 2 contributes core tensor layout) is stale relative to the forward and calibration code present.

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

*size: 3878 (src+examples); confidence: medium*

MiniMax-M2 (arch_id 10): Mixtral-style MoE with GQA, per-layer QK-norm, partial rotate_half RoPE, and sigmoid+bias 256-expert top-k routing with no shared expert.

**Key modules**

- `crates/hipfire-arch-minimax/src/forward.rs`: 1.8k-line forward pass.
- `crates/hipfire-arch-minimax/src/minimax.rs`: 1.2k-line model and state types, with re-exports.
- `crates/hipfire-arch-minimax/src/calibration.rs`: Calibration (187 lines).
- `crates/hipfire-arch-minimax/src/kld.rs`: KLD hook (80 lines).
- `crates/hipfire-arch-minimax/src/arch.rs`: MiniMaxM2 Architecture impl (65 lines).

**Usage and entry points**

Architecture trait via registry. Examples infer_minimax, ep_minimax (expert-parallel), dump_minimax_hidden_states.

**Depends on:** `hipfire-arch-minimax-spec`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`

**Used by:** `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

MoE serving crate with spec split. Doc says the lfm2moe forward mirrors it.

**Possible duplication**

- Sigmoid+bias top-k MoE routing; also in crates/hipfire-arch-lfm2moe and crates/hipfire-arch-deepseek4 (Shared kernel name (deepseek4_moe_topk_bias_aware) used across crates.)
- calibration.rs and kld.rs per arch; also in crates/hipfire-arch-lfm2moe/src/calibration.rs, crates/hipfire-arch-lfm2moe/src/kld.rs, crates/hipfire-arch-deepseek4/src/kld.rs (Same file names in several arches; not traced.)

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

*size: 2517 (src+examples); confidence: medium*

Cohere2-MoE/BLS (arch_id 25): runtime and native calibration adapter. Config covers layer kinds and MLP kinds.

**Key modules**

- `crates/hipfire-arch-cohere2/src/calibration_stream.rs`: 1.9k-line calibration engine, most of the crate.
- `crates/hipfire-arch-cohere2/src/arch.rs`: Architecture impl (268 lines).
- `crates/hipfire-arch-cohere2/src/config.rs`: Cohere2Config, Cohere2LayerKind, Cohere2MlpKind (253 lines).

**Usage and entry points**

Architecture trait via registry; example resident_parity.rs.

**Depends on:** `hipfire-arch-cohere2-spec`, `hipfire-runtime`, `hipfire-model`, `hipfire-rdna`

**Used by:** `hipfire-arch-specs`, `hipfire-coexistence`, `hipfire-serving-core`

**Design intent**

Calibration adapter. hipfire-coexistence depends on it, which is worth checking against the offline-tooling rule.

**Possible duplication**

- calibration_stream.rs; also in crates/hipfire-arch-gemma3/src/calibration_stream.rs, crates/hipfire-arch-gemma4/src/calibration_stream.rs, crates/hipfire-arch-zaya/src/calibration_stream.rs (Filename match; overlap not verified.)

**Legacy or possibly dead**

- Crate has no forward module in this listing; the forward path may live elsewhere (not traced).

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

*size: 2914 (src+examples); confidence: medium*

LLaMA, Mistral and plain Qwen3 (arch_id 0 and 1). Re-exports the generic LLaMA forward from hipfire-runtime::llama, plus the DSpark body and spec impl.

**Key modules**

- `crates/hipfire-arch-llama/src/arch.rs`: Llama and LlamaBackend (268 lines).
- `crates/hipfire-arch-llama/src/dspark_body.rs`: DSpark speculative-decode body (1.3k lines).
- `crates/hipfire-arch-llama/src/spec_impl.rs`: Spec-decode impl (459 lines).
- `crates/hipfire-arch-llama/src/caps.rs`: Arch capability flags (77 lines).

**Usage and entry points**

Architecture trait via registry; examples qwen3_dspark_parity, qwen3_dspark_load_smoke.

**Depends on:** `hipfire-arch-llama-spec`, `hipfire-arch-api`, `hipfire-specdecode-dspark`, `hipfire-runtime`, `hipfire-rdna`

**Used by:** `hipfire-arch-idefics3`, `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Thin serving crate over a generic runtime forward. Idefics3 reuses it for the text decoder.

**Possible duplication**

- DSpark speculative-decode body in hipfire-arch-llama/src/dspark_body.rs and the spec impl in hipfire-arch-gemma3/src/spec_impl.rs; also in crates/hipfire-arch-gemma3/src/spec_impl.rs (Two arch crates implement DSpark spec decode; overlap not traced.)
- Qwen2/Qwen3 dense forward also exists in hipfire-arch-qwen2; also in crates/hipfire-arch-qwen2/src/qwen2.rs (Plain Qwen3 lives in llama; Qwen2 has its own forward. Overlap likely (GQA, RMSNorm, SwiGLU, RoPE).)

**Legacy or possibly dead**

- Doc comment says arch_id 1 is plain Qwen3/Qwen2; hipfire-arch-qwen2-spec says arch_id 1 for Qwen2/Qwen3 dense. Two crates claim the same id space, worth checking.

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

*size: 3139 (src+examples); confidence: medium*

Plain Qwen2 dense decoder (arch_id 7): GQA, RMSNorm, SwiGLU, 1-D RoPE, attention bias on QKV. Validated against Qwen2-1.5B-Instruct. Text side of dots.ocr.

**Key modules**

- `crates/hipfire-arch-qwen2/src/qwen2.rs`: 2.3k-line state, loader and forward_step.
- `crates/hipfire-arch-qwen2/src/arch.rs`: Qwen2 and Qwen2Backend (286 lines).

**Usage and entry points**

Architecture trait via registry; examples infer_qwen2, inspect_hfq. README.md present.

**Depends on:** `hipfire-arch-qwen2-spec`, `hipfire-runtime`, `hipfire-dispatch`, `hipfire-rdna`

**Used by:** `hipfire-arch-dots-ocr`, `hipfire-archs`, `hipfire-arch-specs`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`

**Design intent**

Dense-family serving crate. dots.ocr reuses its text path.

**Possible duplication**

- Dense GQA+RMSNorm+SwiGLU+RoPE forward; also in crates/hipfire-arch-llama (plain Qwen3 via hipfire-runtime::llama) and crates/hipfire-arch-qwen35 (per crate names) (Likely the same family of dense forward implemented separately; not traced line by line.)

**Legacy or possibly dead**

- lib.rs bring-up status note ('rev 3') is a tracking note, not design documentation.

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

- Spec/runtime split repeated for every family: 14 *-spec crates are the same Arch+Ingest boilerplate, which is intentional (hipfire-arch-template-spec is the copy source).
- Three image preprocessing pipelines with similar names: crates/hipfire-arch-gemma3-vl/src/image.rs (preprocess_image, patchify_rgb8), crates/hipfire-arch-dots-ocr/src/image.rs (preprocess_image, preprocess_image_bytes), and crates/hipfire-arch-idefics3/src/image.rs (Lanczos tiling). They return different types (Vec<f32> vs PreprocessedImage).
- Two ViT forwards: vision_forward in crates/hipfire-arch-gemma3-vl/src/forward.rs and in crates/hipfire-arch-dots-ocr/src/dots_ocr.rs, plus crates/hipfire-arch-qwen35-vl/src/qwen35_vl.rs. gemma3-vl's module doc says it reuses qwen35-vl kernels.
- Sigmoid+bias top-k MoE routing (kernel deepseek4_moe_topk_bias_aware) is used by lfm2moe, minimax and deepseek4; the routing glue is per crate.
- calibration.rs and calibration_stream.rs appear in most arch crates (zaya, gemma3, gemma4, cohere2, minimax, lfm2moe, embeddinggemma). Filename overlap only; content overlap not verified. Worth a dedicated look, since calibration_stream files run from 1.0k to 2.4k lines.
- rope_base_for_layer is defined in both crates/hipfire-arch-gemma3/src/config.rs:89 and crates/hipfire-arch-embeddinggemma/src/config.rs:117.
- DSpark speculative decode is implemented in hipfire-arch-llama (dspark_body.rs, spec_impl.rs) and hipfire-arch-gemma3 (spec_impl.rs).
- Arch ids: checked, no collision. `hipfire-arch-llama-spec` is `ArchId(0)` and `hipfire-arch-qwen2-spec` is `ArchId(1)`; the llama crate's doc text about Qwen2/Qwen3 predates the qwen2 split.
- Stale doc comments: hipfire-arch-nemotron/src/lib.rs says only N0 (config/taxonomy) has landed, but ssd.rs, block_gpu.rs and model.rs exist. hipfire-arch-gemma4/src/lib.rs describes phase gating that is ahead of the code. hipfire-arch-gemma3-vl/src/lib.rs says 'V1: config only', but vision and forward exist.
- Offline-tooling rule check: hipfire-coexistence depends on hipfire-arch-zaya, hipfire-arch-gemma4, hipfire-arch-gemma3 and hipfire-arch-cohere2 (serving crates). AGENTS.md says the daemon must not depend on coexistence, and the reverse direction is not prohibited, so this is a question of what coexistence calls, not a violation I confirmed.
- Examples are a large share of many crates (lfm2moe ~12 lfm2_dflash_* eval/fit tools, nemotron ~11 bring-up/bench tools, embeddinggemma npu_* verify tools). Many look like one-off experiment harnesses, which could be a documentation and cleanup target.
