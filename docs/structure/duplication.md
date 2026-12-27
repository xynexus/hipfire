# Duplication and consolidation candidates

This page gathers code that appears more than once across the workspace. It is a
list of candidates, not a list of bugs: some copies are deliberate and only need
their reason written down. Each per-area page has more items under "Possible
duplication".

Items marked **checked** were confirmed with grep against `deploy/halo`. The rest are
reader leads that still need a look.

## Checked

| What | Where | Note |
|---|---|---|
| Top-k selection | `hipfire-arch-nemotron/src/moe.rs` `topk_indices`, `hipfire-arch-qwen35/src/mtp_compose.rs` `topk_indices`, `hipfire-arch-qwen4exp/src/qsa.rs` `topk_by_threshold`, `hipfire-runtime/src/calibration.rs` `topk_logits`, `hipfire-runtime/src/ddtree.rs` `topk_from_logits` | Five CPU implementations with different return types. A shared helper would suit `hipfire-primitives` or the runtime. |
| `sha256_file` | `hipfire-hub/src/lib.rs` (async), `hipfire-hfq-tooling/src/lib.rs`, `hipfire-coexistence/src/induction/recipe.rs` | Three copies in offline crates. |
| `rope_base_for_layer` | `hipfire-arch-gemma3/src/config.rs`, `hipfire-arch-embeddinggemma/src/config.rs` | EmbeddingGemma is built on Gemma 3; one could call the other. |
| PNG encoding | `hipfire-diffusion/src/lib.rs`, `hipfire-server/src/routes/sdapi.rs`, `hipfire-cli/src/commands/diffusion.rs` | No shared encode helper. |
| ChatML literal `<\|im_start\|>` | About 22 non-example source files across 14 crates | Mostly comments, leak detectors (`hipfire-detect`) and output cleanup (`hipfire-server` chat routes), which are legitimate. The real copy was the boundary scan shared by `hipfire-serving-core` `qwen35_prefill.rs` and `lfm2_prefill.rs` (below). |
| Prefix-boundary scan | `hipfire-serving-core/src/qwen35_prefill.rs` and `lfm2_prefill.rs` | About 150 identical lines; they differed only in the KV mode passed to the prefix hash and a log label. |
| `diff_stats_json` | `hipfire-cpu/src/lib.rs` and `hipfire-rocm/src/lib.rs` | Identical bodies. |
| Spec-decode extraction stubs | `hipfire-specdecode-dflash`, `-ddtree` and `-mtp` are about 10-line P0 scaffolds | The real code is still in `hipfire-arch-qwen35` (`speculative.rs`, `mtp_spec.rs`). |
| Direct environment reads | 315 `.rs` files call `std::env::var` | AGENTS.md says settings go through `hipfire-config`. Many hits are debug `HIPFIRE_*` gates, examples or tests; the count needs triage, not a blanket fix. |
| Stale crate docs | `hipfire-arch-qwen4exp/src/lib.rs` ("forward pass are not yet"), `hipfire-arch-nemotron/src/lib.rs` ("N0 ... config + block taxonomy only"), `hipfire-arch-gemma3-vl/src/lib.rs` ("V1: config only") | The code has moved past what these comments say. |

Reader claims that were checked and turned out **wrong**:
- The CLI lock code does not duplicate `hipfire-lock`. It uses the crate throughout,
  and its only local `flock` call is a non-blocking probe in `clear_stale_holder`.
- Arch ids do not collide. Llama is `ArchId(0)` and Qwen2 is `ArchId(1)`.
- The daemon does not duplicate serving-core: `handlers/generate.rs` delegates to it.
  The daemon's pidfile and resource leases are `hipfire-lock` flocks.
- Server batching (`batch_runner.rs`) and serving-core batching (`batch_executor.rs`)
  are the two sides of one seam, not copies; `hipfire-server/src/scheduler.rs` and
  `hipfire-auth` are likewise not duplicates of the crates they resemble.
- Host profiling is layered, not duplicated: `hipfire-sysinfo` collects and the
  runtime measures.
- `hipfire-hfq-tooling` is not a thin re-export of the runtime's compose code.
- DSpark in llama and gemma3 shares one trait with different targets; the drafter
  body exists only in llama.

Branch `dedup/structure` fixes these: `sha256_file`, the Gemma global-layer rule
behind `rope_base_for_layer`, PNG encoding, the prefix-boundary scan, the stale crate
docs, Nemotron's top-k (the other four differ on purpose and now say so), and the
quantizer tools' local `QuantType` and HFQM magic. The spec-decode stubs, ChatML
literals and direct environment reads are left as they are.

## Leads, by theme

### Migration seams, where old and new homes both hold code
- **Loop guard and EOS filter:** `hipfire-generate/src/loop_guard.rs` with re-export shims in `hipfire-runtime`, plus a deliberate mirror in `hipfire-detect` (`LoopGuardMirror`), whose thresholds could drift.
- **GGUF:** reading lives in `hipfire-gguf` and the import pipeline in the quantizer's `gguf_import.rs`; whether they overlap is unverified.
- **Calibration:** the engine is `hipfire-runtime::calibration`. The per-arch `calibration_stream.rs` files are adapters over it (checked for zaya and cohere2), but at 1-2.4k lines each they may share boilerplate.

### Numeric helpers
- **f16/bf16 conversion:** `hipfire-primitives::conv` is the intended home. Own copies exist in `hipfire-diffusion/src/quant_decode.rs` (with a documented rounding reason), `hipfire-train`, `hipfire-arch-deepseek4`, `hipfire-arch-gemma3-vl` and many examples.
- **RoPE cos/sin tables:** `hipfire-arch-qwen35/src/qwen35/loading.rs` and `hipfire-arch-qwen4exp/src/rope.rs`. These were not diffed for equivalence.
- **Stable hashing:** `hipfire-hash`, `hipfire-evidence` `stable_hash_bytes`, `hipfire-runtime/src/calibration/contracts.rs` `stable_hash`, and `hipfire-detect` `prompt_md5`.

### Format constants and types
- **`QuantType`:** redefined locally in the quantizer tools (`dspark_convert`, `mtp_extract`) and in `hipfire-train` examples, although `hipfire-quant-format` is the canonical contract.
- **The `HFQM` magic:** redefined in `hipfire-quantize` (`hessian_io.rs`, `tools/dspark_convert.rs`) outside `hipfire-model`.
- **Diffusers class-name strings** (`Flux2Transformer2DModel` and others): repeated across `hipfire-diffusion` and the image spec crates.

### Model components
- **LoRA adapters:** handled in `hipfire-steer/src/lora.rs`, `hipfire-lora-hfq` and `hipfire-arch-qwen4exp/src/lora.rs`. (`hipfire-train/src/hfq_patch.rs` is an HFQ parser and norm patcher, not LoRA.)
- **Image preprocessing:** three pipelines, in `hipfire-arch-gemma3-vl/src/image.rs`, `hipfire-arch-dots-ocr/src/image.rs` and `hipfire-arch-idefics3/src/image.rs`.
- **ViT forwards:** `hipfire-arch-gemma3-vl/src/forward.rs`, `hipfire-arch-dots-ocr/src/dots_ocr.rs` and `hipfire-arch-qwen35-vl`.
- **MTP heads:** `hipfire-arch-qwen35/src/mtp_head.rs` and `hipfire-arch-qwen4exp/src/mtp.rs`.
- **Sigmoid-plus-bias MoE routing glue:** per crate in lfm2moe, minimax and deepseek4, over one shared kernel.
- **Spec-crate manifest helpers** with identical names: `layer_classes` and `normalize_prefix` in the qwen35 and qwen4exp spec crates.

### Infrastructure
- **dlopen loaders:** in `hip-bridge` (core, hipBLASLt, rocBLAS, RCCL), `hsa-bridge` and `hipfire-sysinfo`. The error types are parallel too (`HipError`, `HsaError`).
- **Arch force-link lists:** repeated in `hipfire-archs` and `hipfire-arch-specs`, so adding a family means editing both.
- **Hand-rolled argv parsing:** in `hipfire-steer-harness` (`cli.rs`, `hneurons_probe.rs`).
- **Job tracking:** in `hipfire-operator/src/jobs.rs` and in `hipfire-server` (`routes/jobs.rs`, `deferred_jobs.rs`).
- **Typed and untyped fetch pairs:** in `hipfire-web-ui` (`get_json`, `get_json_typed`).

## Probably dead or experimental
- **`hsa-bridge`:** a launch-latency proof of concept with no production caller.
- **`redline`:** a research engine with no workspace dependents.
- **A failed kernel:** `kernels/src/attention_dflash_wmma_m32_kstg_FAILED.hip`.
- **Unwired tests:** about 25 scripts under `tests/orphaned/` that no gate runs, plus `tests/depreciated/` and `scripts/depreciated/`.
- **Examples:** large suites in `hipfire-xdna` (~89), `hipfire-train` (~100), `hipfire-arch-lfm2moe` and `hipfire-arch-nemotron`. Many are one-off experiment harnesses.
