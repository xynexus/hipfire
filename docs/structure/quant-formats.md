# Quantization, formats and offline tooling

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These eleven crates form the offline half of the hipfire workspace. hipfire-quant-format and hipfire-primitives are the leaf contracts (byte identity and numeric primitives) that both the writer side (hipfire-quantize, hipfire-kvquant) and the reader side (runtime, arch crates) depend on. hipfire-quantize is the largest consumer and the main producer of .hfq artifacts. hipfire-kvquant and hipfire-kld are shared codec and scoring cores, and hipfire-kld is deliberately GPU-free so the reference build and the candidate scoring cannot drift. hipfire-hfq-tooling, hipfire-lora-hfq and hipfire-gguf are format and packaging tools that stay off the inference path. hipfire-hub (fetch/verify) and hipfire-hash (stable hashing) are infrastructure. hipfire-coexistence sits on top as the single offline binary, carrying conversion, induction, and interop, and depends on almost all of the others.Sizes come from wc -l and entries in lib.rs; duplication claims come from grep hits and were not verified line by line, so treat them as leads.

## Units

- [`crates/hipfire-quantize`](#crateshipfire-quantize)
- [`crates/hipfire-quant-format`](#crateshipfire-quant-format)
- [`crates/hipfire-primitives`](#crateshipfire-primitives)
- [`crates/hipfire-kvquant`](#crateshipfire-kvquant)
- [`crates/hipfire-kld`](#crateshipfire-kld)
- [`crates/hipfire-hfq-tooling`](#crateshipfire-hfq-tooling)
- [`crates/hipfire-gguf`](#crateshipfire-gguf)
- [`crates/hipfire-lora-hfq`](#crateshipfire-lora-hfq)
- [`crates/hipfire-coexistence`](#crateshipfire-coexistence)
- [`crates/hipfire-hub`](#crateshipfire-hub)
- [`crates/hipfire-hash`](#crateshipfire-hash)

## crates/hipfire-quantize

*verified against the code*

Offline quantizer: turns FP16/BF16/FP32 or GGUF/safetensors weights (plus optional Hessian/imatrix calibration) into .hfq artifacts. Owns the codecs (oq/mq/qtip/lloyd), LDLQ/GPTQ error feedback, K-map/mixed-precision planning, HFQ output writing, and the DFlash/MTP/DSpark sidecar conversion tools. Ships a library (the codecs are reused by hipfire-diffusion) plus six thin binaries; the real code is in the library (`cli`, `tools`).

**Key modules**

- `src/cli.rs`: ~20k-line CLI driver (`hipfire_quantize::cli::main`); the bulk of the crate and the main place where format/flag logic is wired. Its `--input *.gguf` branch only prints a redirect to `hipfire-coexistence import gguf` and exits 2.
- `src/codecs.rs`: Pure quant codecs and packers (3170 lines).
- `src/ldlq.rs`: LDLQ error-feedback quantization (2438 lines).
- `src/gptq.rs`: GPTQ-style calibration quantization (1659 lines).
- `src/hfq_out.rs`: Writes .hfq containers (2074 lines).
- `src/qtip.rs`: QTIP trellis encoder; the GPU encoder (feature `gpu`, on by default, pulls hipfire-rdna) is used only when a device is autodetected.
- `src/hessian_io.rs`: Read/write of .hessian calibration sidecars.
- `src/gguf_import.rs`: the real GGUF->hfq re-quantization pipeline (`run_gguf_pipeline`, `is_gguf_input`, `gguf_is_norm_tensor`, `gguf_is_embed_tensor`, `parse_arch_id_override`), 464 lines, built on hipfire-gguf. `hipfire-coexistence import gguf` calls `run_gguf_pipeline`; only the quantize binary's `--input *.gguf` path is a redirect.
- `src/quant_plan.rs, src/mixed_precision.rs, src/opus_lowbit.rs, src/roughquant.rs, src/rotate.rs, src/lora_merge.rs`: K-map/mixed-precision planning, low-bit Opus variants, RoughQuant, rotations, LoRA merge.
- `src/tools/`: Former standalone binaries (dflash_convert, draft_to_mq4, dspark_convert, mq4_merge_mtp, mtp_extract) now library modules with a `main`; src/bin/ holds one-line shims for each.
- `src/fixture.rs, src/hfhs_diag.rs`: Tiny fixture generator; diagonal-only reader for the retired HFHS-v1 Hessian format.
- `src/bin/hipfire-quantize.rs`: 11-line shim that calls `hipfire_quantize::cli::main()`.

**Usage and entry points**

Binary hipfire-quantize (src/bin/hipfire-quantize.rs) with --input <model dir|HF id|.hfq> --output --format (a `.gguf` input is rejected, see above); extra bins dflash_convert, draft_to_mq4, dspark_convert, mq4_merge_mtp, mtp_extract; 22 study/probe examples under examples/. Run through hipfire lock per AGENTS.md (non-daemon GPU binary, does not self-lock; the `gpu` feature comment in Cargo.toml says self-locking deadlocked under `hipfire lock run`). Dependents: hipfire-cli (`hipfire quantize` and the tool mains, `crates/hipfire-cli/src/commands/quantize.rs`; induct.rs finds the sibling binary), hipfire-coexistence (`import gguf`, induction), hipfire-diffusion (oq4/oq8 packers and decoders); hipfire-runtime and hipfire-lora-hfq use it only as a dev-dependency. The lib also re-exports `kv_compact`/`kvarn` from hipfire-kvquant, `hfa` from hipfire-quant-format, and carries process-global setters `set_mq_clipsearch` and `set_qtip_beam`.

**Design intent**

Library/binary split was done so codecs could be shared with hipfire-diffusion (lib.rs doc). GPU is an optional cargo feature (`gpu` -> hipfire-rdna, in `default`) used only for the QTIP trellis encoder and runtime-autodetected, so the quantizer can be built without it. Format byte identity is delegated to hipfire-quant-format and FWHT/f16 to hipfire-primitives, per the lib.rs re-exports. Sits on the offline side of the AGENTS.md line: it rewrites bytes; its GPU work is quantization, not serving. It consults hipfire-arch-api/hipfire-arch-specs for per-arch quant policy.

**Possible duplication**

- QuantType enum redefined locally; also in crates/hipfire-quant-format/src/lib.rs:37 (canonical); local copies at crates/hipfire-quantize/src/tools/dspark_convert.rs:192 (F16=1, F32=2, Q8F16=3) and crates/hipfire-quantize/src/tools/mtp_extract.rs:200 (those plus MQ4G256=13); also crates/hipfire-train/examples/dspark_export.rs:63 (F16, Q8F16) (checked: they are deliberately narrow subsets; the integers listed match the canonical numbering, but nothing enforces it, and each tool also carries its own private HfqTensor/write_hfq.)
- f16/bf16 and FWHT helpers re-exported vs local copies; canonical in crates/hipfire-primitives/src/conv.rs and fwht.rs (checked: quantize re-exports the f16 and forward FWHT helpers rather than copying them; gptq.rs `fwht_*_f64` are f64 variants for Hessian rotation and cli.rs `cpu_inv_fwht_256` is an inverse, so they are related but not copies; rdna's `fwht_groups` is only a group-count helper. Real small copies: `f32_to_f16_bits` in crates/hipfire-diffusion/src/quant_decode.rs:19 and crates/hipfire-arch-deepseek4/src/arch.rs:34.)
- GGUF helpers in the quantizer; also in crates/hipfire-gguf/src/lib.rs (gguf_to_safetensors_name, config_json_from_gguf) (checked: not duplicated. gguf_import.rs calls those two hipfire-gguf functions; its own helpers are re-quantization policy (norm/embed tensor classification, pipeline), and cli.rs also uses `hipfire_gguf::GgufFile` directly.)

**Legacy or possibly dead**

- src/hfhs_diag.rs reads the retired HFHS-v1 Hessian format.
- The `--input *.gguf` branch in cli.rs is a redirect-and-exit, not an importer; gguf_import.rs itself is live code.
- src/bin/ shims exist so the standalone executables still build; tools/ and cli.rs are the real code (`hipfire quantize` calls the same mains).
- 22 examples, mostly *_study.rs probes (opus_*, pool_correction_*, coarse_scale_*), look like one-off experiments. `#[allow(dead_code)]` sits on `ldlq`, `qtip` and `hfhs_diag` in lib.rs.

## crates/hipfire-quant-format

*confidence: high*

Canonical byte contract for the per-tensor HFQ quant_type. Defines the QuantType enum whose integers the quantizer writes and the engine loaders read, so the numbering lives in one place. Also owns the HFA archive format (hfa.rs) and the storage layout (storage.rs).

**Key modules**

- `src/lib.rs`: QuantType enum and its byte mapping (780 lines).
- `src/hfa.rs`: HFA archive reader/writer (583 lines); used by hipfire-quantize's re-export.
- `src/storage.rs`: Storage-layout helpers (288 lines).

**Usage and entry points**

Library only; consumed by hipfire-quantize (writer) and hipfire-runtime plus the arch crates (readers). examples/hfa_probe.rs, hfa_extract.rs, hfa_changed.rs inspect .hfa archives.

**Design intent**

Leaf crate, GPU-agnostic. The lib.rs doc says the byte to DType mapping lives in hipfire_runtime::quant::dtype_for_quant_type, so the runtime depends on this crate and not the reverse. It was split out because readers had hardcoded integers and drifted.

**Possible duplication**

- Hand-coded quant_type integers in readers; also in The lib.rs doc says these were removed by homing the enum here; the QuantType copies in hipfire-quantize/src/tools/ are the remaining local enums (see the hipfire-quantize unit). (Inferred from the doc comment; not re-verified across all arch crates.)

**Legacy or possibly dead**

- HFA archive format is referenced by AGENTS.md / memory as 'refuse .hfa' in some diffusion paths; treat as current but worth confirming.

## crates/hipfire-primitives

*confidence: high*

Dependency-free numeric leaf crate: IEEE half/bf16 conversion, per-256 signed FWHT, and the bf16 Huffman/LUT3 exponent compression, delta16 and lowrank16 predictors. Stated rule: stay zero-dependency and only hold primitives that are cross-cutting.

**Key modules**

- `src/conv.rs`: f16/bf16 <-> f32 conversions (206 lines).
- `src/fwht.rs`: Per-256 signed FWHT and sign generation (129 lines).
- `src/bf16_huff.rs`: Huffman bf16 exponent compression (954 lines); default on disk per memory notes.
- `src/bf16_lut3.rs`: LUT3 exponent compression (401 lines).
- `src/delta16.rs`: Delta16 (LR16 base) format predictor (376 lines).
- `src/lowrank16.rs`: Low-rank base+U·Vᵀ residual predictor (444 lines).

**Usage and entry points**

Library only, imported by about 20 crates including runtime, arch crates, quantize, kvquant, gguf, lora-hfq, train, and xdna. Re-exported at the root of hipfire-quantize (f16_to_f32, cpu_fwht_256, gen_fwht_signs).

**Design intent**

Split out of hipfire-kvquant, whose real job is the KV codec, after the conversions were copy-pasted into a dozen crates (per lib.rs doc). Dependency-free so it can sit under every other crate.

**Possible duplication**

- f16/bf16 conversion and FWHT code; also in crates/hipfire-diffusion/src/quant_decode.rs, crates/hipfire-arch-deepseek4/src/arch.rs, crates/hipfire-rdna/src/dispatch/mod.rs (grep hits for f16/fwht helpers; not verified whether these are copies or calls) (The lib.rs doc says this crate was the cure for copy-paste, so any remaining copies are the open cleanup.)
- Low-rank residual code; also in crates/hipfire-kvquant/src/lowrank.rs (KV low-rank compression) vs crates/hipfire-primitives/src/lowrank16.rs (weight-residual predictor) (Different purposes (KV cache vs weights) with similar names.)

## crates/hipfire-kvquant

*verified against the code*

KVarN KV-cache codec plus deferred cold-tier compaction, and low-rank KV compression algorithms (KQ-SVD, ReCalKV OVC). Leaf crate (depends only on hipfire-primitives); src/lib.rs is just three `pub mod` lines.

**Key modules**

- `src/kvarn.rs`: KVarN codec (653 lines).
- `src/kv_compact.rs`: Deferred cold-tier KV compaction (665 lines).
- `src/lowrank.rs`: KQ-SVD V·Wᵒ basis, ReCalKV OVC recalibration, self-contained f64 linalg (541 lines).
- `examples/`: Five kvarn/value-quant study binaries (precision sweep, rate-distortion, rotation gain, pseudo-decode, value quant treatment).

**Usage and entry points**

Library: hipfire_kvquant::{kvarn, kv_compact, lowrank}. hipfire-quantize re-exports only kvarn and kv_compact. Direct dependents (Cargo.toml): hipfire-runtime, hipfire-rdna, hipfire-train, hipfire-quantize, hipfire-arch-qwen4exp, hipfire-arch-zaya. `lowrank` is used only by hipfire-arch-zaya (src/gpu.rs).

**Design intent**

Codec and compaction logic extracted to a leaf lib so both the quantizer and the engine read path can use it (lib.rs header). `conv` and `fwht` were moved to hipfire-primitives.

**Possible duplication**

- FWHT use in KV rotation; canonical in hipfire-primitives/src/fwht.rs (checked: kv_compact.rs imports `gen_fwht_signs`/`signed_fwht` from primitives; only examples/kvarn_precision_sweep.rs has its own local `fwht_tile`, example-only.)

## crates/hipfire-kld

*confidence: high*

Pure, GPU-independent KL-divergence scoring core: fp64 log-softmax and top-k reduction, KLD-vs-reference math, RefBlock/RefArchive reference formats, HFKSEQ per-chunk results, and the single KldConfig env contract. Its doc says reference build and candidate scoring share this code so they cannot drift.

**Key modules**

- `src/math.rs`: log_z, top_k_log_softmax, score_position (428 lines).
- `src/config.rs`: KldConfig, the env-var contract (HIPFIRE_KLD_SCORING_MODE, HIPFIRE_KLD_TOP_K, HIPFIRE_KV_MODE, HIPFIRE_PREFILL_MAX_BATCH, and others).
- `src/refblock.rs, src/archive.rs, src/hfkseq.rs`: Reference block, archive, and per-chunk result formats.
- `src/meta.rs`: RefMeta header plus compat() guard against cross-version, config, or arch mismatch.
- `src/eval.rs`: Chunk loop with a per-arch forward_chunk closure (288 lines).
- `src/codec.rs`: Blob payload codecs (bit-packed ids; fp16/zstd reserved).

**Usage and entry points**

Library used by hipfire-daemon (kld_eval op), hipfire-daemon-protocol, hipfire-runtime, arch-nemotron and arch-qwen35, hipfire-steer, and hipfire-coexistence (kldref_import). Env-driven through KldConfig.

**Design intent**

Single source of truth so the reference build and scoring cannot diverge; all reductions in f64 over f32 logits per the crate doc. Env reads are concentrated in config.rs, which matches the AGENTS.md config rule, though the env reads here predate or sit outside the hipfire-config schema (to verify).

**Possible duplication**

- KLD env reading; also in crates/hipfire-kld/src/config.rs reads std::env::var directly (lines 89-116); AGENTS.md says settings belong in hipfire-config schema and env is only a layer. (Potential overlap with the config-schema rule.)

**Legacy or possibly dead**

- HFKLDR v1 legacy reference format is handled only in hipfire-coexistence/src/kldref_import.rs (parse_legacy_v1); the producer build_kld_ref was removed in commit 8ad2fec93.

## crates/hipfire-hfq-tooling

*verified against the code*

Offline compose and decompose of HFQM role/feature sidecars (.mtp.hfq, .dflash.hfq, .triattn.hfq, .calib.hfq) into one bundled .hfq and back. Records a provenance manifest so decompose is byte-exact. Does not touch tensor payload bytes.

**Key modules**

- `src/lib.rs`: Everything (3220 lines), and the real implementation: compose_hfq (+ `_with_config_keys[_options]`), decompose_hfq / decompose_hfq_infer / decompose_hfq_auto (+ variants), compose_manifest, component_view, file_component_view, sidecar_tag_from_filename, check_compose_inputs, KNOWN_ROLES, and a private sha256_file. Only the manifest types and constants (ComposeManifest, ComposeComponent, HFQM_COMPOSE_KEY, ...) are re-exported from hipfire_runtime::hfq_compose.

**Usage and entry points**

Library; its only dependent is hipfire-cli: `hipfire model compose` / `decompose` (crates/hipfire-cli/src/commands/model.rs, `ModelCommand::Compose`/`Decompose`) and commands/inspect.rs. Role-group helpers embedded_role_group and sidecar_role_group (the `+role` embedded-marker convention). The manifest lives under the HFQM_COMPOSE_KEY (`hipfire_compose`) metadata key. Depends on hipfire-runtime (hfq writer, module table) and hipfire-quant-format; the arch registry is injected as a `RoleConfigKeys` map so the crate stays arch-agnostic.

**Design intent**

Packaging granularity only, orthogonal to hipfire optimize (lib.rs doc). Writing (compose/decompose) lives here; the runtime's hfq_compose module holds the manifest types plus the read-side `HfqFileComponentView` / `compose_manifest_from_metadata` that the loaders (hipfire-serving-core load.rs, dflash.rs, triattn.rs) use to read a bundle in place.

**Possible duplication**

- Compose/sidecar logic; also in crates/hipfire-runtime/src/hfq_compose.rs (checked: not a duplicate writer. The runtime owns the manifest types and read-side views, this crate owns compose/decompose. Both define a `file_component_view`-style function (runtime hfq_compose.rs:352, tooling lib.rs:552), the one place to check for drift. hfq.rs, cli model.rs and serving-core load.rs are callers.)
- sha256_file; also in crates/hipfire-hfq-tooling/src/lib.rs:677 (sync, private); crates/hipfire-hub/src/lib.rs:268 (async); crates/hipfire-coexistence/src/induction/recipe.rs:28 (sync, pub) (checked: three copies of the same helper in offline crates.)

## crates/hipfire-gguf

*verified against the code*

Standalone offline GGUF codec: mmap-based parser (`memmap2`), tensor dequant to f32, GGUF tensor-name to safetensors-name mapping, and metadata to config.json extraction. Kept off the inference dependency surface per AGENTS.md (GGUF is import-only).

**Key modules**

- `src/lib.rs`: Whole crate (871 lines): GgmlType, MetaValue, TensorInfo, GgufFile (`open`, `tensor_data`, `meta`), tensor_to_f32, gguf_to_safetensors_name, config_json_from_gguf, gguf_meta_to_json, mv_to_json.

**Usage and entry points**

Library only. Dependents: hipfire-quantize (gguf_import.rs, cli.rs) and hipfire-coexistence (GGUF LoRA import in lora_import.rs and `import gguf`). No CLI of its own. Depends on hipfire-primitives.

**Design intent**

Dedicated codec crate so GGUF stays out of the runtime; quantize's cli.rs aliases it as `gguf_input`.

**Possible duplication**

- GGUF import helpers; also in crates/hipfire-quantize/src/gguf_import.rs (is_gguf_input, gguf_is_norm_tensor, gguf_is_embed_tensor are defined there, not in quant_plan.rs) (checked: these are import policy on top of this codec, not copies of it. The runtime mentions were not opened.)

**Legacy or possibly dead**

- None found. Note the GGUF re-quantization pipeline stays in hipfire-quantize's library (gguf_import.rs), driven by `hipfire-coexistence import gguf`.

## crates/hipfire-lora-hfq

*verified against the code*

Binary .lora.hfq container for hipfire-steer LoraAdapter: serialize a rank-1-per-delta adapter as HFQM tensors (a, b) plus JSON provenance, read it back, detect and read a bundled LoRA, and bundle an adapter onto a base model.

**Key modules**

- `src/lib.rs`: write_lora_hfq, read_lora_hfq, read_lora_any, merge_lora_into_model, detect_bundled_lora_offset, read_bundled_lora, LORA_BUNDLE_MAGIC (`HFBNDLRA`) (506 lines). Note `merge_lora_into_model` appends the serialized adapter to a copy of the base .hfq as a bundled section; it does not add deltas into weights.
- `examples/weight_patch_fidelity.rs`: Fidelity check for weight patches (104 lines).

**Usage and entry points**

Library. Callers: hipfire-coexistence cli.rs (`lora export` -> write_lora_hfq, `lora merge` -> merge_lora_into_model, `lora convert` -> read_lora_any), hipfire-daemon (handlers/lora.rs read_lora_any, handlers/lifecycle.rs read_bundled_lora), and hipfire-arch-qwen4exp (serving.rs read_lora_any). hipfire-quantize is only a dev-dependency here.

**Design intent**

Separate crate to avoid a cycle: hipfire-steer must not depend on hipfire-runtime, which depends on the arch crates that depend on steer. The doc points to docs/plans/2026-06-30-abliteration-lora.md.

**Possible duplication**

- LoRA import/merge logic; also in crates/hipfire-coexistence/src/lora_import.rs (794 lines) and crates/hipfire-quantize/src/lora_merge.rs (checked: not the same thing. lora_import converts external GGUF/PEFT/projection-edit adapters into .lora.hfq; quantize's lora_merge folds a .lora.hfq delta into source-precision weights before quantizing, and re-reads the v2 metadata itself because quantize cannot depend on this crate. The bundling `merge_lora_into_model` here is a third, byte-level operation.)

## crates/hipfire-coexistence

*verified against the code*

The offline compatibility and induction crate: the hipfire-coexistence binary. Holds CLI orchestration for calibration, induction (two-pass quantize, manifests, preflight, recipes), artifact compare/import/export, safetensors and GGUF interop, KLD reference import, router profiling, calibration audit, and repack. Keeps the zero-GPU half; the engine lives in hipfire-runtime.

**Key modules**

- `src/cli.rs`: Subcommand dispatch, `run(args)` matching (group, op) (718 lines); the 'hub is retired' message is here, and the lora export/merge/convert and import gguf handlers are defined here.
- `src/induction/`: mod, orchestrate (763), two_pass (909), preflight (781), recipe (294), manifest (311); port of scripts/induct_model.py and two_pass_quantize.py.
- `src/repack.rs`: Archive repack and checksum verify (2573 lines), the largest file.
- `src/calibration_compare.rs, src/calibration_audit.rs, src/router_profile.rs`: Calibration diff, audit, and MoE router profiler (1000-1500 lines each).
- `src/export_safetensors.rs, src/import_safetensors.rs, src/lora_import.rs, src/kldref_import.rs, src/hub_archive.rs, src/download.rs, src/calibrate.rs, src/artifact.rs, src/residual_compare.rs`: Interop, export, and import tools plus the download front door (download.rs and hub_archive.rs are the callers of hipfire-hub).

**Usage and entry points**

Binary hipfire-coexistence (src/bin/hipfire-coexistence.rs, 8-line shim). `cli::run` groups: `calibrate`; `artifact {inspect, audit-calibration, compare-calibration, compare-calibration-stability, moe-router-profile, import-kldref, compare-residuals}`; `induct`; `two-pass`; `lora {export, merge, convert}`; `import {gguf, safetensors}`; `export safetensors`; `repack`; `download <org/name>`; the retired `hub`; and, on Linux, `npu pair-hfp`. Its only dependent is hipfire-cli, which exposes it as `hipfire convert ...` (and `hipfire download`/`repack`). `invoked_as()` returns `hipfire convert` or `hipfire-coexistence` depending on the executable's file stem, for usage text and the GPU lock holder line; `tool_argv(subcommand, legacy_bin)` makes induction spawn the `hipfire` executable itself when running as `hipfire`, else the legacy binary path.

**Design intent**

AGENTS.md puts format conversion and interop here, not in the daemon. The calibrate engine lives in hipfire-runtime::calibration::layer_stream, and this crate drives it so both the daemon and the CLI produce the same artifact. Depends on hipfire-hub, hipfire-gguf, hipfire-kld, hipfire-lora-hfq, hipfire-quant-format, hipfire-primitives, hipfire-hash, hipfire-quantize (gguf pipeline, induction), hipfire-runtime, hipfire-lock, several arch crates, and (Linux) hipfire-xdna. It is not zero-dependency on the GPU stack at build time even though its own logic is the offline half.

**Possible duplication**

- sha256_file; also in crates/hipfire-coexistence/src/induction/recipe.rs:28; also crates/hipfire-hub/src/lib.rs:268 and crates/hipfire-hfq-tooling/src/lib.rs:677 (checked: three copies of the same helper.)
- Calibration engine; also in crates/hipfire-runtime/src/calibration/ (layer_stream) and the coexistence calibrate.rs / induction/two_pass.rs that drive it (checked as far as the split goes: intended per AGENTS.md; driver logic was not compared line by line.)

**Legacy or possibly dead**

- cli.rs: the 'hub' subcommand is retired and returns an error that points to 'hipfire download'.
- tool_argv(subcommand, legacy_bin) keeps a CWD-relative legacy binary path as the fallback when running as the standalone hipfire-coexistence binary.
- kldref_import.rs parses the legacy HFKLDR v1 reference format whose producer was removed (8ad2fec93).
- calibration_audit.rs keeps a legacy_admitted_capture_points counter.
- induction/orchestrate.rs notes retired boolean format flags.

## crates/hipfire-hub

*verified against the code*

Reliable HuggingFace fetch, verify, and repair. Every byte is hashed on the way in, and a file appears at its final path only after its digest matches. This is the recovery path for the RAID0 model store, which has no redundancy. Offline tooling, never linked into the daemon.

**Key modules**

- `src/lib.rs`: Public API (885 lines): Error, RepoFile, list_files (async, HF API), free_space, preflight, sha256_file, git_blob_sha1_file, ByteSink, StreamProgress, fetch_file[_streamed[_ranged]], fetch_range.
- `src/run.rs`: Streamed download runner with resume (555 lines); `run::fetch` and `fetch_file_streamed_with_retry` are what coexistence calls.
- `src/chunks.rs`: ChunkHasher and ChunkTable for chunk-level verification (289 lines).
- `src/cache.rs`: HF cache layout handling (296 lines): `Store` with blob/snapshot/ref paths, orphan `.part` adoption and stale sweep.
- `tests/fault_injection.rs`: Fault-injection tests (849 lines).

**Usage and entry points**

Library; hipfire-coexistence is its only dependent (download.rs, hub_archive.rs, repack.rs uses ChunkHasher/ChunkTable). The user-facing front door is `hipfire download <org/name>` with --raw, --revision, --include, --jobs, plus `hipfire repack --input <archive> --check`. Writes ~/.hipfire/models/*.hfa or, with --raw, the HF cache layout (flags are as documented in AGENTS.local.md; not re-traced through the clap definitions).

**Design intent**

Verify-before-visible is the core invariant. Fault-injection tests (tests/fault_injection.rs) exist because silently wrong files are the failure to avoid. Uses reqwest (rustls) + tokio, sha256 for LFS files and git blob SHA-1 for non-LFS files, blake3 for chunk tables.

**Possible duplication**

- sha256_file; also in crates/hipfire-hub/src/lib.rs:268 (async) vs crates/hipfire-hfq-tooling/src/lib.rs:677 and crates/hipfire-coexistence/src/induction/recipe.rs:28 (sync) (checked: same hash, async vs sync.)

**Legacy or possibly dead**

- The 'hub fetch/verify/repair' command group was retired (commit acec8c2ce per AGENTS.local.md; the retirement message is in coexistence cli.rs); this crate remains as the library behind 'download'.

## crates/hipfire-hash

*verified against the code*

Stable hashing primitives for model identity and evidence contracts: file hash, a fallback for unavailable files, a byte hash, and a deterministic score from a string.

**Key modules**

- `src/lib.rs`: Whole crate (93 lines): file_hash, stable_hash_file_fallback, stable_hash_bytes, stable_score.

**Usage and entry points**

Library with no dependencies; dependents (Cargo.toml): hipfire-coexistence, hipfire-eval, hipfire-evidence, hipfire-model, hipfire-runtime (calibration/layer_stream.rs uses file_hash and stable_hash_bytes). hipfire-eval also uses stable_score in executor_mock.rs.

**Design intent**

Tiny leaf for hashing that must be stable across runs and machines, so evidence and model identity agree.

**Possible duplication**

- Stable hash; also in crates/hipfire-runtime/src/calibration/contracts.rs:212 (private fn stable_hash, FNV-like over u64 state); crates/hipfire-hash/src/lib.rs stable_hash_bytes (checked: the runtime one is a private 64-bit FNV-1a-style loop used for sample ordering, a different purpose from the identity hashes here.)
- sha256 of files; also in see the sha256_file entries above (hipfire-hash does not provide sha256, so the crates do not share it.)

## Cross-cutting notes

- Repeated helpers (checked): sha256_file exists in three offline crates (hipfire-hub async, hipfire-hfq-tooling sync, hipfire-coexistence induction/recipe.rs). A stable hash exists in hipfire-hash and privately in hipfire-runtime calibration/contracts.rs.
- QuantType is redefined locally in hipfire-quantize tools (dspark_convert, mtp_extract) and hipfire-train examples, even though hipfire-quant-format is the declared canonical byte contract (checked: the copies are narrow 2-4 variant subsets).
- f16/bf16 conversion and FWHT are meant to live only in hipfire-primitives, but the only verified copies are `f32_to_f16_bits` in hipfire-diffusion and hipfire-arch-deepseek4; the quantizer re-exports and has f64/inverse FWHT variants.
- GGUF: hipfire-gguf is the codec; the re-quantization pipeline (gguf_import.rs) stays in hipfire-quantize's library and is driven by `hipfire-coexistence import gguf`. The quantize binary only redirects `--input *.gguf` (checked).
- Compose/sidecar logic is split: hipfire-hfq-tooling holds compose/decompose; hipfire-runtime hfq_compose holds the manifest types and read-side views (checked; tooling is not a thin re-export).
- Config discipline: hipfire-kld reads std::env directly in config.rs, which AGENTS.md says should go through the hipfire-config schema layer.
- Legacy paths are kept deliberately: the 'hub' subcommand is retired, the HFKLDR v1 KLD reference import is still parsed, and HFHS-v1 Hessian diagonals are still read. Standalone-binary shims remain in hipfire-quantize/src/bin and hipfire-coexistence invoked_as().
