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

*confidence: medium*

Offline quantizer: turns FP16/BF16/FP32 or GGUF/safetensors weights (plus optional Hessian/imatrix calibration) into .hfq artifacts. Owns the codecs (oq/mq/qtip/lloyd), LDLQ/GPTQ error feedback, K-map/mixed-precision planning, HFQ output writing, and the artefact-conversion tools. Ships a library (the codecs are reused by hipfire-diffusion) plus several binaries.

**Key modules**

- `src/cli.rs`: ~20k-line CLI driver; the bulk of the crate and the main place where format/flag logic is wired.
- `src/codecs.rs`: Pure quant codecs and packers (3170 lines).
- `src/ldlq.rs`: LDLQ error-feedback quantization (2438 lines).
- `src/gptq.rs`: GPTQ-style calibration quantization (1659 lines).
- `src/hfq_out.rs`: Writes .hfq containers (2074 lines).
- `src/qtip.rs`: QTIP trellis encoder used by the qtip3/qtip4 family; GPU encoder used only when a device is autodetected.
- `src/hessian_io.rs`: Read/write of .hessian calibration sidecars.
- `src/gguf_import.rs`: GGUF->hfq import pipeline; per its own doc, the user-facing importer belongs in hipfire-coexistence and this keeps only a deprecation shim.
- `src/quant_plan.rs, src/mixed_precision.rs, src/opus_lowbit.rs, src/roughquant.rs, src/rotate.rs, src/lora_merge.rs`: K-map/mixed-precision planning, low-bit Opus variants, RoughQuant, rotations, LoRA merge.
- `src/tools/`: Former standalone binaries (dflash_convert, mtp_extract, dspark_convert) now library modules; src/bin/ holds thin shims.
- `src/fixture.rs, src/hfhs_diag.rs`: Tiny fixture generator; diagonal-only reader for the retired HFHS-v1 Hessian format.
- `src/bin/hipfire-quantize.rs`: Main binary; also an example entry point (`hipfire-quantize --input ... --output ... --format ...`).

**Usage and entry points**

Binary hipfire-quantize (src/bin/hipfire-quantize.rs) with --input <dir|.gguf|.hfq> --output --format; extra bins dflash_convert, draft_to_mq4, dspark_convert, mq4_merge_mtp; library modules used by hipfire-diffusion; ~30 studies/probes under examples/. Run through hipfire lock per AGENTS.md (non-daemon GPU binary, does not self-lock). Also invoked by hipfire-coexistence and hipfire-cli.

**Design intent**

Library/binary split was done so codecs could be shared with hipfire-diffusion (lib.rs doc). GPU is an optional feature (gpu -> hipfire-rdna) with CPU beam fallback, so the quantizer is buildable on HIP-less machines. Format byte identity is delegated to hipfire-quant-format and FWHT/f16 to hipfire-primitives, per the lib.rs re-exports. Sits on the offline side of the AGENTS.md line: it rewrites bytes and runs calibration forwards, but its GPU work is quantization, not serving.

**Possible duplication**

- QuantType enum redefined locally; also in crates/hipfire-quant-format/src/lib.rs:37 (canonical); local copies at crates/hipfire-quantize/src/tools/dspark_convert.rs:192 and crates/hipfire-quantize/src/tools/mtp_extract.rs:200; also crates/hipfire-train/examples/dspark_export.rs:63 (Local copies may be intentionally narrower; check whether they map to the canonical byte values.)
- f16/bf16 and FWHT helpers re-exported vs local copies; also in crates/hipfire-primitives/src/conv.rs and fwht.rs (canonical); crates/hipfire-quantize/src/gptq.rs and codecs.rs and cli.rs also reference FWHT, and crates/hipfire-rdna/src/dispatch/mod.rs has a fwht hit (Not verified line by line whether these are copies or calls.)
- GGUF helpers in the quantizer; also in crates/hipfire-gguf/src/lib.rs (gguf_to_safetensors_name, config_json_from_gguf) (gguf_import.rs itself delegates to hipfire-gguf; the doc comment flags the leftover shim as endgame cleanup.)

**Legacy or possibly dead**

- src/hfhs_diag.rs reads the retired HFHS-v1 Hessian format.
- src/gguf_import.rs keeps a deprecation shim for --input *.gguf.
- src/bin/ shims kept only so the old standalone executables still build; tools/ is the real code.
- src/bin/hipfire-quantize.rs is a shim pointing at the same entry point.
- Dozens of examples/*study*.rs probes look like one-off experiments (opus_*, pool_correction_*).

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

*confidence: medium*

KVarN KV-cache codec plus deferred cold-tier compaction, and low-rank KV compression algorithms (KQ-SVD, ReCalKV OVC). Used by the offline quantizer and the engine's KV read path.

**Key modules**

- `src/kvarn.rs`: KVarN codec (653 lines).
- `src/kv_compact.rs`: Deferred cold-tier KV compaction (665 lines).
- `src/lowrank.rs`: KQ-SVD V·Wᵒ basis, ReCalKV OVC recalibration, self-contained f64 linalg (541 lines).
- `examples/`: Five kvarn/value-quant study binaries (precision sweep, rate-distortion, rotation gain, pseudo-decode, value quant treatment).

**Usage and entry points**

Library: hipfire_kvquant::{kvarn, kv_compact, lowrank}. Re-exported from hipfire-quantize. Used at runtime by hipfire-runtime and arch crates (qwen4exp, zaya, train, rdna dependencies).

**Design intent**

Codec and compaction logic kept out of the runtime hot path but shared by the offline tool and the engine read path. Numeric primitives were moved to hipfire-primitives. Memory notes say KVarN is the new KV direction.

**Possible duplication**

- FWHT use in KV rotation; also in crates/hipfire-kvquant/examples/kvarn_precision_sweep.rs also calls FWHT; canonical in hipfire-primitives/src/fwht.rs (Example-only.)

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

*confidence: medium*

Offline compose and decompose of HFQM role/feature sidecars (.mtp.hfq, .dflash.hfq, .triattn.hfq, .calib.hfq) into one bundled .hfq and back. Records a provenance manifest so decompose is byte-exact. Does not touch tensor payload bytes.

**Key modules**

- `src/lib.rs`: Everything (3220 lines): compose_hfq, decompose_hfq (re-exported from hipfire_runtime::hfq_compose), compose_manifest, component_view, sidecar_tag_from_filename, check_compose_inputs, sha256_file.

**Usage and entry points**

Library used by hipfire-cli (the compose/decompose commands). Sidecar role-group helpers embedded_role_group and sidecar_role_group. HFQM_COMPOSE_KEY metadata key.

**Design intent**

Packaging granularity only, orthogonal to hipfire optimize. Its public API is a thin re-export of hipfire-runtime::hfq_compose, so the core implementation sits in the runtime crate and this crate adds the offline tooling and checks around it.

**Possible duplication**

- Compose/sidecar discovery logic; also in crates/hipfire-runtime/src/hfq_compose.rs (re-exported here), crates/hipfire-runtime/src/hfq.rs, crates/hipfire-runtime/src/lib.rs, crates/hipfire-cli/src/commands/model.rs, crates/hipfire-serving-core/src/load.rs (grep hits on hfq_compose/compose_hfq) (Inferred from grep hits; the first two are the most likely overlap.)
- sha256_file; also in crates/hipfire-hfq-tooling/src/lib.rs:677 (sync); crates/hipfire-hub/src/lib.rs:268 (async); crates/hipfire-coexistence/src/induction/recipe.rs:28 (Three copies of the same helper in offline crates.)

## crates/hipfire-gguf

*confidence: medium*

Standalone offline GGUF codec: parser, tensor dequant to f32, GGUF tensor-name to safetensors-name mapping, and metadata to config.json extraction. Kept off the inference dependency surface per AGENTS.md (GGUF is import-only).

**Key modules**

- `src/lib.rs`: Whole crate (871 lines): GgmlType, MetaValue, TensorInfo, GgufFile, tensor_to_f32, gguf_to_safetensors_name, config_json_from_gguf, gguf_meta_to_json.

**Usage and entry points**

Library only, used by hipfire-coexistence (import gguf) and hipfire-quantize (gguf_import.rs). No CLI of its own.

**Design intent**

Dedicated codec crate so GGUF stays out of the runtime. The quantize copy is flagged as the endgame move to this shared crate.

**Possible duplication**

- GGUF import helpers; also in crates/hipfire-quantize/src/gguf_import.rs and crates/hipfire-quantize/src/quant_plan.rs (is_gguf_input, gguf_is_norm_tensor, gguf_is_embed_tensor); crates/hipfire-runtime/src/bf16_loader.rs and crates/hipfire-runtime/src/quant.rs also mention GGUF (Grep hits only; the runtime mentions may just be doc or detection code. Not verified.)

**Legacy or possibly dead**

- hipfire-quantize/src/gguf_import.rs is a deprecation shim in front of the pipeline that the comments say should move to hipfire-coexistence.

## crates/hipfire-lora-hfq

*confidence: medium*

Binary .lora.hfq container for hipfire-steer LoraAdapter: serialize a rank-1 residual adapter as HFQM tensors (a, b) plus JSON provenance, read it back, detect and read a bundled LoRA, and merge into a base model.

**Key modules**

- `src/lib.rs`: write_lora_hfq, read_lora_hfq, read_lora_any, merge_lora_into_model, detect_bundled_lora_offset, read_bundled_lora (506 lines).
- `examples/weight_patch_fidelity.rs`: Fidelity check for weight patches (104 lines).

**Usage and entry points**

Library; used by hipfire-coexistence (cli.rs, lora import/export) and hipfire-daemon, plus hipfire-arch-qwen4exp (weight patches for paged experts).

**Design intent**

Separate crate to avoid a cycle: hipfire-steer must not depend on hipfire-runtime, which depends on the arch crates that depend on steer. The doc points to docs/plans/2026-06-30-abliteration-lora.md.

**Possible duplication**

- LoRA import/merge logic; also in crates/hipfire-coexistence/src/lora_import.rs (794 lines) and crates/hipfire-quantize/src/lora_merge.rs (Possible overlap in merge-into-model; not verified line by line.)

## crates/hipfire-coexistence

*confidence: medium*

The offline compatibility and induction crate: the hipfire-coexistence binary. Holds CLI orchestration for calibration, induction (two-pass quantize, manifests, preflight, recipes), artifact compare/import/export, safetensors and GGUF interop, KLD reference import, router profiling, calibration audit, and repack. Keeps the zero-GPU half; the engine lives in hipfire-runtime.

**Key modules**

- `src/cli.rs`: Subcommand dispatch (718 lines); the 'hub is retired' message is here.
- `src/induction/`: mod, orchestrate (763), two_pass (909), preflight (781), recipe (294), manifest (311); port of scripts/induct_model.py and two_pass_quantize.py.
- `src/repack.rs`: Archive repack and checksum verify (2573 lines), the largest file.
- `src/calibration_compare.rs, src/calibration_audit.rs, src/router_profile.rs`: Calibration diff, audit, and MoE router profiler (1000-1500 lines each).
- `src/export_safetensors.rs, src/import_safetensors.rs, src/lora_import.rs, src/kldref_import.rs, src/hub_archive.rs, src/download.rs, src/calibrate.rs, src/artifact.rs, src/residual_compare.rs`: Interop, export, and import tools plus the download front door.

**Usage and entry points**

Binary hipfire-coexistence (src/bin/hipfire-coexistence.rs). Subcommands: calibrate, artifact import/export, import gguf/safetensors, download, repack, lora import, induction. Also reached through hipfire-cli via tool_argv. invoked_as() detects legacy argv[0] names.

**Design intent**

AGENTS.md puts format conversion and interop here, not in the daemon. The calibrate engine lives in hipfire-runtime::calibration::layer_stream, and this crate drives it so both the daemon and the CLI produce the same artifact. Depends on hipfire-hub, hipfire-gguf, hipfire-kld, hipfire-lora-hfq, hipfire-quant-format, hipfire-primitives, and hipfire-hash.

**Possible duplication**

- sha256_file; also in crates/hipfire-coexistence/src/induction/recipe.rs:28; also crates/hipfire-hub/src/lib.rs:268 and crates/hipfire-hfq-tooling/src/lib.rs:677 (Three copies of the same helper.)
- Calibration engine; also in crates/hipfire-runtime/src/calibration/ (layer_stream) and the coexistence calibrate.rs / induction/two_pass.rs that drive it (Intended split per AGENTS.md, not a duplicate; flag only if the driver logic is copied.)

**Legacy or possibly dead**

- cli.rs: the 'hub' subcommand is retired and returns an error that points to 'hipfire download'.
- invoked_as() and tool_argv(subcommand, legacy_bin) keep the old standalone binary names working.
- kldref_import.rs parses the legacy HFKLDR v1 reference format whose producer was removed (8ad2fec93).
- calibration_audit.rs keeps a legacy_admitted_capture_points counter.
- induction/orchestrate.rs notes retired boolean format flags.

## crates/hipfire-hub

*confidence: medium*

Reliable HuggingFace fetch, verify, and repair. Every byte is hashed on the way in, and a file appears at its final path only after its digest matches. This is the recovery path for the RAID0 model store, which has no redundancy. Offline tooling, never linked into the daemon.

**Key modules**

- `src/lib.rs`: Public API: Error, RepoFile, free_space, preflight, StreamProgress, sha256_file (885 lines).
- `src/run.rs`: Streamed download runner with resume (555 lines).
- `src/chunks.rs`: ChunkHasher and ChunkTable for chunk-level verification (289 lines).
- `src/cache.rs`: HF cache layout handling (296 lines).
- `tests/fault_injection.rs`: Fault-injection tests (849 lines).

**Usage and entry points**

Library. Used by hipfire-coexistence (download, hub_archive). The user-facing front door is `hipfire download <org/name>` with --raw, --revision, --include, --jobs, plus `hipfire repack --check`. Writes ~/.hipfire/models/*.hfa or the HF cache layout.

**Design intent**

Verify-before-visible is the core invariant. Mirrors the AGENTS.local.md guidance that the network is unreliable and hf download is unsafe here. Fault-injection tests exist because silent wrong files are the failure to avoid.

**Possible duplication**

- sha256_file; also in crates/hipfire-hub/src/lib.rs:268 (async) vs crates/hipfire-hfq-tooling/src/lib.rs:677 and crates/hipfire-coexistence/src/induction/recipe.rs:28 (sync) (Async/sync pair of the same hash.)

**Legacy or possibly dead**

- The 'hub fetch/verify/repair' command group was retired (commit acec8c2ce per AGENTS.local.md); this crate remains as the library behind 'download'.

## crates/hipfire-hash

*confidence: medium*

Stable hashing primitives for model identity and evidence contracts: file hash, a fallback for unavailable files, a byte hash, and a deterministic score from a string.

**Key modules**

- `src/lib.rs`: Whole crate (93 lines): file_hash, stable_hash_file_fallback, stable_hash_bytes, stable_score.

**Usage and entry points**

Library used by hipfire-coexistence, hipfire-eval, hipfire-evidence, hipfire-model, and hipfire-runtime.

**Design intent**

Tiny leaf for hashing that must be stable across runs and machines, so evidence and model identity agree.

**Possible duplication**

- Stable hash; also in crates/hipfire-runtime/src/calibration/contracts.rs:212 (private fn stable_hash, FNV-like over u64 state); crates/hipfire-hash/src/lib.rs stable_hash_bytes (Two stable hash functions with different outputs; the runtime one is private to calibration contracts.)
- sha256 of files; also in see the sha256_file entries above (hipfire-hash does not provide sha256, so the crates do not share it.)

## Cross-cutting notes

- Repeated helpers: sha256_file exists in three offline crates (hipfire-hub async, hipfire-hfq-tooling sync, hipfire-coexistence induction/recipe.rs). A stable hash exists in hipfire-hash and privately in hipfire-runtime calibration/contracts.rs.
- QuantType is redefined locally in hipfire-quantize tools (dspark_convert, mtp_extract) and hipfire-train examples, even though hipfire-quant-format is the declared canonical byte contract.
- f16/bf16 conversion and FWHT are meant to live only in hipfire-primitives, but grep shows calls or copies across the quantizer, diffusion, rdna and arch crates.
- GGUF helpers are split between hipfire-gguf (intended home) and the quantizer's gguf_import.rs / quant_plan.rs, with a deprecation shim left behind.
- Compose/sidecar logic is split between hipfire-hfq-tooling (a thin re-export) and the core in hipfire-runtime hfq_compose.
- Config discipline: hipfire-kld reads std::env directly in config.rs, which AGENTS.md says should go through the hipfire-config schema layer.
- Legacy paths are kept deliberately: the 'hub' subcommand is retired, the HFKLDR v1 KLD reference import is still parsed, and HFHS-v1 Hessian diagonals are still read. Standalone-binary shims remain in hipfire-quantize/src/bin and hipfire-coexistence invoked_as().
