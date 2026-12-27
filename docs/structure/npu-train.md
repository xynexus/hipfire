# NPU, training and steering

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These six crates form the NPU/accelerator and steering/analysis side of hipfire. hipfire-xdna is the low-level AMD XDNA device layer (DRM ioctls, BOs, command submission) and carries many NPU kernel wrappers; hipfire-npu sits above it as a pure, hardware-free admission and inventory policy layer, which keeps the policy testable without a device. hipfire-train is a standalone GPU training and calibration stack (autograd-style ops, drafter trainers, rotation learning, QAT binary) that depends on the rdna/runtime/model crates and is driven by the daemon or by its own binary. hipfire-hneurons is a small host-only math core for H-Neuron identification. hipfire-steer is the activation-steering and adapter state plus generic driver, and hipfire-steer-harness is the thin daemon-backed adapter and CLI that drives it, plus the H-Neuron probe binary.

Dependency shape: xdna -> npu -> (qwen35, daemon, serving-core); steer and hneurons are called from arch forwards (gemma3, qwen35, qwen4exp) and the daemon; steer-harness depends on steer, hneurons, config, the daemon adapter and protocol. Most of the examples directories are verification/bench binaries, not tests, so they are the de facto test surface for hipfire-xdna and hipfire-train.

## Units

- [`crates/hipfire-xdna`](#crateshipfire-xdna)
- [`crates/hipfire-npu`](#crateshipfire-npu)
- [`crates/hipfire-train`](#crateshipfire-train)
- [`crates/hipfire-hneurons`](#crateshipfire-hneurons)
- [`crates/hipfire-steer`](#crateshipfire-steer)
- [`crates/hipfire-steer-harness`](#crateshipfire-steer-harness)

## crates/hipfire-xdna

*size: ~39.5k total (xdna src ~19.6k; examples ~20k); confidence: high*

AMD XDNA (Ryzen AI NPU) device and dispatch layer. Talks to the in-tree amdxdna DRM driver through ioctls on /dev/accel/accelN: telemetry (power, column utilization, TOPS, clocks), hardware-context creation, BO allocation and dma-buf import/export, command submission and syncobj waits. On top of that it holds a large set of NPU kernel wrappers (GEMM variants, GEGLU/SwiGLU, Opus quant GEMM, resident FFN and embedding layers, Qwen3 encoder pieces, DFlash body, segmented attention). Non-Linux targets compile but return XdnaError::Unsupported.

**Key modules**

- `crates/hipfire-xdna/src/lib.rs`: XdnaDevice (open_default/open_path), telemetry structs NpuSensors/NpuResourceInfo/NpuClocks, ioctl wrappers for hwctx, exec_cmd, syncobj, BO alloc, dmabuf. Re-exports the module tree; Linux impl in a cfg-gated imp module.
- `crates/hipfire-xdna/src/submit.rs, xclbin.rs, kernel.rs`: Command submission plumbing, xclbin/instr artifact loading, and kernel handle abstractions that the kernel wrappers sit on.
- `crates/hipfire-xdna/src/gemm*.rs (gemm, gemm_fullk, gemm_staged_fullk, gemm_whole, gemm_whole_scaled, gemm_mp, gemm_r14)`: Seven GEMM dispatch variants differing by tiling/fullK/staging and scaling; lib.rs documents them as one family (by module name; per-variant differences inferred from names and sizes).
- `crates/hipfire-xdna/src/opus.rs, opus_hfp.rs`: Opus quant NPU GEMM path (opus.rs ~1830 lines, largest file) and its HFP variant.
- `crates/hipfire-xdna/src/resident_ffn.rs, resident_ffn_w8.rs, resident_embedding_layer.rs, resident_attention_w8.rs`: Layer-resident FFN, attention and embedding paths that keep weights/activations on device across calls.
- `crates/hipfire-xdna/src/qwen3_*.rs, embedding_*.rs, full_embedding_encoder.rs, dflash_body.rs, segmented_attention.rs`: Model-specific NPU op wrappers (Qwen3 head-norm/RoPE, SwiGLU, pack, projection, final pool; EmbeddingGemma attention and norms; DFlash drafter body).
- `crates/hipfire-xdna/examples/ (89 files) and examples/common/npy.rs`: Verify, bench and probe binaries (npu_*_verify, npu_*_bench, dflash_*, npu_info, npu_busy). Behavioural smoke tests for the device layer; mostly hardware-gated.

**Usage and entry points**

Library consumers: hipfire-npu (admission), hipfire-rdna, hipfire-runtime, hipfire-serving-core, hipfire-sysinfo, hipfire-cli (doctor.rs), hipfire-coexistence, hipfire-arch-embeddinggemma, and hipfire-arch-qwen35 (via xdna1_ffi.rs, inferred). Entry types: XdnaDevice::open_default(), XdnaDevice::sensors()/resource_info()/clocks(). Examples under examples/ are the main executable surface.

**Design intent**

lib.rs states the boundary: this crate is the device layer and hipfire-npu is the pure admission policy above it, which keeps policy testable without hardware. Telemetry is read-only today; the doc says xclbin load and AIE dispatch are 'future modules' but most dispatch is already present. The per-kernel modules are split by model op (Qwen3, EmbeddingGemma, DFlash) rather than by hardware primitive, so each arch can compose its own chain. Design-doc pointers in docs/npu/ (NPU-RESULTS.md, npu-kernel-design-guide.md, wire-in-amdxdna-command-submission.md, npu-gpu-dmabuf-interop.md).

**Possible duplication**

- Multiple GEMM dispatch entry points with overlapping tiling/staging logic; also in crates/hipfire-xdna/src/gemm.rs, gemm_fullk.rs, gemm_staged_fullk.rs, gemm_whole.rs, gemm_whole_scaled.rs, gemm_mp.rs, gemm_r14.rs (inferred from names and file sizes; not diffed)
- Parallel NPU FFI for rmsnorm/softmax handle caches (Mutex<HashMap> of raw handles); also in crates/hipfire-arch-qwen35/src/xdna1_ffi.rs (rmsnorm_handle_for, softmax_handle_for) versus the typed wrappers in crates/hipfire-xdna/src/ (seen by name only)
- Embedding-attention and qkv-attention logic appears in both the generic segmented_attention and embedding_attention/embedding_qkv_attention_opus modules; also in crates/hipfire-xdna/src/segmented_attention.rs vs embedding_attention.rs (inferred from names, not verified)

**Legacy or possibly dead**

- Doc comment in lib.rs references 'hipfire-rocm' as the ROCm device layer; the repo now uses hipfire-rdna and hip-bridge, so the reference looks stale.
- Examples directory holds 89 one-off verify/bench binaries (many dflash_*/npu_embedding_*_verify variants). Several are likely superseded sweeps; not checked individually.
- lib.rs says xclbin/instr load and AIE dispatch are 'future modules', which is out of date because submit.rs, xclbin.rs and kernel.rs exist.

**Documentation gaps**

- No crate-level doc on the kernel wrapper families (which ones are production, which are experimental).
- No index mapping the 89 examples to the modules they verify.

## crates/hipfire-npu

*size: ~700 (lib.rs) + 1 example; confidence: high*

Pure, hardware-free policy layer for NPU module opt-in. Decides whether an NPU module (e.g. XDNA SwiGLU) has the artifacts it needs to be admitted, builds accelerator inventory records, and models embedding-image cache keys and manifests. Live device presence is passed in as an XdnaHardwareProbe value (detected via hipfire-xdna) so the policy stays unit-testable without a device.

**Key modules**

- `crates/hipfire-npu/src/lib.rs`: Single-file crate (~700 lines). Contains NpuModuleTarget, XdnaModuleArtifacts (xclbin + instr pair, complete()), XdnaInventoryConfig (from_env), XdnaHardwareProbe (absent/present/detect), xdna_inventory_devices, NpuModuleAdmission, xdna_swiglu_admission, npu_module_admission_json, and EmbeddingModelGeometry / EmbeddingImageCacheKey / resolve_embedding_image.
- `crates/hipfire-npu/examples/npu_inventory.rs`: Prints the NPU inventory the policy layer produces.

**Usage and entry points**

Consumed by hipfire-arch-qwen35 and hipfire-daemon (and hipfire-serving-core, per Cargo.toml). Key public fns: xdna_swiglu_admission(), xdna_inventory_devices_from_env(), resolve_embedding_image(). XdnaInventoryConfig::from_env reads env, which bypasses the config system (see below).

**Design intent**

Explicit split from hipfire-xdna: the crate doc says it 'intentionally does not own XDNA runtime dispatch'. Admission is a pure function of (config, probe, artifacts), so the daemon can decide fallback and report a reason string (fallback_reason) without touching hardware.

**Possible duplication**

- Env-var reads for XDNA configuration in XdnaInventoryConfig::from_env; also in Project rule (AGENTS.md, memory 'Config system, not env') says settings belong in hipfire-config; the crate-level env reads were not checked against hipfire-config for overlap.

**Legacy or possibly dead**

- Nothing obvious; the crate is small and the only example is an inventory printer.

**Documentation gaps**

- No doc on which NpuModuleTarget variants are currently admitted by which arch.

## crates/hipfire-train

*size: ~33.6k total (src ~16.5k; examples ~17k); verified against the code*

Training and gradient work for hipfire models, built on its own un-fused fp32 forward with hand-written backward ops (it deliberately does not differentiate the fused inference kernels; see the header of `src/lib.rs` and the Cargo.toml description, "Phase 0 scaffold", though the crate has grown well past that). Holds dense, linear-attention (DeltaNet), SSM and MoE blocks, loss and AdamW code, LoRA and checkpoint save/load, the DSpark and PFlash/SSM drafter trainers, rotation learning (SpinQuant-style R1/R2), OQ+/QTIP quant simulation helpers, HFQ weight loaders, and the `hipfire-qat` binary.

**Key modules**

- `crates/hipfire-train/src/model.rs, block.rs, la_block.rs, ssm_block.rs, hybrid.rs`: Model and layer assembly: dense transformer block, linear-attention block, SSM block, hybrid stacking (model.rs ~1250 lines, `LlamaModel`).
- `crates/hipfire-train/src/ops/`: One forward+backward op per file: attention, cross_entropy, deltanet (~760 lines), distill, gated_scan, linear, lora, moe (~430 lines), pflash_score, rmsnorm, rope, sigmoid, softmax, swiglu.
- `crates/hipfire-train/src/optim.rs, train_loop.rs, checkpoint.rs, tensor.rs, config.rs`: `AdamW`, the drafter training loop (`TrainCfg`, `drafter_loop_init`, `drafter_loop_run_epochs`, `drafter_loop_finish`, `eval_ssm_drafter`), checkpoint IO, `TrainTensor`, and the minimal `LlamaConfig` parsed from HF `config.json`.
- `crates/hipfire-train/src/loader.rs`: ~1400 lines. Loads weights as f32 through the `WeightSource` trait: `load_llama_fp32` (safetensors), `load_llama_fp32_hfq`, `load_dense_mlp_fp32`, `load_linear_attn_layer_fp32`, `load_moe_layer_fp32`, `load_target_f32`, `load_gemma3_target_f32`, `DequantHfq` (dequantizes an `HfqFile`).
- `crates/hipfire-train/src/ssm_drafter.rs, drafter.rs, labels.rs`: The SSM/PFlash drafter and its label IO (`load_daemon_labels`, `save_ssm_drafter_weights`), shared with the daemon `train_drafter` op.
- `crates/hipfire-train/src/dspark_drafter.rs, dspark_train.rs, dspark_loss.rs`: DSpark drafter model (~1800 lines), trainer (~1170) and loss. Used by examples only, not by the daemon.
- `crates/hipfire-train/src/learn_rotation.rs, rotation.rs, a4_quant.rs`: Learned rotations (R1/R2) and 4-bit activation quant support.
- `crates/hipfire-train/src/oqplus_quant.rs, qtip_quant.rs, latent_kv.rs, kv_noise.rs`: Quant and KV-compression simulation (forward-only STE perturbations) for recovery fine-tuning probes. `latent_kv` is used by `block.rs` and the `latent_kv_recovery` example.
- `crates/hipfire-train/src/hfq_patch.rs`: Minimal `.hfq` reader (`parse_hfq`) and in-place BF16 norm patcher (`patch_norms_inplace`), used by the Path-A export and the recovery examples. It is not a LoRA writer.
- `crates/hipfire-train/src/bin/hipfire-qat.rs`: Light QAT driver (~1050 lines): block-local RMSNorm recovery against the quantized artifact's own dequantized weights, qwen3.5 only.
- `crates/hipfire-train/examples/` (82 files): 26 `gradcheck_*` finite-difference checks, `verify_*` HFQ/MoE/DeltaNet parity, `*_supra50m` recovery/overfit runs, `pflash_*` and `dspark_*` drafter tools, W4A4/rotation probes, `wa_matrix_sweep`, `export_*`. Together they are the main test surface for the autograd.

**Usage and entry points**

- Binary `hipfire-qat` (`src/bin/hipfire-qat.rs`), run via the `hipfire qat` subcommand: `crates/hipfire-cli/src/commands/quantize.rs` (`run_qat`) finds the sibling binary (override `HIPFIRE_QAT_BIN`) and runs it under `hipfire lock run`; with `--detach` it submits a `qat` job instead. The CLI does not link this crate.
- Daemon: `hipfire-daemon` depends on this crate; `crates/hipfire-daemon/src/handlers/train.rs` implements `pflash_labels`, `train_drafter` and `train_lora` (dispatched from `DaemonRequest::TrainDrafter` / `TrainLora` in `crates/hipfire-daemon/src/lib.rs`), which are micro-step-preemptible. They use `model::LlamaModel`, `optim::AdamW`, `ssm_drafter`, `train_loop`, `labels` and `loader`.
- Library: pub mods listed in `src/lib.rs`; re-exports `LlamaConfig`, `load_llama_fp32`, `LlamaWeightsF32`, `TrainTensor`. Cargo feature `deltanet` enables the two kernel cross-check examples.
- Dependents: only `hipfire-daemon` (Cargo.toml). `hipfire-eval` does not depend on it (only a comment mentions a future port of data loading), and `hipfire-quantize` only mentions `loader::uses_unit_offset_norm` in a comment.

**Design intent**

Training is inference-shaped GPU work, so per AGENTS.md it may live in the daemon; the crate depends on hipfire-rdna, hipfire-runtime, hipfire-model, hipfire-kvquant and hipfire-primitives, not on hipfire-coexistence. A dedicated `gemm_f32_train` primitive in hipfire-rdna provides transposable GEMMs. Every op has a matching backward checked by a `gradcheck_*` example. Loaders produce f32 so training runs on un-fused fp32 while inference stays on HFQ.

**Possible duplication**

- f32 weight loading and dequant (`DequantHfq`, `load_*_fp32_hfq`) versus inference-side HFQ loaders in hipfire-runtime and hipfire-model; it builds on `HfqFile` and `ModelSource` from those crates and widens to f32 for training, so it is a layer on top rather than a copy (not diffed in full)
- Two drafter families: `ssm_drafter.rs`/`drafter.rs` (PFlash scoring drafter, wired to the daemon) versus `dspark_*` (DSpark, examples only); different models, shared label/loop ideas (checked)
- `hfq_patch.rs` is a norm patcher plus HFQ parser, not LoRA handling, so it does not overlap `crates/hipfire-lora-hfq` or `crates/hipfire-steer/src/lora.rs` (checked); the earlier page claim and `docs/structure/duplication.md` line listing it as a LoRA adapter handler look wrong
- `qtip_quant.rs` re-implements QTIP trellis encode against `crates/hipfire-quantize/src/qtip.rs` (its header says so), for simulation in recovery probes

**Legacy or possibly dead**

- Many one-off experiment examples (phase_joint_*, learned_r1_probe, learned_r2_w4a4_probe, w3_codec_compare, bake_oqplus_sim) may be superseded; not checked for use.
- `latent_kv.rs` and `kv_noise.rs` are research probes (their headers cite the latent-KV and kv-compression studies), wired only into `block.rs` and recovery examples.
- `ratatui` and `crossterm` are declared in Cargo.toml ("progress/ETA TUI") but no source or example in the crate uses them; they look dead.
- The Cargo.toml description ("Phase 0 scaffold", LoRA fine-tuning) is stale relative to the crate's scope.

**Documentation gaps**

- No crate-level `//!` doc in lib.rs (only `//` comments pointing at `docs/plans/2026-06-17-hipfire-train-phase0.md`).
- No map of which examples are gradchecks, experiments or production tools; `hipfire-qat` has a header comment but no `--help` text beyond the CLI wrapper.

## crates/hipfire-hneurons

*size: ~690; confidence: high*

Model-independent host core for H-Neuron identification (arXiv 2512.01797). Computes per-token CETT (contribution of each FFN neuron to the block output), accumulates CETT features per example, and fits a sparse L1 logistic regression whose positive-weight neurons are the hallucination-associated H-Neurons. The GPU forward tap and daemon capture op live elsewhere.

**Key modules**

- `crates/hipfire-hneurons/src/lib.rs`: cett(act, col_norm, out_norm), CettFeatures (mean aggregation), L1Logreg (proximal gradient), with tests against the reference formula.
- `crates/hipfire-hneurons/src/capture.rs`: Capture-side data handling for the FFN activations (~250 lines).
- `crates/hipfire-hneurons/src/intervene.rs`: Intervention support (~100 lines), presumably the apply side for suppressing H-Neurons.

**Usage and entry points**

Library: hipfire_hneurons::cett, CettFeatures, L1Logreg, capture::*, intervene::*. Consumers: hipfire-arch-gemma3, hipfire-daemon, hipfire-runtime, and hipfire-steer-harness (which has the hneurons_probe binary). The reference is third_party/H-Neurons/scripts/extract_activations.py.

**Design intent**

Keeps the math host-only and testable, leaves GPU capture to hipfire-rdna / the daemon, as the lib.rs doc says. The formula is pinned to the reference implementation by a test.

**Possible duplication**

- CETT and ffn-hidden capture logic may overlap the steer capture path in hipfire-steer (begin_capture/finish_capture on CaptureMeans); also in crates/hipfire-steer/src/lib.rs (inferred, not diffed)

**Legacy or possibly dead**

- Nothing flagged; intervene.rs is small and its callers were not traced.

**Documentation gaps**

- lib.rs doc says the daemon capture op 'lives outside this crate'; the op name and where it is wired were not located.

## crates/hipfire-steer

*size: ~2.5k; confidence: high*

Activation steering and LoRA-style residual adapters for hipfire models. Holds the process-wide steer state (capture means, apply directions, adapter stack) keyed by SteerKey (session scope), the apply hooks called from arch forwards (maybe_steer_block, maybe_steer_block_batched), the generic steering driver (capture -> derive -> apply sweep -> score with refusal markers and mean KLD, Pareto front), and the LoRA adapter format (read/write, abliteration adapter, residual stack).

**Key modules**

- `crates/hipfire-steer/src/lib.rs`: ~1670 lines. SteerMode (Steer/Ablate), SteerSpec, CaptureMeans, SteerKey and SteerKeyGuard, the *_for(key) API family (begin/commit/finish_capture, begin_apply, load/unload/set_scale adapter, clear, is_active), derive_directions, maybe_steer_block(_batched), apply_direction.
- `crates/hipfire-steer/src/driver.rs`: Generic driver: Prompt, DriverConfig (default_markers), is_refusal / count_refusals, mean_kld, pareto_front, run_driver over a ModelHarness trait object, parse_prompts / load_prompts.
- `crates/hipfire-steer/src/lora.rs`: LoraAdapter/LoraDelta/LoraMeta, read_adapter/write_adapter, abliteration_adapter, apply_residual_stack.
- `crates/hipfire-steer/examples/gpu_validate.rs`: GPU validation example.
- `crates/hipfire-steer/data/ (heretic, medical) and scripts/fetch_heretic_prompts.sh`: Prompt corpora (+/- sets) and a fetch script for the steering driver.

**Usage and entry points**

Dependents: hipfire-arch-gemma3, hipfire-arch-qwen35, hipfire-arch-qwen4exp (forward hooks call maybe_steer_block*), hipfire-cli (steer subcommand, inferred from Cargo.toml), hipfire-coexistence (lora import), hipfire-daemon (steer protocol ops), hipfire-lora-hfq, and hipfire-steer-harness. Library API: begin_capture_for/finish_capture_for, begin_apply_for, load_adapter_for, load_lora_adapter_for, run_driver(DriverConfig, &mut dyn ModelHarness).

**Design intent**

Split between a generic driver and scoring (hipfire-steer) and a daemon-backed harness (hipfire-steer-harness). The header comment in hipfire-steer/src/lib.rs notes that phase 3 will add hipfire-kld and hipfire-eval objectives. Per-session state is scoped by SteerKey so multiple sessions in one daemon do not collide; the unscoped global functions are the older path. The steer hook is compiled into each arch forward, so steering costs nothing when no session is active (inferred).

**Possible duplication**

- LoRA adapter format read/write and residual application; also in crates/hipfire-lora-hfq/src/lib.rs and crates/hipfire-arch-qwen4exp/src/lora.rs (both reference LoRA adapters; overlap inferred from names)
- Unscoped (global) and *_for(key) variants of every state function (begin/finish capture, apply, adapter load/unload/clear); also in Within crates/hipfire-steer/src/lib.rs itself: each unscoped fn delegates to its _for variant, so the duplication is a thin wrapper layer rather than two implementations
- Refusal-marker classifier and mean KLD helpers; also in crates/hipfire-steer/src/driver.rs is_refusal/mean_kld vs hipfire-eval (lib.rs header says the eval objective is planned for phase 3, so this may be a future duplicate)

**Legacy or possibly dead**

- Unscoped global functions (begin_capture, begin_apply, load_adapter, clear_all, maybe_steer_block without _for) appear to be the pre-SteerKey path kept for compatibility. Callers were not checked.
- The header comment says 'Phase 3 will add hipfire-kld / hipfire-eval', which means the KLD and refusal objectives are not wired yet.

**Documentation gaps**

- lib.rs has no //! crate doc. The steering model (what a direction is, how Steer vs Ablate differ, and the strength semantics) is only in code comments.
- No doc of the daemon steer protocol ops (referenced in hipfire-steer-harness).

## crates/hipfire-steer-harness

*size: ~2.2k; confidence: high*

Daemon-backed adapter that runs the hipfire-steer driver against a real model. It talks to a hipfire-daemon subprocess (or a --server-url) for chat templating, prefill, decode and KLD, and routes the ModelHarness trait to the daemon's steer protocol ops. It also holds the H-Neuron probe CLI.

**Key modules**

- `crates/hipfire-steer-harness/src/cli.rs`: hipfire-steer CLI argument parsing and main (~415 lines). Flags: --hfq, --server-url, --num-layers, --hidden, --model, --data-dir, --limit, --eval-limit, --max-new-tokens, --max-seq, --no-orthogonalize, --apply-lora, --stack-demo, --eval-refusals, --strengths, --mode steer|ablate|both.
- `crates/hipfire-steer-harness/src/hneurons_probe.rs`: ~1285 lines. H-Neuron probing: collect, label and fit, driven through the daemon. main() and main_with_args().
- `crates/hipfire-steer-harness/src/lib.rs`: Daemon-backed ModelHarness implementation (~515 lines) plus tests.
- `crates/hipfire-steer-harness/src/bin/hipfire-steer.rs, hipfire-hneurons-probe.rs`: Two thin binaries that call cli::main and hneurons_probe::main.

**Usage and entry points**

Binaries: hipfire-steer (CLI, example: cargo run -p hipfire-steer-harness -- --hfq ... --data-dir crates/hipfire-steer/data/medical --mode ablate --strengths 0.5,1.0,1.5) and hipfire-hneurons-probe. Also linked from hipfire-cli and hipfire-coexistence (per Cargo.toml). Daemon dependencies: hipfire-daemon-adapter, hipfire-daemon-protocol, hipfire-generate.

**Design intent**

Per docs/plans/2026-06-30-steer-daemon-pivot.md (quoted in the crate doc), the harness drives the daemon instead of re-implementing forward in-process, because the daemon already has correct templating, BOS handling and EOS, and the steer hook is compiled into the arch forward. The crate is the thin adapter, so the steering logic is not duplicated.

**Possible duplication**

- hneurons_probe reimplements argument parsing and driver plumbing that cli.rs also does (hand-written match-on-flag parsers); also in crates/hipfire-steer-harness/src/cli.rs and crates/hipfire-steer-harness/src/hneurons_probe.rs (both parse argv by hand; the count and overlap were not checked)
- Daemon subprocess spawn and steer-op calls that are also reached from the daemon and cli; also in crates/hipfire-daemon-adapter (inferred from Cargo.toml)

**Legacy or possibly dead**

- The --server-url thin-client mode is in cli.rs; whether it is still used was not checked.
- --stack-demo and --apply-lora are demo-style flags.

**Documentation gaps**

- No doc on the daemon steer protocol ops this crate sends.
- Usage is shown only in cli.rs's doc comment.

## Cross-cutting notes

- Hardware-free policy versus device split: hipfire-npu (policy) over hipfire-xdna (device). The same pattern (pure core plus daemon adapter) appears in hipfire-steer/hipfire-steer-harness and hipfire-hneurons, and is consistent with AGENTS.md's rule that tooling stays out of the inference hot path.
- Large example suites double as tests: hipfire-xdna has about 89 verify/bench examples and hipfire-train has about 100 (gradcheck_* and verify_*). Several are one-off experiments that may be superseded.
- LoRA adapter handling appears in at least four places: hipfire-steer/src/lora.rs, hipfire-lora-hfq, hipfire-arch-qwen4exp/src/lora.rs, and hipfire-train/src/hfq_patch.rs (names only, not diffed). This is the most likely consolidation target.
- Env reads versus the config system: hipfire-npu XdnaInventoryConfig::from_env reads env directly, which conflicts with the AGENTS.md 'Config, not env' rule (not verified against hipfire-config).
- Stale naming: hipfire-xdna's lib.rs refers to 'hipfire-rocm' and says dispatch is future work, both out of date.
- Hand-rolled argv parsing is repeated in hipfire-steer-harness cli.rs and hneurons_probe.rs.
- Unscoped global steer functions sit beside the *_for(SteerKey) variants in hipfire-steer; the global path looks legacy.
- Crates lacking a //! crate-level doc: hipfire-train and hipfire-steer. Their intent has to be inferred from Cargo.toml comments and module names.
