# GPU substrate: HIP bridges, dispatch, kernels, detection

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These units form the GPU and telemetry foundation of hipfire. hip-bridge is the single dlopen FFI seam for HIP, with hipBLASLt, rocBLAS and RCCL wrappers. hipfire-gpu-types is a leaf over it holding GpuTensor and DType, extracted so that light crates avoid depending on the full compute crate. hipfire-rdna is the compute monolith (about 77k lines of src) that dispatches into the kernels/ .hip sources, with JIT and precompiled hsaco caching. hsa-bridge is a parallel low-level launch path that is a Phase 2 POC with no production caller found. hipfire-cpu, hipfire-rocm and the CPU/ROCm contract types form the parity-oracle and evidence side. hipfire-detect and hipfire-sysinfo are GPU-independent observers: one judges output quality, the other reads memory telemetry from the kernel.

Dependency direction is clear: kernels feed hipfire-rdna, which depends on hip-bridge and hipfire-gpu-types. The telemetry and detector crates do not depend on HIP at all, which the crate docs state on purpose so the TUI and CI gates work without a GPU context.

## Units

- [`crates/hipfire-rdna`](#crateshipfire-rdna)
- [`crates/hip-bridge`](#crateship-bridge)
- [`crates/hsa-bridge`](#crateshsa-bridge)
- [`crates/hipfire-gpu-types`](#crateshipfire-gpu-types)
- [`crates/hipfire-rocm`](#crateshipfire-rocm)
- [`crates/hipfire-cpu`](#crateshipfire-cpu)
- [`crates/hipfire-detect`](#crateshipfire-detect)
- [`crates/hipfire-sysinfo`](#crateshipfire-sysinfo)
- [`kernels/`](#kernels)

## crates/hipfire-rdna

*confidence: high*

HIP/ROCm-direct compute dispatch layer for RDNA GPUs: JIT/precompiled kernel management, typed dispatch entry points per op family (gemv, gemm, attention, kv, rope, moe, fused, quant, deepseek4, zaya_cca, hipblaslt), feature flags, arch capability tables, RAII scratch (OwnedTensor), GDN chunk logic and profiling hooks. It is the largest crate in the set (about 77k lines in src, 132k including examples).

**Key modules**

- `crates/hipfire-rdna/src/dispatch/mod.rs`: About 5.9k lines; top-level dispatch surface that routes calls into per-family submodules.
- `crates/hipfire-rdna/src/dispatch/gemv.rs`: About 8k lines; GEMV dispatch across quant formats, the largest single file.
- `crates/hipfire-rdna/src/dispatch/attention.rs`: About 6.9k lines; attention variants (flash, KV-quant, causal, SWA, DFlash).
- `crates/hipfire-rdna/src/kernels.rs`: About 5.5k lines; embedded kernel source registry (GEMV_SRC and related) and kernel lookup.
- `crates/hipfire-rdna/src/dispatch/gemm_qkv.rs`: About 5k lines; fused QKV GEMM dispatch.
- `crates/hipfire-rdna/src/dispatch/deepseek4.rs`: About 4.9k lines; DeepSeek V4 specific dispatch.
- `crates/hipfire-rdna/src/dispatch/overlays/`: Per-arch overlays (gfx1151, gfx12) that override or specialise dispatch choices.
- `crates/hipfire-rdna/src/arch_caps.rs`: Arch capability table (688 lines); callers consult caps rather than matching arch ids.
- `crates/hipfire-rdna/src/compiler.rs`: KernelCompiler and jit_compiles; JIT compilation and hsaco cache.
- `crates/hipfire-rdna/src/feature_flags.rs, gtt_share.rs, pool.rs, profile*.rs, kernel_trace.rs, generic_warn.rs`: Feature flags, shared GTT buffers (ImportedTensor, SharedGttBuffer), pooled allocation, profiling (rocprof), kernel tracing, warnings for generic-kernel fallback.

**Usage and entry points**

Library crate, no binary. Consumers call pub re-exports from lib.rs (KernelCompiler, lmhead_twostage, FeatureFlags, GEMV_SRC, HipError/HipResult, SharedGttBuffer, ImportedTensor). About 50+ examples under examples/ (bench_*, parity_*, gpu_npu_shared, hip_graph_poc, etc.). Dependents include the arch crates, hipfire-daemon, hipfire-runtime, hipfire-quantize, hipfire-train, hipfire-specdecode-* and hipfire-steer. Dev-dependencies pull in hipfire-kvquant, hipfire-xdna and hipfire-arch-qwen4exp.

**Depends on:** `hip-bridge`, `hipfire-gpu-types`, `hipfire-primitives`, `libc`

**Used by:** `hipfire-arch-* (most of the arch crates)`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-quantize`, `hipfire-train`, `hipfire-specdecode-*`, `hipfire-steer`, `hipfire-dispatch`, `hipfire-serving-core`, `hipfire-xdna`, `hipfire-diffusion`, `hipfire-hneurons`, `hipfire-coexistence`

**Design intent**

AGENTS.md says HIP/ROCm-direct is the only backend, with no Vulkan or wgpu, and arch-specific paths must be explicit. Per-call scratch goes through OwnedTensor RAII (alloc_owned, reclaim_pending), and GpuTensor stays a non-owning view. The 'deltanet' feature flag is the only cargo feature. Inferred: the crate is a monolith by family, and the dispatch/ split was done to tame it (docs/dispatch refactor noted in project memory). The hip-bridge dependency is the FFI seam, and hipfire-gpu-types was split out to keep the leaf types light.

**Possible duplication**

- Dense FFN and projection module dispatch and contracts; also in crates/hipfire-cpu/src/lib.rs (CPU oracle contracts for the same modules) and crates/hipfire-rdna/examples/parity_* (parity checks) (Intentional oracle pairing, not an accidental copy.)
- Many gemm/gemv variants per quant format across dispatch files; also in crates/hipfire-rdna/src/dispatch/gemm_hfq.rs, gemm_gate.rs, gemm_misc.rs, gemm_qkv.rs, gemv.rs (Inferred from file names and the kernels/src gemm (189) and gemv (121) counts; the number of kernel variants is large.)

**Legacy or possibly dead**

- crates/hipfire-rdna/src/dispatch/overlays/gfx12.rs and gfx1151.rs may be partly superseded (not verified).
- Several examples are one-off benches or parity probes (bench_rocblas_vs_wmma_f16, bench_stream_overlap, etc.) and may be stale.
- kernels/src/attention_dflash_wmma_m32_kstg_FAILED.hip is a failed experiment kept in-tree.

## crates/hip-bridge

*confidence: high*

Safe Rust FFI to the AMD HIP runtime, loaded with dlopen so there is no link-time dependency on libamdhip64. It also wraps hipBLASLt, rocBLAS and RCCL, provides kernel argument blob packing, VMM, and copy and buffer census accounting.

**Key modules**

- `crates/hip-bridge/src/ffi.rs`: dlopen symbol table and raw HIP calls; alloc_stats and launch_counters live here.
- `crates/hip-bridge/src/lib.rs`: Public HipRuntime-style surface, DeviceBuffer, MemcpyKind, MemoryType, BufferOrigin and copy_census.
- `crates/hip-bridge/src/hipblaslt.rs`: hipBLASLt wrapper (HipblasLt, HipDataType).
- `crates/hip-bridge/src/rocblas.rs`: rocBLAS wrapper.
- `crates/hip-bridge/src/rccl.rs`: RCCL collectives wrapper (multi-GPU).
- `crates/hip-bridge/src/kernarg.rs`: KernArg and KernargBlob for packing launch arguments.
- `crates/hip-bridge/src/vmm.rs, error.rs`: Virtual memory management and HipError.

**Usage and entry points**

Library. Consumed by hipfire-gpu-types, hipfire-rdna and the arch crates. Examples: smoke.rs, smokeQA.rs, kernel_launch.rs, peer_smoke.rs, rccl_smoke.rs.

**Used by:** `hipfire-gpu-types`, `hipfire-rdna`, `hipfire-daemon`, `hipfire-runtime`, `hipfire-serving-core`, `hipfire-specdecode*`, `hipfire-steer`, `hipfire-hneurons`, `hipfire-diffusion`, `hipfire-dispatch`, `hipfire-cli (via hipfire-rdna chain)`

**Design intent**

Stated in lib.rs: modeled after rustane's ane-bridge, with dlopen so the binary builds and runs without a ROCm link. This is the single FFI seam for HIP. Inferred: the hsa-bridge is a separate lower-level path, not a replacement.

**Possible duplication**

- dlopen symbol-loading pattern; also in crates/hsa-bridge/src/ffi.rs and crates/hip-bridge/src/rccl.rs, rocblas.rs, hipblaslt.rs; also crates/hipfire-sysinfo/src/amdgpu_regs.rs and host_profile.rs (Each module loads its own library with dlopen. A shared loader would be a candidate for consolidation.)
- Error types; also in crates/hip-bridge/src/error.rs (HipError) and crates/hsa-bridge/src/error.rs (HsaError) (Parallel error structs for the two runtimes.)

**Legacy or possibly dead**

- crates/hip-bridge/examples/smokeQA.rs looks like a one-off smoke test (inferred from name).

## crates/hsa-bridge

*confidence: medium*

Thin FFI to libhsa-runtime64 (ROCr). It submits AQL dispatch packets directly to a user-mode queue to bypass HIP's launch overhead. The Phase 2 scope is a single kernel dispatch from a .hsaco, compared against HIP latency.

**Key modules**

- `crates/hsa-bridge/src/lib.rs`: HsaRuntime, HsaAgent, HsaQueue, HsaSignal, HsaMemoryPool, HsaExecutable, HsaKernel, and packet publish helpers.
- `crates/hsa-bridge/src/ffi.rs`: dlopen symbols and HsaKernelDispatchPacket.
- `crates/hsa-bridge/examples/`: hsa_vs_hip_launch, hip_graph_gemv_poc, hip_graph_extra_poc: latency experiments.

**Usage and entry points**

Library and examples only. No production dependent outside its examples; hip-bridge is a dev-dependency.

**Depends on:** `hip-bridge (dev-dependency only)`

**Used by:** `none in production (only its own examples)`

**Design intent**

Doc comment says Phase 2 is a POC with a full loader and multi-queue support to come. The aim is lower launch latency than HIP. Its status as a production path is not clear from the code.

**Possible duplication**

- Kernel loading and dispatch overlaps hip-bridge; also in crates/hip-bridge/src/ffi.rs and kernarg.rs (Two independent launch paths.)

**Legacy or possibly dead**

- Phase 2 POC. The crate has no production caller in crates/ outside examples, so it may be dead or experimental. Confirm before relying on it.

## crates/hipfire-gpu-types

*confidence: high*

Leaf value types: GpuTensor (device buffer, shape, DType) and the DType enum. It was extracted from hipfire-rdna (review item 3.11b) so crates that only name tensors do not need the full compute crate.

**Key modules**

- `crates/hipfire-gpu-types/src/lib.rs`: DType enum and GpuTensor struct (351 lines).

**Usage and entry points**

Library. hipfire-rdna re-exports GpuTensor and DType, so hipfire_rdna::{GpuTensor, DType} still resolves.

**Depends on:** `hip-bridge`

**Used by:** `hipfire-rdna`

**Design intent**

Leaf crate depending only on hip-bridge, so that dependency direction stays clean. Inferred: this is the first step of splitting the compute crate.

## crates/hipfire-rocm

*confidence: high*

ROCm backend contracts and evidence adapters. It describes which ROCm path handled a module (device identity, module contracts, backend path selection, JSON output). It does not do HIP dispatch itself, per its doc comment.

**Key modules**

- `crates/hipfire-rocm/src/lib.rs`: 283 lines: RocmDeviceIdentity, RocmModuleKind, RocmBackendPath, RocmModuleContract, RocmModuleOutput, plus rocm_* constructor and JSON functions.

**Usage and entry points**

Library only. Functions rocm_dense_ffn_module_output, rocm_projection_module_output, rocm_module_output_json and rocm_module_backend_selection. Only consumer found is hipfire-arch-qwen35 (its Cargo.toml lists hipfire-rocm).

**Depends on:** `hipfire-cpu`

**Used by:** `hipfire-arch-qwen35`

**Design intent**

Typed evidence boundary so that a module's output can be attributed to a backend path. It mirrors hipfire-cpu's contract shapes for the ROCm side.

**Possible duplication**

- diff_stats_json reimplemented; also in crates/hipfire-cpu/src/lib.rs:428 (diff_stats_json) and crates/hipfire-rocm/src/lib.rs:166 (Same function name and signature. Confirm whether hipfire-rocm imports DiffStats from hipfire-cpu, then whether this copy is redundant.)
- Module contract, invocation and output types mirror hipfire-cpu; also in crates/hipfire-cpu/src/lib.rs (DenseFfnModuleContract, ProjectionModuleOutput, *_backend_selection, *_module_output_json) (Parallel CPU and ROCm contract families.)

**Legacy or possibly dead**

- Description says 'intentionally does not own HIP dispatch yet', so it is a placeholder for dispatch that now lives in hipfire-rdna.

## crates/hipfire-cpu

*confidence: medium*

Deterministic CPU reference (oracle) backends and module evidence contracts. Used to check GPU output for parity. It holds dense FFN and projection module contracts, bf16 rounding helpers, and a tensor_ops module.

**Key modules**

- `crates/hipfire-cpu/src/lib.rs`: About 1.5k lines total with the tensor_ops module. Holds DiffStats, DenseFfn* and Projection* contracts, backend decision and selection functions, and JSON serializers.
- `crates/hipfire-cpu/src/tensor_ops.rs`: CPU tensor operations, f32/bf16 conversion (f32_to_bf16_bits_rne, bf16_bits_to_f32, round_f32_to_bf16), decode_w_down_shadow.

**Usage and entry points**

Library. Dependents: hipfire-arch-qwen35, hipfire-diffusion, hipfire-npu, hipfire-rocm, hipfire-runtime (CPU oracle path). Parity examples in hipfire-rdna (for example parity_calib_guided) use it.

**Depends on:** `hipfire-primitives`

**Used by:** `hipfire-arch-qwen35`, `hipfire-diffusion`, `hipfire-npu`, `hipfire-rocm`, `hipfire-runtime`

**Design intent**

Oracle role: deterministic CPU math to compare GPU kernels against, with evidence JSON. The bf16 helpers are shared with GPU conversion work.

**Possible duplication**

- bf16 conversion helpers; also in crates/hipfire-cpu/src/tensor_ops.rs (f32_to_bf16_bits_rne, round_f32_to_bf16) versus any kernel or quant-side bf16 conversion in crates/hipfire-rdna and crates/hipfire-quantize (not verified in detail) (Likely reimplementation risk. Verify with grep before concluding.)
- diff_stats_json; also in crates/hipfire-rocm/src/lib.rs:166 (See hipfire-rocm entry.)

## crates/hipfire-detect

*confidence: high*

Observational detectors for model output quality. Covers token attractors, special-token leaks, empty or stalled think blocks, n-gram density, tool-call shape, EOS-immediate, whitespace-only output, and rollback and timing checks. It reads daemon JSONL and produces verdicts. It never blocks or mutates generation, and it has no HIP dependency.

**Key modules**

- `crates/hipfire-detect/src/lib.rs`: Detector trait, DetectorBank, Event, Severity and Verdict types, and loop_guard_constants.
- `crates/hipfire-detect/src/attractor.rs, ngram.rs, special_leak.rs, think.rs, toolcall.rs, eos_immediate.rs, whitespace_only.rs`: Individual detectors.
- `crates/hipfire-detect/src/parity.rs, rollback.rs, timing.rs, self_check.rs, report.rs`: Parity and rollback verification, timing checks, self-check, and report output.
- `crates/hipfire-detect/tests/replay.rs`: Replay test over recorded output.

**Usage and entry points**

Library. Consumed by hipfire-cli, hipfire-coherence and hipfire-runtime. The lib.rs doc says it is consumed by coherence_probe and CI gate scripts. No binary in the crate.

**Used by:** `hipfire-cli`, `hipfire-coherence`, `hipfire-runtime`

**Design intent**

Its doc comment names the runtime-protective siblings (loop_guard.rs, sampler.rs, eos_filter.rs in hipfire-runtime) and says this crate mirrors what they catch and adds detectors they lack. The observational-only rule is explicit.

**Possible duplication**

- n-gram and loop detection; also in crates/hipfire-detect/src/ngram.rs versus the loop_guard (8-gram block) in hipfire-runtime (the lib.rs doc names it); crates/hipfire-runtime/src/arch.rs and crates/hipfire-serving-core/src/output_filter.rs also match ngram/eos_filter/strip_think style names (Deliberate mirror by design, but the detection logic exists in two places. Verify whether thresholds match.)
- Think-block stripping; also in crates/hipfire-detect/src/think.rs versus the eos_filter <think> strip in hipfire-runtime (per the lib.rs doc) (Two implementations of one behavior.)

## crates/hipfire-sysinfo

*confidence: high*

Portable host and GPU memory and telemetry reader. It reads sysfs (/sys/class/drm), /proc/meminfo, fdinfo and amdgpu registers directly, with no rocm-smi spawn and no HIP dependency. It serves the HTTP server, TUI and admin surfaces. It reports VRAM and GTT so callers can pick the pool that governs OOM.

**Key modules**

- `crates/hipfire-sysinfo/src/lib.rs`: snapshot(generated_unix) -> AdminStats, plus re-exports of the readers.
- `crates/hipfire-sysinfo/src/gpu.rs, gpu_metrics.rs, fdinfo.rs`: DRM card enumeration, GPU telemetry, GPU metrics, and per-client fdinfo.
- `crates/hipfire-sysinfo/src/host.rs, host_profile.rs`: Host memory and host profile reader.
- `crates/hipfire-sysinfo/src/amdgpu_regs.rs`: AMDGPU register access (AmdgpuRegLib, ChipClass, GRBM offsets) via dlopen.
- `crates/hipfire-sysinfo/src/npu.rs`: NPU reader (uses hipfire-xdna).

**Usage and entry points**

Library. Consumers: hipfire-cli, hipfire-eval, hipfire-monitor, hipfire-runtime, hipfire-server. Entry is snapshot() and read_gpu_telemetry / read_host_memory / read_npus / read_clients. examples/mem.rs is a demo.

**Depends on:** `hipfire-admin-types`, `hipfire-xdna`, `hipfire-evidence`

**Used by:** `hipfire-cli`, `hipfire-eval`, `hipfire-monitor`, `hipfire-runtime`, `hipfire-server`

**Design intent**

Stated: HIP-independent so the TUI can show memory without a HIP context, portable across RDNA2/3/4 by enumerating every AMD DRM card, and the derived percent and pool logic lives in hipfire-admin-types so the wasm webUI and TUI compute the same values.

**Possible duplication**

- dlopen for libraries; also in crates/hipfire-sysinfo/src/amdgpu_regs.rs and host_profile.rs, alongside hip-bridge and hsa-bridge (Same dlopen pattern in three crates.)

## kernels/

*confidence: medium*

HIP kernel sources (.hip, about 725 files in kernels/src) and precompiled code objects (kernels/compiled/<arch>/*.hsaco with .hash files, 5 arch dirs: gfx1010, gfx1030, gfx1100, gfx1151, gfx1200). Kernel changes are high-risk because layout or launch-shape edits can silently change model behavior.

**Key modules**

- `kernels/src/gemm* (about 189 files)`: GEMM kernels across quant formats and arch variants (wmma, hfq, qkv, gate).
- `kernels/src/gemv* (about 121 files)`: GEMV kernels, the largest family by count.
- `kernels/src/attention* (about 59 files)`: Attention: flash, KV-quant (q8_0, asym2/3/4, fwht), causal, SWA, DFlash WMMA variants.
- `kernels/src/fused* (45), kv* (33), deepseek4* (19), hc* (17), rope* (15), gated* (13), moe* (12), embedding* (12), conv1d* (9), qsa* (8), mamba2* (8), indexer* (8), triattn* (6), compressor* (6), wo* (5), kvarn* (4), quantize* (4), qtip* (3), pflash* (3)`: Family-prefixed kernels mirroring the hipfire-rdna dispatch modules.
- `kernels/src/bench_*.hip (about 7)`: Benchmark kernels, not production.

**Usage and entry points**

Loaded by hipfire-rdna (kernels.rs registry and KernelCompiler JIT). kernels/compiled/<arch>/ holds prebuilt hsaco plus hash for caching. AGENTS.md says to check docs/kernels/kernel-audit.md for the inventory and dead-source findings.

**Depends on:** `docs/kernels/kernel-audit.md`

**Used by:** `hipfire-rdna (via kernels.rs and the JIT compiler)`

**Design intent**

Per AGENTS.md: keep kernels HIP-direct, consider RDNA2, RDNA3 and RDNA4 for each optimization, and guard arch-specific paths explicitly. The naming convention is family_variant with arch suffixes (.gfx12.hip). Inferred from the layout: one family-per-prefix file layout mapped to dispatch modules.

**Possible duplication**

- Kernel variants per format and tile shape; also in kernels/src/attention_flash_asym2/3/4_tile.hip and the *_batched.hip variants; attention_dflash_wmma*.hip has about 13 variants (m32, m64_n128, n64, bf16, f16kv, v2, v3, causal) (Many near-duplicate kernel files. Inferred from names, not diffed.)
- Arch-suffixed twins; also in kernels/src/attention_dflash_wmma.gfx12.hip alongside attention_dflash_wmma.hip; attention_dflash_wmma_m32.gfx12.hip alongside attention_dflash_wmma_m32.hip (Parallel arch-specific copies.)

**Legacy or possibly dead**

- kernels/src/attention_dflash_wmma_m32_kstg_FAILED.hip is a failed experiment kept in tree.
- Dead-source findings are listed in docs/kernels/kernel-audit.md (not read here).
- bench_* .hip kernels are benchmarks in the production source tree.

## Cross-cutting notes

- Repeated dlopen symbol-loading pattern across hip-bridge (ffi, rccl, rocblas, hipblaslt), hsa-bridge, hipfire-sysinfo (amdgpu_regs, host_profile) and related crates.
- diff_stats_json and DiffStats-style module contract types are duplicated between hipfire-cpu and hipfire-rocm (the latter should be checked for an import instead of a copy).
- Parallel error types HipError (hip-bridge) and HsaError (hsa-bridge).
- Detection logic (n-gram, think-strip, EOS filter) exists in hipfire-detect and in hipfire-runtime (loop_guard, eos_filter); the crate docs state the mirroring is deliberate, but thresholds and logic could drift.
- Kernel family duplication: many near-identical variants per format and tile shape in kernels/src (for example attention_flash_asym*_tile, attention_dflash_wmma_* at about 13 files), plus arch-suffixed twins (.gfx12.hip). The dispatch/ modules in hipfire-rdna map one-to-one onto these families.
- Legacy or experimental material: hsa-bridge POC, attention_dflash_wmma_m32_kstg_FAILED.hip, bench_* kernels in the production source tree, and placeholder contracts in hipfire-rocm.
- Repo-wide naming follows the canonical artifact shape from AGENTS.md (family, arch suffix, role), but kernel file names mix styles (.gfx12 suffix, _FAILED suffix, _v2/_v3 suffixes).
