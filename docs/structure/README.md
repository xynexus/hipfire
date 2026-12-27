# Code structure

This folder maps hipfire's code: what each crate is for, how it is used, why it is
split the way it is, and where code looks duplicated. It is the starting point for
fuller documentation of functionality and usage, not a code review.

> **Status: first pass, partly verified.** Automated read-only readers wrote the
> per-area pages from `deploy/halo`. A second pass re-read every unit rated medium or
> low confidence against the code and corrected it (105 claims re-checked: 40 were
> wrong, 46 partly right). Those units now say "verified against the code"; the rest
> keep the first pass's "high" rating, which has not been re-checked. Claims checked
> by hand are marked "checked".

## How the code fits together

hipfire is a Rust inference engine that talks to AMD GPUs through HIP directly. The
workspace has about 110 crates and about 870k lines of Rust, plus HIP kernel sources
under `kernels/`. The layers, from the hardware up:

1. **GPU substrate** ([gpu-substrate.md](gpu-substrate.md)). `hip-bridge` is the only
   FFI seam to the HIP runtime: it loads the library with dlopen and wraps hipBLASLt,
   rocBLAS and RCCL. `hipfire-gpu-types` holds the light tensor and dtype types.
   `hipfire-rdna` is the compute monolith: kernel compilation and caching, plus typed
   dispatch per op family (GEMV, GEMM, attention, MoE and others) over `kernels/`.
   `hipfire-dispatch` picks the kernel per family and arch.
2. **Runtime** ([runtime.md](runtime.md)). `hipfire-runtime` is the shared,
   architecture-agnostic layer: model loading, the HFQ container, KV cache,
   sampling, calibration and speculative-decode plumbing. 38 other crates depend on
   it directly.
3. **Architectures** ([qwen-archs.md](qwen-archs.md), [other-archs.md](other-archs.md),
   [diffusion-media.md](diffusion-media.md)). Each model family has two crates:
   - a lean `hipfire-arch-<family>-spec` crate that holds identity, tensor manifest
     and quantization policy, and depends only on `hipfire-arch-api`, so the
     quantizer can link it without the GPU stack;
   - a serving crate `hipfire-arch-<family>` that owns GPU weights and forward
     passes.

   `hipfire-arch-specs` (offline) and `hipfire-archs` (serving) gather them through
   link-time registration, so callers ask the registry for a capability instead of
   matching arch ids. Image and video generation lives in `hipfire-diffusion`.
4. **Serving** ([serving.md](serving.md)). `hipfire-server` is the HTTP front end:
   OpenAI-compatible and sdapi routes, auth and batching. It drives a
   `hipfire-daemon` child process over JSON lines, using `hipfire-daemon-protocol`
   for the wire types. The daemon holds the resident model and is becoming a thin
   shell over `hipfire-serving-core`. `hipfire-scheduler` is pure policy and
   `hipfire-auth` is storage. The admin and chat UIs are Leptos apps, embedded as
   built assets.
5. **Offline tooling** ([quant-formats.md](quant-formats.md)). `hipfire-quantize`
   produces `.hfq` artifacts. `hipfire-quant-format` and `hipfire-primitives` are
   the leaf byte and numeric contracts that writers and readers share.
   `hipfire-coexistence` is the single offline binary for conversion and interop, as
   AGENTS.md requires. `hipfire-kld`, `hipfire-kvquant`, `hipfire-gguf`,
   `hipfire-lora-hfq` and `hipfire-hub` sit beside it.
6. **Accelerators, training and steering** ([npu-train.md](npu-train.md)).
   - `hipfire-xdna` is the AMD NPU device layer, with direct DRM ioctls.
   - `hipfire-npu` is the hardware-free admission policy above it.
   - `hipfire-train` is a GPU autograd and trainer stack.
   - `hipfire-steer` and `hipfire-hneurons` handle activation steering and
     H-Neuron analysis.
7. **CLI, evaluation and shared contracts** ([cli-eval-infra.md](cli-eval-infra.md)).
   - `hipfire-cli` is the `hipfire` binary, which embeds the TUI, monitor and eval.
   - `hipfire-eval`, `hipfire-coherence` and `hipfire-atlas` measure models.
   - The small contract crates: `hipfire-config`, `hipfire-model`, `hipfire-prompt`,
     `hipfire-generate`, `hipfire-state`, `hipfire-lock` and `hipfire-evidence`.
   - The speculative-decoding crates.

   `scripts/`, `tests/` and `tools/` hold the non-crate tooling.

## Recurring design themes

- **Pure policy above a device or daemon adapter.** `hipfire-npu` over `hipfire-xdna`,
  `hipfire-scheduler` and `hipfire-auth` with no HTTP code in them,
  `hipfire-steer` with `hipfire-steer-harness`, and `hipfire-detect` and
  `hipfire-sysinfo` with no HIP dependency. The pure halves can be tested without
  hardware.
- **Spec and serving split per family.** The quantizer and offline tools never pull in
  the GPU stack. `hipfire-arch-template-spec` is the copy source for new families.
- **Format conversion stays offline.** Import, export and interop live in
  `hipfire-coexistence` and `hipfire-diffusion-coexist`, not in the daemon or server.
- **Migrations in progress.** Several seams are half moved, and the old and new homes
  both still hold code. (The daemon-to-serving-core move is done: the daemon's
  handlers delegate to serving-core and keep no copies.)
  - DFlash, DDTree and MTP from `hipfire-arch-qwen35` into the `hipfire-specdecode-*`
    crates, which are still stubs;
  - loop-guard and EOS helpers into `hipfire-generate`;
  - ChatML framing into `hipfire-prompt`.

  Most of the duplication listed in [duplication.md](duplication.md) sits on these
  seams.

## Pages

| Page | Covers |
|---|---|
| [gpu-substrate.md](gpu-substrate.md) | hip-bridge, hsa-bridge, rdna, gpu-types, cpu oracles, rocm, detect, sysinfo, `kernels/` |
| [runtime.md](runtime.md) | hipfire-runtime |
| [qwen-archs.md](qwen-archs.md) | Qwen3.5, Qwen3.5-VL, Qwen4 / Flash-Next, and their spec crates |
| [other-archs.md](other-archs.md) | DeepSeek4, LFM2-MoE, ZAYA, Gemma 3/4, Nemotron, MiniMax, Cohere2, Llama, Qwen2, Idefics3, dots-ocr, EmbeddingGemma |
| [diffusion-media.md](diffusion-media.md) | diffusion runtime and importer, image-model specs, media, vision cache, arch API and registries |
| [quant-formats.md](quant-formats.md) | quantize, quant-format, primitives, KV quant, KLD, GGUF, LoRA, hub, hash, coexistence |
| [npu-train.md](npu-train.md) | xdna, npu, train, hneurons, steer |
| [serving.md](serving.md) | server, serving-core, daemon, protocol, scheduler, auth, UIs, operator |
| [cli-eval-infra.md](cli-eval-infra.md) | dispatch, cli, eval, config, model, prompt, generate, speculative decoding, lock, state, monitor, tui, redline, `scripts/`, `tests/`, `tools/` |
| [duplication.md](duplication.md) | duplication and consolidation candidates across areas |

## Next steps

- Verify each page's medium- and low-confidence units against the code, and fix
  stale in-crate doc comments the readers flagged. Examples: qwen4exp says its forward
  is "not yet" implemented, nemotron says only N0 has landed, and gemma3-vl says
  "config only".
- Turn the "usage and entry points" sections into user-facing how-to docs where none
  exist.
- Decide, per item in [duplication.md](duplication.md), whether to consolidate,
  document the reason, or leave it alone.
