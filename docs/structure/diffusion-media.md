# Diffusion, media and the architecture registry

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These twelve units are the diffusion stack and the arch-capability plumbing it plugs into. Two halves run through them. The offline half is the CPU-only quantizer and conversion path: hipfire-arch-api (leaf capability layer and Ingest policy), the -spec crates (qwenimage, krea2, flux2, template-spec), hipfire-arch-specs (their aggregator), and hipfire-diffusion-coexist (Diffusers and single-file import, kept out of the server). The serving half is hipfire-diffusion (the native runtime and pipeline), hipfire-archs (serving-side aggregator and registry handle), and the arch-template serving crate. hipfire-media and hipfire-vision-cache sit beside them as GPU-free preprocessing and cache for the vision path. Dependencies run one way: arch-api is a leaf, specs depend only on arch-api, and diffusion depends on archs and quantize. The daemon and CLI never branch on arch_id; they query the registry per capability.

Design intent is consistent: AGENTS.md forbids format conversion in the inference path, so conversion went to hipfire-diffusion-coexist and the -spec crates keep the quantizer off the GPU stack. Registration uses link-time inventory plus force-link aggregators so rlibs survive pruning. The main structural debt is size: hipfire-diffusion lib.rs (5.8k lines), transformer.rs (6.7k), gpu_ops.rs (5.9k) and the single-file hipfire-diffusion-coexist (3.7k) hold most of the logic, and tests are split across a large tests/ tree plus inline tests.

Entry points for documentation: CLI (hipfire-cli commands/diffusion.rs, inspect.rs), server (routes/sdapi.rs, routes/videos.rs, state.rs), and the generate_vl path in hipfire-serving-core for media and vision cache.

## Units

- [`crates/hipfire-diffusion`](#crateshipfire-diffusion)
- [`crates/hipfire-diffusion-coexist`](#crateshipfire-diffusion-coexist)
- [`crates/hipfire-arch-qwenimage-spec`](#crateshipfire-arch-qwenimage-spec)
- [`crates/hipfire-arch-krea2-spec`](#crateshipfire-arch-krea2-spec)
- [`crates/hipfire-arch-flux2-spec`](#crateshipfire-arch-flux2-spec)
- [`crates/hipfire-arch-specs`](#crateshipfire-arch-specs)
- [`crates/hipfire-arch-api`](#crateshipfire-arch-api)
- [`crates/hipfire-archs`](#crateshipfire-archs)
- [`crates/hipfire-arch-template`](#crateshipfire-arch-template)
- [`crates/hipfire-arch-template-spec`](#crateshipfire-arch-template-spec)
- [`crates/hipfire-media`](#crateshipfire-media)
- [`crates/hipfire-vision-cache`](#crateshipfire-vision-cache)

## crates/hipfire-diffusion

*verified against the code*

Native diffusion runtime: HFQ diffusion metadata and inspection, batched request/plan types, the DiffusionPipeline (text encode, denoise loop, VAE decode, PNG/base64 output), per-family denoisers (transformer.rs for Flux/Krea-style MMDiT, unet.rs, flux3.rs, qwen21.rs, ltx.rs with audio and na_decoder), VAEs (vae.rs, wan_vae.rs), schedulers, GPU ops and HIP kernel strings, and quant encode/decode/calibration for oq4/oq8 diffusion tensors. Consumed by hipfire-server (sdapi, videos), hipfire-cli (diffusion subcommands) and hipfire-eval (`executor_diffusion.rs`). Inference-side only; format conversion was split out to hipfire-diffusion-coexist.

**Key modules**

- `crates/hipfire-diffusion/src/lib.rs`: Crate root, 5.8k lines: metadata API (inspect_hfq, parse_diffusion_metadata, diffusion_arch_id_for_metadata), DiffusionPipeline (~line 1734), memory plan, PNG/base64 encoding, resize helpers, and an inline test module. Still holds much logic that the sub-modules could own.
- `crates/hipfire-diffusion/src/config.rs`: Plain-data runtime configs (pipeline, text encoder, unet, transformer, vae, scheduler). Re-exported at the root.
- `crates/hipfire-diffusion/src/batch.rs`: Request/batch/img2img/progress/output value types and CPU latent and image buffers.
- `crates/hipfire-diffusion/src/scheduler.rs`: Beta/sigma schedules and Euler, DDIM, flow-match and DPM-Solver++ steps, including FLUX.2 and SeFi variants.
- `crates/hipfire-diffusion/src/transformer.rs`: Largest single file (6.7k lines): MMDiT-style denoiser forward path.
- `crates/hipfire-diffusion/src/ltx.rs`: LTX-2.3 video pipeline (Gemma 3 prompt encoder, joint video and audio transformer). ltx/audio.rs and ltx/na_decoder.rs are its submodules.
- `crates/hipfire-diffusion/src/gpu_ops.rs`: HIP dispatch wrappers (5.9k lines) for diffusion boundary ops, with kernel sources in hip_kernels.rs (2.4k lines). ops_dispatch.rs routes between them.
- `crates/hipfire-diffusion/src/quant_encode.rs`: oq4/oq8 encode for diffusion tensors, built on hipfire-quantize codecs. quant_decode.rs has a crate-local f32_to_f16_bits encoder.
- `crates/hipfire-diffusion/src/superres.rs`: RRDBNet building blocks for RealESRGAN pixel-space upscaling in the MrFlow staged pipeline; the module header calls it scaffolding until the full net and MrFlow wiring land.
- `crates/hipfire-diffusion/src/pipeline_plan.rs, pipeline_preflight.rs, pipeline_generate.rs`: Planning, preflight memory checks, and generation driver for the pipeline.
- `crates/hipfire-diffusion/src/pause.rs`: Pacing helper that decides how many pause offers to make between GPU-queue drains so a pause lands promptly (public module).
- `crates/hipfire-diffusion/src/metadata.rs`, `denoise.rs`, `layers.rs`, `unet.rs`, `qwen21.rs`, `flux3.rs`, `tokenizer.rs`, `lazy_weight.rs`: metadata types re-exported at the root, denoise loop, shared layers, SDXL-style UNet, Qwen-Image 2.1, FLUX.3, tokenizers and lazily loaded weights.

**Usage and entry points**

Public API from lib.rs: DiffusionPipeline, DiffusionHipRuntimeOptions, DiffusionGenerationRuntimeOptions, LtxRuntime and VideoRequest (used by hipfire-server routes/videos.rs), DiffusionSuperResModel, inspect_hfq, is_diffusion_hfq, parse_diffusion_metadata, encode_rgb_batch_png_base64, AUDIO_RATE. Server: hipfire-server state.rs, routes/health.rs, routes/sdapi.rs, lib.rs. CLI: hipfire-cli commands/diffusion.rs (subcommands Import, Preflight, Smoke, Quantize, Calibrate, QuantDiff, CalibEval) and commands/inspect.rs. Also pub: `diffusion_arch_id_for_metadata`, `HFQ_ARCH_DIFFUSION`, `LazyWeight`, `edit_reference_size`, resize helpers and the `QT_DIFFUSION_*` tensor/section codes. Env: HIPFIRE_DIFFUSION_CPU_REFERENCE opts into the slow CPU oracle when no GPU runtime is used (hipfire-server state.rs, hipfire-cli commands/diffusion.rs).

**Design intent**

The Cargo.toml description still says "metadata, import, and batched generation interfaces", which is stale: import now lives in hipfire-diffusion-coexist, which is only a dev-dependency here (for tests/import.rs; a dev-dep cycle, since coexist depends on this crate). The split was made because AGENTS.md forbids format conversion in the serving binary. The crate also depends on hipfire-quantize (quant_encode, quant_calib), hipfire-archs, hipfire-arch-api, hipfire-runtime, hipfire-model, hipfire-rdna, hip-bridge, hipfire-cpu and hipfire-primitives, so the runtime pulls in some offline code. Per-family denoisers are separate modules (flux3, qwen21, ltx, wan_vae) and the arch id is chosen by substring match on the metadata JSON (Flux2Transformer2DModel, Flux2KleinPipeline, SEFIInferencePipeline, Krea2Transformer2DModel, QwenImageTransformer2DModel) in diffusion_arch_id_for_metadata, falling back to the legacy id. Legacy generic id HFQ_ARCH_DIFFUSION is kept for pre-A2 containers.

**Possible duplication**

- f32 to f16 rounding encoder; also in crates/hipfire-primitives/src/conv.rs:58 f32_to_f16_bits; many examples under crates/hipfire-rdna/examples and crates/hipfire-runtime/examples redefine the same helpers (crates/hipfire-diffusion/src/quant_decode.rs:19 keeps a crate-local rounding encoder on purpose (documented at line 15: primitives truncates).) (checked)
- PNG encoding of RGB batches; also in crates/hipfire-server/src/routes/sdapi.rs (around lines 388, 6561, 6576, 6597); crates/hipfire-cli/src/commands/diffusion.rs:2551 (Besides crates/hipfire-diffusion/src/lib.rs:3307 encode_rgb_batch_png_base64, which builds a PngEncoder at 3334, sdapi.rs and the CLI build PngEncoder directly.) (checked)
- Resize helpers; also in crates/hipfire-diffusion/src/tests/latent.rs (latent nearest-resize tests) (Implementations at crates/hipfire-diffusion/src/lib.rs:5173-5450 (nearest, cover, contain-fill for RGB; latents too); tests/latent.rs only tests them, so this is not duplication.) (checked)
- Scheduler config and step logic; also in crates/hipfire-diffusion/src/config.rs:292 SchedulerConfig and crates/hipfire-diffusion/src/scheduler.rs flow-match/Euler helpers (flow_match_euler_step, euler_step, ddim_step) (Config and step code are in different files; not duplicated.) (checked)

**Legacy or possibly dead**

- HFQ_ARCH_DIFFUSION (0x30464944 'DIF0') generic id kept for pre-A2 containers; the code says so, and it is the fallback of diffusion_arch_id_for_metadata and hipfire-archs treats it as a diffusion arch.
- Inline mod tests in lib.rs plus a large tests/ directory (about 18k lines) make lib.rs hard to navigate.
- Names flux3 and qwen21 are per-family modules with version-style names that are not obvious.

## crates/hipfire-diffusion-coexist

*verified against the code*

Offline, zero-GPU diffusion import and conversion. Converts Diffusers directories and single-file checkpoints (safetensors, PyTorch pickle, zip reader) into .hfq diffusion containers, plus RealESRGAN import. Kept out of the serving binary because it parses untrusted formats.

**Key modules**

- `crates/hipfire-diffusion-coexist/src/lib.rs`: Single 3.7k-line file: import_diffusers_to_hfq (line ~194), import_realesrgan_to_hfq (~81), FLUX.2 and LTX import paths, single-file checkpoint import, LDM/BFL/Qwen/Flux2 tensor-name mappers, PyTorch state-dict parser (parse_pytorch_state_dict ~3100), and contiguity helpers.

**Usage and entry points**

Library API used only by hipfire-cli commands/diffusion.rs (`hipfire diffusion import`: DiffusersImportOptions, import_diffusers_to_hfq; RealesrganImportOptions, import_realesrgan_to_hfq). It depends on hipfire-diffusion, hipfire-primitives and hipfire-runtime; hipfire-diffusion lists it only as a dev-dependency for tests/import.rs. hipfire-coexistence does not depend on it. Other pub items: ldm_vae_native_tensor_name, ldm_unet_native_tensor_name, parse_pytorch_state_dict, pytorch_tensor_is_contiguous, reorder_pytorch_storage_to_contiguous.

**Design intent**

Follows the AGENTS.md rule that format conversion belongs in hipfire-coexistence or a dedicated tooling crate, not in the daemon or server; this is the dedicated tooling crate. Shared HFQ metadata types stay in hipfire-diffusion. Module doc says it mirrors the hipfire-gguf split.

**Possible duplication**

- LDM/BFL tensor-name mapping; also in crates/hipfire-diffusion/src/tests/import.rs (test helpers covering the same mapping) (Mapping logic (ldm_vae_native_tensor_name at line 1738, ldm_unet_native_tensor_name at 1835) lives only in coexist; tests/import.rs calls it rather than reimplementing it, so no real duplication.) (checked)

**Legacy or possibly dead**

- Single-file monolith (3.7k lines) would benefit from splitting into per-format modules.

## crates/hipfire-arch-qwenimage-spec

*confidence: high*

Offline Ingest spec for Qwen-Image MMDiT (arch_id 18): identity, Diffusion marker (denoiser_family qwen-image-mmdit), and quant policy delegating to the shared mmdit_role and default_importance.

**Key modules**

- `crates/hipfire-arch-qwenimage-spec/src/lib.rs`: 84 lines: QwenImageSpec implements Arch, Diffusion, Ingest; registered via register_arch!(QWEN_IMAGE_SPEC, Diffusion, Ingest).

**Usage and entry points**

Linked by hipfire-arch-specs and hipfire-archs (force-link). Read by the quantizer through the ArchRegistry.

**Design intent**

Minimal spec; no boundary or precision overrides, so it relies on the shared MMDiT prior in hipfire-arch-api.

## crates/hipfire-arch-krea2-spec

*confidence: high*

Offline Ingest spec for Krea2 MMDiT (arch_id 17) with Krea-specific importance: boundary blocks (first and last of 28 transformer layers) and attention or ff.down writers are promoted to importance 255.

**Key modules**

- `crates/hipfire-arch-krea2-spec/src/lib.rs`: 191 lines: transformer_block_index, is_boundary_block, is_protected_resident, tensor_importance overrides.

**Usage and entry points**

Force-linked through hipfire-arch-specs. Quantizer reads its Ingest policy.

**Design intent**

Overrides the broad shared MMDiT prior because mixed precision needs finer resolution on boundary blocks. The doc comment explains the ordering of priority.

**Possible duplication**

- Boundary-block and attention-writer importance logic; also in crates/hipfire-arch-flux2-spec/src/lib.rs (is_target_boundary, is_attention, is_residual_writer) (Same pattern, different block indices.)

## crates/hipfire-arch-flux2-spec

*confidence: high*

Offline Ingest and Diffusion spec for the shared FLUX.2 family (Klein and SeFi variants, arch_id 23). Protects first and terminal blocks in both double and single transformer stacks.

**Key modules**

- `crates/hipfire-arch-flux2-spec/src/lib.rs`: 224 lines: block() parses double vs single stack prefixes; is_target_boundary matches block indices 0,3,4 (double) and 0,15,19 (single) for Klein-4B and SeFi-2B; attention and residual-writer classifiers.

**Usage and entry points**

Force-linked through hipfire-arch-specs. Pipeline metadata owns the SeFi dual-time distinction (comment in lib.rs).

**Design intent**

One spec for the shared FLUX.2 weight topology. Over-protects boundaries on purpose until artifact geometry can drive allocation (comment in lib.rs).

**Possible duplication**

- Same boundary and writer importance pattern as krea2-spec; also in crates/hipfire-arch-krea2-spec/src/lib.rs (tensor_importance, is_boundary_block) (Pattern repeated, not copied verbatim. FLUX.2 class-name matching also appears in crates/hipfire-diffusion/src/lib.rs diffusion_arch_id_for_metadata.)

**Legacy or possibly dead**

- Hard-coded block indices (0,3,4 / 0,15,19) tie the spec to two variants; the comment admits it.

## crates/hipfire-arch-specs

*confidence: high*

Offline aggregation of all -spec crates. Force-links them so their Ingest registrations survive linker pruning. The quantizer links this crate to get the policy registry without the GPU stack.

**Key modules**

- `crates/hipfire-arch-specs/src/lib.rs`: 92 lines: one use ... as _; per -spec crate (about 22 deps including krea2, qwenimage and flux2 specs).

**Usage and entry points**

Linked by hipfire-archs and hipfire-quantize, and by hipfire-coexistence, hipfire-train and hipfire-scheduler.

**Design intent**

One -spec per unique arch_id. Variant families reuse the base id (qwen35-vl under qwen35-spec) to avoid registry collisions, as the doc comment explains. Adding a family is one dep plus one line.

**Possible duplication**

- Force-link list duplicated in hipfire-archs force_link module; also in crates/hipfire-archs/src/lib.rs (also force-links specs via hipfire-arch-specs, plus serving crates)

## crates/hipfire-arch-api

*confidence: high*

Leaf capability layer: the Arch trait, optional capability traits (BatchedPrefill, ContinuousBatching, SpecDecodeChain, ToyModel, Diffusion), the declarative register_arch! macro, the ArchRegistry built from inventory, the arch_id constants table, and the offline Ingest policy (role classification, allocation, tensor manifests).

**Key modules**

- `crates/hipfire-arch-api/src/lib.rs`: 640 lines: ARCH_ID_* table (0 to 27, plus legacy DIFFUSION 0x30464944), Arch and capability traits, Caps, ArchRegistry, register_arch! macro (around line 494).
- `crates/hipfire-arch-api/src/ingest.rs`: 509 lines: TensorRole, PrecisionClass, CapReq, Ingest trait, transformer_role and mmdit_role classifiers, default_importance, allocate().
- `crates/hipfire-arch-api/src/tensor_manifest.rs`: 383 lines: TensorPattern and TensorManifest with {layer}/{expert} placeholders for shape checks.
- `crates/hipfire-arch-api/src/toy.rs`: 89 lines: ToyFixture and TensorSpec for CI toy models.

**Usage and entry points**

Dependency of 33 workspace crates. Consumers call registry() or hipfire-archs::registry(). Macro register_arch!(INSTANCE, Cap1, Cap2) used by every arch crate.

**Design intent**

Stated in the crate doc: leaf crate with std and inventory only, so the quantizer can link trait definitions without the runtime. Capabilities are declared in register_arch! (not autoderef specialization), so over-claiming fails to compile and under-claiming is caught by a completeness gate. Daemon never branches on arch_id == N. Design doc cited: docs/plans/2026-07-03-arch-capability-layer.md.

**Possible duplication**

- Role and importance classification per family; also in transformer_role and mmdit_role in crates/hipfire-arch-api/src/ingest.rs vs per-family overrides in crates/hipfire-arch-krea2-spec/src/lib.rs and crates/hipfire-arch-flux2-spec/src/lib.rs (Overrides are intentional, not copies.)

**Legacy or possibly dead**

- Legacy diffusion id ARCH_ID_DIFFUSION_LEGACY kept alongside per-family ids.

## crates/hipfire-archs

*confidence: high*

Serving-side aggregation point. Depends on every arch crate so their register_arch! registrations link into the binary. Exposes the process-wide ArchRegistry and is_diffusion_arch / artifact_kind helpers.

**Key modules**

- `crates/hipfire-archs/src/lib.rs`: 282 lines: registry() (OnceLock over ArchRegistry::build), is_diffusion_arch(u32) (checks legacy id or any registered Diffusion capability), artifact_kind_of_file, artifact_kind, and force_link module.

**Usage and entry points**

Used by hipfire-cli, hipfire-server, hipfire-serving-core, hipfire-diffusion (for is_diffusion_arch). Adding an arch = one Cargo dep plus one use line in force_link (per crate doc).

**Design intent**

Separates the serving link set from the lean offline set (hipfire-arch-specs). Serving-heavy factories (gemma4, idefics3, qwen2, qwen4exp) are listed here but kept out of the lean bundle. Crate doc says no daemon, scheduler or quantizer edits are needed.

**Possible duplication**

- Force-link list also present in hipfire-arch-specs; also in crates/hipfire-arch-specs/src/lib.rs

## crates/hipfire-arch-template

*confidence: high*

Copy-paste template for a new family's serving half: Template arch, TemplateConfig, weights, state and a ToyModel capability, all stubbed with constants and zeros. Not a real model and not linked at runtime except through hipfire-archs (force-link) to keep it compiling.

**Key modules**

- `crates/hipfire-arch-template/src/arch.rs`: 136 lines: stub config_from_hfq, load_weights, new_state.
- `crates/hipfire-arch-template/src/caps.rs`: 96 lines: impl Arch, impl ToyModel, register_arch! wiring on TEMPLATE_ARCH_ID (0xFF).
- `crates/hipfire-arch-template/src/template_model.rs`: 105 lines: placeholder model struct.
- `crates/hipfire-arch-template/README.md`: Add-a-family checklist: copy serving crate and spec crate, rename, set arch_id, implement forward as free functions.

**Usage and entry points**

Only through README instructions; force-linked by hipfire-archs. Its sibling spec is hipfire-arch-template-spec.

**Design intent**

Two-crate pattern (serving plus offline spec) sharing one ArchId so the registry merges them. README states shared scaffolding belongs in hipfire-runtime or hipfire-arch-api, not here.

**Legacy or possibly dead**

- Template ArchId 0xFF is reserved and never shipped. The README says the template is not consumed at runtime and exists only to keep it from rotting.

## crates/hipfire-arch-template-spec

*confidence: high*

Copy-paste template for a new family's offline Ingest spec. Depends only on hipfire-arch-api, so the quantizer can link it.

**Key modules**

- `crates/hipfire-arch-template-spec/src/lib.rs`: 104 lines: TemplateSpec with Ingest delegating to transformer_role, default_importance, default_requires; ArchId 0xFF shared with serving sibling.

**Usage and entry points**

Force-linked by hipfire-archs (force_link module). Mentioned in the hipfire-arch-deepseek4-spec comment as the override example.

**Design intent**

Shows the minimal Ingest delegation pattern. Only the body needs editing when copying.

**Possible duplication**

- Ingest delegation pattern repeated in every spec crate; also in crates/hipfire-arch-qwen35-spec/src/lib.rs, crates/hipfire-arch-gemma4-spec/src/lib.rs, crates/hipfire-arch-zaya-spec/src/lib.rs, and others (Boilerplate by design (template), not a bug.)

## crates/hipfire-media

*confidence: high*

Video-to-PNG frame extraction for the vision path. Shells out to ffmpeg (a subprocess, not Python in the engine), extracts lossless PNG at native resolution, expands limited-range luma, samples uniform slices, and can encode MP4.

**Key modules**

- `crates/hipfire-media/src/video.rs`: 400 lines: is_video, sample_indices, decode_frames (ffmpeg dump to scratch dir, uniform sample), encode_mp4.
- `crates/hipfire-media/src/lib.rs`: 19 lines: re-exports decode_frames, encode_mp4, is_video, sample_indices.

**Usage and entry points**

Used by hipfire-serving-core generate_vl.rs (decode_frames, is_video, around lines 984-1019), hipfire-server routes/videos.rs (encode_mp4 at line 229), hipfire-arch-gemma3-vl examples/infer_gemma3_vl.rs, and hipfire-cli commands/diffusion.rs.

**Design intent**

Quality-first: the lib and video docs explain why PNG and not JPEG, why limited-range expansion, native resolution, -vsync 0. Medical grayscale is the motivating case. GPU-free and not on the hot path.

## crates/hipfire-vision-cache

*confidence: high*

Content-addressed on-disk LRU cache for post-projector vision embeddings (xxh64 key from namespace plus image bytes, precision tier, VROW payload with checksum). Skips the SigLIP encode on a repeat image or video frame.

**Key modules**

- `crates/hipfire-vision-cache/src/lib.rs`: 832 lines: CacheKey (128-bit composite), CachedEmbedding (f32 mm_tokens x text_hidden rows), VisionCache (directory store with manifest LRU, atomic tmp+rename writes), FORMAT_VERSION, VROW_MAGIC.

**Usage and entry points**

VisionCache, CacheKey::new, CachedEmbedding::new used by hipfire-serving-core generate_vl.rs (open_vision_cache at line ~1230, lookup around line 1146, insert around 1168).

**Design intent**

Doc says the daemon hashes submitted bytes, probes, encodes on miss. Directional precision reuse: a stored higher-tier entry can serve a lower-tier request, never the reverse. Namespace folding keeps different towers from aliasing. Values stay f32 for byte-identical hits.

## Cross-cutting notes

- f16/bf16 conversion is reimplemented in many crates: hipfire-primitives::conv is the shared home, but hipfire-diffusion/src/quant_decode.rs keeps its own rounding f32_to_f16_bits (documented reason), and hipfire-cpu, hipfire-train, hipfire-arch-deepseek4, hipfire-arch-gemma3-vl and many examples define their own copies.
- PNG encoding is done directly in hipfire-diffusion lib.rs, hipfire-server sdapi.rs (several sites) and hipfire-cli diffusion.rs rather than through one helper.
- The Ingest per-family boundary/attention importance pattern is repeated across hipfire-arch-krea2-spec and hipfire-arch-flux2-spec, and each spec crate repeats the same Ingest delegation boilerplate.
- The force-link list of arch crates appears in both hipfire-archs (serving) and hipfire-arch-specs (offline); adding a family means editing both.
- Large monolithic files dominate the diffusion stack (hipfire-diffusion lib.rs, transformer.rs, gpu_ops.rs; hipfire-diffusion-coexist lib.rs). These are documentation and navigation hotspots more than correctness issues.
- Architecture-id constants and diffusion metadata matching (Flux2Transformer2DModel, Krea2Transformer2DModel, QwenImageTransformer2DModel strings) are duplicated in hipfire-diffusion diffusion_arch_id_for_metadata and in per-family specs by id; a single source of truth lives in hipfire-arch-api, but class-name strings are repeated in several places.
