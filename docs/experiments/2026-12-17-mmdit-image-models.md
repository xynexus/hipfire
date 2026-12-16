# FLUX.2 klein, Krea 2 and Qwen-Image on gfx1151 (2026-12-17)

System: Strix Halo, Radeon 8060S (gfx1151), 128 GB shared memory, ROCm 7.16,
nothing else on the GPU. 1024x1024, one image, whole CLI run including load, text
encoding and decode. Compared with diffusers 0.38 on the same GPU.

| | Steps, CFG | Before | 16-bit | int8 | int4 | Peak GTT, int8 |
| --- | --- | --- | --- | --- | --- | --- |
| Krea 2 Turbo | 8, 1 | 114 s | 57 s | 58 s | 53 s | 17.6 GB |
| FLUX.2 klein base 4B | 20, 4 | 282 s | 158 s | 149 s | 149 s | 14.0 GB |
| Qwen-Image | 20, 4 | did not run | 266 s | 236 s | 232 s | 24.0 GB |

int8 images match 16-bit ones by eye in all three. int4 keeps Krea's scene with
small changes, gives Qwen-Image a different but clean picture, and darkens FLUX.2.

## What was wrong

- **Rotary tables swapped mid-run.** The device weight cache was keyed by host
  address. The cos and sin tables are rebuilt every step, the allocator reused their
  addresses, and some steps rotated by the wrong table. FLUX.2 and Krea 2 images
  were quietly wrong and differed between runs with one seed. Per-step tables are
  now keyed by content. After the fix all 20 FLUX.2 steps track the reference and a
  seed gives identical bytes.
- **Qwen-Image**: plain tanh-GELU FFN read as GEGLU, missing final norm on the text
  encoder, no CFG norm rescale, wrong end of the sigma ramp. Now follows the
  reference at every step (final latent cosine 0.9957, which is bf16 drift).
- **The Wan/Qwen VAE** ran on the CPU. It now runs on the GPU (max difference 0.001).

## Speed

- **Attention was half the step.** The f16-operand WMMA kernel written for SDXL
  covers head dim 128 as well: Krea 2 step 12.5 -> 5.5 s.
- **int8 was 3x slower than bf16.** The tiled int8 GEMM has no LDS staging on this
  chip and cannot match hipBLASLt. A stored int4/int8 weight is now expanded to bf16
  and multiplied there, the route the LLM prefill uses. Krea 2 int8: 351 -> 104 s
  before the attention change. The activation also stays bf16.

What is left in a Krea step is 71% GEMM, 29% attention.

## Memory

- The quantizer skipped what it did not recognise: FLUX.2's fused single-stream
  projections and every text encoder. FLUX.2 int8 was 15.6 GB of a 16.0 GB source;
  now 8.8. Text encoders are always int8, since they run once per prompt.
- Embeddings were decoded to f32 whole. Rows are now read from the file.
- Qwen-Image's modulation is a third of its parameters (6.8 of 20.4 B) and was held
  as f32 in host memory: 30 GB resident, now 1.
- The text encoder is freed after the prompt and the denoiser before the VAE
  (Qwen-Image int8: 33.8 -> 24.0 GB; the other two rows predate that last step).

## int4

- The packer scaled each group by its largest value. It now uses the clip search the
  LLM formats use; Krea's int4 scene went from different to nearly the same.
- **Qwen-Image modulation must not be int4.** With it the image is mostly noise.
  With only modulation at int8 the same int4 file is clean.

## Limits

- One prompt and one seed per comparison, judged by eye.
- The route needs hipBLASLt and wave32 WMMA. Other targets keep the tiled kernels,
  or widen the weight to bf16 for text encoders.
