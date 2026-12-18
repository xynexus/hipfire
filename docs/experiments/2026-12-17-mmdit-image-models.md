# FLUX.2 klein, Krea 2, Qwen-Image and LTX-2.3 on gfx1151 (2026-12-17)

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

What was left in a Krea step was 71% GEMM, 29% attention.

- **Attention again: the data layout was the limit, not the arithmetic.** Keys and
  values are now packed per head into contiguous tiles of 16 positions before the
  product. Kernel time: 4608 tokens 33.8 -> 13.7 ms, 9600 tokens 190 -> 49 ms. Tried
  and dropped: fencing the loads into groups (slower), reloading the query (no
  change), 32-bit instead of 64-bit division (no change). Packing by striding over
  rows ran at 37 GB/s; reading rows in order and scattering the writes fixed it.

Whole runs after this, nothing else on the GPU: Krea 2 Turbo int8 50 s (8 steps),
FLUX.2 klein int8 139 s (24 steps, CFG 4), SDXL 44.6 s (25 steps), Qwen-Image int8
212 s (24 steps, CFG 4).

## Memory

- The quantizer skipped what it did not recognise: FLUX.2's fused single-stream
  projections and every text encoder. FLUX.2 int8 was 15.6 GB of a 16.0 GB source;
  now 8.8. Text encoders are always int8, since they run once per prompt.
- Embeddings were decoded to f32 whole. Rows are now read from the file.
- Qwen-Image's modulation is a third of its parameters (6.8 of 20.4 B) and was held
  as f32 in host memory: 30 GB resident, now 1.
- The text encoder is freed after the prompt and the denoiser before the VAE
  (Qwen-Image int8: 33.8 -> 24.0 GB; the other two rows predate that last step).

- 28 operations that upload their inputs never freed them, about 2.5 GB an image.
- The feed-forward widened all tokens at once. It now takes 2048 at a time and
  activates in place, and a block frees its inputs at their last use.
- The expansion scratch stayed the size of the largest product so far. It is freed
  between stages (LTX text encoder to transformer: 22.2 -> 20.1 GB peak).

**Running out slowly is worse than failing.** Beside a 93 GB chat model about 20.6 GB
is free. Near that limit the allocator empties its cache and goes back to the driver
for every operation, and each allocation makes the kernel reclaim pages to find 2 MiB
blocks: the machine swapped at 70 MB/s with 16 GB free and the GPU at 60%. A
Qwen-Image-Edit step took 48 s there, and 25 s once the peak was lower.

## Beside a loaded chat model

Qwen3.8-Flash-Next resident throughout; chat runs at 57-59 tok/s during and after.

| | Steps | Time |
| --- | --- | --- |
| Qwen-Image oq6 | 24, CFG 4 | 209 s |
| Qwen-Image-Edit oq6 | 24, CFG 4 | 595 s, with three chats in between |
| LTX-2.3 oq6, 768x512, 121 frames | 8 | 166 s |

Image jobs used to give way to chat between steps only, so a chat during an edit
waited 22 s for its first token. They now offer the GPU at every attention call:
0.2 to 0.7 s, or 2.6 s if the image model is still loading.

## Qwen-Image-Edit

Vision tower, reference latents and prompt template follow diffusers. oq6 against the
bf16 reference from the same noise, 12 steps, CFG 4: latent cosine 0.99997 after step
1, 0.998 after 7, 0.989 after 12, and the two pictures look the same. Both are harsh,
with blown contrast; that is the model at CFG 4, not this port.

The image tokens of the prompt match only to 0.86. That is the tower amplifying
rounding: the reference at bf16 against its own f32 gives 0.988, and the reference on
our resized picture (one 8-bit level off at most) against its own gives 0.976.

## Lightning LoRAs

`diffusion import --lora <file> --scheduler-config <json>` merges a LoRA into the
transformer before quantizing, so it costs nothing at run time. A LoRA that names a
weight the model lacks is refused, not applied in part. With the 8-step Qwen-Image
Lightning V2.0 (shift 3, no terminal shift, CFG 1) an oq6 image takes 41 s instead of
about 210, and lettering stays clean. An edit with the Edit Lightning LoRA takes 137 s
beside a loaded chat model instead of 595, and the picture is nearly the same one. The server defaults to 8 steps and CFG 1 for
Qwen-Image models with "lightning" in the name.

## LTX-2.3 22B distilled

Text to video, 8 steps without CFG. Gemma 3 12B and the connectors are int8, the
transformer oq6. 141 s alone for 768x512x121: text 12, steps 11.4 each, decoding 38.
The picture is judged by eye on three clips; it has no numeric comparison with a
reference yet.

The sound is decoded to 48 kHz stereo: the mel decoder and the first vocoder (16 kHz),
then the second vocoder, which adds the upper band to a resampled copy. Against
diffusers at f32 on the CPU, from the same latents: cosine 1.0, largest difference of a
sample 0.0013 at RMS 0.18 (3 s clip). The kernels are plain f32 loops.

A picture can be given as the first frame (`image` in the API, `--image`). Its tokens
keep timestep zero and are not sampled; the crossing between picture and sound uses the
sampled timestep for all tokens, as the reference does for 2.3. A single frame makes
the causal video encoder a 2-D network, so it reuses the decoder's layers. The first frame comes
back at 33 dB from the picture, after H.264. A 4 s clip takes 143 s beside the chat model.

## Serving overhead

In the service, next to the chat model, SDXL took 67-80 s against 46 s from the command
line, and FLUX.2 163-221 s. Two causes:

- The pause hook emptied the GPU's queue at every attention, which left the GPU idle a
  third of the time on SDXL's short kernels. Pauses are now about 200 ms of GPU work
  apart, by adapting how many attentions to skip; a limit in host time would let a
  large model queue a whole step.
- The buffer pool gave back every buffer of a size class that was too small for a
  request. Steps that mix sizes then allocated them anew each time, and near the memory
  limit the kernel swaps to make 2 MiB pages. It now looks for one that fits and gives
  back at most one. Swapping in an SDXL run fell from 1.9-2.9 GB to 0.6-0.9 GB; same
  image.

In the service after both: SDXL 44 s, FLUX.2 137 s. A chat that arrives during an image
has its first token in 0.2-0.55 s.

## Editing with FLUX.2 klein

img2img at `denoising_strength` 1 now edits by instruction: the picture's latents follow
the noisy ones as tokens, ten steps away on the first rope axis. At full strength
nothing of the picture is left in the noise, so plain img2img has no use for that value.
Lower strengths work as before. Two edits (snow on everything; a blue and white striped
tower) changed what was asked and nothing else, judged by eye. 270 s at 1024x1024 with
24 steps and CFG 4, about twice a plain image, beside a loaded chat model.

## int4

- The packer scaled each group by its largest value. It now uses the clip search the
  LLM formats use; Krea's int4 scene went from different to nearly the same.
- **Qwen-Image modulation must not be int4.** With it the image is mostly noise.
  With only modulation at int8 the same int4 file is clean.

## Limits

- One prompt and one seed per comparison, judged by eye, except where a cosine is given.
- The route needs hipBLASLt and wave32 WMMA. Other targets keep the tiled kernels,
  or widen the weight to bf16 for text encoders.
