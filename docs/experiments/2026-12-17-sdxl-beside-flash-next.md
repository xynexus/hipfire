# SDXL (LUSTIFY OLT) beside Flash-Next on gfx1151

Box: halo, Strix Halo gfx1151, 128 GB unified memory, 2026-12-17. Model: an SDXL
fine-tune, fp16, 6.9 GB `.hfq`, unquantized. Flash-Next 180B `--oq4.5` (about
93 GB resident) stays loaded throughout. Images: 1024x1024, 25 Euler steps,
CFG 5.

## Result

| | Before | After |
|---|---|---|
| Image, CLI | 278 s | 56.8 s |
| Sampler step | ~9.5 s | 1.6 s |
| Peak GTT | 109.9 GB | 105.1 GB |
| Lowest host memory available | 5.3 GB | 21.8 GB |
| Flash-Next survives the image | no (memory guard unloads it) | yes |

Old and new images differ by 43.6 dB PSNR at 1024 (mean 0.60/255).

## What it was

- **Host memory.** Every weight was decoded to f32 at open, four times the file
  once the device copy is counted. `LazyWeight` leaves it in the file and uploads
  the 16-bit payload; the f32 decode runs only when a CPU path asks for it.
- **Arithmetic, not conversion.** The suspicion was f16/f32 conversion. A kernel
  trace put conversions at ~3% of GPU time. Convolution was 45% and attention 43%,
  the first starved by its memory layout, the second in plain f32. Both are now
  WMMA kernels with f16 operands and f32 accumulation.
- **Group norm** then rose to 14%: its statistics ran in one wave per group. Now
  512 work-items per group.

## What only showed up in the server

- `GpuTensor` has no `Drop`, so a finished image left its weights on the device. A
  CLI run hides that by exiting; in the server the second request hit the
  allocator's headroom check. `HipRuntime::track_allocations` + `free_tracked` now
  return everything when the generation context drops, interrupted runs included.
- The live preview decoded a full VAE image with a fresh weight upload on every
  step, whether or not anyone was watching, and a failed preview failed the image.
  Now every 10th step, only if a client polled, and never fatal.
- A chat sent during an image waited for the whole image (28 s in the test). The
  preempt watcher looked at the scheduler queue, but a chat first waits for the
  engine and queues afterwards. It now watches both, and the image pauses between
  steps instead of aborting and starting again from its seed.

- The same seed gave a slightly different image from run to run (PSNR ~42 dB):
  hipBLASLt's per-shape solution timing picks a different winner each time and the
  candidates round differently. `Gpu::hipblaslt_tune` is off for diffusion: 5 of 5
  runs identical at 512 and 1024, same speed.
- Each image leaked ~36 MB of loaded code objects. Tracked modules are unloaded
  and the hipBLASLt handle is closed with the rest.
- img2img at 1024x1024 ran for over ten minutes and held the GPU turn: the VAE
  encoder had no device-resident path and did much of its work on one CPU core.
  It now mirrors the decoder; the whole CLI run (16 of 25 steps) takes 35 s.
- The same encoder padded its downsampling convolutions on all four sides.
  diffusers and BFL pad the bottom and right only, so every level was shifted.
- img2img above denoising strength ~0.5 gave a grey blur with Euler. The init
  latents were noised as `alpha*x0 + sigma*n` (the DDIM/DPM form); Euler needs
  `x0 + sigma*n`. The two agree at low sigma, so 0.2 looked fine. Inpainting's
  masked reference used the same function.
- axum's 2 MB body limit refused a 1024x1024 img2img input. Now 64 MB.

## Limits

- WMMA attention then covered head dims 64 (SDXL) and 512 (VAE) only; FLUX, Krea
  and Qwen-Image (128) followed in `2026-12-17-mmdit-image-models.md`.
- The WMMA convolution is gfx11 only; other targets keep the f32 kernel.
- Linears still run as bf16, slightly coarser than the fp16 source; not compared.
- A single-file SDXL checkpoint import still drops `add_embedding`. Use the
  diffusers layout.
- Eight steps leaves a hatch texture. That is too few steps, not a bug.
