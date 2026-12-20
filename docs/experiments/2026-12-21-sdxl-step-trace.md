# Where an SDXL step goes on gfx1151

Box: halo, Strix Halo gfx1151 (8060S, 40 CUs), 128 GB unified memory,
2026-12-21. Model: LUSTIFY OLT SDXL fine-tune, fp16 `.hfq`. Image: 1024x1024,
DPM++ 2M, CFG 6. Run: `hipfire diffusion txt2img`, 8 steps, under
`rocprofv3 --kernel-trace --stats`, with the server stopped and nothing else on
the GPU.

## Timing

| | Time |
|---|---|
| Steady step, CLI | 1.40 s |
| Steady step, served (beside a 61 GB chat model) | 1.8-2.0 s |
| First step (lazy weight upload) | 7.0 s |
| VAE decode | ~3 s |
| 25-step image, served | 51 s |

The GPU is busy 98% of a steady step (7,810 kernels), so launch overhead is not
the problem; kernel efficiency is.

## One steady step (1,410 ms of GPU time)

| Share | ms | What |
|---|---|---|
| 44.7% | 630 | convolution: `conv2d_wmma` ~430 + `conv_band_nhwc` layout prep ~200 |
| 27.4% | 387 | linear layers (hipBLASLt bf16 + gemm) |
| 13.0% | 184 | f32 elementwise: bias, GEGLU, add, SiLU, layout |
| 5.7% | 80 | f32 <-> bf16 conversion |
| 4.3% | 60 | attention |
| 2.7% | 38 | group / layer norm |
| 2.1% | 30 | attention pack |

## Against the hardware

Peak is about 59 TFLOPS (f16 WMMA, 40 CUs at ~2.9 GHz). FLOP counts below are
computed from the SDXL UNet shapes, two forwards a step for CFG:

| Part | TFLOP/step | Time | Rate | Of peak |
|---|---|---|---|---|
| Convolution | ~2.9 | 630 ms | ~4.6 TFLOPS | ~8% |
| Linear | ~8.6 | 387 ms | ~22 TFLOPS | ~37% |
| Attention | ~1.5 | 60 ms | ~25 TFLOPS | ~42% |
| Whole step | ~13 | 1,410 ms | ~9 TFLOPS | ~15% |

Linear and attention are already reasonable. Convolution is not: the best
shapes (1280 ch at 32x32) reach ~15 TFLOPS, the 320 ch convs at 128x128 ~8, the
upsample convs ~5-7, and a third of all convolution time is the band layout pass
that runs before each WMMA conv. The f32 glue around the matmuls (bias, GEGLU,
residual add, norm, dtype conversion) is another ~330 ms of pure memory traffic.

## What would move it

- Convolution reading NHWC f16 directly (implicit GEMM), dropping the band pass,
  and tuned toward the 15 TFLOPS the best shape already reaches: ~400-500 ms.
- f16 activations with bias/GEGLU/add fused into the GEMM epilogues and the
  conversions gone: ~200 ms.
- Together a step would be ~0.7 s, a 25-step image ~20 s served.
- The served step is ~0.4 s slower than the CLI one; not traced yet.

## Follow-up: what landed (same box, same image, CLI)

| Change | Steady step | Notes |
|---|---|---|
| Baseline | 1.38 s | |
| Band pass as an LDS transpose (NCHW reads along x, NHWC writes along c) | 1.19 s | bit-identical; 200 -> 13 ms/step |
| Conv register tile 64x64 a wave (was 32x32) | 1.03 s | bit-identical; conv 430 -> 266 ms |
| Plain bf16 linears to hipBLASLt for any K % 16 (the 256 rule is Opus's) | ~1.0 s | K = 640 and the 77-row text K/V left the m128 kernel |
| Bias added in hipBLASLt's bf16 -> f32 store | 0.96 s | the separate row-bias pass (66 ms) is gone |
| Conv as an LDS implicit GEMM (128x128 a block, K step 32, double-buffered) | 0.79 s | conv 266 -> 149 ms; VAE convs too |
| f16 weights to bf16 on the host in parallel, no f32 copy | first step 7.0 -> 3.0 s | the serial f32 decode was the first step |
| Batched CFG for SDXL (added conditioning stacked too) | 0.79 s | neutral at 768/1024, 0.22 -> 0.19 s at 512; one pass instead of two |

25-step 1024x1024 image: **44.4 s -> 24.8 s**. Against the old output: 40-48 dB
PSNR (bf16 rounding of GEMM outputs, drift over steps); visually the same image.

Tried and dropped:

- Four waves a block on adjacent 64x64 register tiles: 266 -> 260 ms, noise;
  cache sharing was not the limit.
- Register double-buffering of the next K slice in the register-tiled conv: 266
  -> 290 ms (more VGPRs, lower occupancy).

The served path is no longer slower than the CLI (43 s vs 44 s with the old
binary); the earlier 51 s was a memory-pressure moment. Still open: every request
re-uploads the weights (~2 s of step 1 plus ~1 s before the VAE), and
FLUX.2 / Krea run ~11 s a step, untouched by this work.
