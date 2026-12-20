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
