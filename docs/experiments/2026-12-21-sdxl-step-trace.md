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
binary); the earlier 51 s was a memory-pressure moment. Weights now stay loaded
between requests (SDXL warm image 22 s), released when a chat model needs the
memory.

## Krea-2 Turbo (same box, 1024x1024, CFG 1, 8 steps)

Krea-2 is a 28-block single-stream MMDiT: hidden 6144, 48 query heads over 12
key/value heads of 128, a 16384-wide SwiGLU, 4104 tokens at 1024px; the
artifact stores the linears as plain int8 (oq8), expanded to bf16 for
hipBLASLt at every use. Step trace before: 4.95 s, 4.65 s busy:

| Kernel | ms/step | |
|---|---|---|
| hipBLASLt GEMMs | 2730 | ~33 TFLOPS, 56% of the f16 WMMA peak |
| attention (WMMA flash) | 577 | 20.6 ms a call, ~20 TFLOPS |
| oq8 -> bf16 expansion | 371 | bandwidth-bound, ~227 GB/s |
| f32 <-> bf16 conversions | 354 | around every product |
| norms, modulate, gates, RoPE, GQA repeat, pack | ~520 | |

What landed:

| Change | Effect |
|---|---|
| GQA inside the attention kernel (no 4x K/V repeat) | 20.6 -> 17.0 ms a call: the four query heads on a K/V head share it in L2; repeat kernel and a K/V clone per block gone |
| FFN in bf16 between its products (plain int4/int8, no bias) | bit-identical to the f32 path; a third of the bytes per row, so 4104 rows run in one pass |
| One FFN pass instead of 2048 + 2048 + 8 | each pass re-expanded all three 6144x16384 int8 weights (111 ms/step); the 8-row tail ran three GEMMs for nothing |
| q/k/v/gate and up/gate convert their input once | 399 -> 91 conversions a step |
| RMS norm + adaLN modulate, and q/k head norm + RoPE, each one pass | bit-identical; norm loops unrolled (1.95 -> 1.75 ms a 4104x6144 norm) |

Step after: **4.47 s** in a trace; alternating A/B runs against the deployed
binary: 4.57-4.85 vs 5.10-5.35 s/step (8-14% per pair, run-to-run noise ~4%).
Served 1024px image beside the chat model: 46.7 -> 41.8 s cold, 42.8 -> 38.1 s
warm, until heatguard's thermal level 1 starts pacing back-to-back images (46-56
s). Images: identical except where the FFN's single pass gave hipBLASLt another
tile shape (N 4104 vs 2048); Krea's steps amplify that rounding to 26 dB PSNR,
the same picture with small detail changes. SDXL output is unchanged bit for bit.

Tried and dropped:

- Two query tiles a wave (K/V loads used twice): 192 VGPRs plus 532 B of
  scratch; attention 577 -> 941 ms.
- K/V tiles shared through LDS by a block's four waves (head-aligned blocks,
  register-prefetched double buffer): 16.6 vs 16.6 ms. With GQA the K/V reads
  already hit L2; at 256 VGPRs (no spills) 18.2 ms from lost occupancy.
- Score product as two independent WMMA chains: noise.
- Lazy softmax rescale (only when a maximum grows by 2^8), mask only on the
  last tile, softmax scale folded into Q at pack: no change. The kernel is
  neither L2- nor VALU-bound; latency and occupancy at 176 VGPRs look like the
  limit.
- Sigmoid output gate applied in the attention store: attention 479 -> 655
  ms/step for a 40 ms pass saved; the gate read follows the kernel's scattered
  store order.

### The GEMMs themselves

Each Krea GEMM alone (bench_hblt_candidates, random operands) runs at 40-44
TFLOPS; inside the step they averaged ~32. Per role, against the trace:

| GEMM (per call) | Alone | In the step | Cause |
|---|---|---|---|
| FFN down, K=16384 | 25 ms | 40 ms unsplit, 2 x 13.9 split | bf16 intermediate rows unpadded: 32 KiB apart, cache-set collisions (alone, unpadded: 46 ms) |
| FFN up/gate, M=16384 K=6144 | 20.8 ms | 11.1 + 13.7 ms | K-split: the accumulating half re-reads and re-writes a 134 MB product |
| q/gate/out, M=K=6144 | 7.8 ms | 4.3 + 5.2 ms | same |

Padding the intermediate as the route pads converted activations, and splitting
K only when K > M (the product smaller than the activation): GEMMs 3080 -> 2639
ms a step, **step 4.47 -> 4.03 s**, warm served image 38.1 -> 34.9 s.

Constant operands (the old bench) time ~10% faster than random ones: less
switching, higher clocks on this power-limited part. The heuristic's first
candidate is within 2-15% of the best on these shapes (down: 25.4 vs 21.3 ms);
tuning is skipped above 24 GFLOP because timing 16 candidates of these sizes
takes seconds, about what it would save over five images.

Still open: the GEMMs are ~65% of the step at ~70% of peak; the int8 expansion
(156 ms) is pure bandwidth and would only go with an int8 x bf16 GEMM, which
lost 3x here before; gated residual, the GEMM output widening and the sigmoid
gate (~190 ms) would go with bf16 activations between blocks.
