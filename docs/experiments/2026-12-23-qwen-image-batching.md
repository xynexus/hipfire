# Qwen-Image batching on gfx1151 (2026-12-23)

State box: halo, Strix Halo gfx1151 (Radeon 8060S, 128 GB UMA). CLI runs beside
the idle chat service; 8 Lightning steps, cfg 1, oq6. Step times are steady-state
(steps 2-8), so model load and text encoding are left out.

Question: halo is bandwidth-bound for LLM decode, so does one batched pass that
reads the weights once per step make N pictures cost about one?

## txt2img, Qwen-Image-Lightning-8steps

| Size | N=1 | N=2 | N=4 | per image at N=4 |
|---|---|---|---|---|
| 384x512 | 0.92 s/step | 1.49 | 2.78 | 0.70 (-24%) |
| 768x1024 | 3.02 s/step | 5.64 | 11.1 | 2.78 (-8%) |

Peak GTT on top of the idle box: 24.7 GB at N=1 to 29.8 GB at 768x1024 N=4,
mostly the weights.

No: at these sequence lengths the transformer GEMMs are already
compute-bound, so a batch saves only the weight re-reads (a quarter at
384x512, under a tenth at 768x1024). The batched images match the single-image
run with the same seed at 43 dB.

## img2img, Qwen-Image-Edit-Lightning-8steps (one init image)

| Size | N=1 | N=2 | N=4 |
|---|---|---|---|
| 384x512 | 6.15 s/step | 12.6 | 25.4 |

Linear: no saving. The edit step is ~6x the txt2img step at the same output
size, so the reference image dominates the sequence. 768x1024 was not run.

## What changed

Every image importer wrote `max_batch: 1` (the import default) while marking the
artifact `batched_runtime`, so any batch was refused. The declaration now binds
only unbatched runtimes (LTX); the server's `sdapi_max_batch_size` (8) is the
limit for the rest. `/sdapi` already seeds batch images seed, seed+1, ... and
lists them in `info.seeds`.
