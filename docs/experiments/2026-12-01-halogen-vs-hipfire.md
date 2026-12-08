# halogen vs hipfire on halo (gfx1151, Ryzen AI Max+ 395, 128 GB), 2026-12-01

Same client for both engines (`~/.hipfire/scratch/halogen_cmp.py`): OpenAI chat
completions, non-streaming, temperature 0, thinking off. Decode = 256 tokens on
three prompts (code / proof / prose), wall clock incl. a ~30-token prefill.
Prefill = a nonce-prefixed synthetic prompt, `max_tokens: 1`, wall clock /
`usage.prompt_tokens`. hipfire = the running `deploy/halo` server (8 GiB expert
LRU; the `perf/qwen4exp-expert-fit` branch is not deployed). halogen 0.1.4 run
locally from the cached image with its own 27B checkpoint; Flash-Next halogen
figures are the published 0.20.7 ones (weights not downloaded: 110 GB).

## Qwen3.8-27B

| | hipfire `--oq4.25++` (15.5 GB) | halogen 0.1.4 local (35.9 GB ckpt) | halogen 0.21.0 published (12.8 GiB) |
|---|---|---|---|
| decode, no drafting | **14.1-14.5 tok/s** | 10.6 tok/s | 15.1 |
| decode, drafting (default) | — (DFlash drafters parked: slower than plain) | 19-36 tok/s (mean ~27) | 37.9 |
| prefill 2.7K tok | 387 tok/s | 605 | 578 (2K) |
| prefill 10.9K tok | 380 tok/s | 586 | 605 (8K) |

halogen's local numbers match its published 0.1.4 row (610 / 583 prefill, 26.5
draft, 10.5 serial), so this box is representative and the published Flash-Next
figures are a fair proxy.

- Plain decode: parity. hipfire's GEMV is at ~90% of the bandwidth ceiling and
  halogen 0.21 reads a similar number of bytes; nothing left here.
- Drafting: halogen's DFlash2/MTP gives 2.5x; ours is parked. This is the 27B gap.
- Prefill: halogen +55%. Its W4A4 int4 GEMM over a separate int4 trunk copy
  (see `2026-10-08-halogen-kernel-shapes.md`) against our W4A8/W4A16.

## Qwen3.8-Flash-Next-180B

| | hipfire `--oq4` (170 GB, experts paged) | halogen 0.20.7 published (62.1 GiB + 47.7 GiB FP8 n-gram) |
|---|---|---|
| decode | **9.0-9.6 tok/s** | 41 serial, 67-121 drafting (by text type) |
| prefill 2.7K tok | 66 tok/s | ~1,980 (8K) |

- Decode 4.4x behind without drafting, 7-13x with. halogen keeps all experts
  resident at 4.16 bpw; we page them through an 8 GiB LRU (the expert-fit branch
  keeps them resident, ~1.7x on decode, still far short).
- Prefill 30x behind: the dominant gap, and the one agent workloads feel.

## Why halogen's drafter wins on the 27B (phase probe, same day)

`HIPFIRE_SPEC_PHASES=1` / `HIPFIRE_MTP_PHASE_TIMERS=1`, Qwen3.8-27B `--oq4.25++`,
code prompt, 256 tokens greedy, kvarn KV. Plain decode 14.37 tok/s (~70 ms/token).

| drafter | tok/s | tau | draft | verify | replay |
|---|---|---|---|---|---|
| DFlash2 adaptive B | 23.8 | 2.11 | | | full prefill on 41/82 cycles |
| DFlash2 B=8 | 26.0 | 3.11 | 12 ms | 84 ms (8 pos) | 67-82 ms on 48/62 cycles (`replay_full_prefill`), 0 on full accept |
| native MTP (q8 head, `mtp_only_demo`) n=1 | 8.7 | 1.80 | 5.5 ms | 106 ms (2 pos) | ~104 ms, every cycle |
| native MTP n=3 | 7.8 | 2.02 | 15.7 ms | 144 ms (4 pos) | ~104 ms, every cycle |

halogen 0.21 (published): 15.1 serial -> 37.9 drafting with the native MTP head,
confidence-gated chain (`HALOGEN_MTP_GATE_P=0.90`, up to 7), prompt lookup, and
an acceptance-floor off-switch. At ~66 ms serial that is a cycle of roughly one
serial decode per ~2.5 tokens: verify ~= one weight sweep, no replay.

What separates us, in order of size:

1. **Rollback re-runs the model.** Any partial accept replays the committed
   prefix through the whole trunk (~one more verify). Both cheap paths exist and
   are OFF because they are wrong (`speculative.rs` ~6535): GDN-tape replay
   restores the wrong DeltaNet state (diverges from AR), and
   `HIPFIRE_DFLASH_CHECKPOINT_ROLLBACK` (restore the per-position state verify
   already wrote, halogen's evident approach) collapsed acceptance 0.399 -> 0.014.
   Fixing checkpoint rollback is worth up to ~1.8x on rejecting cycles.
2. **The MTP path is not on the fast verify.** 106 ms to verify 2 positions vs
   84 ms for 8 on the DFlash path, and `spec_step_mtp` replays EVERY cycle (even
   on full accept). Draft cost is already halogen-class (5.5 ms/step).
3. **MTP chaining is broken past step 1.** First draft accepted 87.5% (n=1, tau
   1.875; DMTP paper reports 80-96% T1), but n=2/3/5 add almost nothing
   (tau 2.02 / 2.08 / 2.08 where ~3.2 is expected). Likely the k>0 step's input
   hidden / position / KV slot.
4. Our 27B artifact drops the MTP tensors at quantize; the head was extracted
   with `mtp_extract --quant q8` (430 MiB) for this probe.

Not the lever: DFlash2 acceptance (tau 3.1 at B=8 is fine). DMTP (arXiv
2611.37561: MTP first token + DFlash block) would add 10-20% tau on top, but only
after 1-3.

## Follow-up: checkpoint rollback works (PR #503)

`HIPFIRE_DFLASH_CHECKPOINT_ROLLBACK=1` no longer collapses acceptance. It
engages through the daemon on both the 27B and the 35B-A3B (FP32 DeltaNet
state, which is the config default here):

| greedy, 256 tok | replay | checkpoint |
|---|---|---|
| 27B + DFlash2 B=8, `dflash_spec_demo` | 21.4 tok/s | 40.4 (tokens byte-identical to replay) |
| 27B + DFlash2 adaptive B, demo | 23.8 | 43.6 |
| 27B + DFlash2 B=8, daemon (r1 / r2) | 29.0 / 23.6 | 42.6 / 37.6 |
| 35B-A3B + DFlash B=16, daemon, 5 req incl. session_id | 20.2-22.9 | 45.2-51.1 |

That puts the 27B at ~40 tok/s drafted vs halogen 0.21's 37.9. PR #503 makes
it the default and fixes a latent slot-stride bug (pooled `buf.size()` vs
tensor bytes). The 27B DFlash2 drafter is still parked by filename
(`.parked-slower-than-plain-decode`); unparking it is a deploy step.

All drafted runs, both rollback paths and adaptive-vs-fixed B, split from
`--ar-baseline` at token 38: a batch-size-dependent near-tie in verify, not a
rollback defect. Unexplored.

## Task mix: DFlash2 vs DFlash1 vs n-gram (checkpoint rollback on)

Qwen3.8-27B `--oq4.25++`, 9 tasks x 192 tokens greedy (`~/.hipfire/scratch/spec/`).
Daemon = `hipfire-daemon` JSON-lines, one load per config, requests in order.

| task | plain (daemon) | DFlash2 daemon | tau | DFlash2 demo | DFlash1 demo | n-gram only | DFlash2 + n-gram |
|---|---|---|---|---|---|---|---|
| translate | 14.7 | 47.0 | 3.80 | 44.6 | 29.1 | 17.8 | 40.3 |
| json | 14.7 | 47.3 | 3.78 | 43.2 | 29.0 | 16.3 | 40.0 |
| math | 14.7 | 51.0 | 4.16 | 49.1 | 22.2 | 16.3 | 44.2 |
| repetitive | 14.7 | 61.1 | 5.26 | 49.1 | 39.7 | 18.2 | 43.3 |
| code | 14.7 | 42.0 | 3.27 | 38.8 | 24.5 | 15.9 | 36.7 |
| sql | 14.7 | 57.2 | 4.88 | 53.8 | 29.1 | 17.2 | 42.9 |
| factoid | 14.7 | 38.4 | 2.96 | 34.4 | 23.8 | 14.8 | 31.2 |
| prose | 14.7 | 29.5 | 1.98 | 28.4 | 23.8 | 17.2 | 29.5 |
| edit (copy-heavy) | 14.7 | 48.8 | 4.03 | 40.4 | 28.0 | 16.4 | 36.2 |
| edit, repeated | 14.7 | 48.8 | 4.03 | | | 24.0 | 43.4 |

- DFlash2 is at spec: mean tau 3.8 (acceptance length ~4.8 incl. bonus, the
  DFlash2 paper's figure for this model). Daemon mean 46.9 tok/s = 3.2x plain.
- DFlash1 for the same target is strictly worse (0.5-0.8x DFlash2): retire it.
- n-gram spec (`ngram_spec`, default off) works: engages, drafts, persists across
  requests in RAM, +1-24% alone, 1.6x on a repeated request. But combined with
  DFlash2 it LOSES 0-29%: the spec loop tries n-gram first and skips the drafter
  on a hit, and n-gram spines accept ~14% vs DFlash2's ~50%. Leave it off when a
  drafter exists, or gate it (`ngram_spec_min_acceptance`, longest orders only)
  — untested.

## Halogen Flash-Next measured locally (2026-12-02)

halogen 0.21.0, `qwen38-flash-next-v2.hgn` + ngram table, same client
(`halogen_cmp.py`), same box:

| | halogen drafting | halogen serial (`HALOGEN_DRAFTER_DEFAULT=0`) | hipfire `--oq4` |
|---|---|---|---|
| decode code / proof / prose (256 tok, wall) | 92 / 92 / 60 tok/s | 40 / 40 / 40 | 9.0 / 9.4 / 9.6 |
| prefill 2.7K / 10.9K | 1,910 / 2,056 tok/s | | 66 |

Matches the published 41 serial / 67-121 drafting / ~1,980 prefill.

## Verify cost after checkpoint rollback (2026-12-02)

rocprofv3, 27B DFlash2 B=8: a ~101 ms cycle was 72.8 ms of verify GEMVs (vs
59.8 ms for the same sweep at N=1), 6.1 ms DeltaNet, ~9 ms drafter, 2.9 ms of
state copies. The DeltaNet out_proj ran 140-180 us in verify vs 80-100 us with
checkpoint rollback off: it was absorbing the write-back of the per-token
snapshots (1.15 GB/cycle).

- **Delta tape (PR #506):** record each token's rank-1 factors instead of whole
  states; 46.07 -> 49.83 tok/s (+8.2%), 9 tasks x 2 runs, every token stream
  identical to the snapshot version.
- **KVarN dead-token V (PR #505):** `0 * undef` in the KVarN WMMA attention
  made window-only (short-prompt) prefill non-deterministic by 1 ulp, enough to
  flip drafts: DFlash output varied run to run. Fixed; AR, replay and
  checkpoint are now repeatable, and checkpoint-rollback output tracks AR far
  longer than replay does (replay leaves AR at token 19-50).
- **Split-K for the out-projections (negative):** +9 / +20 points of bandwidth
  in the microbench at B=8, no measurable end-to-end gain (flat to 0.1 tok/s
  where token streams match). The gap it targeted was the snapshot write-back.
  Branch `perf/multicol-splitk`, local only.

## Serving with DFlash2 (2026-12-02)

After merging #503-#506 and unparking the drafter: the server gives 34.6 / 44.1 /
24.7 tok/s on code / proof / prose (`halogen_cmp.py`, wall incl. ~0.28 s TTFT)
vs 14.1-14.5 plain and halogen 0.21's published 37.9. Daemon task mix decode
32.4-66.4 tok/s, mean 49.8 (identical to `dflash_spec_demo`).

State-copy census after #506 (`HIPFIRE_COPY_REPORT=1`, 58 cycles): 48 x 3 MB
DeltaNet S saves + 48 conv + 48 empty-scale copies per cycle (pre-verify
`target_snap.save_from`), 37 conv-slot restores, ~1.8 ms GPU per ~94 ms
cycle. Host time in D2D `hipMemcpy` is 0.65 ms/cycle: these copies do not
block the host on this ROCm. Not worth batching; dropping the S save needs a
pre-verify guarantee that verify takes the tape-writing GDN path.

## halogen 0.21.0 on the 27B, and why its prefill is 1.65x ours (2026-12-02)

The local 27B column above ran halogen-server 0.1.4, the last release of that
product. Since 0.21.0 the 27B is served by `halogen-flash-server` from a new
checkpoint (`halogen-qwen3.8-27b-ht4`, 12.84 GiB, Hadamard-rotated 4-bit with the
model's draft head); the two releases cannot load each other's checkpoints.
halogen 0.21.0 measured here, same client (wall clock incl. TTFT):

| | halogen 0.21.0 ht4 | hipfire server (DFlash2) |
|---|---|---|
| drafting decode code / proof / prose | 47.1 / 48.9 / 28.6 tok/s | 42.5 / 43.8 / 24.6 |
| prefill 2.7K / 10.9K | 634 / 659 tok/s | 387 / 380 |

Kernel traces (rocprofv3) of both engines, same two prompts (3.6K and 14.4K
tokens, nonce-prefixed, cold). hipfire through the daemon stdin route,
`--kvarn4`, DFlash off; halogen with rocprofv3 wrapped around its engine inside
the container and stopped with SIGINT so the trace finalizes. GPU seconds:

| bucket | hipfire 3.6K / 14.4K | halogen 3.6K / 14.4K | gap |
|---|---|---|---|
| GEMM | 5.29 / 21.15 | 4.38 / 17.95 | 0.91 / 3.20 |
| sparse outlier overlay | 1.08 / 4.41 | none | 1.08 / 4.41 |
| attention + KV quantize | 0.59 / 5.88 | 0.14 / 2.05 | 0.45 / 3.83 |
| gated DeltaNet | 0.59 / 2.45 | 0.11 / 0.43 | 0.48 / 2.02 |
| norms / elementwise | 0.43 / 1.71 | 0.10 / 0.87 | 0.33 / 0.84 |
| weight unpack / act quantize | 0.28 / 1.19 | 0.47 / 0.51 | -0.19 / 0.68 |
| total | 8.27 / 36.80 | 5.23 / 21.83 | 3.04 / 14.97 |

- **The W4A4 explanation no longer applies.** The 0.21 dense27 engine has no
  integer WMMA or integer dot instructions at all. Prefill unpacks the 4-bit
  trunk to bf16 per pass (`k_ht_deq_orig_p`, ~0.24 s, fixed per pass) and runs
  hipBLASLt bf16 GEMMs (Tensile `MT128x96x64` / `MT96x128x64`) at ~41 TFLOPS,
  plus its own f16-WMMA kernel straight from 4-bit for the K=17408 down
  projection (`k_ht_tg256`, ~37 TFLOPS). Ours: W4A8 as two iu4 passes,
  33-35 TOPS-equivalent on every shape. Same peak rate (bf16 WMMA = iu8 = half
  of iu4), they reach ~75% of it, we reach ~62%.
- **One pass per prompt.** halogen runs the whole prompt layer-major in one pass
  (max_tok 32768): 2,110 kernels for 14.4K tokens, against our 512-token chunks.
  The big pass is what amortizes the per-pass dequant.
- **No overlay.** Its checkpoint log says "overlay: none needed"; the rotation
  removes the outliers our oq4.25++ corrects in a separate pass.
- **Attention**: bf16 KV, `k_attn_fa2` once per layer per prompt. Our KVarN
  attention re-unpacks 4-bit K / Q8 V per query tile; the gap grows with depth.
- **DeltaNet**: `k_dn_fused16`, chunked on f16 WMMA, 5x faster per token than
  our serial `gated_delta_net_f32`. Our existing chunkwise kernel
  (`HIPFIRE_GDN_CHUNK=1`, scalar, C=16) is SLOWER on prefill: 427.8 -> 383.5
  tok/s at 3.6K, 385.6 -> 347.2 at 14.4K.
- Serving overhead is small: the server (DFlash2 drafter loaded) prefills the
  same prompts in 8.89 / 38.35 s against the bare daemon's 8.43 / 37.29 s.

### bf16 GEMM: hipfire kernels vs hipBLASLt at the 27B's prefill shapes (2026-12-02)

gfx1151, median TFLOP/s. Ours: `examples/bench_prefill_bf16_gemm` (f32
activation staged to bf16, timing includes staging). hipBLASLt:
`hipblaslt-bench` from ROCm 7.14, TN, bf16 in/out, f32 compute.

| shape (M x K) | N | best of ours | hipBLASLt |
|---|---|---|---|
| gate+up 34816 x 5120 | 512 / 2048 / 8192 | 10.0 / 10.8 / 9.2 | 39.2 / 40.1 / 40.6 |
| down 5120 x 17408 | 512 / 2048 / 8192 | 10.3 / 9.0 / 8.8 | 29.2 / 29.6 / 26.3 |
| DeltaNet qkvz 16384 x 5120 | 512 / 2048 / 8192 | 8.0 / 8.9 / 9.3 | 37.4 / 38.0 / 39.5 |
| attn q+gate 12288 x 5120 | 512 / 2048 / 8192 | 7.7 / 8.9 / 9.4 | 37.6 / 39.9 / 39.9 |
| out proj 5120 x 6144 | 512 / 2048 / 8192 | 7.7 / 8.8 / 8.7 | 25.4 / 35.0 / 34.4 |

"Best of ours" is `gemm_bf16_x_bf16_wmma` (gfx1151 N-heavy) in every row;
`tiled_wmma_lds` sits at 7.1-7.6, `tiled_wmma` 4x4 and `_pf` at 1-7.

- Our bf16 GEMMs are ~4x behind hipBLASLt; not a usable base for this.
- hipBLASLt bf16 is only ~15% faster per FLOP than our existing W4A8
  `gemm_oq_compact_iu4x2` (33-35 TOPS-equivalent). The prize of a
  dequant-to-bf16 path is mostly dropping the overlay pass and activation
  quantize, not the GEMM itself.
- hipBLASLt already reaches ~39 TFLOPS at N=512, so large chunks are only
  needed to amortize the weight dequant (~0.25 s per full-model pass), which
  argues for layer-major (dequant a layer once, run every chunk through it)
  rather than bigger chunks.
- K=17408 (down) is hipBLASLt's weak shape (26-30); halogen routes it to its
  own 4-bit kernel.

### hipBLASLt prefill route for compact Opus weights: break-even (2026-12-02)

Branch `perf/prefill-hipblaslt`, off by default (`HIPFIRE_PREFILL_HIPBLASLT=1`).
Wide compact projections expand the weight to bf16 with the overlay folded in
(`oq_compact_dequant_bf16`), convert the activation to bf16, run one hipBLASLt
bf16 GEMM (bf16 out), and widen to f32. It replaces the iu4x2 GEMM, the int8
activation quantize, and the overlay-correct pass. `hip_bridge::HipblasLt` is a
dlopen wrapper with per-shape plans and an optional candidate tuner.

Quiet box, daemon, Qwen3.8-27B oq4.25++, kvarn4, prefill seconds:

| | 3.6K | 14.4K | 4.5K real text |
|---|---|---|---|
| master, chunk 512 (W4A8) | 8.52 | 37.03 | 10.53 |
| route, chunk 4096 | 8.65 | 36.17 | 11.10 |
| route, chunk 8192 | 11.75 | 45.35 | 15.60 |
| master, chunk 4096 (W4A8) | 10.38 | 49.52 | 15.29 |
| route, chunk 512 (earlier, unoptimized expand) | 12.25 | 65.1 | -- |

The first 64 greedy tokens of the real-text request are identical on all rows.

Why it does not win (rocprofv3, route, 14.4K at chunk 4096):
- **The GEMM is no faster on real data.** 21.06 s for the hipBLASLt GEMMs
  against 21.15 s for iu4x2: ~33-34 TFLOP/s either way. hipBLASLt's 41-45 on
  this box is an all-zero-input number (lower power, higher clock); on random
  data it is 36-39 for the wide shapes and 26-30 for down (K=17408), and its 16
  heuristic candidates are within 1-4% of the default. halogen's trace shows its
  own (ROCm 7.14 container) hipBLASLt at ~41 on real activations, kernel
  `MT128x96x64`; ours picks `MT96x128x64`.
- **f32 output is untuned on gfx1151** (5.7 TFLOP/s, every shape), so the GEMM
  writes bf16 and a widening pass follows: 1.7 s at 14.4K.
- The weight expand is a fixed ~0.25-0.5 s per chunk pass, so chunks must be
  wide, and wider chunks slow the rest of the layer (attention, DeltaNet);
  master's own W4A8 path loses 34% at chunk 4096.
- Net: overlay 4.4 s + quantize ~0.7 s saved, expand 2.2 s + conversions
  ~3.2 s added.

#### bf16 SwiGLU chain: the route now wins (2026-12-02)

f32 between the route's GEMMs carried no information: the GEMM output is
already bf16-rounded. The dense-FFN chain now stays bf16: gate and up GEMMs
write bf16, `silu_mul_rotate_bf16` (same math and order as the f32 SwiGLU +
FWHT + bf16 convert, so bit-identical) feeds the down GEMM, and only the
residual add widens to f32. That drops the gate/up widening, the f32 SwiGLU
pass, the down-input convert and the oq8 activation quantize the gate/up arm
still ran. `HIPFIRE_PREFILL_HIPBLASLT_SWIGLU=0` restores the old chain.

Same box and requests, prefill seconds:

| | 3.6K | 14.4K | 4.5K real text |
|---|---|---|---|
| master, chunk 512 (W4A8) | 8.52 | 37.03 | 10.53 |
| route, chunk 4096, f32 SwiGLU | 8.80 | 36.36 | 11.17 |
| route, chunk 4096, bf16 SwiGLU | 8.16 | 34.07 | 10.79 |
| route, chunk 3072, bf16 SwiGLU | 8.34 | 34.28 | 10.36 |
| **route, chunk 2048, bf16 SwiGLU** | **7.86** | **33.65** | **10.13** |
| route, chunk 1536, bf16 SwiGLU | 8.19 | 34.69 | 10.22 |
| route, chunk 1024, bf16 SwiGLU | 8.19 | 34.94 | 10.30 |

All generated tokens are identical between the f32 and bf16 SwiGLU runs.

The 14.4K profile (chunk 4096) corrects the GEMM rate above: per launch, the
gate/up and down GEMMs run at 40-41 TFLOP/s on real data (18.1 ms for
2x17408x4096x5120), the same as halogen's. GEMMs total 19.9 s against
halogen's 17.95 s. What is left is attention + KV quantize (5.6 s vs 2.05),
the serial DeltaNet (2.97 s vs 0.43), and ~1.6 s of conversions, of which the
residual widening (0.34 s) and the SwiGLU itself (0.42 s) stay.

#### Route on by default (2026-12-02)

The route is now default-on (`HIPFIRE_PREFILL_HIPBLASLT=0` turns it off). A
qwen35 load whose dense FFN is compact Opus, on a GPU where hipBLASLt loads and
has a bf16 plan, sets `hipfire_rdna::wide_prefill_route()`, and
`default_prefill_max_batch` then chunks at 2048 instead of 512. Every other
model keeps 512; `HIPFIRE_PREFILL_MAX_BATCH` still overrides.

Evidence, gfx1151:

| | 3.6K | 14.4K | 4.5K real text |
|---|---|---|---|
| Qwen3.8-27B, master | 8.52 | 37.03 | 10.53 |
| Qwen3.8-27B, defaults | 8.10 | 34.37 | 10.22 |
| Qwen3.5-9B, master | 3.13 | 13.21 | 3.95 |
| Qwen3.5-9B, defaults | 2.67 | 10.90 | 3.45 |

- Quality, Qwen3.5-9B oq4.25++ against its bf16 KLD reference (32 x 2048
  wikitext, prefill scoring at chunk 2048, f32 KV): mean KLD 0.0372 / PPL
  7.4748 / top-1 91.32% with the route, 0.0375 / 7.4754 / 91.34% without.
  The per-token `perplexity` example cannot see the route; only the daemon
  `kld_eval` path (batched prefill) can.
- 27B with the DFlash2 drafter: prefill 6-8% faster, tau 2.59 / 2.29 vs
  2.45 / 2.24 without the route, decode unchanged, output coherent.
- The tiny gates cannot reach the route (it needs >= 1024-row chunks).

What would still close halogen's gap is not the GEMM library: it is the
overlay (which halogen's Hadamard-rotated `ht4` checkpoint does not have),
KVarN attention re-unpacking K/V per query block, and the serial DeltaNet.

### Chunked WMMA DeltaNet (2026-12-02)

`kernels/src/gated_delta_net_chunk_wmma.hip`, `Gpu::gated_delta_net_f32_chunk_wmma`.
The serial `gated_delta_net_f32` was 2.34 s of the 14.4K prefill (chunk 2048);
halogen's `k_dn_fused16` is 0.30 s. Its disassembly showed what it does: one
256-thread workgroup per value head for the whole prompt, a 16-token chunk
loop, 37 `v_wmma_f32_16x16x16_f16` per chunk, conv taps and the gated norm
fused.

Ours, after two wrong turns:

- **v1** (C=32, state round-tripped through LDS each chunk, value dim split
  over 4 workgroups, 5 barriers per chunk): correct, but 6 ms per 2048 tokens,
  no faster than serial. Register spills (fixed by hiding the lane id from LICM
  with an empty `asm volatile`) were not the cause: the loop is latency-bound,
  so the extra workgroups just queued (LDS allowed 2 per WGP, ~5 rounds).
- **v2** (kept): each wave owns 16 value rows and keeps its slice of S^T in
  WMMA accumulators for the whole call. An accumulator tile becomes the next
  product's B operand in registers (one `permlanex16` swap of row halves), so
  X = K S^T, Y = Q S^T, U = T B, O = e^L Y + P U and the state update are all
  wave-local: no LDS for S, no barrier. The S-independent per-head work
  (q/k staging with the L2 norm folded in, KK^T, QK^T, the 16x16 triangular
  solve) runs one chunk ahead in double-buffered LDS; two barriers per chunk.
  The gated RMSNorm is fused into the output (one LDS reduction across the 8
  waves of the head).

Microbench (27B shapes, 48/16 heads, 2048 tokens): serial 6.4 ms, v2 0.90 ms;
output rel-L2 4.6e-4, state 3.6e-4 against the serial kernel
(`examples/parity_gdn_chunk_wmma`, now in the serving-shape gate).

27B prefill, defaults (route on, chunk 2048), seconds:

| | 3.6K | 14.4K | 4.5K real |
|---|---|---|---|
| serial DeltaNet | 7.94 | 33.66 | 10.01 |
| chunked WMMA | 7.40 | 31.76 | 9.45 |
| + fused gated norm | 7.32 | 31.24 | 9.29 |

Profile at 14.4K: recurrence 2.34 s -> 0.32 s, the q/k L2-norm pass (0.23 s)
and `gated_norm_f32` (0.24 s) gone. Greedy tokens identical on all three
prompts. 9B KLD (32 x 2048): 0.0373 / PPL 7.4738 / top-1 91.38%, against
0.0372 / 7.4748 / 91.32% with the serial kernel. 27B + DFlash2: prefill
10.45 -> 9.80 s and 8.19 -> 7.69 s, decode unchanged, coherent.

The route takes FP32-state linear batches of >= 64 tokens with no tree verify,
no DFlash GDN tape and no checkpoint tape, so spec-decode verify stays on the
serial kernel decode matches bit for bit. RDNA3 only (gfx11 WMMA layout);
`HIPFIRE_GDN_WMMA=0` restores the serial kernel. C=32 does not fit
double-buffered (70 KB LDS).

### KVarN prefill attention: one launch per chunk (2026-12-02)

`kvarn_attend` attended each 128-row block between writing it to the f32
window and quantizing it, so a row sees earlier blocks as 4-bit records and its
own block in f32. Correct, but at 14.4K tokens that was 1,792 attention
launches of 48 workgroups (24 heads x 2 query groups) and 1,792 quantize
launches of 4 workgroups (one per KV head, ~0.5 ms each).

Whole-chunk mode (`kvarn_attend_whole_chunk`, the kernel's `chunk_k` argument):
quantize every block the chunk completes first, in one launch; then one
attention launch over all rows, with workgroups owning 64-POSITION-aligned
row groups so each sits in one 128-token block. A row reads blocks before its
own from the records, its own block's pre-chunk tokens from the window and the
rest from the chunk's f32 K: the same K the segment loop gave it, and rows are
independent in the kernel, so the output is unchanged. The window is refilled
last, exactly as the segment loop leaves it.

- `kvarn_write_batch_parity --head-dim 256` (n=500, batches 77/128/200/300,
  chunks starting mid-block): records and window byte-identical to row-at-a-
  time writes.
- 27B, 14.4K profile: attention 4.72 -> 3.15 s, quantize 0.88 -> 0.36 s.
  Prefill 3.6K/14.4K/4.5K: 7.32/31.24/9.29 -> 7.00/29.12/8.89 s, greedy
  tokens identical. With DFlash2: 9.80 -> 9.37 s and 7.69 -> 7.40 s.
- `HIPFIRE_KVARN_WHOLE_CHUNK=0` restores the segment loop. Tree verify and
  sub-32-row batches keep their paths.

Not done: precomputing the Sinkhorn exponentials in `kvarn_quantize_tile` was
bit-identical and no faster (3.0 ms per 64 tiles either way); the thread-per-
row pass reading global memory at a 512-byte stride is what costs, and fixing
that changes the summation order and the stored bytes.

## Flash-Next quality against the BF16 teacher, both engines (2026-12-03)

halogen publishes no absolute KLD or PPL, only relative claims (o_proj at 8 bits
"a statistical tie with full BF16 rows"; the shipped W4A4 default "-0.45 pt
top-1 aggregate"). Reference: the published Flash-Next BF16-teacher wt2
24 x 2048 (top-256 per position, teacher PPL 3.6755).

hipfire `--oq4` (kvarn8, `kld_eval score`, all 24,552 positions): mean KLD
0.0881, PPL 3.769, top-1 89.7%. code24 24 x 512: KLD 0.0795, PPL 4.667,
top-1 92.4%.

Head-to-head: halogen's API returns at most the top 20 next-token logprobs, for
`max_tokens: 1` only, from a text prompt. So both engines are scored the same
way on every 8th scored row (3,072 positions): the prefix is decoded to text
(wt2 round-trips token for token; code24 does not, so it is excluded), halogen
0.21.0 (`qwen38-flash-next-v2.hgn`, defaults) answers through
`/v1/completions`, and hipfire's top-256 from `kld_eval build_ref` on the same
tokens is cut to its top 20. Metric: KL over {the engine's top 20} + {rest},
a lower bound on the true KLD (on hipfire it recovers 0.078 of the exact 0.088).
Paired over 3,070 positions (2 where halogen's token count differed dropped),
95% CIs from resampling whole chunks:

| | halogen 0.21.0 | hipfire `--oq4` | hipfire - halogen |
|---|---|---|---|
| coarse KLD (top-20 + rest), mean | 0.0708 | 0.0781 | +0.0073 [-0.0026, +0.0183] |
| coarse KLD, median | 0.0184 | 0.0164 | |
| top-1 agreement with the teacher | 89.10% | 90.30% | +1.14 pt [+0.13, +2.08] |

KLD is a tie within noise; hipfire agrees with the teacher's argmax slightly
more often. halogen's tail is a little lighter, hipfire's median a little lower.

## Head-to-head rerun with the deployed oq4.5 build (2026-12-08)

Same method as the 2026-12-03 section (every 8th scored wt2 row, the engine's
top 20 + rest against the BF16 teacher, paired, CIs from resampling whole
chunks). halogen 0.21.0 reproduces its earlier number exactly.

| | coarse KLD | top-1 | minus halogen (KLD) | minus halogen (top-1) |
|---|---|---|---|---|
| halogen 0.21.0 | 0.0708 | 89.15% | | |
| hipfire oq4.5, shared expert folded (deployed) | 0.0806 | 89.54% | +0.0098 [+0.0013, +0.0182] | +0.39 pt [-0.68, +1.43] |
| same + all 48 output projections 4-bit trellis | 0.0949 | 88.47% | +0.0241 [+0.0164, +0.0319] | -0.68 pt [-1.66, +0.26] |

The deployed build is behind halogen on mean KLD by a margin that just clears
noise, and tied on top-1. Moving the output projections to halogen's 4-bit
allocation (exact wt2 KLD 0.0879 -> 0.1058) puts hipfire clearly behind, so it
is rejected: halogen's 4-bit trunk costs it far less than ours costs us.
`top20h.py` (halogen / hfkref / report modes) and a paired bootstrap were
rebuilt for this; the teacher text round-trips token for token.

Hyper-connection `input_mix_weight_down` (96 tensors, 320 x 10240, read on
every sublayer) at OQ8 instead of OQ4, everything else as deployed: exact wt2
KLD 0.0879 -> 0.0832, p99 0.2130 -> 0.1950, top-1 89.45% -> 89.80%, for
+155 MB read per token (+3.4%). halogen keeps these at 6.5-6.8 bits. Most of
what an all-BF16 dense trunk buys (0.0871 -> 0.0806 on the older oq4 build) is
this one tensor class; the 8-bit GDN / attention linears are nearly free. Not
deployed: it buys quality at 0.030 KLD per GB, and the cheapest bytes to give
back (early `out_proj` at 4-bit trellis, 0.022 KLD per GB) barely cover it.

    hipfire-quantize --input <oq4.5> --tensor-source <source .hfa> --format oq8 \
      --copy-untargeted --tensor-format '*hyper_connection.input_mix_weight_down.weight=oq8'

### The PLE projections were the Flash-Next quality gap (2026-12-08)

A component ablation on Qwen4-35B-A3B (see the Qwen4 decode note) showed that
a few small tensors read on every token were carrying a large share of the
error at 4 bits. The same check here, one class re-encoded from source and the
rest as deployed, exact wt2 KLD:

| change against deployed | wt2 KLD | p99 | top-1 |
|---|---|---|---|
| none | 0.0879 | 0.2130 | 89.45% |
| `ple.key_proj` + `ple.value_proj` OQ8 (2 tensors, +16 MB) | 0.0683 | 0.1346 | 90.54% |
| shared expert `gate_proj` + `up_proj` OQ8 | 0.0875 | 0.2216 | 89.52% |
| hyper-connection `input_mix_weight_down` OQ8 (above) | 0.0832 | 0.1950 | 89.80% |

The two PLE projections sit at the model's input (one GEMV each a token), so
their rounding error rides through all 48 layers; at OQ4-G256 they cost 0.020
of the 0.088. `input_mix_weight_up` was already 8-bit here only because its
K = 320 is not a multiple of 256 and fell back to `q8f16`; on Qwen4 (K = 256)
it was 4-bit and cost 0.027.

Paired against halogen on the same 3070 positions (top-20, BF16 teacher):

| | coarse KLD | top-1 |
|---|---|---|
| halogen ht4 | 0.0708 | 89.15% |
| hipfire, PLE projections at OQ8 | 0.0641 | 90.03% |
| difference | -0.0066 [-0.0139, +0.0007] | +0.88 pt [-0.42, +2.18] |

Deployed 2026-12-08. Decode is not slower (the projections are 16 MB of a
multi-GB token), and the MTP chain accepts more: served code / proof / prose
71.3 / 71.3 / 52.4 -> 79.3 / 78.5 / 53.3 tok/s decode (73 / 73 / 51 by wall
clock against halogen's 97 / 96 / 62).

    hipfire-quantize --input <oq4.5> --tensor-source <source .hfa> --format oq4 \
      --copy-untargeted \
      --tensor-format '*ple.key_proj*=oq8' --tensor-format '*ple.value_proj*=oq8'

Follow-up: the `oq4` recipe should put these (and `input_mix_weight_up`) in
the protected 8-bit set by default; today it takes the overrides above.
