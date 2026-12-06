# Flash-Next: hipfire vs halogen, kernel trace side by side (2026-12-06)

State box: gfx1151 (Strix Halo, 128 GB UMA), HIP 7.16. hipfire serves
`Qwen3.8-Flash-Next-180B--oq4.5.hfq` (kvarn8 KV, MTP sidecar on, up to 7
drafts, two-stage lm_head q2:4096). halogen 0.21.0 serves its v2 checkpoint
with the r2-ht4 drafter head. Same prompts, greedy, thinking off, 128 tokens.

## Method

halogen's image ships ROCm's `rocprofv3`. Its entrypoint launches the engine
as `${_hg_flash_serve:-$ENGINE_BIN}`, so pointing `_hg_flash_serve` at a
wrapper that runs `rocprofv3 --kernel-trace -d /out/... -- /usr/local/bin/flash_serve "$@"`
traces the engine with no other change (the wrapper passes the entrypoint's
`--resident-gib` probe straight through; `HALOGEN_ENGINE_WATCHDOG_S=0` keeps
the watchdog off the slower traced engine). `HALOGEN_MTP=0` turns its draft
head (and prompt lookup) off for a plain-decode trace. hipfire's side uses the
`profile-daemon` recipe. Both traces are reduced the same way: kernels of the
last request, grouped by name, per token or per draft round.

Measurement traps on hipfire's side:

- The expert tables (`build_all_moe_tables`) are built by the idle-time expert
  warm-up. A stdin daemon fed requests back to back never idles, so its verify
  MoE falls back to one pass per row: 42 instead of 50 tok/s on the prose
  prompt. Sleep ~5 min after `load` before tracing.
- `spec_decode_mtp`'s plain run happens before the MTP head is attached, so it
  reads the full Q8_0 lm_head (3.05 ms/token); served steps use the two-stage
  head.

## Plain decode (no drafting), per token

| | hipfire | halogen |
|---|---|---|
| launches | 1482 | 533 |
| GPU busy | 28.0 ms (3.05 of it the full Q8_0 lm_head) | 23.7 ms |
| gaps | 3.9 ms | 2.2 ms |

Routed experts (6.85 vs 6.94 ms), shared expert, GatedDeltaNet and the
hyper-connection mixes cost about the same on both. halogen's trunk
projections are 4-bit trellis where hipfire keeps out_proj/o_proj (and others)
at 8 bits: 9.24 vs 7.51 ms. Its router rides another kernel.

A GatedDeltaNet layer is ~10 launches in halogen: fused hyper-connection read
(`k_hc6_fused`), every input projection in one grouped launch (`k_ht_lin_grp`),
conv, recurrence, out_proj, fused hyper-connection read + router
(`k_hc6_fused3o`), router-ride shared gate_up (`k_ht_lin_grp_rt2`), routed
gate_up, routed down, combine/scatter. hipfire's was ~29.

## Served speculative decode, per draft round (prose prompt)

| | hipfire | halogen |
|---|---|---|
| rounds / drafted / accepted | 57-58 / 91-96 / 69-70 | 58 / 99 / 69 |
| tokens per round | 2.19-2.23 | 2.19 |
| ms per round (untraced) | 44.8 | 34.2 |
| launches per round | ~1650 (decode share) | 699 |
| gaps < 5 us | ~1800 x 2.2 us | 689 x 2.0 us |

Draft acceptance is identical. The whole served gap is time per round.
Where the ~10.6 ms goes:

- **Launch count, ~2.2 ms**: per-launch cost is the same on both (~2.2 us), the
  count is not.
- **Router + shared expert, ~3 ms**: hipfire runs router GEMV, top-k, shared
  gate_up, SwiGLU and shared down as separate launches per layer; halogen folds
  the shared expert into its routed launch and the router into the
  hyper-connection kernel.
- **Draft-head lm_head, ~1 ms**: hipfire's coarse pass reads the whole
  vocabulary (2.1 x 710 us per round); halogen's draft head reads a reduced
  draft vocabulary (`draft-vocab.lists`, ~126 us).
- **Routed experts, ~1.5 ms**: 13.7 vs 12.3 ms.
- Trunk projections, hyper-connection mixes and GatedDeltaNet are within
  ~0.4 ms of each other.

Per request (not per round), hipfire also spends ~50 ms in a run of large
memsets separated by multi-ms host gaps before the first decode step.

## What changed from this

- 0441d5f65: qkv and z in one GEMV (plain decode 30.35 -> 30.0 ms/token).
- Earlier in the day (2a9c7ecb9) a and b were fused the same way.
- A SwiGLU folded into the shared expert's Q8_0 down GEMV measured flat.
- Verify-rows shared expert on a non-blocking side stream, overlapping the
  routed launches (joined before the combine; same kernels, tokens identical):
  `spec_decode_mtp` scripted k=1/3 36.5-38.0/46.8-50.9 -> 35.1/45.3 ms per
  verify, MTP_K=7 48.8-51.1 -> 52.7 tok/s. `HIPFIRE_QWEN4EXP_SHARED_PAR=0`
  keeps it in line.

- Verify rows run GatedDeltaNet's qkv|z (Qtip4G256) and a|b (Oq8G256) as
  one launch each over the row-concatenated weights the decode path already
  used; the rows kernels take a second output for the rows past the split.
  72 fewer launches per verify; scripted k=1 / k=3 35.25 / 45.6 -> 34.55 /
  44.8 ms, MTP_K=7 52.55 -> 53.3 tok/s, tokens identical. Served FN
  68.4/68.3/45.7 -> 69.4/69.0/46.4.

Where a served round now goes (MTP_K=7 example, 35 rounds traced): 46.7 ms,
drafting 6.9 ms (2.31 draft steps of ~3 ms; the draft coarse lm_head is
0.71 ms of each, at ~223 GB/s), verify 39.8 ms. Idle gaps over 20 us are
~1 ms per round served, mostly host syncs around the per-step pick download
and embedding upload, and the two-stage head's histogram readback.

Acceptance per prompt, served, 256 tokens (ours) against halogen's trace
(128 tokens):

| prompt | ours tok/round | drafted/round | accepted | halogen tok/round | drafted/round | accepted |
|---|---|---|---|---|---|---|
| code | 3.35 | 2.65 | 88% | 4.06 | 3.84 | 80% |
| proof | 4.11 | 3.49 | 89% | | | |
| prose | 2.13 | 1.70 | 66% | 2.21 | 1.71 | 70% |

On code halogen's head drafts deeper and still lands 80%: 21% more tokens a
round. Our chain stops at tau 0.85, which earlier served sweeps (0.5-0.85, and
8 held-out prompts) kept as best, so the gap there is the head's confidence,
not the gate.

Negative: `Gpu::zeros` with an async memset (the blocking hipMemset drains
the queue on each call). Flat in the example and served, and unsafe: callers
that fill a zeroed buffer from another stream or the host can have the memset
land after their data. Reverted.

Negative: smaller MTP heads. halogen's drafter is a 4-bit head; ours is oq8.
With the same MTP_K=7 chain (oq8 head: 2.29 tokens per verify, 52.7 tok/s):

| head | tokens / verify | tok/s |
|---|---|---|
| oq8 (shipping) | 2.29 | 52.7 |
| oq4 throughout | 2.06 | 48.7 |
| experts oq4, rest oq8 | 1.54 | 39.4-40.3 |
| attention/trunk oq4, experts oq8 | 1.80 | 45.5-46.3 |

Acceptance is the head's whole value; the ~2.4 ms per round a 4-bit head saves
does not pay for it. A reduced draft vocabulary (halogen's
`draft-vocab.lists`) covered 88% of greedy targets at 32K ids, 93.4% with
the prompt's own ids added: too low to keep acceptance either.

Time to first token on the ~30-token scoreboard prompts was 256-280 ms
against halogen's 116-147. A daemon trace of a warm 71-token prefill put
95 ms of its 430 in `gemm_q8_0_batched_rows`: the shared expert's Q8_0
gate/up/down below 256 rows ran the scalar one-wave-per-output-row kernel,
which is compute-bound. fb064d555 sends every width above 8 rows to the
16x64 WMMA tile already used from 256 rows up (it bounds-checks a partial
tile): 71-token TTFT 428 -> 332 ms, served scoreboard 220-230 ms, 2.7K
prefill unchanged at 813 tok/s. What is left is mostly the routed experts'
gate_up/down tiles (2.7 + 1.2 ms a layer at 71 tokens), which read most of
each layer's experts and run near the bandwidth ceiling.

A draft step (served trace, 2.05 ms, 100 launches) spends 0.71 ms in the
coarse 2-bit lm_head pass. The draft only needs its argmax inside the
shortlist the Q8_0 pass rescores, so it now has its own 1-bit (sign) tier,
half the bytes. Offline on 3000 Flash-Next reply rows the exact argmax stays
in a 64-row 1-bit shortlist 99.9% of the time (100% at 128, and on every row
with top probability >= 0.5; the 2-bit tier: 100%). `spec_decode_mtp`
MTP_K=7: 45.31/45.37 -> 45.80/45.90 tok/s; a 128-row shortlist adds nothing.
The trunk's verify keeps the 2-bit tier, since it has to be exact.
`HIPFIRE_QWEN4EXP_MTP_DRAFT_BITS=2` restores the shared tier.

Per extra verify row (scripted 2- vs 4-row verifies, kernel time): routed
experts +2.7 ms, the 8-bit trunk rows +0.4, hyper-connection mixes +0.2,
GatedDeltaNet +0.15, the rest small; ~4.3 ms a row, about what halogen's
round times imply for theirs. A draft step adds ~2 ms more per draft.

The hyper-connection read's two small kernels looked slow in the verify
trace: the 320 x 10240 mix-down (`gemv_oq4_rows_w4s`) ran 20 blocks at
~104 GB/s, held to 2 waves a row group by an even-split rule, and
`hc_mixup_inj_bm` ran 40 blocks, one thread a mix row. Letting the mix-down
split 8 ways (uneven: some waves take one more chunk step) gives plain decode
33.28 -> 33.6-33.8 tok/s, kept. A 2-way K split of the mixup (80 blocks)
measured nothing. Neither moved MTP_K=7 (45.2-45.7 tok/s across all four
combinations, within one build).

Ranked follow-ups for the served path: fold router + top-k + shared expert
into fewer launches; a reduced draft vocabulary for the head's coarse pass;
fused hyper-connection read (needs a grid-wide barrier); then the 4-bit
out_proj/o_proj, which is a quantizer-quality problem, not a kernel one.
