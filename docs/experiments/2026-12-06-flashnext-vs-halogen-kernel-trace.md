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

Ranked follow-ups for the served path: fold router + top-k + shared expert
into fewer launches; a reduced draft vocabulary for the head's coarse pass;
fused hyper-connection read (needs a grid-wide barrier); then the 4-bit
out_proj/o_proj, which is a quantizer-quality problem, not a kernel one.
