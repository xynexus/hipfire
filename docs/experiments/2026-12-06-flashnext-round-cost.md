# Flash-Next: where an MTP round's time goes (and what moved it)

2026-12-06, gfx1151 (Strix Halo, 128 GB UMA). Qwen3.8-Flash-Next-180B oq4.5
(trellis 4-bit qkv/z/q_proj, compact G128 experts), native MTP head, confidence
gated chain (tau 0.85, cap 7). Served numbers are warm passes of the three
fixed comparison prompts (code / proof / prose, 256 tokens), wall clock.

## Starting point

halogen and hipfire accept the same number of tokens per round on these
prompts (code ~4.1-4.25, proof ~3.8-4.0, prose ~2.0-2.2), so the gap is the
cost of a round, not the drafter. halogen's prose round (one draft, a 2-row
verify) takes 32 ms; our serial plain-decode step alone is 34 ms.

## Measuring a served round by width

`HIPFIRE_QWEN4EXP_MTP_LOG` lines now carry `t` (microseconds since the first
logged verify), so consecutive lines give the served wall time of a round,
bucketed by how many drafts it verified:

| drafts | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| before (ms) | 47.9 | 59.2 | 70.7 | 79.4 | 90.6 | 98.5 | 108.6 |
| after 2-bit coarse (ms) | 45.9 | 55.9 | 66.3 | 73.6 | 83.5 | 92.9 | 100.5 |

Each extra draft costs ~10.5 ms: ~6.5 ms of verify row and ~4 ms of draft step.
The fixed-row bench (`spec_decode_mtp` `SCRIPT_K`) skips the head entirely, so
it measures only the verify side. Served plain decode is 35.0 ms/token against
34.3 ms in the example binary, so the serving stack adds ~0.7 ms, not the gap.

Measurement trap: `SCRIPT_K`'s tokens/verify is chaotic. The script is the
plain greedy continuation; once any verify-path near-tie flips (a 1e-7 change
moves the flip), every later draft is for the wrong history and acceptance
collapses. Read its ms/verify and serial ms/token only.

## The draft step (~4.4 ms served)

rocprofv3 of a 1-draft round, between the previous verify's lm_head and the
draft's argmax: 4.43 ms span, 3.46 ms busy, 186 launches.

- Coarse lm_head tier (Q4, 248320 x 2560, 318 MB): 1.44 ms.
- Head projections still in BF16 (q_proj 63 MB, o_proj 31 MB, k/v): 0.76 ms.
- Head oq8 GEMVs, norms, cache fill: the rest.

What moved it (served code / proof / prose tok/s):

| change | code | proof | prose |
|---|---|---|---|
| baseline (after the verify-rows Q8_0 GEMV) | 52.0 | 51.9 | 38.7 |
| head q/o/k/v_proj BF16 -> oq8 (requant of the head only) | 53.3 | 52.6 | 39.3 |
| coarse tier 2-bit (default now) | 55.3 | 54.5 | 40.4 |

Acceptance was unchanged in both (3.00 vs 3.01 tokens/verify): the head only
proposes, and the coarse tier only has to keep the argmax inside the top-64
the exact Q8 pass rescores. An earlier served A/B had called the 2-bit tier
flat; repeated, interleaved runs reproduce the gain exactly.

## Negative results

- **Device-only top-K** (threshold scanned on the GPU, preallocated buffers,
  no histogram download or sync inside the draft step): no gain. The mid-step
  sync was not where the draft time went.
- **Expert-deduplicated verify slots** (group the n*k slots by expert, one
  leader block streams each expert once and applies it to up to 4 members'
  inputs staged in LDS; bit-identical): slower at every width, +1.5 / +2.4 /
  +3.3 ms at 3 / 5 / 8 rows. L2 already absorbs most duplicate expert reads,
  and concentrating the members on one block serializes their unpack and FMA
  while the grid loses blocks. Fourth variant of this idea to lose; only retry
  with weights unpacked once into registers and the grid kept wide.
- **Fused small-n hyper-connection read** (norm + inject + FWHT in one kernel,
  one 256-thread block per row): +4 ms per serial token. A 10240-wide row and
  40 FWHT groups on one CU is latency-bound.
- **Chains longer than 7 drafts**: an 8-row verify is 83 ms, a 9-row one
  196 ms, because the rows-kernel family stops at 8 rows and 9+ falls back to
  the prefill GEMMs. Code prompts hit the cap in ~27% of rounds, but deeper
  chains need 9-11 row variants of every rows kernel first.
- **Frequency-ranked draft vocabulary**: held-out coverage on a multilingual
  calibration corpus is 0.968 at 49K tokens and 0.977 at 65K, so a hard vocab
  cut would lose ~2-3% of drafts for ~1 ms per draft step. The 2-bit coarse
  tier gets most of that time back with full coverage.

## Where the rest is

A 2-row verify (rocprofv3, under the profiler) is 47 ms span, 40 ms busy;
the remaining gaps are the ~2.3 us command-processor gap between ~2700
launches, not host stalls. At 2 rows every dense rows kernel costs 1.02-1.18x
its single-row GEMV; the routed experts scale with the distinct experts the
rows touch (1.72x at 2 rows, 3.6x at 5). The serial step itself is the larger
share of every round: ~4.5 GB of weights per token against halogen's ~3.7 GB,
the difference being mostly the 8-bit trunk projections and the 8-bit lm_head
that halogen runs at 4-bit trellis.
