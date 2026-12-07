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

## Two-stage trunk lm_head for verify rows

The verify scores every row through the 675 MB Q8_0 `lm_head` (3.2-4.7 ms at
2-8 rows). The draft head already keeps a 2-bit tier of the same head, so the
verify can do the same: score all rows against the tier in one pass, take each
row's shortlist, and rescore those rows exactly from the Q8_0 blocks
(`lmhead_twostage_serve_q8_rows`). The rescore uses `gemv_q8_0`'s
arithmetic, so a row whose argmax is in its shortlist gets the full head's
logit bit-for-bit.

The 2-bit scorer reads x from LDS for up to 4 rows per pass
(`gemv_q2l_f32_rows5_<n>`). Its first version spilled 400-980 bytes per lane
(the compiler hoisted every x slice's LDS reads out of the unrolled slice loop)
and ran 2-8 rows at 1.4-16 ms. With the slice loop rolled it takes 0.78 / 1.07 /
2.1 ms at 2 / 4 / 8 rows, against 3.25 / 3.87 / 4.67 ms for the Q8_0 head.

Recall was the hard part. With the original tier (codes {-2,-1,0,1}, a fixed
1.5 sigma step), greedy output diverged from the full head on a raw-text
prompt even at a 4096-row shortlist. The cause is the final hidden state: one
dim sits at 35x the row RMS and others at 13x, and the true argmax (a frequent
token) scored far below its real logit. Two changes fixed it:

- a symmetric 4-level Lloyd grid (levels +-0.5, +-1.5 steps, step ~= sigma) in
  place of the asymmetric one, which zeroed most components and clipped
  positives at +1;
- rows stored in the signed FWHT-128 basis of `rotate_x_mq_128`, with x rotated
  before scoring.

Over 2,236 verify rows on four prompts (code, proof, prose, raw text), the
true argmax then ranks at most 6th in the coarse order everywhere but one
position (rank 330). That position is the frequent token at the start of the
raw-text reply, which ranked below 4096 on the old tier. Flash-Next uses a
4096-row shortlist (`lmhead_twostage = "q2:4096"` per model), about 0.05 ms of
rescore per row. Greedy output was token-identical to the full head on all
four prompts (512 tokens each at K >= 1024).

Zaya keeps its own 2-bit tier (with a low-rank correction) on the original
codes, so the grid is a property of the kernel entry point (`gemv_q2sym_*` vs
`gemv_q2l_*`), not a global change.

Measured: verify -1.9 / -2.4 / -2.1 ms at 2 / 4 / 7 rows; `spec_decode_mtp`
40.1 -> 42.0 tok/s, acceptance unchanged.

Served, the per-model override on vs off, interleaved
(off / on / off / on, warm passes; code / proof / prose tok/s): 55.2 / 54.4 /
40.3 -> 56.3 / 55.5 / 41.8. The verify count is identical across arms (1544)
and the served replies are byte-identical. A 64-row shortlist served 56.5 /
55.8 / 42.0, but it is not exact (see above); the wider shortlist costs
~0.2 ms per verify.

## Launches a verify did not need

A 4-row verify profiled at 2821 launches against 2155 for a plain step. Four
of the extra sources were mechanical; together they took `spec_decode_mtp`
`SCRIPT_K` verifies from 41.9 / 55.5 / 74.9 to 39.9 / 52.9 / 71.5 ms at 1 / 3 /
6 drafts (2398 launches at 3 drafts), with greedy speculative output
token-identical:

| change | 1 draft | 3 drafts | 6 drafts |
|---|---|---|---|
| before | 41.9 | 55.5 | 74.9 |
| GDN advances out of place, buffers swap (no pre-verify state copy) | 40.9 | 54.4 | 73.9 |
| one rotation (and int8 quantization) of x for qkv/z/a/b and q/k/v | 40.3 | 53.9 | 73.4 |
| indexer projection (F16) on the all-rows wide GEMV | 39.9 | 52.9 | 71.5 |

- **Pre-verify GDN state.** The tape rollback replays from the state before
  the verify, so every GDN layer copied its 3 MB state first (19 us plus a
  launch). Storing that state from inside the rows kernel was no better: at
  load time the stores slowed the token chain (17.6 -> 40 us a layer), at the
  end they still cost 14.5 us. The kernel now takes an optional `out_state`,
  advances into it and leaves the input untouched; the verify passes the
  checkpoint's buffer and swaps the two handles afterwards. No copy, no
  extra traffic.
- **Shared x.** In rows mode each of qkv, z, a and b rotated the same x
  (`weight_gemm_rows_shared_x` now rotates once, quantizes once for the A8
  OQ8 rows); a and b were also projected into scratch and copied into
  alpha/beta. The sparse-attention q/k/v projections share x the same way.
- **Indexer projection.** The 640x2560 F16 weight went through the per-row
  decode GEMV: per row a fill, an f16 conversion and a 16-row WMMA tile,
  with 12-15 us host gaps between rows. It now takes the wide GEMV for all
  rows in one launch. Flash-Next only: the wide GEMV is not the decode GEMV's
  arithmetic, and other families gate batched hidden states against decode.

The trellis-4 single-row GEMV also gained a flat-chunk variant (`v4`):
12288x2560 124 -> 82 us, plain decode 34.0 -> 33.3 ms/token. Served rounds
are all multi-row verifies, so this mostly helps the plain path.

Tried and dropped on the verify rows: a flat-chunk rows kernel (spilled,
3-6x slower) and a runtime rows-per-block for the trellis rows kernel (moved
individual shapes both ways, no consistent win).

## Expert slots grouped by expert (WMMA)

A verify of n rows x top-10 has 10n routed slots but far fewer distinct
experts (4 rows: ~26.5). The scalar slot kernels pay each slot's unpack and
FMA separately, and four attempts to group members onto one scalar block lost
to serialization (see below). `gemm_oqc128_slots_wmma_*` (RDNA3) puts the
members on the N dimension of `v_wmma_f32_16x16x16_f16` instead:

- A block leads when its slot is the first (or 9th, 17th...) of its expert's
  slots; it finds its up to 8 members by scanning the device `ids`, so no
  grouping launch is needed.
- Each lane decodes its weight row's group (signed int4 times the f16 scale,
  folded into the f16 operand). The member inputs are staged as f16 in LDS in
  the order a packed nibble decode produces (nibbles i and i+4 of a word side
  by side), so the dot product is unchanged.
- The overlay entries become an exact f32 correction `sc * (val - nib) *
  x[idx]`. It is accumulated per (row, member) in the decoding lane and
  transposed onto the D tile once at the end. Doing it per group with
  shuffles cost 74 us of 322 at 4 rows.

The kernel is W4A16, so it is not bit-identical to the scalar slots. Max
|diff| is 3e-3 against outputs of 15 (a broken overlay shows ~0.8).

Cache-cold, distinct experts per window as a verify sees them
(`bench_moe_slots_rows_wmma`), us:

| shape | rows | scalar | WMMA |
|---|---|---|---|
| gate_up 1280x2560, 3 entries | 2 | 138 | 169 |
| | 4 | 264 | 251 |
| | 8 | 513 | 392-438 |
| down 2560x640, 1 entry | 2 | 71 | 71 |
| | 4 | 135 | 103 |
| | 8 | 263 | 177 |

At 2 rows the scalar kernel already runs at ~215 GB/s of distinct bytes,
because L2 absorbs its duplicate reads; the grouped kernel tops out near
200-215 GB/s, so it only wins once the slot count outgrows L2. It runs from 3
rows up.

`spec_decode_mtp` `SCRIPT_K` verifies at 1 / 3 / 6 / 7 drafts: 40.1 / 53.2 /
72.3 / 78.0 -> 40.1 / 52.0 / 67.0 / 71.1 ms. The speculative greedy output
was token-identical to the scalar path on the bench prompt.

Tried on the way: decoding the unsigned nibble and applying the scale and the
`-8 sum(x)` offset per group in f32 (cheaper decode, but slower overall: the
per-group sums and shuffles cost more than the multiply they saved), and a
compute-only probe (all lanes on one row). That probe put the 4-row
gate_up floor at 157 us against a 200 us memory floor, so this kernel is
close to both.

## Trellis rows: one block per CU

`gemv_qtip4g256_rows_v2_<nr>` ran 128 weight rows per block: 96 blocks at
12288 rows. LDS (x rows plus the LUT) caps a CU at 1-3 such blocks, so the
grid often ran a second, mostly empty round. That explained the timing
anomalies (12288x2560 at 3 rows 141 us against 94 at 2; 10240 at 4 rows 119
against 83 at 3). Sweeping rows per block (`bench_qtip4_rows_rpb`), the best
grid at every shape and width is about one block per CU. `ceil(m / CUs)`
rounded up to 32 rows is within 2% of the best of nine sizes in all 21 cases:

| shape | rows | 128/block (us) | one block per CU (us) |
|---|---|---|---|
| 12288x2560 | 3 | 141 | 99 |
| 12288x2560 | 8 | 170 | 134 |
| 10240x2560 | 4 | 119 | 89 |
| 6144x2560 | 8 | 113 | 74 |

Each row is still computed by one wave, so outputs are bit-identical.
`SCRIPT_K` verifies at 1 / 2 / 3 / 6 drafts: 40.2 / 46.2 / 51.9 / 67.0 ->
40.0 / 45.3 / 50.2 / 64.6 ms (two interleaved pairs agree).

The same width scan moved the grouped gate_up slots to 4+ rows: at 3 rows the
scalar kernel still wins (201 vs 214 us), while the grouped down slots win
from 3 (104 -> 90 us).

## Host sync in decode attention

The single-row sparse-attention path downloaded the selected-slot count
before every gather, once per QSA layer per token. `qsa_topk_mask` selects
exactly `min(k, n_blocks)` blocks (the tied band is filled up to k), and the
ragged tail is always visible, so the host now computes the count itself
(asserted against the device in debug builds). The profiled draft step lost
a 1.3 ms idle gap; un-profiled, the change is within noise (plain 33.3 ->
33.1 ms/token), because the host was mostly ahead of the GPU anyway.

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

## Fewer verify launches (32ad48267)

A 2-row verify was 2228 launches; with a ~2.1 us command-processor gap each,
the launch count itself is ~4.7 ms of the round. Three fusions remove ~600:

- **Split residual read.** One block per (stream, row) applies the previous
  block's deferred residual write, the stream's RMS norm, its FWHT-256 and its
  share of the inject dots; a second kernel finishes the gates alongside the
  input map. Seven launches per read (plus the write) become four. Splitting
  by stream, not by row, is what makes this one win where the fused
  one-block-per-row read lost (above): 4 x n blocks instead of n.
  The inject dot is summed per stream, an f32 order different from the wide
  GEMV it replaces, so greedy tokens can flip at near-ties (bench prompt:
  first flip at token 61 of 128, both continuations coherent).
- **FWHT-256 + int8 activation quantize** in one launch (bit-identical).
- **SwiGLU + FWHT-128** before the routed down slots (bit-identical).

| ms / verify (drafts) | 1 | 2 | 3 | 6 |
|---|---|---|---|---|
| before | 40.0 | 45.3 | 50.2 | 64.6 |
| bit-identical two only | 39.7 | 45.0 | 49.7 | 64.0 |
| all three | 38.7 | 44.2 | 48.4 | 62.9 |

Served (3 scoreboard prompts, warm) the split read's text changes cost the
prose prompt acceptance (3.04 -> 2.82 tok/verify overall; prose 45.4 -> 41.8,
code 62.7 -> 63.2, proof 62.4 -> 63.8), but on 8 held-out prompts it wins 7 of
8: harmonic mean 52.2 vs 51.8 tok/s with it off. It stays on.

The MTP acceptance tau stays 0.85: on 8 held-out prompts (3 passes each) the
harmonic-mean decode rate was 51.4 tok/s at 0.85, 51.0 at 0.8, 50.2 at 0.75.

## Where the rest is

A 2-row verify (rocprofv3, under the profiler) is 47 ms span, 40 ms busy;
the remaining gaps are the ~2.3 us command-processor gap between ~2700
launches, not host stalls. At 2 rows every dense rows kernel costs 1.02-1.18x
its single-row GEMV; the routed experts scale with the distinct experts the
rows touch (1.72x at 2 rows, 3.6x at 5). The serial step itself is the larger
share of every round: ~4.5 GB of weights per token against halogen's ~3.7 GB,
the difference being mostly the 8-bit trunk projections and the 8-bit lm_head
that halogen runs at 4-bit trellis.

## Shared expert folded into the routed launch (2026-12-07, artifact only)

The routed MoE table runs the shared expert as slot 0 of the routed launches
only when it is the routed experts' format twin (`ensure_moe_table`).
Flash-Next's was not: OQ4-G256 gate/up and Q8_0 down against compact-G128
routed experts (gate_up 3 outliers per 128, down 1), so every layer ran the
shared gate_up, SwiGLU and down as separate launches. Requantized the 144
shared tensors from the BF16 source in one pass:

    HIPFIRE_OUTLIERS_BY_LAYER="shared_expert.down_proj:2" \
    hipfire-quantize --input <oq4.5> --tensor-source <source .hfa> \
      --format oq4.5g128 --copy-untargeted \
      --tensor-format 'model.language_model.layers.*.mlp.shared_expert.{gate,up,down}_proj.weight=oq4.5g128'

(one `--tensor-format` per projection). The `--tensor-format` token does not
carry its outlier count (run-wide, from `--format`); the per-name override
does (`n` per 256, so `2` = 1 per 128, matching the routed down's stride).
A surgical pass spills the whole output before writing it, so it needs ~2x the
model on the output filesystem.

| wt2 vs BF16 teacher, 24 x 2048 | before | shared folded |
|---|---|---|
| mean KLD | 0.08642 | 0.08786 |
| p99 | 0.2179 | 0.2130 |
| PPL | 3.791 | 3.767 |
| top-1 | 0.8962 | 0.8945 |
| served code / proof / prose tok/s | 69.0 / 71.1 / 49.8 | 71.3 / 71.3 / 52.4 |

`HIPFIRE_QWEN4EXP_SHARED_SLOT=0` on the new artifact: 51.4 / 51.4 / 31.8 (a
compact shared expert outside the table takes the generic compact GEMV), so
the gain is the fold. The +0.0014 KLD keeps the artifact under the 0.0881 of
the `--oq4` build that tied halogen 0.21.0 on the head-to-head (2026-12-01
doc), so it shipped.
