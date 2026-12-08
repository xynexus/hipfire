# Qwen4-35B-A3B: bring-up, quality baseline and decode work (2026-12-06)

State box: gfx1151 (Strix Halo, 128 GB UMA), HIP 7.16. Model
`Qwen4-35B-A3B--oq4.hfq` (plain `--format oq4`: trunk Oq8G256, routed and
shared experts Oq4G256, hyper-connection mixes Oq4G256) with its MTP sidecar
`Qwen4-35B-A3B--mtp.oq8.hfq`. Same architecture as Flash-Next (qwen4_moe,
arch 26), scaled down: hidden 2048, 40 layers, 256 experts top-8, expert and
shared intermediate 512.

## Quality baseline

BF16 teacher from the source archive, wikitext-2, 24 x 2048:

| artefact | mean KLD | p99 | top-1 | PPL |
|---|---|---|---|---|
| oq4 (shipping) | 0.106 | 0.163 | 0.860 | 6.45 |
| oq4 + 4-bit RTN trunk (GDN qkv/z/out, attn q/o) | 0.150 | 0.215 | 0.836 | 6.56 |

The BF16 teacher needed 44718fc1f: routed BF16 experts had no per-expert
device form and fell back to f32 (8x), which ran out of memory.

The 4-bit trunk saved ~0.65 GB per token and bought only 41.4 -> 41.9 tok/s
plain decode (+1%) for +42% KLD. Trunk bytes are not what bounds this
model's decode; rejected.

## Decode / verify changes (all kept)

| commit | change | effect |
|---|---|---|
| dbe663150 | Oq4G256 slot GEMV v2: 16-byte loads, rows per wave by K | gate_up 1024x2048 94 -> 45 us, down 2048x512 38 -> 28 us (8 experts, cache-cold); plain 39.4 -> 41.7 tok/s |
| edf937411 | shared expert as slot 0 of the decode table launches | plain 41.5 -> 43.0 tok/s, ids identical |
| 124bf7507 | same fold for the verify rows (topk `lead_id`, combine `lead`) | MTP 58.4 -> 60.2 tok/s |
| bd77cd459 | Oq8 decode split-K sized by M as well as K | 2048x4096 53.6 -> 42.9 us; plain 43.1 -> 44.3 tok/s, ids identical |
| 926f75b83 | gemv_oq4_rows v2 (hyper-connection mixes in verify) | 8192x256 4 rows 26.5 -> 13.2 us; verify k=1/3/6 26.1/33.9/44.6 -> 25.3/32.2/41.2 ms |

Served (kvarn8 KV, MTP on with up to 7 drafts, two-stage lm_head q2:4096),
warm, code/proof/prose tok/s: 64.8/65.3/60.2 -> 72.3/68.3/62.4.
Flash-Next served was unchanged within noise (62.5/62.0/43.4).

## 2026-12-07: load hoisting and launch fusion

State box as above. Every change below is either bit-identical or
reorders f32 rounding only. The lesson that carried across all of them:
on gfx1151 the small GEMVs are bound by bytes in flight per wave, so
issuing all of a wave's loads before any arithmetic wins, while more rows
per wave with compiler-scheduled loads loses.

| commit | change | effect |
|---|---|---|
| 8d443011f | Oq4G256 expert slots: all rows' loads before the math (`gemv_oq4_slots_xs_*`) | gate_up 45.7 -> 43.1 us, down 27.5 -> 21.9 (cache-cold); plain +2.1%, MTP +2.4% |
| 6e2e0f08e | Oq8 trunk at K 2048/4096: two pair-steps a wave, loads hoisted (decode `skp2`, verify `a8p2`) | 8192x2048 80.9 -> 75.6 us; verifies at 2/4/8 rows 23.8/28.1/37.2 -> 22.8/27.2/36.0 ms |
| 1c4055532 | 1-bit draft tier at hidden 2048, draft shortlist 128 | MTP_K=7 67.0 -> 68.9 tok/s (64 rows lost draft hits) |
| e1a60bfbc | 2-bit coarse lm_head scorers at K 2048 (1-row `xs4`, verify `rows4`) | the served verify ran the one-wave kernel once per row: 1 row 724 -> 596 us, 4 rows 2896 -> 861 |
| 516a48bbd | bf16 x f32 GEMV, loads hoisted (routers, MTP fc) | 2048x2048 107 -> 72 us; MTP +1% |
| 63e3b3964 | fused hyper-connection tail for the Oq4 `mix_up` (`hc_mixup_inj_bm4`, x rotated in LDS) | 5 launches -> 1 per residual read; serial 19.15 -> 18.4 ms/token |

Served (kvarn8, MTP up to 7 drafts, two-stage head q2:4096), code/proof/prose
tok/s: 72.3/68.3/62.4 -> 82.8/80.0/74.3 (first three) -> 86.5/83.1/77.1
(coarse scorers) -> 90.8/86.8/80.5 (fused tail). The wt2 KLD battery reads
0.1085 / PPL 6.461 before and after, but it runs batched prefill and does not
exercise the decode path; greedy decode matched the old chain for 62 of 64
tokens before a near-tie.

A 2-row verify is now 24.6 ms over 1176 launches (was ~1500), 3.5 ms idle.
The Oq8 trunk rows (6.1 ms) and expert slots (5.3 ms) run at ~215 GB/s; the
rest is ~2 us kernels and ~2 us gaps. Trunk bytes are the remaining large
lever: `gemv_qtip4g256` beats the Oq8 decode GEMV by 24-32% at the trunk
shapes (8192x2048 75.6 -> 51 us; the trellis decode holds it to ~145-170
GB/s), worth ~1.8 ms of an 18.4 ms token if a QTIP trunk holds quality.

Draft-chain confidence cutoff (`HIPFIRE_QWEN4EXP_MTP_TAU`, default 0.85 from
Flash-Next), served, warm: 0.6 84.5/86.2/78.8, 0.7 88.3/88.0/79.6, 0.78
92.1/89.8/79.9, 0.85 90.8/86.8/80.5. A draft costs Qwen4 relatively less
than Flash-Next (one verify row ~2.25 ms + a draft step ~1 ms on a ~19.6 ms
base), but 0.78's edge is +1.4% on three prompts with a different proof
trajectory and a slower prose one: not separable from trajectory noise, so
the default stays.

## Negative results

- **Grouped WMMA expert slots for Oq4G256** (port of the compact G128
  `gemm_oqc128_slots_wmma`, members of one expert on the WMMA N dimension):
  verify k=1/2/3/6 25.5/29.0/32.1/41.0 -> 25.3/28.6/34.0/43.7 ms. At
  intermediate 512 the scalar v2 slot kernels, with L2 absorbing duplicate
  expert reads, already win.
- **Oq8 verify-rows split sized by M** (as bd77cd459 for decode): neutral
  (k=1/3/6 25.2/32.4/41.4 vs 25.3/32.2/41.2 ms); the per-row activation reads
  bound it.
- **gemv_oq4_rows v2 at one row** ties the decode kernels on every shape tried
  (8192x256, 256x8192, 1024x2048, 2048x512), so decode keeps them.

## Where a 4-row verify cycle goes (~35 ms span, 30.8 busy, ~1660 launches)

Oq8 trunk rows 7.4 ms (~175-196 GB/s), routed gate_up slots 6.4, down slots
3.7, hyper-connection mixes ~2.4 after v2, draft coarse lm_head (q2,
127 MB) ~0.75 ms per draft, BF16 router rows 12 us x 40 (~85 GB/s), launch
gaps ~4.5 ms. Plain decode: 23 ms/token against a ~10.4 ms byte floor; Oq8
trunk is the largest item (7.0 ms), then the q8_0 lm_head (2.4 ms without the
two-stage head) and launch gaps (~4.7 ms over ~2000 launches).

## 2026-12-07 (later): trellis trunk artefact, prefill MoE, long-context verify

All on gfx1151 (Strix Halo, 128 GB UMA), served through the daemon, greedy,
thinking off, tok/s = completion tokens / client wall (TTFT included).

**New deployed artefact.** The Flash-Next 2026-12-05 recipe applied to Qwen4:
trellis/greedy-OBS `qtip4-real` on GDN `in_proj_qkv`, `in_proj_z` and attention
`q_proj` (Hessians from a 65536-token trunk calibration), compact G128
`oq4.5g128` gate_up on routed AND shared experts (the shared expert must match
the routed format to fold into the expert table), everything else copied from
the previous oq4. wt2 KLD (24 x 2048, BF16 teacher): 0.1015 / p99 0.1505 /
top-1 0.864, against the previous artefact's 0.1074 / 0.1705 / 0.860.

| change | commit | effect |
|---|---|---|
| compact G128 slot GEMV with both group steps' loads hoisted (K 2048) | 532344aca | gate_up 1024x2048 cache-cold 59.5/61.4 -> 53.9/57.0 us |
| compact shared expert in the expert table | 532344aca | -0.93 ms/token of separate shared launches |
| trellis decode GEMV v4 at K 2048 | cc5523c6e | 12288x2048 99 -> 66 us; plain decode 54.8 -> 57.7 tok/s |
| grouped prefill MoE for Oq4G256 down | 9b6c79022 | 2048-token prefill 1177 -> 1390 tok/s, short TTFT ~140 -> ~110 ms |
| verify split-K attention under the QSA block mask | 7a9f1a0ea | ~4.2K-token prompts: decode 64 -> 85.8, 52 -> 71 tok/s |

Served short prompts (code/proof/prose): 88.3/87.4/77.3 (previous artefact,
same code) -> 97.0/91.8/84.4.

Before 9b6c79022 the compact build LOST served (85.9/85.9/76.9): Qwen4's down is
Oq4G256, the grouped prefill path took compact down only, and the per-expert
loop it fell to ran an int8-activation GEMM per compact expert. Prefill counts
in a client's wall time, so a decode win can be a served loss.

**Long context.** At ~4.2K tokens of context the verify sent its rows to the
64-row WMMA attention tile (~909 us per layer, 25% of decode wall) because the
split-K rows kernel was gated on "no block mask". The mask path was already
implemented and within 8e-5 of the WMMA.

**KVarN window bug (same commit).** The open-block K ring held one block, so a
verify crossing a 128-token boundary followed by a rollback left rejected
drafts' K in confirmed slots. Now a two-block ring.

**Not a bug, recorded so nobody chases it again:** two identical requests in
one daemon session can differ under MTP. The expert tables are built one layer
per decode token, so the first request's early verifies run the per-row MoE
path and later requests the table path; the rounding differs, and a near-tie
(on a README-summary prompt: "##" vs "[" at token 1, a different first token
again under fp32 KV) flips. Plain decode is unaffected. Verified by zeroing,
per request, the trunk and head QSA caches, the verify checkpoint, the verify
batch scratch and the QSA scratch: none changed the outcome;
`HIPFIRE_QWEN4EXP_MOE_SMALL_ROWS=0` made both requests agree.

The `perplexity` battery's separate binary exits 101 on qwen4exp, so there is
no long-context perplexity number yet.

**Grouped compact-slot WMMA off at K 2048.** `gemm_oqc128_slots_wmma` (tuned on
Flash-Next's 1280x2560 / 2560x640, 10 experts) ran Qwen4's 4-8-row verify
gate_up at ~427 us a call. Scripted verify, 2 / 4 / 8 rows: 20.2 / 33.3 / 44.6
-> 20.2 / 25.9 / 38.3 ms with it off at K 2048. Served 100.0/92.8/86.3, ~4.2K
context 89.7 tok/s. The draft cutoff tau re-swept after it (0.7: 98.8/94.8/84.3;
0.55: 95.9/93.4/83.6) — 0.85 stays.

**MTP head attention at OQ8 (2026-12-07, artifact only).** The MTP sidecar
carried its attention q/k/v/o projections in BF16 (q_proj 33.5 MB, o_proj
16.8 MB: ~55 MB read per draft step, the trunk's equivalents are OQ8/trellis).
Requantized in place:

    hipfire-quantize --input <Qwen4-35B-A3B--mtp.oq8.hfq> --output <new> --format oq8 \
      --copy-untargeted --tensor-format 'mtp.layers.0.self_attn.{q,k,v,o}_proj.weight=oq8'

(one `--tensor-format` per tensor; the input must end in `.hfq`). Served, same
outputs: code/proof/prose 103.6/93.1/86.3 -> 106.2/95.2/87.9; ~4.2K-token
continuation 80.0 -> 81.7; 1.9K-token code edit 95.3 -> 97.3. q/o at OQ4 was
within noise of OQ8 (106.7/94.8/87.3, 82.3, 98.7) and flipped a near-tie, so OQ8
ships. `fc_embedding` stays BF16 under the embedding-precision policy.
Flash-Next's MTP attention was already quantized.

Other measurements this session (4.2K fresh-text continuation, rocprofv3): 1.78
tokens a round; a width-2 round 21.3 ms, +4.5 ms per extra row, so dropping a
low-probability first draft is break-even and tau 0.85 stands. ~1400 launches a
verify (~3 ms of CP gaps). `hc_mixup_inj_bm4` (13.4 us x 79 a verify) is
latency-bound by its prologue: hoisting the weight loads above it (17.8 us) or
unrolling the K loop (19.3 us) made it slower.

**Negative: parallel PLE n-gram row reads.** Under rocprofv3 a 4.2K continuation
showed ~27 host stalls of ~10 ms (after `hc_mixup_inj_bm4`, before a copy) in
128 verifies, which looked like serial cold reads of the streamed n-gram table
(device latency 71 us; 64 cold 256-B rows: 10 ms serial, 5.5 ms with
POSIX_FADV_WILLNEED, which blocks ~86 us a row in the advise call on this btrfs,
~1.1 ms on a warm 16-thread pool). Gathering and prefetching rows on the rayon
pool instead was ~3% SLOWER served (continuation 80.2 -> 78.0, code edit 101 ->
99), and the old build showed no cold-page-cache penalty after drop_caches. The
stalls are a profiler-run artefact or another cause; not the served bottleneck.

**Negative: output projections at 4-bit trellis (2026-12-07).** The 30 GDN
`out_proj` and 10 attention `o_proj` are the last 8-bit trunk weights (~338 MB
of each token's reads). Greedy-OBS `qtip4-real` on all 40 (trunk8 Hessians,
`--ldlq`), everything else as deployed: 166 MB smaller, wt2 KLD 0.1001 -> 0.1084
(p99 0.1499 -> 0.1586, top-1 0.8640 -> 0.8589, PPL 6.455 -> 6.493), i.e. back to
the pre-trellis-trunk quality. Served code/proof/prose 116.4/95.5/87.0 ->
94.5/97.7/89.9: +2-4% where the text matches in kind, while the code reply took
a different trajectory and lost acceptance. Not worth +0.008 KLD; the output
projections stay 8-bit. Flash-Next showed the same sensitivity (2026-12-05).

**Calibration size and the output projections (2026-12-08).** Same build as
above (only the 40 output projections re-encoded), Hessians varied:

| trunk8 Hessians | wt2 KLD | vs deployed 0.1001 |
|---|---|---|
| 65536 tokens, one sequence | 0.1084 | +0.0082 |
| 262144 tokens, one sequence | 0.1056 | +0.0055 |
| 262144 tokens, 64 sequences of 4096 | 0.1069 | +0.0068 |

Four times the tokens recovers about a third of the cost; none makes it free.
Re-encoding the already-trellis `in_proj_qkv`/`in_proj_z`/`q_proj` from the
262144-token Hessians on top of the second row did not help (0.1063 vs 0.1056),
so the calibration-size effect is specific to the output projections.

`calibrate_qwen4exp` gained an optional `seq_len` argument (state reset between
sequences): one 262144-token sequence takes 96 min, 64 x 4096 takes 19.

**Negative: output-side rotation, with or without row normalization
(2026-12-08).** halogen's Flash-Next checkpoint stores every trunk linear as a
4.0-bit trellis bitstream with two f16 side vectors: a ±1 sign per input
channel and a sign times a scale per output row (a two-sided Hadamard rotation;
its routed experts are plain scalar 4-bit at 4.125 bits with ±1 on both sides).
The row scale matches the row RMS of the source weights (correlation 0.99998,
ratio 1.001 +- 0.001), so it is a normalization, not a learned correction.
Simulated here on the 40 output projections (`qtip4-sim8`, 262144-token
Hessians, deployed 0.1001):

| output side | wt2 KLD |
|---|---|
| none (input rotation only) | 0.1063 |
| FWHT-256 over rows (`HIPFIRE_QTIP_ROWROT=1`) | 0.1071 |
| rows divided by their RMS, then FWHT-256 (`=2`) | 0.1075 |

No gain: with a scale per row group already stored, the second rotation buys
bits (no per-group scales, exactly 4.0), not quality.

### Scalar 4-bit `gate_up` with output-side rotation (negative, 2026-12-08)

halogen stores routed experts as plain scalar 4-bit behind a two-sided
rotation. Simulated here on all 10,240 routed `gate_up_proj` tensors
(`HIPFIRE_QTIP_SIM_SCALAR=1` makes the `qtip4-sim8` arm round-trip the scalar
OQ4-G256 codec instead of the trellis; stored OQ8, everything else deployed):

| `gate_up` encoding | wt2 KLD | p99 | top-1 |
|---|---|---|---|
| deployed (compact G128, 3 outliers / 128, 4.5 bpw) | 0.1001 | 0.1499 | 86.40% |
| scalar OQ4-G256, input rotation only (4.06 bpw) | 0.1083 | 0.1633 | 85.90% |
| + FWHT-256 across rows | 0.1087 | 0.1626 | 85.96% |
| + row-normalized FWHT-256 across rows | 0.1087 | 0.1536 | 86.05% |

The output rotation is worth nothing on scalar experts either (it only trims
the p99 tail). The 0.008 gap to the deployed build is the outlier patch.

### DFlash2 drafter on Qwen4 (2026-12-08)

`RadixArk/Qwen4-35B-A3B-Dflash2` (395M parameters, 5 causal GQA layers at
hidden 2048, block 8 = anchor + 7 masks, convolution kernel 2 over 16 groups,
low-rank candidate selector) converted with `hipfire-quantize dflash-convert`
(BF16, 790 MB) and wired into the qwen4_exp speculative step. What it took:

- a causal mode for the draft attention kernel (a block row sees every context
  key within the sliding window and block rows up to itself); parity against a
  CPU reference in `parity_attention_bidirectional_window`, 1e-8;
- feature taps: the hyper-connection read of the attention stage at layers
  20/24/28/32/36 (the drafter's `target_layer_ids` 19..35, shifted by one as in
  the reference server), written during prefill and decode straight into the
  drafter's context buffer;
- the drafter's block goes through the existing verify (the scripted-draft path
  of the MTP step), so a miss falls back exactly as an MTP miss does.

`spec_decode_mtp` with `DFLASH=<drafter.hfq>`, 512-token prompt, 256 greedy
tokens, plain decode 58 tok/s:

| prompt | drafter | tokens / verify | drafts accepted | tok/s |
|---|---|---|---|---|
| wikitext continuation | MTP head, gated chain up to 7 | 1.77 | 68.1% | 77.2 |
| wikitext continuation | DFlash2, argmax | 1.87 | 46.7% | 35.3 |
| code chat | MTP head, gated chain up to 7 | 3.51 | 93.8% | 118.5 |
| code chat | DFlash2, argmax | 4.27 | 81.7% | 79.3 |
| code chat | DFlash2 + candidate selector | 4.65 | 84.1% | 83.8 |

The acceptance matches the drafter's published figure (4.66 pooled greedy), so
the tap point, the causal mask and the selector chain are right. It is still
30% slower than the MTP chain, for two reasons:

1. A draft costs 14-15 ms (five layers over the whole context, a full-vocab
   head on 7 rows, and for the selector a 7 MB logits download). The MTP head
   is ~1.4 ms a token.
2. Every verify is 8 rows. A verify costs about 12 ms plus 4.5 ms a row, and
   the MTP chain stops when its confidence drops (2.7 drafts a verify here), so
   its 3.5 tokens come from 3.7 rows where the drafter's 4.65 come from 8.

Even a free draft with perfect truncation (rows = accepted + 1) lands at
~36-38 ms for 4.65 tokens, 122-128 tok/s against 118: the row cost of the
verify, not the drafter, bounds this model. The drafter stays opt-in: set
`dflash_draft` to the sidecar path, and do not install it next to the model,
where sibling discovery would switch it on.

### Where the quality went: three small tensors (2026-12-08)

halogen's Qwen4 checkpoint (`qwen4-35b-a3b-ht4`, server 0.22.1) on the same
box, same prompts, and against the same BF16 teacher (top-20 at every 8th
scored position, 3072 positions):

| | coarse KLD | top-1 | code / proof / prose, 256 tokens wall | prefill |
|---|---|---|---|---|
| halogen | 0.0458 | 90.07% | 126-133 / 126-133 / 89-92 tok/s | 3640-3760 tok/s |
| hipfire, deployed until today | 0.0837 | 87.04% | 101 / 93 / 87 | 1280-1295 |

So hipfire was behind on quality by nearly 2x here, unlike on the 27B. A
component ablation (re-encode one tensor class from source, everything else
as deployed, exact wt2 KLD) found it in minutes:

| change against deployed | wt2 KLD | top-1 |
|---|---|---|
| none | 0.1001 | 86.40% |
| attention KV at f32 instead of KVarN-8 | 0.1003 | 86.49% |
| hyper-connection `input_mix_weight_{up,down}` BF16 | 0.0676 | 88.75% |
| same, OQ8 | 0.0677 | 88.87% |
| same, OQ6 | 0.0706 | 88.48% |
| same, OQ4.5 (compact, 7 outliers) | 0.1148 | 86.01% |
| `input_mix_weight_up` alone, OQ8 | 0.0727 | 88.48% |
| `input_mix_weight_down` alone, OQ8 | 0.0975 | 86.61% |
| shared expert `down_proj` OQ8 | 0.0945 | 87.10% |
| shared expert `gate_proj` + `up_proj` OQ8 | 0.0991 | 86.69% |

and on top of BF16 mixes (0.0676): shared expert BF16 0.0595, `ple.key_proj` +
`ple.value_proj` BF16 0.0639, every trunk linear BF16 0.0629, `lm_head` BF16
0.0676 (free).

One third of the model's error was the 40 MB of 4-bit `input_mix_weight_up`
(the low-rank gate that scales all four residual streams, twice a layer). The
plain `oq4` recipe had put every hyper-connection tensor at OQ4-G256; halogen
keeps them at 6.5-6.8 bits, and the Flash-Next build here already had
`mix_up` at 8 bits. Routed experts and the trunk are what is left.

What each fix costs in decode (`spec_decode_mtp`, code chat, plain 58.5 tok/s
deployed):

| re-encoded | plain tok/s | why |
|---|---|---|
| `mix_up` -> `q8f16` | 58.2 | the block-major fused tail already reads Q8_0 (Flash-Next's path) |
| `ple.key_proj` + `ple.value_proj` -> OQ8 | 58.9 | one GEMV a token |
| shared `down_proj` -> OQ8 | 51.3 | no longer a routed expert's twin, so it leaves the routed launch |
| mixes both OQ8 + shared OQ8 + ple OQ8 | 48.9 | the fused split read is OQ4-only for `mix_down` |

**Deployed (2026-12-08):** `mix_up` at `q8f16` and the two PLE projections at
OQ8, everything else as before (+105 MB): wt2 KLD 0.1001 -> 0.0698, p99 0.1499
-> 0.1146, top-1 86.40% -> 88.73%, PPL 6.455 -> 6.447. Plain decode 57.9 tok/s
(unchanged); MTP on the code prompt 118.5 -> 128.4 tok/s because the head's
drafts agree with the better trunk more often (3.51 -> 3.94 tokens a verify).
Served code / proof / prose 107.7 / 98.4 / 92.6 tok/s decode.

    hipfire-quantize --input <oq4> --tensor-source <source .hfa> --format oq4 \
      --copy-untargeted \
      --tensor-format '*hyper_connection*input_mix_weight_up*=q8f16' \
      --tensor-format '*ple.key_proj*=oq8' --tensor-format '*ple.value_proj*=oq8'

The full fix (mixes, shared expert and PLE all at 8 bits) scores 0.0565 exact
and 0.0481 coarse with top-1 90.76%, level with halogen, but needs an 8-bit
`mix_down` in the fused split read and an 8-bit shared `down_proj` inside the
routed launch before it is speed-neutral.

**Per-expert GPTQ (2026-12-08).** Full [K, K] Hessians for every routed expert
(`HIPFIRE_CALIB_SET=moe_experts:<lo>-<hi>`, 262144 tokens, five layers a pass,
f32, 22.8 GB a pass), `gate_up` and `down` requantized to scalar OQ4-G256 with
`--ldlq` at damping 1.0 x mean diagonal: 0.1024, against 0.1083 for the same
format without feedback and 0.1001 for the deployed compact-G128 `gate_up`.
Error feedback recovers 0.006 at 4.06 bits but does not beat the outlier patch
at 4.5. Lower damping is worse, not better: the same requant at 0.1 x mean
diagonal on the 8-bit mix_up / PLE file scores 0.0743 (p99 0.1295, top-1
88.64%) against 0.0698 for that file with its compact `gate_up` left alone, so
the gap to compact grew from 0.0023 to 0.0045. Each routed expert sees a few
thousand of the 262144 tokens, and less damping fits that sample harder.
Untried: feedback under the compact format.

**Error feedback on the shared `down_proj` (2026-12-08).** Dense [K, K]
Hessians for the 294 dense linears (`HIPFIRE_CALIB_MAX_K=4096`, 3.3 GB), shared
`down_proj` requantized at OQ4 with `--ldlq` and `HIPFIRE_LDLQ_DAMP=0.01`:
0.0698 -> 0.0686 (p99 0.1146 -> 0.0998). About a fifth of what 8 bits buys the
same tensor (-0.0056), so feedback does not stand in for the wider format here.

### Like for like without drafting, and a served-config trace (2026-12-08)

halogen 0.22.1 with `HALOGEN_MTP=0`, same three prompts, 256 tokens: wall 3.66 /
3.65 / 3.84 s, about 70 / 70 / 67 tok/s. hipfire with `mtp_mode: off`: 59.1 on
all three. So roughly a third of the served gap is in the plain token and the
rest in what drafting multiplies it by (halogen 1.9x, hipfire 1.8x on code).

A kernel trace of the daemon in the served configuration (`kvarn8`,
`lmhead_twostage: q2:4096`; rocprofv3 costs ~10%), drafting off, per token:
1115 launches, 18.95 ms span, 15.59 ms busy, 2.3 ms in sub-5 us gaps between
launches, 1.0 ms in eight host gaps.

| per token | ms | launches | each |
|---|---|---|---|
| trunk trellis GEMV (`gemv_qtip4g256_v4`) | 2.57 | 40 | 64 us |
| full Q8 `lm_head` (`gemv_q8_0`) | 2.54 | 1 | 2.5 ms |
| routed `gate_up` (`gemv_oqc128_slots`) | 2.38 | 40 | 59 us |
| 8-bit projections (`gemv_oq8_grouped_v2`) | 2.19 | 92 | 24 us |
| mixer tail (`hc_mixup_inj_bm`) | 1.17 | 81 | 14 us |
| routed `down` (`gemv_oq4_slots`) | 1.07 | 40 | 27 us |
| mixer read (`gemv_oq4_rows_w4s`) | 0.65 | 81 | 8 us |
| everything else | 3.0 | ~740 | |

The second row is a bug: `lm_head_rows` takes the two-stage path only when the
trunk holds a coarse tier, and only `attach_mtp` built one, so with drafting
off `lmhead_twostage` was accepted and ignored. The backend now builds the tier
on the first request whose sampler a shortlist can serve.

Drafting on, same trace, per verify (109 verifies for 256 tokens, 2.35 tokens a
verify): 1216 launches, 26.4 ms span, 22.2 ms busy, 2.8 ms in launch gaps, 1.1
ms in host gaps. Routed `gate_up` 5.2 ms and `down` 2.2 ms scale with rows; the
trunk trellis rows (2.9 ms), the 8-bit rows (1.9 ms), the mixer (1.6 ms), the
two-stage head (1.0 ms) and the draft head's coarse pass (0.9 ms) are paid once
a cycle.

A short prompt (about 25 tokens) prefills in 157 ms traced, 140 ms served: 48 ms
of it is the tiled `gate_up` GEMM at 1.2 ms a layer, because 25 rows x top-8
already touch most of a layer's 256 experts. That is 5% of a 256-token request's
wall time and is why the wall-clock rates sit under the decode rates.

### Draft chain after the quality fix (2026-12-08)

Chain cutoff re-swept on the served model (three bench prompts, a 16-thread
quantize job running beside it, so compare rows, not absolutes):

| `HIPFIRE_QWEN4EXP_MTP_TAU` | code | proof | prose |
|---|---|---|---|
| 0.85 (default) | 96.6 | 89.7 | 83.1 |
| 0.70 | 93.5 | 90.5 | 80.4 |
| 0.55 | 99.9 | 90.8 | 78.4 |
| 0.40 | 95.6 | 83.4 | 79.9 |
| 0.25 | 79.2 | 68.5 | 62.0 |

Flat from 0.55 to 0.85, worse below. The default stays.

`HIPFIRE_QWEN4EXP_MTP_LOG` with a fixed chain of 7 and prompt lookup off, same
prompts (272 verifies), acceptance of draft d given every earlier draft held,
by the head's own confidence:

| depth | reached | accepted | p < 0.5 | 0.5-0.85 | 0.85-0.98 | >= 0.98 |
|---|---|---|---|---|---|---|
| 0 | 272 | 0.86 | 0.30 (30) | 0.60 (42) | 1.00 (51) | 0.99 (149) |
| 1 | 233 | 0.56 | 0.35 (82) | 0.53 (75) | 0.70 (44) | 0.97 (32) |
| 2 | 131 | 0.25 | 0.20 (71) | 0.30 (40) | 0.38 (13) | 0.29 (7) |
| 3 | 33 | 0.30 | 0.05 (19) | 0.44 (9) | 1.00 (2) | 1.00 (3) |

The stock head is a one-step predictor: its first draft is right 86% of the
time and calibrated, its second 56%, its third 25%, and by the third its
confidence no longer means much. A fixed chain yields 2.50 tokens a verify, the
gated one 2.25 at a third of the rows, which is why the cutoff sweep is flat.
Flash-Next's head held 0.87 / 0.80 / 0.75 offline at the same depths
(`2026-12-04-flashnext-mtp-head-distill.md`) through the same chain code, which
points at the Qwen4 head rather than the chain; the offline check that settled
it for Flash-Next has not been run for Qwen4. halogen does not use the stock
head: its checkpoint repository ships a separately trained draft head (56 MB
for 0.22.0-0.22.3, 510 MB from 0.22.4). That is the likeliest source of its
1.9x from drafting against 1.6x here; its verify has not been traced.

Per cycle, traced, by verify width (draft steps included):

| rows | cycles | span ms | routed gate_up | routed down | trellis | mixer | 8-bit | heads |
|---|---|---|---|---|---|---|---|---|
| 2 | 46 | 25.0 | 4.0 | 1.9 | 3.0 | 2.7 | 2.6 | 2.1 |
| 3 | 29 | 30.8 | 5.6 | 2.5 | 3.3 | 3.0 | 3.0 | 3.2 |
| 4 | 3 | 36.1 | 7.5 | 3.2 | 3.6 | 3.5 | 3.3 | 3.7 |
| 8 (prompt lookup) | 14 | 47.7 | 13.1 | 5.3 | 4.9 | 5.6 | 2.7 | 2.2 |

A row with its draft step costs 5.8 ms, a looked-up row 3.8 ms, against 16.5 ms
for a plain token: 2.1 ms of each row is routed-expert bytes at the bandwidth
peak, 1.1 ms is the draft step's own `lm_head` pass.

### The stock head was never trained to chain (2026-12-08)

`scripts/experiments/fn_mtp_distill/` run for Qwen4 (`head.py` takes the
dimensions from `MTP_DIMS=2048,4,256,16,2,256,64,256,8,512,512`): 66 greedy
replies from the served model, prefilled once with `HIPFIRE_QWEN4EXP_MTP_DUMP`
(43.8K rows), BF16 head weights from the source archive. Agreement with the
trunk's own next token on reply rows, true tokens fed at every depth:

| chain input at depth >= 2 | d1 | d2 | d3 | d4 |
|---|---|---|---|---|
| the head's own output stream (served) | 0.858 | 0.519 | 0.289 | 0.206 |
| the trunk's stream again (`CHAIN_STALE=1`) | 0.858 | 0.591 | 0.402 | 0.323 |
| Flash-Next, own stream, for reference | 0.871 | 0.802 | 0.750 | |

The torch port reproduces the served first-draft rate, so the collapse at depth
is the head's, and a BF16 copy of the head collapses the same way (served,
fixed chain of 7: d0-d3 0.92 / 0.60 / 0.51 / 0.40 at oq8, 0.92 / 0.60 / 0.45 /
0.45 at BF16), so it is not the sidecar's quantization either.

Re-reading the trunk's stream is better offline but not served
(`HIPFIRE_QWEN4EXP_MTP_CHAIN=trunk`, gated chain, six chat prompts): 2.022
tokens a verify against 2.017, at 2.31 rows against 2.17. Left as a debug A/B.

A four-minute fine-tune fixes most of it. `train.py train --depth 3 --epochs 2`
on 62 of those conversations (52 M trainable parameters, the routed experts
frozen, KL to the trunk over three depths), four held out:

| | d1 | d2 | d3 |
|---|---|---|---|
| stock | 0.862 | 0.498 | 0.239 |
| after 2 epochs | 0.858 | 0.712 | 0.569 |

Served through the shipped sidecar's route (`export.py`, `hipfire-quantize
--include-prefix mtp. --format oq8`), six chat prompts of 256 tokens, daemon,
a quantize job running beside it:

| head | cutoff | tokens / verify | rows / verify | d0 | d1 | d2 | d3 | hmean tok/s |
|---|---|---|---|---|---|---|---|---|
| stock | 0.85 | 2.02 | 2.17 | 0.82 | 0.88 | 0.50 | | 77-78 |
| stock | 0.60 | 2.11 | 2.47 | 0.80 | 0.71 | 0.41 | | 77.7 |
| pilot | 0.85 | 2.04 | 2.23 | 0.76 | 0.95 | 0.95 | 0.93 | 76.0 |
| pilot | 0.60 | 2.33 | 2.74 | 0.79 | 0.85 | 0.79 | 0.62 | 76.0 |
| pilot | 0.40 | 2.45 | 3.73 | 0.76 | 0.69 | 0.64 | 0.55 | 68.3 |

(d-columns: acceptance of that draft given the earlier ones held, among chains
that reached it.) The pilot's later drafts land where the stock head's do not,
and 15% more tokens come out of a verify at cutoff 0.6, but each extra row with
its draft step costs about a quarter of a cycle, so this small pilot is speed
neutral. What it shows is that depth is trainable on this head with almost no
data; the full 700-prompt set is the follow-up, with the cutoff re-swept for
the trained head.

### 8-bit `mix_down` and shared `down_proj`, level with halogen (2026-12-08, deployed)

The two tensors the ablation left open, re-encoded on the deployed file
(`--copy-untargeted --tensor-format '*hyper_connection*input_mix_weight_down*=oq8'
--tensor-format '*shared_expert.down_proj*=oq8'`, 61.16 GB against 61.05):

| | exact wt2 KLD | p99 | top-1 | coarse KLD | coarse top-1 |
|---|---|---|---|---|---|
| before (8-bit mix_up, PLE) | 0.0698 | 0.1146 | 88.73% | | |
| + 8-bit mix_down, shared down | 0.0585 | 0.0928 | 90.03% | 0.0494 | 90.56% |
| halogen 0.22.1 | | | | 0.0458 | 90.07% |

Paired on the 3072 shared positions, ours minus halogen: coarse KLD +0.0036
[-0.0021, +0.0088], top-1 +0.49 pt [-0.42, +1.40]. Neither interval excludes
zero, so this is the first Qwen4 file whose quality is not measurably behind.
The two together buy more than their separate ablations summed (-0.0113 against
-0.0056 and -0.0026).

Three kernel changes keep it on the fast paths; each has a debug A/B and the
first two a parity example (`parity_oq4_slots_id8`, `parity_oq8_rows_w4s`):

- **8-bit shared entry in the routed fold.** The x-stationary slot kernels take
  the table index of one Oq8G256 entry (`id8`) beside Oq4G256 routed entries,
  so the shared expert stays in the routed launch. Needs the shared
  intermediate width to tile 256 (512 here; Flash-Next's 640 does not).
- **8-bit `mix_down` in the split read.** `gemv_oq8_rows_w4s_{1..4}`: the
  pre-rotated multi-row read at two words per 32 weights.
- **8-bit `mix_down` in the big-chunk fused read.** `gemm_oq4_bf16x_hipblaslt`
  takes the weight width; prefill at 2.7K tokens 1204 -> 1408 tok/s. Through
  this route the exact KLD is 0.0592 (0.0585 on the f32 route), the same bf16
  activation cost the 4-bit read already paid.

Plain greedy decode, six 256-token chat prompts through the daemon (harmonic
mean tok/s): previous file 60.7; this file 57.2, 51.3 with the fold off
(`HIPFIRE_QWEN4EXP_SHARED_SLOT=0`), 55.1 with the split read off
(`HIPFIRE_QWEN4EXP_HC_SPLIT=0`). Traced, the token goes from 17.45 to 17.90 ms:
the `mix_down` read 0.67 -> 1.03 ms (81 launches, 8.3 -> 12.7 us; 2 MB at
~160 GB/s, so it is paying for bytes) and the fold 1.19 -> 1.28 ms.

Served, idle machine, stock draft head, decode tok/s (wall in brackets):

| | code | proof | prose |
|---|---|---|---|
| previous file | 107.7 (101) | 98.4 (93) | 92.6 (87) |
| this file | 108.2 (101) | 93.1 (88) | 85.0 (80) |
| this file, binary without the three kernels | 65.4 (63) | 61.8 (60) | 50.4 (49) |

The replies differ between files, so per-prompt rows are not like for like;
the six-prompt daemon A/B puts drafting at 82.0 against 87.6 (1.96 against 2.02
tokens a verify). A 3-5% decode cost for quality parity, taken because the
comparison this work is for is at equal quality.

Not done: these two tensors and the earlier 8-bit `mix_up` / PLE projections
are still explicit `--tensor-format` overrides, not the family's default policy
in `hipfire-arch-qwen4exp-spec`. Flash-Next can take the `mix_down` half only.

**Caveat on every stdin-daemon number above (found 2026-12-09).** The expert
warm-up that pages all 10240 modules in and builds the 40 per-layer expert
tables is idle work: a piped session never idles, so it never runs, and a layer
gets its table only once traffic has touched at least half of its experts. In
the plain traces above four or five layers were still untabled: the shared
expert is not folded there (two 24 us `gemv_oq_compact_grouped` launches, a
separate `down`, and a host round trip for the ids that shows up as a 50-250 us
gap), about 1.1 ms of a 17.9 ms token. Both arms of each A/B paid it, so the
differences stand, but the absolute plain rates (57-61 tok/s, and the 59 set
against halogen's 70) are low by roughly 6%; the served numbers are not
affected (`expert tables built for 40 layers` at load).

### A chain-trained draft head (2026-12-09)

The pilot above, at full size: 700 greedy replies from the served model
(377K reply tokens, 481K rows captured, 35 conversations held out),
`train.py train --depth 3 --epochs 3`, 1995 steps an epoch at ~0.85 s. Held-out
agreement with the trunk at draft depth 1 / 2 / 3:

| | d1 | d2 | d3 |
|---|---|---|---|
| stock head | 0.866 | 0.520 | 0.293 |
| epoch 0 | 0.868 | 0.788 | 0.727 |
| epoch 2 | 0.869 | 0.793 | 0.738 |

That is Flash-Next's stock head (0.87 / 0.80 / 0.75), from a head that was a
one-step predictor. The first draft does not move.

**What a verify costs.** Five daemon arms (stock head, and the trained head at
four cutoffs; six 256-token chat prompts, expert tables built before the first
prompt) put the cycle at about 12.1 ms + 4.9 ms a row:

| head | cutoff | tokens / verify | rows / verify | ms / verify | hmean tok/s |
|---|---|---|---|---|---|
| stock | 0.85 | 1.96 | 2.14 | 22.6 | 86.8, 87.1, 87.6 |
| epoch 0 | 0.85 | 2.24 | 2.38 | 25.7 | 86.9 |
| epoch 0 | 0.60 | 2.39 | 2.84 | 26.3 | 90.8, 90.8, 90.3 |
| epoch 0 | 0.45 | 2.52 | 3.56 | 29.9 | 84.4 |
| epoch 0 | 0.30 | 2.75 | 4.88 | 36.1 | 76.1 |

So a drafted row pays for itself only while its chance of being reached and
accepted is above ~0.45, and a head that holds 0.85 a step is worth +4%, not
the +25% a longer chain suggests. A fixed chain of 7 with the trained head
(`HIPFIRE_QWEN4EXP_MTP_TAU=0`, 567 verifies) accepts 1.90 drafts a verify
(0.75 / 0.68 / 0.61 / 0.57 / 0.50 by depth, unconditioned on confidence);
replayed through that cost model (`scripts/experiments/fn_mtp_distill/gatesim.py`):

| stopping rule | tokens / verify | rows / verify | tok/s |
|---|---|---|---|
| fixed 1 / 2 / 3 / 7 drafts | | | 80.0 / 84.5 / 81.3 / 56.6 |
| own confidence >= 0.85 / 0.7 / 0.6 / 0.5 | 2.05 / 2.27 / 2.41 / 2.55 | 2.33 / 2.62 / 2.89 / 3.35 | 87.2 / 90.9 / 91.7 / 89.3 |
| product of confidences >= 0.6 / 0.45 / 0.3 | 2.29 / 2.43 / 2.61 | 2.62 / 2.91 / 3.40 | 91.7 / 92.3 / 90.8 |
| stop at the first miss (one wasted row) | 2.90 | 3.89 | 93.2 |
| stop before the first miss | 2.90 | 2.90 | 110 |

The trained head's confidence is calibrated (accepted fraction by confidence
decile from 0.1: 0.14, 0.26, 0.37, 0.41, 0.51, 0.68, 0.72, 0.88, 0.97), so the
plain per-draft cutoff is within 1% of the cumulative-product rule and within
2% of stopping at the first miss; the rule stays. What differs per head is the
cutoff: the stock head is over-confident at depth and peaks at 0.85, the
trained one at 0.6. The cutoff is the head's calibration, so the sidecar
carries it: `hipfire hfq meta-set <in> <out> --key mtp_draft_min_prob --value
0.6 --json`, read by `attach_mtp`; a sidecar without the key runs at 0.85 and
`HIPFIRE_QWEN4EXP_MTP_TAU` still overrides both.

The epoch-2 head, cutoff 0.6 in its metadata, quantized like the stock sidecar
(`export.py`, `hipfire-quantize --include-prefix mtp. --format oq8`): 91.7 and
92.4 on that harness against 87.4 for the stock head the same hour (0.7: 92.0,
0.5: 87.2), 2.45 tokens a verify against 1.96. Deployed as the model's
`--mtp.oq8.hfq`. Served, idle, decode tok/s (wall in brackets):

| head | code | proof | prose |
|---|---|---|---|
| stock | 108.2 (101) | 93.1 (88) | 85.0 (80) |
| chain-trained | 109.2 (102) | 107.6 (101) | 85.7 (81) |

Negative: a frequency-limited draft vocabulary, to shrink the draft step's
1-bit coarse pass (0.55 of the step's 1.95 ms). The 24.5K distinct tokens of 600
replies cover 91.1% of the held-out replies' tokens, 96.4% with the request's
own context added: the misses cost more acceptance than the pass saves.
