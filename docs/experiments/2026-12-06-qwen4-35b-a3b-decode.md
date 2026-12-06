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
