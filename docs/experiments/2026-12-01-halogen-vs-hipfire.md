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
