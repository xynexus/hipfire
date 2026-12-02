# Work list: spec-decode, halogen gap, serving loose ends (2026-12-01)

Box: halo (gfx1151, Strix Halo, 128 GB). Source: the 2026-12-01 session
(halogen comparison, drafter investigation, checkpoint rollback, DMTP probe).
Evidence: `docs/experiments/2026-12-01-halogen-vs-hipfire.md`.

## In progress

1. **Verify kernel at short batch.** Profiled (rocprofv3, 27B DFlash2 B=8): the
   verify GEMVs are 72.8 ms of a ~101 ms cycle vs 59.8 ms for the same sweep at
   N=1. Per shape: gate/up, DeltaNet qkv/z, lm_head, FA q are within ~7% of
   decode; the gap is the M=5120 matrices (+6.4 ms/cycle).
   - NEGATIVE, branch `perf/multicol-splitk` (local): split-K for the wide
     multicol at B=8 lifts out-proj 72->81% / 47->67% of 233 GB/s in the
     microbench but measures flat end to end. B=16 is 44-69% on every shape:
     a separate limit, open.
   - Most of the DeltaNet out_proj gap was NOT the kernel: it runs 140-180 us
     in verify vs 80-100 with checkpoint rollback off, i.e. it eats the
     write-back of the checkpoint snapshots (item 2).
2. **Checkpoint snapshots -> delta tape.** Per-token 3 MB states cost 1.15 GB of
   writes per cycle (~6 ms: the GDN kernel 58 -> 125 us/layer plus the out_proj
   slowdown). Branch `perf/dflash-delta-checkpoint` (on #503) records each
   token's rank-1 factors (delta, k, alpha; ~19 MB/cycle) and replays them
   from the pre-verify snapshot. DONE, PR #506 (stacked on #503): +8.2%
   (46.07 -> 49.83 tok/s), token streams identical.
3. **Batch the DeltaNet state copies.** MEASURED, NOT WORTH IT: after #506 the
   census (`HIPFIRE_COPY_REPORT=1`, now printed by `dflash_spec_demo`) is ~290
   copies/cycle, ~1.8 ms GPU of a ~94 ms cycle; host time in the "blocking"
   D2D copies is 0.65 ms/cycle (hipMemcpy D2D returns in ~2.5 us here, so the
   host round-trip premise is false). The one large piece, the pre-verify
   3 MB/layer state save (1.4 ms), can only go if verify is GUARANTEED to take
   the tape-writing GDN path, which is known only after verify. Ceiling ~2%.
4. **Halogen Flash-Next local run.** DONE: 92/92/60 tok/s drafting, 40 serial,
   1,910-2,056 prefill, matching the published figures.

## Fixed along the way

- **tiny-quant-gate failing on master (PR #504).** `qwen3_5_moe oq8` was seed
  noise (same artifacts 0.0014-0.0194 across probe seeds; bd47764bd itself now
  scores the "regressed" value), re-recorded with rel_tol 1.0;
  `qwen3_5_moe_indexed oq8++` was a stale (better) baseline.
- **DFlash non-deterministic run to run (PR #505).** KVarN WMMA attention
  stored `0 * undef` V for dead tokens; 1-ulp flips on short-prompt prefill
  flipped drafts. Now AR / replay / checkpoint are all repeatable.
- **f64 oracle + checkpoint rollback** restored unwritten memory (the oracle
  kernel ignores the checkpoint pointer but the slots were marked written).
  Guarded in `perf/dflash-delta-checkpoint`.

## Done 2026-12-02

5. Merged #489, #503, #506, #504, #505 to master; deploy/halo merged master.
   **27B DFlash2 unparked**: `model_overrides["Qwen3.8-27B--oq4.25++"].dflash_draft`
   points at `~/.hipfire/drafts/Qwen3.8-27B--dflash2.oq4+.hfq` (discovery only
   matches `--dflash.<quant>`). Through the server: 34.6 / 44.1 / 24.7 tok/s
   code / proof / prose vs 14.1-14.5 plain. Daemon task mix: decode 32.4-66.4,
   mean 49.8 (= the demo).
6. (merged above)
7. **DFlash1 retired**: renamed `...--dflash.oq4+.hfq.retired-dflash2-is-faster`.
- **PR #507**: the systemd service's PATH has no /opt/rocm/bin, so the kernel
  compiler saw "hipcc unavailable" and loaded all 52 kernel blobs
  UNVALIDATED (a kernel edit would be served stale). hipcc is now found via
  $ROCM_PATH and /opt/rocm too.
- **PR #508**: item 10 below, fixed.

## Ready, needs an operator decision

8. Carried over: serve Flash-Next gateup8 vs oq4; PRs for the expert-fit branch
   (f5ca9414b), `--mix-promote`, the kldref importer (uncommitted on
   deploy/halo); KLD-floor probe; `merged/` cleanup.
9. (halogen docs committed with this file.)

## Known bugs / investigations

10. **`ngram_spec` hurts on top of a drafter.** FIXED, PR #508: n-gram drafts
   only when no drafter is loaded (its schema already said "drafter-free");
   DFlash2 alone == DFlash2 + ngram_spec within 0.1 tok/s on all 9 tasks.
11. **MTP spec path**: verify not on the fast batched path (106 ms for 2 pos),
    replays every cycle, chaining past k=1 adds nothing (tau ~2.0); the 27B
    `.hfq` drops the MTP tensors at quantize.
12. **Drafted output != AR** from token ~38 on the 27B, for every block size
    and both rollback paths: batch-size-dependent near-tie in verify.
13. **Serving nondeterminism**: identical greedy requests diverge (token 67) in
    the daemon with spec decode on.
14. **Webui error** at max_tokens 8192 + reasoning: waiting on the error text /
    model from the user.
15. `timings.ttft_ms` mis-scaled for Flash-Next; `/v1/models` takes ~5.4 s.
16. (Withdrawn: `dflash_spec_demo` does run the wide multicol; the profile's
    `_w8` entries are the wide kernel, the narrow ones are `_b8`.)

## Larger gaps to halogen (not started)

17. **Prefill**: 27B 387 vs 605 tok/s (halogen W4A4 int4 GEMM over a separate
    int4 trunk); Flash-Next 66 vs ~1,980 tok/s.
18. **Flash-Next decode**: 9.0-9.6 vs 41 tok/s serial; experts paged through an
    8 GiB LRU vs all resident (expert-fit branch: ~1.7x).

## Closed this session

- Caddy HTTPS front for hipfire (internal CA).
- Checkpoint rollback works and engages in serving (PR #503).
- DMTP: no training-free version worth building (stock DFlash2 slot-1 hit 85%
  ~= MTP 87.5%; perfect-T1 oracle <= +11% tau). Checkpoints exist only for
  Qwen3.6-27B and Qwen3.8-next-120b.
- Drafter benches are not prefill-dominated (prefill <= 0.44 s, reported
  separately); verify (a small-batch forward) is.
