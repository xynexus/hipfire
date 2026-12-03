# Qwen3.8-Flash-Next: decode and prefill were launch-bound, not bandwidth-bound

2026-12-03, halo (Strix Halo, gfx1151, 128 GB UMA), `Qwen3.8-Flash-Next-180B--oq4`,
`kv_cache=kvarn8`, experts fully resident (`perf/qwen4exp-expert-fit`, whole
table, 58.6 GiB). Branch `exp/overnight-qwen38` (deploy/halo + the 27B prefill
work + expert-fit). Warm numbers are a second request after the experts paged in.

## Where the time went

rocprofv3 of a 743-token prompt + 64 decode tokens:

- **Prefill: 714K kernel launches**, GPU busy 6.3 of 8.7 s. The "batched" prefill
  still ran per token row for the gated-residual (hyper-connection) norm, input
  map and inject, the router softmax/top-k, the shared-expert gate and the QSA
  query split; the routed MoE ran gather -> rotate -> convert -> GEMM -> SwiGLU ->
  rotate -> quantize -> GEMM -> scatter per expert (~10 launches x 512 experts x
  48 layers); and QSA attention ran pool + score + top-k + select + a host sync
  for the selected count + gather + attend per row per layer.
- **Decode: ~5,000 launches per token**, 69 ms/token with the GPU 75% busy. Each
  of the 10 routed experts was its own rotate + GEMV + SwiGLU + rotate + GEMV +
  accumulate. Between each layer's top-k download and its next launch sat ~170 us
  of CPU: the pager's expert LRU was a `VecDeque` searched with `position()` per
  hit, and with the whole 24,576-module table resident that was 480 linear scans
  per token.

The dense 8-bit GEMVs already run at ~255 GB/s; the bandwidth ceiling for a decode
token (5.45 GB) is ~22 ms.

## Changes

| change | where |
|---|---|
| O(log n) expert-module LRU (stamp per key + `BTreeMap`; same eviction order) | `weight_pager.rs` |
| all routed experts in one launch per projection at decode (`gemv_moe_slots.hip`, expert pointers as kernel args, 8 rows/WG; bit-identical per expert) | `moe_gpu.rs` |
| G128 compact down specialised for its 4-byte side record (one 16-bit nibble load + one 32-bit side load per group) | `gemv_moe_slots.hip` |
| gated-residual `block_inject` (F16 [4, 10240], 96/token) on a 256-thread-per-row GEMV instead of the 16-row WMMA tile | `hc_gpu.rs` |
| per-row prefill kernels take the row from a spare grid dimension (one launch per chunk) | `hc_*`, `moe_softmax_topk`, `moe_shared_gate`, `qsa_split_query_gate` |
| grouped routed-MoE prefill: rows sorted by expert, ONE WMMA launch for gate_up and ONE for down over a per-16-row tile table of expert pointers, one combine | `gemm_moe_tiles_f16_wmma.hip`, `prefill_gpu.rs` |
| QSA prefill attention: one causal WMMA attention over the gathered prefix with each row's block selection as a bitmask; selection for all rows in one launch (`qsa_select_rows.hip`) | `prefill_gpu.rs` |
| QSA cache writes a 128-token segment at a time; indexer keys in one launch | `attn_gpu.rs` |
| prefill chunk 512 -> 2048 | `serving.rs` |

Switches: `HIPFIRE_QWEN4EXP_MOE_SLOTS=0`, `HIPFIRE_QWEN4EXP_MOE_GROUPED=0`,
`HIPFIRE_QWEN4EXP_QSA_DENSE=0`, `HIPFIRE_QWEN4EXP_QSA_BATCHED_WRITE=0`,
`HIPFIRE_QWEN4EXP_PREFILL_CHUNK=<rows>`.

## Second pass (same night): what the profile showed once launches were gone

| change | where | effect (4,585-token prompt unless noted) |
|---|---|---|
| QSA prefill attention: `attention_qsa_prefill_wmma`, 64 rows x 1 head per 4-wave workgroup, Q in LDS, K/V f16 staged once per 16-key tile, causal + selection mask, tile skip | `attention_qsa_prefill_wmma.hip` | attention 6.73 -> 0.49 s |
| dense Oq8G256 / Oq4G256 (A16) prefill GEMMs: expand to bf16, hipBLASLt | `weights.rs`, `hipblaslt.rs` | dense 8-bit 4.43 -> ~1.2 s |
| chunked WMMA DeltaNet (the 27B kernel; same 48/16-head d=128 geometry) | `prefill_gpu.rs` | GDN 0.5 -> ~0.07 s |
| n-gram PLE rows: `POSIX_FADV_WILLNEED` for every row before the preads | `ngram_rows.rs`, `hfq.rs` | 1.58 s of GPU-idle host time per prefill gone (rows came off NVMe one blocking pread at a time) |
| grouped MoE GEMMs: 8 waves (128 weight rows) per workgroup share the token tile through LDS | `gemm_moe_tiles_f16_wmma.hip` | gate_up 2.18 -> 1.13 s, down 1.33 -> 0.95 s |
| Opus dense + DFlash drafter routes from 256 rows (compact route keeps 1024) | `hipblaslt.rs` | 743-token prefill 2.08 -> 1.45 s |
| decode slot GEMVs: global (not flat) loads, every row's loads before any math, overlay patched by integer mask from registers (was a load inside a divergent branch) | `gemv_moe_slots.hip` | down 91 -> 49 us/layer, gate_up 87 -> 81 us |
| one FWHT rotation for projections sharing an input (`weight_gemv_shared_x`) | `weights.rs` | 495 -> 339 rotations/token |
| QSA decode `pos`/visible list from a device iota (two uploads per layer gone); GDN a/b straight into alpha/beta; inject gate folded into the residual inject; top-k ids + weights in one buffer | `attn_gpu.rs`, `gdn.rs`, `hc_gpu.rs`, `moe_gpu.rs` | ~170 fewer launches/token |
| register-resident one-token DeltaNet step (also Qwen3.5/3.8 dense) | `gated_delta_net.hip` | bit-identical; 27B AR decode 14.6 -> 14.9 tok/s |
| cold experts of a prefill layer hinted (`WILLNEED`) before the page-in loop | `weight_pager.rs` | cold prefill ~1-2 s faster |

## Third pass (afternoon): MTP, launch gaps, a 4-bit trunk

- **MTP was broken, not just slow.** Since #506 the GDN verify kernel records a
  delta tape, and qwen4exp's `Row0Checkpoint` still restored "slot 0" as a full
  state: every rejected draft corrupted the DeltaNet state (the fixture's
  `all-miss` failure; the 180B derailed into word salad after ~200 characters
  with `mtp_mode=on`). Fixed by replaying one step of the tape from the
  pre-verify state.
- **MTP verify on small-batch kernels.** The 2-row verify ran the prefill
  GEMMs (2.08 decode steps per verify). `gemv_rows.hip` (Opus 8/4-bit and Q8_0,
  <= 8 rows, weights read once) plus decode's MoE per row: MTP 30.0 / 30.7 /
  28.9 tok/s against plain 26.4 (+15%), mean 1.78 tokens per verify. Still opt-in.
- **hipGraph replay of decode segments did nothing.** The 14 position-independent
  runs between QSA mixers (and the n-gram layer) were captured once and
  replayed, bit-identical output, all 48 expert tables built: 26.04 tok/s
  against 26.59 direct. The ~6 ms of inter-kernel idle per token is not host
  launch overhead that a graph removes; fewer kernels (fusion) is what is left.
  Patch kept out of tree. Note for benches: the MoE device tables only build
  once a layer's experts are warm, so a stdin-batched daemon run with
  `expert_warmup` off measures the host round-trip path.
- **A 4-bit dense trunk is +12.6% decode but loses too much quality as RTN.**
  Requantized from the source archive with `--tensor-format ... --copy-untargeted`
  (q/k/v/o of attention: q only; o_proj and k/v kept 8-bit):

  | dense trunk | decode | KLD wt2 | top-1 wt2 | KLD code | top-1 code |
  |---|---|---|---|---|---|
  | Oq8 (deployed) | 26.6 | 0.0881 | 89.7% | 0.0795 | 92.4% |
  | oq4 RTN | 29.9 | 0.1367 | 87.4% | 0.1376 | 90.3% |
  | oq4.25 (int4 + int8 overlays) | | 0.1230 | 87.9% | 0.1169 | 90.9% |

  The calibration package holds imatrix vectors only (no GDN Hessians:
  `capture_map` skips the 8-bit GDN projections by design), so `oq4++`
  silently skips LDLQ, and `oq4+` via `--tensor-format` wrote plain OQ4G256.
  With GDN Hessians captured (`HIPFIRE_CALIB_SET=gdn`, 65,536 real tokens of
  the multilingual calib corpus, 604 s), converting only in_proj_qkv and
  in_proj_z (1.5 of the 2.7 GB of 8-bit dense read per token):

  | in_proj_qkv + in_proj_z | decode | KLD wt2 | top-1 wt2 | KLD code | top-1 code |
  |---|---|---|---|---|---|
  | oq4.25 RTN | 28.4 (+7%) | 0.0988 | 89.06% | 0.0959 | 91.27% |
  | oq4++ (LDLQ) | | 0.1012 | 88.91% | 0.0935 | 91.58% |
  | oq4++ + AWQ | | 0.4330 | 77.0% | 0.4813 | 82.3% |

  LDLQ buys nothing over outlier overlays here, and AWQ breaks the model: the
  quantizer smooths the weights but qwen4exp's GDN path never divides the
  activations by the scales. A 4-bit trunk is a +7..13% speed / +12..55% KLD
  trade, not a free win; not adopted.

## Results

Warm = second request after the experts paged in; decode greedy.

| | start of night | after first pass | now |
|---|---|---|---|
| prefill, 4,585 tokens, warm | 46.3 s (99 tok/s) | 21.9 s (210 tok/s) | 7.8 s (589 tok/s) |
| prefill, 4,585 tokens, cold | 73.9 s | 45.2 s | 30.3 s |
| prefill, 743 tokens, warm | 8.19 s | 2.74 s | 1.45 s (513 tok/s) |
| decode at 4.5K context | | 21.0 tok/s | 25.3 tok/s |
| decode, 64 tokens after a 743-token prompt | 13.9 tok/s | 17.5 tok/s | 24.3 tok/s |
| 8K held-out PPL scoring wall | 144 s | 86 s | 51 s |

Quality, held-out wikitext (`perplexity_qwen4exp`, kvarn8): 2K 4.1700, 8K 3.7284
(first pass 4.1814 / 3.7418; the per-row QSA reference 4.1787 / 3.7358). Every
decode-only change above is greedy-token identical; the LDS MoE kernels reproduce
the PPL exactly.

Qwen3.8-27B (`--oq4.25++`, kvarn4) from the shared changes: AR decode at 4.5K
14.6 -> 14.9 tok/s (DeltaNet step); DFlash2 decode at 4.5K context 30.1 -> 36.2
tok/s and at ~700-token prompts 32.5 -> 36.7 tok/s (the drafter's pass over the
prompt ran on a W4A8 dp4a GEMM at ~19 ms a call, ~1.3 s per 4.5K request billed
to decode). 27B prefill (9.0 s at 4.5K) is ~60% hipBLASLt at ~45 TFLOPS and its
AR decode GEMVs run at ~238 GB/s: neither has a cheap lever left.

## Expert warm-up (`expert_warmup`, default on)

A cold 4.5K prefill spent ~22 s of its 30 s paging experts. The daemon now
pages the table in while idle (64 modules per slice, never evicting), so the
first long request after a load prefills in 9.4 s (vs 30.3 s cold, 7.8 s
warm). The whole table is resident ~40 s after load.

The first version filled the table flat out (~1.5 GB/s) and the service lost
the model twice: pinning ~58 GiB of GTT forced page-cache reclaim inside the
daemon's allocations, memory PSI `full` avg10 reached 25%, and heatguard's
memory guard unloaded the model. Dropping each warmed module's file range
from the page cache (`POSIX_FADV_DONTNEED`), with a 2 s pause after any step
whose PSI stall exceeds 2% of its wall time, kept PSI under 0.6% at the same
~40 s fill. This was the first deploy with the whole-table expert cache:
before it the service ran the 8 GiB LRU. A cold long prefill that pages the
table in on demand reads through the page cache the same way and may still
trip the guard; the warm-up keeps the first requests from having to.

## Things that went wrong on the way (kept so nobody repeats them)

- The batched QSA attention first gave **8K PPL 5.07** (per-row 3.74) while 2K
  matched: the shared `attention_dflash_wmma_f32` online softmax computes
  `exp(m_old - m_new)` with no guard, which is NaN when a row's running max is
  still -inf. Causal-only callers never hit it (every row sees key 0); a selection
  mask leaves rows with no admitted key in their first tiles. The QSA variant
  (built from the same source by text substitution) guards it. Bisected with a
  per-row vs batched selection cross-check (masks were identical) and a run with
  the mask dropped (PPL back to 3.76).
- First grouped gate_up WMMA was 2.3x SLOWER than the per-expert GEMMs it
  replaced (1.40 vs 0.62 s): one accumulator, 160 dependent WMMAs per wave. Two
  accumulators and paired k-tile loads: 0.76 s.
- The first compact-down specialisation assumed 3 overlay entries per group; the
  model has 1 (68-byte blocks), so it never engaged. Measure the layout.

- Two attempts to cut the grouped gate_up's L2 traffic with more work per
  WAVE were slower: 4 weight-row tiles per wave (2.57 vs 2.18 s, 214 VGPRs) and
  2 token tiles per wave (2.31 s). Sharing across WAVES through LDS was the fix.
  Token-tile reuse inside one wave did pay for the compact down (1.63 -> 1.29 s),
  whose dequant costs more.
- Rows-per-wave alone did nothing for the decode down GEMV (91 us either way):
  the ISA showed FLAT loads (the weight pointer comes out of the device table)
  and a load of x[idx] inside a divergent branch, a full memory wait per
  row x group. Read the ISA before restructuring.
- Fusing the HC read (scaled silu -> Q8_0 mix_up GEMV -> sigmoid -> collapse)
  into one kernel saved 4 launches per read and lost: ~40 us per call against
  ~25 us for the plain GEMV, decode 24.2 vs 24.7 tok/s.
- A short-K (K = 320) Q8_0 GEMV with all loads issued up front was +1% decode
  but not bit-identical (FMA contraction differs). Dropped rather than buy a
  decode quality check for 1%.
- Removing the per-QSA-layer download of the selected-slot count (gather and
  split-K attention sized by a host bound, clamped to the device count) gave
  identical tokens and no measurable speed. Dropped.
- The DFlash drafter route changes drafter numerics: the 27B's 256-token
  output flips one near-tie (tau and cycle count unchanged). DFlash output was
  already not AR-exact (both diverge from AR greedy at char 353).
- The fused-HC and drafter experiments each needed a same-binary A/B: a
  baseline taken before an unrelated numeric change (the 256-row route floor)
  showed a "difference" that was not theirs.

## Not fixed (pre-existing on deploy/halo)

- `tests/qwen4exp-gate.sh` MTP `all-miss` fixture fails (`step 2 argmax 1770 !=
  reference 2115`) on deploy/halo with its own fixture, unchanged by this work.
  MTP is opt-in for this family (`mtp_mode=auto` does not attach it).
- `perf/qwen4exp-expert-fit` turns ROCr's fragment allocator off in `Gpu::init`;
  that exposes an out-of-bounds read in minimax's
  `gemv_hfq6g256_moe_gate_up_k8_indexed` (tiny-state `minimax/mq6` cell faults;
  `HSA_DISABLE_FRAGMENT_ALLOCATOR=0` passes). The 4 MiB fragment rounding was
  hiding it.

## Next

- Decode (~40 ms/token at 4.5K): ~6 ms is inter-kernel gaps across ~2,000
  launches; the dense 8-bit GEMVs read at ~222 GB/s (12.2 ms), routed experts at
  ~170-210 GB/s. HC mix_up (Q8_0, K = 320) is the worst GEMV at ~136 GB/s.
- Prefill: rotation + bf16 conversion run once per projection even where
  projections share an input (GDN qkv/z/a/b, QSA q/k/v/indexer): ~0.2 s.
- 27B DFlash: `attention_dflash_wmma_f32` falls back to the scalar kernel on
  gfx1151 ("not launch-stable on RDNA3.5"); ~6 ms of a ~133 ms cycle at 4.5K.
