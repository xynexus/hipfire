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

## Results

| | before | after |
|---|---|---|
| decode, 64 tokens after a 743-token prompt | 13.9 tok/s | 17.5 tok/s |
| prefill, 743 tokens, warm | 8.19 s (91 tok/s) | 2.74 s (272 tok/s) |
| prefill, 4,585 tokens (real text), warm | 46.3 s (99 tok/s) | 21.9 s (210 tok/s) |
| prefill, 4,585 tokens, cold (experts paging in from NVMe) | 73.9 s | 45.2 s |
| 8K held-out PPL scoring wall | 144 s | 86 s |

Quality, held-out wikitext (`perplexity_qwen4exp`, kvarn8): 2K 4.1814 vs 4.1787
with the per-row QSA path, 4K 3.5078 vs 3.5176 (all old paths), 8K 3.7418 vs
3.7358 (per-row QSA). Decode greedy tokens identical to the per-expert loop.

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

- Decode: the per-layer top-k download is still a host sync (~4 ms/token). With
  the whole expert table resident, a device pointer table would let the slot
  GEMVs read the expert ids on the GPU.
- Prefill: dense 8-bit GEMMs (0.82 s at 743 tokens) and the grouped MoE (1.3 s)
  are now the bulk; the down kernel spends VALU on per-k-tile overlay patching.
