# Flash-Next: self-distilling the MTP draft head (negative result)

2026-12-04, gfx1151 (Strix Halo, 128 GB UMA). Qwen3.8-Flash-Next-180B oq4, MTP
spec decode with the confidence-gated chain (tau 0.85, cap 7).

## Question

halogen's Flash-Next drafter is the same architecture as the native MTP head
(one QSA layer + MoE + hyper-connections), retrained. Our served chain accepts
the first draft 77% of the time, so a better head looked like the largest
lossless decode lever. Does self-distillation on the trunk's own outputs help?

## Setup

Scripts: `scripts/experiments/fn_mtp_distill/` (Python, experiment only).

- Data: 250 tulu-3-sft prompts (code, math, chat, multilingual, instruction
  following; no safety-training subsets), greedy replies from the served model
  (`gen.py`), 20% with reasoning on. Each conversation is prefilled once by the
  daemon (`mkcap.py`); `HIPFIRE_QWEN4EXP_MTP_DUMP=<file>` makes
  `mtp_prefill_rows` append the token ids and the trunk's final wide stream
  (bf16) the head reads. ~120K rows, 2.6 GB.
- Weights: BF16 head, embeddings, `lm_head` and the trunk's final mixer pulled
  from the source `.hfa` with `hipfire-quant-format`'s `hfa_extract` example.
- `head.py`: torch port of `mtp.rs`/`hc.rs`/`attn.rs`/`moe.rs`. QSA is dense
  below the indexer budget (2048), so contexts there are exact. Chained depths
  use the EAGLE-3 training-time-test mask: depth d at anchor a sees the
  trunk-fed keys 0..a plus its own chain's entries.
- Teacher at row i: `lm_head(trunk mixer read(wide[i]))`, recomputed from the
  dump. Loss: KL(teacher || head), optionally + CE on the teacher's top-1.
- Packaging: `export.py` -> HF-named BF16 safetensors -> `hipfire-quantize
  --include-prefix mtp. --format oq8`, the shipped sidecar's route (same 1053
  tensors and quant types).

## Results

Port check: base head top-1 agreement with the trunk = 0.79 (all rows) against
0.77 served first-draft acceptance. The port is faithful.

| run | rows scored | d1 | d2 | d3 |
|---|---|---|---|---|
| base | tulu all rows | 0.790 | 0.719 | 0.687 |
| 95 conv, all-row loss, 1 ep | tulu all rows | 0.881 | 0.830 | 0.783 |
| base | tulu reply rows | 0.895 | 0.823 | 0.786 |
| same all-row run | tulu reply rows | 0.893 | 0.824 | 0.778 |
| base | bench reply rows | 0.822 | 0.764 | 0.723 |
| 95 conv, reply-only loss, 2 ep | bench reply rows | 0.816 | 0.761 | 0.723 |
| base | 250-conv held-out reply rows | 0.871 | 0.802 | 0.750 |
| 250 conv, reply-only, KL+CE, 1 ep | same | 0.868 | 0.783 | 0.724 |

Served A/B of the all-row head (same binary, six prompts): hmean 40.8 -> 39.2
tok/s, first-draft acceptance 0.77 -> 0.75.

## Why

- **Trap:** a loss over prompt rows inflates the metric. The head learns to
  predict the USER's text, which serving never drafts. Score reply rows only.
- On reply rows the native head is already close to its ceiling. Of its
  misses, ~80% fall where the trunk's own top-1 probability is below 0.7
  (inherent ambiguity); misses where the trunk is >= 90% sure are 5-7% of the
  total. A perfect head on the confident rows lifts d1 by ~5 points at most.
- The served 0.77 vs offline 0.82 gap is sampling bias, not a serving bug:
  cycles start right after a miss, which is where the head is weakest.
- Chained steps reading the trunk's (stale) stream instead of the head's own
  output stream: hmean 40.8 -> 34.2. The head's own stream is right.

## Where Flash-Next decode time actually goes (same session)

- A 2-row verify + draft costs 54 ms against 39.6 ms for a serial token; each
  extra row costs ~6-9 ms, almost all routed-expert reads.
- Consecutive tokens share experts: distinct/slots = 0.80 over 2 tokens, 0.66
  over 4, 0.53 over 8. Deduplicating expert reads across verify rows is worth
  ~4% at 2 rows and ~14% at 8 rows (the slot kernels already get part of it
  from cache: 275-287 GB/s nominal against a 256 GB/s peak).
- The trunk's 8-bit GEMVs are 12.2 of 39.6 ms per serial token. A 4-bit trunk
  remains the largest lever, and needs calibrated experts to keep quality.
