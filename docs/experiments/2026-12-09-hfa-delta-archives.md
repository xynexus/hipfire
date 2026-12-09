# Delta `.hfa` archives: storing a fine-tune against its base (halo, gfx1151, 128 GB), 2026-12-09

`hipfire repack --input <hf_dir> --base <base.hfa> --output <delta.hfa>` packs a
fine-tune as a patch on an existing archive. Lossless: both archives below
restore byte-identical to their HuggingFace source (`--verify`).

## Result

Base: `models--Qwen--Qwen4-35B-A3B.hfa`, 75.37 GB (113.65 GB of safetensors).

| fine-tune | source | standalone `.hfa` (est.) | delta `.hfa` | pieces identical to base | pieces stored as residuals | pack | verify |
|---|---|---|---|---|---|---|---|
| OpenUncensored/Qwen4-35B-A3B-Uncensored | 113.68 GB | ~75 GB | **6.46 GB** | 1388 (99.20 GB) | 78 (14.45 GB -> 6.43 GB, 7.1 bits/weight) | 20:52 | 17:28 |
| master-is-six/Qwen4-35B-A3B-RP-Uncensored | 113.69 GB | ~75 GB | **8.72 GB** | 1120 (91.50 GB) | 346 (22.15 GB -> 8.67 GB, 6.3 bits/weight) | 22:22 | 19:46 |

Both fine-tunes plus the base: 90.6 GB instead of ~226 GB. Peak RSS 3.2 GB.
Times are I/O-bound (source on a USB disk, ~180 MiB/s combined with the base);
the codec is single-threaded and was not the limit.

## How it works

- Tensors are matched to the base **by name**; dtype and byte length must agree.
  Shard layout may differ (OpenUncensored ships 34 shards, master-is-six 18).
- Each piece is stored as the smallest of: `ref` (bytes equal the base, nothing
  stored), `d16` (residual), `lr16` (residual behind a low-rank predictor, see
  below), or the ordinary standalone encoding.
- `d16` (`hipfire-primitives::delta16`): wrapping u16 subtraction of the raw
  elements, zigzag, Golomb-Rice with a per-256-element `k`, escape to raw 16
  bits. BF16/F16 only.
- The index records the base's file name, length and XXH3 of its index. A delta
  refuses to open against anything else. It is useless without that exact base:
  resolved as a sibling file, or `--base`.
- `HfaArchive` reads a delta in place (quantize, calibration); no restore needed.

## What the two fine-tunes changed

- **OpenUncensored**: rank-2 directional ablation `W' = W - 1.5 B B^T W` on the
  residual-stream writers of layers 8-33, 78 tensors. Its `edit.safetensors`
  (1.3 MB) replays byte-exactly on the three layer-20 tensors tested (f32
  compute, round-to-nearest-even to BF16).
- **master-is-six**: an RP fine-tune (low-rank-looking deltas on attention and
  shared-expert projections, all 40 layers) plus a symmetric rank-2 ablation on
  `experts.down_proj`, layers 4-39. 346 tensors. MTP head untouched in both.

## Low-rank predictor (`lr16`)

`repack --recode` rewrote both deltas from the delta and the base alone, and both
still verify byte-identical against the HuggingFace source.

| fine-tune | plain delta | with `lr16` | pieces re-coded | recode | verify |
|---|---|---|---|---|---|
| OpenUncensored | 6.46 GB | **0.59 GB** | 78 of 78 (6.43 GB -> 0.56 GB) | 1:48 | 15:58 |
| master-is-six | 8.72 GB | **2.83 GB** | 285 of 346 (8.67 GB -> 2.78 GB) | 5:38 | 16:49 |

Base plus both fine-tunes: 78.8 GB. Recode uses 8 threads, peak RSS 2.3 GB.

The piece stores per-matrix factors (f16) and a `delta16` residual against
`bf16(base + U V^T)`. That prediction is specified arithmetic (f32, terms added
in rank order, no FMA, round-to-nearest-even), so decode reproduces it bit for
bit. A stacked tensor `[E, m, n]` is E matrices with their own factors. The fit
is orthogonal iteration on `target - base`; the rank is chosen on sampled rows
through the real residual coder, in tiers of 8 / 32 / 128.

`delta16` also gained a zero-run block mode. Rice coding spends at least one bit
per element, which would have been the whole cost once most residuals are zero.

Bits per weight by tensor kind, factors included:

| | tensors | plain | `lr16` | rank chosen |
|---|---|---|---|---|
| OpenUncensored `experts.down_proj` | 26 (13.0 GiB) | 7.2 | 0.62 | 2 |
| OpenUncensored `out_proj` / `o_proj` | 26 | 7.4 | 0.47 | 2 |
| OpenUncensored `shared_expert.down_proj` | 26 | 7.4 | 0.67 | 2 |
| master-is-six `experts.down_proj` | 36 (18.0 GiB) | 6.3 | 1.63 | 2 |
| master-is-six `linear_attn` qkv / z / out | 90 (1.9 GiB) | 6.1-6.9 | 3.9-4.7 | 96-128 |
| master-is-six `self_attn` q / o | 20 (0.5 GiB) | — | 4.6 | 24-128 |
| master-is-six `shared_expert.*`, `k_proj`, `v_proj` | 140 (0.3 GiB) | 6.3-7.7 | 6.1-7.1 | 1-12 |

- The two ablations are exactly rank 2 and the fit lands 94-96% of
  OpenUncensored's weights exactly (layer-20 probe), 68% of master-is-six's
  experts. The misses in the first are fit noise; in the second, arithmetic we
  could not reproduce (below).
- The RP fine-tune's attention edits are only loosely low-rank: most settle at
  the 128 cap, where the factors alone cost over a bit, and still need 4 bits. The small
  512-wide projections barely move. 61 pieces (`in_proj_a/b`, one `k_proj`)
  stayed plain.
- f16 factors match f32 factors for exactness at half the bytes; bf16 factors
  cost about 0.05 bits/weight more (layer-20 probe).

Not done: `--recode` only revisits pieces stored as plain residuals, so a tensor
whose plain residual lost to its standalone encoding is not retried. A tensor
split across 1 GiB pieces is left plain.

## Failed: making master-is-six's expert edit replay exactly

The rank-2 predictor stops at ~68% exact elements on its experts. None of these moved
it: two sequential passes with BF16 rounding between (either order); all-BF16
arithmetic; rounding the projector to BF16 first; a BF16-accumulating matmul;
per-row scale; per-expert operators; higher rank; a free right factor.
Untested: the sibling `master-is-six/Qwen4-35B-A3B-Uncensored` as an
intermediate state (106 GB download). The residual is cheap enough that exact
replay is not needed.

## Found on the way (not fixed)

- `hipfire-arch-qwen4exp/src/config.rs` rejects master-is-six's `config.json`:
  it refuses `indexed_attention`, and reads `partial_rotary_factor` only at top
  level (the repo has it under `rope_parameters`), so the mrope check fails.
- OpenUncensored's `edit.safetensors` sits beside the shards and would match a
  `*.safetensors` glob. Untested.
