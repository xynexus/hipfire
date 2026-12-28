# Qwen4-35B-A3B long-context retrieval: KVarN-8 vs KVarN-4 vs f32 (2026-12-28)

**System:** halo, Strix Halo gfx1151, 128 GB UMA. Served model
`Qwen4-35B-A3B--oq4` (MTP k=7, jinja chat), via the hipfire service.
**Test:** `benchmarks/longctx/fedreg/` prose needle-in-a-haystack over Federal
Register Rules and Proposed Rules from 2026-12-10..27 (after the model's
training). Case md5s: `benchmarks/longctx/fedreg/MD5SUMS`. Temperature 0,
thinking off, 256 max tokens. Raw per-case results: `qwen4-kvarn-longctx-20261228/`.

`kv_cache` covers the 10 QSA full-attention layers. KVarN applies to K only
(128-token tiles, f32 window for the open tile). V is always Q8_0. The size
names are nominal: at the measured 4.38 characters per token, "920k" came out
at 780K tokens.

## Result

On the fixed build, 8-bit and 4-bit KVarN both retrieve as well as the f32
reference out to 780K tokens. **No KVarN accuracy defect was found.** The
corruption first seen at 32K was a sparse-attention indexer bug that affects
every KV mode.

| mode (limit) | cases correct | needles correct | misses |
|---|---|---|---|
| kvarn8 (1M) | 18/18 | 70/70 | none |
| kvarn4 (1M) | 17/18 | 65/70 | five_128k: 5 key errors, did not reproduce |
| f32 (131K) | 11/11 scored | 47/47 | none |

Sizes covered per mode: 32K, 128K, 250K, 500K and 780K tokens, one single-needle
and one five-needle case each, plus eight five-needle 128K variants. Each variant
starts the haystack at a different place in the corpus and rotates which code
belongs to which track. f32 ran only up to 128K (see below).

**4-bit's one miss:** in five_128k it returned all five codes exactly, each
under the previous track (a key error, not value corruption). Variant v0 is
byte-identical to that case, and on rerun the same mode got it 5/5 correct. So
the output is not deterministic run to run on this path, and that miss was a
borderline flip. Its origin was not pinned down; candidates are atomics in the
prefill kernels and expert-cache state.

**Not scored:**
- f32 five_128k_v2: 132K tokens is over the f32 run's 131,072-token limit.

## Bugs found and fixed

1. **Indexer RoPE rotated the whole indexer head** (13fa183d6). The checkpoint
   has `head_dim` 256 and `partial_rotary_factor` 0.25, so `rotary_dim` is 64.
   The reference indexer reuses the trunk's 64-wide cos/sin: dims 0..63 rotate in
   pairs (i, i+32), and dims 64..127 carry position-free content. All four GPU
   indexer RoPE calls passed n_rot = basis = 128.
   - Invisible below 2,051 visible tokens, where every block is selected.
   - Past that, block scoring was wrong. Before the fix, kvarn8 at 32K scored
     0/1 and 0/5, returning fragments blended across needles
     ("mauve-velocitator-7741"; "amber-marlin-8857" for amber-lynx-3108).
   - The parity example had copied the GPU convention, and its fixture had no
     partial rotary factor, so it agreed with the bug. It now uses 0.25.
   - Flash-Next 180B has the same geometry and gets the same fix.

2. **Batched QSA prefill stopped at 48K tokens** (ebb5b1a40). The selection
   kernel kept block scores in LDS and its mask in a 512-word LDS array. Longer
   prefixes fell back to per-row select/attend with a host sync per row per
   layer: 881 s to prefill 115K tokens.
   - The kernel now spills scores, and the mask once wider than 512 words, to
     global memory.
   - The dispatch groups rows so the score buffer stays under 256 MiB.
   - Speed: 115K tokens in 51 s (17× faster), 440K in 368 s, 780K in about
     1,030 s.
   - The answers are the same as on the slow path: kvarn8 128K was correct on
     both.
   - `parity_qsa_select_long` was added to `tests/qwen4exp-gate.sh`.

## KVarN vs the paper (arXiv 2606.03458), read-only audit

- **Matches the paper:** K quantized per channel across each 128-token tile;
  asymmetric per-row rounding; log-domain Sinkhorn with the reference's clamps
  (log-scale [-0.3, 10], std clip 1e-3); fp16 aux scales; Hadamard after RoPE,
  with queries rotated the same way.
- **Differs from the paper:**
  - No fp16 attention-sink tokens. The paper keeps S=128 tokens in fp16; the
    authors' vLLM config declares `sink_tokens=128` but no code reads it.
  - The recent window is the open tile (0–127 tokens), not R=128.
  - 10 Sinkhorn iterations, not 8.
  - V is Q8_0 rather than KVarN.
  - None of these showed up as a loss in this test.

## Memory (GTT, MiB)

| mode, limit | after load | after warm-up |
|---|---|---|
| kvarn8, 1M | 40,500–40,800 | 61,500–66,500 |
| kvarn4, 1M | 37,500–37,800 | 63,700 |
| f32, 131K | 42,000 | 62,800 |
| kvarn8, 256K (earlier, pre-fix) | 18,900 | 50,800 |

- **After load is the clean comparison.** 4-bit K saves about 3 GB at a 1M
  limit (expected: 4 bits × 10 layers × 2 heads × 256 dims × 1M tokens ≈ 2.6 GB,
  plus scales).
- **The warm-up and per-request figures** also include expert-cache paging,
  which varies from run to run.
- **Requests grow GTT with context:** +19 GB at 440K and +33 GB at 780K, until
  a restart. The pool caps what it caches, so this is live state, not caching.
- **780K tokens is at the edge of 128 GB.**
  - kvarn4 five_920k finished its prefill. Then saving the prefix checkpoint
    (a copy of the whole KV state) was refused: a 424 MB `hipMalloc` would
    have left 1.66 GB free, under the 2 GB headroom.
  - heatguard went to LOW and the request returned an error.
  - The same case passed on kvarn8 earlier, and on kvarn4 when rerun alone
    from a fresh restart (5/5, 1,036 s). That rerun is the kvarn4 five_920k
    row counted above.
- **f32 at a 512K limit** drove heatguard to LOW at load (about 25 GB free), so
  f32 ran at a 131K limit.

## Method notes

- Each mode change edits `model_overrides["Qwen4-35B-A3B--oq4"]`, waits for
  two quiet minutes with no traffic, restarts the service, loads, and warms up.
  The config was restored and checked byte-equal to its backup afterwards.
- Scoring per key:
  - `correct`;
  - `key_error`: another key's exact value;
  - `value_error`: shares parts with some needle's value but is none of them;
  - `invented`;
  - `missing`.

## Qwen3.8-Flash-Next-180B (2026-12-29)

The same test on `Qwen3.8-Flash-Next-180B--oq4.5` (qwen4_exp, 48 layers with 12
full-attention, MTP k=7), on the fixed build. Flash-Next declares 262,144 tokens
of context, so it ran 32K, 128K and 250K (219K tokens) plus the eight 128K
variants, at the default 262K limit. Its 4-bit artifact was built on 2026-12-15
from the already-served base model, which predates the corpus window. Raw
results: `qwen4-kvarn-longctx-20261228/flashnext/`.

| mode | cases correct | needles correct |
|---|---|---|
| kvarn8 | 14/14 | 58/58 |
| kvarn4 | 14/14 | 58/58 |
| f32 | not run (see below) | |

- **Time:** ~95 s per 128K case and ~197 s at 219K, about twice Qwen4's.
- **Memory:**
  - The routed experts are all resident (62.2 GiB expert cache); the 102 GB
    n-gram table stays on disk.
  - GTT just after load: 30.2 GB (kvarn8) vs 29.3 GB (kvarn4).
  - Long requests took GTT to ~105 GB at peak; available memory never fell below
    20 GB.
  - heatguard went to LOW once on PSI with 59 GB available, during the first
    cold paging.
  - Only 0.2 GiB of the model file was in page cache mid-test, so the n-gram row
    reads are not what fills memory.
- **f32 does not fit beside Flash-Next.** At a 131K limit its first 32K request
  took GTT from 70 to 107 GB, heatguard went to LOW, and the request failed. The
  f32 path is unoptimised and was never meant for production. Since both KVarN
  modes were perfect, no control was needed to separate model errors from KV
  errors, so the stage was stopped.
