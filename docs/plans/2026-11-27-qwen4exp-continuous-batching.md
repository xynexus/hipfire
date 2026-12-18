# Qwen3.8-Flash-Next (arch 26): continuous batching — plan

**Status:** scoped 2026-11-27, nothing built. Stacked on #495 (batched prefill)
and #496 (MTP); #497 (device repack) is independent. State box: halo gfx1151,
128 GB UMA, `Qwen3.8-Flash-Next-180B--oq4.hfq`, experts paged.

## Where it stands

- **Within one request: batched.** Prompt prefill runs layer-major in chunks of
  up to 512 (`prefill_gpu.rs`, #495): 512 tokens in 10.6 s vs ~88 s per-token.
- **Across requests: not at all.** The server's continuous-batching runner is on,
  but arch 26 fails both gates — it declares no `ContinuousBatching` capability
  (`hipfire-arch-qwen4exp-spec/src/lib.rs:775` registers only `Ingest, ToyModel`)
  and `batch_executor_for` (`serving-core/src/batch_executor.rs:278`) has no arm
  for it, so the daemon reports `batch_prefill_capable: false`. Every request
  takes the legacy path; concurrent requests run one at a time.

A prefill-only executor would NOT help: lfm2-moe has one and is never
batch-routed (no `ContinuousBatching` cap, and the runner has no "batched
prefill + legacy decode" mix). Batched **decode** is the deliverable.

## What the contract asks for

From `BatchExecutor` (`batch_executor.rs`) and the qwen35 / lfm2 implementations:

| method | must |
|---|---|
| `probe` | refuse every state `prefill`/`decode_step` would refuse (pp≠1, MTP head attached, …) — a refusal mid-cycle `fail_all`s the batch instead of falling back |
| `prefill` | per session: fresh / attach-checkpoint / continue-resident (`state_handle`); render the chat template in the daemon (`qwen35_materialize_batch_prefill_prompt` is reusable); leave each session's last-row logits in its own state; emit `…_session_error`* → `…_started` → `…_session_done` (with `state_handle`, `prefix_checkpoints[]`, `kv_capacity`) per session → `…_done` |
| `prefix_hash_preflight` | boundary candidates + `compute_qwen35_prefix_hash` (generic despite the name) |
| `decode_step` | sample each session's stored logits (greedy; think budget, stops, UTF-8 via `decode_marked`), run ONE forward over B rows, write each row's logits back; validate `logical_position` vs resident and vs KV capacity; emit `…_decode_step_session_done` per session + `…_decode_step_done` |

The server side (batch runner, prefix cache, checkpoints index, eviction policy)
is generic and needs nothing. Temperature / penalties / stop sequences / images
already route to the legacy path server-side; the batched path is greedy.

## Memory: why precision comes first

Per session, today (f32 everything):

| state | size |
|---|---|
| GDN recurrence + conv rings (36 layers) | 112 MiB |
| QSA KV (12 layers, 2 KV heads × 256, f32) + indexer keys | 216 MiB @ 4K · 1.7 GiB @ 32K · 6.9 GiB @ 128K |
| PLE dilated ring | 0.4 MiB |

Eight 32K sessions is ~15 GB of state on the same UMA pool the expert cache
pages into (the 8→16 GiB cache step alone was −24% decode). So:

- **KVarN becomes the default KV for this family** (operator decision,
  2026-11-27). 4-bit KVarN (`kv.rs`, `kvarn_bits: 4`, GROUP 128) cuts QSA KV
  ~7×: 1.7 GiB → ~0.25 GiB at 32K.
- **GDN state to f16 is an EXPERIMENT, gated on measurement** — 112 → 56 MiB.
  The f16 kernels exist (`gated_delta_net_f16_batch_seq`, and the routed variant
  below), but this tree has already been bitten by f16 narrowing CADENCE in
  DeltaNet state (the 2026-08-29 KVarN-batched-prefill residual), so it ships
  only if it passes the bar in P0b.

## Phases

### P0a — KVarN KV for the QSA layers (default)

QSA attends a SELECTED, non-contiguous slot set (`qsa_select_attend`:
indexer → top-k blocks → `qsa_gather_kv` → `attention_cold_slots`). Plan:

- store K/V as KVarN tiles per layer (write path: `kvarn_quantize_tile` as each
  128-token tile fills; the open tail tile stays f16 until it closes);
- gather: dequantize the SELECTED slots into the existing f32 `gath_k/gath_v`
  scratch (`kvarn_gather_k_tiles` / `kvarn_dequant_tile` are the building blocks),
  so `attention_cold_slots` is unchanged;
- indexer keys (`ix_keys`, 1×128 per token) — planned at source precision
  because they decide selection; narrowed to f16 after measuring it (P0a log,
  2026-11-28);
- known cost: a scattered pick drags its tile's per-channel scale/zero (the
  GLM-5.3 analysis priced this at ~4× read amplification for DSA). Below 2051
  visible tokens QSA is dense, so short contexts pay nothing.

**Bar:** held-out PPL at 4K and 32K context within 0.5% of f32 KV (the
`perplexity_qwen4exp` / batched scorer path, same corpus as #495); decode argmax
unchanged on the fixture; then the setting flips to default for arch 26.

### P0b — f16 GDN state (experiment)

Swap the per-layer `GdnState.recurrent` to f16 and the kernels to their f16
siblings, behind a schema setting (not an env var). **Bar:** long-context PPL
(32K) within 0.3% of f32, AND a 2K-token greedy decode whose argmax stream
matches f32 for ≥ 1K tokens on the 180B; tiny-state fixture rows recorded.
Fail ⇒ stay f32 and document it. Either way, record the result.

### P1 — per-session state, owned by the backend

Split `TrunkState` (one sequence today) into a `Qwen4ExpSession` = GDN states,
PLE ring + n-gram history, QSA caches (KVarN), cursor, last-row logits, prefix
hash. Ownership: **the backend owns its session map**, reached through a new
`ServingBackend` hook, instead of a `q4x_registry` field on `LoadedModel` — the
qwen35/lfm2 registries are exactly the per-arch `LoadedModel` fields the
model-family onboarding refactor wants gone. Needs:

- allocate (lazy), free (explicit — dropping frees nothing on this GPU stack),
  `fork` for checkpoints (copy GDN + PLE + QSA prefix + history), FIFO eviction
  through the generic `eviction_victims` (SES:2602) and the existing resident
  caps;
- arms for arch 26 in the arena backend mapping (`hipfire-state/src/lib.rs:90`)
  and `release_sessions` dispatch (SES:2831), both routed to the hook rather
  than another hard-coded family arm;
- the single-session serving path keeps working as "session 0".

### P2 — batch prefill (serial per session first)

Each session prefills through the existing single-sequence batched forward
(`prefill_chunks` into that session's state) — prefill is already batched per
session, so fusing ACROSS sessions only pays for short prompts; defer it.
Emits the events above; boundary checkpoints via `fork`. Reuses the generic
render, prefix hash and JSON builders.

### P3 — batched decode step (the payoff)

One layer-major forward over B rows, row b = session b at its own position:

| piece | status |
|---|---|
| dense linears, `lm_head` | `weight_gemm` over B rows — weights read once per step for all sessions |
| GDN recurrence | **exists**: `gated_delta_net_f{32,16}_routed_batch_seq` (per-session `state_ptrs` + `row_session_indices`), the kernels qwen35's fused decode uses; geometry matches (head_dim 128) |
| GDN conv ring | **exists**: `conv1d_silu_split_routed_f32_n` |
| QSA | `qsa_rows` already attends per row; generalise from one cache to a per-row cache |
| PLE | per-row: each session's n-gram history + its own ring through `ple_tail` |
| hyper-connections | per-row already |
| routed MoE | `moe_rows` already groups by expert ACROSS rows — each expert hit by any session is read once per step |
| token outcome | reuse the generic outcome; parameterise vocab/eos (it reads `q35_config` today) |

Shape of the change: give `prefill_chunk_into`'s row functions a per-row state
lookup (session, position, history) instead of one `TrunkState`. B=1 must stay
bit-identical to today's decode path.

### P4 — registration

`impl ContinuousBatching` (start at `max_batch_sessions = 8`, like qwen35) in
the spec crate's `register_arch!`; `batch_executor_for` arm; probe refuses an
attached MTP head (the batched path never speculates; MTP is opt-in legacy);
check the server's hard-coded `state_kinds: ["attention_kv","deltanet_recurrent"]`
(chat.rs:2456) is acceptable for this arch's state; arch 26 into
`KNOWN_RUNTIME_ARCH_IDS`.

### P5 — measurement and admission

- **Correctness:** fixture test in `qwen4exp-gate.sh` — B sessions decoded
  together vs each decoded alone, teacher-forced, logits within the batched
  forward's numeric bound, plus checkpoint fork/attach round-trip.
- **Throughput:** aggregate tok/s and per-session latency at B = 1, 2, 4, 8,
  same-subject and mixed prompts, 8 and 16 GiB expert cache; cold loads per
  step; resident memory.

## What to expect

Decode is page-in bound (~70 ms of a ~120 ms token at 16 GiB, after #497), and
the 2026-10 routing study (#491) found the per-routing miss rate roughly FLAT
in batch size. So batching mostly amortises the DENSE part (~45 ms/token GPU,
paid once per step instead of once per session) plus the overlap between
sessions' experts (same-subject unions 0.70–0.82× of independent). A rough
model gives **~1.6–2× aggregate throughput at B=8**, with per-session latency
somewhat worse than single-stream. That is an estimate to be replaced by P5's
numbers, not a promise. The lever that moves the paging floor itself stays
expert residency: the 2 MiB GTT granule (a 4.25 MB module costs ~6 MB) and a
decode-only expert form (~2× experts per budget) — both independent of this plan
and worth doing first or in parallel.

## Order and size

P0a → P0b (parallel-able) → P1 → P2 → P3 → P4, with P5's fixture test written
alongside P1. Rough size: P0a 1–2 sessions (new: KVarN write + selected-slot
gather), P0b 1, P1 1–2, P2 1, P3 2–3, P4 0.5, P5 1 — **~8–10 sessions**. P0 is
valuable on its own (single-stream memory) whether or not batching lands.

## Risks

- KVarN read amplification on scattered QSA picks above 2051 tokens — P0a's
  32K PPL and latency numbers decide.
- f16 GDN cadence drift — P0b may fail; f32 state then caps sessions by memory.
- Memory contention with the expert cache: more sessions = less cache = more
  page-ins per token. `max_batch_sessions` should be set from P5, not assumed.
- The batched path is greedy-only (a server-side rule today); sampled requests
  keep taking the legacy path.

## Remaining work

- **Speculative decoding inside the batch.** This is the lever that makes
  batched decode pay at small B. Today a batch of one speculates through the
  MTP head, but a batch of two or more takes one plain greedy row per session
  per step: ~20 tok/s per session on Qwen4 at B=3, against ~95 for a lone
  MTP request. The step to build:
  - each session drafts its own MTP chain (k tokens);
  - all sessions' `[token, d1..dk]` rows are verified in one batched forward,
    B·(k+1) rows;
  - each session commits its accepted prefix and restores its own checkpoint
    on a miss.
  The pieces exist: the per-session verify checkpoint, the routed GDN state
  tables, and per-row QSA. What is missing is a per-session MTP head cache
  (today one cache follows the active slot) and a rows path that verifies
  several sessions' chains at their own positions. qwen35 has the same shape
  in `qwen35_batch_spec`.
- Batch the QSA projections across sessions (today `qsa_rows` runs once per
  session, so they are read B times a step).

## Log

- 2026-11-27 **P0a DONE — KVarN for the QSA layers, default KVarN-8.**
  `QsaCache` holds K as KVarN tiles (128 tokens; open block in an f32 window)
  and V as Q8_0; `qsa_gather_kvarn` dequantises only the SELECTED slots into the
  existing f32 gather scratch, so the attention kernel is unchanged. K is stored
  Hadamard-rotated (`rotate_x_mq`, orthonormal per 256 channels) with the query
  rotated to match. Gated by `parity_qsa_kvarn` (in `qwen4exp-gate.sh`) and the
  MTP fixture crossing a block boundary under f32 and KVarN-8.

  180B oq4, held-out wikitext2:

  | KV | 4K PPL | 32K PPL |
  |---|---|---|
  | f32 | 4.0550 | 4.4188 |
  | KVarN-4 un-rotated | 4.0880 (+0.81%, FAILS) | — |
  | KVarN-4 rotated | 4.0411 | 4.4341 (+0.35%, passes; error grows with ctx) |
  | KVarN-8 un-rotated | 4.0345 | 4.4135 (−0.12%) |
  | KVarN-8 rotated (default) | 4.0306 | not run |

  **Why KVarN-4 failed:** the paper's method is "a Hadamard rotation followed by
  dual-scaling variance normalization"; this QSA path had only the second half
  (`hipfire_kvquant::kvarn::hadamard_rows` already documents the gap). Adding
  the rotation turns +0.81% into −0.34%. The qwen3.5 / gemma3 / gemma4 callers
  of `kvarn_attend` already rotate at the call site (head_dim 256); zaya does
  not, and no site rotates head_dim 128.

  **Memory correction:** asymmetric KVarN (K quantised, V Q8_0, indexer keys
  f32) is ~2.9x smaller than f32 at 8-bit K, ~3.5x at 4-bit — not the ~7x
  estimated above. Per 32K session: f32 1.81 GB, KVarN-8 624 MB, KVarN-4
  523 MB. The f32 indexer keys are now ~1/3 of the cache: f16 indexer keys
  are the next cheap win (needs a selection-quality check).

  Default: `kv_cache=auto` -> KVarN-8 for this family; on halo a
  `model_overrides` entry sets `kv_cache: kvarn8` (the server's loader rewrites
  `auto` to the generic `kvarn` = 4-bit, and the global config is `kvarn4`).
  Rotated KVarN-4 measured at 32K (2026-11-28): 4.4341, +0.35% — inside the
  0.5% bar, but its error grows with context (−0.34% at 4K) while 8-bit stays
  flat, for ~100 MB/32K session. KVarN-8 stays the default; revisit 4-bit only
  with a 64K+ measurement.

- 2026-11-28 **f16 indexer keys.** `ix_keys` stored f16 (narrowed on store by
  `qsa_cache_write_f16`; `qsa_pool_norm_blocks_f16` pools and norms in f32).
  201 -> 101 MB per 32K session, so a KVarN-8 session is ~523 MB, not 624.
  `parity_indexer_gpu_vs_cpu` now also pools through the f16 path (max error
  within 4e-3 of the pooled key's magnitude).

  | 180B oq4, KVarN-8 | 4K PPL | 32K PPL |
  |---|---|---|
  | f32 KV (reference) | 4.0550 | 4.4188 |
  | f32 indexer keys | 4.0306 | — |
  | f16 indexer keys | 4.0446 (−0.26%) | 4.4075 (−0.26%) |

  Within the bar at both lengths. The 4K swing between the two key precisions
  (+0.35%) is bigger than f16 rounding "should" cause: the indexer's top-k
  block selection is discrete, so a perturbation flips near-tied picks and
  4K PPL wobbles by several tenths of a percent in EITHER direction (fp16 GDN
  state moved it −0.48% at 4K, +0.007% at 32K). Decide precision changes on
  32K, not 4K.

- 2026-11-28 **P0b FAILED — DeltaNet state stays f32.** Measured with S stored
  f16 (`gated_delta_net_f16_batch_seq`, same update math, f32 working copy,
  deterministic dither on write-back), KVarN-8 + f16 indexer keys, 180B oq4:

  | | fp32 state | fp16 state |
  |---|---|---|
  | 32K PPL, batched scorer | 4.4075 | 4.4078 (+0.007%) |
  | 2K PPL, per-token decode path | 3.0017 | 2.9837 (−0.6%) |
  | greedy decode vs fp32 (2048 steps) | — | **diverges at step 16** |

  The batched scorer narrows state once per LAUNCH, so 32K PPL barely
  exercises f16 storage; decode narrows on EVERY token, which is what the
  greedy bar is for. The divergence is at a near-tie (top-2 margin 0.084),
  but it is not the noise floor: an fp32 rerun stays bit-identical for 512
  steps, and on the shared prefix fp16 state shifts the top-2 margin by 0.23
  logits on average (max 0.49), where the reruns shift it by 0. No kernel
  bug (the two kernels' update math is line-for-line identical) and no
  overflow. Quality is neutral, but the bar says "≥1K matching tokens" and
  the payoff is only 112 → 56 MiB per session, against ~523 MB of KVarN-8
  KV at 32K. Not worth a decode stream that no longer agrees with fp32.

  Correction to this plan's premise: GDN state is NOT most of a session.
  It dominates only at short context; at 32K the KV cache is ~5x larger.
  The f16-state plumbing was removed again. To repeat the experiment:
  `GdnState` allocates `DType::F16`, both recurrence call sites (decode in
  `gdn.rs`, prefill in `prefill_gpu.rs`) dispatch to the f16 kernel by dtype,
  and MTP rollback must refuse (the per-token snapshot kernel is f32-only).
  `examples/greedy_qwen4exp` is the decode-cadence A/B tool.

- 2026-11-28 **P1 core: backend-owned sessions.** `Qwen4ExpBackend` keeps a
  session map. The slot (`state`, `history`, scratch logits) is the active
  session; every other session is parked with its own `TrunkState`, history,
  a `[vocab]` logits snapshot, prefix hash and allocation epoch.
  - **Activate** swaps by ownership (only the logits row is copied).
  - **Fork** deep-copies every persistent buffer (GDN recurrence and conv,
    QSA KV and indexer keys, PLE ring).
  - **Save** PARKS, matching the lfm2 semantics the daemon is written against.
    An empty slot is refilled with `DEFAULT_SESSION` by the next prefill or
    decode.
  - The backend implements `SessionServingBackend` and is reached through the
    new `ServingBackend::session_backend()` hook. `LoadedModel`'s session ops,
    the `sequence_state_arena_*` wrappers and the arena-backend/operations
    choice all ask that hook FIRST, so arch 26 adds no `arch_id` arm.
  - Gated in `serve_fixture` (run by `qwen4exp-gate.sh`), all bit-exact: a
    swap restores a session, a second session's prefill doesn't disturb the
    first, a fork and its source agree after the same step, and release frees.

  **Not yet reachable from a request.** Production plain generate sends no
  `session_id`, and the daemon rejects one for arch 26
  (`supports_generate_session`, handlers/generate.rs:298). Today every
  Flash-Next request re-prefills the whole conversation; prefix reuse arrives
  with P2 (the batch prefill path plus the server's prefix cache). Also P2:
  - a continuing prefill (append from the session's position, not reset);
  - over-limit FIFO eviction through `eviction_victims`, along with its caller;
  - the reset handler releasing every session.

  Gotcha: a pool buffer can be larger than its tensor, and two tensors of one
  shape can get different capacities, so a copy between them uses
  `min(dst, src)` capacity. Copying `src.buf.size()` overran the destination.

- 2026-12-13 **P2–P5 code: cross-request batching wired end to end.**
  Fully resident experts, so decode is bandwidth-bound. The lone-request path is
  unchanged: one request keeps the legacy generate with MTP (`mtp_mode on`).
  - **Runtime seam.** New `BatchServingBackend` trait, reached through
    `ServingBackend::batch_backend()`. Its methods: prefill into the active
    session, the session's tokens and parked logits, per-session capacity
    (`reserve_session_capacity` / `session_kv_capacity`), vocab, and
    `decode_batch(&[(session, token)])`.
  - **P2.** `hipfire_serving_core::backend_batch` is a generic executor over
    that seam: render, prefix hash, attach-by-fork, and boundary checkpoints
    (`backend-checkpoint:` ids via the arena checkpoint op), with
    over-limit eviction through `eviction_victims`
    (`registered_evict_sessions_over_limit`). Each session prefills serially
    through the existing chunked batched forward. Under KVarN, a new session
    is sized to prompt + `max_tokens` (rounded to a 128-token tile); under f32
    KV it stays at `max_seq`, because the f32 K/V stride is `max_seq` and a
    fork between sizes would misplace rows.
  - **P3.** `prefill_gpu::decode_rows_multi`: one layer-major step over B
    sessions. Dense linears, lm_head and the routed MoE run over B rows, so each
    weight is read once a step. GDN goes through the routed
    `gated_delta_net_f32_routed_batch_seq` / `conv1d_silu_split_routed_f32_n`
    with per-session state pointer tables. PLE uses each session's own n-gram
    history and ring. QSA runs one `qsa_rows` per session, which re-reads the
    QSA projections per session (marked; batch them if the profile shows it).
    B=1 does not take this path: it is today's `decode_step_into`, so it is
    bit-identical by construction. Greedy only; `ignore_eos` honoured.
  - **P4.** `ContinuousBatching` registered for `qwen4-exp`
    (`max_batch_sessions` 8). The new `spec_batch_threshold` is `Some(2)`, so
    the server sends a request to the batch path once 2 or more are in flight,
    and keeps a lone request on MTP. `batch_executor_for(26)` returns the
    `backend-owned` executor. The probe needs only the batch hook; an MTP head
    is not a refusal, because routing is by concurrency. `has_draft_model` is
    now also true for a backend that reports `caps().mtp`.
  - **P5.** A `serve_fixture` section runs 4 sessions with different prompt
    lengths, teacher-forced for 6 steps. It decodes them together vs each one
    alone, asserts logits within 2 % of the scale, and reports argmax
    agreement. It also does a checkpoint → fork → replay round trip,
    bit-exact against the uninterrupted session, and checks that release frees
    all 10 sessions.

  **Measured (halo gfx1151, 2026-12-13).**
  - Fixture (bf16): B=4 × 6 teacher-forced steps, together vs alone, max|d|
    2.3e-7 (scale 0.71), argmax 24/24. The checkpoint attach + replay is
    bit-identical, and all 10 sessions are released.
  - Daemon, Qwen4-35B-A3B oq4, KVarN-8, experts resident, greedy, 32 steps,
    short chat prompts. Step time is wall time per `generate_batch_decode_step`,
    including the JSON round trip:

    | B | ms/step | aggregate tok/s | per-session tok/s |
    |---|---:|---:|---:|
    | 1 | 17.3 | 57.7 | 57.7 |
    | 2 | 27.7 | 72.2 | 36.1 |
    | 4 | 40.0 | 100.1 | 25.0 |
    | 8 | 67.5 | 118.5 | 14.8 |

  - Session 0's text is identical to the legacy greedy `generate` at every B
    (MTP on for the legacy request).
  - The oq4 fixture faults in `mq_rotate_x_swiglu` (GPU memory fault) right
    after its first prefill, before the batching section. Pre-existing: the
    same fault reproduces at the base commit, without this work.
  - Not run: Flash-Next (too large for a short window), a served end-to-end
    A/B through the HTTP router, and a measurement of where MTP's single-stream
    rate crosses the B=2 aggregate. The threshold of 2 is a guess until then.

- 2026-12-14 **Served: three bugs kept concurrent requests serialized.**
  The first served test (the branch merged with the deploy branch, real
  server, streamed requests) batched nothing. Concurrent requests serialized,
  and requests 5..8 of 8 got HTTP 429.
  - `stream_chat` never routed to the batch runner. Only non-streamed chat did,
    on master as well. Streamed requests now share the route decision and
    submission (`batch_route`, `submit_batch_job`), and they count in
    `text_inflight`.
  - The 429s came from the network-bind base rate policy: 4 text requests in
    flight per principal. Raised to 8, the runner's session limit.
  - Memory: a boundary checkpoint is a fork with no reservation, and it fell
    back to `max_seq`. At a 256K context each one held GBs of KVarN cache;
    8 sessions took available memory from 59 to 20 GB and heatguard to
    level 2. A fork now inherits its source's capacity. The minimum available
    in the same test is now 68 GB, with no heatguard drops.

  Served sweep, halo gfx1151, 128-token streamed replies to ~800-token prompts.
  Threshold 2 is the committed setting; the debug env knob overrode it for 3
  and 4.

  | model | threshold | N=1 | 4 sync, aggregate | 4 staggered 3 s | 8 sync, aggregate | 8 sync, worst TTFT |
  |---|---|---|---|---|---|---|
  | Qwen4-35B oq4 | 2 | 86 tok/s | 70.7 | ~100 each (no overlap) | 86.4 | 4.2 s |
  | Qwen4-35B oq4 | 3 | 97 | 69.3 | ~100 | 84.5 | 5.3 s |
  | Qwen4-35B oq4 | 4 | 108 | 70.7 | ~100 | 77.0 | 7.2 s |
  | Flash-Next oq4.5 | 2 | 50 | 41.4 | ~57 | 48.0 | 8.5 s |

  - A batched session decodes at 16–20 tok/s on Qwen4 (B=3..7, 33–60 ms a
    step, matching the daemon-level numbers) and 10–12 tok/s on Flash-Next
    (B=7, 98 ms a step). A lone MTP request runs at ~95 and ~57 respectively.
  - Batching wins on aggregate only from about 5 batched sessions, and only
    modestly: +13% at N=8 on Qwen4, about +9% on Flash-Next. Each batched
    request is slower than a lone MTP request.
  - Under a burst the early requests run MTP serially and interleave with the
    batch. A higher threshold only delays the batch, so the threshold stays
    at 2.
  - Text is coherent in every batched reply checked, on both models.

  Next lever: batch the QSA projections (still read once per session) and
  speculate inside the batch. The per-row forward is the floor now, not
  routing.

- 2026-12-14 **One path: every greedy request through the batch runner; a
  batch of one speculates.**
  Before this change, routing was fixed at admission. In a burst the first
  request ran legacy MTP to completion with the batch queued behind it, and a
  request routed to the batch alone decoded plainly (~58 tok/s vs ~95 MTP).
  - **A batch of one uses MTP.** The backend's single-session step is
    `SimpleAr::decode_step`, the same draft-and-verify as the legacy path.
    - The session stays in the slot between steps, so its pending drafts
      and head cache carry over.
    - A HIT costs no forward (`last_step_free`), so the daemon step keeps
      committing tokens until one needs a forward, a stop, or the budget.
      The step reports them as `tokens: [..]`, the protocol qwen35's batched
      speculation already uses.
    - Whatever takes the slot next parks the session. Parking settles the
      unconfirmed drafts (checkpoint restore + history truncate), so a
      parked state is always the committed sequence.
    - The head cache belongs to `mtp_owner`, and is reset only when a
      different session takes the slot. A boundary-checkpoint mint (park,
      fork, re-activate) no longer costs the session its head. That raised
      acceptance from 2.0 to 2.4–3.1 tokens a verify.
    - Batch prefill writes the head's prompt rows, as `prefill_chunks`
      does.
  - **A running request gains company instead of blocking.** The threshold is
    1 for `qwen4-exp`: every greedy request goes to the runner, and the runner's
    mid-cycle admission adds a newcomer to the running cycle. The lone session's
    step becomes the plain batched step for as long as it has company, and goes
    back to MTP when it is alone again. There is no cross-path handover to get
    wrong: streaming, usage and the think filter are the batch path's own.
    Requests the batch path cannot honour (sampling, penalties, stop strings,
    images, streamed tools) still take the legacy path.
  - **Greedy identity.** In one daemon, a lone batch session produces exactly
    the legacy MTP text over 128 tokens, on short and ~800-token prompts.
    Served, a lone request's text is not reproducible across server restarts
    even on the legacy path (three restarts gave three md5s), so served md5s
    cannot settle identity.

  Served, halo gfx1151, 128-token streamed replies to ~800-token prompts:

  | model | case | deploy (legacy routing) | this branch |
  |---|---|---|---|
  | Qwen4-35B | 1 request | TTFT 268 ms, 89.7 tok/s | TTFT 368 ms, 88.4 tok/s |
  | Qwen4-35B | 4 at once | 70.7 tok/s aggregate | 80.5 aggregate, all TTFT 1.29 s, 25 tok/s each |
  | Qwen4-35B | 8 at once | (4 admitted, the rest 429) | 90.3 aggregate, TTFT 1.4–2.9 s, 13–15 tok/s each |
  | Qwen4-35B | 512 tokens, second 2 s later | 2nd TTFT 3.3 s; 107 / 111 tok/s; 103 aggregate | 2nd TTFT 374 ms; 44 / 46 tok/s; 76 aggregate |
  | Flash-Next | 1 request | TTFT 614 ms, 51.5 tok/s (earlier warm run) | TTFT 710 ms, 52.4 tok/s |
  | Flash-Next | 4 at once | 43.4 aggregate | 45.4 aggregate, all TTFT 3.0 s |
  | Flash-Next | 8 at once | (4 admitted) | 46.5 aggregate |
  | Flash-Next | 512 tokens, second 2 s later | 2nd TTFT 15.9 s | 2nd TTFT 744 ms; 23 tok/s each; 42 aggregate |

  - A lone request keeps MTP speed.
  - TTFT is ~100 ms higher. Batch prefill mints up to 4 boundary checkpoints
    for the prefix cache (state copies, plus a short tail segment), which the
    legacy path does not.
  - Under concurrency every request starts promptly, but aggregate
    throughput for two long requests drops ~25% against serial MTP. Two
    sessions decode plainly at ~38 tok/s each, below one MTP stream. That
    is what speculation inside the batch (Remaining work) would recover.
  - Text is coherent in every reply checked, including a request that
    started alone on MTP and was joined mid-generation.

## 2026-12-18: sampled requests, stop sequences, shared-prefix mint

Three gaps kept ordinary chat traffic (roleplay frontends send a temperature
and stop strings) off the batch path, so it got neither batching nor prefix
reuse:

- **Sampling.** `ContinuousBatching::samples()` (qwen4exp: true) lets a request
  with temperature / top_p / top_k / repeat, presence or frequency penalties
  onto the batch path. The route resolves them as the legacy path does
  (`GenerationSamplingPolicy::from_defaults`) into `BatchSampling` on the decode
  envelope; the backend step samples with the shared GPU sampler. The draw is
  seeded from (session id, position), so nothing travels between steps. A lone
  session's MTP step takes whatever token it is fed, as on the legacy path.
  qwen35 stays greedy: its batched speculation verifies drafts by argmax.
  Penalties see the last 128 tokens including the prompt (legacy: generated
  tokens only).
- **Stop sequences** (every arch). The runner matches them on each session's
  text (`StopCut`), holding back a tail that could still begin one, and ends the
  session with its usage. The held tail rides in the parked spec.
- **Shared prefix across requests that arrive one at a time.** An attached
  session minted only its own last boundary; a deeper boundary was minted only
  when two requests in the same batch shared it. So requests sharing a long
  system turn behind a short common header each prefilled it and cached only
  their tails. An attach with no deeper shared boundary now also mints the next
  boundary past the attach point.

Qwen4-35B-A3B oq4 + RP weight patch, gfx1151 (halo), served through the branch:

| Request | Result |
|---|---|
| 3 × 837-token prompts, same system turn, different user turns, one at a time | cached 12 / 817 / 817 (before the mint fix: 12 / 12 / 12) |
| temperature 0.85, top_p 0.95, repeat 1.05, `stop: ["."]` | batch path; stops before the first `.`, usage reported |
| 3 concurrent sampled streams, 120 tokens | 5.4–5.6 s, coherent, distinct |
| streamed, `stop: ["fox"]` | ends before `fox` |
| greedy, 42-token prompt | prompt tokens equal to legacy (42); text equal for ~30 tokens, then a near-tie differs (`the night` / `this night`), both coherent |
