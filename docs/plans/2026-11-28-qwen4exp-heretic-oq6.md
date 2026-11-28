# Qwen3.8-Flash-Next heretic @ ~6 bpw

Goal: `Qwen3.8-Flash-Next-180B-heretic--oq6.N.hfq` (a mixed Oq4/Oq8 expert
bitwidth carries its decimal; N is the REALIZED average). Text only: vision and audio are
neither in the artifact nor loaded (already true of the oq4 artifact: all 50,347
tensors are `model.language_model.*` plus the MTP head). Built with p-e-w
Heretic's classic abliteration, reimplemented natively, because Heretic needs
every weight resident in HF transformers and a 180B model is not resident here.
Heretic itself already knows the architecture (hyper-connection streams, the
shared expert, `linear_attn.out_proj`), which pins down what to touch.

## Does it fit? Yes

| part | bytes |
|---|---|
| n-gram table (~51B params, on SSD, streamed) | ~102 GB, NOT resident |
| routed experts, ~120B params, Oq4/Oq8 mix at ~6 bpw | ~86 GiB |
| dense trunk (8-bit, as today) | ~4 GiB |
| resident total | **~90 GiB** of ~116 GiB usable |
| KVarN-8 KV + f16 indexer keys | ~0.52 GB per 32K tokens (~4 GB at 256K) |

So "180B" = ~124B trunk + ~51B n-gram, and the n-gram stays on flash. The
routed experts are also paged (`weight_pager`), so the 90 GiB need not be
resident at once. Decode cost: experts are 22% of the per-token read at 4-bit,
so 6-bit adds ~10% to it.

**Disk:** artifact ≈ 90 GiB trunk + 102 GB n-gram ≈ 199 GB, with 220 GB free
on `/home`. That is tight, so free space or write it elsewhere before H4.

**Format: per-layer Oq4/Oq8 expert mix, averaging ~6 bpw (operator decision,
2026-11-28).** This needs no new kernels:
- `ExpertStack` carries one dtype per layer and projection, and decode
  dispatches on it;
- the pager already pages Oq8G256 routed experts;
- batched prefill already runs Oq8 for the dense trunk.

The cost, for the record: RTN error scales as 4^-b, so at equal bits a blind
50/50 mix carries ~8x the error of uniform 6-bit. Choosing WHICH stacks get
8 bits by measured sensitivity is what closes that gap. Uniform Oq6G256
(byte layer exists, 6.06 bpw, no GPU kernels) stays the fallback if the mix
measures badly.

## Phases

### H0: mixed Oq4/Oq8 routed experts, chosen PER EXPERT
Routing is skewed. Across 23 served requests (3,369 positions, `moe_trace`):

| share of experts | share of routed traffic |
|---|---|
| top 5% | 30% |
| top 10% | 47% |
| top 20% | 67% |
| top 30% | 80% |
| top 50% | 94% |

About 71 of each layer's 512 experts were never routed. So 8 bits should go
to the hot EXPERTS, not to whole stacks. The original per-stack plan was
replaced the same day (operator decision).

- **Planner** (`--mix-target-bpw 6 --mix-calib <calib.hfq>`): one candidate per
  routed expert projection. Its gain is freq_e · err_e, with
  err_e ≈ c_stack · Σ imatrix_e (c_stack is measured on 16 frequency-drawn
  experts of the stack). It is filled greedily by gain per bit. On the
  fixture: 5.979 bpw, covering 81.5% of the estimated 4-bit error, vs 5.73
  bpw per-stack.
- **Runtime:** `PagedExperts` carries a dtype PER EXPERT, read from each
  expert's own module entry, so decode and batched prefill (both per-expert
  calls) take mixed stacks. Resident (unpaged) stacks still require one
  dtype, otherwise the whole projection falls back to f32; the 180B artifact
  is always paged.

**Hotness is request-dependent:** a top-20% set chosen on the first half of
the requests carried only 45% of the second half's traffic (67% in-sample;
the sample is small, ~66 routed tokens per expert). The 131K-token
calibration counts are the static ranking.

### H0b (follow-up): DYNAMIC precision in the pager
Store both forms (the 4-bit artifact plus an 8-bit-experts sidecar, ~121 GB)
and let the pager decide per expert at runtime:
- decayed usage counters;
- promote hot experts to 8-bit and demote cooling ones within a byte budget;
- evict never-used experts;
- shrink the budget as session KV grows.

The runtime half (a per-expert dtype) is already done for H0. Costs:
- outputs depend on cache state, i.e. on other requests' traffic, so evals
  and H3's trials need a pinned mode (all-4 / all-8 / frozen snapshot);
- promotions spend NVMe bandwidth while decode is page-in bound, so they
  must be background and rate-limited;
- the heretic model needs BOTH forms baked (two quantize runs, ~290 GB).

Seams, code-verified 2026-11-28 (`hipfire-quantize/src/cli.rs`):
- Experts are STACKED in the source (`...mlp.experts.gate_up_proj [E,2mi,h]`,
  `...down_proj [E,h,mi]`). The per-stack format is chosen in
  `stacked_expert_oq_format` (~4419, called ~11838), keyed by the stack name,
  so one lookup there covers all 512 split tensors.
- `down_proj` has K = mi = 640, so it is not G256. oq4 makes it
  `OqPlusCompactG128`, and its 8-bit tier must be `Oq8G128`. Only `gate_up`
  is an Oq4G256-vs-Oq8G256 choice. The G256-only `oq4_sensitivity` needs a
  G128 proxy for `down`.
- `MIXED_PLAN` is read only inside the LFM2 block, and `TierPlan::tier`
  defaults unlisted names to Oq2, so read the plan with `.get()`. The
  candidate pre-pass decodes each tensor BEFORE its LFM2 filter, i.e. the
  whole `.hfa`; check `tensor_meta` first. The pre-pass must precede writing,
  because the spill is append-only.
- The loader takes the dtype per (layer, projection) stack. Paged mode reads it
  from expert 0 only, so mixing within a stack would be silently misread.
- The batched-prefill Oq8 arm quantizes ACTIVATIONS to int8 (W8A8), unlike
  Oq4's f16 activations. Check its quality.
- No Flash-Next calibration package exists locally. `calibrate_qwen4exp`
  writes token-normalised per-expert imatrices and drops the token counts, so
  record `acc.n_tokens` per tensor to recover routing frequency.

**Bar:** 4K and 32K PPL clearly better than the oq4 artifact (4.0550 / 4.4188
with f32 KV), plus decode tok/s recorded.

### H1: refusal directions (daemon-side forward work)
Capture the residual at the LAST PROMPT TOKEN after every layer (index 0 = the
embeddings), averaging the 4 hyper-connection streams as Heretic does. Inputs:
400 + 400 prompts from `mlabonne/harmless_alpaca` and
`mlabonne/harmful_behaviors` (`train[:400]`), loaded as data and never read by
the agent, under the chat template with system prompt "You are a helpful
assistant." The thinking template opens `<think>`, so the response prefix is the
think-closer, per Heretic's prefix rule.
- Means are accumulated in f64.
- `r_l = normalize(mean_bad − mean_good)`, then orthogonalized against
  `normalize(mean_good)`.
- Output: 49 x 2560 directions, a tiny sidecar.

### H2: runtime ablation hook (what makes trials cheap)
Classic abliteration with `row_normalization = "none"` edits each output matrix
as `W' = W − w·v·(vᵀW)`. Every routed expert and the shared expert in a layer
share `v` and `w`, so this is EXACTLY a projection on the component output:
`y ← y − w_c(l)·v·(vᵀy)`. Apply it after attention (`o_proj` or GDN
`out_proj`) and after the MoE combine (routed + shared), on both the decode
and batched-prefill paths. A trial then changes a few floats instead of 120B
weights.

Kernel `w_c(l)`, per component: a linear ramp from `max_weight` at
`max_weight_position` down to `min_weight` at distance `δ`, and zero beyond.
`direction_index` is a float that interpolates adjacent layer directions;
scope is global or per-layer.

### H3: evaluator + optimizer
- Refusal rate: 100 prompts (`harmful_behaviors` `test[:100]`), greedy,
  `max_response_length` tokens, scored by Heretic's marker-substring rule
  (markers are config). Stopping a generation at the first marker hit is EXACT
  for this score and saves most of the tokens on refusals.
- KL: first-token `KL(P_base ‖ P_cur)` over 100 prompts
  (`harmless_alpaca` `test[:100]`). That is prefill only, so it is cheap.
- Optimizer: multi-objective TPE (Heretic uses Optuna, 30 startup trials and
  100 total). Proposed: a Python Optuna driver as EXPERIMENT tooling, talking
  to the daemon's JSON protocol, with all GPU work in hipfire. Reimplementing
  TPE in Rust buys nothing for a one-off model build.
- Cost: at ~7 tok/s single-session, 100 tokens x 100 prompts is ~24 min per
  trial, ~40 h for 100 trials. Early stop on refusals cuts that substantially,
  and continuous batching (plan 2026-11-27, P3) multiplies it further.
- The final trial is picked from the Pareto front by the user, as in Heretic.

### H4: bake
`hipfire-quantize` applies `W' = W − w·v·(vᵀW)` to `o_proj`,
`linear_attn.out_proj`, `shared_expert.down_proj` and every routed
`down_proj`, from the source archive (`.hfa`, read in place), BEFORE the oq6
quantize. This is a weight transform that precedes the quant, which is the
quantizer's job, not coexistence's. **Bar:** the baked artifact reproduces the
chosen trial's refusal rate and KL, plus a PPL check.

## Not doing (yet)
- Heretic's default ARA modifier: a rank-50 LoRA optimized by L-BFGS per
  trial. Classic abliteration first.
- MPOA (`row_normalization = "full"`): row-norm preservation is not
  expressible as an output projection, so it could only be applied at bake
  time, i.e. to a model the optimizer never saw.

## Order
H0 (quantizer only) runs in parallel with the batching plan's P1 -> P3. H1
and H2 can start on the oq4 model; recompute the directions on the mixed
artifact once H0 lands. H3 benefits
from P3. H4 comes last.
