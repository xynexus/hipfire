# A full fine-tune as a weight patch (Qwen4-35B-A3B RP)

2026-12-17, halo (Strix Halo gfx1151, 128 GB UMA).

Goal: serve `master-is-six/Qwen4-35B-A3B-RP-Uncensored`, a full fine-tune, as an
overlay on the deployed `Qwen4-35B-A3B--oq4.hfq` instead of a second 61 GB model.

## Result

| | size | decode (greedy, 200 tok) |
|---|---|---|
| base `--oq4` | 61.2 GB | 68.7 tok/s |
| base + RP patch | +5.84 GB | 72.3 tok/s |

The patch holds 9526 tensors: 310 attention/DeltaNet/shared-expert tensors and the
routed `down_proj` of every expert in layers 4-39 (36 x 256). Same prompt, same
greedy settings: coherent text, different from the base.

## How

1. **What changed.** `HfaArchive::changed_tensors()` lists the tensors of a delta
   `.hfa` that are not a plain reference to its base: 346 for this fine-tune
   (`examples/hfa_changed`). Layers 0-3 of the routed experts are untouched, so
   they stay out of the patch.
2. **Re-encode at the base's own formats** with `hipfire-quantize --patch-only
   --tensor-source <fine-tune.hfa>`. The recipe was proven first by building the
   same patch from the BASE archive and comparing it with the deployed file:
   every Oq4G256 expert, every Oq8G256 tensor and the OqPlusCompactG128 shared
   expert reproduce byte for byte.
   - shared-expert gate/up: `oq4.75g128` label plus
     `HIPFIRE_OUTLIERS_BY_LAYER="shared_expert.gate_proj:6,shared_expert.up_proj:6"`
     (3 W8 overlays per 128-group, as the safetensors path chose at `--format oq4`).
   - QTIP tensors (`in_proj_qkv`, `in_proj_z`, `q_proj`): `--tensor-format ...=qtip4`.
     This needed a fix: a per-tensor `qtip3`/`qtip4` override was staged as BF16
     and never packed (the post-pass ran only when the RUN format was QTIP). Now
     the post-pass also runs for overrides, on their tensors only.
3. **Load.** `apply_patch` refused patched paged experts, because the pager reads
   whole modules by offset from the base file. It now clears the module table
   instead, so experts load resident through reads that follow the patch. When
   all experts fit, the pager held them all resident anyway: no speed cost
   (above). It does cost paging for a model whose experts do not fit.

## Not bit-identical: QTIP

The deployed QTIP tensors do not reproduce (63-65% of bytes differ) even with
the same exact-Viterbi GPU encoder, which is deterministic run to run. Both
decode with the same decoder; against the BF16 source the re-encode is slightly
MORE accurate (relative error 0.076 vs 0.085 on layer 3 `q_proj`, 0.075 vs 0.083
on layer 4 `in_proj_qkv`). Cause not chased.

## Not done

- Pager support for patched modules (a second file per module), which would keep
  paging for models whose experts do not fit.
