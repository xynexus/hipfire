# Flash-Next: a 4-bit DeltaNet trunk at today's quality (block-wise reconstruction)

2026-12-03. Goal: put Qwen3.8-Flash-Next's DeltaNet (GDN) projections at 4 bits
without losing quality, so decode reads ~1.5 GB less per token (the lever behind
halogen's 40 tok/s serial against our ~27).

## Why reconstruction, not another post-training trick

BF16-teacher KLD (wikitext 24x2048; deployed 8-bit trunk = 0.0881, top-1 89.7%),
`in_proj_qkv` + `in_proj_z` at 4 bits:

| recipe | KLD wt2 | top-1 | KLD code |
|---|---|---|---|
| oq4.25 (int8 outlier overlays) | 0.0988 | 89.06% | 0.0959 |
| LDLQ (GDN Hessians, 65K tokens) | 0.1012 | 88.91% | 0.0935 |
| LDLQ + AWQ (alpha 0.55, fixed) | 0.1056 | 88.96% | 0.0952 |

Rotation, overlays, Hessian error feedback and AWQ all leave +0.011..0.018. They
are all per-linear objectives. Block-wise reconstruction (BRECQ, OmniQuant,
EfficientQAT Block-AP) trains the quantized weights of a whole block against the
full-precision block's OUTPUT, so one projection's error can be compensated by
another's, and the objective includes the nonlinear core.

## Unit, objective, data

- Unit: one GDN mixer (36 of 48 layers): `mixed [hidden]` -> qkv/z/a/b
  projections -> conv1d+silu -> qk l2norm -> gated delta rule -> gated norm
  (sigmoid(z) on Flash-Next) -> out_proj -> `block_out [hidden]`.
- Student: latent f32 weights for the quantized projections, forward through
  the production OQ4G256 sim-quant (`oqplus_simquant`: FWHT-256, clip-searched
  symmetric int4), straight-through gradients. Initialised from BF16.
- Teacher: the same mixer with BF16 weights, on the same inputs.
- Loss: MSE of mixer outputs over calibration sequences (GDN state resets per
  sequence). Held-out sequences for early stopping.
- Inputs: the mixer inputs captured from the deployed model over a multilingual
  + code calibration corpus (start: 32 x 512 tokens per layer; then more).
  Later: sequential (student-so-far) inputs, as Block-AP does.

## Milestones

- M0 feasibility (one layer): capture inputs; held-out mixer-output relative
  error for RTN / LDLQ (shipped artifact tensors) / block-trained. Proceed if
  block-trained cuts it >= 2x versus LDLQ.
- M1 all 36 layers -> export (trained f32 tensors through `hipfire-quantize
  --tensor-source`, plain oq4 RTN, which the sim reproduces) -> score KLD.
  Adopt only at KLD <= 0.0881 and top-1 >= 89.7% on wikitext AND code.
- M2 out_proj and the QSA q_proj, then the whole trunk; decode speed.

Lesson carried in (light-QAT, 2026-09): a block-local win did not imply a
deployed win there. Every milestone ends in an artifact KLD, not a local loss.

## Pieces

- hipfire-train: gradchecked GDN core (`ops/deltanet.rs`, host recurrence),
  `linear_backward_w`, AdamW, `oqplus_simquant`. Needs: the sigmoid output-gate
  variant, Flash-Next's head layout (16 key / 48 value heads, d=128).
- Capture: an env-gated dump of the GDN mixer inputs in qwen4exp prefill.
- Weights: BF16 source from the model's `.hfa`.

## Results so far, and the pivot (2026-12-03 late)

- M0 (layer 16, held-out mixer output error vs BF16): deployed 8-bit 1.26e-4,
  4-bit RTN 1.18e-2, block-trained 7.2e-3 (1.6x; lr 5e-5 diverges; cosine
  1.5e-5 best; train/held gap widening = data-limited). Short of the 2x gate,
  and a 4-bit grid cannot approach the 8-bit trunk's error at all.
- KLD budget (BF16 teacher): BF16 trunk + head with the shipped oq4 experts =
  wt2 0.0806 / code 0.0724, against 0.0881 / 0.0795 deployed. The 8-bit trunk
  and head cost ~0.007; experts (+KV, embeddings) carry >90% of the KLD.
- The routed experts were never calibrated: `capture_map` names resident
  tensors only and paged experts live in rotating pager buffers, so every
  expert is plain clip-searched RTN. halogen's Flash-Next has a 4-bit trunk and
  still measures coarse KLD 0.071 vs our 0.078, so better experts are reachable.

Pivot: calibrate the experts first (per-expert activation statistics, then
error-feedback quantization per layer), bank the KLD, then spend it on a 4-bit
trunk (block-trained or LDLQ, whichever measures better end to end).
