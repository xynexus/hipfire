# Flash-Next: trellis-coded experts pay for a 4-bit trunk

2026-12-04/05, gfx1151 (Strix Halo, 128 GB UMA). Qwen3.8-Flash-Next-180B oq4.

## Question

halogen reads ~3.7 GB per decoded token against our 5.45 GB: its whole trunk
is a 4.00 bpw trellis (QTIP-class) where ours is 8-bit, at a quality tie with
us. Our KLD budget is >90% routed experts (uncalibrated RTN oq4), so a 4-bit
trunk only fits if something buys quality back. Can a trellis do that, on the
trunk and on the experts?

## Protocol

wt2 KLD against the BF16 teacher (`*-bf16-teacher-wt2-24x2048.hfkref`, 24 x
2048 tokens), daemon `kld_eval mode score`, `max_seq 4096`, `kv_cache kvarn8`.
Same binary throughout; reruns are bit-identical. Deployed oq4: KLD 0.08707,
p99 0.2059, top-1 0.8973, PPL 3.7773.

Variants are built with `hipfire-quantize --input <deployed .hfq>
--tensor-source <source .hfa> --copy-untargeted --tensor-format
'<glob>=<fmt>'`. The trellis is SIMULATED: encode, dequantize, store at a
precision the runtime already serves.

- `qtip4-sim`: CPU beam-128 trellis (12-bit state, 4 bits/symbol), BF16 out;
  with `--ldlq --hessian` it is BlockLDLQ (`qtip_ldlq_dequant_bits`); with
  `--awq` the weights are smoothed first and the scale folded back.
- `qtip4-sim8`: GPU exact Viterbi (`qtip_viterbi_encode`), re-packed to OQ8 so
  routed experts (no BF16 route) can serve it; with a Hessian it runs the
  device-resident greedy OBS (`qtip_greedy_encode_gpu`). 8-bit re-rounding is
  near-lossless here (control below).
- `qtip4-simg`: `qtip4-sim8` stored at BF16 (lm_head).

All `sim8`/`simg` runs use `HIPFIRE_QTIP_CODEBOOK=3inst`.

Hessians: `calibrate_qwen4exp` with `HIPFIRE_CALIB_SET=gdn|trunk8|trunk8head`
(new capture sets), 65536 tokens of `benchmarks/calib/calib-multi-8m.txt`
(not the eval text).

## Results

GDN `in_proj_qkv` + `in_proj_z` only, on the deployed model:

| qkv+z | KLD | vs deployed |
|---|---|---|
| plain trellis (CPU beam, 1MAD) | 0.09771 | +0.0106 |
| trellis + BlockLDLQ | 0.09493 | +0.0079 |
| trellis + AWQ 0.55 + 3INST + LDLQ | 0.09641 | +0.0093 |
| scalar oq4 + LDLQ (earlier session) | ~0.100 | ~+0.013 |

AWQ hurts on Flash-Next again (as it did for oq4.25++).

Routed experts, every `gate_up` (48 x 512), `qtip4-sim8`, no Hessian:

| | KLD | p99 | top-1 | PPL |
|---|---|---|---|---|
| deployed (scalar oq4 G256) | 0.08707 | 0.2059 | 0.8973 | 3.7773 |
| trellis gate_up | **0.07647** | 0.1911 | 0.9033 | 3.7735 |

-12% KLD at the same bits. 8-bit gate_up is -25%, so the trellis recovers about
half of what doubling the bits would.

Trunk classes on top of trellis gate_up (0.07647), 4-bit trellis each:

| class | 8-bit GB/token saved | plain | + greedy OBS |
|---|---|---|---|
| GDN qkv+z | 0.77 | +0.0097 | +0.0073 |
| GDN out_proj | 0.28 | +0.0135 | +0.0089 |
| QSA q/k/v/o | 0.30 | +0.0474 | +0.0157 |
| lm_head | 0.33 | - | +0.0086 |

Costs add (156-tensor plain run: 0.14805 = sum of the classes). Control:
re-reading attention + out_proj from source at plain OQ8 reproduces 0.07647
exactly, so the re-read is sound and the attention cost is real.

## Reading

- Best candidate: trellis gate_up + trellis/OBS qkv+z ~= 0.084 KLD (below
  deployed) at -0.77 GB/token (-14%).
- The rest of the trunk costs 0.026-0.052 KLD per GB saved. Not affordable
  without more budget. Candidate sources: trellis `down_proj` experts
  (K = 640, needs a G128 trellis), pooled-Hessian OBS on the expert trellis.
- halogen's all-trellis trunk is near free at its quality, so a better
  conditioned trellis (two-sided RHT, per-row scales, fine-tuning) should
  exist. Ours is not there for attention.

## Traps found

- `hfq`-source requant (`run_hfq_source_pipeline` loop): the `--tensor-source`
  and copy paths `continue`d before `maybe_spill`, so a surgical whole-model
  pass held its entire output in RAM. A 210 GB Flash-Next output was OOM-killed
  at 127 GB anon; 170 GB ones had survived on swap. Fixed: both paths spill.
- Real qtip4 has no 3INST code (`Qtip4G256` is 1MAD only); serving these
  results needs one.
