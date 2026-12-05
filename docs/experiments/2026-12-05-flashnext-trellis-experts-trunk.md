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

Finer trunk splits, OBS trellis each, on trellis gate_up (0.07647):

| tensors | KLD | delta | 8-bit GB/token saved |
|---|---|---|---|
| attn q_proj | 0.07688 | +0.0004 | 0.186 |
| attn k+v | 0.07767 | +0.0012 | 0.016 |
| attn o_proj | 0.09026 | +0.0138 | 0.093 |
| GDN out_proj L0-23 | 0.0796 | +0.0031 | 0.14 |

The output projections (o_proj, late out_proj) carry the cost; q_proj is free.

Scalar alternative for gate_up, the EXISTING compact G128 format (qt 52, the
format `down_proj` already serves; scored through the slot/tile kernels):

| gate_up | KLD | top-1 | gate_up bytes |
|---|---|---|---|
| deployed oq4 G256 | 0.08707 | 0.8973 | 1650 KB/expert |
| compact G128, 1 outlier/128 | 0.08007 | 0.9029 | 1700 |
| compact G128, 3 outliers/128 | 0.07729 | 0.9017 | 1800 |
| trellis (sim) | 0.07647 | 0.9033 | 1650 |

Three outliers get within 0.0008 of the trellis with no new expert kernels.
Trap: `--tensor-format X=oq4.5g128` ignores the outlier count (it is a
run-wide setting taken from `--format`); pass `--format oq4.5g128` too.

Real (served) trellis trunk: `--tensor-format X=qtip4-real` packs the GPU
greedy-OBS encode as `Qtip4G256` (1MAD; the sim runs above used 3INST). On
compact-G128 gate_up (0.08007), qkv+z + q_proj real: **0.08922** (+0.0092; the
3INST sims predicted +0.0077, so 1MAD costs ~0.0015 here).

Output-side rotation (sim only, `HIPFIRE_QTIP_ROWROT=1`: FWHT-256 over each
column's rows before the encode, inverse after; the input Hessian applies
unchanged). On compact o3 gate_up (0.07729), 3INST OBS trellis:

| tensor | plain | + row rotation |
|---|---|---|
| o_proj | 0.0922 (+0.0149) | 0.0898 (+0.0125) |
| GDN out_proj | 0.0845 (+0.0072) | 0.0845 (+0.0072) |

A small win on o_proj only. The output projections' cost is not row outliers.

Compact o3 down_proj experts too (1 -> 3 outliers): 0.07766 vs 0.07729, no gain.

Candidate B, everything served for real: compact G128 gate_up with 3
outliers per 128 (`--format oq4.5g128`), real 1MAD OBS trellis on GDN qkv+z and
attention q_proj (`qtip4-real`), the rest as deployed:

| | KLD | p99 | top-1 | warm decode tok/s (3 rounds x 2) |
|---|---|---|---|---|
| deployed oq4 | 0.08707 | 0.2059 | 0.8973 | 27.22 / 27.24 |
| candidate B | 0.0868 | 0.217 | 0.8964 | 28.29 / 28.69 |

Same quality, +5% decode. The 3-outlier gate_up needs the v2 slot kernel
below: through the generic compact body it decoded at ~37 GB/s.

## Expert slot kernels

Routed-expert decode GEMVs, 8 random experts per call from a pool larger than
the last-level cache (`examples/bench_moe_slots_bw.rs`), gfx1151:

| shape, overlay entries | previous kernel | v2 (16-B loads, x in LDS, 4 rows/wave) |
|---|---|---|
| gate_up 1280x2560, 1 | 71 us (s4) | 66 us |
| gate_up 1280x2560, 3 | 400 us (generic) | 70 us |
| down 2560x640, 1 | 41 us (s4) | 37 us |
| down 2560x640, 3 | 182 us (generic) | 40 us |

Outputs match the old kernels to 1e-6 (f32 reassociation). 2 rows/wave was
slower on gate_up (77 us).

## Int8 codebook, variable bit width

One 4096-entry table can decode a 12-bit-state trellis at any k. Gaussian
groups, beam 64 (`examples/trellis_int8_lut_study.rs`), MSE / sigma^2:

| k | f32 table | int8 table | scalar Lloyd-Max (reference) |
|---|---|---|---|
| 3 | 0.0239 | 0.0238 | ~0.0345 |
| 4 | 0.0065 | 0.0066 | ~0.0095 |
| 5 | 0.0023 | 0.0023 | ~0.0025 |
| 6 | 0.0010 | 0.0010 | ~0.00066 |

Int8 entries cost nothing measurable. The 12-bit state pays at <= 4 bits,
ties at 5 and loses at 6, so a mixed-width design is trellis groups at <= 4
bits plus scalar groups above.

## Trellis decode kernels

Cache-cold (weights cycled over > 256 MB; trunk shapes fit the 32 MB MALL, so
warm loops overstate), gfx1151, 10240 x 2560:

| kernel | us | GB/s |
|---|---|---|
| `gemv_oq8_grouped` (8-bit trunk today) | ~114 | ~234 |
| `gemv_qtip4g256` (hash decode) | ~95-110 | ~125-140 |
| `_lut` (f32 LDS codebook, 4-B loads) | ~75 | ~180 |
| `_v2` (128-bit loads, f16 x + codebook in padded LDS, dot2) | ~75 | ~180 |

v3 (v2 with 4 rows per wave, loads issued before the math) wins only from
K=8192: 2560x8192 62-64 vs 77-80 us; at K=2560 it loses (10240x2560 83 vs
75 us), so dispatch takes v3 from K=8192. Both run 12288x2560 (q_proj) at only
~125 GB/s, an open anomaly.

v2 leads at large K (16384 x 8192: ~460-500 vs ~600 us). Unpadded LDS x
had 16-way bank conflicts (70 GB/s). Bench noise on this box is +-30% while
the page cache is full; compare within one run.

## Verify rows (MTP) and the served result

Candidate B lost the first served A/B with MTP on (code 43.2 vs 47.2 tok/s)
while winning plain decode. The cause was the multi-row kernel MTP verify
uses: `gemv_qtip4g256_lut_rows` was the v1 body with a runtime row count and
ran the trellis trunk at 40-90 GB/s. `gemv_qtip4g256_rows_v2_<nr>` stages the
x rows in LDS as f16 (16-B aligned padding, 128-bit reads), decodes each
symbol once per weight row and reuses it across every x row, 4 weight rows per
wave (`examples/bench_rows_qtip4_vs_oq8.rs`, cache-cold, gfx1151, us):

| shape, rows | v1 rows | v2 rows | Opus 8-bit rows at A8 |
|---|---|---|---|
| 12288x2560, 2 | 180 | 94 | 136 |
| 12288x2560, 3 | 205 | 141 | 137 |
| 12288x2560, 5 | 268 | 128 | 139 |
| 12288x2560, 8 | 363 | 170 | 142 |
| 2560x6144, 2 | 127 | 50 | 69 |
| 2560x6144, 3 | 148 | 55 | 69 |

1 and 2 weight rows per wave were slower (5 rows: 172 / 140 us). K = 6144 at
5+ rows does not fit 64 KB of LDS and keeps v1; candidate B's trellis tensors
are all K = 2560. 3 rows is slower than 5 for no reason found yet.

Served, MTP on (mtp_k 7), same binary, oq4 / candidate B / oq4, warm pass:

| | code | proof | prose | 2.7K prefill |
|---|---|---|---|---|
| oq4 (mean of 2) | 48.5 | 44.9 | 35.7 | 3.62 s |
| candidate B | 49.0 | 48.9 | 36.4 | 3.52 s |

Candidate B now wins every prompt at equal KLD (0.0867 vs 0.0871).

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
