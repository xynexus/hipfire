# Qwen4-35B-A3B prefill against halogen: where 2.7x goes

2026-12-09, gfx1151 (Strix Halo, 128 GB UMA). Model: the deployed
`Qwen4-35B-A3B--oq4.hfq` (trellis trunk, compact-Opus gate_up with 3 overlay
entries, Oq4G256 down, kvarn8). Prompt: 2.7K tokens, one chunk, expert tables
built, warm. hipfire 1947-1962 ms (1390 tok/s); halogen 0.22.1 766-789 ms
(3450-3560 tok/s).

## Both engines traced

`rocprofv3 --kernel-trace` on both (halogen inside its container: the engine
binary is replaced by a wrapper through `_hg_flash_serve`; the wrapper must
forward ONE signal and outlive the engine, because the entrypoint signals twice
and the second kills the profiler while it writes its database).

Per layer, ms (a GDN layer; halogen's kernel names in brackets):

| stage | hipfire | halogen |
|---|---|---|
| routed gate_up GEMM | 8.16 | 2.61 (`k_ht_moe_gu3g`, SwiGLU inside) |
| routed down GEMM | 3.50 | 1.66 (`k_ht_moe_dn3n`) |
| gather, rotate, convert, SwiGLU, combine | 3.7 | 1.1 (`k_slot_sum_scatter_norm`) |
| router round trip to the host | 0.9 | none |
| hyper-connection read + inject, twice a layer | 8.0 | 3.9 |
| trunk GEMMs (hipBLASLt, same solutions) | ~5.7 | ~5.0 |
| rotate / convert / widen around the trunk GEMMs | 3.4 | none (bf16 end to end) |
| DeltaNet conv, norm, recurrence, gate | 3.3 | 1.13 (one kernel) |
| shared expert + router | 3.7 | ~1.2 |

and on the 10 sparse-attention layers, KVarN block quantization cost 11 ms a
layer (halogen keeps bf16 keys). There is no single hotspot: every stage is
2-3x. halogen runs 2231 launches for the prompt, hipfire 5276.

The routed GEMMs: halogen launches 1144 workgroups of 256 threads for gate_up
and 2288 for down, i.e. a workgroup is 48 token rows x 512 weight rows, 12
output tiles a wave (3 token x 4 weight), at ~35 TFLOPS. Ours was 64 token
rows x 128 weight rows, 4 output tiles a wave (4 token x 1 weight), 11-12
TFLOPS. hipBLASLt's trunk GEMMs run at ~45.

## Routed GEMM ablation

`bench_moe_tiles` (`SHAPE=256,2048,512` down, `SHAPE=256,1024,2048 GU=72`
gate_up; 21.7K routed rows), ms a call:

| `_tt` kernel, Oq4G256 | down | gate_up shape |
|---|---|---|
| as shipped | 3.71 | 6.92 |
| weights constant (no loads, dequant folded) | 2.88 | 4.59 |
| token tile constant (no LDS reads) | 3.05 | |
| both | 2.05 | 2.87 |
| both, and no output store | 1.43 | |
| both, no store, no token staging | 1.47 | 2.76 |

So the WMMAs alone are ~1.45 / 2.76 ms (31-33 TFLOPS in this shape), and the
rest is operand delivery: one LDS read per WMMA, a weight tile loaded and
dequantized per 4 WMMAs, an f32 store of the whole result.

What moved it (`_q` kernels, `gemm_moe_tiles_f16_wmma.hip`):

- **Two weight tiles a wave** (256 weight rows a workgroup): a token tile is
  read from LDS once for two weight tiles. Down 3.70 -> 2.71.
- **Unconditional token staging.** The staging loads sat under `if (st_live)`;
  the compiler spilled them to scratch and waited on each at once
  (`global_load`, `s_waitcnt`, `scratch_store`, later `scratch_load`,
  `ds_store`). Staging every row (rows past the entry repeat its last one)
  removes the scratch frame: down 2.69 -> 2.55, gate_up shape 6.23 -> 5.72.
- **Overlay entries patched as bytes.** The compact format's 3 entries a group
  were compare-and-blend over 32 f16 halves a step, per entry. Nibbles are now
  widened to bytes offset by 128 (an overlay value is an i8), an entry is one
  byte of one of four registers, and one `v_perm_b32` per register applies all
  three; `1024 + byte` is then exact as f16 bits. gate_up 7.35 -> 6.86.

Net, same output up to f32 summation order (`CHECK=1` in the bench: 5e-6
relative): down 3.70 -> 2.52 ms, gate_up 8.7 -> 6.9 ms.

Negative, each measured on that kernel:

- Four weight tiles a wave (halogen's shape): 256 VGPRs and a 176-336 byte
  scratch frame; 16.3 ms on gate_up. Two is what fits beside 8 f32
  accumulators.
- Prefetching the nibbles 1, 2 or 4 steps ahead: identical times. The loads
  cost throughput, not latency.
- Global instead of FLAT loads for the expert pointer (it comes out of a
  table, so the compiler cannot tell it is not LDS): no change. Kept anyway.
- With the dequant arithmetic kept and the loads removed gate_up drops 1.25
  ms; with the arithmetic folded too, another 0.84. The loads are 16 separate
  cache lines per instruction (rows are 1 KB apart). A tile-major layout (16
  rows x 16 B contiguous per step) measures 0.7 ms faster at the gate_up
  shape and nothing at down's K = 512; it would mean a second expert layout in
  memory, not done.

## KVarN blocks closed together

`QsaCache::write_rows` closed each 128-token block as its rows arrived: one
launch of 2 workgroups (one per KV head) and ~0.47 ms of Sinkhorn passes, 21
times a layer for this prompt, on an otherwise idle GPU. All complete blocks of
a chunk now go through one gather and one quantize launch; the window ring gets
the last whole block and the open tail, as before. Records are bit-identical
(exact KLD unchanged to the last digit).

## Glue and host time (second pass)

Re-traced after the two changes above: 39.7 ms a layer, 84 launches, of which
the routed GEMMs are 7.5 ms. The rest is spread thin, so the next steps were
the ones that remove a launch or a host wait outright. All bit-identical
(exact KLD equal to the last printed digit).

- **gate_up gathers and applies SwiGLU itself** (`_qgu` kernels). The two
  weight tiles of a wave become 16 rows of the gate half and the same 16 of
  the up half, so the epilogue stores `silu(gate) * up` and the `[R][2 * inter]`
  product never reaches memory; the token staging loads follow the sorted-row
  map, which is the whole gather (the token rows stay `[tokens][K]`, 11 MB
  instead of 89). Costs what the GEMM alone did. -1.4 ms a layer.
- **Rotation and narrowing in one launch** (`mq_rotate_x_narrow.hip`). Every
  16-bit-activation GEMM ran an FWHT launch and then a conversion launch over
  its f32 result. One kernel stores bf16 / f16 directly, and the weights that
  share an activation (DeltaNet qkv / z / alpha / beta, attention q / k / v)
  share one rotated copy on the hipBLASLt route: per DeltaNet layer 4
  rotations + 4 conversions became 1 launch. -2 ms a layer.
- **n-gram rows read on 8 threads.** One layer looks up 16 hashed embedding
  rows a token from the model file: 43K `posix_fadvise` + 43K `pread` calls,
  50-58 ms on one thread with the GPU idle. `HfqFile::tensor_byte_ranges`
  spreads them (a raw fd is `Sync`, the file handle is not). -48 ms a prefill.
- The routed-row map was built with a `HashMap` lookup per (token, slot); a
  vector indexed by expert. Within noise on its own (~0.3 ms a layer of host
  time, hidden behind the router sync).

What is left per layer after this pass (ms, DeltaNet layer): routed GEMMs
5.3 + 2.3 against halogen's 2.6 + 1.7; hyper-connection read / inject 7.8
(f32 streams: each of the three kernels moves 89-180 MB) against 3.9; qkv
hipBLASLt 3.4 against 2.7; widening every hipBLASLt result to f32 1.1; conv,
norm, recurrence, gate 2.9 against 1.1; shared expert and router 3.8 against
1.2; and ~1 ms of host time between the router and the routed GEMMs.

## Hyper-connection read and shared expert (third pass)

- **`hc_norm_read_rows` rewritten around the FWHT's layout.** It held strided
  elements per thread (the per-token kernel's summation order, for a
  bit-identical RMS scale): a 9-barrier LDS tree per sum and a trip through
  LDS per stream to reach the rotation's layout, 27 barriers a row. A thread
  now holds 8 contiguous elements of each 256-block: 16-byte loads, the
  rotation in registers, sums reduced across the 8 waves and then down wave 0
  by swizzle (2 barriers each), 4 KB of LDS instead of 12. 1.23 -> 0.63 ms
  for 2.7K rows of 4 x 2048 (211 GB/s of stream read + bf16 write). The scale
  differs from the old kernel's in the last bits; `bench_hc_norm_read` checks
  it against the unfused kernels and host arithmetic (480 of 22M bf16 values
  one unit apart).
- **The owed residual write rides the read.** The previous block's
  `streams += gate * block_out` was its own pass over the f32 streams right
  before the read loaded them again; the read applies it as it loads (exact:
  the same `fmaf`). With the store the read is 1.27 ms, against 0.63 + 0.85.
- **Shared expert gate + up through hipBLASLt.** Compact G128 weights had no
  bf16 form, so at any width they ran W4A8: per weight an FWHT-128, an int8
  quantize and a ~9 TOPS GEMM (1.9 ms a layer for the pair). One rotated bf16
  copy of x for both, a G128 dequant to bf16, two hipBLASLt GEMMs: 0.4 ms.
  A16 where it was A8 (`bench_moe_tiles BF16=1`: 0.3% rms from the f16 tile
  kernel, which is bf16 rounding).

Negative: the routed GEMM with a single LDS buffer and a second barrier (18 KB
instead of 37 KB, so three workgroups a CU instead of one) measures the same
as the double-buffered form, at both shapes. It is not occupancy-bound.

**Exact KLD has a noise floor of about +-0.0004 here.** These two changes are
not bit-identical, so the score moved: 0.05899. Re-scored under other
rounding orders (`_tt` routed kernels; shared route on / off): 0.05877,
0.05881, 0.05822, against 0.05846 before. A last-bit change in one norm scale
moves the mean by as much as the A8 -> A16 switch does; the five runs span
0.0582-0.0590 with no ordering by precision. Differences inside that band
cannot rank two builds of this model.

## Routed GEMMs: what bounds them (fourth pass)

The routed gate_up and down kernels were the largest item (5.3 + 2.3 ms a
layer against halogen's 2.6 + 1.7). Earlier passes treated them as
instruction-bound in the wave. Ablating the kernel says otherwise.

Synthetic routing (`bench_moe_tiles`, 256 experts [1024 x 2048] with 3
overlay entries, 21.7K rows, 8 waves a workgroup, 4 token tiles an entry):

| gate_up variant | ms |
|---|---|
| as is | 6.6 |
| WMMAs removed | 6.7 |
| weight loads removed | 4.1 |
| activation staging removed | 5.4 |
| neither load | 3.95 |
| neither load, no WMMAs | 2.6 |

The WMMAs are not the limit while the loads are there. Each workgroup reads
its entry's weight rows and stages its entry's activations, so an expert's
weights were re-read once per 64 rows and the activations M / 256 times.

What changed:

- **16 waves a workgroup** (512 weight rows): activations staged half as
  often. 6.6 -> 6.0 ms. 32 waves is slower (8.0).
- **8 token tiles an entry** (128 rows; one LDS buffer and a second barrier a
  group): an expert's weights are read once per 128 rows. 6.0 -> 5.5 ms. The
  loop has to take both weight tiles' operands first and then one token tile
  at a time: holding four token tiles with 16 accumulator tiles needs more
  than 256 VGPRs (spills: 6.9 ms), and re-reading the token tiles per weight
  tile costs more than it saves (6.0; LDS reads are the next limit at 16
  waves).
- **The per-group scale left the weight operand.** The operand is `BIAS +
  value` as f16 bits (integer ops only); the accumulator is kept in units of
  the current group's scale (one fma per accumulator register per group) and
  each staged row carries `-BIAS * sum(x)` for its 128 columns. No subtract
  and multiply per weight, and the scale is applied in f32 instead of being
  rounded into an f16 weight. No time on its own (the kernel was not
  instruction-bound), 0.02% from the old kernel.
- **`-real-true16` for this module.** Without it the compiler rebuilt the
  16-half weight operand from 16-bit subregisters before every WMMA (16
  `v_mov_b16` + 8 shifts, four times per dequant). Down 2.49 -> 2.2 ms. The
  per-function `target("no-real-true16")` attribute removes the moves too but
  measures 12% slower than the module flag.

The bench now takes a real routing (`COUNTS=<file>`) and a token-sized
activation set (`TOKENS=<n>`), because the synthetic one misled: Qwen4's
layer-20 routing of 2714 tokens uses 155 of 256 experts, and 15 of them hold
77% of the rows (the largest 2352 -- 87% of the tokens). On that routing:

| fused gate_up variant | ms |
|---|---|
| as is (o3 weights) | 5.0-5.1 |
| Oq4 weights (no overlay, half the dequant) | 4.7 |
| dequant removed | 5.2 |
| WMMAs removed | 4.4 |
| weight loads removed | 3.6 |
| activation staging removed | 5.1 |
| neither load, no WMMAs | 2.2 |

So on real routing the dequant is not what binds (a pre-dequantized "baked"
form of the hot experts would buy ~6%, not the 2x the synthetic bench
suggested), the staging is free (the token rows are an 11 MB set in cache),
and the weight loads cost 1.4 ms at only ~70 GB/s: 32 row streams a wave, 16
bytes a lane a step, each lane's line 1 KB from its neighbour's.

Negative, measured: prefetch distance (again); the WMMA reads the weight
operand's upper 16 lanes (loading something else there corrupts the result,
so the duplicate loads cannot go); 4 token tiles with the restructured loop
(7.4 ms: one LDS wait per token tile).

`v_wmma_f32_16x16x16_f16` is 32 execution cycles and does not co-execute with
VALU (AMD matrix instruction calculator), so a 76-op dequant is 2.4 WMMAs.

In the model: gate_up 5.33 -> 4.16 ms a layer, down 2.29 -> 1.99.

## Sparse-attention kernel (fifth pass)

`attention_qsa_prefill_wmma` was 10.1 ms on each of the 10 attention layers
(halogen's `k_attn_qs_bt4x`: 3.8). At 2.7K tokens the indexer budget (2048
keys) leaves the attention nearly dense, so this is a kernel problem, not a
sparsity one: 16 heads x 2714 rows x ~1357 keys x 256 dims, QK and PV, is 60
GFLOP -- the kernel ran at 6-7 TFLOPS.

`bench_attn_splitk_rows` grew `PREFILL=<rows>[,<heads>,<kv heads>]` (the tile
kernel alone on a whole causal prompt). Ablation at 2714 rows, 16/2 heads:

| variant | ms |
|---|---|
| as it was | 8.84 |
| K/V staged to LDS once instead of per tile | 4.61 |
| softmax removed | 8.01 |
| QK WMMAs removed | 8.07 |
| PV WMMAs removed | 8.06 |

Half the kernel was staging: every workgroup copied each 16-key K/V tile into
LDS (V transposed with 4096 16-bit stores) between four barriers, to feed 4
waves. All the WMMAs together were 1.5 ms.

What changed (bit-identical output, same hash):

- **K and V are operands read from memory.** K as stored (a lane is a key);
  V from a new `qsa_v_tiles_f16`, which writes f16 V in 16-key dim-major tiles
  once per layer (a lane is a dim, its tile's 16 keys one 32-byte load). No
  staging, no LDS for K/V. 8.84 -> 5.80 ms.
- **No barrier in the loop.** P goes through wave-private LDS; each wave walks
  only its own 16 rows' prefix and skips a tile none of them admits (a ballot
  over an 8-key admit mask per lane, which also replaces eight serialized mask
  loads and their branches in the softmax).
- **Loads issued ahead of the WMMAs.** The default AMDGPU scheduler
  (max-occupancy) sinks each load to just before its WMMA and waits out its
  latency there, 16 times a phase; source order does not survive it. An empty
  `__asm__ volatile("")` between a group of loads and the WMMAs is a fence the
  loads cannot cross, so a group is issued together while the previous group
  computes. The PV WMMAs also had to be pinned behind the fence (they have no
  memory dependence and otherwise each follow their own load): P is re-read
  from LDS per group. Two operands a group: 3.66 ms, 235 VGPRs, no scratch.
  Four: 4.12 ms (spills 68 bytes); one: 5.37; eight: 7.46 (296 bytes).

Negative, measured: `-misched=gcn-max-ilp`, `gcn-max-memory-clause` and
`gcn-iterative-ilp` hoist every load and spill 400 bytes of scratch;
`amdgpu_waves_per_eu` / `amdgpu_num_vgpr` do not change the schedule; four
partial QK accumulators instead of one chain (6.08 against 5.77).

In the model: 10.07 -> ~3.9 ms an attention layer, prefill 1352 -> 1287 ms.
KLD unchanged to the last digit.

Two smaller negatives from the same pass:

- hipBLASLt writing f32 itself (its bf16-in/f32-out kernels, to drop the
  1.2 ms a layer of bf16 -> f32 widening): prefill 1345 -> 2580 ms.
- The router GEMM carrying the shared-expert gate as a 257th row (one bf16
  copy of x instead of two): 1355 against 1348 ms; the 128-row tile GEMM pays
  a third block for the one row.

## Outside the per-layer kernels (sixth pass)

Timing the host side of one 2.7K-token prefill (1275 ms): the layer loop is
1207 ms; seeding the streams 22.6; the PLE layer's n-gram gather 19 (the device
idle for ~12 of it); the first decode step ~20.

- **Seeding.** The host built `n x streams x hidden` floats (89 MB), uploaded
  them and copied them into place. Now one row a token goes up (22 MB) and a
  gather kernel repeats it per stream: 22.6 -> 3.5 ms.
- **n-gram rows.** Gathered one layer early, after that layer's mixer is
  queued, so the device is busy during most of the read. ~8 ms. A side thread
  would hide all of it, but the artifact reader is not `Sync` and the expert
  pager reads through it.
- **Indexer projection** (F16, 640 x 2048): the one-tile-per-wave WMMA GEMM ran
  it at 3.9 TFLOPS (1.83 ms an attention layer; one WMMA per loop iteration,
  each waiting on its own loads). An opt-in f16 hipBLASLt route
  (`gemm_f16_f32out_hipblaslt`: f16 in, f32 accumulate, f16 out, widened)
  takes it at prefill widths; the projection is RMS-normed and cached as f16
  anyway. Prefill 1290 -> 1268 ms. Two long retrieval prompts decode
  coherently either way (the texts diverge after ~20 tokens, as any numeric
  change does); wt2 KLD is blind to it (2048-token contexts select no blocks).

Our own bf16 dense GEMMs at these widths, for reference (`bench_prefill_bf16_gemm`
with `SHAPES=`, N 2714, includes the f32 -> bf16 staging): 256 x 2048 0.47-0.72
ms (4-6 TFLOPS) whichever variant; 640 x 2048 0.85 (n-heavy) to 1.76. hipBLASLt
runs the big shapes at 25-32.

### Expert outputs as f16

The routed down GEMM wrote `[routed rows, hidden]` f32 (178 MB a layer at 2.7K
tokens) for the combine to gather back. The `_q` kernels now have `_h` twins
that store f16; the combine widens and sums in f32. Down 1.99 -> ~1.7 ms and
the combine reads half the bytes: prefill 1243 -> 1225 ms. Exact wt2 KLD
0.05869 (band 0.0582-0.0590).

The mode is a template parameter. As a runtime kernel argument it slowed the
f32 store path by 25% (2.49 vs 1.95 ms in `bench_moe_tiles`): the branch sits
inside the unrolled epilogue.

### The router's round trip

The host groups routed rows by expert, so every layer's picks come back to it.
The download drained the queue and the device then idled for 0.67 ms a layer
while the host built its tables.

- **Pinned tap** (`HostTap`): the top-k kernel writes ids and weights into
  `hipHostMalloc` memory, an event is recorded behind it, and the shared expert
  (1.3 ms of device work that does not depend on routing) is launched after the
  router instead of before it. `hipEventSynchronize` returns when the picks are
  written, not when the queue is empty, so the tables are built while the
  shared expert runs. Bit-identical. Prefill 1223 -> 1200 ms.
  `HIPFIRE_QWEN4EXP_ROUTE_TAP=0` = the downloads.
- **Router on f16 hipBLASLt.** Router (256 x 2048) and shared gate (1 x 2048)
  were two bf16 WMMA GEMMs, each converting x: 0.9 ms a layer for 2.9 GFLOP.
  An f16 copy of the stacked `router_sg` weight (exact: bf16 has the shorter
  mantissa) runs as one 257-row hipBLASLt GEMM; the top-k kernel hands the
  gate logit on. Logits round to f16 on the way out. Prefill 1200 -> 1178 ms;
  exact wt2 KLD 0.05845 (band 0.0582-0.0590).

### hipBLASLt's first candidate, shape by shape

`bench_hipblaslt_dtype` (`SHAPES=<m>,<k>;... NS=<n> ALL=1`) times all 16
heuristic candidates. bf16, N 2714, TFLOPS:

| W shape (m x k) | first candidate | best | |
|---|---|---|---|
| 9216 x 2048 (qkv) | 31.8 | 31.8 | |
| 2048 x 4096 (out proj) | 36.0 | 36.0 | |
| 4096 x 2048 | 34.5 | 34.5 | |
| 512 x 2048 (shared gate, up) | 33.5 | 33.5 | |
| 2048 x 512 (shared down) | **9.5** | 30.7 | every other candidate is 26-31, at every N tried (300-4096) |
| 256 x 8192 (mix_down) | 21.2 | 26.3 | not reproduced on real activations |
| 640 x 2048, 257 x 2048 | 28-29, 19-20 | 35, 24 | winner changes with N: noise |

So the heuristic is right for the wide shapes (as on the 27B) and 3x off for
K = 512. `HipblasLt::tune_class` now times the candidates once per (m, k,
types) on the first call of at least 256 rows and at most 24 GFLOP, in place on
the real operands, and keeps the first candidate unless another is 20% faster
(three runs of a sub-millisecond GEMM cannot rank the rest: an earlier cut
that took the plain minimum moved mix_down to a candidate 6% slower on real
data). Later row counts of the class start on the winner's solution index.
Shared down 0.61 -> 0.19 ms a layer; prefill 1179 -> 1152 ms. The first wide
prefill of a process pays ~0.2 s for it. Candidates differ in summation order,
so greedy text can differ between processes when a class sits near the 20%
line; `HIPFIRE_HIPBLASLT_TUNE=0` keeps the heuristic's first. Exact wt2 KLD
0.05849.

### f16 residual streams

The hyper-connection read is two bandwidth-bound passes over the streams
(`[rows, 4 x 2048]` f32, 89 MB): `hc_norm_read_rows` reads and rewrites them,
`hc_input_map_norm_sig` reads them again. Probed over two prompts, the streams
peak at |x| ~ 1e2 (layer 39; rms 0.01 at layer 0 to 1.8 at the end), 600x under
f16's 65504, and 1.7% of layer-0 values (0.01% later) fall in f16's subnormal
range, where the absolute error is still < 3e-8.

So the fused read keeps them f16 (`hc_norm_read_rows_sh`,
`hc_input_map_norm_sig_hh`; stores saturate; the norm reads the rounded
values, so both kernels see the same row). The f32 copy is rebuilt for the PLE
tail and the chunk's last row. `hc_norm_read_rows` 1.28 -> 0.88 ms
(`bench_hc_norm_read`, `SH=1`); prefill 1150 -> 1103 ms.

Exact wt2 KLD with the hipBLASLt tuner pinned off (deterministic A/B): 0.05845
f32, 0.05861 f16, inside the +-0.0004 routing-noise band. Rounding is 2^-11
relative a write, 80 writes: ~0.2% of the stream, against a few percent of
weight-quantization error. bf16 streams (the reference implementation's dtype,
and halogen's) would be 8x coarser; not tried. `HIPFIRE_QWEN4EXP_HC_F16=0` = f32
streams. Flash-Next takes the same path; its stream range was not probed (the
saturating store bounds the damage, the switch undoes it).

### DeltaNet reads the GEMM's bf16

`in_proj_qkv` (9216 wide) and `in_proj_z` come out of hipBLASLt as bf16 and
were widened to f32 (0.59 + 0.30 ms a DeltaNet layer) for two readers that
load them once or four times each. A `y` typed `DType::BF16` now receives the
product as it is, and the gfx1151 conv (`conv1d_silu_split_bf16in_gfx1151`,
its state update) and the sigmoid gate norm (`gated_norm_sigmoid_zbf16`) read
bf16. Same values, so the output is bit-identical (greedy text checked with
the tuner pinned off). Prefill 1135 -> 1105 ms tuner off, 1103 -> 1076 on.
`HIPFIRE_QWEN4EXP_GDN_BF16=0` = the f32 copies.

### The attention query path in one launch

An attention layer's queries took five passes over `[rows, heads * 256]` f32:
the widening of `q_proj`'s bf16 product, the query/gate split, the per-head RMS
norm, RoPE, and the FWHT rotation into the cached keys' frame. `qsa_query_prep`
reads the query half of the bf16 row and does the rest in registers (a wave per
head, 8 dims a lane; RoPE partners and the FWHT's upper strides are lane
exchanges), and `qsa_apply_output_gate_qg` reads the gate from the same bf16
row after the attention. `bench_qsa_query_prep` (2714 rows, 16 heads): 2.90 ms
for the separate passes, 0.44 fused; within 1e-6 of them (the norm's sum runs
in another order, so not bit-identical). Prefill 1077 -> 1045 ms. Exact KLD
0.05896 with the tuner pinned off (0.05861 before; noise is +-0.0004).
`HIPFIRE_QWEN4EXP_QSA_QPREP=0` = the separate passes.

### DeltaNet: the recurrence norms q/k itself; its fused gate norm does not pay

`gdn_chunk_wmma` already had both options (Qwen3.5/3.8 use them): L2-norm q/k
as it stages them, and apply the gate norm as it writes. Measured a DeltaNet
layer at 2.7K rows:

| | recurrence | L2 pass | gate norm pass | sum |
|---|---|---|---|---|
| separate passes | 1.06 | 0.41 | 0.54 | 2.01 |
| L2 in the kernel | 1.00 | - | 0.54 | 1.54 |
| L2 and gate norm in the kernel (a sigmoid/bf16-z variant) | 1.98 | - | - | 1.98 |

The in-kernel L2 is free; the fused gate norm costs the recurrence 0.98 ms
where the separate kernel is 0.54 (per-lane scalar z loads and stores inside
the chain), so the sigmoid variant was not kept. Prefill 1047 -> 1033 ms, exact
KLD 0.05853 (tuner off). `HIPFIRE_QWEN4EXP_GDN_L2_IN_KERNEL=0` = the pass.
Worth the same A/B on Qwen3.8-27B, which runs with the fused gate norm.

### The 8192-wide trunk GEMM: 3.3 ms here, 2.7 in halogen (open)

Same hipBLASLt solution (`MT96x128x64`), same shape (8192 x 2048, 2714 rows),
and the next GEMM (`in_proj_z`, 4096 wide) takes 1.18 ms in both engines. What
was measured:

- Isolated (`bench_hipblaslt_dtype`): 2.84-3.0 ms. Throughput falls with the
  output width (3072: 41 TFLOPS, 4096: 37, 8192: 32), so three 3072-row
  products should take 2.65 ms. **In the prefill they do not**: split, the
  parts ran 1.52 + 1.21 + 0.90 ms and the prefill was 12-30 ms slower.
  Reverted.
- In the prefill, run twice back to back, the first product takes ~3.3 ms and
  the second ~2.9, **whatever the second reads or writes**: with the first
  product run entirely on spare buffers the second is as fast. So it is not
  cold operands, page mapping of the scratch buffers, or the freshly written
  weight copy (re-created in the bench: no effect).
- A different GEMM first helps in proportion to its length: 0.35 ms of one
  (-0.2 ms), 1.1 ms (-0.22), 3.2 ms (-0.4). A GEMM that follows about a
  millisecond of light kernels (the input map, the rotation, the dequant)
  starts slow and recovers over milliseconds of matrix load. halogen's GEMM
  follows its WMMA input-map kernel and a 0.17 ms dequant.
- Not the clock governor at request scale: a prefill after 8 s idle takes the
  same time as back-to-back ones (the sysfs `pp_dpm_sclk` figure is a slow
  average, not the clock).

Not resolved. A dummy product to warm up costs more than it returns.

### Attention-layer extras: selection scores, the K-cache quantizer, the gates

Per attention layer (2.7K rows) the trace had 1.29 ms of block selection,
1.2 ms of KVarN quantization and 0.9 ms of output gate + rotation ahead of
`o_proj`; halogen's equivalents total about 2.2 ms for the whole layer.

- **Block selection** (`qsa_select_rows_mask`, one workgroup a row): its
  scoring was a scalar dot per thread. At prefill widths every row's per-head
  `q . key` is now one hipBLASLt GEMM (`[rows * heads] x [blocks]`, K =
  head_dim) and the kernel only applies the relu, the head sum and the
  top-k: 1289 us -> 113 us + a 260 us f32 GEMM. Skipped when no row has more
  blocks than the top-k keeps.
  - **This GEMM must stay out of the hipBLASLt tuner.** The tuner's class is
    (M, K, type) and this product's M is the prompt's block count: every new
    prompt length was a new class and paid the ~16 x 6 timing runs (~25-30 ms)
    for a 0.26 ms GEMM. It showed as the third request of the test script
    (a different length) running ~25 ms slower than the second, and would
    have hit every distinct prompt length when serving. f32 products are now
    excluded; the heuristic's first pick is the 0.26 ms one anyway.
  - **f16 scores are faster and were dropped.** An f16 GEMM read as f16 is
    ~125 us, but scores then differ by ~1e-3 relative and blocks move across
    the top-k boundary. Greedy long-context generations diverged from the
    in-kernel scoring's, and one of two misread a digit that the f32 scoring
    recalled. Two generations prove nothing either way; the f32 product is
    the kernel's own score up to summation order and costs 1.2 ms a prefill
    more, so that is what runs. The wt2 KLD (2048-token windows) does not
    see this path at all: every block is kept there.
- **KVarN tile quantizer** (`kvarn_quantize_tile`, 44 tiles of 256 x 128 a
  layer, ten Sinkhorn iterations over a tile read from global memory):
  1262 -> 522 us in the bench (1200 -> 577 in the prefill), records
  byte-identical (FNV over all records in `parity_kvarn_quantize_tile`).
  - `exp(-scale)` once per update in LDS, not once per element per pass:
    -6%.
  - The column pass reuses the variances the previous iteration's imbalance
    pass measured at those same scales (one of four tile sweeps an
    iteration), and min/max go through LDS atomics on the float bits (the
    values are >= 0) instead of four barrier trees: 1262 -> 939 us.
  - `#pragma unroll 16` on the sweeps, so the loads of a step are issued
    together (the sums keep their order): 939 -> 522 us. Unroll 32 and
    unrolling the final min/max pass: no better (562, 565).
- **Gates that write the projection's operand.** `o_proj` and the DeltaNet
  `out_proj` take a rotated bf16 activation; the gate before each wrote f32
  and a rotate-and-narrow launch re-read it. `qsa_gate_rotate_bf16` (gate,
  FWHT-256, bf16) and `gdn_gate_norm_rotate_bf16` (RMS norm x weight x
  sigmoid(z), two 128-wide heads a group, FWHT-256, bf16) do it in one
  launch, and the bf16 GEMM route accepts an activation typed bf16 as
  already rotated: 910 -> 494 us an attention layer, ~860 -> 421 us a
  DeltaNet layer. Both are bit-identical to the pair they replace
  (`bench_qsa_query_prep` asserts it).
  - The first DeltaNet version summed the norm's squares in lane order: 102
    of 2M bf16 words differed and the exact KLD moved 0.05853 -> 0.05914 --
    the routing-chaos amplification again, from a change at the last float
    bit. Summing in the reference kernel's order (strided partials, its
    xor tree, and the fused multiply-adds its loop compiles to) made it
    bit-identical and the KLD exactly the baseline. When a fusion can be
    made bit-identical cheaply, that beats arguing with the noise band.

### The routed tables: written where the kernels read them

The trace showed the device idle ~0.2 ms a layer between the shared expert
and the routed experts. Host timers around the router tap: 1.2 ms from the
picks arriving to the first routed launch. The first table upload was a
synchronous copy, which waits out everything queued -- the shared expert,
~0.8 ms, queued behind the router precisely so the host could work
meanwhile -- and the host then built the tile tables and the inverse map
with the device idle.

The sorted rows, the inverse map and both tile tables now go into the same
pinned buffer the picks arrive in, and the kernels read them there: no
upload, nothing blocks. Host time 1.2 -> 0.57 ms a layer, inside the shared
expert's window; idle gaps 0.36 -> 0.11 ms a layer (what is left is one-off);
layer span 24.45 -> 24.18 ms. KLD identical.

### Widening passes that only fed the next kernel

Two more places where a GEMM's bf16 product was widened to f32 for a kernel
that can read bf16 as well (all bit-identical, KLD unchanged):

- **The mixer's output projection into the next read.** `o_proj` /
  `out_proj` leave their product bf16 when the hyper-connection read after
  them is the fused f16-stream one, and that kernel
  (`hc_norm_read_rows_sh_ob`) widens on load: one 0.12 ms pass a layer gone.
- **The shared expert.** gate/up products unwidened ->
  `silu_mul_rotate_bf16` (SwiGLU written as the down projection's rotated
  bf16 operand, 15 us where two widenings, `silu_mul_f32` and a rotation
  took 82) -> down product unwidened -> `moe_shared_gate_b16`. 944 -> 773 us
  for the chain.

Layer span 24.18 -> 23.73 ms, 68 -> 63 launches a layer.

### The routed combine inside the next read

halogen's `k_slot_sum_scatter_norm` sums a token's expert outputs, writes the
residual streams and norms them in one kernel (1.09 ms); here that was
`moe_shared_gate` (0.14 ms), `moe_combine_sorted` (0.77 ms, one element a
thread, writing a combined f32 row) and then the fused read (0.79 ms) loading
that row back.

The MoE block is now left uncombined (`Owed::Routed`): the shared expert's
bf16 down product, its gate logits, the sorted f16 expert rows, and the
inverse map and weights already sitting in the pinned tap. The next read
(`hc_norm_read_rows_sh_rc`) gates the seed and runs the k-slot fmaf chain
on its own 8 elements a thread as it loads the streams -- the same
expressions in the same order, so byte-identical (`bench_hc_norm_read`
checks every output against the three-kernel path). A consumer that cannot
take it (the PLE flush, a non-fused read, the per-expert fallback)
materialises the f32 block with the old two kernels.

2.7K prefill 971/999 -> 947/976 ms; KLD identical.

## Negative: one pass for the MoE input's three conversions

The MoE input is converted three times per layer: plain f16 for the
router's GEMM (`convert_f32_to_f16`, ~125 us), FWHT-128 bf16 for the shared
expert (`mq_rotate_x_128_bf16`, ~100 us) and FWHT-128 f16 for the routed
experts (`mq_rotate_x_128_f16`, ~230 us). One kernel writing all three
(bit-identical) takes 185 us, so it saves ~270 us of conversion a layer.

End to end it LOSES 4-6 ms (tuner on 955/958 vs 950/953; tuner off 981/983
vs 975/976, three rounds on an idle machine). In the trace the routed
gate_up kernel got slower, 4.10 -> 4.35 ms: the separate f16 rotate ran
directly before it, so its activation (11 MB) was still in cache; written
up front, it is evicted by the router and shared-expert GEMMs before the
routed kernel reads it. On gfx1151 a conversion that runs just before its
consumer is partly paid back by cache warmth -- fuse producers into their
consumer, not into each other.

## The DeltaNet conv inside the recurrence

Per GDN layer (30 of 40) the 4-tap conv (`conv1d_silu_split_bf16in`, 0.88
ms) wrote q/k/v as f32 -- 89 MB at 2.7K rows -- for the chunked recurrence
(1.0 ms) to read back; halogen's single fused kernel is 1.13 ms.
`gdn_chunk_wmma_c16_w8_cv` takes the conv's bf16 input instead: it loads
the raw taps a chunk early and convolves them where it used to read the
conv output, and the conv ring is committed after it with the existing
state kernel. `parity_gdn_conv_fused` checks output, recurrent state and
conv state bit-for-bit against the two kernels and times both.

- **Bit-identity took two pinned orders.** Left to contraction, the conv's
  `w3*x + w2*p1 + w1*p2 + w0*p3` compiled to a different FMA order inside the
  recurrence (1% of outputs an ulp off); the conv kernel's order (found by
  matching its output against all 24 orders on the host: `w2*p1` first, then
  `w3*x`, `w1*p2`, `w0*p3`) is now written out with `fmaf`. Then q/k's L2
  sum of squares: the compiler contracts `k0^2 + k1^2` in either order at
  different inlined call sites -- the committed kernel itself used both, so
  no source order could reproduce it. It is now explicit FMAs in both
  variants, which moves the plain kernel by an ulp in some normalized values
  (mostly absorbed by the f16 staging): deterministic wt2 KLD 0.0585317 ->
  0.0585660, identical with the conv fused and not.
- **The cost was loads, not math.** First version: 1.74 ms in the model
  (net -0.15 ms). A fast reciprocal for the SiLU (not bit-identical) only
  bought 0.13 ms; moving the q/k conv out of the barrier-bound phase B bought
  nothing. Loading shared tap rows did: a lane's 8 v tokens (2j + hi) need
  only 18 distinct rows, not 32 scalar loads, and staging adjacent tokens
  per wave (2w, 2w+1 instead of w, w+8) makes q/k's taps 5 rows, not 8.
  Standalone: 1.88 ms (conv + recurrence) -> 1.69 -> 1.52 -> 1.48 ms.

2.7K prefill 951/954 -> 939/942 ms. `HIPFIRE_QWEN4EXP_GDN_CONV_FUSED=0` = the
separate conv.

## The down projection's input from the gate_up epilogue

The fused gate_up wrote f32 SwiGLU rows; `mq_rotate_x_f16` then read them back,
rotated each 256-wide group (signs, FWHT, 1/16, signs) and wrote the f16 down
operand: 263 us a layer. A gate_up workgroup owns exactly 256 output columns
(16 waves x 16), so `gemm_*_moe_tiles_f16_wmma_qgu*_r` does the rotation in its
epilogue: SwiGLU values go through LDS two token tiles at a time, each thread
takes 16 columns of a row, runs the in-register butterflies (strides 1-8),
then four `__shfl_xor` stages (16-128). Same stride order and the same f32
adds as the standalone kernel, so the operand is bit-identical (deterministic
KLD 0.05856598913669586 unchanged). Used where the down weights are FWHT-256
(`HIPFIRE_MOE_TILES_GU_ROT=0` = A/B).

Trap on the way: the first version looped `t0` with `#pragma unroll 1` and
indexed `acc[..][t0 + tt]` -- a runtime index, so the compiler put the whole
accumulator in scratch and the kernel took 19 ms instead of 3.8. Check
`.private_segment_fixed_size`, not just `vgpr_spill_count`.

Also tried and dropped (gfx1151, routed rows from a real 2.7K prompt):
- Two adjacent K-pairs a weight load (32 B a lane a step, +16 VGPRs):
  bit-identical, split gate_up 5.92 -> 5.49-5.59 ms, but the fused gate_up
  (the one that runs) 4.97-5.08 -> 4.94-4.98 and down 1.94-1.98 -> 2.00.
- Trunk GEMM 3.3 ms ours vs 2.66 halogen's with the same hipBLASLt variant:
  standalone it is 2.76-2.86 ms whatever the operand alignment (2 MiB, 64 KiB),
  and the GPU sits at ~2.77 GHz / ~116 W socket during prefill (gpu_metrics,
  no root needed). Still unexplained.
  Pre-filling the 512 MiB VRAM carve-out (so the operands land in GTT) changes
  nothing either: 2.95-3.05 ms both ways that session.
- Outlier-overlay selection in the o3 gate_up (a third of the dequant VALU:
  three compares and selects a byte permute) compiled out: 5.11-5.19 ms vs
  4.94-5.08 with it. The kernel is bound by its weight access (16 rows, 16 B
  each, per load instruction; 31 GB/s of weights), not by dequant VALU.

## Flash-Next: the conv-fused recurrence only while it fits in one round

Flash-Next shares this prefill path. Traced against halogen 0.22.1 on the same
2.7K prompts: 37.9 ms a layer against 28.3. The conv-fused DeltaNet kernel
(`gdn_chunk_wmma_c16_w8_cv`) took 3.46 ms there, against 1.14 (conv) + 1.31
(recurrence) unfused. One workgroup a head: HIP reports 2 a WGP x 20 WGPs = 40
resident, so Qwen4's 32 heads run in one round and Flash-Next's 48 in two.
`gdn_chunk_wmma_conv_fits` asks the occupancy API and the fused kernel runs
only when every head fits; Flash-Next 2.7K prefill 1819-1841 -> 1795-1806 ms,
Qwen4 unchanged.

Flash-Next gaps per layer that remain (ours / halogen, ms): routed gate_up
6.00 / 5.23, routed down 3.71 / 3.04, hyper-connection reads 3.47 / 2.20,
DeltaNet conv 1.14 / 0.48 (halogen's writes bf16), recurrence 1.31 / 1.16,
attention 1.51 / 1.13. Trunk GEMMs are level (10.8 / 11.4).

The separate conv then went from a (token, channel) cell a thread -- each bf16
row read four times, two bytes a load -- to two channels and eight tokens a
thread (`conv1d_silu_split_bf16in_t8_gfx1151`, same FMA order, bit-identical
per `parity_gdn_conv_fused`): conv + recurrence at Qwen4 shapes 1.88 -> 1.65
ms, Flash-Next 2.7K prefill 1794-1801 -> 1784-1791 ms. `HIPFIRE_CONV_T8=0` =
A/B.

Flash-Next never deferred its routed combine to the next read: only the
shared expert's bf16 hipBLASLt chain marked the seed deferred, and Flash-Next's
shared expert is oq4 with a low-rank residual (mmq kernels). The read now also
takes an f32 seed (`hc_norm_read_rows_sh_rcf`, OB 3: gate and the routed fmaf
chain as for the bf16 seed), so the fallback leaves its ungated f32 product in
`block_out`. Bit-identical: Qwen4 forced onto that fallback
(`HIPFIRE_QWEN4EXP_SHARED_BF16=0`, `_rcf` on 38 of 40 layers) scores the same
deterministic KLD with it on and off. Flash-Next 2.7K prefill 1792-1793 ->
1761-1769 ms. `HIPFIRE_QWEN4EXP_COMBINE_F32SEED=0` = A/B.

The gate_up epilogue rotation also takes 128-wide groups (`_qgu*_r128`):
Flash-Next's down experts are oqc128 (FWHT-128) and its intermediate is 640,
so the last workgroup is half live (stores guarded by column). Bit-identical:
Flash-Next wt2 KLD (kvarn4, tuner off) 0.08867508172988892 with and without.
Traced, gate_up + rotation 6.00 + 0.44 -> 6.25 ms a layer; the prefill change
(~9 ms) is inside run-to-run noise. Flash-Next is now 35.3 ms a layer traced
(was 37.9; halogen 28.3).

Flash-Next's shared expert (gate/up oq4 + low-rank residual, off the bf16
chain) ran its gate and up at A8: a rotation, an int8 quantize and an mmq GEMM
each, the same x twice (2.7 ms a layer with the Q8 down). At A16 the pair
takes the shared-x hipBLASLt route (one rotated bf16 x). Flash-Next wt2 KLD
(kvarn4, tuner off) and 2.7K prefill:

| shared gate/up | KLD | PPL | prefill ms |
|---|---|---|---|
| A8 mmq (was) | 0.08868 | 3.7778 | 1760-1767 |
| A16, bf16 products widened | 0.09090 | 3.7747 | 1705-1710 |
| A16, f32 products (hipBLASLt writes f32) | 0.08747 | 3.7686 | 1691-1692 |
| f32 products for every Opus GEMM with m <= 640 | 0.08723 | 3.7726 | 1730-1751 |
| f32 products for every Opus GEMM (untuned) | 0.08750 | 3.7840 | 2178-2191 |

So the bf16 product, not the bf16 activation, was what cost quality. Shipped:
A16 with f32 products, scoped to the shared expert's call (`Gpu::opus_f32_out`)
-- on Qwen4 the m <= 640 rule hit other GEMMs and cost 35 ms. f32-output
classes are tuned like the rest (`hblt_matmul_io`); only all-f32 products skip
the tuner. `HIPFIRE_QWEN4EXP_SHARED_A16=0` = the old A8.

Negative: the shared expert's Q8_0 down on the hipBLASLt f16 route with f32
products (instead of `gemm_q8_0_wmma_x64`, 0.68 ms a layer) gave no prefill
change (1630 vs 1629-1633 ms) and, untuned, an invalid KLD run (NaN products
from the default f16-in/f32-out candidate). Dropped.

(An apparent tuner-on `kld_eval` failure here was a stale binary still
carrying that dropped experiment. Rebuilt: tuner-on wt2 KLD Qwen4 0.0588,
Flash-Next 0.0878 -- valid, within the tuner's noise.)

Trunk GEMM gap, more ruled out: halogen's container ships the same ROCm 10.1.0
hipBLASLt code objects (identical md5 for the BB Tensile libraries and
`Kernels.so`), and under sustained prefill it runs at the same clocks as ours
(gfxclk ~2.73 vs ~2.74 GHz, fclk ~1.86 vs ~1.89 GHz; it draws 130 W to our ~115
at 97% vs ~90% GFX activity). Nontemporal (`glc slc dlc`) stores in the bf16
dequant kernels, so the GEMM's freshly written weights leave no dirty lines,
made Qwen4 prefill slightly slower (948-964 vs 934-941 ms). Left: hipBLASLt's
runtime UserArgs (workgroup mapping etc.), which the C API does not expose.
Tested through the C++ ext API (`GemmTuning::setWgm`) in a standalone harness:
wgm overrides move the 27B FFN shapes by <=1.5%, so that is not it either;
`setSplitK` overrides hang the GPU on these kernels (do not retry).

### K-split for activations past the Infinity Cache (Qwen3.8-27B)

Same FLOPs, different shape: 27B's gate_up (M=17408, K=5120, N=2735) runs at
44 TFLOPS, its down (M=5120, K=17408) at 31. The down's activation operand is
95 MB, past the ~32 MB Infinity Cache, so every M tile re-streams it from DRAM;
the gate_up's 28 MB fits. Two half-K GEMMs (the second accumulating into the
same bf16 output) keep each half resident: at the traced 1368-row chunk 8.2 ->
6.7 ms (4 chunks 6.9, 8 chunks 7.7). Separate bf16 partials summed later were
no faster; hipBLASLt's f32-output kernels for this shape are 3x slower (best
26 ms), so f32 accumulation inside hipBLASLt is not an option. In
`hblt_matmul_io` when the activation exceeds 32 MiB and K % 512 == 0
(`HIPFIRE_HBLT_KSPLIT=0` is one GEMM). 27B 2.7K prefill 5301-5369 -> 5155-5239
ms; wt2 KLD 0.02431 -> 0.02427.

Correction: "Qwen4 never meets the condition" was wrong. The check was a KLD
run, whose 2048-row windows put Qwen4's HC mix_down (M=256, K=8192) at
exactly 32 MiB, under the threshold; a 2.7K prefill is over it. There the
split doubled a small-M GEMM and cost ~100 ms (930 -> 1040 ms), shipped in
f70a939f8 until the fix restricted it to M >= 2048 (few M tiles re-stream the
activation cheaply). Lesson: time every model a shared dispatch change can
reach, at serving shapes, not only score it.

With the K-split the 27B's best prefill chunk moved from 2048 to 3072. A 2.7K
prompt was a 2048-row hipBLASLt pass plus a 687-row remainder under the
route's 1024-row floor, which runs W4A8 (iu4 GEMM + overlay + act quantize) at
~2.0 ms/row-layer-sum against the route's ~1.5. 2048 vs 3072 (s): 2.7K 5.25 vs
4.79, 3.6K 6.49 vs 6.50, 18.5K 37.5 vs 36.9; 4096 loses at 18.5K (39.4).
Splitting a prompt into even chunks (no sub-1024 remainder) would also fix
3.6K; not done -- the chunk loop is repeated across five call sites.

The 27B's attention-input activation was still quantized to int8 (plus its
interleaved-nibble and k-major forms, ~0.94 ms per layer) although every
projection off it took the bf16 route. `quantize_act_oq8_batched_interleaved`
now defers that work when the route takes the activation, and the two int8
prequant consumers run it on demand. 27B 2.7K prefill 4.81-4.92 -> 4.73-4.76
s; wt2 KLD identical (0.024273).

The 27B's compact qkv projection now writes `dn_qkv_batch` as bf16 straight
into the bf16-input t8 conv (built for Flash-Next) where nothing else reads
the f32 rows (no tape, tree or conv snapshot): per traced layer the widen pass
goes (bf16_to_f32_store 2.24 -> 1.70 ms) and the conv drops 0.72 -> 0.57 ms,
~44 ms per 2.7K prefill -- under the end-to-end noise, bit-identical KLD.
`HIPFIRE_QWEN35_QKV_BF16=0` keeps f32.

GEMM rate note: a constant-filled harness runs the 27B gate_up 11.0 ms; with
random data it is 12.3 ms, the in-situ time. Bit toggling costs power and the
GPU is power-limited, so constant-fill timings overstate hipBLASLt by ~10%.
In-situ the trunk GEMMs run ~39 TFLOPS, close to halogen's ~41: the 27B gap
is in the non-GEMM passes.

### Served 27B TTFT: the DFlash prompt seed

Served 27B TTFT ran ~0.3 s over the stdin daemon's prefill. The served model
carries a DFlash drafter, and its generate path seeds the drafter from the
prompt (my stdin A/B had missed it twice: the load key is `draft`, not
`dflash_draft`, and `max_think_tokens` forces plain AR). Traced, the seed
spent its time off the GPU: `scatter_hidden_block_to_interleaved` issued one
synchronous `hipMemcpy` per (prompt row, extract layer) -- 13.5K for 2711 x 5
-- and the host copy of the same rows (5 x 55 MB D2H plus a ~150 ms host
reshuffle) sat before the first token. Now one `hipMemcpy2D` per (layer, ring
segment), and the host copy (read by DDTree and ctx_slice drafts) downloads
right after the first token is emitted. 27B DFlash-path prefill 4.85-4.97 ->
4.62-4.80 s (the plain path's 4.67-4.74). Greedy output identical to the
previous build (two prompts, 160 tokens), tau 3.6-4.0.

### 27B attention and norm notes

`attention_prefill_kvarn_wmma` (27B full-attention layers, 9 ms in situ at
2.7K, 7.75 ms in its bench, 11.7 TFLOPS): dispatching longest-prefix query
blocks first changed nothing (7.80 ms), so the kernel is not tail-bound.
Counters (bench, 2.7K): waves wait 88% of cycles -- 25% on LDS (WMMA operands
re-read per 16-token sub-tile by every wave), 20% on the global K/V prefetch,
3% at barriers -- at 2 workgroups per WGP (57.6 KB LDS each). halogen's
Qwen4 attention runs a workgroup per (query token, KV head) over the whole
GQA group (`k_attn_qs_bt4x`, 3.77 ms/layer at 2.7K). A redesign, not a tweak;
it matters most at long context (quadratic).

`fused_rmsnorm_mq_rotate_awq` was built for one decode row and ran the
27B's 2.7K-row prefill at ~130 GB/s (818 us). A row-per-workgroup batched
form keeps each wave's FWHT groups in registers (coalesced float4, no LDS
staging): 576 us, but its sum of squares in another order moved wt2 KLD
0.02427 -> 0.02438. Summing in the original order (thread-strided partials,
same pairwise tree) costs a cached re-read of the row: 643 us and
bit-identical KLD. Shipped the bit-identical one.

## Result so far

| | 2.7K-token prefill, ms |
|---|---|
| start | 1947, 1962 |
| `_q` routed GEMMs | 1821, 1839 |
| + batched KVarN close | 1712, 1731 |
| + gate_up with gather and SwiGLU | 1635, 1659 |
| + threaded n-gram rows | 1599, 1616 |
| + rotate-and-narrow, shared rotated activation | 1522, 1526 |
| + owed write in the read | 1501, 1513 |
| + norm-read rewrite | 1457, 1466 |
| + shared expert on hipBLASLt | 1400, 1412 |
| + routed GEMMs: 16 waves, 8 token tiles, scale out of the operand | 1349, 1355 |
| + attention reads K/V as operands, no staging, loads fenced ahead | 1287, 1290 |
| + indexer projection on hipBLASLt f16; streams seeded on the device; n-gram rows gathered a layer early | 1241, 1241 |
| + routed expert outputs stored f16 | 1223, 1226 |
| + router picks through a pinned tap, shared expert behind the router | 1202, 1201 |
| + router and shared gate as one f16 hipBLASLt GEMM | 1178, 1179 |
| + hipBLASLt candidates timed once per small shape | 1153, 1152 |
| + f16 residual streams in the fused read | 1103, 1106 |
| + DeltaNet conv and gate norm read the GEMM's bf16 | 1074, 1078 |
| + attention query path in one launch | 1041, 1049 |
| + q/k L2 norm inside the DeltaNet recurrence | 1031, 1036 |
| + selection scores by GEMM, faster KVarN quantizer, gates write the rotated bf16 operand | 997, 1027 |
| + routed tables in the pinned tap buffer (no blocking upload) | 985, 1016 |
| + bf16 block output into the fused read; shared expert chain in bf16 | 971, 999 |
| + routed combine and shared gate inside the next read | 947, 976 |
| + selection-score GEMM kept out of the tuner (it re-tuned per prompt length) | 950, 958 |
| + DeltaNet conv folded into the chunked recurrence | 939, 942 |
| + down projection input rotated in the gate_up epilogue | 924-929, 933-934 |

Exact wt2 KLD 0.05846 through the rotate-and-narrow row (bit-identical
steps); 0.0582-0.0590 after (see the noise note above). With the hipBLASLt
tuner off the figure is deterministic: 0.05853 at the L2-norm row and,
identical to the last digit, at the last row.

### Negative: producers writing hipBLASLt's bf16 copy

The 27B converts each route-width activation f32 -> bf16 before hipBLASLt
(3 passes a layer, 1.24 ms). Having the producers (the row rmsnorm-rotate and
`rotate_x_mq_awq`) also write the bf16 copy into the hipBLASLt scratch, adopted
by `hblt_x16`, removed the converts but the producers slowed by about as much
(norm 643 -> 818 us: the extra 2 B/element write at ~170 GB/s). 27B prefill
within noise (4.64-4.69 vs 4.65-4.68 s), Flash-Next +10 ms, KLD identical.
Not shipped. Only dropping the f32 write as well would pay, and the f32
activation still has non-hipBLASLt readers.

### Qwen4 2.7K prefill vs halogen, per category (after the K-split fix)

Ours 934 ms vs halogen ~764. Gaps: routed gate_up tiles 164 vs 104 ms
(dequant/overlay-VALU-bound: an expert's ~85 rows already fit one 8-tile
entry, so there is no more amortization), GDN chunk + gated norm 58.7 vs
34, and the GDN qkv GEMM: the same hipBLASLt kernel and grid runs 3.3 ms
in our prefill, 2.86 isolated, 2.66 in halogen's. Writing the weights after
the activation (our order) costs ~3% in isolation; the rest is unexplained.
Routed down, HC mix GEMMs and attention are at parity or better.

### Weight first, activation last

hipBLASLt bf16 matmuls start faster when their activation is the freshest
write: in isolation (27B down half, 5120 x 2711 x 8704) 6.43 ms cold-idle,
6.87 with the activation written and then the weight (our order: convert or
SwiGLU-rotate, then dequant), 6.47 with the weight first. The compact routes
now expand the weight before converting / producing the activation (down,
gate, every `gemm_oq_compact_bf16_hipblaslt`). In-situ trace (last 60 layers
of a 2.7K 27B prefill): down half 7.09 -> 6.50 ms, qkv 7.46 -> 7.15, gate
12.39 -> 12.23; pf27 ~-1% (noisy), Flash-Next 2.7K 1714 -> 1690 ms, Qwen4
level (its qtip4 trunk rotates in the arch code first); KLD identical.
`HIPFIRE_HBLT_DEQ_EARLY=0` = old order.

Negative: overlapping the dequant with the previous GEMM on a second stream
(harness, 17408 x 2711 x 5120 + a 178 MB expansion): 13.43 ms overlapped vs
13.23 sequential -- the GEMM loses what the copy gains. Four-way K-split of
the 27B down (slab under 32 MiB): down 15.91 -> 15.66 ms/layer, not worth
two more bf16 roundings.

### 27B prefill attention: where the time goes, and a dim-split negative

`bench_kvarn_prefill_wmma 2711 2711` (27B shape): 7.77 ms. With the K/V
staging removed 5.71, with the math (S, softmax, P.V) removed 3.07: the
math is ~60%. A variant with 8 waves (a 16-row tile's two waves each keep Q
and O for 128 dims in registers; S's 16-step chain runs dims 0-127 on one
wave and continues the same accumulator on the other, so it stays
bit-identical; ~32 KB LDS, 3 workgroups a WGP instead of 2) measured
7.30 ms at 2.7K but 56.8 vs 55.2 ms at 16K context: not shipped. It still
sits at 256 VGPRs with spills, and the per-16-token step now has four
barriers. The structural cost is the 16-token sub-tile (three barriers and a
softmax per 16 tokens); a 32- or 64-token sub-tile changes the online
softmax grouping, so it cannot be bit-identical.

Negative: two DeltaNet chunk workgroups per CU. The 27B's 48 heads run
`gdn_chunk_wmma_c16_w8` in two rounds on 40 CUs (one 8-wave workgroup a CU:
229 VGPRs, 34.9 KB LDS). Unpadding the transposed K tile (30.8 KB) plus
`amdgpu_waves_per_eu(8)` (192 VGPRs, no spills) fits two a CU, one round --
and the kernel went 1.81 -> 1.96 ms. Same result for the 4-wave split.

### bf16-only producers (91faf234d, e2942bab1)

When every reader of a rotated activation is a hipBLASLt GEMM (the compact
bf16 route, no GDN tape), its producer -- the AWQ rmsnorm-rotate in front of
gate+up and qkv/z/beta/alpha, the AWQ rotate in front of both wo -- writes
only the bf16 copy hipBLASLt reads (same RNE as `convert_f32_to_bf16`), and
`hblt_x16` adopts it. Unlike the earlier side-write (f32 AND bf16, a wash),
dropping the f32 store pays: `rotate_x_mq_awq` 568 -> 151 us (its scalar f32
stores were the cost), four converts a layer gone, 27B busy 72.8 -> 71.7
ms/layer. KLD bit-identical. `HIPFIRE_NORM_X16_ONLY=0` = the old path.

Negative: one gate+up GEMM over `[W_gate; W_up]` (M = 34816). Isolated it is
23.96 vs 2 x 12.40 ms; in situ 24.35 vs 24.6 ms -- the second separate GEMM
already reads a cache-warm activation -- and nothing measurable end to end.

### Request wall, not just TTFT (68cad9fe7, 940ba78f5)

halogen's numbers here are client wall per request (`max_tokens=1`), and two
hipfire costs sat outside the reported prefill:

- 27B DFlash: after the first token the prompt's hidden rows were copied to
  the host (2.7K x 5 taps x 5120 f32, ~280 MB pageable D2H, 145-205 ms). Only
  DDTree reads that copy; now downloaded only with DDTree. 4.83 -> 4.65 s.
- Seam archs (Flash-Next, Qwen4): the shared decode loop fed the last allowed
  token through `decode_step` (with MTP a draft + verify) before re-checking
  `max_tokens`. FN 1.93 -> 1.75 s, Qwen4 0.98 -> 0.96 s.

Greedy 256-token outputs byte-identical for all three. Same-box halogen wall
(2.7K): 27B 4.31 s (0.21, no drafter) / 4.52 s (drafter), FN 1.39-1.43 s.

Negative: the 27B down projection on the routed-expert tile kernel. halogen
runs its K = 17408 down from 4-bit with its own f16-WMMA kernel (~37 TFLOPS)
where we expand to bf16 and use hipBLASLt (~32 TFLOPS: the activation is past
the 32 MB cache). The `_q` tile body as a dense "one expert" GEMM, with the
OqCompactG256 records (one per 256 columns, the 128-column stages reading each
twice) and the residual accumulated in the epilogue: 15.4 ms isolated (Oq4G256
without overlay: 13.7-14.1), 16.1 ms in situ against hipBLASLt's ~15.2 plus
the 0.97 ms dequant and 0.56 ms widening store. Net -0.4 ms a layer (~26 ms a
prefill), KLD 0.02432 vs 0.02427 (f16 activation). The overlay byte-permute
runs on every 128-column stage, and the body was shaped for ~85 rows an
expert, not 2.7K. Not kept.

Host idle inside one 2.7K prefill (kernel trace, gaps between launches): 27B
49 ms of 13.8 s, Flash-Next 198 ms of 6.9 s, Qwen4 105 ms of 2.85 s. Launch
overhead and syncs are not where the gap to halogen is; kernel time is.

Half-wave weight loads (`GMT_XH`, on). The WMMA needs the weight operand in
both half-waves, so lanes 16-31 loaded the same 16 bytes as 0-15. Now they
load the row's next 16-byte step and the halves swap with `v_permlanex16`:
half the load instructions, 32 bytes of each row's line per instruction.
Bit-identical (bench hashes equal). bench_moe_tiles at 21.8K rows: Qwen4
gate_up 5.58 -> 5.36 ms, down 2.46 -> 2.40, Flash-Next shape 7.29 -> 6.99.
In the model (2.7K): Qwen4 ~931 -> ~925 ms, Flash-Next ~1706 -> ~1684 ms.
Halving the instructions bought ~4%, so the cost is the 16 lines a load
touches, not the instruction count: only a tile-major layout addresses that.

Where the routed tile kernel's waves wait (rocprofv3 SQ counters, Qwen4
gate_up shape, 21.8K rows): 75% of wave cycles waiting -- 39% on vmcnt
(global loads), 16% on the VALU/WMMA pipe, 10% at barriers, 9% on LDS. The
vmcnt share is throughput, not latency: prefetching the half-wave loads 2 or
3 iterations ahead is level or slower (5.33 / 5.38 / 5.52 ms), as the old
loop's prefetch was. Negative: reading token tile t + 1 from LDS under tile
t's WMMAs (instead of a wait per tile) -- gate_up level, down 2.40 -> 2.61,
Flash-Next shape 6.99 -> 9.10 (register pressure).

More measured negatives (2.7K prefill):

- 27B DeltaNet `c16_w4` (two workgroups a head): 4.54-4.64 s vs `c16_w8`
  4.48-4.61. The w8 kernel is not round-limited: 232 VGPRs and 34.9 KB LDS
  fit 3 workgroups a WGP (60 slots, 48 heads); its time is the serial
  170-chunk recurrence a head.
- 27B `kvarn8` instead of `kvarn4`: 4.54-4.59 s vs 4.50-4.67. Attention
  cost does not depend on the KV width.
- Flash-Next `hc_norm_read_rows_sh_rcf` (MoE combine + HC norm, after the
  routed down): steady state 1.72 ms a layer against halogen's 1.13. The
  2.77 ms average in a 3-request trace is first-request cold outliers (3.8
  ms mean on request 1). Issuing all k = 10 gathered expert-row loads before
  the fmaf chain (bit-identical): Flash-Next level, Qwen4 +10 ms; reverted.
  In-situ counters: 66% of wave cycles waiting on vmcnt, 25% at barriers.

DeltaNet chunk kernel counters (`parity_gdn_conv_fused`, Qwen4 shapes, 2723
tokens; split 1.657 ms, fused 1.488): `c16_w8` waits 81% of wave cycles --
LDS 25%, barriers 17%, global loads 13%, VALU/WMMA pipe 8%, the rest
dependency stalls. Nothing is saturated: it is the serial 170-chunk chain a
head. The structural lever is C = 32 (half the serial steps), which needs the
double-buffered Ks/Qs/Kt/Ts/Ps (~72 KB at C = 32) cut under the 64 KB
workgroup limit. Not attempted; estimated ~1% of a Qwen4 prefill.

Tile-major expert nibbles re-measured with the half-wave loads (probe: the
kernel's nibble address only, synthetic weights; bench_moe_tiles, 21.8K
rows): Qwen4 gate_up 5.30 -> 4.47 ms, but Qwen4 down (K = 512) 2.42 -> 2.67
and the Flash-Next shape 7.05 -> 7.33. Only one projection of one model gains
(~25 ms of a Qwen4 2.7K prefill) for a second expert format and rewritten
decode kernels; not pursued.

### Quality against halogen, 27B (the "same quality" half)

300 random scored positions of the 27B bf16-teacher reference (wikitext-2,
24 x 2048, scored region: prompts of 1025-2047 tokens), sent as raw text to
both engines (tokenizer round-trip exact for all 300; prompt lengths equal).
halogen 0.21.0 `qwen38-27b-ht4` via `/v1/completions` `max_tokens: 1`
`top_logprobs: 20`; hipfire `Qwen3.8-27B--oq4.25++` kvarn4 via the stdin
daemon, `raw: true`, greedy. Agreement of the engine's top token with the
teacher's (leading spaces stripped: hipfire's server drops the first token's
leading space):

| | top-1 = teacher |
|---|---|
| halogen ht4 | 93.7% |
| hipfire oq4.25++ | 90.7% (its full-corpus `kld_eval` rate: 92.15%) |

Paired: hipfire right where halogen is wrong at 11 positions, the reverse at
20 (two-sided sign test p = 0.15). halogen's 4-bit Hadamard checkpoint is at
least as faithful as ours, so there is no quality margin to trade for speed
on this model. A KL estimate from halogen's top-20 is not a bound over a
truncated distribution and was not used.

### Quality against halogen, Qwen4

Same paired test, 1,000 positions, raw prompts of 1,025-2,047 tokens from the
bf16 teacher's wt2 reference; halogen 0.22.1 `qwen4-35b-a3b-ht4` against the
served `--oq4` file (both greedy, one token).

| | top token = bf16 teacher's | top token = the text's |
|---|---|---|
| halogen ht4 | 89.0% | 55.3% |
| hipfire oq4 | 89.7% | 55.4% |

Paired: 49 positions only halogen has right, 56 only hipfire (sign test
p = 0.56). The two files are level on this measure.

## Second copies of the weights for prefill (`prefill_weight_copies`)

The prefill's layouts differ from decode's, so the daemon now builds a second
copy of some weights while idle, where 20 GiB would stay free. 2.7K-token
prompt, ms, same binary, setting off / on:

| model | off | on | copies |
|---|---|---|---|
| 27B | ~4,640 | ~4,215 | 49 GB, every Opus projection as bf16 |
| Flash-Next | ~1,690 | ~1,650 | 6.5 GB, the same; no expert copies (too large) |
| Qwen4 | ~926 | ~912 | 3.2 GB, the same, plus 11 GB tile-major gate_up |

- **bf16 projections.** hipBLASLt takes bf16, so every prefill unpacked every
  compact weight into scratch first (27B: ~260 ms a prompt). Same values, so
  the output does not change: a process repeats its tokens with and without
  the copies. Across processes the tuner may pick another kernel and a greedy
  tie can break differently, with or without this.
- **Tile-major gate_up** (`gemm_moe_tm_f16_wmma.hip`): a wave owns four 16-row
  weight tiles by three token tiles, so one weight load serves three WMMAs and
  one token load four. Bench 4.92 -> 3.64 ms; in the model 4.05 -> 3.33 (3.71
  with a real routing's uneven rows, where half the entries are not full).
  The shipped kernel keeps up to three overlay outliers per 128 columns; this
  one holds one per 16 columns in 3 significant bits, so a prefill's KLD goes
  0.0586 -> 0.0612 (top token as the bf16 teacher's: 90.2% -> 89.7%).

Negatives, all gate_up at Qwen4's shape:

- plain 4-bit gate_up, no outliers: KLD 0.0697, rejected
- 8-bit tile-major copy: 4.38 ms (bandwidth)
- two weight tiles by 6 or 8 token tiles, so fewer partial entries: 6.7-7.0 ms
- scheduler strategies `iterative-minreg` / `topdown` / `iterative-ilp` /
  `max-ilp`: 3.73-4.06, the default is best
- weight operands without the `v_bfi` rebuild on the shipped kernel: no gain

### On the service

- The service set no `LD_LIBRARY_PATH`, so it ran on the distro's HIP 7.1
  instead of `/opt/rocm` 10.1 (which hipBLASLt and hipcc came from). 27B
  request wall: 7.1 ~4.44 s, 10.1 ~4.34 s. `hip-bridge` now looks in
  `/opt/rocm` before the distro's versioned library.
- For a while the copies made service requests slower (4.75-5.1 s against
  ~4.6 without), while the same load offline took 4.2. Offline ruled out the
  context size, drafter, fragment allocator, binary and environment. After
  later restarts it was gone (4.3-4.4), cause unknown; free 2 MiB pages were
  scarce at the time, and the copies now ask the kernel for them first
  (`pool::free_huge_pages`), but one slow run already had that.

## 2026-12-11: DeltaNet kernel, matmul routes, n-gram reads

Prefill ms offline at 2.7K, weight copies on (the DeltaNet kernel is shared by
all three models; 27B timings vary by more than its saving):

| | before | after |
|---|---|---|
| Qwen4-35B-A3B | ~905 | 839-846 |
| Flash-Next | ~1668 | 1606-1618 |
| 27B | 4203-4355 | 4254-4319 |

- **DeltaNet chunk kernel** (`parity_gdn_conv_fused`): 1.48 -> 0.98 ms a layer.
  It was called latency-bound before because each wave waits 81% of the time,
  but with four waves a SIMD was ~76% busy: cutting instructions did help
  (4431 -> ~3300 in the loop). `exp2`/`rcp`/`rsq` instructions for the library
  calls, permlanes for `__shfl_xor` (which goes through LDS), uniform bounds
  checks per chunk instead of per element, uniform base pointers with 32-bit
  lane offsets. Error against the serial reference is unchanged (out rel_l2
  4.6e-4); it is no longer bit-identical to the two-kernel form, so that check
  now takes a tolerance.
- **bf16 matmuls with an f32 output** take hipBLASLt as a bf16 product plus a
  widening store: its own bf16 -> f32 solution took 16 ms against 3.
- **Flash-Next's shared expert** used that bf16 -> f32 solution for gate/up and
  the one-tile Q8_0 GEMM for down; both now run f16 (GPU span 1645 -> 1614 ms).
- **Copies under 24 MB are no longer kept**: a weight that small is still in
  the 32 MB cache when the GEMM reads it fresh from its expansion, which beats
  a copy in DRAM. Qwen4 keeps 41 (1.4 GB) instead of 396 (3.2 GB), superseding
  the counts above.
- **N-gram rows** are read on background threads from the start of the prefill.

wt2 KLD: Flash-Next 0.0870 (0.0872 before), Qwen4 0.0613 with tile-major copies
(0.0612 before), 27B 0.0243.

Qwen4 against halogen again, with the tile-major gate_up copies in use (the
earlier comparison predates them): 998 of the same 1,000 positions, top token =
the bf16 teacher's: halogen 89.0%, hipfire 88.7%. Paired: 56 only halogen, 53
only hipfire (sign test p = 0.85). Top token = the text's: 55.2% and 54.9%.
Still level.

### Work the first token does not wait for

Two things ran before the first token and need not have.

- **The MTP head's prompt rows** (26 ms Qwen4, 34 ms Flash-Next) were queued
  between the logits and the argmax. The last chunk's now run at the first
  decode step, so this moves the cost rather than removing it, except for a
  request that stops at one token.
- **The last layer past its token mixer** ran for every row; only the last
  row's output is read. On the 27B (no reader of the rest) the other rows'
  output projection and MLP are gone. On Qwen4 / Flash-Next the last row
  takes decode's path, and the MTP head, which reads every row's streams,
  has the rest done with the deferred rows above.
  `HIPFIRE_QWEN4EXP_LAST_ROW=0` is the debug way back.

Prefill ms offline: Qwen4 839-846 -> 804-812, Flash-Next 1606-1618 ->
1579-1583, 27B 4254-4319 -> 4083-4241. Greedy text with and without the
last-row change: 6 of 8 answers identical, two differ late (200 and 60
tokens; drafted decoding does not repeat exactly); decode tok/s no lower.

### Paired request wall, both servers rested (supersedes earlier scoreboards)

The GPU runs into its ~134 W limit on the 27B, so back-to-back requests drift
slower (4.2 -> 4.7 s) and runs taken under different loads do not compare.
Same prompts, 25-30 s of rest before each, `max_tokens` 1, halogen 0.22.1,
one model loaded at a time (hipfire at ebed8af2c; Qwen4 and Flash-Next timed
in one service session):

| | hipfire | halogen | hipfire behind |
|---|---|---|---|
| Qwen4-35B-A3B | 0.817-0.830 s (2705 tok) | 0.730-0.742 s (2727 tok) | 12% |
| Qwen3.8-27B | 4.18-4.24 s (2715 tok) | 4.05-4.06 s (2757 tok) | 4% |
| Flash-Next oq4 | 1.62-1.63 s (2757 tok) | 1.44 s (2757 tok) | 13% |

So the 27B was never level: the 4.31 s held against it came from unrested runs.

The weight copies of a loaded 27B (48 GB) also left the next model half its
expert cache (Qwen4 0.82 -> 1.2 s) and led to the 27B's eviction. A load now
drops all of them first.

### The slow 27B: matmul scratch moved by a longer prompt

The unexplained slow spells above (4.6-5.1 s against 4.2) start at the first
prompt even three tokens longer than any before, and then last: with the
drafter loaded, eight requests in a row took 4139 4186 **4693** 4714 4732 4730
4720 4739 ms, the third being 2716 tokens after 2713. Per kernel only the
hipBLASLt GEMMs change (3412 -> 3944 ms a prefill). The route's activation and
output scratch was sized exactly, so the longer prompt reallocated it, after
the weight copies had taken the free 2 MiB pages (and leaked the old buffer:
`DeviceBuffer` has no `Drop`). It now grows by a quarter over the need and
compacts first: 4126 4206 4274 4308 4309 4306 4304 4306. What is left of the
drift is the power limit.

Served requests met this at once, offline tests (same three prompts) hardly
ever, which is why the binary, drafter and environment all looked innocent; the
earlier offline "drafter" test passed a key the loader ignores (`draft`, not
`dflash_draft`), so it never loaded one.

Superseded guess: fb97b798e blamed the memory of the weights and copies and
compacts before a load. Right after that deploy the 27B still took 4.6 s with
85 GB free in large blocks, so by itself that fixes nothing measured here.

### Fused query rows, request overheads (27B level with halogen)

- The residual add of a compact GEMM now happens in the norm that reads it
  next, and a full-attention layer's Q goes GEMM -> normed, RoPE'd, rotated in
  one pass. Kernels other than GEMMs, 2.7K: ~630 -> ~560 ms.
- A reply waited for the last token's K/V write, a whole forward (67 ms on the
  27B), before `done`. It is now written after.
- Every request waited 10 ms for others to batch with: now 2 ms.
- Flash-Next's 5.3 GB of weight copies missed the 20 GiB memory reserve by
  0.3 GB on the service; the reserve is 18 GiB now.

27B request wall after the first: 4.054 / 4.056 / 4.056 s undisturbed (4.43 to
4.84 in three runs that other work on the machine disturbed), 0.22.1 halogen
4.05-4.06 on the same text. The other changes are not timed yet.

Notes: `freq1_input` is a slow running average (it reads ~1400 MHz in a 0.8 s
request whatever the clock does), so the MHz comparisons above mean nothing for
short requests. `k27`'s KLD runs a Q8 KV, so it does not cover the KVarN path.

**Removed: compacting before a load (fb97b798e).** With host memory fragmented,
its tens of GB of huge-page mapping stalled the host long enough for the host
guard (memory-pressure stalls, not free memory: 48-54 GB was available) to
unload the 27B while its copies were being built, twice, and then refuse it
(503). The copies now compact one weight at a time and pause while the host is
stalled over 3% (peak over a whole build: 5%, the guard acts at 10%).

**Negative: the hyper-connection read by row blocks.** norm/rotate -> mix_down
-> mix_up -> input_map over blocks that fit the 32 MB cache, so each step's
output is cached for the next. 2.7K prefill, ms, 1 / 2 / 4 / 8 blocks: Qwen4
803-813 / 813-821 / 820-827 / 833-838; Flash-Next 1567-1630 / 1595-1604 /
1630-1635 (1 / 2 / 4). Smaller GEMMs lose more than the cache returns.

**Timing trap.** A crashed timing script's sampling thread kept polling the
GPU's sysfs sensors: Qwen4 0.88-1.01 s with it, 0.82 without. And the 27B takes
~4.3 s when another large model is loaded: its copies do not fit beside it.

**Negative: an output-side rotation for routed gate_up.** halogen stores its
experts as plain 4-bit, rotated on both sides; ours are rotated on the input
side with outlier overlays. Relative weight SSE of six Qwen4 experts, 4-bit at
group 128 (`two_sided_expert_study`): no overlay 0.01113, 1 entry 0.00879, 3
entries 0.00686; rotated on both sides 0.01114, with 3 entries 0.00686. The
input FWHT alone already leaves nothing to spread. Nor is the overlay what the
kernel waits on: tile-major gate_up in `bench_moe_tm` is 3.70-3.80 ms without
escapes, 3.88-3.95 with (2-6%, ~5 ms of a prefill). The gap to halogen's 2.6 ms
a layer is in the kernel, not the format.

### LDS bank conflicts in the tile-major gate_up (131 -> 114 ms)

Ablating one part of the kernel at a time moved nothing by more than ~10%: it
was near three limits at once. Alone, memory takes ~3.0 ms of its ~3.7, WMMA
~2.9, and reading the staged tokens back from LDS ~3.2 -- the last because the
rows were 128 halves apart, so the 16 rows a wave reads lie in one bank.
Padded to 144 halves (as the row-major kernels already were): bench 3.60-3.68
-> 3.25 ms, Flash-Next's shape 5.15 -> 4.45, outputs unchanged. In the model,
A/B in one session: 131 -> 114 ms traced (halogen's: 104), the traced prefill
813-835 -> 795-799. (An older trace had 137 -> 111 and 826 -> 790: not paired.)

Rested request wall after it, one model loaded, quiet machine: Qwen4 0.812-0.820
s (now with its chat template, 2727 tokens as in halogen's 0.730-0.742), 27B
4.073-4.117 (halogen 4.05-4.06). Flash-Next did not get a clean run: batch jobs
held 33 GB beside its 78 and the host's memory guard unloaded it.

### 27B: f16 residual rows

Between flush points the residual stream now stays f16, packed at the start of
each row of `x_batch`: the AWQ norm that applies a deferred add reads and
writes half the bytes. `residual_unpack_rows` brings it back to f32 where
something else reads it (launches are checked for a pointer into it). Norm
0.69 -> 0.49 ms, ~26 ms a 2.7K prefill traced, 25-50 ms on matched prompts;
wt2 KLD 0.02438 -> 0.02435. `HIPFIRE_RESIDUAL_F16=0` keeps f32.

Negative: spreading `attention_prefill_kvarn_wmma`'s LDS rows over banks. 7.8
-> 7.8-9.4 ms for the variants that ran correctly.

### 27B against halogen, alternating in one session

hipfire (e3ae25062), halogen 0.22.1, hipfire, halogen; same text, one token,
30 s rests, first request of each start dropped. The template differs, so the
prompt is 2,715 tokens here and 2,757 there.

| | best | median | median per prompt token | n |
|---|---|---|---|---|
| hipfire | 4.091 s | 4.129 s | 1.521 ms | 12 |
| halogen | 4.185 s | 4.243 s | 1.539 ms | 10 |

hipfire is 2.7% faster on the text, ~1.2% per token, at a lower KLD (0.0243
against 0.0279). Both run slower than in earlier sessions (3.97 and 4.05 s at
best), and both have runs other work on the machine disturbed. Prefill only.

### Rows a power of two apart: pad the GEMM operands

hipBLASLt ran Qwen4's 8192 x 2048 matmul at 31 TFLOPS where it reaches 45 on
other shapes. The packed bf16 rows of W and x start 4 KiB apart, so the rows a
tile reads collide in the caches. 64 spare elements a row (`bench_hblt_shape`,
`WPAD` / `XPAD` / `YPAD`), N = 2726:

| M x K | packed | W padded | W, x, y padded |
|---|---|---|---|
| 8192 x 2048 | 2.88-3.14 ms | 2.53-2.67 | 2.40-2.45 |
| 4096 x 2048 | 1.29-1.32 | 1.31 | 1.18-1.19 |
| 2048 x 4096 | 1.28-1.29 | 1.26 | 1.17-1.20 |
| 256 x 8192 | 0.53-0.55 | 0.54 | 0.41-0.43 |

5120 x 8704 read out of 17408-wide rows (the 27B's split down): 7.4-7.5 ms, 6.4
with x padded. Shipped for expanded weights and for the 16-bit activations of K
>= 1024 their producers write (`w_stride`, `x_pad`): Qwen4 2.7K prefill 795 ->
757 ms in three pairs, wt2 KLD bit-identical (0.0587904). 27B 4.16 -> 4.06 s.
`HIPFIRE_HBLT_WPAD` / `_XPAD` = 0 packs them. The products (y) are still packed.

Negative: the same 64 spare elements on the token rows Qwen4's tile-major
expert gate_up kernel reads. Prefill 757.8 -> 755.3 ms over three alternating
pairs (0.3%), KLD bit-identical. Not kept.

### Rested walls with the padding (2.7K tokens, one token, 30 s rests)

27B 3.80 s (halogen best 4.05), Qwen4 0.768-0.775 (halogen 0.730-0.742),
Flash-Next 1.55-1.56 once its n-gram rows are in the page cache. A Flash-Next
request that reads them from disk (17-377 MiB) takes 1.65-2.37 s whatever the
prompt; the spread in earlier Flash-Next walls is that, not the text.

### Flash-Next against halogen per stage, after the padding

Traced on the same 2.7K prompts, ms a layer (hipfire / halogen 0.22.1): routed
gate_up 6.02 / 5.23, routed down 3.51 / 3.04, trunk GEMMs with our rotate and
convert passes ~13.3 / ~12.45, sparse attention (averaged over all layers)
~1.9 / ~1.2, DeltaNet 1.97 / 1.23, hyper-connection kernels 3.91 / 3.71.
Busy 1511 / 1360 ms.

- The fused gate_up leaves the last of its three 256-column workgroups half
  idle at Flash-Next's 640 columns, but that costs nothing: bench time goes
  6.41 / 8.08 / 9.44 ms at widths 1024 / 1280 / 1536, flat 22-23 TFLOPS.
- The DeltaNet kernel rewrite made the conv-fused kernel fit Flash-Next's 48
  heads in one round, so it runs fused again. Fused and separate measure the
  same after warm-up (1485-1489 ms against 1485-1489, one pair 1490 / 1525).
- `attention_qsa_prefill_wmma` takes its 64-row query blocks heaviest (longest
  prefix) first: bench at 2757 rows 7.79 -> 7.47 ms (32 heads), 3.99 -> 3.76
  (16), outputs bit-identical.
- Partial tile-major gate_up copies for Flash-Next were left out: with the model
  loaded about 8 GB is free past the 18 GiB reserve, ~9 of 48 layers.

Negative: the tile-major gate_up kernel reading Flash-Next's row-major experts
directly (no copy), each lane loading its four rows' 8-byte pieces and forming
the copy's scale ratios itself. Bit-identical to the copy's kernel, but 15.0-15.5
ms against 6.4-6.9 for the copy and 7.7 for the shipped `_qgu` kernel
(`bench_moe_tm`, 27.6K rows at Flash-Next's shape), with no spills and 31.7 KB of
LDS. The layout is what makes the tile-major kernel fast, as the earlier probe
found. (A probe here first said otherwise: `bench_moe_tm` reads the kernel source
at run time, and the script restored the file before timing, so it timed the
unchanged kernel twice.)

One rotation for the shared and routed experts (Flash-Next). The shared
expert's gate/up and the routed gate_up both rotated the same normed rows
with FWHT-256 and narrowed them to f16, once each (0.16 + 0.25 ms a layer).
The shared expert now writes that rotation into `m_x` with the hipBLASLt row
padding, hands it to the shared-x route as a pre-rotated `F16` operand, and the
routed tile kernel reads the same rows through a new `xpad` stride argument.
Paths that read packed rows (tile-major copies, other groups, the unfused
fallback) still rotate for themselves. Flash-Next 2.7K prefill, stdin daemon
after warm-up: 1509 / 1510 ms -> 1470 / 1474 ms; wt2 KLD bit-identical
(0.08700091 both). `HIPFIRE_QWEN4EXP_ROT_ONCE=0` = A/B.
Qwen4 (which takes the tile-major copies, so only its shared expert reuses
nothing new) is neutral on time (752 / 745 / 752 vs 752 / 756 / 756 ms) and its
wt2 KLD is bit-identical with the hipBLASLt tuner pinned off (0.05879037 both;
with the tuner on, runs differ by the tuner's picks, not by this change).

Negative: the shared expert's chain kept in f16 (gate/up products left f16,
an f16 SwiGLU, the Q8_0 down reading that f16 directly) to skip two widening
passes and a narrowing pass. Flash-Next 1465 / 1473 / 1464 / 1474 ms against
1477 / 1481 / 1470 / 1480: about 5 ms. But wt2 KLD went 0.08700 -> 0.08772,
not bit-identical as the arithmetic suggested, so the f32 chain stays.

## First generation comparison (preview, one run each)

`benchmarks/engine_compare.py`, tests pg512,1 / pg512,128 / pg2048,512 /
pg8192,512, one run after a warm-up, halogen 0.22.1 in podman then the hipfire
service, each engine's default speculative decoding. Decode tok/s:

| model | engine | pg512,128 | pg2048,512 | pg8192,512 |
|---|---|---|---|---|
| Qwen4-35B-A3B | halogen | 81.7 | 93.4 | 93.5 |
| Qwen4-35B-A3B | hipfire (MTP k=7) | 81.0 | 101.8 | 91.8 |
| Qwen3.8-27B | halogen | 29.3 | 44.6 | 43.3 |
| Qwen3.8-27B | hipfire (DFlash2) | 15.0 | 14.9 | 14.6 |
| Flash-Next | halogen | 80.6 | 91.5 | 93.4 |
| Flash-Next | hipfire (MTP k=3) | 31.9 | 46.8 | 41.7 |

- The halogen prefill column of this run is void: halogen served every timed
  request from its prefix cache (time to first token 12-27 ms at 8K), because
  calibration, warm-up and timed runs sent the same prompt. The script now
  leads every request with its own serial, so no prefix cache can hit.
- hipfire's 27B decodes at plain-AR speed when served (15 tok/s), while the
  same binary in the bare stdin daemon runs the Dec 2 DFlash2 task mix at
  33-65 tok/s (tau 2.0-5.5, a little above the Dec 2 figures). Cause: the
  served config has `thinking: on` with `max_think_tokens` 32768, and any
  thinking request with a think budget was routed to AR because DFlash cannot
  continue past a forced `</think>`. With a 32K context that budget can never
  be reached. Now only a reachable budget (below both max_tokens and max_seq)
  forces AR: the same thinking request goes 15.2 -> 56.8 tok/s (tau 4.36), and
  a 64-token budget still takes AR. DFlash also used to refuse any request
  whose max_tokens ran past the context (the server sends 131072 when the
  client sets none); it now truncates the budget like the AR path.
- Flash-Next's gap is the known drafter-acceptance one (the stock MTP head
  collapses past draft 1; halogen ships trained heads).

### DFlash-path prefill A/B (Qwen3.8-27B, bare daemon, 2995-token prompt)

Hypothesis: the DFlash hidden-ring staging rows are sized before the wide
prefill route is known, capping DFlash prefill chunks at 512 rows and missing
the hipBLASLt route. Rejected:

| path | prefill_ms (3 requests) |
|---|---|
| AR, no draft | 4681 / 4689 / 4710 |
| DFlash (oq8+ draft) | 4625 / 4505 / 4619 |
| DFlash, `HIPFIRE_PREFILL_MAX_BATCH=3072` | 4933 / 4744 / 4741 |

The drafter costs nothing in prefill. The served pg2048 TTFT of 5.7 s
measured right after deploying the thinking-bypass fix is therefore not a
DFlash prefill cost; it is being re-timed under the GPU lock.

Re-timed under the lock (served, pg2048,512, 2 runs): TTFT 3058 / 3010 ms,
decode 512 tokens in 13.2 / 17.7 s (38.9 / 28.8 tok/s, prompt-dependent
acceptance). The 5.7 s was contention; the 27B keeps its prefill lead with
DFlash on (halogen 0.22.1 ~3.1 s at this size, to be re-timed with the
nonce fix).

### True halogen prefill (0.22.1, per-request nonce, one run each)

TTFT in ms, halogen vs hipfire (hipfire from the served preview; 27B pg2048
re-timed with DFlash on, pg8192 still from the AR-path preview):

| model | pg512 | pg2048 | pg8192 |
|---|---|---|---|
| Qwen4 halogen | 190 | 531 | 2100 |
| Qwen4 hipfire | 225 | 582 | 2476 |
| 27B halogen | 967 | 3147 | 11649 |
| 27B hipfire | 1132 | 3010 | 13403 |
| FN halogen | 406 | 1118 | 3941 |
| FN hipfire | — | 1521 | 4922 |

Halogen decode (tok/s, pg512,128 / pg2048,512 / pg8192,512): Qwen4 83.8 /
109.2 / 90.8; 27B 33.6 / 46.3 / 44.4; FN 67.9 / 84.1 / 78.6.

With the prefix cache defeated, halogen is ahead on prefill everywhere except
the 27B at 2K: Qwen4 by 10-18 %, FN by 25-36 %, and the 27B by 15 % at 8K and
17 % at 512. The gap grows with context on Qwen4 and the 27B, which points
at attention / long-context work rather than the GEMMs.

## Row-sparse QSA prefill attention

Kernel trace of a 10.6K-token Qwen4 prefill: `attention_qsa_prefill_wmma`
took 458 ms (13 % of the device time), and 18.3 ms a layer for the last 2428
rows against 4.85 ms for 2604 rows at a 2.6K prefix -- linear in the prefix
per row, although the indexer budget caps each row at 2048 keys (512 blocks
of 4). The kernel gives a wave 16 rows of one head and skips a 16-key tile
only when no row of the 16 admits a key of it; the union of 16 rows' 512-block
selections, at 4-key granularity, is nearly every tile.

`attention_qsa_prefill_sparse` gives a wave 2 rows x the 8 query heads of one
KV head (still 16 WMMA rows, the same K reuse) and walks only the blocks one
of its 2 rows selects, 4 gathered blocks a 16-key tile: K is read per lane, so
gathering costs nothing; V comes from the same 16-key dim-major tiles, one
8-byte load per block and dim (one 32-byte load when the 4 blocks are one
aligned run). Routed for 8 heads a KV head under a ratio-4 mask;
`HIPFIRE_QSA_PREFILL_DENSE=1` keeps the 16-row kernel.

`bench_attn_splitk_rows` `SPARSE=<prefix>,<rows>` (16/2 heads, top-512 blocks
of a smooth random score a row), gfx1151:

| prefix, rows | 16-row | row-sparse | max abs diff |
|---|---|---|---|
| 2604, 2604 | 3.17 ms | 3.22 ms | 3.7e-6 |
| 10620, 2428 | 15.05 | 6.35 | 4.2e-6 |
| 32768, 4096 | 72.4 | 18.9 | 3.5e-6 |
| 131072, 4096 | 187.3 | 24.9 | 4.0e-6 |

In the model (stdin daemon, kvarn4, two loads each): 2.6K 732 -> 735 ms
(noise), 10.6K 3473 -> 3309 ms (-4.7 %). The 16-row kernel's cost grows with
the square of the context, so the gain grows with it: this is what the
max-context test needs. Flash-Next (24/2 heads, 12 a KV head) does not fit
16 WMMA rows by whole rows and keeps the 16-row kernel for now.

### Flash-Next: 1 row x 12 heads

The same kernel as a template over (heads a KV head, rows a wave):
`attention_qsa_prefill_sparse12` gives a wave 1 row x the 12 heads of a KV
head, 4 of its 16 WMMA rows idle. Bench at 24/2 heads (prefix, rows: 16-row
vs row-sparse, ms): 2048 3.13 / 4.49; 2714 5.24 / 6.68; 4096 11.06 / 11.86;
6144, 2048 rows 12.23 / 8.12; 10620, 2428 23.2 / 11.1; 32768, 4096 105.6 /
27.0; 131072, 4096 294.3 / 33.3. Max abs diff <= 5.2e-6 everywhere. Routed
past a 4096-key prefix only.

Flash-Next prefill (stdin daemon, kvarn4, two loads each): 2.6K 1502 ->
1475 ms (noise; same kernel below 4096), 10.6K 6889 -> 6241 ms (-9.4 %).

### Qwen4 MTP head: upstream retrain (Dec 7-8 revision)

The upstream Qwen4-35B-A3B repo replaced its MTP weights (two "Update MTP
weights" commits, final revision c93e56b8). All 31 `mtp.*` tensors changed
(relative L2 difference 0.5-69 % against the original head). Quantized the same
way as our fine-tuned head (31 tensors, `--include-prefix mtp. --format oq8`)
and A/B'd through the stdin daemon (six chat prompts, mtp_k 7, kvarn8, greedy):

| head | threshold | tok/verify | rows/verify | hmean tok/s |
|---|---|---|---|---|
| our fine-tune (deployed) | 0.6 | 2.54-2.60 | 3.05-3.20 | 89.0 / 91.2 / 92.9 / 93.2 |
| upstream retrain | 0.6 | 3.01-3.06 | 4.34-4.39 | 89.5 / 91.0 |
| upstream retrain | 0.45 | 3.22 | 5.60 | 82.6 |
| upstream retrain | 0.75 | 2.91-2.97 | 3.64-3.74 | 96.2 / 95.6 / 96.4 |
| upstream retrain | 0.85 | 2.77 | 3.25 | 94.0 |

The retrained head chains deeper than our fine-tune (later-depth acceptance
0.83-0.91 at 0.75) with a slightly lower first draft (0.72-0.77 vs 0.75-0.78).
At our head's 0.6 cutoff it drafts too many rows and the gain is spent; at 0.75
it is +3-4 % against the deployed head in a paired run. Deployed with
`mtp_draft_min_prob` 0.75 in the sidecar metadata. Greedy verification keeps
the output unchanged.

### DeltaNet at 48 heads: one round instead of two

Flash-Next's DeltaNet ran 60 % slower than halogen's per layer. Head sweep of the
conv-fused chunk kernel (`parity_gdn_conv_fused`, now `GDN_HEADS`/`GDN_KHEADS`,
2600 tokens): 8 / 16 / 32 heads 0.69 / 0.74 / 0.96 ms, 48 heads 1.83, 64 1.94,
96 2.90. Time steps with the number of rounds, not the work: one 8-wave
workgroup a head, and the kernel took 256 VGPRs, so a SIMD held 5 waves and a
WGP two workgroups — 40 on gfx1151's 20 WGPs, so 48 heads ran 40 + 8.

- Splitting a head over two 4-wave workgroups (slices 2) is slower everywhere
  (32 heads 0.94 -> 1.98 ms): residency is per workgroup, and the shared
  per-chunk prep runs twice.
- `amdgpu_waves_per_eu(6)` on the conv-fused build (`_cv6`): 240 VGPRs, no
  scratch, three workgroups a WGP. 48 heads 1.82 -> 1.22 ms (2.6K), 3.6 -> 2.41
  (5.2K), 0.87 -> 0.62 (1.3K); bit-identical. 32 heads 0.94 -> 1.04 and 64 heads
  1.95 -> 2.15, so it is picked only where the 256-register build needs two
  rounds and it needs one. The occupancy API reports three a WGP for both, so
  the capacities are written down from the compiler's register counts.
- Flash-Next prefill, stdin daemon, three requests each per load, two loads:
  2.6K 1475 / 1480 / 1521 and 1469 / 1473 / 1514 -> 1436 / 1443 / 1483 and
  1435 / 1443 / 1488 ms; 10.6K 6288 / 6405 / 6434 and 6200 / 6368 / 6395 ->
  6083 / 6264 / 6284 and 6087 / 6264 / 6282. Qwen4 (32 heads, unchanged path)
  737 / 3354 -> 733 / 3304 (noise). The 27B's plain chunk kernel (231 VGPRs)
  already held three a WGP.

### Upstream Qwen4 MTP head, served

Served engine_compare after deploying it (one load, two runs): decode pg512,128
100.0, pg2048,512 102.9 (was 96.1), pg8192,512 88.1 tok/s (was 71.6); halogen
83.8 / 109.2 / 90.8.

### Chunk size and hipBLASLt tuning by row count

Negative: prefill chunk (`HIPFIRE_QWEN4EXP_PREFILL_CHUNK`, stdin daemon, three
2.6K + three 10.6K requests). Flash-Next 10.6K 6134-6319 ms at 4096,
6870-8174 at 8192, 6626-6743 at 12288; Qwen4 3262-3374 / 3230-3273 /
3403-3434. Halogen's lower cost per token on long prompts is not a chunk-size
effect here.

Warm served TTFT (each model loaded and its idle warm-up finished first; a
model timed straight after a switch pages its experts and builds its bf16
copies inside the timed runs): Qwen4 225 / 585 / 2413, Flash-Next 471 / 1179 /
4616, 27B 1127 / 3043 / 12839 ms at pg512 / 2048 / 8192 (halogen 190 / 531 /
2100, 406 / 1118 / 3941, 967 / 3147 / 11649).

hipBLASLt candidates were timed once per (m, k) — on the first prompt long
enough — and the winner reused for every row count. A Qwen4 trace with a
2.6K request first then a 544-token one: the bf16 GEMMs took 150 ms at 544 rows
(11 TFLOPS) against 230 ms at 2604, and that prefill 325 ms against 224 ms when
the 512-row class was the one tuned. Classes are now (m, k, next power of two
of the rows). Mixed order 512 -> 2.6K -> 10.6K (the served order, three each,
first of each pays the tuning once): Qwen4 2.6K 750-752 -> 735-739 ms, 512
unchanged, 10.6K within noise; Flash-Next 2.6K 1449 -> 1446.

### Keeping the small bf16 expansions too

At 544 tokens a Qwen4 prefill still expanded weights at every request: 79
Q8_0 HC mix_up weights (8192 x 256, 4 MiB f16 each, 46 us each: the Q8_0
expansion runs at ~90 GB/s) and the Oq8 weights under the 24 MiB keep floor
(16 / 4 / 2 MiB), ~10 ms a request; the Q8_0 route never kept at all. Now
every expansion is kept (idle work), and when memory is short the ones under
24 MiB are dropped before the large ones. Stdin daemon, served order, copies
built before timing:

| | 512 | 2.6K | 10.6K | kept |
|---|---|---|---|---|
| Qwen4 before | 212-216 | 723-732 | 3195-3209 | 1.4 GB |
| Qwen4 after | 204-209 | 716-723 | 3135-3177 | 3.6 GB |
| Flash-Next before | 379-380 | 1408-1411 | 5981-6345 | 5.5 GB |
| Flash-Next after | 367-374 | 1408-1410 | 5996-6363 | 7.4 GB |
| 27B before | 1127-1187 | 3653-3663 | 16474-16548 | 48.2 GB |
| 27B after | 1129-1191 | 3666-3676 | 16507-16636 | 48.6 GB |

Served Qwen4 after both hipBLASLt changes (warm): 211 / 576 / 2369 ms at
pg512 / 2048 / 8192 (was 225 / 585 / 2413; halogen 190 / 531 / 2100).

Qwen4 at 10.6K (current build, copies kept): 3227 ms. Above linear from 2.6K:
row-sparse attention +149 ms (283 ms), qsa_select +22, indexer GEMMs +15;
everything else scales with the rows. The HC kernels (112 ms at 2.6K) already
read f16 streams and move ~22 GB a 2.6K prefill, ~79 % of peak bandwidth.

Negative: K/V prefetch depth in the row-sparse kernel (`AQ_G` 1 / 2 / 4):
6.70 / 6.80 / 6.88 ms at 10620 x 2428 (16 heads), flat. It does ~92 GFLOP
there (23 % of WMMA peak) and moves ~5.8 GB of K/V tiles (~850 GB/s): reuse
of each tile across more rows, not latency hiding, is what is left.

Negative: the row-sparse kernel's 4 waves walking ONE block list (the union of
the workgroup's 8 / 4 rows' selections) so their K/V tile loads meet in cache,
each wave masking the blocks only its neighbours chose. Bench (smooth random
top-512 masks): 16 heads 2604 3.43 -> 3.57-3.71 ms, 10620 x 2428 6.85 ->
7.65-7.96, 32768 x 4096 19.5 -> 21.2-21.5; 24 heads 6144 x 2048 8.3 -> 9.9,
32768 x 4096 28.4 -> 36.3-37.1. The union's extra tiles cost more than the
cache reuse saves, so the kernel is not simply bound by tile traffic; an LDS
version would pay the same union.

Negative: lazy softmax max in the row-sparse kernel (move the running max only
when a tile beats it by 2^8, skipping most O rescales). Within +-2 % of the
current kernel at every bench shape, both signs: the rescale is not the cost.

Neutral: row-sparse attention for Flash-Next below 4096 keys (24 heads). Bench
1024 / 2593 / 4096 square: 1.01-1.04 / 5.16-5.34 / 11.97-12.45 ms against
0.99-1.01 / 5.12-5.18 / 11.93-12.16 for the kernel used now; the l > 4096 cut
stays.

Where the engines stand per token (both rocprofv3 kernel traces, ~2.6-2.7K
tokens, one chunk, warm, copies kept). Qwen4: ours 705 ms busy / 716 span for
2604 tokens, halogen 0.22.1 746 / 765 for ~2.7K: level. Ahead on trunk GEMMs
(269 vs ~295 ms scaled), HC and attention; behind on routed gate_up (+10),
DeltaNet (+9) and small kernels. Flash-Next: ours 1487 ms for 2593 tokens,
halogen 1360 for ~2.7K, 14 % behind: trunk GEMMs level (529 vs ~535), routed
gate_up 288 vs ~241 and down 170 vs ~140 (+77 ms together), HC, attention and
DeltaNet ~+11 each.

### Flash-Next routed gate_up: hot experts fine, the cold tail is slow

Real routing (layer 24 of a 2593-token prefill, from the MoE trace): 219 of
512 experts active, the top 15 hold 78 % of the 25930 rows (one takes 2285 of
2593 tokens; layers 12 / 40: 71 % / 82 %). `bench_moe_tiles` on that routing,
gate_up 1280 x 2560 Oq4G256:

| rows benched | ms | TFLOPS | weight GB/s |
|---|---|---|---|
| all 219 experts, 25930 rows | 6.2-6.5 | 26-27 | 57 |
| the 15 hot experts, 20252 rows | 3.7-3.8 | 35 | 7 |
| the 204 cold experts, 5678 rows | 2.63 | 14 | 131 |

The hot experts already run faster than halogen's whole kernel (~34 TFLOPS
average from its trace). The cold tail -- ~28 rows (two token tiles) an
expert -- is 22 % of the rows and 40 % of the time, streaming 345 MB of
weights at half the bandwidth ceiling (floor ~1.35 ms). In the model this
kernel is 6.0 ms a layer, 288 ms of a 2.6K prefill.

Negative, all on this routing: coalesced weight loads (each wave reading
512 contiguous bytes per instruction instead of 16 row streams; timing
only, wrong output) 6.39-6.72 vs 6.20-6.54 ms -- a fragment-major expert
layout would not pay; nibble prefetch depth 2 / 4 (non-XH path) 2.79 vs 2.63
on the cold set; tile-table order (hot first, last, shuffled, interleaved
with the cold) 6.23-6.54, the hot and cold parts do not overlap whatever the
order. What is left for the tail is per-entry cost, not load shape or depth.
Token tiles per entry on the cold set: `GMT_QT` 4 2.41 ms vs 8 2.54 (5 % of
the tail, ~2 % of the kernel; output differs because entries past 64 rows are
cut, so the real gain needs a second kernel for small entries -- not worth
it); `GMT_QT` 2 does not build.

## The bf16 route's row floor: 1024 -> 256

The compact (and trellis-adjacent) projections took hipBLASLt only from 1024
rows because each call expanded its weight to bf16; under that the W4A8
kernel ran (`gemm_oq_compact_grouped_wmma`, 14.9 ms of a 544-token Qwen4
prefill at ~6 TFLOPS). Since every expansion is kept (fa52306df), the floor
was only costing. Stdin daemon, copies kept, prefill ms (512 / 2K / 8K-class
prompts, two runs each):

| model | floor 1024 | floor 256 |
|---|---|---|
| Qwen3.8-27B | 1137 1195 / 3709 3714 / 16541 16714 | 793 853 / 3703 3704 / 16551 16687 |
| Qwen4-35B-A3B | 206-210 / 718-726 / 3182-3203 | 187-192 / 712-721 / 3142-3174 |
| Flash-Next | 369 372 / 1400 1403 / 5974 6146 | 369 372 / 1399 1402 / 5959 6124 |

Flash-Next does not move: its Opus dense weights already took the route from
256 rows. That quarter floor stays at 256 (`OPUS_MIN_ROWS`) rather than
following the new floor down to 64, which would put spec-decode verify
batches on hipBLASLt unmeasured.

## Served scoreboard after the floor change (919b33887)

Warm, one model per freshly started service (a second model loaded beside a
resident one finds too little memory for its bf16 copies: the 27B kept none
next to a resident Qwen4 and ran 1066 / 3060 / 12997), each timed only after
its expert warm-up and kept-copies log lines. True TTFT ms, median of 3:

| model | pg512 | pg2048 | pg8192 |
|---|---|---|---|
| Qwen4-35B-A3B | 200 (halogen 190) | 572 (531) | 2344 (2100) |
| Qwen3.8-27B | **808** (967) | **2794** (3147) | 12299 (11649) |
| Flash-Next | 431 (406) | 1178 (1118) | 4572 (3941) |

The 27B now leads at 512 and 2048. Every model loses most at 8K: there the
per-token cost decides (Flash-Next marginal 0.55 ms a token against
halogen's 0.46).

Flash-Next routed gate_up on the 10.6K routing (layer 24: 267 experts, top 15
hold 77 %, the cold ones ~95 rows each): hot 14.6-15.4 ms at 35-37 TFLOPS,
cold 6.2 ms at 25, all 21.2-21.4 ms at 32.5. At long prompts the cold tail
is no longer the problem; the kernel's ~36 TFLOPS on full tiles is.

## Qwen3.8-27B prefill attention on the QSA f16 kernel

The 27B's 8K deficit is its attention: trace at 2589 / 10605 tokens,
`attention_prefill_kvarn_wmma` 132 / 1768 ms (+1241 above linear) of 4445 /
16809 ms busy, ~12.5 TFLOPS (24 / 4 heads, head_dim 256, 16 layers). That
kernel dequantizes every K/V sub-tile into LDS per query head -- 6 times per
KV head -- between barriers, the design the Qwen4 sparse-attention pass
replaced. Bench, one 3072-row chunk: it 9.5 ms (12.2 TFLOPS), at ctx 10605
48.8-49.3; `attention_qsa_prefill_wmma` at 24 / 4 heads 6.97 ms (16.7).

`kvarn_attend_qsa` (whole-chunk path, >= 256 rows): gather the prefix from the
records and the Q8_0 V (`qsa_gather_kvarn`), overwrite the chunk's keys and
the pre-chunk part of its first block in f32 from `fa_k` / the window, f16
K + V tiles, then the QSA kernel. No key is read at lower precision than the
old kernel gave its row (it read the chunk's earlier blocks as records).
Stdin daemon, copies kept, prefill ms (512 / 2K / 10.6K prompts, 2 runs):

| route | 512 | 2K | 10.6K |
|---|---|---|---|
| old kernel | 810-870 | 3765-3865 | 16788-17021 |
| QSA kernel | 795-860 | 3665-3764 | 16504-16654 |

-2 to -2.6 % at 2K and up; less than the kernel bench promised (the prefix
gather and conversion each chunk). Greedy 48-token outputs identical on the
512 and 10.6K prompts; the 2K one takes another branch 12 tokens in (a
nonsense-word continuation). The wt2 KLD harness does not run this path
(0.0244971 both ways, bit-identical), so there is no KLD number for it.
`HIPFIRE_KVARN_PREFILL_QSA=0` keeps the old kernel.

**Reverted.** Served (warm, fresh service), the same build with the route
on / off: pg2048 2865-2870 / 2812 ms, pg8192 12655-13123 / 12232. Slower
served, though faster in the stdin daemon. The likely difference is the
late-allocation trap: in the stdin A/B the gather scratch grew during the
warm-up (an 8K prompt among the first requests), before the bf16 copies were
built; served, it first grows at the first long prompt, after them, and
GEMMs on a late-grown heap run slower. Taken out rather than left opt-in. A
second try would need the scratch sized before the copies are kept.

Second try, scratch sized for a 32K prefix at the first chunk (before the
copies are kept), served off / on / off / on: pg2048 2787 / 2805 / 2830 /
2774 ms, pg8192 12248 / 12178 / 12388 / 12156. The late-allocation loss is
gone, and so is the gain: at most ~1 %, inside the noise, for ~150 lines and
400 MB. Not landed.

Decode check after the prefill changes (served Qwen4 pg2048,512, warm):
default vs `HIPFIRE_HBLT_KEEP_MIN_MB=24` alternated, 98.8 / 99.5, 100.9 /
100.3, 105.3 / 105.1 tok/s -- no difference, both drift up with run order. A
92.6 seen once earlier was a low run, not a regression. Halogen: 109.2.

## Flash-Next --oq4.5 (the deployed FN file) kept no copies

The served FN file is `--oq4.5` (its `model_overrides`: mtp k=7, kvarn8, q2
two-stage head), not `--oq4`. Next to its expert cache it had 24.0 GB free for
5.4 GB of copies, 0.7 GB short of the 18 GiB reserve, and the keep was
all-or-nothing: none kept. Now the largest that fit are kept (110 of 514,
4.7 GB). Served warm, fresh service: pg512/2048/8192 497 / 1283 / 4844 ->
468 / 1248 / 4793 ms. Decode on this file (pg512,128 / pg2048,512): 56.3 /
63.1 tok/s (the `--oq4` file without overrides: 46.5 / 49.5; halogen 67.9 /
84.1).

## Decode comparison was not same-text (FN)

The pg decode tests (`benchmarks/engine_compare.py`, max_tokens 128/512,
`ignore_eos`) did not produce the same kind of text on the two engines:

- halogen closes the think block when `max(1024, 15 % of max_tokens)` tokens
  remain (`HALOGEN_THINKING_ANSWER_ROOM`), so at max_tokens <= 1024 it never
  reasons: 26 reasoning tokens ("...give the solution based on the thinking
  directly now"), then the word list. `usage.completion_tokens_details.reasoning_closed_by
  = "answer_room"`.
- hipfire reasons at length (terse "Need ..." prose) for all 512 tokens.
- hipfire had no `ignore_eos`: with thinking off it writes one line and
  stops (20-21 tokens).
- halogen's own usage put its pg2048,512 replies at 306-371 tokens despite
  `ignore_eos` (on a 3037-token prompt the same request ran the full 512), so
  its decode figure there covers a shorter reply than ours.

Same prompt, FN, streamed, measured from usage: halogen (list text) 86.5 /
90.8 / 92.5 tok/s; hipfire `--oq4.5` thinking on (reasoning text) 46.1 / 50.3 /
55.3; hipfire thinking off, one request that ran 425 tokens of list text:
68.4 tok/s. The FN decode gap on equal text is therefore ~25 %, not ~45 %.

FN MTP round anatomy on this prompt (`HIPFIRE_QWEN4EXP_MTP_LOG`, tau 0.85):
2.1-2.2 tokens per round, 88 % of rounds draft one token, 85-90 % of drafts
accepted; a round costs ~39 ms for one to four drafts and ~69 ms at seven.
Tau sweep (0.25 / 0.4 / 0.6 / 0.85): tokens/round 3.0 / 2.5 / 2.3 / 2.2,
median round 73 / 45 / 39 / 39 ms -> 0.85 stays. Decode on this file varies
47-63 tok/s run to run (the 102 GB n-gram table is read through the page
cache per token); copies on/off made no difference.

With `ignore_eos` now honoured (this commit), FN `--oq4.5` thinking off, same
3037-token prompt, 512 tokens of list text: 69.1 / 84.0 / 62.6 tok/s (the
greedy text differs per serial; 62.6 is a run that wrote end tokens and turned
repetitive) vs halogen 86.5 / 90.8 / 92.5 on its own list text. Equal-mode
decode gap ~10-25 %.

FN verify-time n-gram gather (host blocked on the PLE rows of a verify, 256
verifies per line, served `--oq4.5`): p50 32 / 36 / 636 / 233 us, p90 0.8-1.5
ms, p99 1.6-4.3 ms; 60-173 ms per 256 verifies = 0.2-0.7 ms per ~39 ms round.
The prefetch runs one draft step (~1.5 ms) ahead and is often too late (rows
still on NVMe at p50 in two of four windows), but the whole stall is at most
~2 % of a round, and only where it outlasts the GPU work queued before the PLE
layer. Not the decode gap. An 8-bit table (halogen's is 51 GB, ours 102 GB) would
not help: a row is a few hundred bytes, under one 4 KiB page, so it changes
neither the number nor the latency of the reads -- only readiness (an earlier
prefetch) can.

## Batch regression check and revived sub-noise candidates (2026-12-13)

State box: Strix Halo gfx1151, 128 GB UMA. Served daemon, greedy.

**Batch A/B** (N=4, max_tokens 128, ~512-token prompts; baseline 947f2c58b vs
current, both served; aggregate tok/s): Qwen4 sync 29.5 → 80.0 (baseline ran on
a cold kernel cache, so this is inflated), staggered 47.5 → 47.9; 27B sync
19.8 → 26.5, staggered 21.7 → 24.9; Flash-Next sync 42.6 → 43.8, staggered
42.3 → 42.4. No regression. Qwen4 and Flash-Next serialise concurrent requests
(TTFT 272 → 1842 → 3390 → 5151 ms): arch 26 has no batched serving path yet,
see `docs/plans/2026-11-27-qwen4exp-continuous-batching.md`.

**Revived candidates**, paired A/B (env switch per arm, 3 pairs each):

| candidate | on | off | verdict |
|---|---|---|---|
| FN n-gram prefetch of every verify row + PLE rows path under a checkpoint | median 81.7 tok/s, wins 7/9 runs | 68.5 | land |
| 27B QSA prefill attention with preallocated scratch (pg8192 TTFT) | 12197 / 12130 / 12020 ms | 12207 / 12318 / 12264 | land (~1.2%, 3/3) |
| 27B DFlash draft lm_head two-stage (coarse q2 + top-512 exact) | 34.4 / 25.2 / 34.4 tok/s | 35.8 / 35.8 / 44.1 | rejected, reverted |

Flash-Next decode varies 61–93 tok/s run to run, so the FN result rests on the
pair count, not the spread. The draft two-stage loses on every pair: the coarse
pass plus per-row top-K/gather costs more than the exact draft head it replaces
at 16 rows.

### 4-token-tile gate_up build for small entries (2026-12-14): rejected

The parked `GMT_QT` 4 idea, done properly: the gate_up tile table puts entries of
up to 64 rows last and a second build of the fused `_qgu_*_r*` kernels
(`GMT_QT 4`, renamed `_t4`) runs them, so no entry is cut. Served paired A/B,
TTFT ms (pg8192 / pg2048), 3 pairs:

| model | on | off |
|---|---|---|
| Flash-Next | 4788 4800 4791 / 1269 1274 1271 | 4760 4744 4756 / 1252 1254 1255 |
| Qwen4 | 2341 2340 2347 / 577 572 576 | 2343 2338 2343 / 574 571 575 |

Flash-Next is slower on every pair (~0.7%): the second launch and the cold
entries' lost overlap with the hot ones cost more than the 4-tile kernel saves
on them (the bench's 0.13 ms a layer was on the cold set ALONE). Qwen4 takes
its tile-major copies and barely touches this kernel. Not landed.

### Prefill chunk 6144 / 8192 (2026-12-14), rejected

`PREFILL_CHUNK` is 4096. Served paired A/B, TTFT ms (pg8192 / pg2048), 3 reps:

| model | 4096 | 6144 | 8192 |
|---|---|---|---|
| Flash-Next | 4750 4737 4738 / 1253 1252 1249 | 4854 4857 — / 1278 1281 — | 5031 5004 5029 / 1284 1280 1280 |
| Qwen4 | 2341 2344 2350 / 576 572 573 | 2430 2434 2437 / 576 576 576 | 2325 2320 2323 / 575 576 575 |

Flash-Next loses on every pair at both sizes (8192: +5.8% at 8K; even 2K, which
fits one chunk either way, is +2.3%, so the larger scratch itself costs —
allocation without 2 MiB pages, see the late-alloc note). Qwen4 gains ~0.9% at
8K with 8192 and loses 3.8% with 6144 (an uneven 6144+2048 split). A per-model
default for a 22 ms Qwen4-only win is not worth the special case. Not landed.

### Keeping all of Flash-Next's bf16 trunk copies (2026-12-14), parked

A per-request split of the 10.6K-token trace showed ~190 ms of `*_dequant_bf16`
kernels (the hipBLASLt route expanding trunk weights each chunk). With the model
warmed, the default 18 GiB headroom already keeps the 110 largest copies (4.7 GB)
and drops 404 small ones (2.4 GB); the trace had been taken before they were
kept. Headroom 12 GB (debug override, keeps all 514, 7.1 GB), served paired
TTFT ms (pg8192 / pg2048):

| | default 18 GiB | 12 GiB |
|---|---|---|
| 1 | 4731 / 1252 | 4728 / 1240 |
| 2 | 4752 / 1250 | 4728 / 1244 |
| 3 | 4741 / 1255 | 4742 / 1245 |

2K wins 3/3 (~0.7%), 8K 2/3 (~0.2%); host MemAvailable 29 -> 27 GB. Same
values, so quality-neutral. Not landed: it trades 2.4 GB of host headroom for
~10 ms, a policy call left to the operator.

### Flash-Next sparse attention, 4 rows a workgroup (2026-12-14), rejected

`attention_qsa_prefill_sparse12` gives a wave 1 row x 12 heads (4 of 16 WMMA
rows idle) and reads each selected 16-key tile once a row. Variant: a
workgroup owns 4 rows x 12 heads = 3 full WMMA tiles over the union of the 4
rows' selected blocks; each wave reads only its 64 of 256 dims of K and V,
partial scores are summed through double-buffered LDS (one barrier a tile),
each wave multiplies P into its 64 output dims. Correct (max |diff| vs the
16-row kernel <= 5.1e-6), 256 VGPRs + 80 B spill. `bench_attn_splitk_rows`
SPARSE at 24/2 heads, ms (current / 4-row):

| prefix, rows | current | 4-row |
|---|---|---|
| 6144, 2048 | 8.1-8.5 | 16.3 |
| 8192, 4096 | 18.6-19.4 | 33.7 |
| 10620, 2428 | 11.5-11.7 | 22.3 |
| 32768, 4096 | 28.4-28.7 | 60.8 |

About 2x slower everywhere: per tile it does 24 WMMAs a wave against 32, so
the union of 4 rows' 512-block selections must be ~2.5x one row's tiles. The
selections of neighbouring rows overlap too little for a shared walk to pay;
reading K/V once a row is not this kernel's bound.

### 27B prefill at 10.6K: where the time goes, and a GQA-shared attention tile (2026-12-14), rejected

rocprofv3, stdin daemon, 27B oq4.25++ kvarn4 + DFlash draft, bf16 copies kept
(492, 48.6 GB). Busy ms, 2589-token / 10605-token request:

| kernel | 2.6K | 10.6K | beyond linear |
|---|---|---|---|
| hipBLASLt MT96x128x64 (projections) | 3099 | 12791 | +99 |
| attention_qsa_prefill_wmma (dense, 24/4 heads) | 75 | 1407 | +1102 |
| gdn_chunk_wmma_c16_w8 | 79 | 328 | +3 |
| everything else | ~333 | ~1444 | ~0 |

The GEMMs are 80% and linear; the only superlinear term is attention, ~17
TFLOPS in `bench_attn_splitk_rows` PREFILL (24/4 heads: 2589 4.8-5.1 ms, 8192
47.2-47.4, 10605 83.5-84.0).

Variant `attention_qsa_prefill_gqa6`: a workgroup owns 8 rows x the 6 heads
of one KV head (48 WMMA rows), each wave 64 of the 256 dims, partial scores
summed through LDS, so a K/V tile is read once for 48 rows instead of 16.
Correct (max |diff| <= 1.0e-4) but 1.5-1.7x slower: 2589 8.4-8.5 ms, 4096
19.9-20.3 (vs 11.7-11.8), 8192 75.4-76.6, 10605 128.5-129.3. Cutting K/V
traffic 3x did not help; the softmax every wave now repeats for all 48 rows
did hurt. The dense kernel is bound by its per-tile softmax and rescale (VALU
and DPP), not by K/V reads; the levers there are fewer softmax steps per key
(32-key steps, lazy rescale), not sharing loads.

### Lazy softmax rescale in prefill attention (2026-12-14), rejected

Two changes in `attention_qsa_prefill_wmma.hip`, behind a compile-time switch:
keep the running row max unless a new tile raises it by more than 8 (in log2
units), so most tiles skip the O and l rescale; and skip the causal mask build
for tiles that lie wholly below the diagonal. Applied to the dense kernel and
to the sparse `as_body` kernels.

Kernel bench (`bench_attn_splitk_rows`, two separately built binaries, since
the kernel source is embedded at build): dense PREFILL 24/4 heads won 12 of 12
pairs, 2589 ~4.98 -> ~4.52 ms, 8192 ~45.7 -> ~42.1, 10605 82.7 -> 76.3; max
|diff| ~1.2e-4, no non-finite values. Sparse: Qwen4 shape -2.4%, Flash-Next
shapes neutral.

Served, TTFT ms, two pairs per model, fresh service per arm (base -> lazy):

| model | pg8192 | pg2048 |
|---|---|---|
| 27B oq4.25++ | 12043 -> 12128, 12029 -> 12091 | 2795 -> 2836, 2796 -> 2843 |
| Qwen4 oq4 | 2347 -> 2348, 2351 -> 2344 | 571 -> 576, 571 -> 574 |
| Flash-Next oq4.5 | 4747 -> 4745, 4742 -> 4743 | 1250 -> 1247, 1249 -> 1251 |

27B loses all four pairs (+0.6% at 8K, +1.5% at 2K) and Qwen4 loses both 2K
pairs. The 2K loss (~45 ms) is larger than all of 27B's attention time at that
length (~75 ms busy, of which the bench says lazy saves ~8%), so the slowdown
is not in the attention math itself; the likeliest cause is the larger
kernel's register or occupancy cost in the served shapes, which the isolated
bench does not reproduce. A kernel-bench win in this file needs a served check
before it counts.

### Qwen4 at 10.6K: where the time goes; tile-major down copies (2026-12-14), landed

rocprofv3, stdin daemon, deployed Qwen4 oq4 (kvarn8, MTP), 10620-token
prompt, busy 3852 ms:

| stage | ms |
|---|---|
| hipBLASLt trunk GEMMs (bf16 + f16) | ~1460 |
| routed gate_up (tile-major, `gemm_moe_tm_gu_esc_r`) | 547 |
| hyper-connection read / inject / input map (`hc_*`) | ~600 |
| routed down (`gemm_oq4_moe_tiles_f16_wmma_q_h`) | 328 |
| sparse attention | 314 |
| DeltaNet chunk + gate | ~210 |

The `hc_*` kernels move 73-84% of peak bandwidth (input map 160 MB a 4096-row
call in 0.88 ms; the routed-combine read ~340 MB in 1.76 ms), so they have
little left to give. The routed GEMMs ran at ~26 (gate_up) and ~22 (down)
TFLOPS against halogen's ~35.

Down had no tile-major path. `gemm_moe_tm_dn` is the tile-major gate_up
kernel's main loop (a wave owns four 16-row weight tiles) with the token rows
read in sorted order (no gather) and a plain f16 epilogue; `TT` token tiles is
now a template parameter. Its copy (`moe_tm_pack_oq4_dn`) keeps row order and
exact f32 scales (the gate_up Oq4 pack rounds scales to f16). Built at idle
after every layer's gate_up copy, same headroom rule: Qwen4 5.6 GB, 40 layers.
Oq4G256 down only, so Flash-Next (compact G128 down, and no room for gate_up
copies) is unaffected.

`bench_moe_tm_dn`, 32768 rows x [2048 x 512], ms (shipped / tile-major):
synthetic routing 2.49 / 2.13 at 4 token tiles (2.17 at 3, 2.42 at 5, 2.38 at
2); the 8K trace's real counts, layer 0 2.52 / 2.20, layer 20 2.44 / 2.12.
Max |diff| 1-2e-3 of 2.3.

Served, TTFT ms, three pairs, `HIPFIRE_QWEN4EXP_TM_DN=0` vs on:

| | pg8192 | pg2048 | pg512 |
|---|---|---|---|
| off | 2352 / 2352 / 2351 | 576 / 573 / 571 | 194 / 198 / 196 |
| on | 2316 / 2324 / 2313 | 561 / 563 / 563 | 193 / 192 / 193 |

Every pair wins: -1.4% at 8K, -2% at 2K. wt2 KLD (24 x 2048, tuner off):
0.061335 off, 0.061331 on; top token 89.68% / 89.54%, PPL 6.442 / 6.456.

### hipBLASLt workspace for split-K solutions (2026-12-14), rejected

The wrapper offers hipBLASLt no workspace, so its heuristic never lists
split-K (GSU) solutions. The hypothesis: the low-TFLOPS trunk shapes of the
Qwen4 10.6K trace (m 256 k 8192 at 26 TFLOPS, m 8192 k 256 at 29, m 512 k
2048) leave the GPU short of tiles and split-K would fill it. A 64 MiB
workspace was plumbed through the plan preference and `matmul`, and every
candidate of each shape timed (`bench_hblt_shape`, 4096 rows, best
candidate, ms, no workspace / 64 MiB):

| m x k | none | 64 MiB |
|---|---|---|
| 256 x 8192 bf16 | 0.660 | 0.681 |
| 512 x 2048 bf16 | 0.228 | 0.232 |
| 8192 x 256 f16 | 0.609 | 0.609 |
| 32 x 2048 bf16 | 0.043 | 0.037 |
| 2048 x 512 bf16 | 0.248 | 0.252 |

Nothing the heuristic adds with a workspace beats what it lists without one;
the only gain is 6 us on the m 32 GEMM (~1 ms a 10K prompt). Reverted.

The same runs seemed to show m 2048 k 512 at 10 TFLOPS for any row count not
the first one timed. That is the bench: `tune` sets the pick of one plan
only, and later row counts start on the heuristic's first candidate, which
is 3x slow for this shape (the case `tune_class` exists for). With
`tune_class` at 4096 rows, 3996 and 4059 rows keep the tuned solution (35.7
TFLOPS), so served tail chunks are not affected.

### Fusing the hyper-connection mix_up GEMM with the stream mean (2026-12-14), parked

Each Qwen4 hc read ends in the mix_up GEMM (Q8_0 [8192, 256] through
hipBLASLt, f16 out, 0.59 ms at 4096 rows) and `hc_input_map_norm_sig_hh`,
which reads that f16 pre-sigmoid mix back with the f16 streams (0.88 ms at
4096 rows; 80 calls a 4096-row chunk). One WMMA kernel computing
`inv * sum_s sigmoid(W_s . z) * st_s * scale_s * (1 + w_s)` straight into
`x_out` drops the 16 KB/row mix write and read; projected ~0.8 ms a call.

Correct (max |diff| 1e-4 of 1.4 against the two-kernel path at 4096, 2428 and
517 rows; wt2 KLD 0.061331 -> 0.061722, PPL 6.456 -> 6.453, top token 89.54%
-> 89.66%, inside the routing-perturbation range), but not fast. Microbench,
ms, two kernels / fused:

| variant | 4096 rows | 2428 rows |
|---|---|---|
| wave = 16 cols x 4 streams x 4 token tiles, block 8 waves (128 cols x 64 tokens), z f16 in LDS | 1.54 / 1.44 | 0.95 / 0.87 |
| same, staging loads batched, epilogue prefetched, k loop unrolled | 1.52 / 1.33 | 0.96 / 0.87 |
| same, grid token-major (blocks in flight share one weight slice) | - / 6.1 | - / 2.5 |
| z f16 from global, block 4 waves (32 cols x 128 tokens) | 1.53 / 2.07 | 0.96 / 1.34 |

Served (3 pairs, TTFT ms, off / on): pg8192 2320 / 2319, 2327 / 2313, 2320 /
2321; pg2048 568 / 562, 568 / 563, 566 / 559; pg512 neutral. About -5 ms at
2K, nothing at 8K.

Why: with k = 256 the GEMM is traffic-bound, not compute-bound. A wave must
hold all four streams of its columns for the in-lane stream sum, so a block
spans 4x the weight rows per output column, and the tiling re-reads the 4 MB
weight and the z rows far more often than hipBLASLt does: ~416 MB a 4096-row
call against ~356 MB for GEMM + map, both moving at ~300 GB/s effective.
Stubbing out the k loop, the staging or the epilogue one at a time each left
~1.3 ms, consistent with a shared traffic bound rather than one slow phase.
The token-major grid points every block in flight at the same lines and
serializes on a few L2 channels (6 ms). A win would need a tiling whose
weight + z re-reads come under ~250 MB, e.g. a stream-split sum through LDS
with a much larger token tile per block.

### Routed-combine read with every expert gather in flight (2026-12-14), rejected

`hc_norm_read_rows_sh_rc` (the hc read that also applies the shared gate and
adds the k routed expert rows) runs ~1.75 ms per 4096 rows at ~190 GB/s. Its
`for j < k` loop loads `inv[j]` and then expert row j, one dependent round trip
per slot; the variant loaded all slots' indices, then all k gathers, then ran
the same fmaf chain in slot order (bit-identical). Served, HEAD / variant, TTFT
ms, 3 pairs (pg8192 / pg2048 / pg512):

| | Qwen4 | Flash-Next |
|---|---|---|
| 1 | 2320/566/194 vs 2320/567/193 | 4753/1256/507 vs 4770/1258/475 |
| 2 | 2342/572/192 vs 2324/571/194 | 4761/1250/471 vs 4768/1257/474 |
| 3 | 2325/567/195 vs 2350/572/194 | 4760/1258/472 vs 4765/1259/476 |

Noise on Qwen4, Flash-Next 8K slower in all three pairs. With 256-thread
blocks, one row each, occupancy already hides the gathers' latency. Reverted.

### MTP head scratch capped at 512 rows (2026-12-14), landed

Every `BatchScratch` buffer is f32 and sized per routed row: 250,021 floats a
row on Flash-Next, 4.1 GB at the 4096-row prefill chunk. The MTP head held a
second full-chunk scratch only for its prompt-cache pass, so Flash-Next paid
8.2 GB of scratch and the loader's bf16 weight copies (kept only while host
headroom allows) fell to 110 of 514. `mtp_cache_rows` now runs in pieces of
the head scratch's rows (entries are per position, so pieces are exact), and
that scratch is capped at 512 rows. Served, HEAD / change, 3 pairs, TTFT ms
(pg8192 / pg2048 / pg512), decode tok/s at pg2048,512:

| | 512-row cap | 2048-row cap |
|---|---|---|
| Flash-Next 8K | 4763/4758/4768 vs 4777/4782/4743 | 4787/4757/4761 vs 4741/4751/4758 |
| Flash-Next 2K | ~1257 vs ~1245, -10 x3 | 1259/1257/1257 vs 1243/1251/1247 |
| Flash-Next 512 | ~474 vs ~457, -17 x3 | 484/478/473 vs 463/462/461 |
| Flash-Next bf16 copies | 110 vs 514 | 110 vs 341 |
| Qwen4 TTFT | neutral (2320/565/194 vs 2319/566/192) | 2K +1..+5 x3 |
| Qwen4 decode | 98.9/99.5/104.4 vs 97.1/97.6/99.7 | 106.0/93.6/96.9 vs 98.6/101.3/103.1 |

Qwen4 decode swings ~94-106 run to run either way; it keeps its 467 copies
regardless. 512 rows frees the most and keeps Qwen4's 2K prompt neutral (a
2048-row cap still splits a templated "2048-token" prompt into two pieces).

### Flash-Next prefill chunk 8192 after the MTP scratch cap (2026-12-14), rejected

Retried `HIPFIRE_QWEN4EXP_PREFILL_CHUNK=8192` once the head's scratch no longer
doubled the 4.1 GB one. Served, 3 pairs, TTFT ms, 4096 vs 8192:

| | pg8192 | pg16384 | pg2048 (of pg2048,512) | bf16 copies |
|---|---|---|---|---|
| 1 | 4755 vs 5023 | 9819 vs 10644 | 1289 vs 1255 | 514 vs 94 |
| 2 | 4754 vs 5008 | 9796 vs 10569 | 1252 vs 1263 | 514 vs 94 |
| 3 | 4739 vs 5010 | 9867 vs 10482 | 1251 vs 1296 | 514 vs 94 |

8192 is 5-8% slower: its 8.2 GB scratch leaves room for only 94 of 514 bf16
weight copies, and re-expanding the rest every prefill costs more than the
larger routed-expert batches save. A larger chunk needs a smaller scratch
first (it is all f32, 250,021 floats a row). Decode at pg2048,512 read
49.0/53.6/53.5 vs 61.5/61.1/60.9 tok/s, checked separately below.

The decode difference did not hold. Re-run with decode tests first
(pg2048,512 then pg8192,512), 4096 vs 8192, tok/s: 2K 49.2/53.4/53.3 vs
50.3/48.2/44.7, 8K 44.3/44.4/44.2 vs 44.1/44.1/44.2. The 61 tok/s appeared
only when pg2048,512 followed a 16K-token request in the 8192 arm, an
ordering effect, not a chunk-size one. On Qwen4, which keeps its copies
either way, 8192 gained only ~0.9% at 8K (earlier entry), so aliasing the
scratch's phase buffers (DeltaNet ~57K, attention ~40K, MoE ~92K floats a
row on Flash-Next, never live at once) to afford 8192 chunks is not worth
building for the chunk size alone.

### Where Flash-Next's 8192-row chunk loses, and tuning every trunk GEMM (2026-12-14), rejected

Kernel traces (stdin daemon, all 514 copies kept in both, 2.6K + 10.6K
requests), ms per 1K tokens, chunk 4096 vs 8192: trunk hipBLASLt 263 vs 316,
routed gate_up 152 vs 144, routed down 77 vs 74, attention 63 vs 66. The
routed GEMMs gain only ~5% from twice the rows; the loss is hipBLASLt, whose
problems over `TUNE_MAX_FLOP` (24 GFLOP, so every big Flash-Next trunk GEMM)
skip tuning and take the heuristic's first candidate (MT128x64x64 at 8192 rows
where 4096 rows get MT96x128x64). Per routed row our gate_up costs 0.28 us at a
2593-row chunk and 0.24 at 4096, halogen's 0.17 at 14K in one chunk (its
q4moe6: ~8000 256-thread workgroups, 64-column x 128-row tiles; ours: 16-wave
workgroups of 256 columns, the third of 640 half idle) -- its lead is mostly
the kernel, not the chunk size.

Temporary override raising the cap (every class tuned, the tuning runs placed
in a warm-up request), stdin prefill ms, 2.6K / 10.6K, two runs each:

| | 2.6K | 10.6K |
|---|---|---|
| 4096, default | 1477 1517 | 6434 6431 |
| 4096, all tuned | 1475 1517 | 6402 6418 |
| 8192, all tuned | 1471 1518 | 6631 6711 |

Tuning moves 4096 by noise (the heuristic's first pick is right there) and
recovers part of 8192's loss, not enough. Reverted.

### Routed tile GEMMs at 8 waves a workgroup (2026-12-14), landed

`gemm_moe_tiles_f16_wmma` ran 16-wave workgroups of 256 output columns, so
Flash-Next's 640-wide gate_up left its third workgroup half idle. At 8 waves
(128 columns) 640 splits evenly and there are twice as many workgroups.
Accumulation precision is unchanged; only the staging row sums split
differently. The FWHT-256 epilogue needs 16 waves, so its instantiations are
built only at 16, and the rotated launcher falls back to a separate rotate at 8.

`bench_moe_tiles` on real routing, 16 vs 8 waves, ms: Flash-Next gate_up 7.60
vs 7.37, down 3.52 vs 3.26; Qwen4 gate_up 5.45 vs 5.31, down 2.74 vs 2.70.

Flash-Next `--oq4.5` wt2 KLD vs the bf16 teacher (24 x 2048): mean 0.0696 vs
0.0715, p99 0.1340 vs 0.1336, PPL 3.739 vs 3.724, argmax 0.9030 vs 0.9027.
Mixed directions, read as routing noise.

Served A/B, 3 alternating reps, TTFT ms 8K / 2K / 512 and decode tok/s at 2K:

| | 8K | 2K | 512 | decode |
|---|---|---|---|---|
| Flash-Next, 16 waves | 4751 4759 4752 | 1242 1244 1242 | 455 460 458 | 48.5 |
| Flash-Next, 8 waves | 4642 4643 4650 | 1215 1212 1215 | 443 441 443 | 50.5 |
| Qwen4, 16 waves | 2328 2325 2325 | 569 566 566 | 196 197 194 | noisy |
| Qwen4, 8 waves | 2314 2320 2314 | 562 565 564 | 192 195 193 | noisy |

Flash-Next gains 2-3% at every length; Qwen4 gains ~0.5%, 3/3 pairs.

### Tile-major gate_up for Flash-Next: what it is worth, what it would cost (2026-12-14), not pursued yet

After the 8-wave change, `bench_moe_tm` (Flash-Next shape, 512 x [1280 x
2560], o3 overlays, synthetic routing, two runs): shipped `_q` 8.71 / 8.44 ms,
tile-major 6.56 / 6.47, identical outputs. At the routed gate_up's ~21% share
of Flash-Next prefill, that is ~5% of TTFT.

Qwen4 gets tile-major gate_up as idle-time copies; Flash-Next never does,
because the copies are all-or-nothing and need every layer's ~0.95 GB plus the
18 GB headroom. A temporary override (per-layer copies, 8 GB headroom) showed
why: after the 514 bf16 trunk copies Flash-Next has ~10.5 GB free, so only 2
of 47 layers fit, and the stdin A/B (2.6K / 10.6K prefill, two loads each arm)
could not separate them: 1435 1483 / 6148 6273 vs 1446 1484 / 6160 6289.
Reverted.

Getting the gain on Flash-Next therefore needs the experts STORED tile-major
(a loader repack, since the tile-major form is ~5.5% larger than compact G128,
about +2.4 GB on Flash-Next's gate_up), and every gate_up reader moved to that
layout: the decode and verify slot kernels, the cold tail and the CPU oracle.
The +2.4 GB would come out of the bf16 trunk copies (~1/3 of them), giving
back part of the ~5%.

### Flash-Next GDN out_proj as 4-bit trellis (2026-12-15), in progress

Decode is Flash-Next's largest gap (MTP round ~45 ms vs halogen's ~34 at
the same tokens per round), and decode is bytes per token. The deployed
`--oq4.5` file still stores the 36 GDN `linear_attn.out_proj` weights
([2560, 6144]) as Oq8G256, 544 MB in all. Re-encoding them as `qtip4-real`
with LDLQ halves that.

Recipe: fresh trunk Hessians (`calibrate_qwen4exp`, `HIPFIRE_CALIB_SET=trunk8`,
131072 tokens of `calib-multi-8m.txt` as 32 x 4096), then `hipfire-quantize
--input <deployed oq4.5> --copy-untargeted --tensor-format
'model.language_model.layers.*.linear_attn.out_proj.weight=qtip4-real' --ldlq
--hessian <trunk8>`. Only out_proj changes; the file is 279 MB smaller.

wt2 KLD vs the bf16 teacher (24 x 2048, kvarn4, same daemon both arms):

| | mean KLD | p99 | PPL | argmax |
|---|---|---|---|---|
| deployed `--oq4.5` | 0.0715 | 0.1336 | 3.724 | 0.9027 |
| out_proj trellis | 0.0768 | 0.1488 | 3.739 | 0.8994 |

+0.0053 mean KLD. The `--oq4` build that tied halogen 0.21.0 sat at 0.0881,
so this stays well inside the quality halogen is compared at.

Served A/B, fresh restart per arm, 3 alternating reps, TTFT ms and 2K->512
decode (MTP on):

| | 8K | 2K | 512 | decode |
|---|---|---|---|---|
| deployed | 4678 4644 4678 | 1214 1221 1217 | 441 444 442 | 46.6 48.0 47.8 |
| out_proj trellis | 4646 4686 4658 | 1215 1207 1210 | 441 441 443 | 47.9 58.6 58.4 |

Prefill is unchanged. The 2K decode jump is not the bytes: greedy text
differs between the two files, so MTP acceptance differs. A second A/B split
the two effects, decode tok/s for 512 tokens, 2 reps:

| | code | proof | prose |
|---|---|---|---|
| deployed, MTP off | 36.0 36.2 | 36.5 36.7 | 36.7 36.8 |
| out_proj trellis, MTP off | 37.5 38.1 | 38.0 38.5 | 38.0 38.2 |
| deployed, MTP on | 49.3 45.9 | 53.5 53.5 | 46.4 46.5 |
| out_proj trellis, MTP on | 46.4 46.1 | 55.0 54.9 | 48.8 48.8 |

Plain decode gains 4.3%, which is the bytes. With MTP the mean gain is only
1.7%. The likely cause is the verify forward: the trellis rows kernel
(`gemv_qtip4g256_rows_v2_N`) stages the x rows in LDS as f16 with 25%
padding, so at K = 6144 it fits only 2-3 rows. Verify chains of 4-8 rows
fall back to `gemv_qtip4g256_lut_rows`, which runs trellis weights at
40-90 GB/s. Next step: a verify kernel that fits K = 6144 at 4-8 rows.

Follow-up, same day. The K-chunked verify kernel landed (718449d53):
`bench_qtip4_rows_kchunk` puts it at 61/83 us for 2560x6144 at 4/8 rows,
against 171/271 for the LUT fallback, max diff 5e-4. Served, it is within
noise: old vs new binary on the out_proj-trellis file, proof 54.5/56.0 vs
55.9/57.1 and prose 48.8/49.5 vs 46.9/47.6. Qwen4 is identical (same greedy
text, same speed). An earlier "code" column is dropped from all these tables:
it is the first request after a restart, and its decode-time kernels are
still cold. The same Qwen4 text ran at 66 then 94 tok/s.

A rocprofv3 trace of one 256-token MTP decode (out_proj-trellis file, proof
prompt, 55.5 tok/s) shows why the kernel barely moves the served number.
Verify is mostly 2 rows: 5628 `rows_v2_2` calls against 2436 for 3-8 rows.
In the decode window (4.7 s) the GPU is busy 3.96 s:

| | ms |
|---|---|
| routed expert slot GEMV/GEMM (oqc128 slots, o3 + o1) | 1555 |
| trellis trunk GEMV rows (2-8 rows) | 742 |
| hc mixup + read split | 243 |
| idle, gaps under 5 us (146K launches) | 327 |
| idle, host round trip per round (argmax -> copy) | 356 |

So ~15% of decode is idle: about half launch gaps, and half the host sync
after each draft/verify argmax. Flash-Next decode has no hipGraph capture.

Deployed: the out_proj-trellis file is now the default Flash-Next model
(`Qwen3.8-Flash-Next-180B--outq4.oq4.5`, same per-model settings). The
previous file stays on disk and returns with one `default_model` line.

#### Draft-step host gap: n-gram prefetch and active wait (2026-12-15)

The trace's ~1 ms gap after each draft step's argmax sits where the serving
thread hints the step's n-gram rows WILLNEED, then blocks on the token read.
Turning the prefetch off costs ~4% (proof 55.9/56.5 -> 53.9/54.6, prose
46.9/47.1 -> 44.2/45.2), so the hints are needed. Moving them to a detached
thread with its own file handle (`HfqFile::tensor_byte_ranges_prefetch_detached`)
is a sub-noise gain with identical text, 3 alternating reps: proof 56.9 56.9
57.1 -> 57.3 57.2 57.2, prose 47.5 47.5 47.6 -> 47.5 47.9 47.8, code mixed.
Landed.

`ROC_ACTIVE_WAIT_TIMEOUT=2000` (spin before the interrupt wait on GPU
completion) changes nothing: 49.4 57.2 47.9 vs 49.4 57.2 47.7, three pairs
all within 0.2. The gap is not interrupt wake-up latency. Not pursued.

Pinned host tap for the draft step (draft token's embedding row written by
the host into pinned memory, argmax written there by the kernel, one event
wait instead of a synchronous upload + download per draft): neutral, 3
alternating reps, copies vs tap: code 49.2 49.3 49.4 vs 49.3 49.6 49.4,
proof 57.2 57.2 57.3 vs 57.0 57.3 57.3, prose 47.8 47.8 47.7 vs 47.8 47.8
47.9. Not landed. The per-draft gap is the chain itself: the host needs each
draft token before it can enqueue the next step. Removing it means a
device-side chain (embedding gather from a device token id, the tau gate
applied after the fact), which needs a device copy of the embedding table
(~1.3 GB bf16) out of the bf16-copy headroom. Bound: the ~7% of decode the
trace shows as host round trips.

Verify n-gram rows on reader threads (the background `start()` job prefill
chunks use, for verifies of up to 8 rows too, instead of the blocking gather
at the PLE layer): slightly worse, 3/3 pairs on every prompt, HEAD vs job:
code 49.5 49.3 49.4 vs 49.2 49.2 49.1, proof 57.4 57.2 57.1 vs 57.0 57.0
57.0, prose 48.0 47.8 47.8 vs 47.6 47.7 47.6. Reverted.

#### Flash-Next MTP chain cutoff 0.85 -> 0.9 (2026-12-15), landed

Splitting the decode trace per round: ~100 verifies for 256 tokens (2.6
tokens each), ~40 ms busy a round, nearly all of it the verify forward; a
draft step is ~0.5 ms. The verify's cost grows with its rows (the routed
experts scale with the distinct experts touched), so how many drafts a
round carries is the knob. The cutoff (tau, `HIPFIRE_QWEN4EXP_MTP_TAU`) was
last swept 12-06 at 0.75/0.8/0.85, rising with tau, before the trunk went
trellis. Greedy output does not depend on it. Served, 2 reps each:

| tau | code | proof | prose | held-out hmean (8 prompts) |
|---|---|---|---|---|
| 0.85 (was stock) | 49.2 49.2 | 57.1 57.1 | 47.8 47.6 | 62.91 62.87 |
| 0.875 | 54.4 51.9 | 56.1 56.2 | 47.5 47.6 | 64.02 64.22 |
| 0.9 | 56.1 55.3 56.1 56.0 | 57.7 57.6 57.6 57.6 | 47.8 47.7 47.8 47.7 | 63.61 63.81 |
| 0.95 | 50.2 50.3 | 54.4 54.4 | 46.9 47.2 | |

0.9 is best over all 11 prompts (code +14%, held-out +1.3%) and becomes the
stock cutoff. Qwen4's sidecar carries its own (0.75), so only Flash-Next
moves.

## Qwen4 MTP chain cutoff sweep (2026-12-15), kept at the sidecar's 0.75

Same served protocol as the Flash-Next sweep (512-token greedy decode, warm
prompt first, arms interleaved, two passes; tok/s, the two passes agree to 0.4):

| cutoff | code | proof | prose | hmean |
|---|---|---|---|---|
| 0.65 | 93.0 | 101.9 | 75.5 | 88.7 |
| 0.75 (sidecar) | 92.4 | 109.0 | 74.0 | 89.6 |
| 0.85 | 88.8 | 106.3 | 78.9 | 90.0 |
| 0.9 | 88.8 | 102.4 | 80.0 | 89.5 |

A higher cutoff trades code and proof for prose. Net it is +0.5% at best, inside
what a different prompt mix would flip, so the head keeps its own 0.75. Unlike
Flash-Next, Qwen4's trunk verify rows did not get more expensive, so the
optimum did not move.

## Routed gate_up with two gate/up pairs a wave (2026-12-15), rejected

Hypothesis: the tile-major gate_up kernel beats the shipped `_qgu_o3` one on
Flash-Next by ~25% because a staged token operand feeds four WMMAs there (four
weight tiles a wave) and only two here, so the shipped kernel is bound by LDS
token reads. Test: the `_q` body generalised to two gate/up tile pairs a wave
(4 waves of 32 columns, the 128-row entry split over grid z), bit-identical
output.

`bench_moe_tiles GU=72 FUSED=1`, ms, 2K tokens (20480 rows) / 8K tokens
(81920 rows), two runs each:

| kernel | 2K | 8K |
|---|---|---|
| shipped (1 pair, 8 token tiles) | 8.08 / 8.24 | 19.81 / 19.80 |
| 2 pairs, 4 token tiles (228 B/lane spill, 3 waves/SIMD) | 12.89 / 12.92 | — |
| 2 pairs, 2 token tiles (no spill, 6 waves/SIMD) | 18.64 / 18.67 | 38.77 / 38.89 |

The no-spill form doubles the work per token tile on the weight side and
takes 2.3x as long: the compact o3 dequant (nibbles, f16 scale, three overlay
patches a 16-column step) is what bounds this kernel, and the shipped design --
each dequantized weight tile serves eight token tiles -- is the right one for
the format. The tile-major kernel's lead is its pre-transformed operand layout
(cheap dequant), not its register blocking; Flash-Next only gets it from
tile-major STORAGE (see "Tile-major gate_up for Flash-Next" above). Reverted.

## Flash-Next tile-major gate_up as the ONLY copy: decode check (2026-12-15), not pursued

Storing Flash-Next's gate_up tile-major (the earlier section's plan) means
decode and verify read that layout too. The tile-major kernel itself would do
for them: `bench_moe_tm SHAPE=512,1280,2560 O3=1`, 10 experts (`COUNTS`, and
`TOKENS` at most the row count -- the bench's gather otherwise reads past X
and faults in the shipped kernel, a bench artefact):

| rows | shipped `_qgu_o3_r128` | tile-major |
|---|---|---|
| 10 (1 each, decode) | 0.133 ms | 0.076 ms |
| 80 (8 each, verify) | 0.139 ms | 0.081 ms |
| 640 | 3.88 ms | 3.08 ms |
| 20480 | 8.26 ms | 6.02 ms |

But those small cases are cache-warm (10 experts, 19 MB, inside the 32 MB last
level). The decode slot kernels are already at the bandwidth ceiling cold
(`bench_moe_slots_bw`, compact o3 gate_up, 10 random experts: 79.7 us, 231
GB/s; `bench_moe_slots_rows_wmma` verify: 203-206 GB/s), and the tile-major
form is ~5.5% more bytes. Net: ~5% prefill TTFT, a few % slower decode
gate_up, a KLD cost (Qwen4's analogue 0.0586 -> 0.0612), plus a loader repack,
a GPU-side tile-table builder for decode, and a CPU oracle. Not pursued.

For the quality budget: the halogen-matched `--oq4` file (KLD 0.0881) has an
8-bit trunk (qt 35) and plain Oq4G256 gate_up; `--outq4.oq4.5` (0.0768) has the
4-bit trellis trunk and compact G128 o3 gate_up -- most of its quality margin is
the gate_up format, so that is the last place to spend it.

## Flash-Next verify round cost by draft count, re-measured (2026-12-15)

Served `--outq4.oq4.5`, tau forced to 0.3 so rounds of every width occur,
`HIPFIRE_QWEN4EXP_MTP_LOG` wall time between consecutive verifies (host + GPU,
four 512-token prompts, 655 rounds), median ms:

| drafts (verify rows - 1) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| rounds | 130 | 39 | 38 | 39 | 37 | 23 | 344 |
| ms | 36.6 | 45.0 | 52.0 | 60.8 | 67.2 | 72.9 | 76.1 |

An extra draft now costs ~7 ms (draft step + verify row), down from ~13 ms on
12-06 and close to halogen's ~6 ms. What remains is the base: ~29 ms for a round
extrapolated to zero drafts against halogen's ~22 ms (code: 4.25 tokens in
43.7 ms a round). That base is per-token work, not the speculation: the
dependency-bound idle between small kernels (graph replay already shown not to
help, 2026-12-03) and the trunk/expert bytes. Closing it means fusing kernels
across the layer, not tuning the MTP loop.

## Two-stage lm_head top-K threshold on the device (2026-12-15), landed

`gpu_topk` (the shortlist step of the two-stage lm_head, run for every MTP draft
step and every verify row on Flash-Next) synchronised the device and downloaded
the 4096-bin histogram to pick its threshold on the host, and issued five
fills and three allocations a call. Now a one-wave `lmhead_coarse_tau` kernel
scans the bins and leaves the threshold in device memory for the compact pass:
no host round trip, two fills and one allocation. The shortlist is capped at
2 kk + 512; the scan stops before a bin that would overflow it (the top bin
always stands), so every kept key is above every dropped one and the coarse
argmax is always in. zaya's private copy of the same function now calls the
shared one.

A first version freed the stats right after queueing the passes; the pool
handed them to the next row's call, whose zeroing raced the compact. The
stats now share the returned idx allocation. (`verify_lmhead_twostage`'s GPU
reference GEMV gave NaN on its synthetic weights; it now uses a CPU reference:
recall@1 64/64 at top-K 32 and 256.)

Served, three alternating pairs, decode tok/s (code / proof / prose):

| | Flash-Next | Qwen4 (one pair) |
|---|---|---|
| HEAD | 55.7-56.4 / 57.8-57.9 / 47.5-48.0 | 92.6 / 109.2 / 74.1 |
| device threshold | 55.9 / 58.1-58.3 / 47.5-48.2 | 93.5 / 110.6 / 74.7 |

Proof wins 3/3 pairs, Qwen4 all three prompts; code differs in text, not a
like-for-like pair. Flash-Next's code reply alternates between two greedy
texts on HEAD alone (`ce094d` / `c657d8` across runs), so its two-variant
output is pre-existing nondeterminism, not this change.

## Merging continuous batching into deploy (2026-12-16), held back

`feat/qwen4exp-continuous-batching` merged into the deploy branch (session
slots, batched-decode plumbing). The tiny-affected gate passes (no covered paths
changed). Served, on halo (Strix Halo gfx1151), pre-merge (A) vs merged (B),
two Flash-Next pairs and one Qwen4 pair, `engine_compare` median of 3:

| | A | B |
|---|---|---|
| Flash-Next pg8192 TTFT ms | 4671 / 4673 | 4973 / 4974 |
| Flash-Next pg8192 decode tok/s | 47.5 / 48.1 | 49.1 / 49.1 |
| Flash-Next pg512 TTFT ms | 608 / 445 | 492 / 539 |
| Qwen4 pg512 TTFT ms | 195 | 251 |
| Qwen4 pg512 decode tok/s | 105.7 | 81.8 |
| Qwen4 pg8192 TTFT ms | 2335 | 2444 |

Flash-Next 8K TTFT is +300 ms in both pairs, and its runs are tight on both
sides (4659-4671 vs 4825-5086). Qwen4 short-prompt TTFT is +56 ms with all
three runs on each side within 4 ms. Decode at 8K gains ~2-3%. Single-request
greedy text under B is identical across reps (`ec822c` / `5196aa` / `41e006`);
A's code prompt flips between two texts as noted above. Not deployed and not
pushed until the TTFT cost is found.
