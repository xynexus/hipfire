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

## Result so far

| | 2.7K-token prefill, ms |
|---|---|
| start | 1947, 1962 |
| `_q` routed GEMMs | 1821, 1839 |
| + batched KVarN close | 1712, 1731 |

Exact wt2 KLD 0.05846 before and after both.
