# Qwen4-35B-A3B: bring-up, quality baseline and decode work (2026-12-06)

State box: gfx1151 (Strix Halo, 128 GB UMA), HIP 7.16. Model
`Qwen4-35B-A3B--oq4.hfq` (plain `--format oq4`: trunk Oq8G256, routed and
shared experts Oq4G256, hyper-connection mixes Oq4G256) with its MTP sidecar
`Qwen4-35B-A3B--mtp.oq8.hfq`. Same architecture as Flash-Next (qwen4_moe,
arch 26), scaled down: hidden 2048, 40 layers, 256 experts top-8, expert and
shared intermediate 512.

## Quality baseline

BF16 teacher from the source archive, wikitext-2, 24 x 2048:

| artefact | mean KLD | p99 | top-1 | PPL |
|---|---|---|---|---|
| oq4 (shipping) | 0.106 | 0.163 | 0.860 | 6.45 |
| oq4 + 4-bit RTN trunk (GDN qkv/z/out, attn q/o) | 0.150 | 0.215 | 0.836 | 6.56 |

The BF16 teacher needed 44718fc1f: routed BF16 experts had no per-expert
device form and fell back to f32 (8x), which ran out of memory.

The 4-bit trunk saved ~0.65 GB per token and bought only 41.4 -> 41.9 tok/s
plain decode (+1%) for +42% KLD. Trunk bytes are not what bounds this
model's decode; rejected.

## Decode / verify changes (all kept)

| commit | change | effect |
|---|---|---|
| dbe663150 | Oq4G256 slot GEMV v2: 16-byte loads, rows per wave by K | gate_up 1024x2048 94 -> 45 us, down 2048x512 38 -> 28 us (8 experts, cache-cold); plain 39.4 -> 41.7 tok/s |
| edf937411 | shared expert as slot 0 of the decode table launches | plain 41.5 -> 43.0 tok/s, ids identical |
| 124bf7507 | same fold for the verify rows (topk `lead_id`, combine `lead`) | MTP 58.4 -> 60.2 tok/s |
| bd77cd459 | Oq8 decode split-K sized by M as well as K | 2048x4096 53.6 -> 42.9 us; plain 43.1 -> 44.3 tok/s, ids identical |
| 926f75b83 | gemv_oq4_rows v2 (hyper-connection mixes in verify) | 8192x256 4 rows 26.5 -> 13.2 us; verify k=1/3/6 26.1/33.9/44.6 -> 25.3/32.2/41.2 ms |

Served (kvarn8 KV, MTP on with up to 7 drafts, two-stage lm_head q2:4096),
warm, code/proof/prose tok/s: 64.8/65.3/60.2 -> 72.3/68.3/62.4.
Flash-Next served was unchanged within noise (62.5/62.0/43.4).

## Negative results

- **Grouped WMMA expert slots for Oq4G256** (port of the compact G128
  `gemm_oqc128_slots_wmma`, members of one expert on the WMMA N dimension):
  verify k=1/2/3/6 25.5/29.0/32.1/41.0 -> 25.3/28.6/34.0/43.7 ms. At
  intermediate 512 the scalar v2 slot kernels, with L2 absorbing duplicate
  expert reads, already win.
- **Oq8 verify-rows split sized by M** (as bd77cd459 for decode): neutral
  (k=1/3/6 25.2/32.4/41.4 vs 25.3/32.2/41.2 ms); the per-row activation reads
  bound it.
- **gemv_oq4_rows v2 at one row** ties the decode kernels on every shape tried
  (8192x256, 256x8192, 1024x2048, 2048x512), so decode keeps them.

## Where a 4-row verify cycle goes (~35 ms span, 30.8 busy, ~1660 launches)

Oq8 trunk rows 7.4 ms (~175-196 GB/s), routed gate_up slots 6.4, down slots
3.7, hyper-connection mixes ~2.4 after v2, draft coarse lm_head (q2,
127 MB) ~0.75 ms per draft, BF16 router rows 12 us x 40 (~85 GB/s), launch
gaps ~4.5 ms. Plain decode: 23 ms/token against a ~10.4 ms byte floor; Oq8
trunk is the largest item (7.0 ms), then the q8_0 lm_head (2.4 ms without the
two-stage head) and launch gaps (~4.7 ms over ~2000 launches).
