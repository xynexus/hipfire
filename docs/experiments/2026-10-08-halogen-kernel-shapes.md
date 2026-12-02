# halogen 0.1.4: the shape of its gfx1151 kernels

2026-10-08. What the device code in halogen's engine binary does, read from the
binary, to explain why it prefills Qwen3.8-27B ~2x faster than hipfire on the same
box (566 t/s pp32768 / 710 t/s pp2048 published, against our 318 t/s on a cold
13.3K prompt).

**Shapes only.** halogen is closed source under an EULA that permits reverse
engineering but asks that derived source or kernels not be redistributed as one's
own. Nothing here is code; it is tile sizes, instruction mixes and data formats,
which is what we need to decide where our own time goes.

## Provenance and method

- Image `ghcr.io/peonist-ai/halogen:0.1.4` (ROCm 7.14.0 wheels, Python front-end).
  Engine `/usr/local/bin/halogen`, 4.99 MB, sha256 `a8a6131a1ccde523…`, links
  `libamdhip64.so.7` and `libhipblaslt.so.1`.
- `.hip_fatbin` (4.4 MB) holds 8 offload bundles, one per translation unit, each a
  `hipv4-amdgcn-amd-amdhsa--gfx1151` code object (`clang-offload-bundler
  --unbundle`). Kernel symbols are **not stripped** and keep their template
  arguments, so the families below are named by the binary itself.
- Per-kernel VGPR/LDS/scratch from the AMDGPU metadata note
  (`llvm-readobj --notes`); instruction mixes from `llvm-objdump --mcpu=gfx1151`.
- Image env defaults that name the dispatch thresholds: `HALOGEN_W4A4=64`,
  `HALOGEN_ATTN_FA=64`, `HALOGEN_ATTN_SD=1024`, `HALOGEN_DN_CHUNK=64`.

## Inventory

| code object | family | what it is |
|---|---|---|
| co7 | `k_actq<bool>`, `k_gemm_i4<bool>` | W4A4 prefill GEMM + int4 activation quantize (>= 64 rows) |
| co4 | `k_attn_fa`, `k_attn_fa2<H,…>` (43) | prefill flash attention, bf16 WMMA (>= 64 rows) |
| co6 | `k_attn_sd_l/_w<1..8,bool>`, `k_attn_sd_merge` | split-KV decode/verify attention (ctx >= 1024) |
| co3 | `k_dnc_*` (116; 77 are `k_dnc_scan3<…>`) | chunked Gated DeltaNet prefill, chunk 64 |
| co5 | `k_dequant<0..2>`, `k_gemv<fmt,rows,…>` (42) | weight dequant to bf16; decode / verify GEMVs |
| co1 | norms, rope, conv1d, sampling, `k_dn_step`, `k_attn` | decode-side glue and per-token kernels |
| co2 | `k_dr_*` | DFlash2 drafter |

All wave32.

## Prefill GEMM: `k_gemm_i4`

- **One int4 pass.** Weights and activations both packed int4, each with an f16
  scale per 256-wide K group. The core is `v_wmma_i32_16x16x16_iu4`, 128 per
  K-iteration; after each group the i32 accumulators go through
  `v_cvt_f32_i32` + `v_fma_mix_f32` (64 + 64) into f32 accumulators.
- **Tile 128 x 128 x 256.** 256 threads = 8 waves, 8 WMMA tiles (32 x 64) each.
  211 (`<true>`) / 238 (`<false>`) VGPRs, no spills.
- **LDS 37 KB, one stage.** Two 128-row operand tiles at a 144-byte stride (128 B
  of nibbles + 16 B pad), then 512 B of f16 scales. Operand reads are 48
  `ds_load_b128` per iteration.
- **Naive staging.** Barrier; each thread `global_load_b128` -> `s_waitcnt
  vmcnt(0)` -> `ds_store_b128`, four times per operand; barrier; compute. No
  register prefetch, no double buffer. Latency hiding is occupancy alone (~3
  workgroups per WGP by VGPR and LDS).
- **No correction pass.** The operand is plain int4. Per their `QUANT.md` the
  checkpoint is 35.87 GB while decode streams 23.51 GB; the ~12 GB decode never
  touches fits a separate int4 copy of the trunk kept for prefill. Inference, not
  read from the binary.
- `k_actq`: one wave reduces each group (25 `ds_bpermute`, max/add, `v_rndne`) to
  an f16 scale and packed int4. No large rotation in the kernel.

Compare ours (`gemm_oq_compact_iu4x2_w64`): W4A8 as **two** iu4 passes, then the
separate sparse overlay pass (`oq_compact_overlay_correct_tr`, 15-18% of 27B
prefill). Their kernel is less sophisticated per instruction than ours; it wins by
doing half the matrix work and no correction. Both are precision choices: W4A4
measured +55% mean KLD on our weights (2026-08-23-w4a4-daemon-validation.md);
they quote about -0.45 pt top-1 for +9% prefill.

## Prefill attention: `k_attn_fa2<H, …>`

- **bf16 K/V on bf16 WMMA** (`v_wmma_f32_16x16x16_bf16`). The KV pool is 64 KiB
  per token per slot, which is exactly 16 layers x 4 KV heads x 256 x (K,V) x 2 B.
  No quantized cache, so no unpack on the hot path.
- **GQA-shared workgroups.** Workgroup = 192 x H threads (H = 1, 2, 4), i.e. 6, 12
  or 24 waves: the six query heads that share a KV head run together over one
  staged K/V tile. LDS 31-64 KB.
- **Not tightly tuned.** Most variants sit at 240-256 VGPRs and spill 50-100 to
  scratch; only `<4,1,true,5,1,3>` and `<…,4>` are spill-free. Exponent as
  `v_exp_f32` + `v_ldexp_f32` with integer range reduction.

Our KVarN prefill attention spends ~13 ms of a 2048-row call unpacking 4-bit K
and Q8 V; their layout does not pay that, at 2.5x our KV bytes per token.

## Gated DeltaNet prefill: `k_dnc_*`

Chunk 64. Almost all VALU (64 f16 WMMAs in the whole object), heavily templated:
`k_dnc_scan3` has 77 instantiations over tile, unroll and head-split parameters,
plus `att2..att9`, `ut..ut4`, `prep`. They tuned this by enumeration.

## Decode: software FP8 by lookup table

gfx1151 has no FP8 conversion instructions and no FP8 WMMA, so FP8 is decoded in
software:

| `k_dequant` / `k_gemv` fmt | LDS table | decode |
|---|---|---|
| 0 | 256 x u32 pair table (two bf16 per byte, from a 16-entry codebook) + 256 x f32 E4M3 table computed in-kernel | NVFP4: E2M1 pairs x E4M3 scale per 16 values |
| 1 | 256 x u32 read from the checkpoint, rounded to bf16 | per-tensor 8-bit codebook x f16 scale |
| 2 | 256 x u16 E4M3 -> bf16 computed in-kernel (`(1+m/8)·2^(e-7)`, `m·2^-9` subnormal) | FP8 E4M3 rows x bf16 row scale |

Every weight byte is a `ds_load_u16` / `ds_load_b32` table lookup; the GEMVs then
run `v_dot2_f32_bf16` (4080 in co5). `k_gemv<fmt, rows, …>` instantiates rows 1-8
for DFlash verify widths. The prefill path never touches FP8: it runs the int4 copy.
hipBLASLt is linked; `k_dequant` writing bf16 suggests it backs the
`HALOGEN_W4A4=0` path (dequant to bf16, then a hipBLASLt GEMM). Inference.

## Measured here, same prompts as hipfire

halogen 0.1.4 in podman, prompt cache off (`HALOGEN_CACHE_MB=0`), 65K slot,
hipfire stopped; `prefill_reqs.py`'s CAE-sources prompts, max_tokens 1. Its
engine log names the checkpoint's dtypes: bf16 2.96 GB, `q4c` 9.93 GB, `fp8r`
10.63 GB, `i4l` 12.35 GB -- `i4l` is the int4 prefill copy decode never reads.

| Qwen3.8-27B | hipfire master (0ac038c33) | halogen |
|---|---|---|
| cold 13.3K prompt | 38.2 s (349 tok/s) | 22.5-23.4 s (~580 tok/s) |
| tokens 13.3K-21.1K | 32.7 s, attached step (237 tok/s) | ~14.5 s marginal (~535 tok/s) |
| whole 21.1K prompt, cold | -- | 37.4 s (565 tok/s) |

The gap is wider at depth (2.26x) than over a cold prompt (1.67x): halogen's
per-token rate falls ~8% from the first 13K to the next 8K, hipfire's ~32%. The
GEMM is depth-independent, so the difference is attention.

## What this means for hipfire

1. The 2x is mostly arithmetic we choose to do: the second iu4 pass (A8) and the
   overlay correction. Kernel scheduling is not where they beat us.
2. The overlay correction is the piece with no counterpart on their side, and the
   one where our implementation is furthest from its floor: 3 MACs per output per
   256-group (1.2% of the GEMM's MACs) costing ~35-40% of the GEMM's time.
3. A bf16/f16 KV cache would remove our attention unpack at 2.5x the memory per
   token. Wrong trade for many concurrent sessions, which is what Corrode runs.
4. Next measurement: run halogen under rocprofv3 on our 13.3K prompt for the
   per-kernel time split, instead of inferring it from instruction counts.
