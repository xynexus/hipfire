# Quantizing Models

`hipfire-quantize` converts Hugging Face safetensors directories, GGUF files, or
source-precision `.hfq` files into HipFire `.hfq` artifacts.

The default quant is `oq4.25++`. Omitting `--format` selects its mixed 4.25-bit
Opus storage plus AWQ and Hessian/LDLQ recipe; the corresponding calibration
artifact is therefore required. Pass `--format` explicitly to select another
encoding.

## Basic Usage

```bash
cargo run --release -p hipfire-quantize -- \
  --input /srv/huggingface/models--Qwen--Qwen3.5-9B/snapshots/<snapshot> \
  --output ~/.hipfire/models/Qwen3.5-9B--oq4.hfq \
  --format oq4
```

The output filename should use the canonical artifact convention:

```text
<family>[-]<version>-<size[-effective/active]>[-tag1][-tag2...][.feature1[.feature2...]].<format>[.arch].hfq
```

Examples:

```text
Qwen3.5-9B--oq4.hfq
Qwen3.5-9B--oq4+.hfq
Qwen3.5-9B--oq4++.hfq
Qwen3.5-9B--mq4l.hfq
Qwen3.5-9B--mq4+.gfx1103.hfq
```

## Embedding Tables: Usually the Biggest Win

**Check `--embed-precision` before tuning anything else on a large-vocab model.**
On a tied-embedding model the embed table is *also* the lm_head, and at a large
vocab it dominates both the artifact and the decode bandwidth. The default is
`source`, which keeps it at the checkpoint's float width.

Measured on Qwen3.5-0.8B (248320 x 1024 tied embed = 254.3M of 752.4M text params,
**29%**), same `oq4.25++` body, only the embed varying. KLD is against a bf16
reference on a held-out slice:

| `--embed-precision` | artifact | bpw | KLD | decode tok/s |
|---|---|---|---|---|
| `source` (bf16, the default) | 647.3 MB | 6.88 | 0.0446 | 156.0 |
| `q8` | 550.2 MB | 5.85 | 0.0449 | — |
| `hfq4` | 415.1 MB | **4.41** | 0.0755 | **194.1** |

Three things follow:

- **`q8` is free here.** +0.0002 KLD is noise, for −1.03 bpw and −97 MB. The
  `source` default was spending a whole bit per weight, model-wide, for nothing
  measurable.
- **`hfq4` is cheap and *faster*.** +0.031 KLD buys another −1.44 bpw, and decode
  goes up **24%** because the tied lm_head GEMV reads 135 MB instead of 367 MB.
  It is a throughput lever, not just a size one.
- **A float embed can make a sub-4-bit target arithmetically impossible.** A bf16
  embed on this model costs 4068 Mbit on its own, against the 3092 Mbit a 4.0 bpw
  budget allows for the *entire* model.

`hfq4` is opt-in and should stay that way: the embed seeds the residual
*unnormalized*, so at 4 bits and below its error is the largest per-tensor KLD cost
in an otherwise low-bit model. The standing advice to keep embeddings wide holds
**at 4 bits and below** — it does not justify the gap between `q8` and `bf16`.

Scale matters: this is a 248k vocab on a 0.8B model. On a 30B model with the same
vocab the embed is a few percent of the weights and none of this is worth the risk.

### Related knobs

- `--no-coarse-lmhead` disables the two-pass coarse lm_head tier. That tier makes
  decode's output projection ~4x cheaper but costs **+1.36 bpw** at a 248320-row
  vocab, which can decide whether a build lands under 4 bits/weight. It is emitted
  only on the `.hfq`-source path, not the `.hfa`/safetensors path.
- The `qtip3` path force-quantizes the embed to `Q8F16` on its own; only an
  explicit `--embed-precision hfq4` overrides it.
- Tag the embed width in the artifact name so it is recoverable later:
  `Qwen3.5-0.8B-e4--oq4.25++.hfq` (precedent: `Llama-3.2-1B-Instruct-e16--oq4++.hfq`).

## Quant Token Taxonomy

Quant tokens describe weight encoding only:

```text
<family><bitwidth>[l][+][+]
```

- `mq` / `MQ` is affine Magnum Quant.
- `oq` / `OQ` is symmetric Opus Quant.
- `l` after the bitwidth means Lloyd-Max/codebook MQ encoding, for example
  `mq4l`. Do not use `lloyd-mq4` for new artifacts.
- A first `+` means clip-search, SmoothQuant, AWQ, or a comparable
  activation-aware clipping/scaling pass.
- A second `+` means Hessian/LDLQ error feedback.
- A third `+` means full quantization-aware training (QAT) on top of the `++`
  solve, for example `oq4.25+++`. An upstream QAT checkpoint keeps its `-QAT`
  tag in the human-readable name instead.
- Mixed precision includes a decimal place in the bitwidth, for example
  `mq4.5+` or `oq4.25++`.

Features are dot groups before the quant token, never a quant suffix. An
EMBEDDED feature takes a `+` prefix (`Qwen3.5-9B--+mtp.+vl.oq4.hfq`,
`Gemma-4-8B--+dflash.+triattn.oq4++.gfx1151.hfq`); without the prefix the name
is a sidecar that IS that role (`Gemma-4-8B--dflash.oq4+.hfq`). The prefix `+`
and the quant-suffix `+` never collide.

## Public Quant Names

### Magnum Quant

Magnum Quant (`mq`) is the FWHT-rotated weight family used by the main
Qwen3.5-style runtime path. MQ tokens describe stored weight precision and
offline calibration. They do not force a particular activation precision; decode
GEMV commonly consumes full-precision rotated activations, while batched prefill
may use F16 WMMA or Q8_1/MMQ activation paths for throughput.

The public MQ producer grammar is `mqN`, `mqN+`, or `mqNl`:

| Token | Meaning | Current status |
|---|---|---|
| `mq2` | 2-bit affine MQ, 256-element groups | implemented as `MQ2G256`; research-gated for quality |
| `mq3` | 3-bit affine MQ, 256-element groups | implemented as `MQ3G256` |
| `mq4` | 4-bit affine MQ, 256-element groups | implemented as `MQ4G256`; default production MQ shape |
| `mq5` | 5-bit affine MQ, 256-element groups | reserved/planned; do not publish artifacts yet |
| `mq6` | 6-bit affine MQ, 256-element groups | implemented as `MQ6G256` |
| `mq7` | 7-bit affine MQ, 256-element groups | reserved; no current codec/runtime path |
| `mq8` | 8-bit MQ endpoint, symmetric int8 weights | implemented as `MQ8G256` in the runtime/kernel family; not a general CLI default format |
| `mqN+` | same `mqN` weight layout plus clip-search and AWQ/SmoothQuant-style calibration | same base kernels and dtype as `mqN`; only claim quality after eval evidence for that bitwidth |
| `mqNl` | Lloyd-Max/codebook MQ with `2^N` centroids per group | implemented today for `mq2l`, `mq3l`, and `mq4l` only |

`mqN+` is a producer-side quality recipe, not a new runtime format. The
quantizer strips the trailing `+`, enables clip-search, enables AWQ at the
default alpha unless overridden, and writes the same base MQ weight layout plus
any required sidecar. Runtime dispatch therefore reuses the `mqN` kernels. For
example, `mq4+` remains `MQ4G256` in the loader and uses the same MQ4 GEMV/GEMM
families as `mq4`.

`mqN++` is reserved for producer-specific Hessian/error-feedback MQ recipes,
and the model resolver recognizes tokens such as `mq4++`. It is not a generic
`hipfire-quantize --format mqN++` producer today. A valid MQ++ artifact must
still contain legal base `mqN` weights, plus any sidecar needed by the runtime,
so it can reuse the same loader dtype and kernels as `mqN`/`mqN+`.

Lloyd-Max/codebook MQ uses the canonical artifact spelling `mqNl`, for example
`mq4l`. The current quantizer still accepts legacy CLI spellings such as
`--format lloyd-mq2`, `--format lloyd-mq3`, and `--format lloyd-mq4`; new
artifact names should use `mq2l`, `mq3l`, or `mq4l`.

Do not publish `mq5`, `mq7`, or higher Lloyd spellings just because the grammar
allows them. Add the dtype, quantizer arm, loader mapping, kernels, and
coherence/eval evidence first.

### Opus Quant

Opus Quant (`oq`) is the symmetric FWHT-rotated signed-integer family. OQ tokens
describe stored weights and calibration. The runtime can reuse the same OQ
weights with different activation precision paths.

| Format | Stored weights | Calibration recipe |
|---|---|---|
| `oq4` | signed int4 OQ, 256-element groups | plain RTN/clip path |
| `oq4+` | same `oq4` bytes | AWQ/SmoothQuant-style activation-aware scaling |
| `oq4++` | same `oq4` bytes | `oq4+` plus full-Hessian LDLQ/OBS error feedback |
| `oq8` | signed int8 OQ, 256-element groups | plain RTN/clip path |
| `oq8+` | same `oq8` bytes | AWQ/SmoothQuant-style activation-aware scaling |
| `oq8++` | same `oq8` bytes | `oq8+` plus full-Hessian LDLQ/OBS error feedback |

The Rust code still uses internal enum names such as `Oq4G256` and `Oq8G256`.
Those are implementation details; artifact names should use the canonical `oq*`
tokens.

For an OQ8 matrix whose logical `K` is not divisible by 256, the quantizer
stores one independently zero-padded final group per row and tags the tensor as
`Oq8G256RowPadded` (`quant_type=43`). Its payload is
`M * ceil(K/256) * 258` bytes while its HFQ shape remains logical `[M,K]`.
This layout is XDNA-native and must not enter the GPU OQ8 unpacker. Exact-width
OQ8 matrices retain `Oq8G256` (`quant_type=35`) and remain usable by either
backend. Set `HIPFIRE_OQ_RAGGED_Q8` while quantizing when a GPU-compatible
artifact is required; ragged matrices then use `Q8F16` instead.

For a Qwen3 or EmbeddingGemma SentenceTransformers checkpoint intended for the
XDNA2 embedding path, add `--npu-embedding`. This reads `modules.json`, the
pooling/Dense module configs, and `config_sentence_transformers.json`, then
embeds a typed `hipfire.embedding.v1` contract in the HFQ metadata. The contract
records prompt roles, pooling, output dimensions, the 128/256/512/1024/2048
sequence buckets, the 4096-padded-row dispatch ceiling, and the required AIE2P
Opus storage layout. Runtime admission reads that metadata and never infers NPU
execution from the filename.
The compiled manifest and resident buffer contract are specified in
[Qwen3 embedding image ABI](npu/QWEN3-EMBEDDING-IMAGE-ABI.md).

```bash
cargo run --release -p hipfire-quantize -- \
  --input /srv/huggingface/models--Qwen--Qwen3-Embedding-0.6B/snapshots/<snapshot> \
  --output ~/.hipfire/models/Qwen3-Embedding-0.6B--npu.oq8+.gfx1151.hfq \
  --format oq8+ \
  --npu-embedding \
  --imatrix <Qwen3-Embedding-0.6B.imatrix.gguf>
```

### Cross-encoder rerankers (Qwen3-Reranker)

A reranker is **not** an embedding model and must not be quantized through the
SentenceTransformers path above. `Qwen3-Reranker-*` is a plain causal LM —
`architectures: ["Qwen3ForCausalLM"]`, `model_type: qwen3` — that answers a yes/no
question about a `(query, document)` pair. Quantize it as an ordinary Qwen3.

**Restore the archive first.** These ship as `.hfa`; the quantizer takes a HuggingFace
directory, a `.gguf` or a `.hfq`, not an archive.

```bash
hipfire repack --input /srv/hipfire/models/Qwen3-Reranker-0.6B.hfa --check
hipfire repack --input /srv/hipfire/models/Qwen3-Reranker-0.6B.hfa \
  --output /srv/hipfire/staging/qwen3-reranker-0.6b
```

**Two errors you will hit, in order, and why.** The quantizer treats the presence of
`modules.json` as "this is a SentenceTransformers embedding checkpoint":

```
error: embedding metadata: unsupported SentenceTransformers module type
       "sentence_transformers.cross_encoder.modules.logit_score.LogitScore"
```

Removing just that entry then produces:

```
error: embedding metadata: SentenceTransformers modules.json has no pooling module
```

which is the same assumption stated the other way — a cross-encoder has no pooling,
because it scores from logits rather than from a pooled vector.

**Move the SentenceTransformers sidecars aside and quantize normally.** They describe
how the `sentence_transformers` library wraps the model; none of them is weight data.

```bash
cd /srv/hipfire/staging/qwen3-reranker-0.6b
mkdir -p .st-sidecars
mv modules.json config_sentence_transformers.json sentence_bert_config.json .st-sidecars/

hipfire quantize \
  --input /srv/hipfire/staging/qwen3-reranker-0.6b \
  --output ~/.hipfire/models/Qwen3-Reranker-0.6B--oq8.hfq \
  --format oq8
```

Nothing is lost by doing this. The `1_LogitScore` module carries **no weights** — it is
a 57-byte config holding two token ids (`true_token_id: 9693`, `false_token_id: 2152`),
which are the same constants `hipfire_serving_core::pooling::rerank_yes_no` documents.
Confirmed on the 0.6B: 0 of its 310 tensors are a score/head/classifier.

Result for `Qwen3-Reranker-0.6B` at `oq8`: 595.8M params, 100% quantized, **682 MB**.

**Install it where the daemon looks.** `~/.hipfire/models/` is what is served, and the
model id is the filename minus `.hfq` (so the file above is served as
`Qwen3-Reranker-0.6B--oq8`). `/srv/hipfire/models/` is a build and archive store and is
**not** served. A newly added artifact appears in `/v1/models` without restarting the
daemon.

**Verify.** Note the flag inconsistency: `quantize` and `repack` take `--input`, while
`hfq` and `inspect` take a positional path.

```bash
hipfire hfq verify ~/.hipfire/models/Qwen3-Reranker-0.6B--oq8.hfq   # "all 310 tensors decode"
hipfire inspect     ~/.hipfire/models/Qwen3-Reranker-0.6B--oq8.hfq
```

(`hipfire hfq verify --help` panics — it treats `--help` as the path.)

**Using it.** `/v1/rerank` routes a non-embedding model through the cross-encoder path
and reports which scorer ran:

```bash
curl -s localhost:11435/v1/rerank -H 'Content-Type: application/json' -d '{
  "model": "Qwen3-Reranker-0.6B--oq8",
  "query": "a queue for one producer and one consumer",
  "documents": ["wait-free single-producer-single-consumer bounded queue",
                "lock-free multi-producer-multi-consumer queue"]}'
# {"mode":"cross-encoder","results":[{"index":0,"relevance_score":0.995}, ...]}
```

`mode` is `cross-encoder` here and `cosine` for an EmbeddingGemma or Qwen3-embedding
model, which is scored by embedding each side independently. The two are not
interchangeable — cosine blends a document into a single vector and cannot express
"matches on two axes at once" — so check `mode` rather than inferring it from the model
name.

**Still missing:** the generation API exposes no `logprobs`, so a client cannot reproduce
this scoring itself against an arbitrary causal LM. See
`docs/todo/2026-09-02-logprobs-on-the-generation-api.md`.

The plus marks are positional:

- `+` means activation-aware clipping/scaling. The quantizer auto-enables AWQ
  for `oq4+`, `oq8+`, and `mqN+`; provide an imatrix or Hessian-derived imatrix
  so the scaling is real.
- `++` means the same first-stage calibration plus Hessian/LDLQ feedback.
  `oq4++` and `oq8++` are wired to `--hessian`; MQ++ tokens are reserved for
  producer-specific artifacts and need an explicit producer/evidence trail.
- No suffix means the plain weight codec.

For a quality-gated `oq4+` artifact, provide activation calibration inputs:

```bash
cargo run --release -p hipfire-quantize -- \
  --input <source-model> \
  --output ~/.hipfire/models/<name>--oq4+.hfq \
  --format oq4+ \
  --imatrix <model>.imatrix.gguf
```

For a quality-gated `oq4++` artifact, provide full-Hessian calibration inputs:

```bash
target/release/hipfire-coexistence calibrate \
  --model /srv/huggingface/models--Qwen--Qwen3.5-397B-A17B \
  --corpus benchmarks/calib/calib-5m.txt \
  --output ~/.hipfire/calib/Qwen3.5-397B-A17B.calib.hfq \
  --kldref \
  --sequence-batch 64 \
  --time-tile 32 \
  --max-rows 2048 \
  --min-expert-activations 2048 \
  --expert-capture-target 4096 \
  --expert-capture-tile-rows 256 \
  --required-expert-fraction 1.0 \
  --sampling-seed 1 \
  --expert-coverage-policy preserve-undercovered \
  --layer-prefetch-bytes 17179869184
```

The family-neutral native engine resolves a thin model adapter, loads the
embedding once, keeps layer-boundary activations in host memory or an mmap
spool, then loads one layer from the original safetensor shards and runs every
calibration microbatch before releasing that layer. Per-layer
Hessians/imatrices are spooled to disk immediately. The final norm/lm-head load produces
`lm_head.kldref_{idx,logit,logz}` without another BF16 checkpoint sweep. The
native read ledger rejects attempted tensor rereads. Routed experts are
captured separately with per-expert coverage and tile-admission telemetry.
Undercovered experts either fail the strict gate or are explicitly listed for
BF16/F16 preservation.

Audit a completed native artifact before using it for the second pass:

```bash
target/release/hipfire-coexistence artifact audit-calibration \
  --input ~/.hipfire/calib/<model>.calib.hfq
```

This family-neutral, index-only gate exits nonzero when the tensor index and
metadata disagree. It reconciles the one-read ledger, Hessian/imatrix counts
and encodings, job and microbatch geometry, KLDREF shapes/position map, every
routed expert's full/admitted stream counts, coverage deficits, and the exact
BF16/F16 preservation set. Its JSON report explicitly sets
`payload_values_checked` to false: use the full resident/streamed comparator
and held-out quality gates below to prove numerical finiteness and quality.

For a resident-versus-layer-streamed parity run, generate both calibration
packages from the same frozen sample set. After the streamed artifact exists,
the resident oracle consumes its embedded native job rather than retokenizing
the corpus or concatenating independent sequences. A fresh uninterrupted
streamed run can also write a bounded post-layer residual sidecar; this is
deliberately separate from the quantizer-facing calibration artifact:

```bash
target/release/hipfire-coexistence calibrate \
  --model <same-source-safetensors> \
  --corpus <same-corpus> \
  --output /tmp/streamed.calib.hfq \
  --residual-probe-output /tmp/streamed.residuals.hfq \
  --residual-probe-rows 16 \
  <same-calibration-options>
```

Then run the already-loaded resident model over the exact serialized job:

```bash
target/release/hipfire lock acquire resident-calibration --watch-pid "$$"
cargo run --release -p hipfire-runtime --example collect_artifacts -- \
  --model <same-source-bf16.hfq> \
  --job-from /tmp/streamed.calib.hfq \
  --output /tmp/resident.calib.hfq \
  --residual-probe-output /tmp/resident.residuals.hfq \
  --residual-probe-rows 16
target/release/hipfire lock release
```

Qwen3.5 and Gemma3 resident collectors recreate KV/recurrent state for every
sample in the job, accumulate statistics across those independent forwards,
and emit the same non-terminal KLD position map. The legacy no-`--job-from`
form remains a single concatenated stream and is not independent-sample parity
evidence. Compare the completed packages offline:

```bash
target/release/hipfire-coexistence artifact compare-calibration \
  --reference /tmp/resident.calib.hfq \
  --candidate /tmp/streamed.calib.hfq \
  --atol 1e-5 \
  --rtol 5e-3
```

The comparator is family-neutral and does not load a model or GPU. It requires
matching corpus and sample fingerprints by default, checks the tensor set,
shapes, per-tensor activation counts, KLDREF metadata, and every finite tensor
value. Dense-F32 and compact BF16-triangle Hessians are compared through the
same logical diagonal/lower-triangle view; KLDREF indices are exact. When both
packages carry routed-MoE telemetry, it also normalizes the resident histogram
and streamed expert records, then requires exact routed-token, routed-slot,
dropped-index, top-1, and top-k counts with tolerance-bounded route-weight sums.
Missing per-layer router telemetry on only one side is a comparison failure. Use
`--allow-unproven-provenance` only for diagnostic comparison of a legacy
resident artifact that predates the matched-sample metadata contract. Such a
run is not admission evidence.

Compare the residual sidecars separately. Their canonical sample/position/token
map, source family, architecture, corpus/sample fingerprints, layer count, and
hidden width must match exactly; every finite F32 post-layer value is then
checked with the requested absolute/relative tolerance:

```bash
target/release/hipfire-coexistence artifact compare-residuals \
  --reference /tmp/resident.residuals.hfq \
  --candidate /tmp/streamed.residuals.hfq \
  --atol 1e-5 \
  --rtol 5e-3
```

Residual probes are parity/debug evidence, not production-calibration payloads.
The streamed producer refuses probe capture with `--resume` or
`--pause-after-layers`, because a partial sidecar must never masquerade as a
complete all-layer comparison.

The routed telemetry includes grouped microbatch count, active-expert
sum/maximum, padding rows, capture-gather launches, full and final-partial
reduction tiles, and the routed-token saturation point. This makes capture
batch economics inspectable from the artifact instead of reconstructing them
from aggregate expert hits.

The CLI's automatic geometry ceiling is 2,048 rows. It probes the adapter's
layer/state/scratch estimate against live VRAM and verifies the candidate with
a real allocation, falling back to a smaller geometry where required. A gfx1151
sweep on the 397B source selected 2,048 rows and sequence batch 64 for the
production recipe; explicit geometry remains part of the artifact fingerprint
and is required when reproducing that run on another host.

Run the command once with `--dry-run` before allocating the artifact. The JSON
report includes the compact/dense Hessian mode, calibration payload estimate,
part-plus-final-assembly peak, mmap boundary bytes, safety margin, filesystem
free bytes, and a sufficiency verdict. A fresh run is refused when this
conservative bound does not fit. Corpus tokenization is windowed according to
the remaining requested sample geometry, so a small smoke does not tokenize a
large concatenated prefix before truncation.

For a bounded real-weight mechanism check, add `--pause-after-layers N`. The
engine commits exactly `N` total layers, the boundary checkpoint, and the
monotonic read ledger, then returns `status: paused` without publishing a
calibration artifact. Continue the same job with `--resume` and either a larger
pause count or no pause count. The pause control changes execution scheduling,
not the run fingerprint or final artifact semantics. Each committed layer also
records load/upload, execution, capture-write, collector-finish, part-sync/hash,
and total pre-checkpoint time; the same timing history is copied into the final
artifact for throughput and resume ETA analysis.

Network-backed sources use a bounded one-layer lookahead by default. After
layer N is GPU-resident, a family-neutral worker reads layer N+1's canonical
physical source ranges through one fixed 8 MiB worker chunk into bounded
resident host staging while N executes. The tensor reader consumes complete
views directly from staging, then frees it immediately after N+1 uploads;
tensors that do not fit completely are not retained and safely fall back to the
source mmap. The worker never consumes the logical read ledger and waits only
for an unfinished tail. The default budget is 16 GiB, but admission reserves
both 32 GiB of live host memory and the next layer's upload footprint. It also
disables a transition when Linux reports any full-memory PSI in the latest
10-second window or less than 25% free swap. Use `--layer-prefetch-bytes 0` to
disable it explicitly. Checkpoints record read and staged bytes, direct staged
consumption, background and foreground timing, source decode/upload/release
phases, errors, and why the following transition was pressure-disabled. Older
schema-1 checkpoints remain inspectable as historical evidence, but a new
schema-2 binary deliberately refuses to resume them. Schema 2 records the
calibration engine executable identity separately from the semantic run
fingerprint, so changing the binary between layers cannot silently mix
execution semantics or instrumentation. Resume with the original binary or
restart the calibration under the new engine. A completed artifact remains
portable to a later compatible quantizer because producer identity is
provenance, not part of its calibration recipe.

The mmap boundary manifest is bound at creation to both identities, before
embedding materialization begins. This also closes the pre-layer-0 crash case:
a different executable, source/recipe fingerprint, or sample set cannot reuse
an embedding boundary that has no layer progress file yet.

On unified-memory systems, completed safetensor ranges receive mapping-level
`MADV_DONTNEED` plus a backing-file cache hint after their synchronous GPU
upload. A canonical range with a declared tied-weight alias is retained until
the alias view is consumed. This bounds layer-stream RSS without turning a tied
embedding/lm-head into an untracked source reread; later access safely refaults
the original read-only bytes.

This is one BF16 source-checkpoint pass. `hipfire-quantize` is the second
source-checkpoint pass. Later KLD/PPL evaluation reads the quantized HFQ, not
the BF16 safetensors. `scripts/depreciated/collect_hessian.py` remains an explicit
parity/debug oracle; it is not the production model-forward path.

KLDREF is the teacher signal for comparing quant candidates; it is not an
input to the Hessian calculation itself. `hipfire-quantize` consumes the
Hessian/imatrix records for AWQ/LDLQ, while the bundled KLDREF is retained for
matched-corpus candidate scoring and promotion evidence.

```bash
cargo run --release -p hipfire-quantize -- \
  --input <source-model> \
  --output ~/.hipfire/models/<name>--oq4.25++.hfq \
  --format oq4.25++ \
  --awq \
  --ldlq \
  --hessian ~/.hipfire/calib/<Model-Size>.calib.hfq
```

The two commands can be run as one resumable workflow. Extra quantizer flags
go after `--`:

```bash
python3 scripts/two_pass_quantize.py \
  --model /srv/huggingface/models--Qwen--Qwen3.5-397B-A17B \
  --calib ~/.hipfire/calib/Qwen3.5-397B-A17B.calib.hfq \
  --output ~/.hipfire/models/Qwen3.5-397B-A17B--oq4.25++.hfq \
  --format oq4.25++ \
  --batch-size 64 \
  --time-tile 32 \
  --max-rows 2048 \
  --calibration-segment-layers 4 \
  -- --awq --ldlq
```

The native calibration command owns the shared GPU lock directly; the wrapper
scopes pass 2 under `hipfire lock run` without nesting locks. It writes an atomic
`*.two-pass.json` manifest containing the native read ledger and both artifact
fingerprints. Before either a fresh or reused artifact can enter pass 2, the
wrapper runs `artifact audit-calibration` and embeds its fingerprint-bound
structural report in that manifest. Use `--skip-calib` to resume pass 2 from an existing artifact,
and `--dry-run` to inspect both commands without loading the model. Geometry is
part of the two-pass recipe fingerprint, so a resume cannot silently change its
sequence batch, time tile, or row budget. The expert activation floor, capture
target/tile, required fraction, deterministic sampling seed, and strict versus
preserve-undercovered policy are also explicit two-pass options and recipe
fields, so quality-policy changes cannot reuse stale calibration provenance.
`--calibration-segment-layers N` is a process-lifetime bound and defaults to
four durable layers. It uses the native absolute pause boundary and durable
layer checkpoint, validates that each child advanced exactly as requested,
releases the process mappings between segments, and leaves the final child
unbounded so artifact/KLDREF finalization runs. Pass zero to request one
uninterrupted process. This is execution provenance rather than a semantic
recipe input; changing it does not invalidate compatible completed calibration.
The manifest also records cumulative native calibration seconds (including
segmented wrapper restarts), successful quantization seconds, and the last
failed or interrupted quantization-attempt duration. SIGINT/SIGTERM exits are
recorded as `quantization_interrupted` with their return code and signal;
ordinary nonzero exits are `quantization_failed`. Retrying clears the old
failure record but preserves the completed calibration provenance. Partial
quantizer spills are never deleted implicitly, and every retry repeats storage
admission before launching pass 2. These are execution measurements, not
semantic recipe fields, and provide the capture-cost input required by
controlled expert-floor and capture-target sweeps.
With `--skip-calib`, the wrapper also executes the native no-GPU dry plan and
requires the existing artifact to match its family/adapter/architecture,
source fingerprint and shard set, tokenizer/corpus/sample fingerprints,
microbatch and F32 boundary geometry, expert capture policy, and KLDREF recipe.
It also requires the native structural audit and run fingerprint; the latter binds the complete adapter
tensor plan, calibration job, and geometry. The producer executable identity is
recorded separately in the artifact and copied into the two-pass manifest; it
guards in-progress checkpoint resume without unnecessarily invalidating a
completed compatible artifact. An HFQM header alone is not sufficient evidence
for reuse; any semantic drift fails before pass 2 starts.

Before changing the family-neutral 2,048-row eligibility floor or 4,096-row
capture target, freeze a one-axis Astrea experiment. A minimum sweep holds the
capture target fixed; a capture sweep requires the already-selected minimum and
holds it fixed. The calibration and held-out corpora must have different content
hashes. Build the held-out HFKREF once before planning so every variant compares
against the identical teacher signal without reloading the reference model:

```bash
source scripts/lib/kld_daemon.sh
kld_build_ref \
  ~/.hipfire/models/qwen3.5-35b-a3b--oq8.hfq \
  benchmarks/quality-baselines/slice/wikitext2-1024s-2048ctx.txt \
  ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/heldout.oq8.kldref \
  32 q8 2048
```

The daemon owns the shared GPU resource lease for this command. Do not wrap it
in a second external GPU lock. Planning itself does not load a model or run the
GPU:

```bash
python3 scripts/astrea.py expert-sweep-plan \
  --model /srv/huggingface/models--Qwen--Qwen3.5-35B-A3B \
  --artifact-stem Qwen3.5-35B-A3B \
  --calibration-dataset benchmarks/calib/calib-1m.txt \
  --evaluation-dataset benchmarks/quality-baselines/slice/wikitext2-1024s-2048ctx.txt \
  --reference-model ~/.hipfire/models/qwen3.5-35b-a3b--oq8.hfq \
  --reference-kldref ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/heldout.oq8.kldref \
  --output-dir ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum \
  --evaluation-command-template \
    'target/release/hipfire-eval {candidate} --kldref {reference_kldref} --battery quality --corpus {evaluation_dataset} --ctx 2048 --quality-max-chunks 32 --out {evaluation_output}' \
  --evaluation-owns-resource-lease \
  --layer-prefetch-bytes 0 \
  --axis minimum \
  --minimum-rows 512 --minimum-rows 1024 \
  --minimum-rows 2048 --minimum-rows 4096 \
  --fixed-capture-target 4096 \
  --out ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-plan.json

python3 scripts/astrea.py expert-sweep-verify \
  --plan ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-plan.json
```

The plan fingerprints the native calibration engine, registered adapters,
grouped-MoE substrate, quantizer, workflow scripts, datasets, commands, source
safetensors manifest, reference HFQ control region and embedded quantization
identity, the complete shared KLDREF file, and expert policy. The reference HFQ
remains required as provenance for the teacher anchor, but variant evaluation
commands load only their candidate and reuse the bound KLDREF. The verifier
rejects a missing or byte-changed KLDREF before execution. Every variant uses
`oq4.25++` with AWQ+LDLQ by default and emits canonical native two-pass
commands. Non-daemon evaluation commands are wrapped in the shared GPU lock.
The daemon-backed quality battery
owns that lease itself and emits both mean KLD and PPL, hence the explicit
`--evaluation-owns-resource-lease`. The verifier checks the plan fingerprint,
current corpus hashes, source/reference identities, engine fingerprint,
one-axis invariants, and all command/input/output bindings before any execution.
The plan is a reproducibility contract only; promotion still requires all
listed KLD, PPL, low-traffic-expert, size, capture-time, and reduction-launch
evidence.

After all variants finish, create one measured JSON record per variant. Every
record must contain `id`, finite `mean_kld` and `ppl`,
`artifact_size_bytes`, cumulative `calibration_seconds`,
`reduction_launches`, and the calibration audit's exact
`preserve_high_precision` list. Capture-target records additionally embed a
`statistic_stability_report` produced for their calibration artifact against
the highest-cap artifact:

```bash
target/release/hipfire-coexistence artifact compare-calibration-stability \
  --reference <highest-cap.calib.hfq> \
  --candidate <this-variant.calib.hfq> \
  > <this-variant.stability.json>
```

The comparison reads only routed-expert `.imatrix` tensors. It requires the
same family, source, corpus, sample set, microbatch geometry, eligibility floor,
tile/sampling policy, required fraction, coverage policy, and exact
high-precision fallback set. The reference capture target must be at least the
candidate target, every value must be finite, and both artifacts must contain
the same expert-statistic tensor set. `relative_l2_error` is the symmetric
normalized L2 distance over all expert statistics; the report also records the
worst per-tensor value. Embed the complete report object in the variant record,
not a hand-entered scalar. Then normalize the complete set and analyze it
against the frozen plan:

```bash
python3 scripts/astrea.py expert-sweep-results \
  --plan ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-plan.json \
  --record ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/min512-cap4096.json \
  --record ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/min1024-cap4096.json \
  --record ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/min2048-cap4096.json \
  --record ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/min4096-cap4096.json \
  --out ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-results.json

python3 scripts/astrea.py expert-sweep-analyze \
  --plan ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-plan.json \
  --results ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-results.json \
  --pretty \
  --out ~/.hipfire/experiments/Qwen3.5-35B-A3B-expert-sweep/minimum-analysis.json
```

The result artifact is fingerprinted and must contain exactly the plan's
variant set. For a minimum-floor sweep, analysis requires monotonic
high-precision fallback sets and reports each newly low-bit expert cohort with
its KLD/PPL cost. For a capture-target sweep, the selected floor and fallback
set must remain fixed while statistic stability and capture cost change. The
highest swept value is the comparison reference. A successful analysis reports
`complete_selection_required`: it proves that the comparison table is complete,
but never invents the quality threshold or selects a production default.

Large quantization runs spill completed tensors to the output filesystem to
bound RAM. During final HFQ assembly on Linux, each spill range is hole-punched
only after its payload has been copied and included in the quantization hash.
This keeps peak temporary storage near one output artifact instead of retaining
a full spill plus a full second copy; filesystems without hole-punch support
retain the conservative two-copy behavior.

For the end-to-end Qwen3.5 397B workflow—including DFlash conversion,
calibration/KLDREF, target quantization, TriAttention/CASK sidecar generation,
resumption, and an admission manifest—use `scripts/induct_model.py`. See
[MODEL-INDUCTION.md](MODEL-INDUCTION.md).

`--hessian` retains its historical flag name but reads the unified HFQM
`*.calib.hfq` package. New workflows must not create legacy HFHS
`*.hessian.bin` sidecars.

## Activation-Precision Reuse

Artifact tokens describe stored weights. `W4A4`, `W4A8`, `W4A16`, `W8A8`, and
`W8A16` describe the runtime compute contract:

```text
W<weight bits>A<activation bits>
```

The same artifact can therefore be reused across multiple runtime qualities when
the loader and dispatch path support it.

| Stored artifact | Runtime quality | Reused weights? | Main path |
|---|---|---:|---|
| `oq4`, `oq4+`, `oq4++` | `W4A4` | yes | rotate/FWHT activation, `quantize_act_oq4`, then `gemm_oq4_grouped_wmma` |
| `oq4`, `oq4+`, `oq4++` | `W4A8` | yes | sign-extend OQ4 weights to the MMQ int8 path and use Q8_1/int8 activations via `gemm_oq4_residual_mmq` |
| `oq4`, `oq4+`, `oq4++` | `W4A16` | yes | consume full-precision rotated activations directly in `gemv_oq4_grouped` or `gemm_oq4_grouped_f16_wmma` |
| `oq8`, `oq8+`, `oq8++` | `W8A8` | yes | rotate/FWHT activation, `quantize_act_oq8`, then `gemm_oq8_grouped_wmma` |
| `oq8`, `oq8+`, `oq8++` | `W8A16` | yes | consume full-precision rotated activations directly in `gemv_oq8_grouped` |
| `mq4`, `mq4+` | `W4A8` prefill | yes | MQ4/HFQ4 MMQ path with Q8_1 activations, same packed MQ4 weights |
| `mq4`, `mq4+` | `W4A16` decode/F16 prefill | yes | `gemv_mq4g256` consumes f32 rotated activations; F16 WMMA prefill dequants weights inline |

This is why quality comparisons should state both the artifact token and the
activation path. `oq4+ W4A16` and `oq4+ W4A4` may use the same `.hfq` weight
bytes and sidecars, but they test different activation damage. The W4A4 path is
useful as a completeness and regression tier, while current production-quality
OQ4+ work prefers W4A16 decode and W4A8/MMQ batched prefill.

For OQ4 batched prefill, `HIPFIRE_OQ4_PREFILL_ACT_BITS` can force a path for
experiments:

| Value | Path |
|---|---|
| `4` | W4A4 int4 activation path |
| `8` | W4A8/MMQ int8 activation path |
| `16` | W4A16 F16-WMMA path |
| unset | runtime default, currently MMQ for larger batches and the coverage path for small batches |

For decode, OQ4 and OQ8 avoid activation quantization in the main GEMV path:
they rotate the activation and multiply directly against dequantized signed
weights (`W4A16` or `W8A16`). This reuses the same stored weights while avoiding
the A4/A8 activation error and extra activation-quantization launch.

## Going Below 4 Bits

On-disk bits and resident bits are not the same number, and only one of them
decides decode speed.

| body format | on-disk | resident | batched GEMM? |
|---|---|---|---|
| `oq4.25++` (`OqPlusCompact`) | 4.31 b | **8 b** (widens to `Oq8G256` at load) | yes |
| `oq3++` (`Oq3G256`) | 3.06 b | **8 b** (sign-extends to int8 at load) | yes |
| `qtip3` (`Qtip3G256`) | 3.13 b | 3.13 b (native `gemv_qtip3g256`) | yes (`gemm_qtip3g256`) |

`qtip3` is the only genuinely low-bit-resident body here — and on gfx1151 that did
not pay: decode is bandwidth-bound on a body this small either way (174.5 tok/s for
qtip3 at 3.78 bpw vs 194 for `oq4.25++` at 4.41), so the halved weight bytes buy
nothing back.

Batched prefill for `qtip3` used to be a 9× penalty (233 tok/s vs 2128) because
`Qtip3G256` was missing from every batched-prefill admission list and fell through to
the per-token layer path — one full weight sweep per token. `gemm_qtip3g256` closed
that to 1588 tok/s. Adding a dtype to this path means **five** things, and missing any
one of them is silent: the kernel + `KernelKey` + registry row + family arm + wrapper;
membership in `is_batchable_la`; membership in each chain's `*_is_mq` rotation-admission
list; an arm in all eight per-chain branch chains; and an exemption in the
refuse-don't-fall-through guard. See
`docs/todo/2026-09-02-prefill-lowered-dispatch-table.md` — this is why that selector
should be a table that rejects unknown dtypes rather than a chain that falls through.

### Body-only cost, embed excluded

Comparing whole-artifact bpw across formats is misleading when a tied embed is 29%
of the parameters: the embed choice swamps the format difference. These are
**body-only** figures — 498,113,344 params (752.4M text minus the 254.3M tied
embed) — with every artifact built at `--embed-precision q8`, so the embed is a
constant 270.17 MB across all rows and cancels out of the comparison.

| body format | body MB | **body bpw** | artifact @e8 | evalA KLD | evalB KLD |
|---|---|---|---|---|---|
| bf16 (reference) | 680.2 | 10.924 | 950.3 | 0 | 0 |
| `oq8++` | 517.2 | 8.306 | 787.3 | 0.000715 | 0.000586 |
| `oq4.25++` | 280.0 | **4.496** | 550.2 | 0.044853 | 0.036061 |
| `qtip3` + greedy OBS | 209.4 | **3.363** | 479.6 | 0.213695 | 0.174532 |
| `oq3++` | 206.1 | **3.310** | 476.3 | 0.302466 | 0.245296 |

Two things this framing exposes that whole-model bpw hides:

- **The bf16 body is 10.92 bpw, not 16.** The lossless bf16 codec
  (`Bf16Huff`/`Bf16Lut3`) compresses it ~1.46x, so the honest baseline for "what
  did quantization buy" is 10.9. `oq4.25++` is a 2.4x reduction on the body, not
  the 3.6x that comparing against nominal bf16 would suggest.
- **Every format carries ~0.2–0.25 bpw of overhead** above its nominal block rate
  (oq8 8.06→8.31, oq4.25 4.31→4.50, qtip3 3.13→3.36, oq3 3.06→3.31) — norms, AWQ
  sidecars and HFQ container. Budget for it when targeting a bpw number.

The sub-4 formats are also closer together than their names suggest: `oq3++` is
the *smaller* body (3.310 vs 3.363) while scoring meaningfully worse (0.302 vs
0.214). Per bit, `qtip3` with conditioning is the better 3-bit body — but see the
prefill numbers below before choosing it.

- **There is no `gemm_qtip3`.** `Qtip3G256` does not appear in `tables/gemm_table.rs`,
  so every batched consumer (prefill, KLD scoring) degenerates to a per-token GEMV
  loop — hence the 9x prefill gap and the 117.8 ms TTFT.
- **3-bit residency did not buy decode speed.** `qtip3` decoded *slower* than an
  8-bit-resident body: the trellis decode cost exceeds the DRAM bytes it saves.
  Do not assume "fewer weight bytes ⇒ linear tok/s" for trellis formats.
- Between the two ~3.6 bpw options, `qtip3` wins quality (+27%) and decode (+16%);
  `oq3++` wins prefill and TTFT by ~8x. Neither dominates.

### If you protect tensors, protect CHANNELS — and rank by gamma, not covariance

Three protection strategies were measured on the same qtip3 body, against the line you
get by simply interpolating qtip3 → `oq4.25++` (i.e. "would those bits have been better
spent uniformly?"):

| protection | est. body bpw | uniform line predicts | measured | |
|---|---|---|---|---|
| none (qtip3) | 3.364 | — | 0.2137 | |
| **tensor**-level, covariance-ranked | 3.744 | 0.1570 | 0.2076 | **below** the line |
| **channel**-level (`roughquant4-sim`) | 3.515 | 0.1912 | **0.1651** | **above** by 13.7% |

Granularity is the whole story. An outlier lives in a **channel**; promoting the entire
tensor that contains it pays for 1024 channels to fix one. `roughquant4-sim` ranks
residual channels by activation energy once and keeps the top set exact in the *columns*
of every residual reader **and** the *rows* of every residual writer, so a hot channel is
exact where it is written and where it is read. At `protect_frac=0.03` that was 31/1024
channels for −22.7% KLD.

**Rank with gamma, not with `HIPFIRE_MIXED_BPW_RANK` density.** The density ranking
(`err_oq4 / numel`) is input-covariance only, which implicitly sets the output side to
the identity. On Qwen3.5-0.8B its top entries were all `linear_attn.in_proj_a` — [16,1024]
tensors that are 0.158% of the body, so protecting them is free *and worthless*. The
gamma table for the same model ranks **output projections** first (`out_proj`,
`down_proj`, `o_proj` occupy the entire top 8), matching `calib_gamma`'s own note that
covariance ranking "ranks `o_proj` 79th-113th of 113 while it is the single largest
promotion win". Produce gamma with `gamma_hybrid` (it accepts a safetensors dir or an
`.hfq`, and handles the VL `text_config` wrap) and feed it via `HIPFIRE_MIXED_BPW_GAMMA`.

Caveat: `roughquant4` is a **sim** format — it emits bf16, so it measures the error a
packed implementation would incur but is not itself shippable. Feed a quantized `.hfq`
to `gamma_hybrid` and it fails on `Bf16Lut3` (qt 49); use the safetensors source, which
is what its docs recommend anyway.

**Set `HIPFIRE_QTIP_COND=greedy` if you use `qtip3` at all.** It enables output-aware
OBS conditioning (GPU exact Viterbi + a device-resident residual) and was worth 26%
on its own — KLD 0.3335 to 0.2469 — at no size cost. It is off by default.

Whether sub-4 is worth it is a size question. On a 0.8B model there is little
redundancy to spend and 3-bit weights cost roughly 3x the KLD of a 4-bit body for
0.75 bpw. Larger models tolerate it far better.

## Light QAT: recovering the norms

Norms are the one thing in a quantized artifact that is **not** quantized — they
pass through at source precision. That makes them the cheapest possible
post-quantization correction: tune γ so the quantized block reproduces the bf16
block, and fold the tuned values in at build time. No codes change, no
requantization, no format work.

    # 1. capture the bf16 teacher's residual stream (keep the prompt under one
    #    2048-token prefill chunk — see the caveat below)
    rm -f /tmp/residcap/qwen35.*
    HIPFIRE_FORWARD_LOWERED=0 HIPFIRE_DUMP_HIDDEN=/tmp/residcap/qwen35 \
    HIPFIRE_DUMP_HIDDEN_ALL=1 HIPFIRE_DUMP_HIDDEN_ALLLAYERS=1 HIPFIRE_MAX_GEN=4 \
      ./target/release/examples/infer_qwen35 model--bf16.hfq --guards off "<corpus text>"

    # 2. recover both norms per layer against the ARTIFACT's own weights
    #    (--detach queues it as a service job instead; `hipfire jobs watch <id>`)
    hipfire qat model-e4--qtip3g.hfq model--bf16.hfq /tmp/tuned.json

    # 3. rebuild with the tuned norms folded in
    hipfire-quantize --input model--bf16.hfq --output model-qat.hfq \
      --format qtip3 ... --norm-patch /tmp/tuned.json

Two things make this a tool rather than a probe. The student weights are
**dequantized from the target artifact**, not re-simulated — γ compensates a
specific quantization error, so a simulated error of a different format
recovers the wrong correction. And `input_layernorm` is recovered as well as
`post_attention_layernorm`, by training against the q/k/v (or `in_proj_qkv`)
projections rather than the block output, so the non-differentiable
DeltaNet/attention mixer is never run. A block's input is the previous block's
`pertoken` capture, so no new capture tag is needed; layer 0 is skipped.

### What it is worth

Measured on `Qwen3.5-0.8B-e4--qtip3g` (3.78 bpw) against a control rebuilt by
the same recipe. Three independent captures, all scored on the post-GDN-fix
runtime (`origin/master` 63deba175 — see the retraction below):

| | evalA kld | evalA ppl | evalB kld | evalB ppl | evalB p99 |
|---|---|---|---|---|---|
| control | 0.189130 | 17.9110 | 0.164674 | 15.6014 | 0.290186 |
| capture 1 (2805 tok) | 0.189180 | **17.8043** | 0.164581 | **15.4936** | **0.283919** |
| capture 2 (1596 tok) | 0.189115 | **17.8192** | 0.164621 | **15.4959** | **0.284335** |
| capture 3 (post-fix) | 0.189151 | **17.7954** | 0.164525 | **15.4873** | **0.285312** |

Block-local MSE recovers 11.6% (MLP norms) and 5.5% (attention norms), and it
generalises — re-measured on a capture the recovery never trained on, the
patched artifact beats the control on 15 blocks out of 15, by 1.0% to 10.1%.

End to end that converts to: **mean KLD flat**, perplexity ~0.6% better, evalB's
p99 KLD ~2% better. The two captures agree to three decimals, so the perplexity
gain is a real effect rather than capture noise — it is just small.

Verdict: real, cheap, and **not a lever on its own**. γ has `dim` free
parameters against a `dim × inter` weight error; that is the ceiling of a
per-channel input scale. The earlier Supra-50M probe's "52% recovered" came
mostly from LoRA on q/v, not from norms. What is delivered here is the plumbing
— artifact-accurate student weights, both norms, and a build-time fold — which
a LoRA variant reuses directly.

Recovery is converged, not under-trained: identical block-local MSE at lr
1e-3 / 3e-3 / 1e-2 / 3e-2 over 300 steps, with `|Δγ|max` scaling exactly 100×
with lr.

### The final norm measures best and deploys worst

The final norm is the only one whose error reaches the logits with no mixer in
between, so its loss can be the **KL that is actually scored** rather than a
block-local proxy. It posts the best local numbers of anything here, and both
ways of training it make the artifact worse. `HIPFIRE_RECOVER_HEAD` is off by
default.

| | evalA kld | evalA ppl |
|---|---|---|
| control | 0.189131 | 17.9114 |
| + final norm, teacher's hidden state | 0.194610 | 17.9895 |
| final norm only, model's own hidden state | 0.262497 | 19.4805 |

Fed the **teacher's** clean hidden state, local KL drops 59.4% and the artifact
gets 2.9% worse: the correction is fitted for an input the deployed model never
sees. Fed the **model's own** hidden state — which by the last layer has drifted
to cos 0.9599 of the teacher's — the honest local KL is 5.07e-1, not 3.98e-2, so
that is the error deployment actually has; recovery cuts it 67.9% and the
artifact gets 39% worse, because γ has `dim` parameters and is being asked to
absorb 24 layers of accumulated error. It fits the calibration rows and does not
generalise.

Two failures, same lesson from opposite sides, and the most useful thing this
exercise produced: **a block-local win does not imply a deployed win, and here
the variant that measured best locally was the worst deployed.** Score the
artifact, every time.

### Two traps


**The patch must be folded at BUILD time, not into a finished `.hfq`.** Once
bf16 tensors carry a lossless recoding (`Bf16Huff`, the default), tuned values
compress to a different byte length, so there is no in-place patch. This is why
`--norm-patch` lives in the quantizer.

**The residual capture used to be non-finite past the first prefill chunk —
and the obvious explanation was the wrong one.** Rows 0..2047 were clean; from
~2048 to the end of a 2805-token prefill essentially every row was non-finite on
both tags for full-attention layers. Since the same run generated coherent text,
this was first written up as a dump bug. It was not: it was the **FP16 DeltaNet
recurrence**, which was not chunk-invariant, diverging in the second prefill
chunk (`docs/bugs/2026-09-02-fp16-deltanet-recurrence-is-not-chunk-invariant.md`,
fixed in `origin/master` 63deba175). Re-measured on the identical prompt after
that fix: **0 bad rows out of 2809**, every layer, both tags. Capture length is
no longer constrained. The recovery tool keeps the filter as a cheap guard.

## Implementation Notes

- MQ and OQ 256-group formats require `K % 256 == 0`. Ragged tensors fall back
  to safer formats such as Q8 in the quantizer.
- Embeddings, routers, norms, small metadata tensors, and other precision-
  sensitive tensors may stay Q8/F16/BF16 even when the artifact token names an
  MQ or OQ body format.
- `+` and `++` are quality claims only when the calibration inputs were present
  and the runtime path attaches the matching sidecar. Check loader logs and run
  KLD/PPL/coherence gates before promoting an artifact.
- Older plan docs may mention `OQ+`, `Opus Plus`, `op4`, or `op8`; these are
  historical spellings and are not accepted by the current quantizer.
- `--mixed-bpw` **cannot** serve a sub-4 target. Its floor is Oq4 by construction
  ("only the oq4 -> oq8 step is available"): it promotes toward a higher average
  and never demotes.
- `HIPFIRE_LOWRANK_R` (LQER low-rank residual) writes `<base>.lr_u`/`.lr_v`
  sidecars that are consumed **only by `hipfire-arch-minimax`**. On any other
  architecture it is a silent no-op that still costs the bytes — on Qwen3.5-0.8B,
  `r=32` added 84.2 MB (+0.90 bpw) and scored *identically to six decimals*.
- `HIPFIRE_QTIP_CODEBOOK=3inst` tags its output `Qtip3G256I3` (qt 51). Confirm the
  target architecture's loader has a qt-51 arm before using it; qwen35 does not.
- Quantizing successfully is not evidence a model loads. Formats can be emitted
  that the target architecture's loader rejects — `oq3` artifacts built cleanly and
  then failed with "unsupported quant_type 38" until the qwen35 loader learned that
  code. Always load the artifact once before trusting a build.

## Useful Flags

| Flag | Use |
|---|---|
| `--chat-template-file <path>` | Override the chat template embedded from the source model. |
| `--threads <n>` | Set Rayon worker threads. Defaults to 80% of host cores. |
| `--imatrix <path>` | Load llama.cpp imatrix GGUF data for activation-aware calibration. |
| `--awq` / `--awq-alpha <f>` | Enable the first `+`: activation-aware weight pre-scaling. Requires imatrix data or a Hessian-derived imatrix. |
| `--ldlq` | Enable the second `+`: full-Hessian error-feedback packing. Requires `--hessian`. |
| `--arch-id <id>` | Override the architecture id stamped in the `.hfq` header. |
| `--embed-precision <p>` | `source` (default) / `q8` / `bf16` / `f16` / `hfq4`. See [Embedding Tables](#embedding-tables-usually-the-biggest-win) — usually the largest single lever on a large-vocab model. |
| `--no-coarse-lmhead` | Drop the two-pass coarse lm_head tier (+1.36 bpw at a 248k vocab, but ~4x cheaper decode output projection). |
| `--rotate <M.r1>` | SpinQuant R1 deploy pre-pass (arch 0/1 dense llama, arch 5 qwen3.5). See the validation notes below — the no-op test is `M = F`, not `M = I`. |

`--rotate` applies `FᵀM` and relies on the *codec's* per-256-group FWHT to cancel
the `Fᵀ`. Three things about validating it, each of which cost a wrong conclusion:

- **It cannot be validated with `--format bf16`.** That path is a raw byte copy with
  no FWHT, so the `Fᵀ` is never cancelled and the model is broken by construction.
  Gate it with a format whose codec does the FWHT — `oq8++` is near-lossless
  unrotated, which makes it a sharp control.
- **The no-op rotation is `M = F`, not `M = I`.** Since `R1 = FᵀM`, feeding an
  identity `M` leaves `R1 = Fᵀ`, which is emphatically not a no-op. Feed `M = F` and
  `R1 = FᵀF = I`, which *must* reproduce the unrotated result exactly — that is the
  correctness test. (`F` is orthogonal but **not** an involution: the two sign
  vectors mean `FF ≠ I`. `gen_fwht_signs` is a plain LCG and `signed_fwht` is
  sign-flip → butterfly → `1/sqrt(n)` → sign-flip, so `F` is easy to reconstruct
  exactly outside the codec.)
- **A non-trivial rotation legitimately costs some quality**, because readers come
  out unchanged (`F·R1·w = M·w`) while *writers* are quantized in the rotated output
  frame with nothing to cancel them. An arbitrary Hadamard has no reason to be a
  better basis than the original — finding a `M` that is better is the entire point
  of learning it. Measured on a tiny llama fixture at oq8: `R1 = I` reproduces the
  unrotated KLD to the digit (0.000006), while a Hadamard costs 0.058.

A worked correctness loop lives in the run notes for
`docs/plans/2026-09-02-qwen35-0.8b-sub4bit-induction-RESULT.md`:
`--emit-fixture llama` plus an oq8 rotated/unrotated pair is a ~1 minute cycle.
