# Prose needle-in-a-haystack (Federal Register)

Long-context retrieval over real prose the model has never seen, scored per key
so a needle bound to the wrong key is told apart from a corrupted one.

Why not the word-salad fixtures in `../niah/`: against random words any real
sentence stands out by shape, so the model can find the needle without reading
the context. Here the haystack is coherent regulatory prose and each needle is a
sentence in the same register.

## Corpus

`fetch_fedreg.py OUT_DIR` downloads the Rule and Proposed Rule documents
published 2026-12-10..27 (186 documents, ~16 MB of GPO plain text). Federal
Register documents are US government works, in the public domain. The window
must postdate the model under test; Qwen4-35B-A3B predates 2026-12-09. The corpus
is not committed: store it under `~/.hipfire/datasets/`.

## Build and run

```sh
python3 -I fetch_fedreg.py ~/.hipfire/datasets/fedreg-2026-12-10..27
python3 -I kv_prose.py build ~/.hipfire/datasets/fedreg-2026-12-10..27 OUT 4.38
python3 -I kv_prose.py run OUT MODEL KEYFILE results.json single_32k five_32k ...
python3 -I kv_prose.py selftest
```

`4.38` is characters per token for Qwen4's tokenizer on this text, measured;
it makes the sizes come out at ~32K, 128K, 250K, 500K and 920K tokens. `MD5SUMS`
pins the cases that build produces with it. `run` talks to a running hipfire
server on `localhost:11435` (temperature 0, thinking off, 256 max tokens).

## Cases

- `single_<size>`: one needle at 50% depth ("The confirmation code for
  electronic comment submissions under this docket is mauve-velociraptor-7741.").
- `five_<size>`: five needles at 10/30/50/70/90% ("Comments filed under Comment
  Track N must cite filing code X."). The values share a shape
  (word-word-digits) and no parts, so blending is visible.

Each key's answer is `correct` (case, markdown, and space-vs-hyphen ignored),
`key_error` (another key's exact value), `value_error` (shares parts with some
needle's value but is none of them: a corrupted or blended value; `from` says
whose parts), `invented`, or `missing`.
