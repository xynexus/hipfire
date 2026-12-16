# Importing LoRA adapters

`hipfire lora convert` turns an external LoRA into a hipfire `.lora.hfq`
resolved against one base model. It reads:

- PEFT directories (`adapter_config.json` + `adapter_model.safetensors`),
  including `target_parameters` per-expert LoRA and embedding LoRA
  (`lora_embedding_A/B`). Scaling is `alpha/r` (or `alpha/√r` under rsLoRA),
  with `rank_pattern` / `alpha_pattern` applied per module.
- llama.cpp LoRA GGUF (`general.type = adapter`, `adapter.type = lora`),
  including per-expert `(d_in, r, E)` factors and the transposed
  token-embedding layout. Control vectors are refused: they are residual
  steering, not weight deltas.
- Output-side edit files (`<tensor>.B` / `<tensor>.s`): `W' = W + s·B·Bᵀ·W`,
  so an ablation `W − U·Uᵀ·W` is applied as `y += s·B(Bᵀ·y)`.

```
hipfire lora convert --in <adapter dir | .gguf | .safetensors> \
    --base <model>.hfq --out <name>.lora.hfq [--id <id>]
```

Module names are matched against the base's tensor index. An exact name wins.
Otherwise a unique `layers.N.<rest>` tail is used, and GGUF slot names
(`attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down_exps`, ...) are mapped
by role. The report lists each tensor family and whether it is merged into a
float weight at load or applied at run time.

## Applying one

Set `lora_adapter` in the model's `model_overrides` entry (an absolute path).
The adapter is attached when the model loads. On the stdin/socket protocol,
`lora_load` / `lora_set_scale` / `lora_unload` / `lora_list` attach, scale and
detach it on the resident model.

Run-time sites on qwen4_exp (Qwen4-35B-A3B, Qwen3.8-Flash-Next):

| target | applied |
|---|---|
| `self_attn.o_proj`, `linear_attn.out_proj`, `mlp.shared_expert.down_proj` | after the projection, every path |
| `mlp.experts.N.down_proj` / `gate_up_proj` | per-expert MoE path (the layer leaves the fused table/slot/grouped kernels) |
| `ple.key_proj` / `ple.value_proj` | after the projection |
| `embed_tokens` | merged into the host embedding; reversed on scale change or unload |

An adapter naming any other weight is refused whole, with the unsupported
families listed, and the model loads without it. Not yet supported: q/k/v,
the GDN input projections, the shared expert's gate/up, and the
hyper-connection mixers.

Cost: the non-expert sites add two small kernels per projection. A layer with
routed-expert deltas runs its MoE through the per-expert fallback, which is
slower than the fused route.

## Weight patches: an adapter at full speed

A runtime adapter needs the plain input of every projection it edits, which the
fused kernels never produce, so attaching one costs decode speed (Flash-Next
58 -> 36 tok/s) whatever its rank. A **weight patch** has no run-time cost: the
adapter is merged into the source weights offline, those tensors are requantized
with the recipe that built the base, and the loader reads them in place of the
base's. The model file does not change.

    hipfire-quantize --input <base>.hfq --tensor-source <source>.hfa \
      --patch-only --lora <adapter>.lora.hfq [--lora-scale 1.0] \
      --format <base format> --tensor-format '<glob>=<format>' ... \
      --output <Model>-<adapter>--patch.<quant>.hfq

Then set `weight_patch` to the patch's absolute path in the model's
`model_overrides` entry. A patch names the base it was built for (its
`quantization_hash`) and the load fails if the model is any other file. Keep
patches outside the models directory, so they are not listed as models.

- The merge needs the source weights. Dequantized weights sit exactly on the
  base's grid, so a change under half a step would round back to nothing.
- Every tensor the adapter edits must match a `--tensor-format`; the run stops
  otherwise. Use each tensor's own recipe, including its Hessian and outlier
  settings. To prove the recipe, build once with `--lora-scale 0`: the tensors
  must come out byte-identical to the base's.
- Strength is fixed at build time, and one patch holds one combination. Use
  `lora_adapter` to try an adapter out, and a patch to keep it. Do not set both
  for the same adapter: it would apply twice.
- `weight_patch_fidelity` (example in `hipfire-lora-hfq`) reports how much of
  the requested change survived rounding.
- Routed experts that load through the expert pager are refused for now.
