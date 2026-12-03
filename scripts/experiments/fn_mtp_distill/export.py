#!/usr/bin/env python3
"""Trained head state_dict (head.py names) -> HF-named BF16 safetensors dir.

  export.py <head_epN.pt> <out_dir> <config.json>

Tensors the run did not train (indexer, and the routed experts unless saved)
are copied from head_src.safetensors.
"""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

L = "mtp.layers.0."
HC = {"norm": "hc_norm.weight", "down": "input_mix_weight_down.weight",
      "up": "input_mix_weight_up.weight", "inject": "block_inject_weight.weight"}
MAP = {"pre_h": "mtp.pre_fc_norm_hidden.weight", "pre_e": "mtp.pre_fc_norm_embedding.weight",
       "fc_h": "mtp.fc_hidden.weight", "fc_e": "mtp.fc_embedding.weight",
       "q": L + "self_attn.q_proj.weight", "k": L + "self_attn.k_proj.weight",
       "v": L + "self_attn.v_proj.weight", "o": L + "self_attn.o_proj.weight",
       "qn": L + "self_attn.q_norm.weight", "kn": L + "self_attn.k_norm.weight",
       "router": L + "mlp.gate.weight", "sg": L + "mlp.shared_expert.gate_proj.weight",
       "su": L + "mlp.shared_expert.up_proj.weight", "sd": L + "mlp.shared_expert.down_proj.weight",
       "sgate": L + "mlp.shared_expert_gate.weight",
       "gu": L + "mlp.experts.gate_up_proj", "dn": L + "mlp.experts.down_proj"}
for mod, pre in [("attn_hc", L + "attn_hyper_connection."), ("mlp_hc", L + "mlp_hyper_connection."),
                 ("mixer", "mtp.hyper_connection_mixer.")]:
    for k, v in HC.items():
        MAP[f"{mod}.{k}"] = pre + v

sd = torch.load(sys.argv[1])
out, cfg = sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "head_src.safetensors")
t = {}
with safe_open(src, "pt") as f:
    for k in f.keys():
        if k.startswith("mtp."):
            t[k] = f.get_tensor(k)
n = 0
for k, v in sd.items():
    hf = MAP[k]
    assert t[hf].shape == v.shape, (k, t[hf].shape, v.shape)
    t[hf] = v.to(torch.bfloat16).contiguous(); n += 1
save_file(t, os.path.join(out, "model.safetensors"))
shutil.copy(cfg, os.path.join(out, "config.json"))
print(f"{n} trained tensors replaced, {len(t)} written to {out}")
