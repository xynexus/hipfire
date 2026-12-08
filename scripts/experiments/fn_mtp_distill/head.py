"""Torch port of the Flash-Next (qwen4_exp) MTP head, for self-distillation.

Mirrors crates/hipfire-arch-qwen4exp/src/{mtp,hc,attn,moe}.rs:
  fuse:   hn = grouped_rmsnorm(wide, pre_fc_norm_hidden, group=hidden)   (per stream)
          en = rmsnorm(emb, pre_fc_norm_embedding)
          wide' = fc_hidden(hn_s) + fc_embedding(en)   for every stream s
  layer:  attn HC read -> QSA attention -> HC write; mlp HC read -> MoE -> HC write
  out:    mixer HC read -> collapsed [hidden]  (the trunk's lm_head follows)
Norm weights are (1 + w). QSA is dense for contexts <= indexer budget (2048).
"""
import math
import torch
import torch.nn.functional as F
from safetensors import safe_open

import os

# Flash-Next's dimensions; MTP_DIMS overrides them in this order, e.g. Qwen4-35B-A3B:
#   MTP_DIMS=2048,4,256,16,2,256,64,256,8,512,512
H, HC, LR, NH, NKV, HD, RD, NE, TOPK, MI, SMI = (
    int(v) for v in os.environ.get("MTP_DIMS", "2560,4,320,24,2,256,64,512,10,640,640").split(","))
EPS, THETA = 1e-6, 1e7


def load_src(path, dev):
    w = {}
    with safe_open(path, "pt") as f:
        for k in f.keys():
            w[k] = f.get_tensor(k).to(dev)
    return w


def gnorm(x, w, group=H):
    """grouped rmsnorm over the last dim in groups of `group`, weight (1+w)."""
    s = x.shape
    xf = x.float().reshape(*s[:-1], s[-1] // group, group)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (xf.reshape(s) * (1.0 + w.float()))


def rope_tables(pos, dev):
    inv = 1.0 / (THETA ** (torch.arange(0, RD, 2, device=dev, dtype=torch.float32) / RD))
    f = pos.float()[:, None] * inv[None]
    e = torch.cat([f, f], -1)
    return e.cos(), e.sin()


def rope(x, cos, sin):
    # x [..., T, heads, HD]; rotate the first RD dims, half-split rotate_half.
    r = x[..., :RD]
    x1, x2 = r[..., : RD // 2], r[..., RD // 2:]
    rot = torch.cat([-x2, x1], -1)
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([r * c + rot * s, x[..., RD:]], -1)


class HcRes(torch.nn.Module):
    def __init__(self, w, pre, inject):
        super().__init__()
        P = torch.nn.Parameter
        self.norm = P(w[pre + "hc_norm.weight"].float())
        self.down = P(w[pre + "input_mix_weight_down.weight"].float())
        self.up = P(w[pre + "input_mix_weight_up.weight"].float())
        self.inject = P(w[pre + "block_inject_weight.weight"].float()) if inject else None

    def read(self, streams):
        normed = gnorm(streams, self.norm)
        t = F.silu((normed @ self.down.t()) / HC)
        mix = torch.sigmoid(t @ self.up.t())
        sh = streams.shape[:-1]
        mixed = (mix * normed).reshape(*sh, HC, H).mean(-2)
        inj = None
        if self.inject is not None:
            inj = 2.0 * torch.sigmoid((normed @ self.inject.t()) / HC)
        return mixed, inj

    @staticmethod
    def write(streams, block_out, inj):
        sh = streams.shape[:-1]
        return (streams.reshape(*sh, HC, H) + inj[..., :, None] * block_out[..., None, :]).reshape(*sh, HC * H)


class Head(torch.nn.Module):
    def __init__(self, w, train_experts=False):
        super().__init__()
        P = torch.nn.Parameter
        g = lambda k: w["mtp." + k]
        self.pre_h = P(g("pre_fc_norm_hidden.weight").float())
        self.pre_e = P(g("pre_fc_norm_embedding.weight").float())
        self.fc_h = P(g("fc_hidden.weight").float())
        self.fc_e = P(g("fc_embedding.weight").float())
        L = "layers.0."
        self.attn_hc = HcRes(w, "mtp." + L + "attn_hyper_connection.", True)
        self.mlp_hc = HcRes(w, "mtp." + L + "mlp_hyper_connection.", True)
        self.mixer = HcRes(w, "mtp.hyper_connection_mixer.", False)
        a = L + "self_attn."
        self.q = P(g(a + "q_proj.weight").float())
        self.k = P(g(a + "k_proj.weight").float())
        self.v = P(g(a + "v_proj.weight").float())
        self.o = P(g(a + "o_proj.weight").float())
        self.qn = P(g(a + "q_norm.weight").float())
        self.kn = P(g(a + "k_norm.weight").float())
        m = L + "mlp."
        self.router = P(g(m + "gate.weight").float())
        self.sg = P(g(m + "shared_expert.gate_proj.weight").float())
        self.su = P(g(m + "shared_expert.up_proj.weight").float())
        self.sd = P(g(m + "shared_expert.down_proj.weight").float())
        self.sgate = P(g(m + "shared_expert_gate.weight").float())
        # Routed experts stay bf16; trained only when asked (2.5B params).
        self.gu = P(g(m + "experts.gate_up_proj"), requires_grad=train_experts)  # [NE, 2MI, H]
        self.dn = P(g(m + "experts.down_proj"), requires_grad=train_experts)     # [NE, H, MI]

    def fuse(self, wide, emb):
        hn = gnorm(wide, self.pre_h)
        en = gnorm(emb, self.pre_e)
        sh = wide.shape[:-1]
        ph = hn.reshape(*sh, HC, H) @ self.fc_h.t()
        pe = en @ self.fc_e.t()
        return (ph + pe[..., None, :]).reshape(*sh, HC * H)

    def qkv(self, x, pos):
        T = x.shape[0]
        qg = (x @ self.q.t()).reshape(T, NH, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:]
        k = (x @ self.k.t()).reshape(T, NKV, HD)
        v = (x @ self.v.t()).reshape(T, NKV, HD)
        q = gnorm(q, self.qn, HD)
        k = gnorm(k, self.kn, HD)
        cos, sin = rope_tables(pos, x.device)
        return rope(q, cos, sin), rope(k, cos, sin), v, gate

    def moe(self, x):
        T = x.shape[0]
        probs = torch.softmax(x @ self.router.t(), -1)
        w, idx = probs.topk(TOPK, -1)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        flat = idx.reshape(-1)
        order = flat.argsort()
        tok = order // TOPK
        cnt = torch.bincount(flat, minlength=NE).tolist()
        xs = x[tok]
        ws = w.reshape(-1)[order]
        s = 0
        ys = []
        for e, c in enumerate(cnt):
            if c == 0:
                continue
            xe = xs[s:s + c].to(self.gu.dtype)
            gu = xe @ self.gu[e].t()
            h = F.silu(gu[:, :MI].float()) * gu[:, MI:].float()
            ys.append((h.to(self.dn.dtype) @ self.dn[e].t()).float() * ws[s:s + c, None])
            s += c
        out = out.index_add(0, tok, torch.cat(ys))
        sh = (F.silu(x @ self.sg.t()) * (x @ self.su.t())) @ self.sd.t()
        return out + sh * torch.sigmoid(x @ self.sgate.t())

    def forward_chain(self, wide, ids, embed, depth, pos0=0):
        """wide [T, HC*H] trunk rows; ids [T+depth] tokens at positions pos0..;
        returns per depth d: collapsed [T-d?, H] for anchors 0..T-1 (masked where
        the chain would run past the data). Depth d at anchor a: head position
        a+d, input stream = depth d-1 output stream at a, embedding ids[a+d+1]."""
        T = wide.shape[0]
        dev = wide.device
        outs = []
        Ks, Vs = [], []
        streams = wide.float()
        for d in range(depth):
            n = T - d - 1  # anchors whose embedding ids[a+d+1] exist
            x = self.fuse(streams[:n], embed[ids[d + 1:d + 1 + n]].float())
            mixed, inj = self.attn_hc.read(x)
            pos = torch.arange(n, device=dev) + pos0 + d
            q, k, v, gate = self.qkv(mixed, pos)
            # keys: depth-0 rows (all anchors, causal) + this chain's own entries.
            if d == 0:
                K0, V0 = k, v
            Ks.append(k); Vs.append(v)
            g = NH // NKV
            qh = q.reshape(n, NKV, g, HD)
            s0 = torch.einsum("akgd,bkd->kgab", qh, K0[:n]) / math.sqrt(HD)
            if d == 0:
                mask = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
            else:
                mask = torch.ones(n, n, dtype=torch.bool, device=dev).tril()  # keys 0..a
            s0 = s0.masked_fill(~mask, float("-inf"))
            extra = [torch.einsum("akgd,akd->kga", qh, Ks[j][:n])[..., None] / math.sqrt(HD) for j in range(1, d + 1)]
            sc = torch.cat([s0] + extra, -1) if extra else s0
            p = torch.softmax(sc.float(), -1)
            ctx = torch.einsum("kgab,bkd->akgd", p[..., :n], V0[:n])
            for j in range(1, d + 1):
                ctx = ctx + p[..., n + j - 1].permute(2, 0, 1)[..., None] * Vs[j][:n][:, :, None, :]
            ctx = ctx.reshape(n, NH, HD) * torch.sigmoid(gate)
            ao = ctx.reshape(n, NH * HD) @ self.o.t()
            x = HcRes.write(x, ao, inj)
            mixed, inj = self.mlp_hc.read(x)
            x = HcRes.write(x, self.moe(mixed), inj)
            coll, _ = self.mixer.read(x)
            outs.append(coll)
            # CHAIN_STALE=1: later depths re-read the trunk's rows instead of the
            # head's own output stream (the A/B that settles the chain's input).
            if not os.environ.get("CHAIN_STALE"):
                streams = x
        return outs
