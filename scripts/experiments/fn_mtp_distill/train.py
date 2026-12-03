#!/usr/bin/env python3
"""Self-distil the Flash-Next MTP head on dumped trunk rows.

  train.py eval  <dump> [--depth D] [--max-seq N]
  train.py train <dump> --out <dir> [--depth D] [--epochs E] [--lr LR] [--experts]

Teacher at row i = lm_head(trunk mixer read(wide[i])) -- the trunk's own
next-token distribution. Depth d at anchor a predicts the token at a+d+2, whose
teacher row is a+d+1. Metric `agree` = student top-1 == teacher top-1 (what
greedy verify accepts); `conf` = mean student top-1 prob where it agrees.
"""
import argparse, math, os, random, struct, time
import numpy as np
import torch
import torch.nn.functional as F
import head as hd

W = hd.HC * hd.H
CE_W = float(os.environ.get('CE_W', '0'))


def read_dump(path):
    """-> list of (pos0, ids[k+1] int64, wide[k, W] bf16) merged into sequences."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    off, recs = 0, []
    while off < len(raw):
        pos0, k = struct.unpack_from("<QQ", raw, off); off += 16
        ids = np.frombuffer(raw, np.uint32, k + 1, off).astype(np.int64); off += 4 * (k + 1)
        wide = np.frombuffer(raw, np.uint16, k * W, off).reshape(k, W); off += 2 * k * W
        recs.append((pos0, ids, wide))
    seqs, cur = [], None
    for pos0, ids, wide in recs:
        if cur is not None and pos0 == cur[0] + len(cur[2]):
            cur = (cur[0], np.concatenate([cur[1][:-1], ids]), np.concatenate([cur[2], wide]))
        else:
            if cur is not None: seqs.append(cur)
            cur = (pos0, ids, wide)
    if cur is not None: seqs.append(cur)
    return seqs


def to_t(wide_u16, dev):
    return torch.from_numpy(np.ascontiguousarray(wide_u16).astype(np.int16)).to(dev).view(torch.bfloat16)


class Teacher:
    def __init__(self, w):
        self.mixer = hd.HcRes(w, "model.language_model.hyper_connection_mixer.", False)
        for p in self.mixer.parameters(): p.requires_grad_(False)
        self.lm = w["lm_head.weight"]  # bf16 [V, H]

    @torch.no_grad()
    def logits(self, wide):  # wide [n, W] -> [n, V] f32
        c, _ = self.mixer.read(wide.float())
        return (c.to(self.lm.dtype) @ self.lm.t()).float()


def resp_span(ids):
    """[start, end) of the assistant reply: after the first `<|im_start|>assistant\n`,
    before the next `<|im_start|>` (the trailing generation prompt)."""
    ids = list(ids)
    for i in range(len(ids) - 2):
        if ids[i] == 248045 and ids[i + 1] == 74455:
            st = i + 3
            try:
                en = ids.index(248045, st)
            except ValueError:
                en = len(ids)
            return st, en
    return 0, len(ids)


def depth_loss(student_coll, lm, t_logits, keep, chunk=256):
    """KL(teacher || student) summed over vocab, mean over KEPT rows; plus metrics."""
    student_coll, t_logits = student_coll[keep], t_logits[keep]
    n = max(student_coll.shape[0], 1)
    tot, agree, conf = 0.0, 0, 0.0
    loss = 0.0
    for s in range(0, n, chunk):
        c = student_coll[s:s + chunk]
        sl = (c.to(lm.dtype) @ lm.t()).float()
        tl = t_logits[s:s + chunk]
        tlp = F.log_softmax(tl, -1)
        slp = F.log_softmax(sl, -1)
        kl = (tlp.exp() * (tlp - slp)).sum(-1)
        # Greedy verify accepts only the teacher's top-1: add CE on it.
        ce = -slp.gather(-1, tl.argmax(-1, keepdim=True))[:, 0]
        loss = loss + kl.sum() + CE_W * ce.sum()
        with torch.no_grad():
            st = sl.argmax(-1); tt = tl.argmax(-1)
            ok = st == tt
            agree += int(ok.sum())
            conf += float(slp.exp().gather(-1, st[:, None])[:, 0][ok].sum())
    return loss / n, agree, conf


def run(args):
    dev = "cuda"
    torch.manual_seed(0)
    w = hd.load_src(os.path.join(os.path.dirname(os.path.abspath(__file__)), "head_src.safetensors"), dev)
    embed = w["model.language_model.embed_tokens.weight"]
    teacher = Teacher(w)
    head = hd.Head(w, train_experts=args.experts).to(dev)
    if args.init:
        sd = torch.load(args.init)
        with torch.no_grad():
            for k, v in sd.items():
                getattr_path = head.get_parameter(k)
                getattr_path.copy_(v.to(getattr_path.dtype))
    seqs = read_dump(args.dump)
    seqs = [s for s in seqs if len(s[2]) >= args.depth + 3]
    rnd = random.Random(1)
    rnd.shuffle(seqs)
    nval = max(4, len(seqs) // 20)
    val, tr = seqs[:nval], seqs[nval:]
    if args.mode == "eval":
        val = seqs
    print(f"{len(seqs)} sequences, {sum(len(s[2]) for s in seqs)} rows; val {len(val)}", flush=True)

    def step(seq, train):
        pos0, ids, wide = seq
        wide = wide[: args.max_seq]
        ids = ids[: len(wide) + 1]
        wt = to_t(wide, dev)
        it = torch.from_numpy(ids).to(dev)
        tl = teacher.logits(wt)
        with torch.set_grad_enabled(train):
            outs = head.forward_chain(wt, it, embed, args.depth, pos0)
            losses, stats = [], []
            st, en = resp_span(ids)
            for d, o in enumerate(outs):
                # anchors a = 0..n-1 ; teacher row a+d+1 ; predicted token a+d+2
                tgt = torch.arange(o.shape[0], device=dev) + d + 2
                keep = (tgt >= st) & (tgt < en) if args.resp_only else torch.ones_like(tgt, dtype=torch.bool)
                l, ag, cf = depth_loss(o, teacher.lm, tl[d + 1:d + 1 + o.shape[0]], keep)
                losses.append(l); stats.append((ag, cf, int(keep.sum())))
            loss = sum(lw * l for lw, l in zip(args.dw[: len(losses)], losses))
        return loss, stats

    def evaluate():
        head.eval()
        A = np.zeros((args.depth, 3))
        for s in val:
            _, st = step(s, False)
            for d, (ag, cf, n) in enumerate(st): A[d] += (ag, cf, n)
        head.train()
        return " ".join(f"d{d+1}: agree {A[d,0]/A[d,2]:.3f} conf {A[d,1]/max(A[d,0],1):.3f}" for d in range(args.depth))

    print("before:", evaluate(), flush=True)
    if args.mode == "eval":
        return
    params = [p for p in head.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    total = args.epochs * len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(i, total) / total)))
    it = 0
    t0 = time.time()
    for ep in range(args.epochs):
        rnd.shuffle(tr)
        for s in tr:
            loss, _ = step(s, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            it += 1
            if it % 50 == 0:
                print(f"ep {ep} it {it}/{total} loss {float(loss):.4f} {time.time()-t0:.0f}s", flush=True)
        print(f"epoch {ep}:", evaluate(), flush=True)
        os.makedirs(args.out, exist_ok=True)
        torch.save({k: v.detach().to(torch.bfloat16).cpu() for k, v in head.state_dict().items()
                    if k not in ("gu", "dn") or args.experts}, os.path.join(args.out, f"head_ep{ep}.pt"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "train"])
    ap.add_argument("dump")
    ap.add_argument("--out", default="out")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--experts", action="store_true")
    ap.add_argument("--init")
    ap.add_argument("--all-rows", dest="resp_only", action="store_false")
    ap.add_argument("--dw", type=float, nargs="+", default=[1.0, 0.8, 0.6, 0.5, 0.4])
    run(ap.parse_args())
