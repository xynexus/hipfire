#!/usr/bin/env python3
"""Replay chain-stopping rules over a fixed-chain draft log.

  gatesim.py <log.jsonl> [B C]

The log is what the daemon writes with HIPFIRE_QWEN4EXP_MTP_LOG=<file> and
HIPFIRE_QWEN4EXP_MTP_TAU=0 (every verify drafts the full chain): one
{"p": [confidence per draft], "acc": accepted drafts} line a verify. A verify
is costed at B + C * rows ms (defaults: Qwen4-35B-A3B on gfx1151, 2026-12-09).
"own" drops the first chained draft under the cutoff, as the server does;
"prod" stops when the product of confidences falls under it.
"""
import json, sys, numpy as np
L=[json.loads(l) for l in open(sys.argv[1])]
K=max(len(v['p']) for v in L); L=[v for v in L if len(v['p'])==K]
B,C=(float(sys.argv[2]),float(sys.argv[3])) if len(sys.argv)>3 else (12.1,4.9)
def sim(f):
    tok=rows=0
    for v in L:
        k=f(v['p']); tok+=1+min(v['acc'],k); rows+=1+k
    n=len(L); return f"{tok/n:.2f} tok {rows/n:.2f} rows {tok/(B*n+C*rows)*1e3:6.1f} tok/s"
def own(t):
    def f(p):
        if p[0]<t: return 1
        k=1
        while k<K and p[k]>=t: k+=1
        return k
    return f
def prod(t):
    def f(p):
        q=p[0]; k=1
        while k<K and q>=t:
            q*=p[k]
            if q<t: break
            k+=1
        return k
    return f
print(len(L),'verifies, chain',K,'mean accepted',round(float(np.mean([v['acc'] for v in L])),2))
for t in (0.9,0.85,0.8,0.7,0.6,0.5): print(f"own>={t:4}: {sim(own(t))}")
for t in (0.7,0.6,0.5,0.45,0.4,0.3): print(f"prod>={t:4}: {sim(prod(t))}")
