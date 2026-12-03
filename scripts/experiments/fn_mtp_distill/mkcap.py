#!/usr/bin/env python3
"""gen.jsonl -> daemon request stream that prefills each conversation once.

  MODEL=<path to Flash-Next .hfq> mkcap.py <gen.jsonl> <out.jsonl> [first] [last]
"""
import json, os, sys
src, out = sys.argv[1], sys.argv[2]
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
hi = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
L = [json.loads(l) for l in open(src)]
with open(out, "w") as f:
    f.write(json.dumps({"type": "load", "model": os.environ["MODEL"],
                        "params": {"max_seq": 4096, "kv_cache": "kvarn8", "mtp_mode": "on", "mtp_k": 7,
                                   "expert_warmup": False}}) + "\n")
    for x in L[lo:hi]:
        a = x["content"]
        if x["think"] and x["reasoning"]:
            a = "<think>\n" + x["reasoning"].strip("\n") + "\n</think>\n\n" + a
        f.write(json.dumps({"type": "generate", "id": f"c{x['i']}", "temperature": 0.0, "max_tokens": 1, "prompt": "",
                            "messages": [{"role": "user", "content": x["prompt"]},
                                         {"role": "assistant", "content": a}]}) + "\n")
print(min(hi, len(L)) - lo, "requests")
