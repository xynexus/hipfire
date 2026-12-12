#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Engine comparison over the OpenAI chat API: pg<prompt>,<gen> tests.

Times one engine (hipfire, or any OpenAI-compatible server such as halogen)
from the CLIENT side, the same way for every engine, and merges the result
into the comparison file the hipfire chat page shows (`/bench/compare`):

    {"date", "system", "models": {"<key>": [{"test", "prompt_md5",
      "<engine>": {"prefill_tok_s", "decode_tok_s", "ttft_ms", "prompt_tokens",
                   "completion_tokens", "runs"}}]}}

  prefill tok/s = prompt tokens / time to first streamed token
  decode tok/s  = (completion tokens - 1) / (last token - first token)

Each test runs once to warm up, then `--runs` times after `--rest` seconds;
the median run is reported. Every request starts with its own serial, so
prefix caches never hit. Prompts are built deterministically (byte-identical
across engines and runs; their md5 is recorded), then padded or cut to the
engine-reported prompt token count. The GPU should be otherwise idle; run one
engine at a time.

    engine_compare.py --url http://127.0.0.1:11435 --engine hipfire \
        --key Qwen4-35B-A3B --model <served model id> --system "gfx1151"
"""
import argparse, hashlib, json, os, statistics, sys, time, urllib.request

TESTS = ["pg512,1", "pg512,128", "pg2048,512", "pg8192,512", "pgmax,128"]
HOME = os.path.expanduser("~/.hipfire/bench/compare.json")


def words(n):
    """n pseudo-random dictionary-free words, deterministic (LCG, fixed seed)."""
    syl = ["ka", "ro", "mi", "te", "su", "lo", "ve", "na", "di", "po", "ri", "ga"]
    x, out = 12345, []
    for i in range(n):
        w = ""
        for _ in range(1 + (x >> 16) % 3):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            w += syl[(x >> 8) % len(syl)]
        out.append(w if i % 12 else f"[{i // 12}] {w}")
    return " ".join(out)


TAIL = "\n\nContinue the list above with new entries, one per line, and do not stop."


def post(url, body, stream):
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=3600)


SEQ = [0]


def run(url, model, prompt, gen):
    """One streamed request: (ttft s, decode s, prompt tokens, completion tokens).

    Each request leads with its own fixed-width serial so no engine can answer
    from a cached prefix of an earlier request (halogen does: 12 ms at 8K)."""
    SEQ[0] += 1
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"Session {SEQ[0]:04d}.\n" + prompt}],
        "max_tokens": gen,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    t0 = time.perf_counter()
    first = last = None
    usage, chunks = {}, 0
    with post(url, body, True) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            delta = (ev.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                first = first or now
                last = now
                chunks += 1
    ptok = usage.get("prompt_tokens")
    ctok = usage.get("completion_tokens") or chunks
    return (first or time.perf_counter()) - t0, (last or first or t0) - (first or t0), ptok, ctok


def sized_prompt(url, model, target):
    """A prompt the engine counts as ~`target` tokens (two calibration calls)."""
    n = max(8, target * 3 // 4)
    for _ in range(3):
        p = words(n) + TAIL
        got = run(url, model, p, 1)[2]
        if not got or abs(got - target) <= max(4, target // 200):
            return p
        n = max(8, int(n * target / got))
    return words(n) + TAIL


def max_context(url, model, override):
    if override:
        return override
    with urllib.request.urlopen(url + "/v1/models", timeout=60) as r:
        for m in json.load(r).get("data", []):
            if m.get("id") == model:
                for k in ("context_length", "max_model_len", "context", "max_context"):
                    if m.get(k):
                        return int(m[k])
    sys.exit("max context unknown: pass --max-context")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--url", required=True)
    a.add_argument("--engine", required=True, help="column name, e.g. hipfire or halogen")
    a.add_argument("--key", required=True, help="model key on the chat page (hipfire's model id)")
    a.add_argument("--model", required=True, help="the model id this engine serves")
    a.add_argument("--system", default="")
    a.add_argument("--runs", type=int, default=3)
    a.add_argument("--rest", type=float, default=30)
    a.add_argument("--max-context", type=int, default=0)
    a.add_argument("--tests", default=",".join(t.replace(",", ":") for t in TESTS))
    a.add_argument("--out", default=HOME)
    o = a.parse_args()

    try:
        doc = json.load(open(o.out))
    except (OSError, ValueError):
        doc = {"models": {}}
    doc["date"] = time.strftime("%Y-%m-%d")
    doc["system"] = o.system or doc.get("system", "")
    rows = doc["models"].setdefault(o.key, [])

    for spec in o.tests.split(","):
        name = spec.replace(":", ",")
        p, g = name[2:].split(",")
        gen = int(g)
        # The largest prompt that still leaves room for the generated tokens.
        ptoks = max_context(o.url, o.model, o.max_context) - gen - 64 if p == "max" else int(p)
        prompt = sized_prompt(o.url, o.model, ptoks)
        run(o.url, o.model, prompt, gen)  # warm-up
        res = []
        for _ in range(o.runs):
            time.sleep(o.rest)
            res.append(run(o.url, o.model, prompt, gen))
        res.sort(key=lambda r: r[0] + r[1])
        ttft, dec, pt, ct = res[len(res) // 2]
        cell = {
            "prefill_tok_s": round(pt / ttft, 1) if pt and ttft > 0 else None,
            "decode_tok_s": round((ct - 1) / dec, 1) if ct > 1 and dec > 0 else None,
            "ttft_ms": round(ttft * 1e3, 1),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "runs": [[round(r[0] * 1e3, 1), round(r[1] * 1e3, 1), r[3]] for r in res],
        }
        row = next((r for r in rows if r["test"] == name), None)
        if row is None:
            row = {"test": name}
            rows.append(row)
        row["prompt_md5"] = hashlib.md5(prompt.encode()).hexdigest()
        row[o.engine] = cell
        print(name, o.engine, json.dumps(cell), flush=True)
        os.makedirs(os.path.dirname(o.out), exist_ok=True)
        json.dump(doc, open(o.out, "w"), indent=1)
    rows.sort(key=lambda r: TESTS.index(r["test"]) if r["test"] in TESTS else 99)
    json.dump(doc, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()
