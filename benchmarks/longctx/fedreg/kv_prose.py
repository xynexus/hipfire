"""Prose needle-in-a-haystack over Federal Register text, scored per key.

Corpus: fetch_fedreg.py. Results and method: benchmarks/results/ (see README.md).

Usage:
  python3 -I kv_prose.py build FEDREG_DIR OUT_DIR CHARS_PER_TOKEN
  python3 -I kv_prose.py run OUT_DIR MODEL KEYFILE RESULTS_JSON [case ...]
  python3 -I kv_prose.py selftest

Haystack: Rule and Proposed Rule documents (public domain, published after the
model's release), cleaned to plain paragraphs, in document-number order. Needles
are sentences in the same register, inserted at paragraph boundaries.

Each key's answer is classified as:
  correct      the expected value (case, markdown, and space-vs-hyphen ignored)
  key_error    another key's exact value: retrieved, but bound to the wrong key
  value_error  shares parts with some needle's value but is none of them
               (corrupted digits, blended words); `from` records whose parts
  invented     a value sharing no part with any needle
  missing      no answer for the key
"""
import html, json, pathlib, re, sys, time, urllib.error, urllib.request

SINGLE = ("electronic comment submissions",
          "The confirmation code for electronic comment submissions under this docket is mauve-velociraptor-7741.",
          "mauve-velociraptor-7741")
FIVE_VALUES = ["amber-lynx-3108", "cobalt-ibis-7942", "verdant-oryx-5519", "crimson-stork-2063", "onyx-marlin-8857"]
FIVE = [(f"Track {i + 1}", f"Comments filed under Comment Track {i + 1} must cite filing code {v}.", v)
        for i, v in enumerate(FIVE_VALUES)]
FIVE_DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
FIVE_QUESTION = ("According to the documents above, what filing code must comments filed under "
                 "each comment track cite? Answer with exactly five lines, one per track, in the form "
                 "`Track N: code`, for Track 1 through Track 5.")
SIZES = {"32k": 32_000, "128k": 128_000, "250k": 250_000, "500k": 500_000, "920k": 920_000}


def clean(raw: str) -> list:
    text = html.unescape(re.sub(r"<[^>]+>", "", raw))
    paras = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in block.splitlines()]
        lines = [l for l in lines if l and not re.fullmatch(r"\[\[Page \d+\]\]|-{5,}|\[.*\]", l)]
        if not lines:
            continue
        p = " ".join(lines)
        words = p.split()
        # Prose only: drop headings, tables, signature blocks and number runs.
        if len(words) < 12 or sum(w.isalpha() for w in words) < 0.6 * len(words) or "...." in p or re.search(r"\S {3,}\S", block):
            continue
        p = re.sub(r"\s+", " ", p)
        # A page break splits a paragraph mid-sentence: rejoin it.
        if paras and not re.search(r"[.?!:;)\"']$", paras[-1]):
            paras[-1] += " " + p
        else:
            paras.append(p)
    return paras


def corpus(fedreg: pathlib.Path) -> list:
    docs = json.load(open(fedreg / "list.json"))["results"]
    paras = []
    for d in sorted((x for x in docs if x["type"] in ("Rule", "Proposed Rule")), key=lambda x: x["document_number"]):
        p = fedreg / (d["document_number"] + ".txt")
        if p.exists():
            paras += clean(p.read_text(errors="replace"))
    return paras


def assemble(paras: list, chars: int, needles: list) -> str:
    out, n = [], 0
    for p in paras:
        if n >= chars:
            break
        out.append(p)
        n += len(p) + 2
    if n < chars:
        raise SystemExit(f"corpus too small: {n} < {chars} chars")
    text = "\n\n".join(out)
    # Insert from the deepest needle up so earlier positions stay valid, each
    # after the first sentence end at or past its depth.
    for depth, sentence in sorted(needles, reverse=True):
        m = re.compile(r"[.?!][)\"']?(?= [A-Z])").search(text, int(depth * len(text)))
        at = m.end() if m else len(text)
        text = text[:at] + " " + sentence + text[at:]
    return text


def build(fedreg, outdir, cpt):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    paras = corpus(pathlib.Path(fedreg))
    print(f"{len(paras)} paragraphs, {sum(map(len, paras))} chars")
    for name, toks in SIZES.items():
        chars = int(toks * float(cpt))
        single = {"keys": [SINGLE[0]], "values": [SINGLE[2]],
                  "text": assemble(paras, chars, [(0.5, SINGLE[1])]),
                  "question": "According to the documents above, what is the confirmation code for "
                              "electronic comment submissions? Answer with the code only."}
        five = {"keys": [k for k, _, _ in FIVE], "values": [v for _, _, v in FIVE],
                "text": assemble(paras, chars, list(zip(FIVE_DEPTHS, [s for _, s, _ in FIVE]))),
                "question": FIVE_QUESTION}
        for kind, case in (("single", single), ("five", five)):
            (outdir / f"{kind}_{name}.json").write_text(json.dumps(case))
        print(f"{name}: {len(single['text'])} chars")


def variants(fedreg, outdir, cpt, n, size="128k"):
    """`n` five-needle cases at `size`, each starting at a different point in the
    corpus and with the codes rotated across tracks: more samples per mode, and a
    track/code shift can't pass by matching the canonical order."""
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    paras = corpus(pathlib.Path(fedreg))
    chars = int(SIZES[size] * float(cpt))
    for v in range(int(n)):
        start = v * len(paras) // int(n)
        vals = FIVE_VALUES[v % 5:] + FIVE_VALUES[:v % 5]
        sents = [f"Comments filed under Comment Track {i + 1} must cite filing code {x}." for i, x in enumerate(vals)]
        case = {"keys": [f"Track {i + 1}" for i in range(5)], "values": vals,
                "text": assemble(paras[start:] + paras[:start], chars, list(zip(FIVE_DEPTHS, sents))),
                "question": FIVE_QUESTION}
        (outdir / f"five_{size}_v{v}.json").write_text(json.dumps(case))


def norm(s: str) -> str:
    s = s.lower().strip().strip("`*\"'.,;:()[] ")
    return re.sub(r"[\s_]+", "-", s)


CODE = re.compile(r"[a-z]+[- _]+[a-z]+[- _]+\d{3,5}")


def parts(v: str) -> set:
    return set(norm(v).split("-"))


def classify(key_idx: int, got, values: list):
    if got is None:
        return {"class": "missing"}
    g = norm(got)
    if g == values[key_idx]:
        return {"class": "correct"}
    if g in values:
        return {"class": "key_error", "gave": g, "belongs_to": values.index(g)}
    shared = {j: sorted(parts(g) & parts(v)) for j, v in enumerate(values) if parts(g) & parts(v)}
    if shared:
        return {"class": "value_error", "gave": g, "from": shared}
    return {"class": "invented", "gave": g}


def score(case: dict, answer: str) -> list:
    keys, values = case["keys"], case["values"]
    text = re.sub(r"[*`]", "", answer.lower())
    if len(keys) == 1:
        m = CODE.search(text)
        return [classify(0, m.group(0) if m else None, values)]
    got = {}
    for line in text.splitlines():
        m = re.search(r"track\s*(\d)", line)
        if m:
            rest = line[m.end():]
            c = CODE.search(rest)
            idx = int(m.group(1)) - 1
            if c and 0 <= idx < len(keys) and idx not in got:
                got[idx] = c.group(0)
    return [classify(i, got.get(i), values) for i in range(len(keys))]


def ask(model, key, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 256, "reasoning_effort": "off"}
    req = urllib.request.Request("http://localhost:11435/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    for attempt in range(40):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=7200) as r:
                return json.load(r), time.time() - t0
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 39:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")
            time.sleep(max(15, int(e.headers.get("Retry-After") or 0)))


def gtt_mib():
    try:
        return json.load(open("/run/heatguard/state.json"))["memory"]["gtt_used_mib"]
    except Exception:
        return None


def run(outdir, model, keyfile, results, *cases):
    key = pathlib.Path(keyfile).read_text().strip()
    out = json.loads(pathlib.Path(results).read_text()) if pathlib.Path(results).exists() else []
    for name in cases:
        case = json.loads((pathlib.Path(outdir) / f"{name}.json").read_text())
        row = {"case": name, "gtt_before_mib": gtt_mib()}
        try:
            resp, secs = ask(model, key, case["text"] + "\n\n" + case["question"])
            answer = resp["choices"][0]["message"].get("content") or ""
            row.update(prompt_tokens=resp.get("usage", {}).get("prompt_tokens"), seconds=round(secs, 1),
                       answer=answer, scores=score(case, answer))
        except Exception as e:
            row.update(error=str(e))
        row["gtt_after_mib"] = gtt_mib()
        out.append(row)
        pathlib.Path(results).write_text(json.dumps(out, indent=1))
        cls = [s["class"] for s in row.get("scores", [])]
        print(f"{name:10} tok={row.get('prompt_tokens')} {row.get('seconds')}s gtt={row['gtt_before_mib']}->{row['gtt_after_mib']} "
              f"{cls} {row.get('error') or repr(row.get('answer', '')[:160])}", flush=True)


def selftest():
    five = {"keys": [k for k, _, _ in FIVE], "values": FIVE_VALUES}
    ans = ("**Track 1:** amber lynx 3108\nTrack 2: verdant-oryx-5519\nTrack 3: verdant-oryx-5591\n"
           "Track 4: crimson-ibis-2063")
    got = [s["class"] for s in score(five, ans)]
    assert got == ["correct", "key_error", "value_error", "value_error", "missing"], got
    s = score(five, ans)
    assert s[1]["belongs_to"] == 2 and s[3]["from"] == {1: ["ibis"], 3: ["2063", "crimson"]}, s
    assert score(five, "Track 1: purple-gnu-1111")[0]["class"] == "invented"
    one = {"keys": ["x"], "values": [SINGLE[2]]}
    assert score(one, "The code is **mauve velociraptor 7741**.")[0]["class"] == "correct"
    assert score(one, "mauve-velociraptor-7731")[0]["class"] == "value_error"
    assert score(one, "I could not find it.")[0]["class"] == "missing"
    print("selftest ok")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"build": build, "variants": variants, "run": run, "selftest": selftest}[cmd](*a)
