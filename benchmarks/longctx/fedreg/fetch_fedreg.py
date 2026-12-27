#!/usr/bin/env python3
"""Fetch the Federal Register corpus behind the prose long-context fixtures.

Usage: python3 -I fetch_fedreg.py OUT_DIR [START END]   (default 2026-12-10 2026-12-27)

Federal Register documents are US government works (public domain). This takes
the first API page (per_page=1000, oldest first) of documents published in the
window, writes it as list.json, then downloads the GPO plain text of every Rule
and Proposed Rule on that page. For the default window that is 186 documents,
~16 MB; build with `kv_prose.py build`. Downloads resume: existing files are kept.

The window must postdate the model under test, so the text can't be in its
training data. Qwen4-35B-A3B predates 2026-12-09.
"""
import json, pathlib, sys, time, urllib.parse, urllib.request

UA = {"User-Agent": "hipfire-longctx-bench/0.1"}


def get(url):
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def main(out, start="2026-12-10", end="2026-12-27"):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q = [("conditions[publication_date][gte]", start), ("conditions[publication_date][lte]", end),
         ("per_page", "1000"), ("order", "oldest")]
    q += [("fields[]", f) for f in ("document_number", "publication_date", "type", "title", "raw_text_url")]
    lst = out / "list.json"
    if not lst.exists():
        lst.write_bytes(get("https://www.federalregister.gov/api/v1/documents.json?" + urllib.parse.urlencode(q)))
    docs = [d for d in json.loads(lst.read_text())["results"] if d["type"] in ("Rule", "Proposed Rule")]
    for d in docs:
        p = out / (d["document_number"] + ".txt")
        if not p.exists():
            p.write_bytes(get(d["raw_text_url"]))
            time.sleep(0.3)
    print(len(docs), "documents in", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
