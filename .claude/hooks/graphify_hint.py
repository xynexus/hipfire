#!/usr/bin/env python3
"""PreToolUse hook: nudge toward `graphify query` before raw code search/reads.

Fires at most ONCE per session per kind (search / read), and only when the call
really is a code search or a source read inside this repo. The old inline hooks
substring-matched the whole command (`*ag\\ *` hit `flag `, `*rg\\ *` hit
`--arg `, `*grep*` hit `git log --grep`) and any path containing `.h` (so
`.hfq`, `.hip`, `.html`), anywhere on disk — ~930 injections in two months for a
rule AGENTS.md already carries in every session.

    echo '{"tool_name":"Bash","tool_input":{"command":"rg foo"},"session_id":"t"}' \
        | python3 .agents/hooks/graphify_hint.py
"""
import json
import os
import re
import sys
import tempfile

SEARCH = {"grep", "egrep", "fgrep", "rg", "ripgrep", "find", "fd", "ack", "ag"}
SOURCE = {".rs", ".hip", ".py", ".c", ".h", ".cc", ".cpp", ".hpp", ".sh", ".js", ".ts"}
SKIP_DIRS = ("graphify-out", "target", "third_party", ".git")
MSG = {
    "search": "graphify-out/graph.json exists: for codebase questions run "
    '`graphify query "<question>"` before grepping; grep after it has oriented you, '
    "or to modify/debug specific lines. (Shown once per session.)",
    "read": "graphify-out/graph.json exists: orient with `graphify query`/`explain`/`path` "
    "before reading source files cold; read raw files to modify/debug specific lines. "
    "(Shown once per session.)",
}


def is_search(cmd: str) -> bool:
    for seg in re.split(r"\|\||&&|[;|\n(]", cmd):
        words = [w for w in seg.split() if not re.match(r"^\w+=", w)]
        while words and words[0] in ("sudo", "time", "nice", "command", "xargs"):
            words = words[1:]
        if words and os.path.basename(words[0]) in SEARCH:
            return True
    return False


def is_repo_source(path: str, root: str) -> bool:
    if not path:
        return False
    full = os.path.realpath(os.path.join(root, path))
    rel = os.path.relpath(full, os.path.realpath(root))
    if rel.startswith(".."):
        return False
    if rel.split(os.sep)[0] in SKIP_DIRS:
        return False
    return os.path.splitext(full)[1].lower() in SOURCE


def main() -> None:
    try:
        d = json.load(sys.stdin)
    except Exception:
        return
    root = os.environ.get("CLAUDE_PROJECT_DIR") or d.get("cwd") or os.getcwd()
    if not os.path.isfile(os.path.join(root, "graphify-out", "graph.json")):
        return
    tool, t = d.get("tool_name", ""), d.get("tool_input") or {}
    if tool == "Bash":
        kind = "search" if is_search(str(t.get("command", ""))) else None
    elif tool == "Read":
        kind = "read" if is_repo_source(str(t.get("file_path", "")), root) else None
    elif tool == "Glob":
        kind = "read" if is_repo_source(str(t.get("pattern", "")), root) else None
    else:
        kind = None
    if not kind:
        return
    sid = re.sub(r"[^\w-]", "", str(d.get("session_id", "nosession")))[:64]
    mark = os.path.join(tempfile.gettempdir(), f"graphify-hint-{os.getuid()}", f"{sid}.{kind}")
    if os.path.exists(mark):
        return
    os.makedirs(os.path.dirname(mark), exist_ok=True)
    open(mark, "w").close()
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "additionalContext": MSG[kind]}}))


if __name__ == "__main__":
    main()
