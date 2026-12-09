#!/usr/bin/env python3
"""Give the tool follow-up turns the draft key of their conversation (#265).

  merge_keys.py <tokens.jsonl> <out.jsonl>

The engine makes the system-prompt checkpoint (and so the draft key) only when the last message is the user's, so the
turns after a tool result are recorded with an empty key. All tool conversations here share one system prompt and one
tool list, so an empty key becomes the key of the first recorded request (a conversation's first turn)."""
import json
import sys

recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
first = next(r["key"] for r in recs if r["key"])
with open(sys.argv[2], "w") as f:
    for r in recs:
        if not r["key"]:
            r["key"] = first
        f.write(json.dumps(r) + "\n")
