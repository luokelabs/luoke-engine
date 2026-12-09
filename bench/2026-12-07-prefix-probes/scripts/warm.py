#!/usr/bin/env python3
"""warm.py <port> <key> <mail-samples.jsonl> <label> <warm: none|probe|probe-schema>: first and second triage request after
a fresh start, with or without one warm-up request first (#201). The warm-up is the same system prompt with a placeholder
user message and max_tokens 1 (probe), or the same plus the request's response_format (probe-schema)."""
import json, sys
from common import ask

port, key, samples, label, warm = sys.argv[1:6]
P = [json.loads(line) for line in open(samples, encoding="utf-8")]


def body(p, **over):
    b = {k: p[k] for k in ("messages", "max_tokens", "response_format") if k in p}
    b.update(over)
    return b


if warm != "none":
    p = P[0]
    b = {"messages": [p["messages"][0], {"role": "user", "content": "__PROBE_A__"}], "max_tokens": 1}
    if warm == "probe-schema" and "response_format" in p:
        b["response_format"] = p["response_format"]
    r = ask(port, key, b)
    r.update({"label": label, "warm": warm, "req": "warmup"})
    print(json.dumps(r, ensure_ascii=False), flush=True)
for n, i in (("first", 3), ("second", 7)):
    r = ask(port, key, body(P[i]))
    r.update({"label": label, "warm": warm, "req": n})
    print(json.dumps(r, ensure_ascii=False), flush=True)
