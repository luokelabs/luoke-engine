#!/usr/bin/env python3
"""sbagent.py <port> <key> <agent_benchmark_prompts.json> <label>: the 100 prompts of SiliconBench's agent split, one after
another in file order, max_tokens 1: prompt tokens and how many came from the prefix cache (#404)."""
import json, sys
from common import ask

port, key, path, label = sys.argv[1:5]
for i, p in enumerate(json.load(open(path, encoding="utf-8"))):
    r = ask(port, key, {"messages": p["messages"], "max_tokens": 1})
    r.update({"label": label, "i": i, "name": p["name"]})
    print(json.dumps(r, ensure_ascii=False), flush=True)
