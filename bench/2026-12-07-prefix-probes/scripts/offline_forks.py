"""offline_forks.py <model dir> <forks-messages.jsonl>: where each request of forks.py parts from the earlier requests of its
workload (longest shared token prefix), and the last 2048-token prefill boundary (counted from the system end) before that."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok
md, path = sys.argv[1:3]
seen = {}
for l in open(path, encoding="utf-8"):
    r = json.loads(l); a = tok.ids(md, r["messages"])
    se = tok.lcp(a, tok.ids(md, [r["messages"][0], {"role": "user", "content": "\u0001"}]))
    prev = seen.setdefault(r["workload"], [])
    best = max((tok.lcp(a, b) for b in prev), default=0)
    step = se + (best - se) // 2048 * 2048 if best > se else min(best, se)
    print(r["workload"], r["turn"], "tokens", len(a), "system end", se, "shared with an earlier request", best, "last 2048 boundary before that", step)
    prev.append(a)
