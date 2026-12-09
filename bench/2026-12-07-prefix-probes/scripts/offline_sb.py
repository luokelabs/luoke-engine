"""offline_sb.py <model dir> <agent prompts.json> <out.json>: for each SiliconBench agent prompt (file order), the longest
token prefix it shares with any earlier prompt, and where its system message ends. No engine, no GPU."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tok
md, path, outp = sys.argv[1:4]
P = json.load(open(path, encoding="utf-8"))
seen, rows = [], []
for i, p in enumerate(P):
    a = tok.ids(md, p["messages"])
    sys_end = tok.lcp(a, tok.ids(md, [p["messages"][0], {"role": "user", "content": "\u0001"}])) if p["messages"][0]["role"] == "system" else 0
    best = max((tok.lcp(a, b) for b in seen), default=0)
    rows.append({"i": i, "name": p["name"], "tokens": len(a), "system_end": sys_end, "lcp_earlier": best, "turns": len(p["messages"])})
    seen.append(a)
json.dump(rows, open(outp, "w"), indent=0)
T = sum(r["tokens"] for r in rows)
print("prompts", len(rows), "tokens", T)
print("system part: %.1f%%" % (100 * sum(r["system_end"] for r in rows) / T))
print("longest prefix shared with an earlier prompt: %.1f%%" % (100 * sum(r["lcp_earlier"] for r in rows) / T))
print("of that, capped at the system end: %.1f%%" % (100 * sum(min(r["lcp_earlier"], r["system_end"]) for r in rows) / T))
print("prompts whose shared prefix reaches the system end:", sum(r["lcp_earlier"] >= r["system_end"] > 0 for r in rows))
print("prompts whose shared prefix goes past the system end by > 16 tokens:", sum(r["lcp_earlier"] > r["system_end"] + 16 for r in rows))
import collections
print("distinct system_end values:", collections.Counter(r["system_end"] for r in rows).most_common(6))
