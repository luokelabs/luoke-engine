"""summarize.py <results dir> [agent prompts.json]: the tables of the records from forks*.jsonl, sbagent.jsonl, warm.jsonl."""
import collections, json, os, statistics, sys
R = sys.argv[1]
def rows(name):
    p = os.path.join(R, name)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
print("== forks (#309)")
for r in rows("forks.jsonl") + rows("forks-on.jsonl"):
    print(r["label"], r["workload"], r["turn"], r.get("replaced_at", ""), r["prompt_tokens"], r["cached"], r["reread"], r["ttft_ms"], r["error"] or "")
print("== sbagent (#404)")
off = {r["i"]: r for r in json.load(open(os.path.join(R, "offline-sb-9b.json")))}
T = sum(o["tokens"] for o in off.values())
print("tokens", T, "| shared with an earlier prompt %.1f%%" % (100 * sum(o["lcp_earlier"] for o in off.values()) / T),
      "| whole system part seen before %.1f%%" % (100 * sum(o["system_end"] for o in off.values() if o["lcp_earlier"] >= o["system_end"]) / T),
      "| at 2048 steps %.1f%%" % (100 * sum(o["lcp_earlier"] // 2048 * 2048 for o in off.values()) / T),
      "| at 512 steps %.1f%%" % (100 * sum(o["lcp_earlier"] // 512 * 512 for o in off.values()) / T))
by = collections.defaultdict(list)
for r in rows("sbagent.jsonl"):
    by[r["label"]].append(r)
roles = None
if len(sys.argv) > 2:
    roles = [p["messages"][-1]["role"] for p in json.load(open(sys.argv[2], encoding="utf-8"))]
for k, v in by.items():
    C = sum(r["cached"] for r in v)
    kinds = collections.Counter()
    for r in v:
        o = off[r["i"]]
        kinds["nothing shared" if o["lcp_earlier"] < 64 else "all of it" if r["cached"] >= o["lcp_earlier"] - 8 else "part" if r["cached"] else "none"] += 1
    print(k, len(v), "cached %.1f%%" % (100 * C / T), "requests with a hit", sum(r["cached"] > 0 for r in v), dict(kinds),
          "sum of total_ms %.1f s" % (sum(r["total_ms"] for r in v) / 1000), "errors", sum(bool(r["error"]) for r in v))
    if roles:
        for role in ("user", "tool"):
            w = [r for r in v if roles[r["i"]] == role]
            print("    last message", role, len(w), "cached %.1f%%" % (100 * sum(r["cached"] for r in w) / sum(r["prompt_tokens"] for r in w)),
                  "bound %.1f%%" % (100 * sum(off[r["i"]]["lcp_earlier"] for r in w) / sum(r["prompt_tokens"] for r in w)))
print("== warm (#201)")
g = collections.defaultdict(list)
for r in rows("warm.jsonl"):
    g[(r["label"].rsplit("-r", 1)[0], r["req"])].append(r)
for (arm, req), v in g.items():
    t = [r["ttft_ms"] if r["ttft_ms"] is not None else r["total_ms"] for r in v]
    print(arm, req, "ttft median %.0f (%.0f-%.0f)" % (statistics.median(t), min(t), max(t)), "prompt", v[0]["prompt_tokens"], "cached", [r["cached"] for r in v])
