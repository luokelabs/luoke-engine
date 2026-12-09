#!/usr/bin/env python3
"""burst_summary.py <out dir>: one row per (arm, prompt size) of the burst part. GB are 10^9 bytes.
Per round: wall time from the first request sent to the last one finished, output tokens over that time; then the
median over rounds. Memory is the highest sample between the first start and the last end of that prompt size.
Answers are compared by (round, request) with the arm named burst-0a."""
import glob, json, os, statistics, sys

out = sys.argv[1]; G = 1e9
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
ref = {}
for size in ("short", "long"):
    p = os.path.join(out, f"B-burst-0a-{size}.jsonl")
    if os.path.exists(p):
        ref[size] = {(r["round"], r["i"]): r["answer_sha256"] for r in load(p)}
print("| arm | prompts | prompt tokens | rounds | errors | wall per round (s), median | output tok/s, median | first token (s): median / last | "
      "footprint max | active max | cache max | answers same as 0a |")
print("|---" * 12 + "|")
for p in sorted(glob.glob(os.path.join(out, "B-*.jsonl"))):
    arm, size = os.path.basename(p)[2:-6].rsplit("-", 1)
    rows = load(p); samples = [json.loads(l) for l in open(os.path.join(out, f"S-{arm}.jsonl")) if l.strip()]
    t0 = min(r["start"] for r in rows); t1 = max(r["start"] + r["total"] for r in rows)
    win = [s for s in samples if t0 <= s["t"] <= t1 and "active_bytes" in s]
    walls, tps = [], []
    for rnd in sorted({r["round"] for r in rows}):
        rr = [r for r in rows if r["round"] == rnd]
        w = max(r["start"] + r["total"] for r in rr) - min(r["start"] for r in rr)
        walls.append(w); tps.append(sum((r.get("usage") or {}).get("completion_tokens", 0) for r in rr) / w)
    ttft = sorted(r["ttft"] for r in rows if r["ttft"] is not None)
    same = sum(ref.get(size, {}).get((r["round"], r["i"])) == r["answer_sha256"] for r in rows)
    pt = statistics.median((r.get("usage") or {}).get("prompt_tokens", 0) for r in rows)
    top = lambda k: f"{max(s[k] for s in win if s.get(k) is not None) / G:.2f}" if win else ""
    print(f"| {arm} | {size} | {pt:.0f} | {len(walls)} | {sum(1 for r in rows if r['error'])} | {statistics.median(walls):.1f} | {statistics.median(tps):.1f} | "
          f"{statistics.median(ttft):.2f} / {ttft[-1]:.2f} | {top('footprint')} | {top('active_bytes')} | {top('cache_bytes')} | {same}/{len(rows)} |")
