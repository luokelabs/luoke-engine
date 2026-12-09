#!/usr/bin/env python3
"""summarize.py <out dir> [name prefix]: one row per serve run (S-<name>.jsonl + S-<name>.req). GB are 10^9 bytes.

While reading the prompt (request sent → first token): the highest phys_footprint, active_bytes, cache_bytes, and the
median active_bytes. While writing (first token → last): the highest phys_footprint and cache_bytes, phys_footprint at the
first and the last sample, tokens/s. Then peak_bytes at the end, the process's lifetime maximum phys_footprint (includes
loading) and a digest of the answer."""
import glob, json, os, statistics, sys

out = sys.argv[1]; prefix = sys.argv[2] if len(sys.argv) > 2 else ""
G = 1e9
print("| run | first token (s) | prompt tokens | reading: footprint max | reading: active max | reading: cache max | "
      "reading: active median | out tokens | writing tok/s | writing: footprint first → last | writing: footprint max | "
      "writing: cache max | peak_bytes | footprint lifetime max | answer |")
print("|---" * 15 + "|")
for path in sorted(glob.glob(os.path.join(out, f"S-{prefix}*.jsonl"))):
    name = os.path.basename(path)[2:-6]
    try:
        r = json.loads(open(os.path.join(out, f"S-{name}.req")).read().strip().splitlines()[-1])
    except Exception:
        print(f"| {name} | no request record |"); continue
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [x for x in rows if "active_bytes" in x]
    if not rows or r.get("ttft") is None:
        print(f"| {name} | error: {r.get('error')} |"); continue
    t0, t1, t2 = r["start"], r["start"] + r["ttft"], r["start"] + r["total"]
    reading = [x for x in rows if t0 <= x["t"] <= t1]
    writing = [x for x in rows if t1 < x["t"] <= t2]
    top = lambda v, k: f"{max(x[k] for x in v) / G:.2f}" if v else ""
    u = r.get("usage") or {}
    n = u.get("completion_tokens") or 0
    rate = f"{n / (t2 - t1):.1f}" if t2 > t1 and n else ""
    ends = f"{writing[0]['footprint'] / G:.2f} → {writing[-1]['footprint'] / G:.2f}" if writing else ""
    med = f"{statistics.median(x['active_bytes'] for x in reading) / G:.2f}" if reading else ""
    life = max(x.get("footprint_max") or 0 for x in rows)
    print(f"| {name} | {r['ttft']:.1f} | {u.get('prompt_tokens')} | {top(reading, 'footprint')} | {top(reading, 'active_bytes')} | "
          f"{top(reading, 'cache_bytes')} | {med} | {n} | {rate} | {ends} | {top(writing, 'footprint')} | {top(writing, 'cache_bytes')} | "
          f"{rows[-1]['peak_bytes'] / G:.2f} | {life / G:.2f} | {r['answer_sha256'][:8]} |")
