#!/usr/bin/env python3
"""ladder.sh 用：看同时占着内存的那一格触没触线。  check.py <hog.jsonl> <solo.jsonl> <标签>  ->  ok | trip … | retry …"""
import json
import os
import sys

hog, solo, label = sys.argv[1:4]
rec = None
if os.path.exists(hog):
    for line in open(hog):
        r = json.loads(line)
        if r["label"] == label:
            rec = r
if rec is None:
    print("retry: not run")
    sys.exit(0)
why = rec.get("emergency") or ""
if "another user" in why or rec.get("error", "").startswith("RuntimeError: hog"):
    print("retry:", why or rec.get("error"))
    sys.exit(0)


def decode(r):
    return [q["decode_tps"] for q in r["requests"] if q["kind"] == "decode" and q.get("decode_tps")]


skip = os.path.join(os.path.dirname(solo), "excluded.txt")
skip = {line.split()[0] for line in open(skip) if line.strip()} if os.path.exists(skip) else set()
base = [x for line in open(solo) for r in [json.loads(line)]
        if r["experts_gb"] == rec["experts_gb"] and not r.get("emergency") and not r.get("error") and r["label"] not in skip
        and len(decode(r)) == 3 for x in decode(r)]
base = sum(base) / len(base) if base else None
got = decode(rec)
got = sum(got) / len(got) if got else None
trips = []
grew = rec["swap_mb_max"] - rec["swap_mb_start"]
if grew > 1000:
    trips.append(f"swap +{grew:.0f} MB")
if rec["level_max"] >= 4:
    trips.append("pressure level 4")
if why:
    trips.append(why)
if rec.get("error"):
    trips.append(rec["error"][:80])
if got is None:
    trips.append("no decode")
elif base and got < 0.8 * base:
    trips.append(f"decode {got:.1f} against {base:.1f} alone")
tail = f"decode {got and round(got, 1)} against {base and round(base, 1)}, swap +{grew:.0f} MB, level {rec['level_max']}"
print(("trip: " + "; ".join(trips) + " | " + tail) if trips else "ok: " + tail)
