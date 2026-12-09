#!/usr/bin/env python3
"""Forward passes per arm and scenario, from the engine logs between the marks the run script wrote.

  passes.py <run dir>

A request that went the draft path logs its verify passes ("draft:" / "mtp:" lines); one that did not used one forward
per output token (out=). Prints a table per scenario and writes <run dir>/passes.json."""
import json
import os
import re
import sys

run = sys.argv[1]
END = re.compile(r"chat (\w+) model=\S+ prompt=(\d+) cached=(\d+) dropped=\d+ out=(\d+) .*ttft=([\d.]+)s wall=([\d.]+)s")
DRAFT = re.compile(r"chat (\w+) draft: (\d+) tokens in (\d+) passes, (\d+)/(\d+) drafted tokens accepted")
STOPPED = re.compile(r"chat (\w+) draft: stopped after (\d+) passes, (\d+)/(\d+) drafted")
MTP = re.compile(r"chat (\w+) mtp: (\d+) tokens in (\d+) passes, (\d+)/(\d+) head guesses accepted, reach (\S+)")

marks = [json.loads(l) for l in open(os.path.join(run, "marks.jsonl"))]
logs = {}
result = {}
for m in marks:
    sc = m["scenario"]
    result[sc] = {}
    for arm, (a, b) in m["lines"].items():
        if arm not in logs:
            logs[arm] = open(os.path.join(run, arm + ".log"), encoding="utf-8", errors="replace").read().splitlines()
        lines = logs[arm][a:b]
        reqs = {}
        for ln in lines:
            if (x := END.search(ln)):
                reqs.setdefault(x[1], {}).update(out=int(x[4]), wall=float(x[6]), ttft=float(x[5]))
            elif (x := DRAFT.search(ln)):
                reqs.setdefault(x[1], {}).update(passes=int(x[3]), d_acc=int(x[4]), d_off=int(x[5]))
            elif (x := STOPPED.search(ln)):
                reqs.setdefault(x[1], {}).update(stopped=int(x[2]))
            elif (x := MTP.search(ln)):
                reqs.setdefault(x[1], {}).update(passes=int(x[3]), h_acc=int(x[4]), h_off=int(x[5]), reach=x[6])
        rows = [r for r in reqs.values() if "out" in r]
        out = sum(r["out"] for r in rows)
        # draft path: its verify passes (plus the ones taken one token at a time after it stopped drafting); else one per token
        passes = sum(r["passes"] if "passes" in r and "stopped" not in r else r["out"] for r in rows)
        result[sc][arm] = {"requests": len(rows), "out": out, "passes": passes,
                           "wall_sum": round(sum(r["wall"] for r in rows), 2),
                           "reply_drafts": [sum(r.get("d_acc", 0) for r in rows), sum(r.get("d_off", 0) for r in rows)],
                           "head": [sum(r.get("h_acc", 0) for r in rows), sum(r.get("h_off", 0) for r in rows)],
                           "stopped_drafting": sum("stopped" in r for r in rows)}
with open(os.path.join(run, "passes.json"), "w") as f:
    json.dump(result, f, indent=1)
for sc, arms in result.items():
    print(f"\n## {sc}\n| arm | requests | tokens out | forward passes | passes per token | wall sum s | reply drafts acc/off | head acc/off | stopped drafting |")
    print("|---|---|---|---|---|---|---|---|---|")
    for arm, r in arms.items():
        ppt = r["passes"] / r["out"] if r["out"] else 0
        print(f"| {arm} | {r['requests']} | {r['out']} | {r['passes']} | {ppt:.3f} | {r['wall_sum']} | "
              f"{r['reply_drafts'][0]}/{r['reply_drafts'][1]} | {r['head'][0]}/{r['head'][1]} | {r['stopped_drafting']} |")
