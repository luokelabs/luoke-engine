#!/usr/bin/python3 -I
"""table.py RUNS_DIR name ... : one row a run for the README, from RUNS_DIR/summary.json (analyze.py writes it) and
each run's marks.jsonl and results.jsonl."""
from __future__ import annotations

import json
import os
import sys


def main():
    root, names = sys.argv[1], sys.argv[2:]
    summary = json.load(open(os.path.join(root, "summary.json")))
    print("| 这一轮 | 压力档最高 | swap 多了 GB | 引擎实占最高 GB | 加载 秒 | 第一条首字 秒 | 别的程序常用页最慢 ms（起引擎前 → 之后） "
          "| 出字 tok/s | 读提示词 tok/s（1.2k / 4.5k / 1.7 万） | 4 条同时 tok/s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        steps = summary[name]["steps"]
        by = {s["step"]: s for s in steps}
        after = [s for s in steps if s["step"] not in ("ballast", "baseline", "starting")]
        marks = [json.loads(line) for line in open(os.path.join(root, name, "marks.jsonl"))]
        peak = next(m["fp_max"] for m in marks if m.get("event") == "rusage") / 1e9
        reqs = [json.loads(line) for line in open(os.path.join(root, name, "results.jsonl"))]
        kind = lambda k: [r for r in reqs if r["kind"] == k]  # noqa: E731
        swap0 = by["baseline"]["swap_mb_max"]
        swap = (max(s["swap_mb_max"] for s in after) - swap0) / 1024
        decode = "–".join(f"{r['decode_tps']:.1f}" for r in kind("decode"))
        prefill = " / ".join(f"{kind(k)[0]['prefill_tps']:.0f}" if kind(k) else "" for k in ("prefill_1k", "prefill_4k", "prefill_16k"))
        conc = f"{kind('conc4')[0]['agg_tps']:.1f}" if kind("conc4") else ""
        print(f"| {name} | {max(s['pressure_max'] for s in after)} | {max(swap, 0):.2f} | {peak:.2f} "
              f"| {by['load']['seconds']:.1f} | {kind('first')[0]['ttft']:.1f} "
              f"| {by['baseline']['touch_hot_max_ms']:.2f} → {max(s['touch_hot_max_ms'] for s in after):.1f} "
              f"| {decode} | {prefill} | {conc} |")


main()
