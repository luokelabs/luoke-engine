#!/usr/bin/python3 -I
"""analyze.py RUNS_DIR [name ...] : one table per run, a line per step, from marks.jsonl, sys.jsonl, probe.jsonl, gpu.jsonl.
Also writes RUNS_DIR/summary.json."""
from __future__ import annotations

import json
import os
import statistics
import sys

PAGE = 16384
GB = 1 << 30


def rows(path):
    out = []
    if os.path.exists(path):
        for line in open(path):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def phases(marks):
    out, open_, seen = [], {}, {}
    for m in marks:
        if m["event"] == "start":
            open_[m["phase"]] = m
        elif m["event"] == "end" and m["phase"] in open_:
            s = open_.pop(m["phase"])
            seen[m["phase"]] = seen.get(m["phase"], 0) + 1
            name = m["phase"] if seen[m["phase"]] == 1 else f'{m["phase"]}#{seen[m["phase"]]}'
            out.append({"name": name, "t0": s["t"], "t1": m["t"], "info": {k: v for k, v in m.items() if k not in ("t", "phase", "event")}})
    return out


def within(rs, t0, t1, pad=0.0):
    return [r for r in rs if t0 - pad <= r["t"] <= t1 + pad]


def summarize(run_dir):
    marks = rows(os.path.join(run_dir, "marks.jsonl"))
    sysr = rows(os.path.join(run_dir, "sys.jsonl"))
    probe = [r for r in rows(os.path.join(run_dir, "probe.jsonl")) if "hot_max" in r]
    gpu = rows(os.path.join(run_dir, "gpu.jsonl"))
    out = []
    for p in phases(marks):
        s = within(sysr, p["t0"], p["t1"], 1.0)
        pr = within(probe, p["t0"], p["t1"] + 1.0)
        g = within(gpu, p["t0"], p["t1"] + 1.0)
        row = {"step": p["name"], "seconds": round(p["t1"] - p["t0"], 1), **p["info"]}
        if s:
            vm = [x["vm"] for x in s]

            def gb(key, f):
                v = [x[key] for x in vm if x.get(key) is not None]
                return round(f(v) * PAGE / GB, 2) if v else None

            def delta(key):
                v = [x[key] for x in vm if x.get(key) is not None]
                return (v[-1] - v[0]) if len(v) > 1 else 0
            row.update({
                "pressure_max": max(int(x["pressure"] or 0) for x in s),
                "free_gb_min": round(min((x["Pages free"] + x["Pages speculative"]) for x in vm) * PAGE / GB, 2),
                "wired_gb_max": gb("Pages wired down", max),
                "compressor_gb_max": gb("Pages occupied by compressor", max),
                "swap_mb_max": max(x["swap_mb"] or 0 for x in s),
                "swapout_gb": round(delta("Swapouts") * PAGE / GB, 2),
                "swapin_gb": round(delta("Swapins") * PAGE / GB, 2),
                "compress_gb": round(delta("Compressions") * PAGE / GB, 2),
                "decompress_gb": round(delta("Decompressions") * PAGE / GB, 2),
                "pageout_gb": round(delta("Pageouts") * PAGE / GB, 2),
                "gpu_util_mean": round(statistics.mean(x["gpu"] or 0 for x in s)),
            })
            fp = [sum(q["fp"] for q in x["procs"].values()) for x in s if x["procs"]]
            if fp:
                row["engine_fp_gb_max"] = round(max(fp) / GB, 2)
                first = next(x for x in s if x["procs"])
                last = [x for x in s if x["procs"]][-1]
                common = set(first["procs"]) & set(last["procs"])
                dt = last["t"] - first["t"]
                if dt > 0 and common:
                    row["engine_cpu_cores"] = round(sum(last["procs"][k]["cpu"] - first["procs"][k]["cpu"] for k in common) / dt, 2)
        if pr:
            row.update({"touch_hot_max_ms": max(x["hot_max"] for x in pr),
                        "touch_hot_mean_ms": round(statistics.mean(x["hot_mean"] for x in pr), 2),
                        "touch_cold_max_ms": max(x["cold_max"] for x in pr),
                        "timer_late_max_ms": max(x["late_max"] for x in pr)})
        if g:
            n = sum(x["n"] for x in g)
            row.update({"gpu_med_ms": round(statistics.median(x["med"] for x in g), 2), "gpu_max_ms": max(x["max"] for x in g),
                        "gpu_n": n, "gpu_over8": sum(x["over8"] for x in g), "gpu_over16": sum(x["over16"] for x in g),
                        "gpu_done_per_s": round(n / max(p["t1"] - p["t0"], 1.0), 1)})
        out.append(row)
    return out


COLS = [("step", "步骤"), ("seconds", "秒"), ("pressure_max", "压力级"), ("free_gb_min", "空闲最低 GB"),
        ("engine_fp_gb_max", "引擎实占 GB"), ("compressor_gb_max", "压缩区 GB"), ("swap_mb_max", "swap MB"),
        ("compress_gb", "压入 GB"), ("swapout_gb", "换出 GB"), ("swapin_gb", "换入 GB"), ("gpu_util_mean", "GPU %"),
        ("engine_cpu_cores", "引擎 CPU 核"), ("touch_hot_max_ms", "常用页最慢 ms"), ("touch_cold_max_ms", "冷页最慢 ms"),
        ("timer_late_max_ms", "定时器最晚 ms"), ("gpu_med_ms", "GPU 小活中位 ms"), ("gpu_max_ms", "GPU 小活最慢 ms"),
        ("gpu_over16", ">16.7ms 次"), ("gpu_n", "GPU 小活次数")]


def main():
    root = sys.argv[1]
    names = sys.argv[2:] or sorted(os.listdir(root))
    allr = {}
    for n in names:
        d = os.path.join(root, n)
        if not os.path.isdir(d):
            continue
        s = summarize(d)
        allr[n] = {"steps": s, "results": rows(os.path.join(d, "results.jsonl"))}
        print(f"\n### {n}\n")
        print("| " + " | ".join(c[1] for c in COLS) + " |")
        print("|" + "---|" * len(COLS))
        for r in s:
            print("| " + " | ".join("" if r.get(c[0]) is None else str(r.get(c[0])) for c in COLS) + " |")
        for r in allr[n]["results"]:
            print("-", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "rows" and v is not None}))
        fails = [m for m in rows(os.path.join(d, "marks.jsonl")) if m["event"] in ("failed", "interrupted")]
        for f in fails:
            print("- FAILED:", json.dumps(f))
    json.dump(allr, open(os.path.join(root, "summary.json"), "w"), indent=1)


main()
