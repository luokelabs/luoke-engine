#!/usr/bin/env python3
"""从 ane_parity.py 的各份结果出 speed.csv、load.csv。只用标准库，Python 3.9 起。

    python3 summarize.py <结果目录>

speed.csv：各组引擎答的 ms（中位）和神经引擎那一列的 path，取 rt2-ane、swift-ane、rt-gpu、swift-gpu 四份。
load.csv：带插件起的每一份里各档加载用的秒数（ping 的 load_secs；加载完时问的那一次）、等到各档都加载过用了多久、
起来到 ready 用了多久。
"""
import csv
import json
import os
import sys

SPEED = [("rt_ane_ms", "rt2-ane"), ("swift_ane_ms", "swift-ane"), ("rt_gpu_ms", "rt-gpu"), ("swift_gpu_ms", "swift-gpu")]
LOADS = ["rt-ane", "swift-ane", "rt-ane-warm", "rt2-ane", "rt2-ane-again"]
BUCKETS = ["embed_s128", "embed_s256", "embed_s512", "embed_s1024", "embed_s2048"]


def main():
    top = sys.argv[1]
    read = lambda name: json.load(open(os.path.join(top, name + ".json")))
    runs = {name: read(name) for _, name in SPEED}
    with open(os.path.join(top, "speed.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["case", "texts"] + [column for column, _ in SPEED] + ["rt_ane_path", "swift_ane_path"])
        for case, one in runs["rt2-ane"]["cases"].items():
            row = [case, one["texts"]] + [runs[name]["cases"][case]["ms_median"] for _, name in SPEED]
            out.writerow(row + ["+".join(one["paths"]), "+".join(runs["swift-ane"]["cases"][case]["paths"])])
    with open(os.path.join(top, "load.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["run", "module"] + BUCKETS + ["loaded", "load_wait_secs", "ready_secs"])
        for name in LOADS:
            if not os.path.exists(os.path.join(top, name + ".json")):
                continue
            run = read(name)
            functions = run["ping"].get("ane_functions") or {}
            secs = functions.get("load_secs") or {}
            out.writerow([name, run["ready"].get("module")] + [secs.get(b, "") for b in BUCKETS]
                         + [functions.get("loaded", ""), run.get("load_wait_secs", ""), run["ready_secs"]])


if __name__ == "__main__":
    main()
