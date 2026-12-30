#!/usr/bin/env python3
"""从 audio_parity.py 的各份结果出 speed.csv、load.csv。只用标准库，Python 3.9 起。

    python3 summarize.py <结果目录>

speed.csv：各组引擎答的 ms（中位）和神经引擎那两列的 path，取 rt-ane、swift-ane、rt-gpu、swift-gpu 四份；哪一份没答这一组
（Swift 版不收超过 11.2 秒的声音）那一格空着。
load.csv：带插件起的每一份里声音编码器各档、文字各档加载用的秒数（ping 的 load_secs；加载完时问的那一次。Swift 版的 ping
不说声音的各档，那几格空着）、等到都加载过用了多久、起来到 ready 用了多久。
"""
import csv
import json
import os
import sys

SPEED = [("rt_ane_ms", "rt-ane"), ("swift_ane_ms", "swift-ane"), ("rt_gpu_ms", "rt-gpu"), ("swift_gpu_ms", "swift-gpu")]
LOADS = ["rt-ane", "swift-ane", "rt-ane-again", "swift-ane-again"]
AUDIO = ["audio_f128", "audio_f512", "audio_f1120"]
TEXT = ["embed_s128", "embed_s256", "embed_s512", "embed_s1024", "embed_s2048"]


def main():
    top = sys.argv[1]
    read = lambda name: json.load(open(os.path.join(top, name + ".json")))
    runs = {name: read(name) for _, name in SPEED}
    cell = lambda name, case, key: (runs[name]["cases"].get(case) or {}).get(key, "")
    with open(os.path.join(top, "speed.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["case", "inputs"] + [column for column, _ in SPEED] + ["rt_ane_path", "swift_ane_path"])
        for case, one in runs["rt-ane"]["cases"].items():
            row = [case, one["texts"]] + [cell(name, case, "ms_median") for _, name in SPEED]
            out.writerow(row + ["+".join(one["paths"]), "+".join(cell("swift-ane", case, "paths") or [])])
    with open(os.path.join(top, "load.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["run", "module"] + AUDIO + TEXT + ["load_wait_secs", "audio_load_wait_secs", "ready_secs"])
        for name in LOADS:
            if not os.path.exists(os.path.join(top, name + ".json")):
                continue
            run = read(name)
            audio = (run["ping"].get("ane_audio_functions") or {}).get("load_secs") or {}
            text = (run["ping"].get("ane_functions") or {}).get("load_secs") or {}
            out.writerow([name, run["ready"].get("module")] + [audio.get(b, "") for b in AUDIO] + [text.get(b, "") for b in TEXT]
                         + [run.get("load_wait_secs", ""), run.get("audio_load_wait_secs", ""), run["ready_secs"]])


if __name__ == "__main__":
    main()
