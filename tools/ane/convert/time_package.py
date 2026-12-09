#!/usr/bin/env python3
"""量一个转好的包里各函数单独一次调用的用时。只要 coremltools 和 numpy（不要 torch），拿到别的机器上也能量。

    python tools/ane/convert/time_package.py <包目录> [--reps 12] [--warm 2] [--out <结果.json>]

输入用包目录里的 feeds.npz（qwen35_probe 的 verify 存的，键是「函数名/输入名」）。每个函数第一次加载时系统为这台机器的
神经引擎编译，`load_secs` 记的就是这一步；之后 warm 次不计，再量 reps 次，取中位和 p90（毫秒，含把输入拷进 Core ML）。
编不过、或者调用时出错的函数记 `error`（和加载用的 `load_secs`；加载就出错的是到出错为止的秒数），接着量别的。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.pkg, "ane.json"), encoding="utf-8"))
    data = np.load(os.path.join(a.pkg, "feeds.npz"))
    feeds: dict = {}
    for key in data.files:
        fn, name = key.split("/", 1)
        feeds.setdefault(fn, {})[name] = data[key]
    import coremltools as ct
    path = os.path.join(a.pkg, "model.mlmodelc")
    calls = {}
    for name, spec in man["functions"].items():
        t0 = time.time()
        try:
            m = ct.models.CompiledMLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=name)
        except Exception as e:      # noqa: BLE001  这台机器的神经引擎编不过（ANECCompile FAILED）：记下来，接着量别的
            calls[name] = {"load_secs": round(time.time() - t0, 1), "error": str(e).strip()[:300]}
            print(f"{name}：{json.dumps(calls[name], ensure_ascii=False)}", flush=True)
            continue
        load = round(time.time() - t0, 1)
        try:
            x = {i["name"]: np.ascontiguousarray(feeds[name][i["name"]], dtype=np.float16 if i["dtype"] == "fp16" else np.int32)
                 for i in spec["inputs"]}
            for _ in range(a.warm):
                m.predict(x)
            ts = []
            for _ in range(a.reps):
                t = time.perf_counter()
                m.predict(x)
                ts.append((time.perf_counter() - t) * 1000)
        except Exception as e:      # noqa: BLE001  缺输入、调用出错：同样记下来，接着量别的
            calls[name] = {"load_secs": load, "error": f"{type(e).__name__}: {e}".strip()[:300]}
        else:
            ts.sort()
            calls[name] = {"load_secs": load, "ms": round(statistics.median(ts), 2), "p90": round(ts[min(len(ts) - 1, int(0.9 * len(ts)))], 2)}
        print(f"{name}：{json.dumps(calls[name], ensure_ascii=False)}", flush=True)
        del m
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    out = {"package": os.path.basename(os.path.normpath(a.pkg)), "machine": {"chip": chip, "macos": platform.mac_ver()[0]},
           "runtime": man.get("runtime"), "model": man.get("model", {}).get("dir"), "calls": calls, "reps": a.reps}
    if a.out:
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
