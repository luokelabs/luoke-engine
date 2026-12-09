"""量一个编好的 Core ML 包里各函数单次调用的用时（随机的输入，形状照 build.json）；可以几个进程同时调，看神经引擎能不能并行。

    python tools/ane/ane_probe.py --pkg <包目录> [--fn 名字,名字] [--units ane|cpu|gpu] [--reps 50] [--parallel 1] [--out 结果.json]

--parallel N：起 N 个进程各自加载、同时调（先等大家都加载好再一起开始），报每个进程的单次中位和合起来每秒调了几次。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def feeds_for(spec: dict, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for i in spec["inputs"]:
        shape = tuple(i["shape"])
        if i["dtype"] == "int32":
            out[i["name"]] = np.zeros(shape, np.int32)
        elif i["name"] in ("mask",) or i["name"].startswith(("k", "v")) and len(shape) == 4 and i["name"][1:].isdigit():
            out[i["name"]] = np.zeros(shape, np.float16)          # 加性 mask 全 0、K/V 全 0：形状对、数值不影响用时
        else:
            out[i["name"]] = (rng.standard_normal(shape) * 0.1).astype(np.float16)
    return out


def worker(pkg, fn, units, reps, barrier, q):
    try:
        _worker(pkg, fn, units, reps, barrier, q)
    except BaseException as e:          # 加载或调用失败：把原因交回去，别让父进程干等
        q.put({"error": f"{type(e).__name__}: {e}"[:500]})
        try:
            barrier.abort()
        except Exception:
            pass


def _worker(pkg, fn, units, reps, barrier, q):
    from coreml_build import load_function
    man = json.load(open(os.path.join(pkg, "build.json")))
    m, load = load_function(pkg, fn, units)
    feeds = feeds_for(man["functions"][fn])
    m.predict(feeds)
    m.predict(feeds)
    barrier.wait(timeout=3600)
    t_start = time.perf_counter()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        m.predict(feeds)
        ts.append((time.perf_counter() - t0) * 1000)
    q.put({"p50": statistics.median(ts), "min": min(ts), "wall": time.perf_counter() - t_start, "load": load})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--fn", default="")
    ap.add_argument("--units", default="ane", choices=("ane", "cpu", "gpu"))
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.pkg, "build.json")))
    fns = a.fn.split(",") if a.fn else list(man["functions"])
    res = {"pkg": os.path.basename(os.path.normpath(a.pkg)), "units": a.units, "parallel": a.parallel, "int8_block": man.get("int8_block"),
           "compiled_mb": round(man.get("compiled_bytes", 0) / 1e6), "functions": {}}
    ctx = mp.get_context("spawn")
    for fn in fns:
        barrier, q = ctx.Barrier(a.parallel), ctx.Queue()
        ps = [ctx.Process(target=worker, args=(a.pkg, fn, a.units, a.reps, barrier, q)) for _ in range(a.parallel)]
        for p in ps:
            p.start()
        rs = []
        for _ in ps:
            try:
                rs.append(q.get(timeout=3600))      # 第一次加载要为神经引擎编译，可能好几分钟
            except Exception:
                rs.append({"error": "一个小时没有结果（子进程可能崩了）"})
        for p in ps:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
        errs = [r["error"] for r in rs if "error" in r]
        if errs:
            res["functions"][fn] = {"error": errs[0], "exitcodes": [p.exitcode for p in ps]}
            print(fn, "出错：", errs[0], flush=True)
            continue
        wall = max(r["wall"] for r in rs)
        row = {"p50_ms": round(statistics.median(r["p50"] for r in rs), 2), "min_ms": round(min(r["min"] for r in rs), 2),
               "calls_per_sec": round(a.parallel * a.reps / wall, 1), "load_secs": round(max(r["load"] for r in rs), 1),
               "positions": man["functions"][fn].get("seq")}
        res["functions"][fn] = row
        print(fn, json.dumps(row, ensure_ascii=False), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
