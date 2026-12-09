#!/usr/bin/env python3
"""两个包（比如重转的和发出去的那一版）对一对：函数名、输入输出的名字和形状、编好的文件，再在同样的输入上逐个函数比输出。

    python tools/ane/convert/compare.py --adapter <名字> --model <模型目录> <包 A> <包 B> \
        [--only <函数,…>] [--units CPU_AND_NE|CPU_ONLY] [--torch] [--no-hash] [--opt 键=值 …]

包 A、B 是插件目录或 adapt.py 的输出目录（有 ane.json 和 model.mlmodelc 就行）。输入由适配器的 sample_feeds 给
（合成的文字，和 verify 一样），两个包吃同一份。--torch 时另跑改写后的 torch 模块（fp32，CPU），给出两个包各自离它多远。
结果是 JSON，打到标准输出。
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from adapt import CoreMLPackage, compare_outputs, run_torch, sha256  # noqa: E402

META = ("op", "batch", "seq", "ext", "segments", "kv", "chunk", "q_block")
STATE = re.compile(r"^[sckv]\d+(_out|_new)?$")          # 打分模型的状态输入输出：只算进最低余弦，不逐个列


def signature(f: dict) -> dict:
    return {"inputs": [[i["name"], list(i["shape"]), i["dtype"]] for i in f["inputs"]], "outputs": list(f["outputs"]),
            **{k: f[k] for k in META if k in f}}


def files(pkg: str) -> dict:
    comp = os.path.join(pkg, "model.mlmodelc")
    out = {}
    for d, _, xs in os.walk(comp):
        for x in xs:
            p = os.path.join(d, x)
            out[os.path.relpath(p, comp)] = p
    return out


def missing_names(names: list, where: dict) -> list:
    """--only 里对不上的名字。where：{哪里: 那里有的函数名}。返回一行行说明；都对得上是空的"""
    out = []
    for place, have in where.items():
        gone = [n for n in names if n not in have]
        if gone:
            out.append(f"{place}没有 {'、'.join(gone)}；有的是：{'、'.join(sorted(have)) or '（一个都没有）'}")
    return out


def stop(lines: list) -> None:
    sys.exit("--only 里有对不上的函数名：\n  " + "\n  ".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--only", default="", help="只比这几个函数的输出（逗号分隔）；不给就比两个包都有的全部函数")
    ap.add_argument("--units", default="CPU_AND_NE", choices=("CPU_AND_NE", "CPU_ONLY", "ALL"))
    ap.add_argument("--torch", action="store_true", help="另跑改写后的 torch 模块（fp32）当参照")
    ap.add_argument("--no-hash", action="store_true", help="不算编好的文件的 SHA-256（只比大小）")
    ap.add_argument("--opt", action="append", default=[], help="传给适配器的 键=值（档位要和包一致）")
    a = ap.parse_args()
    adapter = importlib.import_module(f"adapters.{a.adapter}")
    pa, pb = CoreMLPackage(a.a, a.units), CoreMLPackage(a.b, a.units)
    fa, fb = pa.functions, pb.functions
    both = [n for n in fa if n in fb]
    res = {"functions": {"a": len(fa), "b": len(fb), "only_a": sorted(set(fa) - set(fb)), "only_b": sorted(set(fb) - set(fa)),
                         "same_signature": sorted(n for n in both if signature(fa[n]) == signature(fb[n])),
                         "different_signature": sorted(n for n in both if signature(fa[n]) != signature(fb[n]))}}
    ra, rb = pa.manifest.get("runtime", {}), pb.manifest.get("runtime", {})
    res["runtime_differs"] = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
    xa, xb = files(a.a), files(a.b)
    res["compiled_files"] = {}
    for rel in sorted(set(xa) | set(xb)):
        e = {"bytes": [os.path.getsize(xa[rel]) if rel in xa else None, os.path.getsize(xb[rel]) if rel in xb else None]}
        if not a.no_hash and rel in xa and rel in xb:
            e["same_sha256"] = sha256(xa[rel]) == sha256(xb[rel])
        res["compiled_files"][rel] = e
    names = [n for n in a.only.split(",") if n] if a.only else both
    if a.only and not names:
        sys.exit(f"--only 里没有函数名：{a.only!r}（写成 --only 函数,函数；不给 --only 就比两个包都有的全部函数）")
    # 先核名字（加载模型、算输入之前）：不在哪个包里说清楚，不让它到后面变成 KeyError
    if lines := missing_names(names, {f"包 A（{a.a}）": fa, f"包 B（{a.b}）": fb}):
        stop(lines)
    opts = dict(kv.split("=", 1) for kv in a.opt)
    opts["only"] = ",".join(names)
    feeds = adapter.sample_feeds(a.model, opts)
    fns = {f.name: f for f in adapter.functions(a.model, opts)} if a.torch else {}
    where = {f"适配器 {a.adapter} 的 sample_feeds（档位用 --opt 给，要和包一致）": feeds}
    if a.torch:
        where[f"适配器 {a.adapter} 的 functions（档位用 --opt 给，要和包一致）"] = fns
    if lines := missing_names(names, where):
        stop(lines)
    out = {}
    for n in names:
        ga, gb = pa.run(n, feeds[n]), pb.run(n, feeds[n])
        detail = [k for k in gb if not STATE.match(k)]
        e = {"a_vs_b": compare_outputs(ga, gb, detail)}
        if a.torch:
            ref = run_torch(fns[n], feeds[n])
            e["a_vs_torch"] = compare_outputs(ga, ref, detail)
            e["b_vs_torch"] = compare_outputs(gb, ref, detail)
        out[n] = e
        print(time.strftime("%H:%M:%S ") + f"{n}：A 对 B 最低余弦 {e['a_vs_b']['cos_min']}（{e['a_vs_b']['cos_min_output']}），"
              f"最大差 {e['a_vs_b']['max_abs_max']}", file=sys.stderr, flush=True)      # 进度打到标准错误，标准输出只有 JSON
    res["outputs"] = out
    res["units"] = a.units
    res["load_secs"] = {"a": pa.load_secs, "b": pb.load_secs}
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
