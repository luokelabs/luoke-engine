#!/usr/bin/env python3
"""把 serve_bench.py 的各次运行汇成表，并导出一份不带本机路径的原始结果。

    summarize.py <结果目录> <根目录> [<导出到的目录>]

每次运行一行：读提示词（每档三条里的后两条）、出字（三条的范围）、并发两遍的合计和各条的首字、加载、峰值内存、
交换区、内存压力最高到几级、60 题答对几题和错的题。导出的是 requests.jsonl、summary.json、meta.json、答题的结果，
里面的根目录换成 <root>，密钥不导出；engine.log 只留不带路径的几种行。
"""
import collections
import glob
import json
import os
import re
import sys

res, root = sys.argv[1], sys.argv[2].rstrip("/")
out = sys.argv[3] if len(sys.argv) > 3 else None
home = os.path.expanduser("~")


def clean(text):
    return text.replace(root, "<root>").replace(home, "<home>")


def rng(v, nd=0):
    return "-" if not v else f"{min(v):.{nd}f}–{max(v):.{nd}f}"


rows = []
for d in sorted(glob.glob(res + "/*/r*_*")):
    eng = d.split("/")[-2]
    rnd, phases = os.path.basename(d).split("_", 1)
    if not os.path.exists(d + "/summary.json"):
        rows.append(f"| {eng} {rnd} {phases} | 没有 summary.json |")
        continue
    s = json.load(open(d + "/summary.json"))
    reqs = [json.loads(line) for line in open(d + "/requests.jsonl")] if os.path.exists(d + "/requests.jsonl") else []
    pre, dec, conc, errs = collections.defaultdict(list), [], [], 0
    for o in reqs:
        errs += bool(o.get("error")) + sum(bool(e) for e in (o.get("errors") or []))
        k = o["kind"]
        if k == "prefill" and o.get("run", 0) > 0:
            pre[o["target"]].append(o["prefill_tps"])
        elif k == "decode":
            dec.append(o["decode_tps"])
        elif k == "conc":
            conc.append(o)
    q = s.get("quality", {}).get("tail", "")
    score = [line for line in q.splitlines() if line.startswith(eng + ": ") and "/60" in line]
    wrong = [line for line in q.splitlines() if line.startswith("wrong:")]
    pk, ld = s.get("peak", {}), s.get("load", {})
    cagg = " / ".join(f"{o.get('agg_tps', o.get('agg', 0)):.1f}" for o in conc) or "-"
    cttft = [t for o in conc for t in (o.get("ttft_s") or [])]
    rows.append("| " + " | ".join([
        f"{eng} {rnd}", rng(pre[1024]), rng(pre[4096]), rng(pre[16384]), rng(dec, 1), cagg, rng(cttft, 2),
        str((ld.get("load_call") or {}).get("seconds", "-")), str(ld.get("first_token_s", "-")),
        str(pk.get("lifetime_max_gb", "-")), str(pk.get("max_swap_mb", "-")), str(pk.get("max_pressure_level", "-")),
        str(s.get("disk_read_total_gb", "-")), score[0].split(" · ")[0].split(": ")[1] if score else "-",
        wrong[0][7:] if wrong else "-", str(errs)]) + " |")
    if out:
        o2 = os.path.join(out, eng, os.path.basename(d))
        os.makedirs(o2, exist_ok=True)
        for name in ("requests.jsonl", "summary.json", "meta.json"):
            if os.path.exists(d + "/" + name):
                text = clean(open(d + "/" + name).read())
                text = re.sub(r'"api_key": "[^"]*"', '"api_key": "<removed>"', text)
                open(os.path.join(o2, name), "w").write(text)
        for f in glob.glob(d + "/quality/*/*.json"):
            open(os.path.join(o2, "quality-" + os.path.basename(f)), "w").write(clean(open(f).read()))
        if os.path.exists(d + "/engine.log"):
            keep = [line for line in open(d + "/engine.log", errors="replace")
                    if line.startswith(("load ", "prefix ", "memory", "unload")) and root not in line and home not in line]
            open(os.path.join(o2, "engine-lines.log"), "w").write("".join(keep))

print("| 运行 | 读 1 千 | 读 4 千 | 读 1.6 万 | 出字 | 并发两遍 | 并发首字（秒） | 加载调用（秒） | 到第一个字（秒） | 峰值 GB | 交换区最高 MB | 压力 | 读盘 GB | 答对 | 错的题 | 出错的请求 |")
print("|" + "---|" * 16)
print("\n".join(rows))
