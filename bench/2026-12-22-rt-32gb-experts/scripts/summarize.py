#!/usr/bin/env python3
"""把 results/*.jsonl 汇成表（Markdown）。  python3 summarize.py <results 目录>"""
import json
import os
import sys

D = sys.argv[1]


def rows(name):
    p = os.path.join(D, name + ".jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def rng(xs, nd=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    lo, hi = min(xs), max(xs)
    return f"{lo:.{nd}f}" if round(lo, nd) == round(hi, nd) else f"{lo:.{nd}f}–{hi:.{nd}f}"


def speeds(rec):
    out = {}
    for L in (1024, 4096, 16384):
        out[f"pre{L}"] = [r.get("prefill_tps") for r in rec["requests"] if r["kind"] == "prefill" and r.get("target") == L and r.get("run", 0) > 0]
    out["dec"] = [r.get("decode_tps") for r in rec["requests"] if r["kind"] == "decode"]
    out["conc"] = [r.get("agg_tps") for r in rec["requests"] if r["kind"] == "conc"]
    out["errors"] = sum(1 for r in rec["requests"] if r.get("error") or any(r.get("errors") or []))
    return out


def table(name, title):
    recs = rows(name)
    # 不进表的：没量完的（紧急停、出错），和量的时候别人的活在跑、速度明显不对的（results/excluded.txt 里一行一个标签）
    skip = set()
    if os.path.exists(os.path.join(D, "excluded.txt")):
        skip = {line.split()[0] for line in open(os.path.join(D, "excluded.txt")) if line.strip()}
    def bad(r):     # 同时占着内存的那一组，交换区涨得多而停的是结果，要进表
        if name == "hog" and r.get("emergency") and "another user" not in r["emergency"] and r.get("load"):
            return r["label"] in skip
        return bool(r.get("emergency") or r.get("error") or r["label"] in skip)
    left = [r["label"] + "（" + (r.get("emergency") or r.get("error") or "见 excluded.txt") + "）" for r in recs if bad(r)]
    recs = [r for r in recs if not bad(r)]
    if left:
        print(f"\n{title}，没进表的：" + "；".join(left))
    if not recs:
        return
    order = []
    for r in recs:
        if r["experts_gb"] not in order:
            order.append(r["experts_gb"])
    order.sort(key=lambda g: 99 if g == "mem" else float(g))
    print(f"\n## {title}\n")
    head = ["experts-gb", "轮", "加载（秒）", "起进程到第一个字（秒）", "读 1 千", "读 4 千", "读 1.6 万", "出字", "4 路并发合计",
            "进程峰值（GiB / GB）", "静止（GiB）", "active / peak_bytes（GiB）", "整机钉住的最高（GiB）", "整机空闲最低（GiB）",
            "交换区（MB，开始→最高）", "压力最高", "pageouts / swapouts 增量", "出错"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for g in order:
        rs = [r for r in recs if r["experts_gb"] == g]
        sp = [speeds(r) for r in rs]
        cat = lambda k: [x for s in sp for x in s[k]]  # noqa: E731
        fp = [r["footprint_max_gib"] for r in rs]
        cells = ["全在内存" if g == "mem" else g, str(len(rs)), rng([r["load"].get("seconds") for r in rs], 2),
                 rng([r["load"].get("first_token_s") for r in rs], 2), rng(cat("pre1024"), 0), rng(cat("pre4096"), 0), rng(cat("pre16384"), 0),
                 rng(cat("dec")), rng(cat("conc")), rng(fp, 2) + " / " + rng([x * 1.073741824 for x in fp if x], 2),
                 rng([(r.get("end") or {}).get("footprint_gib") for r in rs], 2),
                 rng([(r.get("end") or {}).get("active_gib") for r in rs], 2) + " / " + rng([(r.get("end") or {}).get("peak_gib") for r in rs], 2),
                 rng([r["machine_wired_max_gib"] for r in rs], 2), rng([r["machine_free_min_gib"] for r in rs], 2),
                 " ; ".join(f"{r['swap_mb_start']:.0f}→{r['swap_mb_max']:.0f}" for r in rs), "/".join(str(r["level_max"]) for r in rs),
                 " ; ".join(f"{r['delta']['pageouts']} / {r['delta']['swapouts']}" for r in rs),
                 str(sum(s["errors"] for s in sp)) + (" 紧急停" if any(r.get("emergency") for r in rs) else "")]
        print("| " + " | ".join(cells) + " |")
    print("\n各阶段采到的 footprint 最高值（GiB）：\n")
    phases = ["load", "warmup", "prefill1024", "prefill4096", "prefill16384", "decode", "conc", "idle"]
    print("| experts-gb | " + " | ".join(phases) + " |")
    print("|" + "---|" * (len(phases) + 1))
    for g in order:
        rs = [r for r in recs if r["experts_gb"] == g]
        print(f"| {'全在内存' if g == 'mem' else g} | " + " | ".join(rng([r["footprint_high_by_phase_gib"].get(p) for r in rs], 2) for p in phases) + " |")


def each(name):
    """每一格一行：各条请求的速度，和这一格里从盘上读进来的文件页、压缩器占的最高（从每秒的采样里算）。"""
    print("\n| 标签 | 读 4 千（三条） | 读 1.6 万（三条） | 出字（三条） | 4 路并发（两遍） | 读进来的文件页（GiB）：读提示词时 / 出字和并发时 | 压缩器占的最高（GiB） | 交换区涨（MB） | 压力最高 | 停的原因 |")
    print("|" + "---|" * 10)
    for r in rows(name):
        if not r.get("load") or "another user" in (r.get("emergency") or ""):
            continue
        q = r["requests"]
        pre = lambda L: " / ".join(f"{x.get('prefill_tps', 0):.0f}" for x in q if x["kind"] == "prefill" and x.get("target") == L) or "–"  # noqa: E731
        dec = " / ".join(f"{x.get('decode_tps', 0):.1f}" for x in q if x["kind"] == "decode") or "–"
        con = " / ".join(f"{x.get('agg_tps', 0):.1f}" for x in q if x["kind"] == "conc") or "–"
        first, last, comp = {}, {}, 0
        p = os.path.join(D, f"samples-{r['label']}.jsonl")
        for line in open(p) if os.path.exists(p) else []:
            s = json.loads(line)
            if "pageins" not in s:
                continue
            k = "read" if s["phase"].startswith("prefill") else "out" if s["phase"] in ("decode", "conc") else "other"
            first.setdefault(k, s["pageins"])
            last[k] = s["pageins"]
            comp = max(comp, s["compressor"])
        gib = lambda k: f"{(last.get(k, 0) - first.get(k, 0)) * 16384 / 2**30:.1f}"  # noqa: E731
        print(f"| {r['label']} | {pre(4096)} | {pre(16384)} | {dec} | {con} | {gib('read')} / {gib('out')} | {comp / 2**30:.1f} | "
              f"{r['swap_mb_max'] - r['swap_mb_start']:.0f} | {r['level_max']} | {r.get('emergency') or ('中途停的' if not r.get('end') else '')} |")


table("solo", "只有引擎")
table("hog", "同时占着 10.6 GB")
each("hog")
for name in ("limit", "scan"):
    for r in rows(name):
        keep = {k: r.get(k) for k in ("label", "experts_gb", "guard_gb", "load", "short_before", "long", "short_after", "first_ok_gib",
                                      "at_first_ok_1k", "first_ok_1k_gib")}
        keep["loaded_active"] = (r.get("loaded") or {}).get("active_gib")
        keep["rest_active"] = (r.get("rest") or {}).get("active_gib")
        keep["rest_footprint"] = (r.get("rest") or {}).get("footprint_gib")
        keep["scan"] = [(s["ceiling_gib"], s["short"]) for s in r.get("scan") or []]
        print(json.dumps(keep, ensure_ascii=False))
