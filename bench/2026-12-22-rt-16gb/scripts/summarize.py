#!/usr/bin/env python3
"""把 results/<格>/ 汇成表（Markdown，打到标准输出）。只用标准库。

  summarize.py <results 目录> [--export <目录>]

--export：把各格的 meta.json、summary.json、requests.jsonl、samples.jsonl 和引擎日志抄一份过去，日志里的家目录写成 `~`。
"""
import json
import os
import re
import shutil
import sys

GIB = 2**30


def load(d):
    out = {}
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if not os.path.exists(os.path.join(p, "summary.json")):
            continue
        reqs = [json.loads(x) for x in open(os.path.join(p, "requests.jsonl")) if x.strip()] if os.path.exists(os.path.join(p, "requests.jsonl")) else []
        out[name] = {"summary": json.load(open(os.path.join(p, "summary.json"))), "meta": json.load(open(os.path.join(p, "meta.json"))),
                     "requests": reqs}
    return out


def rng(xs, digits=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    f = "%." + str(digits) + "f"
    return f % xs[0] if len(xs) == 1 or min(xs) == max(xs) else (f % min(xs)) + "–" + (f % max(xs))


def gib(x):
    return None if x is None else x / GIB


def perf_row(name, c):
    s, rq = c["summary"], c["requests"]
    ld = s.get("load", {})
    pre = lambda L, skip: [r.get("prefill_tps") for r in rq if r["kind"] == "prefill" and r.get("target") == L and r.get("run", 0) >= skip]  # noqa: E731
    dec = [r.get("decode_tps") for r in rq if r["kind"] == "decode"]
    idle = [gib(r.get("fp_idle")) for r in rq if r["kind"] in ("prefill", "decode")]
    pk = s.get("peak", {})
    errs = sum(1 for r in rq if r.get("error"))
    return [name, ld.get("load_call_s"), ld.get("first_token_s"), ld.get("disk_read_gb"), rng(pre(1024, 1), 0), rng(pre(4096, 1), 0),
            rng(pre(16384, 0), 0), rng(dec, 1), pk.get("lifetime_max_gib"), rng(idle, 2), pk.get("sys_wired_max_gib"), pk.get("max_level"),
            "%s → %s" % (s.get("swap_mb", {}).get("before"), s.get("swap_mb", {}).get("after")), s.get("pageouts"), errs,
            "停" if s.get("tripped") else ""]


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join("—" if x is None else str(x) for x in r) + " |")
    print()


def main():
    d = sys.argv[1]
    cells = load(d)
    print("## perf\n")
    table(["格", "加载调用 秒", "起进程到第一个字 秒", "加载读盘 GB", "读 1 千", "读 4 千", "读 1.6 万", "出字", "进程峰值 GiB", "静止 GiB",
           "整机钉住最高 GiB", "压力最高", "交换区 MB", "pageouts", "出错", ""],
          [perf_row(n, c) for n, c in cells.items() if n.startswith("perf-")])
    print("## ballast\n")
    rows = []
    for n, c in cells.items():
        if n.startswith("ballast-"):
            r = perf_row(n, c)
            b = c["summary"].get("ballast", {})
            rows.append(r + [b.get("fp_gib"), b.get("fp_end_gib"), b.get("rss_end_gib")])
    table(["格", "加载调用 秒", "起进程到第一个字 秒", "加载读盘 GB", "读 1 千", "读 4 千", "读 1.6 万", "出字", "进程峰值 GiB", "静止 GiB",
           "整机钉住最高 GiB", "压力最高", "交换区 MB", "pageouts", "出错", "", "占位进程 GiB", "结束时", "结束时驻留"], rows)
    print("## mail\n")
    rows = []
    for n, c in cells.items():
        if not n.startswith("mail-"):
            continue
        rq = [r for r in c["requests"] if r["kind"] == "mail"]
        ok = [r for r in rq if not r.get("error") and r.get("ttft_s")]
        tt = sorted(r["ttft_s"] for r in ok)
        to = sorted(r["total_s"] for r in ok)
        toks = sum(r["completion_tokens"] - 1 for r in ok)
        dt = sum(r["total_s"] - r["ttft_s"] for r in ok)
        med = lambda xs: xs[len(xs) // 2] if xs else None  # noqa: E731
        s = c["summary"]
        rows.append([n, len(rq), len(rq) - len(ok), rng([r["prompt_tokens"] for r in ok], 0), rng([r["completion_tokens"] for r in ok], 0),
                     ok and ok[0]["ttft_s"], med(tt[:]), rng(tt, 2), med(to), rng(to, 2), round(sum(to), 1),
                     round(toks / dt, 1) if dt else None, sum(1 for x in s.get("json_ok", []) if x), s.get("peak", {}).get("lifetime_max_gib"),
                     s.get("peak", {}).get("max_level"), s.get("pageouts")])
    table(["格", "条数", "出错", "提示词 token", "出 token", "第 1 条首字 秒", "首字中位 秒", "首字范围", "整条中位 秒", "整条范围", "合计 秒",
           "出字 token/秒", "JSON 能解析", "进程峰值 GiB", "压力最高", "pageouts"], rows)
    print("## guard\n")
    rows = []
    for n, c in cells.items():
        if not n.startswith("guard"):
            continue
        ld = c["summary"].get("load", {})
        rows.append([n, "load", ld.get("load_status"), ld.get("load_call_s"), None, None, (ld.get("load_error") or "")[:80], None, None])
        for r in c["requests"]:
            m = r.get("status_memory") or {}
            rows.append([n, r["kind"], r.get("status"), r.get("seconds"), r.get("prompt_tokens"), r.get("completion_tokens"),
                         (r.get("error") or "")[:80], r.get("fp") and round(r["fp"] / GIB, 2), m.get("peak_bytes") and round(m["peak_bytes"] / GIB, 2)])
    table(["格", "请求", "状态码", "秒", "提示词 token", "出 token", "错误", "phys_footprint GiB", "peak_bytes GiB"], rows)
    print("## 各阶段（每秒采的；钉住的是整机的数减去起引擎之前的）\n")
    rows = []
    for n, c in cells.items():
        path = os.path.join(d, n, "samples.jsonl")
        if not os.path.exists(path):
            continue
        base = c["meta"]["system_before"]["sys_wired"]
        by = {}
        for line in open(path):
            s = json.loads(line)
            if "phase" not in s:
                continue
            p = by.setdefault(s["phase"], {"fp": [], "wired": [], "rss": [], "file": [], "free": []})
            if s.get("fp") is not None:
                p["fp"].append(s["fp"])
                p["rss"].append(s.get("rss", 0))
            p["wired"].append(s["sys_wired"] - base)
            p["file"].append(s["sys_file"])
            p["free"].append(s["sys_free"])
        for ph, p in by.items():
            if not p["fp"]:
                continue
            med = sorted(p["wired"])[len(p["wired"]) // 2]
            rows.append([n, ph, len(p["fp"]), round(max(p["fp"]) / GIB, 2), round(max(p["rss"]) / GIB, 2), round(med / GIB, 2),
                         round(max(p["wired"]) / GIB, 2), round(min(p["file"]) / GIB, 2), round(min(p["free"]) / GIB, 2)])
    table(["格", "阶段", "秒数", "phys_footprint 最高 GiB", "驻留最高 GiB", "多钉住的 中位 GiB", "多钉住的 最高 GiB", "文件缓存最少 GiB", "空闲最少 GiB"], rows)
    if "--export" in sys.argv:
        out = sys.argv[sys.argv.index("--export") + 1]
        home = os.path.expanduser("~")
        for n in cells:
            os.makedirs(os.path.join(out, n), exist_ok=True)
            for f in ("meta.json", "summary.json", "requests.jsonl", "samples.jsonl", "ballast.log"):
                src = os.path.join(d, n, f)
                if os.path.exists(src):
                    shutil.copy(src, os.path.join(out, n, f))
            log = os.path.join(d, n, "engine.log")
            if os.path.exists(log):
                text = open(log, errors="replace").read().replace(home, "~")
                text = re.sub(r"/Users/[^/\s]+", "~", text)
                open(os.path.join(out, n, "engine.log"), "w").write(text)


if __name__ == "__main__":
    main()
