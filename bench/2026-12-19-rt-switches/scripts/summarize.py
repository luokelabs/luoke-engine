#!/usr/bin/env python3
"""summarize.py <results 目录>：把 idle.jsonl、drafts.jsonl、turns.jsonl 理成表（Markdown），打到标准输出。"""
import collections
import json
import os
import sys


def rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()] if os.path.exists(path) else []


def median(values):
    v = sorted(values)
    return v[len(v) // 2] if v else None


def main(d):
    idle = rows(os.path.join(d, "idle.jsonl"))
    if idle:
        print("## 空闲以后的第一条请求（首字，毫秒：中位数［最短–最长］；首字以后头两个间隔里长的那个的中位数）\n")
        idles = sorted({r["idle"] for r in idle})
        print("| | " + " | ".join(f"空闲 {i:g} 秒" for i in idles) + " |")
        print("|---|" + "---|" * len(idles))
        for label in dict.fromkeys(r["label"] for r in idle):
            cells = []
            for i in idles:
                mine = [r for r in idle if r["label"] == label and r["idle"] == i and r.get("ttft") is not None]
                t = [r["ttft"] * 1000 for r in mine]
                g = [max(b - a for a, b in list(zip(r["times"], r["times"][1:]))[:2]) * 1000 for r in mine if len(r["times"]) > 2]
                cells.append(f"{median(t):.0f}［{min(t):.0f}–{max(t):.0f}］；{median(g):.0f}" if t else "—")
            print(f"| {label} | " + " | ".join(cells) + " |")
        print()
    drafts = [r for r in rows(os.path.join(d, "drafts.jsonl")) if r.get("summary")]
    if drafts:
        print("## 一条一条发：出字速度和整条用时（各轮）\n")
        print("| 格 | 开关 | 请求 | 出的 token | 出字 token/秒 | 整条合计（秒） | 首字中位数（毫秒） | 前向次数 | 前面答复的草稿：收下/给了 |")
        print("|---|---|---|---|---|---|---|---|---|")
        by = collections.OrderedDict()
        for r in drafts:
            by.setdefault(r["label"], []).append(r)
        for label, mine in by.items():
            j = lambda key, fmt="{}": " / ".join(fmt.format(r[key]) for r in mine)
            passes = " / ".join(str(r["draft_passes"] or r["mtp_passes"] or "—") for r in mine)
            taken = " / ".join(f"{r['draft_accepted']}/{r['draft_offered']}" for r in mine)
            print(f"| {label} | `{mine[0]['serve_args'] or '（默认）'}` | {j('requests')} | {j('completion_tokens')} | {j('decode_tps')} | "
                  f"{j('total_seconds', '{:.2f}')} | {j('ttft_median_ms')} | {passes} | {taken} |")
        print()
    turns = rows(os.path.join(d, "turns.jsonl"))
    if turns:
        print("## 每条请求接上多少（cached_tokens / prompt_tokens，逐条；合计不算每组的第一条）\n")
        for workload in dict.fromkeys(r["workload"] for r in turns):
            print(f"### {workload}\n")
            labels = list(dict.fromkeys(r["label"] for r in turns if r["workload"] == workload))
            n = max(r["turn"] for r in turns if r["workload"] == workload) + 1
            print("| 格 | " + " | ".join(str(t + 1) for t in range(n)) + " | 接上的占比 | 重读的 token | 首字合计（秒） |")
            print("|---|" + "---|" * (n + 3))
            for label in labels:
                mine = sorted((r for r in turns if r["workload"] == workload and r["label"] == label), key=lambda r: r["turn"])
                cells = [f"{r.get('cached_tokens')}/{r.get('prompt_tokens')}" if not r.get("error") else "错" for r in mine]
                later = [r for r in mine[1:] if r.get("prompt_tokens")]
                prompt, cached = sum(r["prompt_tokens"] for r in later), sum(r["cached_tokens"] or 0 for r in later)
                ttft = sum(r["ttft"] or r["total"] for r in later)
                print(f"| {label} | " + " | ".join(cells) + f" | {cached / max(1, prompt) * 100:.1f}% | {prompt - cached} | {ttft:.2f} |")
            print()


if __name__ == "__main__":
    main(sys.argv[1])
