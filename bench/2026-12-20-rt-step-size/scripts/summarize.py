#!/usr/bin/env python3
"""把 steps.sh 各格的 records.jsonl 理成一张表：每档两次起引擎、每次 3 轮，一共 6 个数，写中位数［最小–最大］。

    summarize.py <结果目录>        # 里面是 step<块大小>-<a|b>/records.jsonl

只用标准库。间隔照 tools/concurrent_ttft.py 的算法：和「长提示词发出到它出首字」这段时间有重叠的相邻两块之间的间隔。"""
import json
import os
import statistics
import sys


def spread(values, scale=1.0, digits=0):
    values = [v * scale for v in values if v is not None]
    if not values:
        return "—"
    f = f"{{:.{digits}f}}"
    return f"{f.format(statistics.median(values))}［{f.format(min(values))}–{f.format(max(values))}］"


def cell(path):
    """一格里各轮的数。"""
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    out = {"alone": [], "rate": [], "cut_short": [], "cut_long": [], "short_alone": [], "prompt": None}
    for k in (1, 4):
        out[f"ttft{k}"], out[f"gap{k}"], out[f"tokens{k}"], out[f"p50{k}"], out[f"before{k}"] = [], [], [], [], []
    rounds = {}
    for r in rows:
        s = r.get("scenario")
        if s == "stall" and r["kind"] == "long":
            if r["decoders"] == 0:
                out["alone"].append(r["ttft"])
                out["rate"].append(r["prompt_tokens"] / r["ttft"])
                out["prompt"] = r["prompt_tokens"]
            else:
                out[f"ttft{r['decoders']}"].append(r["ttft"])
        elif s == "stall" and "window" in r:
            rounds.setdefault((r["decoders"], r["round"]), []).append(r)
        elif s == "cutin" and r["kind"] == "short":
            out["short_alone" if r["alone"] else "cut_short"].append(r["ttft"])
        elif s == "cutin" and r["kind"] == "long":
            out["cut_long"].append(r["ttft"])
    for (k, _), ds in sorted(rounds.items()):
        inside, before = [], []
        for d in ds:
            w0, w1 = d["window"]
            t = d["times"]
            inside += [b - a for a, b in zip(t, t[1:]) if b >= w0 and a <= w1]
            before += [b - a for a, b in zip(t, t[1:]) if w0 - 1.0 <= a and b < w0]
        if inside:
            out[f"gap{k}"].append(max(inside))
            out[f"p50{k}"].append(statistics.median(inside))
            out[f"tokens{k}"].append(len(inside) / len(ds))
        if before:
            out[f"before{k}"].append(statistics.median(before))
    return out


def main():
    root = sys.argv[1]
    steps = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "records.jsonl")
        if name.startswith("step") and os.path.exists(path):
            step = int(name[4:].split("-")[0])
            c = cell(path)
            merged = steps.setdefault(step, {})
            for key, value in c.items():
                if key == "prompt":
                    merged[key] = value
                else:
                    merged.setdefault(key, []).extend(value)
            merged["cells"] = merged.get("cells", 0) + 1
    print("| 一块 | 起了几次 × 轮 | 提示词（token） | 单独来的首字（秒） | 单独来的读速（token/秒） | 旁边 1 条时它的首字（秒） | 旁边 4 条时 "
          "| 旁边最长停，1 条（毫秒） | 4 条 | 这期间的间隔中位数，1 条（毫秒） | 4 条 | 这期间每条出了几块，1 条 | 4 条 "
          "| 平时的间隔中位数，1 条（毫秒） | 4 条 | 读到 1 秒时来的短请求的首字（毫秒） | 短请求单独来（毫秒） | 那条长提示词的首字（秒） |")
    print("|" + "---|" * 18)
    for step in sorted(steps):
        m = steps[step]
        print(f"| {step} | {m['cells']} × {len(m['alone']) // max(1, m['cells'])} | {m['prompt']} | {spread(m['alone'], 1, 2)} | {spread(m['rate'])} "
              f"| {spread(m['ttft1'], 1, 2)} | {spread(m['ttft4'], 1, 2)} | {spread(m['gap1'], 1000)} | {spread(m['gap4'], 1000)} "
              f"| {spread(m['p501'], 1000)} | {spread(m['p504'], 1000)} | {spread(m['tokens1'])} | {spread(m['tokens4'])} "
              f"| {spread(m['before1'], 1000)} | {spread(m['before4'], 1000)} | {spread(m['cut_short'], 1000)} | {spread(m['short_alone'], 1000)} "
              f"| {spread(m['cut_long'], 1, 2)} |")


if __name__ == "__main__":
    main()
