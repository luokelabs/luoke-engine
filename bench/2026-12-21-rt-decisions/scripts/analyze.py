#!/usr/bin/env python3
"""把各次运行在答案位置的整行分数放在一起比。

    python -I analyze.py <数据目录> <输出.json> [--base ref-f32-whole]

<数据目录>/runs/<名字>/ 是一个引擎的一次运行（探针写的 rt-q*.json + rt-gen*.f32，或 sw-q*.json + sw-q*.f32，
和 ask.py 存的 answers.json）；<数据目录>/ref/ 是 reference.py 写的。每一路都拿来和 `--base` 比，另外
`--pairs a:b` 给的几对也比。

比的是：
    提示词 token、选项 token 是不是一样
    是否题：log-odds = 分数[A] − 分数[B]（softmax 的分母消掉了，就是两个分数的差）；各路和基准的差，带符号
    选择题：各选项 log 概率的差
    整行：在基准最大的 1000 个 token 上，差的均值（整体平移，softmax 不受它影响）、去掉均值以后的标准差、
          对基准回归的斜率（像不像温度）、最大的 10 个 token 重合几个
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

TOP = 1000


def load_run(path: str):
    """一次运行的每道题：提示词、选项 token、整行分数。"""
    out = []
    rt = sorted(glob.glob(os.path.join(path, "rt-q*.json")))
    sw = sorted(glob.glob(os.path.join(path, "sw-q*.json")))
    for meta_path in rt or sw:
        meta = json.load(open(meta_path, encoding="utf-8"))
        if rt:
            row_path = os.path.join(path, f"rt-gen{meta['generation']}.f32")
            note = os.path.join(path, f"rt-gen{meta['generation']}.txt")
            dtype = open(note).read().strip() if os.path.exists(note) else ""
        else:
            row_path = meta_path[:-len(".json")] + ".f32"
            dtype = meta.get("dtype", "")
        row = np.fromfile(row_path, dtype=np.float32).astype(np.float64)
        out.append({"prompt": meta["prompt"], "tokens": meta["tokens"], "row": row, "dtype": dtype,
                    "snapshots": meta.get("snapshots") or meta.get("checkpoints")})
    return out


def load_ref(path: str, name: str, count: int):
    rows = []
    for n in range(count):
        file = os.path.join(path, f"{name}-q{n:03d}.f32")
        if not os.path.exists(file):
            return None
        rows.append(np.fromfile(file, dtype=np.float32).astype(np.float64))
    return rows


def log_softmax(row):
    top = row.max()
    return row - top - math.log(np.exp(row - top).sum())


def stats(values):
    v = np.array(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        return {"n": 0}
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": float(v.mean()), "sd": sd, "sem": sem, "t": float(v.mean() / sem) if sem > 0 else None,
            "min": float(v.min()), "max": float(v.max()), "mean_abs": float(np.abs(v).mean()),
            "positive": int((v > 0).sum()), "negative": int((v < 0).sum())}


def compare(rows_a, rows_b, tokens, labels):
    """a 减 b。"""
    yes_odds, yes_logp, yes_prob, no_logp, choice_logp, choice_prob = [], [], [], [], [], []
    shift, spread, slope, top10, top1, whole_max = [], [], [], [], [], []
    per_question = []
    clusters = {}
    for i, (a, b) in enumerate(zip(rows_a, rows_b)):
        la, lb = log_softmax(a), log_softmax(b)
        t = tokens[i]
        best = np.argsort(b)[-TOP:]
        d = a[best] - b[best]
        shift.append(float(d.mean()))
        spread.append(float(d.std()))
        slope.append(float(np.polyfit(b[best], a[best], 1)[0]))
        whole_max.append(float(np.abs(d - d.mean()).max()))
        ta, tb = set(np.argsort(a)[-10:].tolist()), set(np.argsort(b)[-10:].tolist())
        top10.append(len(ta & tb))
        top1.append(int(a.argmax() == b.argmax()))
        entry = {"n": i, **labels[i], "shift": shift[-1], "spread": spread[-1], "slope": slope[-1], "top10": top10[-1],
                 "top1_same": bool(top1[-1]), "logp_a": [float(la[x]) for x in t], "logp_b": [float(lb[x]) for x in t]}
        if labels[i]["kind"] == "yesno":
            odds_a, odds_b = a[t[0]] - a[t[1]], b[t[0]] - b[t[1]]
            pa, pb = 1 / (1 + math.exp(-odds_a)), 1 / (1 + math.exp(-odds_b))
            entry.update({"odds_a": float(odds_a), "odds_b": float(odds_b), "yes_a": pa, "yes_b": pb})
            yes_odds.append(float(odds_a - odds_b))
            yes_logp.append(float(la[t[0]] - lb[t[0]]))
            no_logp.append(float(la[t[1]] - lb[t[1]]))
            yes_prob.append(pa - pb)
            # 同一道题换几封差不多的邮件（parity 的 4 条）算一个样本
            key = (labels[i]["set"], labels[i]["id"]) if labels[i]["set"] == "parity" else ("new", i)
            clusters.setdefault(key, []).append(float(odds_a - odds_b))
        else:
            pa = np.exp(la[t]) / np.exp(la[t]).sum()
            pb = np.exp(lb[t]) / np.exp(lb[t]).sum()
            choice_prob.append(float(np.abs(pa - pb).max()))
            choice_logp.extend(float(x) for x in (la[t] - lb[t]))
        per_question.append(entry)
    return {
        "yesno_log_odds_diff": stats(yes_odds),
        "yesno_log_odds_diff_by_distinct_question": stats([float(np.mean(v)) for v in clusters.values()]),
        "yesno_logp_yes_diff": stats(yes_logp), "yesno_logp_no_diff": stats(no_logp),
        "yesno_prob_yes_diff": stats(yes_prob),
        "choice_max_prob_diff": stats(choice_prob), "choice_option_logp_diff": stats(choice_logp),
        "top1000_shift": stats(shift), "top1000_spread": stats(spread), "top1000_slope": stats(slope),
        "top1000_max_after_shift": stats(whole_max),
        "top10_overlap": stats(top10), "top1_same": int(sum(top1)), "questions": len(top1),
        "per_question": per_question,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--base", default="ref-f32-whole")
    ap.add_argument("--pairs", nargs="*", default=[])
    a = ap.parse_args()

    runs = {}
    for path in sorted(glob.glob(os.path.join(a.data, "runs", "*"))):
        loaded = load_run(path)
        if loaded:
            runs[os.path.basename(path)] = loaded
    first = next(iter(runs.values()))
    count = len(first)
    answers = json.load(open(os.path.join(a.data, "runs", next(iter(runs)), "answers.json"), encoding="utf-8"))
    labels = answers["labels"]
    assert len(labels) == count, (len(labels), count)
    tokens = [q["tokens"] for q in first]

    same = {}
    for name, run in runs.items():
        same[name] = {"questions": len(run),
                      "prompts_same_as_first": sum(1 for x, y in zip(run, first) if x["prompt"] == y["prompt"]),
                      "option_tokens_same_as_first": sum(1 for x, y in zip(run, first) if x["tokens"] == y["tokens"]),
                      "dtype": sorted({q["dtype"] for q in run}),
                      "prompt_lengths": [len(q["prompt"]) for q in run]}

    rows = {name: [q["row"] for q in run] for name, run in runs.items() if len(run) == count}
    for kind in ("bf16", "f32"):
        for split in ("whole", "split"):
            loaded = load_ref(os.path.join(a.data, "ref"), f"ref-{kind}-{split}", count)
            if loaded:
                rows[f"ref-{kind}-{split}"] = loaded

    out = {"questions": count, "labels": labels, "option_tokens": tokens, "same": same, "base": a.base, "against_base": {},
           "pairs": {}, "top": TOP}
    if a.base in rows:
        for name in rows:
            if name != a.base:
                out["against_base"][name] = compare(rows[name], rows[a.base], tokens, labels)
    for pair in a.pairs:
        x, y = pair.split(":")
        if x in rows and y in rows:
            out["pairs"][pair] = compare(rows[x], rows[y], tokens, labels)
    # 逐位一样的几路
    names = sorted(rows)
    out["bit_identical"] = [[x, y] for i, x in enumerate(names) for y in names[i + 1:]
                            if all(np.array_equal(p, q) for p, q in zip(rows[x], rows[y]))]
    # 分数是不是落在半精度的格子上：各路整行里是 1/16 的整数倍的占多少（只看绝对值在 8 到 16 之间的，bf16 在那里一格 1/16）
    grid = {}
    for name, run in rows.items():
        parts = []
        for row in run:
            band = row[(np.abs(row) >= 8) & (np.abs(row) < 16)]
            if len(band):
                parts.append(float((np.abs(band * 16 - np.round(band * 16)) < 1e-6).mean()))
        grid[name] = float(np.mean(parts)) if parts else None
    out["on_bf16_grid_8_to_16"] = grid
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def line(name, c):
        o, q = c["yesno_log_odds_diff"], c["yesno_log_odds_diff_by_distinct_question"]
        p = c["yesno_prob_yes_diff"]
        ch = c["choice_max_prob_diff"]
        print(f"{name:34} 是否题 log-odds 差 均值 {o['mean']:+.3f} sd {o['sd']:.3f} (+{o['positive']}/-{o['negative']})"
              f" | 按不同的题 n={q['n']} 均值 {q['mean']:+.3f} sem {q['sem']:.3f}"
              f" | P(是) 差 均值 {p['mean']:+.4f} 最大 {max(abs(p['min']), abs(p['max'])):.4f}"
              f" | 选择题概率最大差 {ch.get('max', float('nan')):.4f}"
              f" | 前1000 散布 {c['top1000_spread']['mean']:.3f} 斜率 {c['top1000_slope']['mean']:.4f}"
              f" 前10重合 {c['top10_overlap']['mean']:.1f} 首选一致 {c['top1_same']}/{c['questions']}")

    print("基准", a.base)
    for name, c in out["against_base"].items():
        line(name, c)
    for name, c in out["pairs"].items():
        line(name, c)
    print("逐位相同:", out["bit_identical"])
    print("同一批提示词:", {k: (v["prompts_same_as_first"], v["option_tokens_same_as_first"], v["dtype"]) for k, v in same.items()})
    print("落在 1/16 格子上的比例:", {k: (round(v, 3) if v is not None else None) for k, v in grid.items()})


if __name__ == "__main__":
    main()
