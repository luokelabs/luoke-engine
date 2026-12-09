"""把 lk-power 的样本和测试程序打的时间标记对起来，算每一段用了多少能量（只用标准库）。

    python3 power_summary.py --samples power.jsonl --marks marks.jsonl --out power-summary.json

每段（标记名字一样的一对 start / end）：
- 这段时间里各部分（cpu、gpu、ane、dram、memctl）的平均功率（瓦），样本和这段只部分重叠的按重叠的比例算；
- 它前面最近的那段空闲（名字以 idle: 开头，跑测试的脚本在每组测试之前量）的平均功率；
- 每一条（items）用的能量（焦），和扣掉空闲以后多用的能量。
"""
from __future__ import annotations

import argparse
import json

GROUPS = ("cpu", "gpu", "ane", "dram", "memctl")


def load_samples(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue            # 采样程序被停下时最后一行可能不完整
        out.append((r["t"] - r["dt"], r["t"], r["mj"]))
    return out


def windows(path):
    starts, out = {}, []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["phase"] == "start":
            starts[r["label"]] = r["t"]
        elif r["phase"] == "end" and r["label"] in starts:
            out.append({"label": r["label"], "t0": starts.pop(r["label"]), "t1": r["t"], "items": r.get("items", 0),
                        **{k: v for k, v in r.items() if k not in ("label", "phase", "t", "items")}})
    return sorted(out, key=lambda w: w["t0"])


def energy(samples, t0, t1):
    """[t0, t1] 里各部分的能量（焦）和样本实际盖住的秒数"""
    e = {g: 0.0 for g in GROUPS}
    covered = 0.0
    for a, b, mj in samples:
        ov = min(b, t1) - max(a, t0)
        if ov <= 0 or b <= a:
            continue
        f = ov / (b - a)
        covered += ov
        for g in GROUPS:
            e[g] += mj.get(g, 0.0) * f / 1000
    return e, covered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--marks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    samples = load_samples(a.samples)
    ws = windows(a.marks)
    idles = [w for w in ws if w["label"].startswith("idle:")]
    res = []
    for w in ws:
        dur = w["t1"] - w["t0"]
        e, covered = energy(samples, w["t0"], w["t1"])
        watts = {g: e[g] / dur for g in GROUPS} if dur > 0 else {}
        row = {"label": w["label"], "secs": round(dur, 2), "items": w["items"], "covered": round(covered / dur, 3) if dur else 0,
               "watts": {g: round(v, 3) for g, v in watts.items()}, "watts_total": round(sum(watts.values()), 2)}
        if not w["label"].startswith("idle:"):
            before = [i for i in idles if i["t1"] <= w["t0"] + 1e-6]
            if before:
                idle = before[-1]
                ie, _ = energy(samples, idle["t0"], idle["t1"])
                idur = idle["t1"] - idle["t0"]
                iw = {g: ie[g] / idur for g in GROUPS}
                row["idle_label"] = idle["label"]
                row["idle_watts"] = {g: round(v, 3) for g, v in iw.items()}
                row["idle_watts_total"] = round(sum(iw.values()), 2)
                extra = {g: (watts[g] - iw[g]) * dur for g in GROUPS}
                if w["items"]:
                    row["extra_joules_per_item"] = {g: round(v / w["items"], 5) for g, v in extra.items()}
                    row["extra_joules_per_item_total"] = round(sum(extra.values()) / w["items"], 5)
            if w["items"]:
                row["joules_per_item"] = {g: round(e[g] / w["items"], 5) for g in GROUPS}
                row["joules_per_item_total"] = round(sum(e.values()) / w["items"], 5)
                row["ms_per_item"] = round(dur * 1000 / w["items"], 2)
        res.append(row)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in res:
        print(r["label"], r["secs"], "s", r.get("items"), "条", r["watts_total"], "W",
              ("多用 %.3f J/条" % r["extra_joules_per_item_total"]) if "extra_joules_per_item_total" in r else "")


if __name__ == "__main__":
    main()
