#!/usr/bin/env python3
"""比 ane_parity.py 的两份结果：各组里每条向量的最大差、最小余弦，和两边向量的长度（最短的）。只用标准库。

    python3 ane_diff.py <a.json> <b.json> [--csv <出.csv>]

每组一行：条数、两边的 path、最大的差、最小的余弦、两边最短的向量长度、两边引擎答的 ms（中位）。
神经引擎出来的向量是 fp16，长度不正好是 1，所以余弦除过长度。
"""
import argparse
import csv
import json
import math
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    a, b = json.load(open(args.a)), json.load(open(args.b))
    rows = [["case", "texts", "path_a", "path_b", "max_abs_diff", "min_cosine", "min_norm_a", "min_norm_b", "ms_a", "ms_b"]]
    for name, one in a["cases"].items():
        other = b["cases"].get(name)
        if other is None:
            continue
        worst, least, short_a, short_b = 0.0, 1.0, float("inf"), float("inf")
        for u, v in zip(one["vectors"], other["vectors"]):
            nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
            worst = max(worst, max(abs(x - y) for x, y in zip(u, v)))
            least = min(least, sum(x * y for x, y in zip(u, v)) / (nu * nv))
            short_a, short_b = min(short_a, nu), min(short_b, nv)
        rows.append([name, one["texts"], "+".join(one["paths"]), "+".join(other["paths"]), "%.6f" % worst,
                     "%.6f" % least, "%.6f" % short_a, "%.6f" % short_b, one["ms_median"], other["ms_median"]])
    out = csv.writer(open(args.csv, "w", newline="") if args.csv else sys.stdout)
    out.writerows(rows)
    if args.csv:
        for row in rows:
            print("\t".join(str(x) for x in row))


if __name__ == "__main__":
    main()
