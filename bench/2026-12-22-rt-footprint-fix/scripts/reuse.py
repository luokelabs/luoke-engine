"""turns.py 的记录理成表：每个标签、每一组，第 2 条起从缓存接上的占比，和各条接上的 token 数。

    python3 reuse.py results/turns.jsonl [--each agent,chat]

占比是第 2 条起 cached_tokens 的和比 prompt_tokens 的和。`--each` 列出的组另外逐条列出 cached_tokens。
最后一张表是第 2 条起首字的中位数（条数是双数时取靠后的那一条）。
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("paths", nargs="+")
ap.add_argument("--each", default="")
args = ap.parse_args()

rows, labels, workloads = {}, [], []
for path in args.paths:
    for line in open(path):
        r = json.loads(line)
        if r["label"] not in labels:
            labels.append(r["label"])
        if r["workload"] not in workloads:
            workloads.append(r["workload"])
        rows.setdefault((r["label"], r["workload"]), []).append(r)


def share(turns):
    later = [t for t in turns if t["turn"] > 0]
    if any(t.get("status") != 200 or t.get("error") for t in turns):
        return "有出错的"
    prompt = sum(t["prompt_tokens"] for t in later)
    return f"{100 * sum(t['cached_tokens'] or 0 for t in later) / prompt:.1f}%"


print("| 标签 | " + " | ".join(workloads) + " |")
print("|---|" + "---|" * len(workloads))
for label in labels:
    print(f"| {label} | " + " | ".join(share(rows[label, w]) if (label, w) in rows else "" for w in workloads) + " |")
for workload in [w for w in args.each.split(",") if w]:
    first = next(rows[label, workload] for label in labels if (label, workload) in rows)
    print(f"\n{workload}：\n")
    print("| 第几条 | " + " | ".join(str(t["turn"] + 1) for t in first) + " |")
    print("|---|" + "---|" * len(first))
    print("| 提示词（token） | " + " | ".join(str(t["prompt_tokens"]) for t in first) + " |")
    for label in labels:
        if (label, workload) in rows:
            print(f"| {label} | " + " | ".join(str(t.get("cached_tokens")) for t in rows[label, workload]) + " |")

# 首字的中位数（毫秒），第 2 条起；mixed 那一组只算短的（不到 1000 个 token 的）
print("\n首字的中位数（毫秒）：\n")
print("| 标签 | " + " | ".join(workloads) + " |")
print("|---|" + "---|" * len(workloads))
for label in labels:
    cells = []
    for w in workloads:
        later = sorted(t["ttft"] * 1000 for t in rows.get((label, w), [])
                       if t["turn"] > 0 and t.get("ttft") and (w != "mixed" or t["prompt_tokens"] < 1000))
        cells.append(f"{later[len(later) // 2]:.0f}" if later else "")
    print(f"| {label} | " + " | ".join(cells) + " |")
