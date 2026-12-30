"""The tables of the README from footprint.py's lines.

    python3 table.py results/knobs.jsonl [results/probe.jsonl ...]

One row per label: the "twice" process gives the single request and the resumed one, the "three" process
the three different prompts. GiB; 1 GiB = 1.074 GB.
"""
import json
import sys

rows = {}
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        rows.setdefault(r["label"], {})[r["workload"]] = r


def span(values, digits=2):
    values = [v for v in values if v is not None]
    if not values:
        return ""
    lo, hi = min(values), max(values)
    text = f"{{:.{digits}f}}"
    return text.format(lo) if text.format(lo) == text.format(hi) else text.format(lo) + "–" + text.format(hi)


print("| 设置 | 一条：进程起来以后的最高值 | 一条：读的时候看到的最高 | 出字时看到的最高 | 答完以后 | 读（token/秒） | 出字（token/秒） | 同一条再来接上几个 | 换着三条：最高值 | 三条各自读时的最高 | 最后（短请求以后） |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for label, got in rows.items():
    twice, three = got.get("twice"), got.get("three")
    cells = [label]
    if twice and "prompt_tokens" in twice["requests"][0]:
        first, second = twice["requests"][0], twice["requests"][1]
        cells += [f"{first['after']['footprint_max_gib']:.2f}", f"{first['footprint_read_high_gib']:.2f}", f"{first['footprint_write_high_gib']:.2f}",
                  f"{first['settled']['footprint_gib']:.2f}", ]
        reads = [first["read_tps"]]
        writes = [first["write_tps"], second.get("write_tps")]
        resumed = f"{second.get('cached_tokens')} / {second.get('prompt_tokens')}"
    else:
        cells += [""] * 4
        reads, writes, resumed = [], [], ""
    if three:
        ok = [q for q in three["requests"] if "prompt_tokens" in q]
        reads += [q["read_tps"] for q in ok]
        writes += [q["write_tps"] for q in ok]
    cells += [span(reads, 0), span(writes, 1), resumed]
    if three:
        cells += [f"{three['end']['footprint_max_gib']:.2f}", " / ".join(f"{q['footprint_read_high_gib']:.2f}" for q in ok)]
    else:
        cells += ["", ""]
    cells.append(span([g["end"]["footprint_gib"] for g in (twice, three) if g]))
    print("| " + " | ".join(cells) + " |")
