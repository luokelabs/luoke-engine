"""几台机器的结果放进一张表（只用标准库）：每台一行，比神经引擎和 GPU 的用时、能量。

    python3 compare_machines.py --out machines.html <结果目录或 RUN.sh 发回来的 .tar.gz> [...]

每个参数是 trial.sh run 的结果目录，或者 RUN.sh 打的 .tar.gz（会解到临时目录）。
"""
from __future__ import annotations

import argparse
import html
import json
import os
import statistics
import tarfile
import tempfile


def load(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def extra(power, label):
    r = power.get(label) or {}
    return r.get("extra_joules_per_item_total")


def ratio(a, b):
    return f"{a / b:.2f}×" if a and b else "—"


def fmt(v, unit):
    if v is None:
        return "—"
    if unit == "ms":
        return f"{v:.0f} ms" if v < 1000 else f"{v / 1000:.2f} s"
    return f"{v:.2f} J" if v >= 0.1 else f"{v * 1000:.0f} mJ"


def machine_rows(run):
    m = load(os.path.join(run, "machine.json"), {}) or {}
    power = {r["label"]: r for r in load(os.path.join(run, "power-summary.json"), []) or []}
    who = f"{m.get('chip', '?')} · {m.get('memory_gb', '?')} GB · GPU {m.get('gpu_cores') or '?'} 核 · macOS {m.get('macos', '?')}"
    rows = []
    asr = os.path.join(run, "asr")
    for name in sorted(os.listdir(asr)) if os.path.isdir(asr) else []:
        s = {r["name"]: r for r in load(os.path.join(asr, name, "summary.json"), []) or []}
        g, a = s.get("gpu"), s.get("ane")
        if not (g and a):
            continue
        eg, ea = extra(power, f"asr-gpu@{name}:utt"), extra(power, f"asr-ane@{name}:utt")
        rows.append((f"转写 {name}", fmt(g["ms_p50"], "ms"), fmt(a["ms_p50"], "ms"), ratio(a["ms_p50"], g["ms_p50"]),
                     fmt(eg, "j"), fmt(ea, "j"), ratio(ea, eg),
                     f"听声音 GPU {fmt(g.get('encode_ms_p50'), 'ms')}、神经引擎 {fmt(a.get('encode_ms_p50'), 'ms')}；字相同 {a['same_chars_as_base']}"))
    ane = load(os.path.join(run, "eg2", "media-ane.json"))
    gpu = load(os.path.join(run, "eg2", "media-gpu.json"))
    if ane and gpu:
        gm = {c["name"]: c for c in gpu["cases"]}
        groups: dict = {}
        for c in ane["cases"]:
            if c["name"] in gm:
                groups.setdefault(f"{c['kind']}-{c['size']}", []).append((c["total_ms"], gm[c["name"]]["total_ms"]))
        for gname, pairs in sorted(groups.items()):
            ta, tg = statistics.median(p[0] for p in pairs), statistics.median(p[1] for p in pairs)
            ea, eg = extra(power, f"eg2-media-ane:{gname}"), extra(power, f"eg2-media-gpu:{gname}")
            rows.append((f"EmbeddingGemma 2 {gname}", fmt(tg, "ms"), fmt(ta, "ms"), ratio(ta, tg), fmt(eg, "j"), fmt(ea, "j"), ratio(ea, eg), ""))
    tg, ta = load(os.path.join(run, "eg2", "text-gpu.json")), load(os.path.join(run, "eg2", "text-ane.json"))
    if tg and ta:
        for k in ("short", "medium", "long"):
            g, a = tg["text"].get(k), ta["text"].get(k)
            if g and a:
                eg, ea = extra(power, f"eg2-text-gpu:text-{k}"), extra(power, f"eg2-text-ane:text-{k}")
                rows.append((f"EmbeddingGemma 2 文字 {k}（32 条一批）", fmt(g["ms"], "ms"), fmt(a["ms"], "ms"), ratio(a["ms"], g["ms"]),
                             fmt(eg, "j"), fmt(ea, "j"), ratio(ea, eg), ""))
    sg, sa = load(os.path.join(run, "score", "gpu.json")), load(os.path.join(run, "score", "ane.json"))
    if sg and sa and not sa.get("skipped"):
        eg, ea = extra(power, "score-gpu:score-session"), extra(power, "score-ane:score-session")
        vs = sa.get("vs_gpu") or {}
        for key, label in (("rerank", "输入法 0.8B 重排 16 个"), ("predict", "输入法 0.8B 联想 8×6")):
            g, a = sg.get(f"{key}_ms_p50"), sa.get(f"{key}_ms_p50")
            rows.append((label, fmt(g, "ms"), fmt(a, "ms"), ratio(a, g),
                         fmt(eg, "j") if key == "rerank" else "", fmt(ea, "j") if key == "rerank" else "", ratio(ea, eg) if key == "rerank" else "",
                         (f"第一名一样 {vs.get('top1_same')}" if key == "rerank" else f"第一条一样 {vs.get('predict_first_same')}") if vs else ""))
    elif sa and sa.get("skipped"):
        rows.append(("输入法 0.8B", "", "", "", "", "", "", f"神经引擎没用上：{sa['skipped']}"))
    return who, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="ane-machines-")
    parts = []
    for i, r in enumerate(a.runs):
        if r.endswith((".tar.gz", ".tgz")):
            d = os.path.join(tmp, str(i))
            os.makedirs(d)
            with tarfile.open(r) as t:
                t.extractall(d, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(d)
            r = d
        who, rows = machine_rows(r)
        body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
        parts.append(f"<h2>{html.escape(who)}</h2><div class='scroll'><table><thead><tr><th>项目</th><th>GPU 用时</th><th>神经引擎 用时</th>"
                     f"<th>用时之比</th><th>GPU 每条多用</th><th>神经引擎 每条多用</th><th>能量之比</th><th>备注</th></tr></thead><tbody>{body}</tbody></table></div>")
    page = f"""<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>神经引擎试验：各台机器</title><style>
:root {{ color-scheme: light dark; --b: #e2e0db; }}
body {{ margin: 0; font: 15px/1.6 -apple-system, "PingFang SC", sans-serif; background: Canvas; color: CanvasText; }}
main {{ max-width: 1100px; margin: 0 auto; padding: 24px 16px 48px; }}
.scroll {{ overflow-x: auto; }} table {{ border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid var(--b); padding: 6px 8px; text-align: right; white-space: nowrap; }}
th:first-child, td:first-child, td:last-child {{ text-align: left; }} td:last-child {{ white-space: normal; }}
</style></head><body><main><h1>神经引擎试验：各台机器</h1>
<p>用时之比、能量之比都是「神经引擎 ÷ GPU」，小于 1 是神经引擎好。每条多用 = 扣掉空闲功率以后每条用的能量。</p>{''.join(parts)}</main></body></html>"""
    open(a.out, "w", encoding="utf-8").write(page)
    print(a.out)


if __name__ == "__main__":
    main()
