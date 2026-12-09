"""几台机器的神经引擎试验结果并成一页小结（只用标准库）：用时之比、能量之比两张图，再按项目列表格、结果对不对、第一次加载。

    python3 make_summary.py --out summary.html [--conclusions conclusions.json] [--note "<名字>|<项>=<说明>" ...] <名字>=<trial.sh run 的结果目录> [...]

conclusions.json 是一串字符串（每条一段，可以带 HTML），放在页首「结论」里；不给就不写这一节。
--note 给「第一次用要等多久」表里某台机器的某一项加一句说明（比如这台之前编过、缓存里有）；
--machine-note 给「怎么量的」里某台机器加一句说明（比如量的时候机器有人在用）。
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import statistics

esc = html.escape


def load(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def per_item(power: dict, label: str):
    r = power.get(label) or {}
    return r.get("extra_joules_per_item_total")


def collect(run: str) -> dict:
    """一台机器的数：items 是 [(键, 名字, GPU ms, 神经引擎 ms, GPU J, 神经引擎 J, 备注)]，另有结果对不对、第一次加载。"""
    m = load(os.path.join(run, "machine.json"), {}) or {}
    power = {r["label"]: r for r in load(os.path.join(run, "power-summary.json"), []) or []}
    notes = []
    if os.path.exists(os.path.join(run, "notes.jsonl")):
        notes = [json.loads(l) for l in open(os.path.join(run, "notes.jsonl"), encoding="utf-8") if l.strip()]
    items, quality, loads = [], [], []
    asr = os.path.join(run, "asr")
    for name in sorted(os.listdir(asr), reverse=True) if os.path.isdir(asr) else []:
        s = {r["name"]: r for r in load(os.path.join(asr, name, "summary.json"), []) or []}
        g, a, c = s.get("gpu"), s.get("ane"), s.get("cpu")
        if not (g and a):
            continue
        short = name.replace("Qwen3-ASR-", "").replace("-8bit", "")
        items.append((f"asr-{short}", f"语音转文字（{short} 模型），一段话", g["ms_p50"], a["ms_p50"],
                      per_item(power, f"asr-gpu@{name}:utt"), per_item(power, f"asr-ane@{name}:utt"),
                      f"其中「听」这段话：GPU {g['encode_ms_p50']:.0f} 毫秒、神经引擎 {a['encode_ms_p50']:.0f} 毫秒；"
                      f"每写出一个字：GPU {g['decode_ms_per_token_p50']:.1f} 毫秒、神经引擎 {a['decode_ms_per_token_p50']:.1f} 毫秒"
                      + (f"。只用 CPU 的话每段 {c['ms_p50']:.0f} 毫秒" if c else "")))
        quality.append((f"语音转文字（{short} 模型）", f"每 100 个字错 {g['cer'] * 100:.1f} 个（GPU）、{a['cer'] * 100:.1f} 个（神经引擎）；"
                                                f"{same_of(a['same_chars_as_base'], '段')}写出的字和 GPU 一模一样"))
        ld = (load(os.path.join(asr, name, "ane.jsonl.load.json"), {}) or {}).get("load_secs") or {}
        if ld:
            loads.append((f"语音转文字（{short} 模型）", sum(ld.values())))
    ane = load(os.path.join(run, "eg2", "media-ane.json"))
    gpu = load(os.path.join(run, "eg2", "media-gpu.json"))
    chk = load(os.path.join(run, "eg2", "check-ane.json"), {}) or {}
    cos = {c["name"]: c.get("cos_vs_mlx") for c in chk.get("cases", [])}
    if ane and gpu:
        gm = {c["name"]: c for c in gpu["cases"]}
        groups: dict = {}
        for c in ane["cases"]:
            if c["name"] in gm:
                groups.setdefault((c["kind"], c["size"]), []).append((c, gm[c["name"]]))
        for (kind, size), pairs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "audio", kv[0][1])):
            ta = statistics.median(p[0]["total_ms"] for p in pairs)
            tg = statistics.median(p[1]["total_ms"] for p in pairs)
            what = media_name(kind, size)
            items.append((f"eg2-{kind}-{size}", f"搜索：{what}", tg, ta,
                          per_item(power, f"eg2-media-gpu:{kind}-{size}"), per_item(power, f"eg2-media-ane:{kind}-{size}"),
                          f"{len(pairs)} 个例子取中间值"))
            cs = [cos.get(p[0]["name"]) for p in pairs if cos.get(p[0]["name"]) is not None]
            if cs:
                quality.append((f"搜索：{what}", f"和 GPU 算出的几乎一样（相似度最低 {min(cs):.4f}，1 是完全一样）"))
        for k, v in (chk.get("load_secs") or {}).items():
            if k.startswith(("vision_", "audio_")):
                kind, size = k.split("_")
                loads.append((f"搜索：{media_name('image' if kind == 'vision' else 'audio', int(size))}", v))
    tg, ta = load(os.path.join(run, "eg2", "text-gpu.json")), load(os.path.join(run, "eg2", "text-ane.json"))
    if tg and ta:
        names = {"short": "短文字", "medium": "中等长度的文字", "long": "长文字"}
        for k in ("short", "medium", "long"):
            g, a = tg["text"].get(k), ta["text"].get(k)
            if g and a:
                items.append((f"text-{k}", f"搜索：{names[k]}（每条{about_chars(a['chars_mean'])}），32 条一批", g["ms"], a["ms"],
                              per_item(power, f"eg2-text-gpu:text-{k}"), per_item(power, f"eg2-text-ane:text-{k}"),
                              "时间按一批 32 条算，用电按一条算"))
        if ta.get("ane_loaded_secs") is not None:
            loads.append(("搜索：文字", ta["ane_loaded_secs"]))
    sg, sa = load(os.path.join(run, "score", "gpu.json")), load(os.path.join(run, "score", "ane.json"))
    if sg and sa and not sa.get("skipped"):
        eg, ea = per_item(power, "score-gpu:score-session"), per_item(power, "score-ane:score-session")
        path = ", ".join(sa.get("paths") or {})
        fn = sa.get("ane_functions") or {}
        partial = ""
        if fn.get("total") and fn.get("loaded") != fn.get("total"):
            bits = [f"插件的 {fn['total']} 个函数只加载好 {fn['loaded']} 个"]
            if fn.get("failed"):
                bits.append(f"{len(fn['failed'])} 个在这台的神经引擎上编不过（{'、'.join(fn['failed'])}）")
            if fn.get("loading"):
                bits.append(f"1 个编了 {fn.get('loading_secs', 0) / 60:.0f} 分钟还没编完（{fn['loading']}）")
            partial = "，".join(bits) + "；量的时候用的是加载好的那几个（答复都走了插件）"
        items.append(("score-rerank", "输入法：给 16 个候选词排序", sg["rerank_ms_p50"], sa["rerank_ms_p50"], eg, ea,
                      "用电按打一个字算" + (f"。{partial}" if partial else "")))
        items.append(("score-predict", "输入法：联想下文（8 条，各 6 个字）", sg["predict_ms_p50"], sa["predict_ms_p50"], None, None, partial))
        vs = sa.get("vs_gpu") or {}
        if vs:
            quality.append(("输入法", f"排第一的候选和 GPU 一样：{same_of(vs.get('top1_same'), '次')}；联想的第一条一样：{same_of(vs.get('predict_first_same'), '次')}"))
        if sa.get("ane_loaded_secs") is not None:
            loads.append(("输入法", (sa["ane_loaded_secs"], "没编完：等了这么久，还有函数编不过或没编好") if partial else sa["ane_loaded_secs"]))
    for it, ld in llm_items(os.path.join(run, "llm")):
        items.append(it)
        if ld:
            loads.append(ld)
    idle = [r["watts_total"] for k, r in power.items() if k.startswith("idle:") and r.get("watts_total") is not None]
    return {"machine": m, "items": items, "quality": dict(quality), "loads": dict(loads), "notes": notes,
            "idle_w": (min(idle), max(idle)) if idle else None}


def llm_items(d: str) -> list:
    """<结果目录>/llm/ 里的文字生成：time-*.json（tools/ane/convert/time_package.py 量的神经引擎）、gpu-<模型>.json
    （luoke-engine bench --prompt-tokens 128）。神经引擎一步 = 各段 extend 加起来 + 输出层：只转了一段时按层数乘上去（推算）。"""
    if not os.path.isdir(d):
        return []
    times = [load(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith("time-") and f.endswith(".json")]
    out = []
    for f in sorted(os.listdir(d)):
        if not (f.startswith("gpu-") and f.endswith(".json")):
            continue
        g = load(os.path.join(d, f)) or {}
        model = (g.get("model") or {}).get("name") or f[4:-5]
        res, run = g.get("result") or {}, g.get("run") or {}
        seg = next((t for t in times if t and t.get("model") == model and (t.get("runtime") or {}).get("layers")), None)
        head = next((t for t in times if t and t.get("model") == model and (t.get("runtime") or {}).get("head")), None)
        if not (seg and head and res.get("prefill_tokens_per_second") and res.get("decode_tokens_per_second")):
            continue
        rt = seg["runtime"]
        a, b = rt["layers"]
        n = rt["n_layers"] / (b - a)
        est = n > 1
        size = "9B" if "9B" in model else "0.8B" if "0.8B" in model else model
        hc = head["calls"]["head_b1"]
        c8, c128 = seg["calls"].get("extend_t8"), seg["calls"].get("extend_t128")
        ok = lambda c: c and "error" not in c and "error" not in hc      # noqa: E731
        tail = f"（神经引擎为推算）" if est else ""
        how = (f"神经引擎只转了 {rt['n_layers']} 层里的 {b - a} 层，量出来乘 {n:g} 再加输出层" if est else "神经引擎：整个模型一次调用加输出层")
        prompt = run.get("prompt_tokens", 128)
        start = len(out)
        failed = [k for k, c in seg["calls"].items() if "error" in c] + (["head_b1"] if "error" in hc else [])
        plain = {"extend_t128": "读提示的那段", "extend_t8": "写一个 token 的那段", "head_b1": "输出层"}
        cant = f"神经引擎这边{'、'.join(plain.get(k, k) for k in failed)}在这台上编不过（{'、'.join(failed)}）" if failed else ""
        if c128:
            out.append(((f"gen-{size}-prefill", f"写一段话（{size}）：读 {prompt} 个 token 的提示{tail}",
                         prompt / res["prefill_tokens_per_second"] * 1000, n * c128["ms"] + hc["ms"] if ok(c128) else None, None, None,
                         how if ok(c128) else cant), None))
        if c8:
            out.append(((f"gen-{size}-decode", f"写一段话（{size}）：每写一个 token{tail}",
                         1000 / res["decode_tokens_per_second"], n * c8["ms"] + hc["ms"] if ok(c8) else None, None, None,
                         (how + "；神经引擎每一步按 8 个位置算（只有 1 个是真的：只算 1 个位置的版本在神经引擎上算错）") if ok(c8) else cant), None))
        if len(out) > start:             # 第一次加载记在这个模型的最后一行上（每段的权重不同，各要编一次）
            compile_secs = n * sum(c["load_secs"] for c in seg["calls"].values()) + hc["load_secs"]
            val = (compile_secs, f"{cant}（编到出错为止也算在里面）") if failed else compile_secs
            out[-1] = (out[-1][0], (f"写一段话（{size}）{'（推算）' if est else ''}", val))
    return out


def same_of(v, unit: str) -> str:
    """「314/340」→「340 段里 314 段」"""
    a, _, b = str(v).partition("/")
    return f"{b} {unit}里 {a} {unit}" if b else str(v)


def media_name(kind: str, size: int) -> str:
    if kind == "image":
        return {70: "一张图（低分辨率）", 280: "一张图（标准分辨率）", 560: "一张图（高分辨率）"}.get(size, f"一张图（预算 {size}）")
    secs = {128: "1.3 秒以内", 512: "1.3–5 秒", 1120: "5–11 秒"}.get(size, f"{size} 帧")
    return f"一段声音（{secs}）"


def about_chars(n: int) -> str:
    if n >= 10000:
        return f"约 {n / 10000:.0f} 万字"
    step = 10 if n < 100 else 100 if n < 1000 else 1000
    return f"约 {round(n / step) * step} 字"


def fmt_ms(v):
    if v is None:
        return "—"
    if v >= 1000:
        return f"{v / 1000:.1f} 秒"
    return f"{v:.0f} 毫秒" if v >= 10 else f"{v:.1f} 毫秒"


def fmt_j(v):
    if v is None:
        return "—"
    if v <= 0:
        return "量不准"      # 量的时候的功率不比空闲时高：空闲时机器上别的负载大
    return f"{v:.2f} 焦" if v >= 0.1 else f"{v * 1000:.0f} 毫焦"


def fmt_ratio(a, b):
    return f"{a / b:.2f} 倍" if a and b and a > 0 and b > 0 else "—"


def fmt_secs(v):
    if v is None:
        return "—"
    return f"{v:.0f} 秒" if v < 120 else f"{v / 60:.1f} 分钟"


def who(m: dict) -> str:
    return f"{m.get('chip', '?')} {m.get('memory_gb', '?')} GB"


def ratio_chart(title: str, sub: str, rows: list, machines: list, hints=("← 神经引擎好", "GPU 好 →"), lo=0.1, hi=10.0) -> str:
    """rows: [(名字, [每台的比值或 None])]。横轴对数，1 处一条线；左边是神经引擎好。"""
    W, left, right, top, rowh = 780, 300, 24, 34, 30
    H = top + rowh * len(rows) + 30
    x0, x1 = left, W - right

    def X(v):
        v = min(max(v, lo), hi)
        return x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0)

    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10) if lo <= t <= hi]
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}" class="chart">']
    for t in ticks:
        cls = "axis-one" if t == 1 else "grid"
        out.append(f'<line class="{cls}" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 8}" y2="{H - 26}"/>')
        out.append(f'<text class="tick" x="{X(t):.1f}" y="{H - 10}" text-anchor="middle">{t:g} 倍</text>')
    out.append(f'<text class="hint" x="{X(1) - 8:.1f}" y="{top - 16}" text-anchor="end">{esc(hints[0])}</text>')
    out.append(f'<text class="hint" x="{X(1) + 8:.1f}" y="{top - 16}">{esc(hints[1])}</text>')
    for i, (name, vals) in enumerate(rows):
        y = top + rowh * i + rowh / 2
        out.append(f'<text class="row" x="{left - 12}" y="{y + 4:.1f}" text-anchor="end">{esc(name)}</text>')
        out.append(f'<line class="rowline" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>')
        for j, v in enumerate(vals):
            if v is None:
                continue
            dy = (j - (len(machines) - 1) / 2) * 7
            tip = f"{name} · {machines[j]}：{v:.2f} 倍"
            out.append(f'<circle class="dot s{j + 1}" cx="{X(v):.1f}" cy="{y + dy:.1f}" r="5" data-tip="{esc(tip)}"><title>{esc(tip)}</title></circle>')
    out.append("</svg>")
    legend = "".join(f'<span class="key"><i class="sw s{j + 1}"></i>{esc(n)}</span>' for j, n in enumerate(machines))
    return f'<figure><figcaption><b>{esc(title)}</b><span>{esc(sub)}</span></figcaption><div class="legend">{legend}</div>{"".join(out)}</figure>'


def page(runs: list, conclusions: list, notes: dict | None = None, machine_notes: dict | None = None) -> str:
    notes = notes or {}
    machine_notes = machine_notes or {}
    names = [n for n, _ in runs]
    data = [d for _, d in runs]
    keys, label = [], {}
    for d in data:
        for it in d["items"]:
            if it[0] not in label:
                keys.append(it[0])
                label[it[0]] = it[1]
    by = [{it[0]: it for it in d["items"]} for d in data]

    def col(i, k, idx):
        it = by[i].get(k)
        return it[idx] if it else None

    time_rows = [(label[k], [(col(i, k, 3) / col(i, k, 2)) if col(i, k, 2) and col(i, k, 3) else None for i in range(len(data))]) for k in keys]
    energy_rows = [(label[k], [(col(i, k, 5) / col(i, k, 4)) if (col(i, k, 4) or 0) > 0 and (col(i, k, 5) or 0) > 0 else None for i in range(len(data))])
                   for k in keys if any(col(i, k, 4) for i in range(len(data)))]

    head = "".join(f'<th colspan="3" class="grp">{esc(n)}</th>' for n in names)
    sub = "".join("<th>GPU</th><th>神经引擎</th><th>神经引擎是 GPU 的</th>" for _ in names)
    t_body = "".join(
        f"<tr><th scope='row'>{esc(label[k])}</th>"
        + "".join(f"<td>{fmt_ms(col(i, k, 2))}</td><td>{fmt_ms(col(i, k, 3))}</td><td class='r'>{fmt_ratio(col(i, k, 3), col(i, k, 2))}</td>"
                  for i in range(len(data))) + "</tr>" for k in keys)
    e_body = "".join(
        f"<tr><th scope='row'>{esc(label[k])}</th>"
        + "".join(f"<td>{fmt_j(col(i, k, 4))}</td><td>{fmt_j(col(i, k, 5))}</td><td class='r'>{fmt_ratio(col(i, k, 5), col(i, k, 4))}</td>"
                  for i in range(len(data))) + "</tr>" for k in keys if any(col(i, k, 4) for i in range(len(data))))
    n_body = "".join(f"<tr><th scope='row'>{esc(label[k])}</th>" + "".join(f"<td class='note'>{esc(col(i, k, 6) or '')}</td>" for i in range(len(data))) + "</tr>"
                     for k in keys)
    q_keys = list(dict.fromkeys(k for d in data for k in d["quality"]))
    q_body = "".join(f"<tr><th scope='row'>{esc(k)}</th>" + "".join(f"<td class='note'>{esc(d['quality'].get(k, '—'))}</td>" for d in data) + "</tr>" for k in q_keys)
    l_keys = list(dict.fromkeys(k for d in data for k in d["loads"]))
    def load_cell(n, d, k):
        v = d["loads"].get(k)
        own = None
        if isinstance(v, tuple):
            v, own = v
        note = notes.get((n, k)) or own
        return f"<td>{fmt_secs(v)}" + (f"<br><small>{esc(note)}</small>" if note else "") + "</td>"

    l_body = "".join(f"<tr><th scope='row'>{esc(k)}</th>" + "".join(load_cell(n, d, k) for n, d in zip(names, data)) + "</tr>" for k in l_keys)
    mach = "".join(
        f"<li><b>{esc(n)}</b>：GPU {d['machine'].get('gpu_cores') or '?'} 核，CPU {d['machine'].get('cpu_p', '?')} 个性能核加 {d['machine'].get('cpu_e', '?')} 个能效核，"
        f"macOS {esc(d['machine'].get('macos', '?'))}"
        + (f"；闲着时整颗芯片耗电 {d['idle_w'][0]:.1f}–{d['idle_w'][1]:.1f} 瓦" if d["idle_w"] else "")
        + (f"；这几项等机器安静等到了上限，照样量了：{esc('、'.join(x['label'] for x in d['notes'] if x.get('not_quiet')))}" if any(x.get("not_quiet") for x in d["notes"]) else "")
        + (f"。{esc(machine_notes[n])}" if n in machine_notes else "")
        + "</li>" for n, d in zip(names, data))
    commit = (data[0]["machine"].get("bundle") or {}).get("commit", "")[:7]
    concl = ("<section><h2>先说结论</h2>" + "".join(f"<p>{c}</p>" for c in conclusions) + "</section>") if conclusions else ""
    return f"""<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>神经引擎还是 GPU</title><style>
:root {{ color-scheme: light; --bg: #fcfcfb; --ink: #0b0b0b; --ink2: #52514e; --ink3: #8a8983; --rule: #e4e2dd; --grid: #ecebe7; --s1: #2a78d6; --s2: #eb6834; --card: #f5f4f1; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme: dark; --bg: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --ink3: #8f8e86; --rule: #34332f; --grid: #2a2927; --s1: #3987e5; --s2: #d95926; --card: #222220; }} }}
:root[data-theme="dark"] {{ color-scheme: dark; --bg: #1a1a19; --ink: #f0efec; --ink2: #c3c2b7; --ink3: #8f8e86; --rule: #34332f; --grid: #2a2927; --s1: #3987e5; --s2: #d95926; --card: #222220; }}
body {{ margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.65 -apple-system, "PingFang SC", "Hiragino Sans GB", sans-serif; }}
main {{ max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }}
h1 {{ font-size: 26px; margin: 0 0 4px; }} h2 {{ font-size: 19px; margin: 40px 0 10px; }}
.lede {{ color: var(--ink2); margin: 0 0 8px; }}
section > p {{ margin: 0 0 10px; }}
figure {{ margin: 20px 0 8px; background: var(--card); border-radius: 10px; padding: 14px 14px 6px; }}
figcaption b {{ display: block; font-size: 15px; }} figcaption span {{ color: var(--ink2); font-size: 13px; }}
.legend {{ display: flex; gap: 16px; font-size: 13px; color: var(--ink2); margin: 6px 0 0; }}
.key {{ display: inline-flex; align-items: center; gap: 6px; }} .sw {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
.sw.s1, .dot.s1 {{ background: var(--s1); fill: var(--s1); }} .sw.s2, .dot.s2 {{ background: var(--s2); fill: var(--s2); }}
.dot {{ stroke: var(--card); stroke-width: 2; cursor: default; }}
.chart {{ width: 100%; height: auto; display: block; }}
.chart text {{ fill: var(--ink2); font-size: 12px; }} .chart .row {{ fill: var(--ink); font-size: 13px; }} .chart .hint {{ fill: var(--ink3); }}
.grid {{ stroke: var(--grid); }} .axis-one {{ stroke: var(--ink3); stroke-width: 1.5; }} .rowline {{ stroke: var(--grid); stroke-dasharray: 2 3; }}
.scroll {{ overflow-x: auto; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; margin: 8px 0; }}
th, td {{ border-bottom: 1px solid var(--rule); padding: 6px 8px; text-align: right; white-space: nowrap; vertical-align: top; }}
th[scope=row] {{ text-align: left; font-weight: 500; }} thead th {{ color: var(--ink2); font-weight: 500; }} th.grp {{ text-align: center; color: var(--ink); }}
td.r {{ font-weight: 600; }} .note-p {{ color: var(--ink2); margin: 0 0 4px; font-size: 14px; }} td.note {{ text-align: left; white-space: normal; color: var(--ink2); min-width: 220px; }}
small {{ color: var(--ink3); font-size: 12px; }}
ul {{ padding-left: 20px; }} li {{ margin: 4px 0; }} code {{ font-size: 13px; }}
#tip {{ position: fixed; pointer-events: none; background: var(--ink); color: var(--bg); font-size: 12px; padding: 4px 8px; border-radius: 6px; opacity: 0; transition: opacity .1s; }}
</style></head><body><main>
<h1>神经引擎和 GPU：哪个快，哪个省电</h1>
<p class="lede">在 {esc('、'.join(names))} 两台 Mac 上实测。螺壳里有几样 AI 的活，既能交给 GPU（显卡）做，也能交给神经引擎（Apple 芯片里专门跑 AI 的那一块）。每样活两边各做一遍，看谁快、谁省电、做出来的结果一不一样。</p>
{concl}
<h2>这几样活是什么</h2>
<ul>
<li><b>语音转文字</b>：语音输入时把一段话变成字。用 Qwen3-ASR 模型：1.7B 给内存大的 Mac，0.6B 是给 16 GB 内存的 Mac 的小模型。测试用的是 340 段真人说话。</li>
<li><b>搜索</b>：把文字、图片、声音各变成一串数字，搜的时候靠它找意思相近的内容。用 EmbeddingGemma 2 模型。图片按分辨率分两档：低分辨率（预算 70 个 token）和标准分辨率（预算 280 个 token），标准分辨率看得更细、也更费事。</li>
<li><b>输入法</b>：打字时给候选词排序、联想后面的字。用 Qwen3.5-0.8B 模型。</li>
<li><b>写一段话</b>：模型一个 token 一个 token 地往外写（一个 token 大约一个汉字），先要把提示读一遍。比 Qwen3.5-9B（邮件助手用的）和 0.8B。神经引擎上没有现成的版本，这次专门转了来量：0.8B 整个转；9B 太大，只转了 32 层里的 4 层，量出来乘 8 再加上输出层，所以 9B 神经引擎那一栏是推算的。</li>
</ul>
<h2>一眼看</h2>
{ratio_chart("谁更快：神经引擎花的时间是 GPU 的几倍", "1 倍是一样快；0.5 倍是神经引擎只用一半时间；5 倍是要花 5 倍时间。", time_rows, names, ("← 神经引擎更快", "GPU 更快 →"))}
{ratio_chart("谁更省电：神经引擎用的电是 GPU 的几倍", "0.2 倍是只用 GPU 五分之一的电。只算干活时比闲着多用的那部分电。", energy_rows, names, ("← 神经引擎更省电", "GPU 更省电 →"))}
<h2>每样活要多久</h2>
<p class="note-p">取中间值：一半比它快，一半比它慢。</p>
<div class="scroll"><table><thead><tr><th></th>{head}</tr><tr><th></th>{sub}</tr></thead><tbody>{t_body}</tbody></table></div>
<h2>每样活用多少电</h2>
<p class="note-p">「焦」是能量单位，1 瓦的东西开 1 秒用 1 焦。这里只算干活时比闲着多用的电。</p>
<div class="scroll"><table><thead><tr><th></th>{head}</tr><tr><th></th>{sub}</tr></thead><tbody>{e_body}</tbody></table></div>
<h2>补充说明</h2>
<div class="scroll"><table><thead><tr><th></th>{''.join(f'<th class="grp">{esc(n)}</th>' for n in names)}</tr></thead><tbody>{n_body}</tbody></table></div>
<h2>做出来的结果一样吗</h2>
<p class="note-p">神经引擎算数的精度比 GPU 低一点，结果会有细微差别。</p>
<div class="scroll"><table><thead><tr><th></th>{''.join(f'<th class="grp">{esc(n)}</th>' for n in names)}</tr></thead><tbody>{q_body}</tbody></table></div>
<h2>第一次用要等多久</h2>
<p class="note-p">每台 Mac 第一次用某个模型时，系统要先把它「编译」成这台机器的神经引擎能跑的样子。只做这一次，以后几秒就加载好。螺壳里的搜索文字和输入法在编译期间照常用 GPU，用户感觉不到，只是这段时间省不了电。</p>
<div class="scroll"><table><thead><tr><th></th>{''.join(f'<th class="grp">{esc(n)}</th>' for n in names)}</tr></thead><tbody>{l_body}</tbody></table></div>
<h2>怎么量的</h2>
<ul>{mach}
<li>两台用的是同一份测试包（代码 {esc(commit)}）和同样版本的软件，每样活各跑一遍。</li></ul>
</main><div id="tip" role="tooltip"></div>
<script>
const tip = document.getElementById("tip");
document.querySelectorAll(".dot").forEach(d => {{
  d.addEventListener("mouseenter", () => {{ tip.textContent = d.dataset.tip; tip.style.opacity = 1; }});
  d.addEventListener("mousemove", e => {{ tip.style.left = (e.clientX + 12) + "px"; tip.style.top = (e.clientY + 12) + "px"; }});
  d.addEventListener("mouseleave", () => {{ tip.style.opacity = 0; }});
}});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--conclusions")
    ap.add_argument("--note", action="append", default=[], help="<名字>|<项>=<说明>")
    ap.add_argument("--machine-note", action="append", default=[], help="<名字>=<说明>：「怎么量的」里这台机器后面加一句")
    ap.add_argument("runs", nargs="+", help="<名字>=<结果目录>")
    a = ap.parse_args()
    runs = []
    for r in a.runs:
        name, d = r.split("=", 1)
        runs.append((name, collect(d)))
    conclusions = load(a.conclusions, []) if a.conclusions else []
    notes = {}
    for n in a.note:
        who_item, text = n.split("=", 1)
        name, item = who_item.split("|", 1)
        notes[(name, item)] = text
    machine_notes = dict(n.split("=", 1) for n in a.machine_note)
    open(a.out, "w", encoding="utf-8").write(page(runs, conclusions, notes, machine_notes))
    print(a.out)


if __name__ == "__main__":
    main()
