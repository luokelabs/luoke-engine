"""把 trial.sh run 的结果目录生成一页 HTML（只用标准库，自带样式和图，不连网）。结论按数字自动写，哪台机器都一样。

    python3 report.py --run <结果目录> --out <结果目录>/report.html
"""
from __future__ import annotations

import argparse
import html
import json
import os
import statistics

GROUP_NAMES = {"cpu": "CPU", "gpu": "GPU", "ane": "神经引擎", "mem": "内存"}
SLOT = {"gpu": 1, "ane": 2, "cpu": 4}            # 一种跑法在每张图里同一个颜色
RUN_NAMES = {"gpu": "GPU · MLX（引擎现在的做法）", "ane": "神经引擎 · Core ML", "cpu": "CPU · Core ML（多线程）"}


def esc(s) -> str:
    return html.escape(str(s))


def load(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def fmt_ms(v) -> str:
    if v is None:
        return "—"
    if v >= 10000:
        return f"{v / 1000:,.0f} s"
    if v >= 1000:
        return f"{v / 1000:.2f} s"
    return f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"


def fmt_j(v) -> str:
    if v is None:
        return "—"
    if abs(v) >= 10:
        return f"{v:.1f} J"
    if abs(v) >= 1:
        return f"{v:.2f} J"
    return f"{v * 1000:.0f} mJ" if abs(v) >= 0.01 else f"{v * 1000:.1f} mJ"


def ratio_txt(a, b) -> str:
    if not a or not b:
        return "—"
    return f"{a / b:.2f}×"


def bar_chart(rows, unit_fmt, title_id, ref=None, ref_label="") -> str:
    """横向条形图（从 0 起的线性刻度）：rows = [(名字, 数值, 悬停说明, 颜色槽)]"""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return "<p class='note'>没有数。</p>"
    w, label_w, row_h, gap = 640, 230, 24, 10
    vmax = max([r[1] for r in rows] + ([ref] if ref else [])) or 1
    plot_w = w - label_w - 80
    h = len(rows) * (row_h + gap) + 6 + (16 if ref else 0)
    out = [f'<div class="scroll"><svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-labelledby="{title_id}" preserveAspectRatio="xMinYMin meet">']
    ref_x = label_w + ref / vmax * plot_w if ref else None
    if ref:
        out.append(f'<line class="ref" x1="{ref_x:.1f}" x2="{ref_x:.1f}" y1="0" y2="{h - 16}"/>'
                   f'<text class="reflab" x="{ref_x:.1f}" y="{h - 3}" text-anchor="middle">{esc(ref_label)}</text>')
    for i, (name, v, tip, slot) in enumerate(rows):
        y = i * (row_h + gap) + 3
        bw = max(3, v / vmax * plot_w)
        vx = label_w + bw + 8
        if ref_x is not None and vx < ref_x + 6 and label_w + bw < ref_x:
            vx = ref_x + 6
        out.append(f'<g class="bar-row"><title>{esc(name)}：{esc(unit_fmt(v))}{("；" + esc(tip)) if tip else ""}</title>'
                   f'<rect class="hit" x="0" y="{y - 3}" width="{w}" height="{row_h + 6}"/>'
                   f'<text class="lab" x="{label_w - 10}" y="{y + row_h / 2 + 5}" text-anchor="end">{esc(name)}</text>'
                   f'<rect class="bar s{slot}" x="{label_w}" y="{y}" width="{bw:.1f}" height="{row_h}" rx="4"/>'
                   f'<text class="val" x="{vx:.1f}" y="{y + row_h / 2 + 5}">{esc(unit_fmt(v))}</text></g>')
    out.append("</svg></div>")
    return "".join(out)


def power_rows(run):
    rows = load(os.path.join(run, "power-summary.json"), []) or []
    return {r["label"]: r for r in rows}


def extra_j(p):
    """扣掉空闲以后每条多用的能量：总的、按部分（内存 = DRAM + 内存控制）"""
    if not p or "extra_joules_per_item" not in p:
        return None, {}
    e = p["extra_joules_per_item"]
    parts = {"cpu": e.get("cpu", 0), "gpu": e.get("gpu", 0), "ane": e.get("ane", 0), "mem": e.get("dram", 0) + e.get("memctl", 0)}
    return p["extra_joules_per_item_total"], parts


def power_table(power) -> str:
    rows = []
    for label, p in power.items():
        if label.startswith("idle:"):
            continue
        tot, parts = extra_j(p)
        w = p.get("watts", {})
        iw = p.get("idle_watts", {})
        mem = lambda d: d.get("dram", 0) + d.get("memctl", 0)
        rows.append(f"<tr><th scope='row'>{esc(label)}</th><td>{p['secs']:.0f} s</td><td>{p['items']}</td>"
                    f"<td>{p.get('watts_total', 0):.1f} W</td><td>{p.get('idle_watts_total', 0):.1f} W</td>"
                    f"<td>{w.get('cpu', 0) - iw.get('cpu', 0):.1f}</td><td>{w.get('gpu', 0) - iw.get('gpu', 0):.1f}</td>"
                    f"<td>{w.get('ane', 0) - iw.get('ane', 0):.2f}</td><td>{mem(w) - mem(iw):.1f}</td>"
                    f"<td><strong>{fmt_j(tot)}</strong></td></tr>")
    if not rows:
        return "<p class='note'>没有功耗的数（lk-power 没起来，或者没打标记）。</p>"
    return ("<div class='scroll'><table><thead><tr><th>哪一段</th><th>时长</th><th>条数</th><th>平均功率</th><th>之前空闲</th>"
            "<th>CPU 多出 W</th><th>GPU 多出 W</th><th>神经引擎 多出 W</th><th>内存 多出 W</th><th>每条多用</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def asr_section(run, power, concl) -> str:
    base = os.path.join(run, "asr")
    if not os.path.isdir(base):
        return ""
    parts = []
    for name in sorted(os.listdir(base)):
        d = os.path.join(base, name)
        summ = {r["name"]: r for r in load(os.path.join(d, "summary.json"), []) or []}
        if not summ:
            continue
        micro = {u: load(os.path.join(d, f"micro-{u}.json"), {}) for u in ("ane", "cpu")}
        loads = {k: load(os.path.join(d, f"{k}.jsonl.load.json"), {}) for k in ("gpu", "ane", "cpu")}
        energy = {k: extra_j(power.get(f"asr-{k}@{name}:utt")) for k in ("gpu", "ane", "cpu")}
        rows = []
        for k in ("gpu", "ane", "cpu"):
            r = summ.get(k)
            if not r:
                continue
            full = r["n"] == max(x["n"] for x in summ.values())
            cer = "—" if r["cer"] is None or not full else f"{r['cer'] * 100:.2f}%"
            ld = loads.get(k) or {}
            if "load_secs" in ld:
                ld_txt = " + ".join(f"{ {'encoder': '编码器', 'decoder': '解码器'}.get(a, a)} {v:.1f} s" for a, v in ld["load_secs"].items())
            elif "ready_secs" in ld:
                ld_txt = f"{ld['ready_secs']:.1f} s"
            else:
                ld_txt = "—"
            rows.append(f"<tr><th scope='row'>{esc(RUN_NAMES[k])}</th><td>{r['n']}</td><td>{cer}</td>"
                        f"<td>{esc(r['same_chars_as_base'])}</td><td>{fmt_ms(r['ms_p50'])}</td><td>{fmt_ms(r['ms_p90'])}</td>"
                        f"<td>{r['rtf_p50']:.3f}</td><td>{fmt_ms(r.get('encode_ms_p50'))}</td><td>{fmt_ms(r.get('prefill_ms_p50'))}</td>"
                        f"<td>{fmt_ms(r.get('decode_ms_per_token_p50'))}</td><td><strong>{fmt_j(energy[k][0])}</strong></td>"
                        f"<td class='wrap'>{esc(ld_txt)}</td></tr>")
        lat = [(RUN_NAMES[k], summ[k]["ms_p50"], f"{summ[k]['n']} 条", SLOT[k]) for k in ("gpu", "ane", "cpu") if k in summ]
        en = [(RUN_NAMES[k], energy[k][0], "", SLOT[k]) for k in ("gpu", "ane", "cpu") if energy[k][0] is not None]
        mrows = []
        for key, label in (("encode_window", "编码器：一个 8 秒的窗口"), ("prefill", "解码器：读提示，一次 128 个位置"), ("per_token_ms", "解码器：出一个字（各段 + 输出层）")):
            cells = []
            for u in ("ane", "cpu"):
                v = micro.get(u, {}).get(key)
                if isinstance(v, dict):
                    v = v.get("p50", v.get("p50_sum_of_chunks"))
                cells.append(f"<td>{fmt_ms(v)}</td>")
            mrows.append(f"<tr><th scope='row'>{esc(label)}</th>{''.join(cells)}</tr>")
        g, a, c = summ.get("gpu"), summ.get("ane"), summ.get("cpu")
        if g and a:
            eg, ea = energy["gpu"][0], energy["ane"][0]
            line = (f"<strong>转写 {esc(name)}</strong>：神经引擎每条中位 {fmt_ms(a['ms_p50'])}，GPU {fmt_ms(g['ms_p50'])}"
                    f"（神经引擎用时是 GPU 的 {ratio_txt(a['ms_p50'], g['ms_p50'])}）")
            if eg and ea:
                line += f"；每条多用的能量神经引擎 {fmt_j(ea)}、GPU {fmt_j(eg)}（神经引擎是 GPU 的 {ratio_txt(ea, eg)}）"
            line += (f"；和 GPU 写出的字相同 {esc(a['same_chars_as_base'])}，"
                     f"字错误率 {a['cer'] * 100:.2f}% 对 {g['cer'] * 100:.2f}%。" if a.get("cer") is not None and g.get("cer") is not None else "。")
            if a.get("encode_ms_p50") and g.get("encode_ms_p50"):
                line += f"只看听声音：神经引擎 {fmt_ms(a['encode_ms_p50'])}，GPU {fmt_ms(g['encode_ms_p50'])}。"
            concl.append(line)
        if c and g:
            concl.append(f"<strong>转写放 CPU（Core ML）</strong>：每条中位 {fmt_ms(c['ms_p50'])}（前 {c['n']} 条），每条多用 {fmt_j(energy['cpu'][0])}。")
        parts.append(f"""<h3>{esc(name)}</h3>
<div class="scroll"><table>
<thead><tr><th>跑法</th><th>条数</th><th>字错误率</th><th>和 GPU 字相同</th><th>每条 中位</th><th>每条 p90</th><th>实时率</th><th>听声音</th><th>读提示</th><th>每个字</th><th>每条多用能量</th><th>加载</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="cap">字错误率按去掉标点、空白算，只算有参考答案的；只跑了一部分的那行不列。每条多用能量 = 这一段的平均功率扣掉之前空闲的功率，乘时长、除以条数（CPU、GPU、神经引擎、内存都算上）。加载是神经引擎第一次编译（或系统缓存住以后）的秒数，GPU 那行是引擎起来到就绪。</p>
<h4 id="asr-lat-{esc(name)}">每条用时（中位）</h4>{bar_chart(lat, fmt_ms, "asr-lat-" + esc(name))}
<h4 id="asr-en-{esc(name)}">每条多用的能量</h4>{bar_chart(en, fmt_j, "asr-en-" + esc(name))}
<h4>只量一次调用</h4>
<div class="scroll"><table><thead><tr><th>同一个 Core ML 包</th><th>神经引擎</th><th>CPU</th></tr></thead><tbody>{''.join(mrows)}</tbody></table></div>""")
    if not parts:
        return ""
    return "<h2>语音转写（Qwen3-ASR）</h2><p>真人语音逐条转写（luoke-bench 的语音集），三种跑法依次跑、不同时跑。</p>" + "".join(parts)


def eg2_section(run, power, concl) -> str:
    d = os.path.join(run, "eg2")
    ane = load(os.path.join(d, "media-ane.json"))
    gpu = load(os.path.join(d, "media-gpu.json"))
    chk = load(os.path.join(d, "check-ane.json"))
    tg, ta = load(os.path.join(d, "text-gpu.json")), load(os.path.join(d, "text-ane.json"))
    if not (ane or gpu or tg or ta):
        return ""
    out = ["<h2>EmbeddingGemma 2</h2>"]
    if ane and gpu:
        cos = {c["name"]: c.get("cos_vs_mlx") for c in (chk or {}).get("cases", [])}
        gmap = {c["name"]: c for c in gpu["cases"]}
        groups: dict = {}
        for c in ane["cases"]:
            if c["name"] in gmap:
                groups.setdefault(f"{c['kind']}-{c['size']}", []).append((c, gmap[c["name"]]))
        rows, ratio_rows = [], []
        for g, pairs in sorted(groups.items(), key=lambda kv: (kv[0].split("-")[0], int(kv[0].split("-")[1]))):
            kind, size = g.split("-")
            label = f"图片，预算 {size}" if kind == "image" else f"声音，{size} 帧那档"
            ta_ = statistics.median(p[0]["total_ms"] for p in pairs)
            tg_ = statistics.median(p[1]["total_ms"] for p in pairs)
            ea, _ = extra_j(power.get(f"eg2-media-ane:{g}"))
            eg, _ = extra_j(power.get(f"eg2-media-gpu:{g}"))
            cmin = min((cos.get(p[0]["name"]) for p in pairs if cos.get(p[0]["name"]) is not None), default=None)
            rows.append(f"<tr><th scope='row'>{esc(label)}<div class='note'>{len(pairs)} 个例子</div></th>"
                        f"<td>{fmt_ms(ta_)}</td><td>{fmt_ms(tg_)}</td><td><strong>{ratio_txt(ta_, tg_)}</strong></td>"
                        f"<td>{fmt_j(ea)}</td><td>{fmt_j(eg)}</td><td><strong>{ratio_txt(ea, eg)}</strong></td>"
                        f"<td>{'—' if cmin is None else f'{cmin:.5f}'}</td></tr>")
            ratio_rows.append((label, ta_ / tg_ if tg_ else None, f"神经引擎 {fmt_ms(ta_)}，GPU {fmt_ms(tg_)}", 2))
            concl.append(f"<strong>EmbeddingGemma 2 {esc(label)}</strong>：神经引擎用时是 GPU 的 {ratio_txt(ta_, tg_)}"
                         + (f"，能量是 GPU 的 {ratio_txt(ea, eg)}" if ea and eg else "") + "。")
        out.append(f"""<h3>图片、声音（编码器 + 文字部分，不含解码和预处理）</h3>
<h4 id="eg2-ratio">神经引擎用时是 GPU 的几倍</h4><p class="cap">1 以下是神经引擎快。同一档的几个例子取中间的那个。</p>
{bar_chart(ratio_rows, lambda v: f"{v:.2f}×", "eg2-ratio", ref=1.0, ref_label="一样快")}
<div class="scroll"><table><thead><tr><th>输入</th><th>神经引擎</th><th>GPU（MLX）</th><th>用时之比</th><th>神经引擎 每条多用</th><th>GPU 每条多用</th><th>能量之比</th><th>余弦（最低）</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="cap">余弦是神经引擎算出的向量和存好的 MLX 向量比。GPU 那边是 Python + mlx-vlm（和引擎同一套 MLX 核），神经引擎那边是 Python + Core ML，两边输入都是存好的预处理结果。</p>""")
    if tg and ta:
        rows = []
        for k, label in (("short", "短（平均 73 字）"), ("medium", "中（平均 201 字）"), ("long", "长（截到 2048 个 token）")):
            g, a = tg["text"].get(k), ta["text"].get(k)
            if not (g and a):
                continue
            eg, _ = extra_j(power.get(f"eg2-text-gpu:text-{k}"))
            ea, _ = extra_j(power.get(f"eg2-text-ane:text-{k}"))
            rows.append(f"<tr><th scope='row'>{esc(label)}</th><td>{g['per_sec']:.1f}</td><td>{a['per_sec']:.1f}</td>"
                        f"<td><strong>{g['per_sec'] / a['per_sec']:.2f}×</strong></td><td>{fmt_j(ea)}</td><td>{fmt_j(eg)}</td>"
                        f"<td><strong>{ratio_txt(ea, eg)}</strong></td></tr>")
            concl.append(f"<strong>EmbeddingGemma 2 文字，{esc(label)}</strong>：GPU 快 {g['per_sec'] / a['per_sec']:.2f} 倍"
                         + (f"，神经引擎每条的能量是 GPU 的 {ratio_txt(ea, eg)}" if ea and eg else "") + "。")
        out.append(f"""<h3>文字（引擎的 embed-worker，32 条一批）</h3>
<div class="scroll"><table><thead><tr><th>文字</th><th>GPU 条/秒</th><th>神经引擎 条/秒</th><th>GPU 快几倍</th><th>神经引擎 每条多用</th><th>GPU 每条多用</th><th>能量之比</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="cap">神经引擎那行是引擎加载现成的插件（ane-embeddinggemma2）；插件从起进程到各档都加载好用了 {ta.get('ane_loaded_secs', '—')} 秒（含第一次为神经引擎编译）。</p>""")
    loads = (chk or {}).get("load_secs") or (ane or {}).get("load_secs") or {}
    if loads:
        out.append("<p class='note'>神经引擎各档第一次加载（含编译）：" + "，".join(f"{esc(k)} {v} s" for k, v in loads.items()) + "。</p>")
    return "".join(out)


def score_section(run, power, concl) -> str:
    d = os.path.join(run, "score")
    g, a = load(os.path.join(d, "gpu.json")), load(os.path.join(d, "ane.json"))
    if not (g or a):
        return ""
    out = ["<h2>输入法打分（Qwen3.5-0.8B）</h2><p>引擎的 score-worker，合成的打字过程：一句话一两个字往前打，每打一步给 16 个候选重排，"
           "每 3 步做一次联想（8 条、往后 6 个 token）。GPU 那次是引擎现在的做法（MLX），神经引擎那次是引擎加载插件（ane-qwen35-scorer）。</p>"]
    if a and a.get("skipped"):
        out.append(f"<p class='warn'>神经引擎没用上，只量了 GPU：{esc(a['skipped'])}</p>")
        a = None
    eg, _ = extra_j(power.get("score-gpu:score-session"))
    ea, _ = extra_j(power.get("score-ane:score-session"))
    rows = []
    for key, label in (("rerank", "重排 16 个候选"), ("predict", "联想 8 条 × 6 个 token")):
        gp50, ap50 = (g or {}).get(f"{key}_ms_p50"), (a or {}).get(f"{key}_ms_p50")
        rows.append(f"<tr><th scope='row'>{esc(label)}</th><td>{fmt_ms(gp50)}</td><td>{fmt_ms((g or {}).get(f'{key}_ms_p90'))}</td>"
                    f"<td>{fmt_ms(ap50)}</td><td>{fmt_ms((a or {}).get(f'{key}_ms_p90'))}</td><td><strong>{ratio_txt(ap50, gp50)}</strong></td></tr>")
        if gp50 and ap50:
            concl.append(f"<strong>输入法打分 0.8B，{esc(label)}</strong>：神经引擎用时（中位）是 GPU 的 {ratio_txt(ap50, gp50)}"
                         + (f"；整段打字每一步的能量是 GPU 的 {ratio_txt(ea, eg)}" if key == "rerank" and ea and eg else "") + "。")
    out.append(f"""<div class="scroll"><table><thead><tr><th>请求</th><th>GPU 中位</th><th>GPU p90</th><th>神经引擎 中位</th><th>神经引擎 p90</th><th>用时之比</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>""")
    if eg or ea:
        out.append(f"<p>整段打字反复跑、量能量：每打一步（重排一次，外加三分之一次联想）GPU 多用 {fmt_j(eg)}，神经引擎多用 {fmt_j(ea)}，"
                   f"之比 <strong>{ratio_txt(ea, eg)}</strong>。</p>")
    vs = (a or {}).get("vs_gpu")
    if vs:
        out.append(f"<p>结果和 GPU 比：重排第一名一样的 {esc(vs['top1_same'])}，log 概率差平均 {vs['lp_absdiff_mean']}、最大 {vs['lp_absdiff_max']}；"
                   f"联想第一条一样的 {esc(vs['predict_first_same'])}。</p>")
    if a:
        paths = "，".join(f"{esc(k)} {v} 次" for k, v in (a.get("paths") or {}).items())
        out.append(f"<p class='cap'>神经引擎那次的请求走的路径：{paths}（插件名的是神经引擎，别的是退回 GPU）。"
                   f"插件从起进程到各函数都加载好用了 {a.get('ane_loaded_secs', '—')} 秒（含第一次为神经引擎编译）。"
                   f"每段打字 {a.get('steps', '—')} 步，先预热一遍，再量 3 遍。</p>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = a.run
    m = load(os.path.join(run, "machine.json"), {}) or {}
    power = power_rows(run)
    concl: list = []
    asr = asr_section(run, power, concl)
    eg2 = eg2_section(run, power, concl)
    score = score_section(run, power, concl)
    notes = [json.loads(l) for l in open(os.path.join(run, "notes.jsonl"))] if os.path.exists(os.path.join(run, "notes.jsonl")) else []
    noisy = [n["label"] for n in notes if n.get("not_quiet")]
    idle = [p for l, p in power.items() if l.startswith("idle:")]
    idle_txt = ""
    if idle:
        tot = [p["watts_total"] for p in idle]
        idle_txt = f"各组之前的空闲功率 {min(tot):.1f}–{max(tot):.1f} W（CPU + GPU + 神经引擎 + 内存）。"
    machine = (f"{esc(m.get('chip', '?'))} · {m.get('memory_gb', '?')} GB · CPU {m.get('cpu_p', '?')} 大核 + {m.get('cpu_e', '?')} 小核 · "
               f"GPU {m.get('gpu_cores') or '?'} 核 · macOS {esc(m.get('macos', '?'))}（{esc(m.get('model', ''))}）")
    bundle = m.get("bundle") or {}
    page = TEMPLATE.format(
        machine=machine,
        bundle=esc(f"测试包 {str(bundle.get('commit', ''))[:7]}，{bundle.get('created', '')} 准备") if bundle else "",
        conclusion="<ul>" + "".join(f"<li>{c}</li>" for c in concl) + "</ul>" if concl else "<p>没有结果。</p>",
        battery="<p class='warn'>量的时候在用电池：功率、用时都可能和插电时不同。</p>" if m.get("on_battery") else "",
        noisy=("<p class='warn'>这几组开始前一直等不到机器安静，照量了，数可能偏：" + "、".join(esc(x) for x in noisy) + "。</p>") if noisy else "",
        asr=asr, eg2=eg2, score=score, power=power_table(power), idle=esc(idle_txt))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(a.out)


TEMPLATE = """<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>神经引擎试验</title>
<style>
:root {{
  color-scheme: light;
  --surface: #fcfcfb; --surface-2: #f3f2ef; --border: #e2e0db;
  --text: #0b0b0b; --text-2: #52514e; --text-3: #75736e; --warn: #9a5b00;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    color-scheme: dark;
    --surface: #1a1a19; --surface-2: #232321; --border: #383835;
    --text: #f0efec; --text-2: #c3c2b7; --text-3: #9a998f; --warn: #fab219;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --surface: #1a1a19; --surface-2: #232321; --border: #383835;
  --text: #f0efec; --text-2: #c3c2b7; --text-3: #9a998f; --warn: #fab219;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--surface); color: var(--text);
  font: 16px/1.65 -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", sans-serif; }}
main {{ max-width: 1000px; margin: 0 auto; padding: 32px 16px 64px; }}
h1 {{ font-size: 28px; line-height: 1.3; margin: 0 0 6px; }}
h2 {{ font-size: 21px; margin: 44px 0 12px; padding-top: 12px; border-top: 1px solid var(--border); }}
h3 {{ font-size: 17px; margin: 28px 0 8px; }}
h4 {{ font-size: 15px; margin: 20px 0 6px; color: var(--text-2); }}
.sub {{ color: var(--text-2); margin: 0 0 20px; }}
.note {{ color: var(--text-3); font-size: 13px; font-weight: 400; line-height: 1.4; }}
.warn {{ color: var(--warn); font-weight: 600; }}
.box {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; margin: 16px 0; }}
.box ul {{ margin: 6px 0; padding-left: 20px; }}
.scroll {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: right; vertical-align: top; white-space: nowrap; }}
th[scope=row] {{ text-align: left; white-space: normal; min-width: 180px; font-weight: 600; }}
td.wrap {{ white-space: normal; min-width: 96px; }}
thead th {{ color: var(--text-2); font-weight: 600; font-size: 13px; }}
thead th:first-child {{ text-align: left; }}
.chart {{ width: 100%; min-width: 540px; height: auto; display: block; margin: 8px 0 4px; }}
.chart .lab {{ fill: var(--text-2); font-size: 13px; }}
.chart .val {{ fill: var(--text); font-size: 13px; font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }}
.chart .hit {{ fill: transparent; }}
.chart .bar-row:hover .hit {{ fill: var(--surface-2); }}
.chart .s1 {{ fill: var(--s1); }} .chart .s2 {{ fill: var(--s2); }} .chart .s3 {{ fill: var(--s3); }} .chart .s4 {{ fill: var(--s4); }}
.chart .ref {{ stroke: var(--text-3); stroke-width: 1; stroke-dasharray: 3 3; }}
.chart .reflab {{ fill: var(--text-3); font-size: 12px; }}
.cap {{ color: var(--text-3); font-size: 13px; margin: 4px 0 16px; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; background: var(--surface-2); padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
<main>
<h1>神经引擎试验：转写、EmbeddingGemma 2 和输入法打分</h1>
<p class="sub">{machine}<br>{bundle}</p>
{battery}{noisy}
<div class="box"><strong>结论</strong>{conclusion}</div>
{asr}
{eg2}
{score}
<h2>功耗</h2>
<p>用系统的 IOReport 能量计数器（和 powermetrics 读的同一套，不用 sudo），每 0.1 秒记一次 CPU、GPU、神经引擎、内存（DRAM 和内存控制）
用掉的能量。每组测试开始前先量一段空闲；表里「多出」是这一段的平均功率减去之前空闲的功率。只算测试程序真正在跑的那段（加载、预热不算）。{idle}</p>
{power}
<h2>怎么量的</h2>
<ul>
<li>几组测试依次跑，不同时跑；每组开始前等机器安静（没有别的重活、GPU 和神经引擎的功耗都低），再量空闲。</li>
<li>神经引擎、CPU（Core ML）是 Python 里跑整条；GPU 的转写是引擎自己的工作进程。神经引擎的包是在别的机器上转好的，这台机器第一次加载时为自己的神经引擎编译。</li>
<li>能量是整颗芯片的：机器上别的程序也算在里面，所以扣掉了之前的空闲；空闲本身会有起伏，几十毫焦以下的差别不要太当真。</li>
<li>产品里神经引擎只在 macOS 27 起用；这里用实验室包的开关越过了系统版本的限制，只为量。</li>
</ul>
</main>
</body>
</html>
"""

if __name__ == "__main__":
    main()
