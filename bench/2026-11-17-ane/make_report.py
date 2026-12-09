"""把这次的结果生成一页 HTML（自带样式和图，不连网）。

    python3 make_report.py --asr <结果目录> [--eg2 eg2.json] --out report.html

结果目录是 run_asr_bench.sh 的 OUT（gpu.jsonl、ane.jsonl、cml-gpu.jsonl、ane-enc-gpu-dec.jsonl、cml-cpu.jsonl、micro-*.json、
bench.log）加上 mlx-cpu.jsonl、summary.json（asr_compare.py 的输出）。eg2.json 的格式见 EG2 那一节的读法。
"""
from __future__ import annotations

import argparse
import html
import json
import os

RUNS = [  # (文件名, 显示的名字, 说明, 颜色槽：一种跑法在每张图里都是同一个颜色)
    ("gpu", "GPU · MLX（现在的做法）", "luoke-engine transcribe-worker，8 位权重", 1),
    ("ane", "神经引擎 · Core ML", "编码器 + 解码器都在神经引擎上", 2),
    ("cml-gpu", "GPU · Core ML", "同一份 Core ML 包放 GPU", 3),
    ("cml-cpu", "CPU · Core ML", "同一份 Core ML 包只用 CPU（多线程）", 4),
    ("mlx-cpu", "CPU · MLX", "引擎 --device-cpu（8 位矩阵乘是单线程的）", 6),
]
CHART_SKIP = {"mlx-cpu"}      # 比别的慢几千倍，放进同一张图别的条都看不见了：只在表里


def esc(s) -> str:
    return html.escape(str(s))


def fmt_ms(v) -> str:
    if v is None:
        return "—"
    if v >= 10000:
        return f"{v / 1000:,.0f} s"
    if v >= 1000:
        return f"{v / 1000:.2f} s"
    return f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"


def bar_chart(rows, unit_fmt, title_id: str, ref=None, ref_label: str = "") -> str:
    """横向条形图（从 0 起的线性刻度）：rows = [(名字, 数值, 悬停说明, 颜色槽)]。数值在条的右边直接标出。
    ref：在这个数值处画一条竖的参考线（比如倍数 1）。"""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return ""
    w, label_w, row_h, gap = 640, 230, 24, 10
    vmax = max([r[1] for r in rows] + ([ref] if ref else []))
    scale = lambda v: v / vmax
    plot_w = w - label_w - 80
    h = len(rows) * (row_h + gap) + 6 + (16 if ref else 0)
    out = [f'<div class="scroll"><svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-labelledby="{title_id}" preserveAspectRatio="xMinYMin meet">']
    if ref:      # 参考线画在最底下，条和数字压在它上面
        x = label_w + ref / vmax * plot_w
        out.append(f'<line class="ref" x1="{x:.1f}" x2="{x:.1f}" y1="0" y2="{h - 16}"/>'
                   f'<text class="reflab" x="{x:.1f}" y="{h - 3}" text-anchor="middle">{esc(ref_label)}</text>')
    ref_x = label_w + ref / vmax * plot_w if ref else None
    for i, (name, v, tip, slot) in enumerate(rows):
        y = i * (row_h + gap) + 3
        bw = max(3, scale(v) * plot_w)
        vx = label_w + bw + 8
        if ref_x is not None and vx < ref_x + 6 and label_w + bw < ref_x:
            vx = ref_x + 6          # 数字别压在参考线上：挪到线的右边
        out.append(f'<g class="bar-row"><title>{esc(name)}：{esc(unit_fmt(v))}{("；" + esc(tip)) if tip else ""}</title>'
                   f'<rect class="hit" x="0" y="{y - 3}" width="{w}" height="{row_h + 6}"/>'
                   f'<text class="lab" x="{label_w - 10}" y="{y + row_h / 2 + 5}" text-anchor="end">{esc(name)}</text>'
                   f'<rect class="bar s{slot}" x="{label_w}" y="{y}" width="{bw:.1f}" height="{row_h}" rx="4"/>'
                   f'<text class="val" x="{vx:.1f}" y="{y + row_h / 2 + 5}">{esc(unit_fmt(v))}</text></g>')
    out.append("</svg></div>")
    return "".join(out)


def eg2_section(eg2: dict, notes_html: str) -> str:
    """EmbeddingGemma 2 那一节：按种类和档位并成几行（同一档的几个例子取中间的那个）"""
    import statistics
    groups = [("图片，预算 70（630 块）", lambda c: c["kind"] == "image" and c["size"] == 70),
              ("图片，预算 280（2520 块）", lambda c: c["kind"] == "image" and c["size"] == 280),
              ("图片，预算 560（5040 块）", lambda c: c["kind"] == "image" and c["size"] == 560),
              ("声音，短（0.3–1 秒）", lambda c: c["kind"] == "audio" and c["size"] == 128),
              ("声音，2–4 秒", lambda c: c["kind"] == "audio" and c["size"] == 512)]
    rows, ratio_rows = [], []
    for label, pick in groups:
        cs = [c for c in eg2["cases"] if pick(c)]
        if not cs:
            continue
        med = lambda f: statistics.median(f(c) for c in cs)
        ane, gpu = med(lambda c: c["ane_ms"]["total"]), med(lambda c: c["gpu_mlx_ms"]["total"])
        tower_a, tower_g = med(lambda c: c["ane_ms"]["tower"]), med(lambda c: c["gpu_mlx_ms"]["tower"])
        cos_min = min(c["cos_vs_mlx"]["ane"] for c in cs)
        eng = med(lambda c: c["gpu_engine_ms_incl_decode"])
        ratio = ane / gpu
        ratio_rows.append((label, ratio, f"神经引擎 {fmt_ms(ane)}，GPU {fmt_ms(gpu)}；{len(cs)} 个例子", 2))
        rows.append(f"<tr><th scope='row'>{esc(label)}<div class='note'>{len(cs)} 个例子</div></th>"
                    f"<td>{fmt_ms(tower_a)}</td><td>{fmt_ms(ane)}</td><td>{fmt_ms(tower_g)}</td><td>{fmt_ms(gpu)}</td>"
                    f"<td><strong>{ratio:.2f}×</strong></td><td>{cos_min:.5f}</td><td>{fmt_ms(eng)}</td></tr>")
    t = eg2.get("text_part_engine", {})
    trows = []
    for k, label in (("short", "短（平均 73 字）"), ("medium", "中（平均 201 字）"), ("long", "长（截到 2048 个 token）")):
        g, a = t.get("gpu", {}).get(k), t.get("ane", {}).get(k)
        if g and a:
            trows.append(f"<tr><th scope='row'>{esc(label)}</th><td>{g['per_sec']:.1f}</td><td>{a['per_sec']:.1f}</td>"
                         f"<td><strong>{g['per_sec'] / a['per_sec']:.2f}×</strong></td></tr>")
    chart = bar_chart([(l, v, tip, slot) for l, v, tip, slot in ratio_rows], lambda v: f"{v:.2f}×", "eg2-title", ref=1.0, ref_label="一样快")
    return f"""<h2>EmbeddingGemma 2：图片、声音（文字部分重新量）</h2>
<p>图片编码器（Gemma 4 的视觉部分，16 层）和声音编码器（Gemma 4 的 Conformer，12 层）转成 Core ML 上神经引擎，后面接现成的文字部分插件
（ane-embeddinggemma2-1.0.0），整条在神经引擎上算出向量；和 MLX（GPU）算的比。输入是多模态的合成参照例子（10 张图、5 段声音），
两边都不含解码图片、缩放、算声音特征。每个例子量 7 次取中位；量的时候 1 分钟负载 2.5–5.3，机器上没有别的重活。</p>
<h3 id="eg2-title">神经引擎用时是 GPU 的几倍（整条：编码器 + 文字部分）</h3>
<p class="cap">1 以下是神经引擎快。同一档的几个例子取中间的那个。悬停看两边的毫秒数。</p>
{chart}
<div class="scroll"><table>
<thead><tr><th>输入</th><th>神经引擎 编码器</th><th>神经引擎 整条</th><th>GPU 编码器</th><th>GPU 整条</th><th>倍数</th><th>余弦（最低）</th><th>引擎 GPU 含解码</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="cap">余弦是神经引擎算出的向量和 MLX 的比（这一档里最低的一个）。最后一列是引擎现在的 embed-worker 在 GPU 上的整条用时，含解码、缩放、算特征，给个量级。</p>
<h3>文字部分：引擎里现成的插件和 GPU 比（32 条一批）</h3>
<div class="scroll"><table>
<thead><tr><th>文字</th><th>GPU 条/秒</th><th>神经引擎 条/秒</th><th>GPU 快几倍</th></tr></thead>
<tbody>{''.join(trows)}</tbody></table></div>
<h3>转换时碰到的</h3>
{notes_html}"""


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip() and json.loads(l).get("ready") is None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", required=True)
    ap.add_argument("--eg2", default="")
    ap.add_argument("--meta", default="", help="其他要写进页里的数（json）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = a.asr
    summary = {r["name"]: r for r in json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))}
    micro = {u: json.load(open(os.path.join(d, f"micro-{u}.json"))) for u in ("ane", "gpu", "cpu") if os.path.exists(os.path.join(d, f"micro-{u}.json"))}
    loads = {}
    for name, _, _, _ in RUNS:
        p = os.path.join(d, f"{name}.jsonl.load.json")
        if os.path.exists(p):
            loads[name] = json.load(open(p))["load_secs"]
    meta = json.load(open(a.meta, encoding="utf-8")) if a.meta else {}
    eg2 = json.load(open(a.eg2, encoding="utf-8")) if a.eg2 and os.path.exists(a.eg2) else None

    def s(name, key, default=None):
        return (summary.get(name) or {}).get(key, default)

    # 表
    rows_html = []
    for name, label, note, _ in RUNS:
        if name not in summary:
            continue
        r = summary[name]
        load = loads.get(name)
        names = {"encoder": "编码器", "decoder": "解码器"}
        load_txt = "—" if not load else " + ".join(f"{names.get(k, k)} {v:.1f} s" for k, v in load.items())
        full = r["n"] == max(x["n"] for x in summary.values())
        cer_txt = "—" if r["cer"] is None or not full else f"{r['cer'] * 100:.2f}%"
        rtf = r["rtf_p50"]
        rtf_txt = f"{rtf:.0f}" if rtf >= 10 else f"{rtf:.3f}"
        rows_html.append(
            f"<tr><th scope='row'>{esc(label)}<div class='note'>{esc(note)}</div></th>"
            f"<td>{r['n']}</td><td>{cer_txt}</td>"
            f"<td>{esc(r['same_chars_as_base'])}<div class='note'>标点也同：{esc(r['same_text_as_base'])}</div></td>"
            f"<td>{fmt_ms(r['ms_p50'])}</td><td>{fmt_ms(r['ms_p90'])}</td><td>{rtf_txt}</td>"
            f"<td>{fmt_ms(r.get('encode_ms_p50'))}</td><td>{fmt_ms(r.get('prefill_ms_p50'))}</td>"
            f"<td>{fmt_ms(r.get('decode_ms_per_token_p50'))}</td><td class='wrap'>{esc(load_txt)}</td></tr>")

    shown = [(name, label, slot) for name, label, _, slot in RUNS if name in summary and name not in CHART_SKIP]
    lat_rows = [(label, s(name, "ms_p50"), f"实时率 {s(name, 'rtf_p50')}；{s(name, 'n')} 条", slot) for name, label, slot in shown]
    for label, v, tip in meta.get("estimates", []):
        lat_rows.insert(1, (label, v, tip, 5))
    tok_rows = [(label, s(name, "decode_ms_per_token_p50"), "", slot) for name, label, slot in shown]

    micro_rows = []
    for key, label in (("encode_window", "编码器：一个 8 秒的窗口"), ("prefill", "解码器：读提示，一次 128 个位置"), ("per_token_ms", "解码器：出一个字（4 段 + 输出层）")):
        cells = []
        for u in ("ane", "cpu"):
            m = micro.get(u, {})
            v = m.get(key)
            if isinstance(v, dict):
                v = v.get("p50", v.get("p50_sum_of_chunks"))
            cells.append(f"<td>{fmt_ms(v)}</td>")
        micro_rows.append(f"<tr><th scope='row'>{esc(label)}</th>{''.join(cells)}</tr>")

    eg2_html = eg2_section(eg2, meta.get("eg2_notes_html", "")) if eg2 else ""

    page = TEMPLATE.format(
        machine=esc(meta.get("machine", "M3 Ultra 256 GB")),
        macos=esc(meta.get("macos", "")),
        corpus=esc(meta.get("corpus", "")),
        load_note=esc(meta.get("load_note", "")),
        lat_chart=bar_chart(lat_rows, fmt_ms, "lat-title"),
        tok_chart=bar_chart(tok_rows, fmt_ms, "tok-title"),
        table_rows="\n".join(rows_html),
        micro_rows="\n".join(micro_rows),
        findings=meta.get("findings_html", ""),
        conclusion=meta.get("conclusion_html", ""),
        notdone=meta.get("notdone_html", ""),
        eg2=eg2_html,
        files=meta.get("files_html", ""),
    )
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
  --text: #0b0b0b; --text-2: #52514e; --text-3: #75736e;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300; --s7: #6250d6; --s8: #e34948;
  --good: #0ca30c; --bad: #d03b3b;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    color-scheme: dark;
    --surface: #1a1a19; --surface-2: #232321; --border: #383835;
    --text: #f0efec; --text-2: #c3c2b7; --text-3: #9a998f;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --surface: #1a1a19; --surface-2: #232321; --border: #383835;
  --text: #f0efec; --text-2: #c3c2b7; --text-3: #9a998f;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300; --s7: #9085e9; --s8: #e66767;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--surface); color: var(--text);
  font: 16px/1.65 -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 16px 64px; }}
h1 {{ font-size: 28px; line-height: 1.3; margin: 0 0 6px; }}
h2 {{ font-size: 21px; margin: 44px 0 12px; padding-top: 12px; border-top: 1px solid var(--border); }}
h3 {{ font-size: 17px; margin: 28px 0 8px; }}
p, li {{ color: var(--text); }}
.sub {{ color: var(--text-2); margin: 0 0 20px; }}
.note {{ color: var(--text-3); font-size: 13px; font-weight: 400; line-height: 1.4; }}
.box {{ background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px 18px; margin: 16px 0; }}
.box ul {{ margin: 6px 0; padding-left: 20px; }}
.scroll {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: right; vertical-align: top; white-space: nowrap; }}
th[scope=row] {{ text-align: left; white-space: normal; min-width: 200px; font-weight: 600; }}
td.wrap {{ white-space: normal; min-width: 96px; }}
thead th {{ color: var(--text-2); font-weight: 600; font-size: 13px; text-align: right; }}
thead th:first-child {{ text-align: left; }}
.chart {{ width: 100%; min-width: 540px; height: auto; display: block; margin: 8px 0 4px; }}
.chart .lab {{ fill: var(--text-2); font-size: 13px; }}
.chart .val {{ fill: var(--text); font-size: 13px; font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }}
.chart .hit {{ fill: transparent; }}
.chart .bar-row:hover .hit {{ fill: var(--surface-2); }}
.chart .s1 {{ fill: var(--s1); }} .chart .s2 {{ fill: var(--s2); }} .chart .s3 {{ fill: var(--s3); }} .chart .s4 {{ fill: var(--s4); }}
.chart .s5 {{ fill: var(--s5); }} .chart .s6 {{ fill: var(--s6); }} .chart .s7 {{ fill: var(--s7); }} .chart .s8 {{ fill: var(--s8); }}
.chart .ref {{ stroke: var(--text-3); stroke-width: 1; stroke-dasharray: 3 3; }}
.chart .reflab {{ fill: var(--text-3); font-size: 12px; }}
.cap {{ color: var(--text-3); font-size: 13px; margin: 0 0 16px; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9em; background: var(--surface-2); padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
<main>
<h1>把模型放到神经引擎上：语音转写和 EmbeddingGemma 2</h1>
<p class="sub">{machine} · macOS {macos} · 2026-11-17 · 引擎 main 起的实验分支 <code>claude/ane-media-asr</code>（PR #82）</p>

<div class="box"><strong>结论</strong>{conclusion}</div>

<h2>语音转写：Qwen3-ASR-1.7B</h2>
<p>{corpus}</p>
<p class="note">{load_note}</p>

<h3 id="lat-title">每条用时（中位）</h3>
<p class="cap">悬停看实时率（用时 ÷ 语音长度）和条数。CPU · MLX 一条要几分钟，放进图里别的条都看不见，只列在下面的表里。</p>
{lat_chart}

<h3 id="tok-title">出一个字要多久（中位）</h3>
{tok_chart}

<h3>完整的数</h3>
<div class="scroll"><table>
<thead><tr><th>跑法</th><th>条数</th><th>字错误率</th><th>和 GPU·MLX 字相同</th><th>每条 中位</th><th>每条 p90</th><th>实时率</th><th>听声音</th><th>读提示</th><th>每个字</th><th>加载（编译缓存住以后）</th></tr></thead>
<tbody>
{table_rows}
</tbody></table></div>
<p class="cap">字错误率按去掉标点、空白算，只算有参考答案的 300 条；CPU 两行只跑了前面几条，字错误率不能和别的行比，不列。「听声音」「读提示」是每条的中位；「每个字」是出字阶段的中位。加载是神经引擎的编译已经被系统缓存住以后的数；第一次为神经引擎编译要编码器 21 秒、解码器 235 秒。</p>

<h3>只量一次调用（不经 Python 的转写流程）</h3>
<p class="cap">固定的输入连着调 30 次（CPU 5 次）取中位，用来把 Python 自己的开销和芯片上的计算分开：神经引擎整条转写里每个字 42.7 毫秒，这里 40.9 毫秒，差的 2 毫秒是 Python 的。</p>
<div class="scroll"><table>
<thead><tr><th>同一个 Core ML 包</th><th>神经引擎</th><th>CPU</th></tr></thead>
<tbody>
{micro_rows}
</tbody></table></div>

<h3>转换时碰到的</h3>
{findings}

{eg2}

<h2>没做的、下一步</h2>
{notdone}

<h2>代码和原始记录</h2>
{files}
</main>
</body>
</html>
"""

if __name__ == "__main__":
    main()
