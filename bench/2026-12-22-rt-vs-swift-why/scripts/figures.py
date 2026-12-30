#!/usr/bin/env python3
"""从 results/<机器>/summary.csv 和 turns.jsonl 画图（SVG）。只用标准库。

  figures.py <results 目录> <figures 目录>

每张小图一种量、一根轴；两个实现各用一种颜色（Swift 版蓝、rt 版橙），数值直接标在图上。
"""
import csv
import json
import os
import sys

SWIFT, RT = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e4e4e4", "#b0b0b0"
MACHINES = [("m6", "M6 32 GB"), ("m3-ultra", "M3 Ultra 256 GB")]
FONT = "font-family=\"-apple-system, 'PingFang SC', 'Helvetica Neue', Arial, sans-serif\""


def color(config):
    return SWIFT if config.startswith("swift") else RT


def load(res):
    out = {}
    for m, _ in MACHINES:
        p = os.path.join(res, m, "summary.csv")
        if os.path.exists(p):
            out[m] = {r["config"]: r for r in csv.DictReader(open(p))}
    return out


def num(row, key, scale=1.0):
    v = row.get(key + "_median", "")
    return float(v) * scale if v not in ("", None) else None


def span(row, key, scale=1.0):
    v = row.get(key + "_range", "")
    if not v:
        return None
    a, b = v.split("–")
    return float(a) * scale, float(b) * scale


def cells(table, names, key, scale=1.0):
    """(名字, 中位数, 范围, 颜色)；没有这个配置的不画。"""
    return [(n, num(table[c], key, scale), span(table[c], key, scale), color(c)) for c, n in names if c in table]


class Svg:
    def __init__(self, w, h, title, sub=None):
        self.w, self.h = w, h
        self.o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" {FONT}>',
                  f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
                  f'<text x="24" y="30" font-size="16" font-weight="600" fill="{INK}">{title}</text>']
        if sub:
            self.o.append(f'<text x="24" y="50" font-size="12" fill="{MUTED}">{sub}</text>')

    def text(self, x, y, s, size=12, fill=INK, anchor="start", weight="400"):
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def rect(self, x, y, w, h, fill, r=3):
        self.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" fill="{fill}" rx="{r}"/>')

    def line(self, x1, y1, x2, y2, stroke=GRID, width=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def dot(self, x, y, fill, r=5.0):
        self.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="1.5"/>')

    def legend(self, x, y, items):
        """items：(名字, 颜色, 虚线或 None, 'box' 或 'line')"""
        for name, c, dash, kind in items:
            if kind == "box":
                self.rect(x, y - 10, 12, 12, c, 2)
            else:
                self.line(x, y - 4, x + 22, y - 4, c, 2, dash)
                x += 10
            self.text(x + 18, y, name, 12, MUTED)
            x += 44 + sum(12.5 if ord(ch) > 255 else 7 for ch in name)

    def save(self, path):
        with open(path, "w") as f:
            f.write("\n".join(self.o + ["</svg>"]) + "\n")


BOXES = [("Swift 版", SWIFT, None, "box"), ("rt 版", RT, None, "box")]


def hbars(svg, x, y, w, title, rows, unit, digits=1, label_w=150, row_h=24):
    """一组从 0 起的横条。数值标在条（和范围线）的右边。返回这一组的下沿。"""
    svg.text(x, y, title, 12, INK, weight="600")
    top = y + 12
    his = [r[2][1] if r[2] else r[1] for r in rows if r[1] is not None]
    hi = max(his) if his else 1.0
    plot = w - label_w - 84
    svg.line(x + label_w, top, x + label_w, top + row_h * len(rows), AXIS)
    for i, (name, v, rg, c) in enumerate(rows):
        cy = top + i * row_h
        svg.text(x + label_w - 8, cy + row_h / 2 + 4, name, 12, MUTED, "end")
        if v is None:
            continue
        svg.rect(x + label_w, cy + 4, plot * v / hi, row_h - 8, c)
        if rg and rg[1] - rg[0] > 0.004 * hi:
            svg.line(x + label_w + plot * rg[0] / hi, cy + row_h / 2, x + label_w + plot * rg[1] / hi, cy + row_h / 2, INK, 1.5)
        end = x + label_w + plot * (rg[1] if rg else v) / hi
        svg.text(end + 6, cy + row_h / 2 + 4, f"{v:.{digits}f} {unit}", 12, INK)
    return top + row_h * len(rows)


def hdots(svg, x, y, w, title, rows, unit, lo, hi, step, digits=2, label_w=230, row_h=22):
    """一组圆点，轴从 lo 到 hi（不从 0 起，所以不画条）。rows 里名字是 None 的那一行空着当分隔。"""
    svg.text(x, y, title, 12, INK, weight="600")
    top = y + 12
    plot = w - label_w - 90
    bottom = top + row_h * len(rows)
    sx = lambda v: x + label_w + plot * (v - lo) / (hi - lo)
    t = lo
    while t <= hi + 1e-9:
        svg.line(sx(t), top, sx(t), bottom, GRID)
        svg.text(sx(t), bottom + 14, f"{t:g}", 11, MUTED, "middle")
        t += step
    svg.text(sx(hi) + 8, bottom + 14, unit, 11, MUTED)
    for i, row in enumerate(rows):
        if row is None:
            continue
        name, v, rg, c = row
        cy = top + i * row_h + row_h / 2
        svg.text(x + label_w - 10, cy + 4, name, 12, MUTED, "end")
        if v is None:
            continue
        if rg and rg[1] - rg[0] > 0.02:
            svg.line(sx(rg[0]), cy, sx(rg[1]), cy, INK, 1.5)
        svg.dot(sx(v), cy, c)
        svg.text(sx(rg[1] if rg else v) + 10, cy + 4, f"{v:.{digits}f}", 12, INK)
    return bottom + 18


def fig_decode(data, out):
    names = [("swift-nomtp", "Swift 版，预测层关"), ("rt-nomtp", "rt 版，预测层关"), ("swift", "Swift 版，预测层开"), ("rt", "rt 版，预测层开")]
    ms = [m for m in MACHINES if m[0] in data]
    svg = Svg(900, 96 + 176 * len(ms), "出字：一次前向要多久、用掉多少 CPU 时间",
              "每格三次运行的中位数。左：每次前向的墙上时间；右：引擎进程每次前向用掉的 CPU 时间（各线程合计）")
    y = 84
    for m, mname in ms:
        hbars(svg, 24, y, 430, f"{mname}：每次前向的时间", cells(data[m], names, "decode_ms_per_pass"), "毫秒", 1)
        y = hbars(svg, 460, y, 430, f"{mname}：每次前向用的 CPU 时间", cells(data[m], names, "decode_cpu_ms_per_pass"), "毫秒", 1) + 44
    svg.legend(24, y - 14, BOXES)
    svg.text(24, y + 8, "预测层开时一次前向定 1 到 2 个 token（平均约 1.6 个）、要等这一步的结果才能搭下一步；关时定 1 个、下一步在这一步算的时候搭", 11, MUTED)
    svg.save(os.path.join(out, "fig1-decode-step.svg"))


def fig_switches(data, out):
    names = [("swift", "Swift 版 默认"), ("swift-nocal", "Swift 版 加载时不量草稿"), ("swift-step1024", "Swift 版 段长 1024"),
             ("swift-nomtp", "Swift 版 预测层关"), ("rt", "rt 版 默认"), ("rt-step2048", "rt 版 段长 2048"), ("rt-nomtp", "rt 版 预测层关")]
    ms = [m for m in MACHINES if m[0] in data]
    svg = Svg(900, 90 + 240 * len(ms), "把两边不一样的设置一项一项对齐", "每格三次运行的中位数，细线是范围。默认的段长：Swift 版 2048、rt 版 1024")
    y = 84
    for m, mname in ms:
        hbars(svg, 24, y, 430, f"{mname}：出字", cells(data[m], names, "decode_tok_s"), "token/秒", 1, label_w=170)
        y = hbars(svg, 460, y, 430, f"{mname}：读 1.6 万 token 的提示词", cells(data[m], names, "prefill16384_tok_s"), "token/秒", 0, label_w=170) + 44
    svg.legend(24, y - 12, BOXES)
    svg.save(os.path.join(out, "fig2-switches.svg"))


def fig_start(data, out):
    names = [("swift", "Swift 版 默认"), ("swift-nocal", "Swift 版 加载时不量草稿"), ("rt", "rt 版 默认")]
    ms = [m for m in MACHINES if m[0] in data]
    svg = Svg(900, 400, "从加载到头三条请求", "每格三次运行的中位数，细线是范围（各组第一次运行时模型文件不在文件缓存里）。头三条请求各约 850 个 token、互不相同")
    for col, (m, mname) in enumerate(ms):
        rows = []
        for c, n in names:
            if c not in data[m]:
                continue
            r = data[m][c]
            rows.append((n + "：加载", num(r, "load_s"), span(r, "load_s"), color(c)))
            for k, lab in (("first1", "第 1 条请求"), ("first2", "第 2 条"), ("first3", "第 3 条")):
                rows.append((lab, num(r, k + "_ms", 0.001), span(r, k + "_ms", 0.001), color(c)))
        hbars(svg, 24 + col * 436, 84, 430, mname, rows, "秒", 2, label_w=190, row_h=22)
    svg.legend(24, 384, BOXES)
    svg.save(os.path.join(out, "fig3-load-and-first.svg"))


def fig_peak(data, out):
    phases = [("load", "加载"), ("first", "头三条请求"), ("decode", "出 512 个 token"), ("prefill", "读 4k、16k 提示词")]
    ms = [m for m in MACHINES if m[0] in data]
    blocks = []
    for m, mname in ms:
        rows = []
        for ph, pname in phases:
            for c, n in (("swift", "Swift 版"), ("rt", "rt 版"), ("rt-noimages", "rt 版 不读图片")):
                if c in data[m]:
                    rows.append((f"{pname} · {n}", num(data[m][c], f"peak_{ph}_gb"), span(data[m][c], f"peak_{ph}_gb"), color(c)))
            if ph == "prefill":
                for c, n in (("swift-step1024", "Swift 版 段长 1024"), ("rt-step2048", "rt 版 段长 2048")):
                    if c in data[m]:
                        rows.append((f"{pname} · {n}", num(data[m][c], f"peak_{ph}_gb"), span(data[m][c], f"peak_{ph}_gb"), color(c)))
            rows.append(None)
        blocks.append((mname, rows[:-1]))
    height = 96 + sum(22 * len(r) + 62 for _, r in blocks)
    svg = Svg(900, height, "进程实占内存的峰值出在哪个阶段",
              "phys_footprint，每 0.2 秒取一次，三次运行的中位数。轴不从 0 起。没注明的是各自的默认（读提示词的段长 Swift 版 2048、rt 版 1024）")
    y = 84
    for mname, rows in blocks:
        vals = [r[1] for r in rows if r and r[1] is not None]
        lo, hi = int(min(vals)), int(max(vals)) + 1
        y = hdots(svg, 24, y, 860, mname, rows, "GB", lo, hi, 1) + 32
    svg.legend(24, y - 12, BOXES)
    svg.save(os.path.join(out, "fig4-peak-by-phase.svg"))


def fig_turns(res, out):
    for m, mname in MACHINES:
        p = os.path.join(res, m, "turns.jsonl")
        if not os.path.exists(p):
            continue
        series = {}
        for line in open(p):
            r = json.loads(line)
            series.setdefault((r["workload"], r["label"]), {})[r["turn"]] = (r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0)
        svg = Svg(900, 430, f"多轮对话里每条请求要重新算多少提示词（{mname}）",
                  "提示词的 token 数减去从前缀缓存接上的；第 1 条没有可接的，不画。缓存上限除注明的都是 512 MB")
        panels = [("agent", "带工具的对话（8 轮工具调用，再问一次）", [("swift", "Swift 版 默认", SWIFT, None), ("swift-snapshots", "Swift 版 留提示词结束处", SWIFT, "5 3"), ("rt", "rt 版", RT, None)]),
                  ("chat", "多轮对话（3 千 token 的材料，追问 5 次）", [("swift", "Swift 版 默认", SWIFT, None), ("swift-cache4096", "Swift 版 缓存 4 GB", SWIFT, "5 3"), ("rt", "rt 版", RT, None)])]
        for col, (wl, title, plan) in enumerate(panels):
            left, top, pw, ph = 70 + col * 440, 120, 340, 230
            pts = {lab: sorted((t, v) for t, v in series.get((wl, lab), {}).items() if t > 0) for lab, _, _, _ in plan}
            if not any(pts.values()):
                continue
            hi = max(v for ps in pts.values() for _, v in ps)
            unit = 500 if hi > 600 else 50
            top_tick = (int(hi / unit) + 1) * unit
            n = max(t for ps in pts.values() for t, _ in ps)
            sx = lambda t: left + pw * (t - 1) / max(n - 1, 1)
            sy = lambda v: top + ph - ph * v / top_tick
            svg.text(left - 46, top - 34, title, 12, INK, weight="600")
            svg.text(left - 46, top - 14, "要重新算的 token 数", 11, MUTED)
            for t in range(0, top_tick + 1, unit):
                svg.line(left, sy(t), left + pw, sy(t))
                svg.text(left - 8, sy(t) + 4, str(t), 11, MUTED, "end")
            for t in range(1, n + 1):
                svg.text(sx(t), top + ph + 18, str(t + 1), 11, MUTED, "middle")
            svg.text(left + pw / 2, top + ph + 38, "第几条请求", 11, MUTED, "middle")
            for lab, name, c, dash in plan:
                ps = pts[lab]
                if not ps:
                    continue
                d = " ".join(("M" if i == 0 else "L") + f"{sx(t):.1f},{sy(v):.1f}" for i, (t, v) in enumerate(ps))
                dd = f' stroke-dasharray="{dash}"' if dash else ""
                svg.o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"{dd}/>')
                for t, v in ps:
                    svg.dot(sx(t), sy(v), c, 3.5)
                    # 只标默认的 Swift 版里比 rt 版高出一截的那几个点
                    if lab == "swift" and v > 1.3 * dict(pts.get("rt", [])).get(t, v):
                        svg.text(sx(t), sy(v) - 9, str(v), 11, INK, "middle")
        svg.legend(24, 416, [("Swift 版 默认", SWIFT, None, "line"), ("Swift 版 改一项设置（左：提示词结束处也存；右：缓存上限 4 GB）", SWIFT, "5 3", "line"),
                             ("rt 版", RT, None, "line")])
        svg.save(os.path.join(out, f"fig5-resumed-tokens-{m}.svg"))


def main():
    res, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    data = load(res)
    fig_decode(data, out)
    fig_switches(data, out)
    fig_start(data, out)
    fig_peak(data, out)
    fig_turns(res, out)


if __name__ == "__main__":
    main()
