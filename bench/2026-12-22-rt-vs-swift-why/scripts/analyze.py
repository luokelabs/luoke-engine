#!/usr/bin/env python3
"""probe.py 的结果汇成表。只用标准库。

  analyze.py <results 目录> <机器名> [--export <目录>]

写 <results>/runs.csv（每次运行一行）和 <results>/summary.csv（每个配置一行：各次运行的中位数和范围）。
--export 把每次运行的 JSON 去掉答复的文字（只留长度和摘要）、去掉本机路径以后写到那个目录。

出字的「前向次数」是从文字块到达的时间数出来的：同一次前向定下的几个 token 的文字块几乎同时到（间隔不到 GAP 秒），
隔得开的算下一次前向。没有文字的 token（半个字）不单独到，所以这个数只会少不会多；两个实现用同一种数法。
"""
import csv
import glob
import hashlib
import json
import os
import statistics
import sys

GAP = 0.003


def passes(arrivals, gap=GAP):
    if not arrivals:
        return 0
    n = 1
    for a, b in zip(arrivals, arrivals[1:]):
        if b - a > gap:
            n += 1
    return n


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def rng(xs, nd=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return ""
    return f"{min(xs):.{nd}f}–{max(xs):.{nd}f}"


def run_row(path, machine):
    d = json.load(open(path))
    name = os.path.basename(path)[:-5]
    label, rnd = name.rsplit("-r", 1)
    row = {"machine": machine, "config": label, "round": rnd, "failed": d.get("failed", ""),
           "ready_s": d.get("ready_s"), "load_s": d.get("load_s")}
    lu = d.get("load_used") or {}
    row["load_cpu_s"] = round(lu.get("cpu_user", 0) + lu.get("cpu_sys", 0), 3) if lu else None
    row["load_read_gb"] = round(lu.get("read_bytes", 0) / 1e9, 3) if lu else None
    row["load_pageins"] = lu.get("pageins")
    row["fp_after_load_gb"] = round(lu.get("fp_after", 0) / 1e9, 3) if lu else None
    reqs = d.get("requests", [])
    for r in reqs:
        if r["kind"] == "first":
            k = f"first{r['order']}"
            row[k + "_ms"] = round(r["total_s"] * 1000, 1) if r.get("total_s") else None
            row[k + "_ttft_ms"] = round(r["first_s"] * 1000, 1) if r.get("first_s") else None
            u = r.get("used") or {}
            row[k + "_cpu_ms"] = round((u.get("cpu_user", 0) + u.get("cpu_sys", 0)) * 1000, 1)
            row[k + "_pageins"] = u.get("pageins")
            row[k + "_prompt"] = r.get("prompt_tokens")
    dec = [r for r in reqs if r["kind"] == "decode" and not r.get("error") and len(r.get("arrivals") or []) > 20]
    tps, per_pass, tok_pass, cpu_pass, cpu_tok, wall_tok, cyc_tok = [], [], [], [], [], [], []
    ins_pass, usr_pass, sys_pass = [], [], []
    for r in dec:
        a = r["arrivals"]
        n = r["completion_tokens"] or len(a)
        span = a[-1] - a[0]
        p = passes(a)
        u = r["used"]
        cpu = u["cpu_user"] + u["cpu_sys"]
        tps.append((n - 1) / span)
        wall_tok.append(span / (n - 1) * 1000)
        per_pass.append(span / max(p - 1, 1) * 1000)
        tok_pass.append(n / p)
        # CPU 时间里含读这条短提示词的那一小段（几十个 token），和出 512 个 token 比可以不计
        cpu_pass.append(cpu / p * 1000)
        cpu_tok.append(cpu / n * 1000)
        cyc_tok.append(u["cycles"] / n / 1e6)
        ins_pass.append(u["instructions"] / p / 1e6)
        usr_pass.append(u["cpu_user"] / p * 1000)
        sys_pass.append(u["cpu_sys"] / p * 1000)
    row.update({"decode_tok_s": med(tps), "decode_ms_per_token": med(wall_tok), "decode_ms_per_pass": med(per_pass),
                "decode_tokens_per_pass": med(tok_pass), "decode_cpu_ms_per_pass": med(cpu_pass),
                "decode_cpu_ms_per_token": med(cpu_tok), "decode_mcycles_per_token": med(cyc_tok),
                "decode_minstr_per_pass": med(ins_pass), "decode_user_ms_per_pass": med(usr_pass), "decode_sys_ms_per_pass": med(sys_pass)})
    for n in (4096, 16384):
        rs = [r for r in reqs if r["kind"] == "prefill" and r.get("length") == n and r.get("first_s")]
        row[f"prefill{n}_tok_s"] = med([r["prompt_tokens"] / r["first_s"] for r in rs])
        row[f"prefill{n}_cpu_ms_per_1k"] = med([(r["used"]["cpu_user"] + r["used"]["cpu_sys"]) * 1000 / (r["prompt_tokens"] / 1000) for r in rs])
        row[f"prefill{n}_prompt"] = med([r["prompt_tokens"] for r in rs])
    for ph, v in (d.get("peak_by_phase") or {}).items():
        row[f"peak_{ph}_gb"] = round(v / 1e9, 3)
    row["lifetime_max_gb"] = round(d["lifetime_max_fp"] / 1e9, 3) if d.get("lifetime_max_fp") else None
    return row, d


def main():
    res, machine = sys.argv[1], sys.argv[2]
    export = sys.argv[sys.argv.index("--export") + 1] if "--export" in sys.argv else None
    rows, texts = [], {}
    for path in sorted(glob.glob(os.path.join(res, "*-r*.json"))):
        row, d = run_row(path, machine)
        rows.append(row)
        texts[(row["config"], row["round"])] = [r.get("text", "") for r in d.get("requests", []) if r["kind"] == "decode"]
        if export:
            os.makedirs(export, exist_ok=True)
            for r in d.get("requests", []):
                if "text" in r:
                    t = r.pop("text")
                    r["text_chars"] = len(t)
                    r["text_sha256"] = hashlib.sha256(t.encode()).hexdigest()
            d.pop("status", None)
            json.dump(d, open(os.path.join(export, os.path.basename(path)), "w"), ensure_ascii=False)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(res, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    configs = []
    for r in rows:
        if r["config"] not in configs:
            configs.append(r["config"])
    num = [k for k in keys if k not in ("machine", "config", "round", "failed")]
    with open(os.path.join(res, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "config", "runs"] + [x for k in num for x in (k + "_median", k + "_range")])
        for c in configs:
            rs = [r for r in rows if r["config"] == c and not r["failed"]]
            line = [machine, c, len(rs)]
            for k in num:
                xs = [r.get(k) for r in rs if isinstance(r.get(k), (int, float))]
                m = med(xs)
                line += [round(m, 4) if m is not None else "", rng(xs, 3)]
            w.writerow(line)
    # 给人看的一张表（中位数，括号里是范围）
    cols = [("decode_tok_s", "出字 token/秒", 1), ("decode_ms_per_pass", "毫秒/前向", 2), ("decode_tokens_per_pass", "token/前向", 2),
            ("decode_cpu_ms_per_pass", "CPU 毫秒/前向", 2), ("decode_user_ms_per_pass", "其中用户态", 2), ("decode_minstr_per_pass", "百万指令/前向", 0),
            ("prefill4096_tok_s", "读 4k token/秒", 0), ("prefill16384_tok_s", "读 16k token/秒", 0), ("prefill16384_cpu_ms_per_1k", "读 16k CPU 毫秒/千 token", 0),
            ("load_s", "加载 秒", 2), ("load_cpu_s", "加载 CPU 秒", 2), ("first1_ms", "第 1 条 毫秒", 0), ("first2_ms", "第 2 条", 0), ("first3_ms", "第 3 条", 0),
            ("first1_cpu_ms", "第 1 条 CPU 毫秒", 0), ("first1_pageins", "第 1 条 换入页", 0),
            ("peak_load_gb", "峰值：加载 GB", 2), ("peak_first_gb", "头三条", 2), ("peak_decode_gb", "出字", 2), ("peak_prefill_gb", "读提示词", 2)]
    with open(os.path.join(res, "summary.md"), "w") as f:
        f.write(f"# {machine}\n\n| 配置 | 次数 | " + " | ".join(c[1] for c in cols) + " |\n|---|---|" + "---|" * len(cols) + "\n")
        for c in configs:
            rs = [r for r in rows if r["config"] == c and not r["failed"]]
            cells = []
            for k, _, nd in cols:
                xs = [r.get(k) for r in rs if isinstance(r.get(k), (int, float))]
                cells.append(f"{med(xs):.{nd}f}（{min(xs):.{nd}f}–{max(xs):.{nd}f}）" if xs else "")
            f.write(f"| {c} | {len(rs)} | " + " | ".join(cells) + " |\n")
    # 两个实现的答复是不是逐字相同：同一个配置各次运行之间、两个实现之间，三条出字请求的文字，公共开头占多少
    def common(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n
    with open(os.path.join(res, "equivalence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "a", "b", "prompt", "chars_a", "chars_b", "common_prefix_chars", "identical"])
        ks = sorted(texts)
        groups = {}
        for i, ka in enumerate(ks):
            for kb in ks[i + 1:]:
                for j, (ta, tb) in enumerate(zip(texts[ka], texts[kb])):
                    w.writerow([machine, f"{ka[0]}-r{ka[1]}", f"{kb[0]}-r{kb[1]}", j, len(ta), len(tb), common(ta, tb), int(ta == tb)])
                    groups.setdefault((ka[0], kb[0]), []).append((int(ta == tb), common(ta, tb), min(len(ta), len(tb))))
    # 按配置对汇总：几对逐字相同、公共开头占较短那条的比例
    with open(os.path.join(res, "equivalence-summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["machine", "a", "b", "pairs", "identical", "common_prefix_share_median", "common_prefix_share_min"])
        for (a, b), xs in sorted(groups.items()):
            shares = [c / n if n else 1.0 for _, c, n in xs]
            w.writerow([machine, a, b, len(xs), sum(x[0] for x in xs), round(statistics.median(shares), 3), round(min(shares), 3)])
    for c in configs:
        rs = [r for r in rows if r["config"] == c and not r["failed"]]
        print(c, len(rs), "runs | decode tok/s", rng([r["decode_tok_s"] for r in rs], 1), "| ms/pass", rng([r["decode_ms_per_pass"] for r in rs]),
              "| tok/pass", rng([r["decode_tokens_per_pass"] for r in rs]), "| cpu ms/pass", rng([r["decode_cpu_ms_per_pass"] for r in rs]),
              "| prefill16k", rng([r.get("prefill16384_tok_s") for r in rs], 0), "| load", rng([r["load_s"] for r in rs]),
              "| first1/2 ms", rng([r.get("first1_ms") for r in rs], 0), rng([r.get("first2_ms") for r in rs], 0),
              "| max GB", rng([r["lifetime_max_gb"] for r in rs]))


if __name__ == "__main__":
    main()
