"""输入法打分模型（Qwen3.5-0.8B）在引擎的 score-worker 上：GPU 和神经引擎（插件）各跑一遍，比用时和结果（只用标准库）。

    python3 tools/ane/score_bench.py --engine <luoke-engine（实验室包）> --model <Qwen3.5-0.8B-Base-4bit> --out <结果 json> \\
        [--plugin <ane-qwen35-scorer 插件目录>]     给了就走神经引擎（--plugin-unpinned --ane-below-minimum-os）
        [--compare <GPU 那次的结果 json>]           和 GPU 那次逐条比：第一名一样不一样、log 概率差多少、联想第一条一样不一样

请求是合成的打字过程（不用任何人的输入记录）：几段公开风格的句子一个字一个字往前打，每打一步给 16 个候选重排
（真的下一个词 + 15 个固定的干扰词），每 3 步做一次联想（predict，k=8、n=6）。前文逐步变长，和输入法一样能用上前缀快照。
LK_POWER_SECS > 0 时再把整段打字反复跑满那么多秒，前后打标记（marks.py），量功耗用。
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import marks  # noqa: E402

SENTENCES = [
    "今天下午三点在会议室讨论下一版的发布计划",
    "请把这份合同的第三条和第七条对照一下",
    "北京明天有小雨最高气温十二度出门记得带伞",
    "我想找上个月关于报销流程的那封邮件",
    "这个周末我们去公园散步然后一起吃晚饭",
    "如果磁盘空间不足安装会在开始前提示",
    "老师说下周三之前要交读书报告",
    "麻烦帮我订一张明天早上去上海的高铁票",
    "Thank you for your quick reply and the detailed notes",
    "Please find attached the invoice for October",
]
DISTRACTORS = ["的", "了", "是", "在", "我们", "他们", "因为", "所以", "但是", "已经", "可以", "这个", "那个", "什么", "时候",
               "工作", "问题", "已经", "非常", "一起", "the", "and", "for", "with", "this", "that", "from", "have", "will", "your"]


def steps():
    """(前文, 候选, 真的下一个词) 的序列。中文按一两个字一步，英文按词"""
    out = []
    for s in SENTENCES:
        if s.isascii():
            words = s.split(" ")
            units = [w if i == 0 else " " + w for i, w in enumerate(words)]
        else:
            units = [s[i:i + 2] if (i // 2) % 2 == 0 else s[i:i + 1] for i in range(0, len(s), 2)]
            units = [u for u in units if u]
        ctx = ""
        for k, u in enumerate(units):
            cands = [u] + [d for d in DISTRACTORS if d != u.strip()][(k * 3) % 15:(k * 3) % 15 + 15]
            out.append((ctx, cands[:16], u))
            ctx += u
    return out


class Worker:
    def __init__(self, argv):
        t0 = time.time()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit(f"score-worker 没起来：{argv}")
        self.ready = json.loads(line)
        self.ready_secs = round(time.time() - t0, 1)

    def ask(self, req):
        self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def session(w, record=None):
    """整段打字跑一遍：返回各请求的用时（引擎报的 ms）和走的路径；record 给了就把答复存进去"""
    rerank, predict, paths = [], [], {}
    for i, (ctx, cands, _) in enumerate(steps()):
        r = w.ask({"ctx": ctx, "cands": cands})
        rerank.append(float(r.get("ms", 0)))
        paths[r.get("path", "?")] = paths.get(r.get("path", "?"), 0) + 1
        if record is not None:
            record.append({"ctx": ctx, "lp": r.get("lp")})
        if i % 3 == 2:
            p = w.ask({"op": "predict", "ctx": ctx, "k": 8, "n": 6})
            predict.append(float(p.get("ms", 0)))
            if record is not None:
                record.append({"ctx": ctx, "cont": [c[0] for c in (p.get("cont") or [])][:3]})
    return rerank, predict, paths


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))], 2) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plugin", default="")
    ap.add_argument("--compare", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    argv = [a.engine, "score-worker", a.model]
    if a.plugin:
        argv += ["--backend", "ane", "--plugin", a.plugin, "--plugin-unpinned", "--ane-below-minimum-os"]
    t0 = time.time()
    w = Worker(argv)
    res = {"backend": "ane" if a.plugin else "gpu", "ready_secs": w.ready_secs, "ready": w.ready}
    if a.plugin:
        if "ane_functions" not in w.ask({"op": "ping"}):
            # 没用上神经引擎（系统太旧、插件不认这类）：不量，免得把 GPU 当成神经引擎记下来
            res["skipped"] = w.ready.get("ane") or "插件没用上"
            w.close()
            json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            raise SystemExit(f"神经引擎没用上：{res['skipped']}")
        # 插件的各函数在后台加载（第一次要为神经引擎编译），没加载完的请求退回 GPU：等都加载好再量。
        # 有函数编不过时 loaded 到不了 total：20 分钟没有进展就照现状量（答复里的 path 会看出有多少退回了 GPU）
        last, since, said = -1, time.time(), 0.0
        while True:
            fn = w.ask({"op": "ping"}).get("ane_functions") or {}
            if fn.get("total") and fn.get("loaded") == fn.get("total"):
                break
            if fn.get("loaded") != last:
                last, since = fn.get("loaded"), time.time()
            elif time.time() - since > 1200:
                break
            if time.time() - said >= 60:
                # 每分钟一行进度（进 score/ane.log）：卡住时看得出是哪个函数、编了多久
                said = time.time()
                print(json.dumps({"waiting_secs": round(said - t0), **{k: fn.get(k) for k in ("loaded", "total", "loading", "loading_secs", "failed")}},
                                 ensure_ascii=False), flush=True)
            time.sleep(2)
        res["ane_functions"] = fn
        res["ane_loaded_secs"] = round(time.time() - t0, 1)
    session(w)                                   # 预热一遍（各档位、前缀快照都走到）
    record = []
    rr, pp, paths = [], [], {}
    for k in range(a.reps):
        r, p, ph = session(w, record if k == 0 else None)
        rr += r
        pp += p
        for x, n in ph.items():
            paths[x] = paths.get(x, 0) + n
    res.update({"steps": len(steps()), "rerank_ms_p50": pct(rr, 50), "rerank_ms_p90": pct(rr, 90),
                "predict_ms_p50": pct(pp, 50), "predict_ms_p90": pct(pp, 90), "paths": paths})
    if marks.power_secs() > 0:
        marks.loop_for("score-session", marks.power_secs(), lambda: session(w), items_per_step=len(steps()))
    if a.plugin:
        # 量完以后神经引擎这条路的状态：熔断了（"tripped"）、最近一次的错、各函数加载的用时和错误
        after = w.ask({"op": "ping"})
        res["ane_after"] = {k: after.get(k) for k in ("backend", "ane", "ane_last_error", "ane_functions") if k in after}
    w.close()
    res["record"] = record
    if a.compare and os.path.exists(a.compare):
        base = json.load(open(a.compare, encoding="utf-8")).get("record", [])
        top_same = top_n = 0
        diffs = []
        cont_same = cont_n = 0
        for x, y in zip(base, record):
            if x.get("lp") and y.get("lp"):
                top_n += 1
                top_same += max(range(len(x["lp"])), key=x["lp"].__getitem__) == max(range(len(y["lp"])), key=y["lp"].__getitem__)
                diffs += [abs(u - v) for u, v in zip(x["lp"], y["lp"])]
            elif "cont" in x and "cont" in y:
                cont_n += 1
                cont_same += (x["cont"][:1] == y["cont"][:1])
        res["vs_gpu"] = {"top1_same": f"{top_same}/{top_n}", "lp_absdiff_mean": round(statistics.mean(diffs), 4) if diffs else None,
                         "lp_absdiff_max": round(max(diffs), 4) if diffs else None, "predict_first_same": f"{cont_same}/{cont_n}"}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("record", "ready")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
