"""对着引擎的 embed-worker 量用时（只用标准库）：

    python3 tools/ane/embed_worker_bench.py --engine <luoke-engine> --model <embeddinggemma-2 目录> --out <结果 json> \\
        [--plugin <ane-embeddinggemma2 插件目录>]       给了就走神经引擎（实验室包：--plugin-unpinned --ane-below-minimum-os）
        [--media-cases <mm 目录>]                        另起一个 --media 的进程，图片、声音逐条走 embed_inputs（GPU）

文字：合成的三种长度（短的像查询、中等的像标题加正文开头、长的截到 2048 个 token），每次请求 32 条，先跑 warm 次再跑 reps 次取中位。
记进程从起到 ready 的秒数（走神经引擎时含加载插件；系统缓存住了编译结果就快）。
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import marks  # noqa: E402

ZH = ["今天下午三点在会议室讨论下一版的发布计划。", "这个模型把一段文字变成一个向量，意思相近的文字向量也相近。",
      "如果磁盘空间不足，安装会在开始前提示，不会装到一半才失败。", "我想找上个月关于报销流程的那封邮件，里面有发票的照片。",
      "北京明天有小雨，最高气温十二度，出门记得带伞。", "把输入法的候选按语言模型的概率重新排序，常用的词排在前面。",
      "螺壳是一个在本机运行的助手，所有推理都在你自己的电脑上完成。", "请把这份合同的第三条和第七条对照一下，看看有没有冲突。"]
EN = ["The quick brown fox jumps over the lazy dog.", "How do I reset my password if I no longer have access to my email?",
      "Embedding models map text to vectors so that similar meanings end up close together.",
      "Meeting notes: ship the beta on Friday, fix the installer bug first, then update the docs.",
      "Quarterly revenue grew 12% year over year, driven mostly by subscriptions in Asia.",
      "Please find attached the invoice for October; payment is due within 30 days."]


def texts(kind: str, n: int = 32) -> list:
    pool = ZH + EN
    out = []
    for i in range(n):
        if kind == "short":
            out.append("task: search result | query: " + pool[i % len(pool)])
        elif kind == "medium":
            out.append("title: none | text: " + " ".join(pool[(i + j) % len(pool)] for j in range(4)))
        else:
            out.append("title: none | text: " + " ".join(pool[(i + j) % len(pool)] for j in range(220)))
    return out


class Worker:
    def __init__(self, argv: list):
        t0 = time.time()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.ready = json.loads(self.p.stdout.readline())
        self.ready_secs = round(time.time() - t0, 1)

    def ask(self, req: dict) -> dict:
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=60)


def med(xs):
    return round(statistics.median(xs), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plugin", default="")
    ap.add_argument("--media-cases", default="")
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"backend": "ane" if a.plugin else "gpu"}
    argv = [a.engine, "embed-worker", a.model]
    if a.plugin:
        argv += ["--backend", "ane", "--plugin", a.plugin, "--plugin-unpinned", "--ane-below-minimum-os"]
    t0 = time.time()
    w = Worker(argv)
    res["ready"], res["ready_secs"] = w.ready, w.ready_secs
    if a.plugin:
        # ready 以后插件的各函数在后台加载（头一次要为神经引擎编译），没加载完的请求退回 GPU：等 ping 说都加载好了再量
        while True:
            fn = w.ask({"op": "ping"}).get("ane_functions") or {}
            if fn.get("total") and fn.get("loaded") == fn.get("total"):
                break
            if time.time() - t0 > 3600:
                raise SystemExit("插件一个小时还没加载完")
            time.sleep(2)
        res["ane_loaded_secs"] = round(time.time() - t0, 1)
    res["text"] = {}
    for kind in ("short", "medium", "long"):
        batch = texts(kind)
        for _ in range(a.warm):
            r = w.ask({"op": "embed", "texts": batch, "max_tokens": 2048})
        ms = []
        for _ in range(a.reps):
            r = w.ask({"op": "embed", "texts": batch, "max_tokens": 2048})
            ms.append(r["ms"])
        res["text"][kind] = {"n": len(batch), "chars_mean": round(sum(map(len, batch)) / len(batch)), "ms": med(ms),
                             "per_sec": round(len(batch) / (statistics.median(ms) / 1000), 1), "path": r.get("path")}
        if marks.power_secs() > 0:      # 功耗循环：同一批反复跑满 LK_POWER_SECS 秒，按条数记
            marks.loop_for(f"text-{kind}", marks.power_secs(),
                           lambda: w.ask({"op": "embed", "texts": batch, "max_tokens": 2048}), items_per_step=len(batch))
        print(kind, res["text"][kind], flush=True)
    w.close()
    if a.media_cases:
        meta = json.load(open(os.path.join(a.media_cases, "cases.json")))
        m = Worker([a.engine, "embed-worker", a.model, "--media"])
        res["media_ready_secs"] = m.ready_secs
        res["media"] = []
        for c in meta["cases"]:
            item = {"image": c["data"], "budget": c.get("budget", 280)} if c["kind"] == "image" else {"audio": c["data"]}
            for _ in range(a.warm):
                r = m.ask({"op": "embed_inputs", "inputs": [item]})
            ms = []
            for _ in range(a.reps):
                r = m.ask({"op": "embed_inputs", "inputs": [item]})
                ms.append(r["ms"])
            row = {"name": c["name"], "kind": c["kind"], "ms": med(ms), "error": (r.get("errors") or [None])[0]}
            res["media"].append(row)
            print(row, flush=True)
        m.close()
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
