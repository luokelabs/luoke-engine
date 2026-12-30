#!/usr/bin/env python3
"""起一个 embed-worker，问一组合成的文字，记每条答复走的路（path）、用时和向量。只用标准库，Python 3.9 起。

    python3 ane_parity.py --engine <luoke-engine> --model <embeddinggemma-2 目录> --out <结果.json> \\
        [--plugin <插件目录> --pin <清单的 SHA-256>] [--reps 5] [--warm 2] [--load-timeout 3600]

给了 --plugin 就带 `--backend ane` 起，等 `ping` 里各档位都加载过（成或不成）再问；头一次系统要为神经引擎编译。
各组文字的长度照着档位配（128、256、512、1024、2048 个 token 各一组，一组混着的，一组比最长的档位还长的）。
结果里：ready 那一行、加载完时的 ping、各组的 path、引擎答的 ms（中位、最小）、往返的毫秒、头一遍的向量。
两份结果用 ane_diff.py 比。
"""
import argparse
import json
import statistics
import subprocess
import sys
import time

ZH = ["今天下午三点在会议室讨论下一版的发布计划。", "这个模型把一段文字变成一个向量，意思相近的文字向量也相近。",
      "如果磁盘空间不足，安装会在开始前提示，不会装到一半才失败。", "我想找上个月关于报销流程的那封邮件，里面有发票的照片。",
      "北京明天有小雨，最高气温十二度，出门记得带伞。", "把输入法的候选按语言模型的概率重新排序，常用的词排在前面。",
      "螺壳是一个在本机运行的助手，所有推理都在你自己的电脑上完成。", "请把这份合同的第三条和第七条对照一下，看看有没有冲突。"]
EN = ["The quick brown fox jumps over the lazy dog.", "How do I reset my password if I no longer have access to my email?",
      "Embedding models map text to vectors so that similar meanings end up close together.",
      "Meeting notes: ship the beta on Friday, fix the installer bug first, then update the docs.",
      "Quarterly revenue grew 12% year over year, driven mostly by subscriptions in Asia.",
      "Please find attached the invoice for October; payment is due within 30 days."]
POOL = ZH + EN


def passage(start, sentences):
    return "title: none | text: " + " ".join(POOL[(start + j) % len(POOL)] for j in range(sentences))


def cases():
    """（名字，文字，max_tokens）。max_tokens 把长的那几组截到正好一个档位里。"""
    out = []
    out.append(("one_short", ["task: search result | query: " + POOL[0]], 2048))
    out.append(("short_x16", ["task: search result | query: " + POOL[i % len(POOL)] for i in range(16)], 2048))
    out.append(("short_x32", ["task: search result | query: " + POOL[(i * 3) % len(POOL)] for i in range(32)], 2048))
    out.append(("fill_128", [passage(1, 40)], 128))
    out.append(("fill_256", [passage(2, 60)], 256))
    out.append(("fill_512", [passage(3, 120)], 512))
    out.append(("fill_1024", [passage(4, 220)], 1024))
    out.append(("fill_2048", [passage(5, 440)], 2048))
    out.append(("medium_x8", [passage(i, 4) for i in range(8)], 2048))
    mixed = ["task: search result | query: " + POOL[i % len(POOL)] for i in range(6)]
    mixed += [passage(i, 4) for i in range(4)] + [passage(7, 30), passage(9, 70)]
    out.append(("mixed_x12", mixed, 2048))
    # 比最长的档位还长：神经引擎上装不下，这一次走 GPU
    out.append(("over_2048", [passage(6, 700)], 4096))
    return out


class Worker:
    def __init__(self, argv):
        began = time.time()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  universal_newlines=True, bufsize=1)
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit("the worker ended before its ready line (exit %s)" % self.p.wait())
        self.ready = json.loads(line)
        self.ready_secs = round(time.time() - began, 2)

    def ask(self, request):
        self.p.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--plugin", default="")
    ap.add_argument("--pin", default="")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--load-timeout", type=int, default=3600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    argv = [a.engine, "embed-worker", a.model]
    if a.plugin:
        argv += ["--backend", "ane", "--plugin", a.plugin, "--plugin-sha256", a.pin]
    worker = Worker(argv)
    result = {"ready": worker.ready, "ready_secs": worker.ready_secs, "cases": {}}
    if not worker.ready.get("ready"):
        json.dump(result, open(a.out, "w"), ensure_ascii=False, indent=1)
        raise SystemExit("not ready: %s" % worker.ready)
    ping = worker.ask({"op": "ping"})
    if a.plugin:
        began = time.time()
        while time.time() - began < a.load_timeout:
            functions = ping.get("ane_functions") or {}
            settled = functions.get("loaded", 0) + len(functions.get("failed") or {})
            if not functions or settled >= functions.get("total", 0):
                break
            time.sleep(1)
            ping = worker.ask({"op": "ping"})
        result["load_wait_secs"] = round(time.time() - began, 1)
    result["ping"] = ping
    for name, texts, max_tokens in cases():
        request = {"op": "embed", "texts": texts, "max_tokens": max_tokens}
        paths, engine_ms, round_ms, vectors = [], [], [], None
        for i in range(a.warm + a.reps):
            began = time.time()
            reply = worker.ask(request)
            took = (time.time() - began) * 1e3
            if "vectors" not in reply:
                raise SystemExit("%s: %s" % (name, reply))
            if vectors is None:
                vectors = reply["vectors"]
            if i >= a.warm:
                paths.append(reply.get("path"))
                engine_ms.append(reply.get("ms"))
                round_ms.append(took)
        result["cases"][name] = {
            "texts": len(texts), "max_tokens": max_tokens, "paths": sorted(set(paths)),
            "ms_median": round(statistics.median(engine_ms), 2), "ms_min": round(min(engine_ms), 2),
            "round_ms_median": round(statistics.median(round_ms), 2), "vectors": vectors,
        }
        sys.stderr.write("%s: %s %.2f ms\n" % (name, sorted(set(paths)), statistics.median(engine_ms)))
    result["ping_after"] = worker.ask({"op": "ping"})
    worker.close()
    json.dump(result, open(a.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
