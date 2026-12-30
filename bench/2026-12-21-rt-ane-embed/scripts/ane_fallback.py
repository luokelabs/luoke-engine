#!/usr/bin/env python3
"""神经引擎用不上时答什么：档位还没加载完就来的请求、清单哈希不对的插件。只用标准库，Python 3.9 起。

    python3 ane_fallback.py --engine <luoke-engine> --model <embeddinggemma-2 目录> --plugin <插件目录> --pin <清单的 SHA-256> --out <结果.json>

1. 带对的哈希起，ready 一到马上问一条（档位多半还在加载），记 path 和当时的 ping；等加载完再问同一条，记 path、两次向量的
   最大差和点积。
2. 带错的哈希起，记 ready 那一行，问一条，记 path。
"""
import argparse
import json
import subprocess
import time

TEXT = "task: search result | query: 我想找上个月关于报销流程的那封邮件，里面有发票的照片。"


def start(argv):
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         universal_newlines=True, bufsize=1)
    return p, json.loads(p.stdout.readline())


def ask(p, request):
    p.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline())


def stop(p):
    p.stdin.close()
    p.wait(timeout=120)


def main():
    ap = argparse.ArgumentParser()
    for name in ("engine", "model", "plugin", "pin", "out"):
        ap.add_argument("--" + name, required=True)
    a = ap.parse_args()
    base = [a.engine, "embed-worker", a.model, "--backend", "ane", "--plugin", a.plugin, "--plugin-sha256"]
    out = {}

    p, ready = start(base + [a.pin])
    early = ask(p, {"op": "embed", "texts": [TEXT]})
    ping = ask(p, {"op": "ping"})
    began = time.time()
    while time.time() - began < 1200:
        functions = ask(p, {"op": "ping"}).get("ane_functions") or {}
        if functions.get("loaded", 0) + len(functions.get("failed") or {}) >= functions.get("total", 0):
            break
        time.sleep(0.5)
    late = ask(p, {"op": "embed", "texts": [TEXT]})
    stop(p)
    u, v = early["vectors"][0], late["vectors"][0]
    out["while_loading"] = {
        "ready": ready, "ping": ping, "path_early": early.get("path"), "path_late": late.get("path"),
        "max_abs_diff": max(abs(x - y) for x, y in zip(u, v)), "dot": sum(x * y for x, y in zip(u, v)),
    }

    wrong = "0" * 64
    p, ready = start(base + [wrong])
    reply = ask(p, {"op": "embed", "texts": [TEXT]})
    ping = ask(p, {"op": "ping"})
    stop(p)
    out["wrong_pin"] = {"ready": ready, "ping": ping, "path": reply.get("path"),
                        "max_abs_diff_to_gpu": max(abs(x - y) for x, y in zip(reply["vectors"][0], u))}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
