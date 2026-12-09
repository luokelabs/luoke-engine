#!/usr/bin/env python3
"""引擎里的两个适配器实测：转写的声音编码器放神经引擎（解码器在 GPU）、EmbeddingGemma 2 的声音走两个插件。只用标准库。

    python3 swift_adapters.py asr --requests <asr-requests.jsonl> --out <答复 jsonl> [--limit N] -- <luoke-engine> transcribe-worker <模型目录> [后端参数…]
    python3 swift_adapters.py eg2 --requests <asr-requests.jsonl> --out <答复 jsonl> [--limit N] -- <luoke-engine> embed-worker <模型目录> --media [后端参数…]
    python3 swift_adapters.py eg2-compare --base <GPU 的答复> --other <神经引擎的答复>

命令里带 `--backend ane` 时，先反复发最短和最长的两条，等答复的 path 不再是 builtin（系统头一次要为神经引擎编译），最多等 10 分钟；这些不计。
asr 写出的文件第一行是 ready，后面一行一条答复，可以直接交给 asr_compare.py。
eg2 把同一批话音（PCM16、16 kHz）包成 WAV，一条请求一段声音；答复里的向量留着，eg2-compare 比两次跑的余弦和用时。
"""
import argparse
import base64
import json
import statistics
import struct
import subprocess
import sys
import time


def wav(pcm: bytes, rate: int = 16000) -> bytes:
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)


def feed(kind: str, a, cmd):
    reqs = [json.loads(l) for l in open(a.requests, encoding="utf-8") if l.strip()]
    if a.limit:
        reqs = reqs[:a.limit]
    if kind == "eg2":
        reqs = [{"op": "embed_inputs", "inputs": [{"audio": base64.b64encode(wav(base64.b64decode(r["audio"]))).decode()}]} for r in reqs]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def ask(r):
        p.stdin.write(json.dumps(r, ensure_ascii=False) + "\n")
        p.stdin.flush()
        return p.stdout.readline()

    ready = p.stdout.readline()
    if not ready:
        raise SystemExit("工作进程没起来")
    print(ready.strip()[:300], file=sys.stderr)
    if "ane" in cmd:
        t0 = time.time()
        # 各档位在后台一个一个编：最短的、最长的两条都走上神经引擎才算好（太长、插件做不了的那种等不到，到点就不等了）
        size = lambda r: len(json.dumps(r))
        for probe in (min(reqs, key=size), max(reqs, key=size)):
            while json.loads(ask(probe)).get("path", "builtin") == "builtin":
                if time.time() - t0 > 600:
                    print("等了 10 分钟还没走上神经引擎，照现在的样子跑", file=sys.stderr)
                    break
                time.sleep(2)
        print(f"预热 {time.time() - t0:.0f} 秒", file=sys.stderr)
    else:
        ask(reqs[0])
    with open(a.out, "w", encoding="utf-8") as out:
        out.write(ready.rstrip("\n") + "\n")
        for r in reqs:
            t0 = time.perf_counter()
            line = ask(r)
            reply = json.loads(line)
            reply["wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
    p.stdin.close()
    p.wait(timeout=60)


def compare(a):
    def load(path):
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        return [r for r in rows if "vectors" in r]
    base, other = load(a.base), load(a.other)

    def cos(x, y):
        dot = sum(p * q for p, q in zip(x, y))
        return dot / ((sum(p * p for p in x) ** 0.5) * (sum(q * q for q in y) ** 0.5) + 1e-12)
    groups = {}
    for b, o in zip(base, other):
        if not b["vectors"] or b["vectors"][0] is None or o["vectors"][0] is None:
            continue
        g = groups.setdefault(o.get("path", "?"), {"cos": [], "base_ms": [], "other_ms": []})
        g["cos"].append(cos(b["vectors"][0], o["vectors"][0]))
        g["base_ms"].append(b["ms"])
        g["other_ms"].append(o["ms"])
    print("| 这一条走的路径 | 条数 | GPU 用时的中位数（毫秒） | 这次用时的中位数（毫秒） | 和 GPU 的余弦：最小 | 中位数 |")
    print("|---|---|---|---|---|---|")
    for path, g in sorted(groups.items()):
        print(f"| {path} | {len(g['cos'])} | {statistics.median(g['base_ms']):.1f} | {statistics.median(g['other_ms']):.1f} | "
              f"{min(g['cos']):.5f} | {statistics.median(g['cos']):.5f} |")


def main():
    argv, cmd = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["asr", "eg2", "eg2-compare"])
    ap.add_argument("--requests")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base")
    ap.add_argument("--other")
    a = ap.parse_args(argv)
    if a.mode == "eg2-compare":
        compare(a)
    else:
        feed(a.mode, a, cmd)


if __name__ == "__main__":
    main()
