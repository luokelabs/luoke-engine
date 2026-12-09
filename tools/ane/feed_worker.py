"""把请求一条一条喂给引擎的行协议工作进程（只用标准库），答复原样写出；等它报 ready 以后才开始计、打标记。

    python3 tools/ane/feed_worker.py --out <答复 jsonl> [--limit N] [--name utt] -- <luoke-engine> transcribe-worker <模型目录> [参数…] < 请求 jsonl

第一行写 ready 那一行（和直接把文件灌进工作进程的输出一样，asr_compare.py 会跳过它）。标记见 marks.py。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import marks  # noqa: E402


def main():
    if "--" not in sys.argv:
        raise SystemExit("用法：feed_worker.py --out <文件> [--limit N] -- <命令…> < 请求")
    i = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="utt")
    a = ap.parse_args(sys.argv[1:i])
    cmd = sys.argv[i + 1:]
    reqs = [l for l in sys.stdin.read().splitlines() if l.strip()]
    if a.limit:
        reqs = reqs[:a.limit]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    ready = p.stdout.readline()
    if not ready:
        raise SystemExit(f"工作进程没起来：{cmd}")
    ready_secs = time.time() - t0
    with open(a.out, "w", encoding="utf-8") as out:
        out.write(ready.rstrip("\n") + "\n")
        marks.start(a.name)
        for r in reqs:
            p.stdin.write(r + "\n")
            p.stdin.flush()
            out.write(p.stdout.readline().rstrip("\n") + "\n")
        marks.end(a.name, len(reqs))
    p.stdin.close()
    p.wait(timeout=60)
    json.dump({"ready_secs": round(ready_secs, 1), "n": len(reqs)}, open(a.out + ".load.json", "w"))


if __name__ == "__main__":
    main()
