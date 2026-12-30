"""A long prompt and 400 tokens of answer, three times, with no ceiling: tokens a second read and written.

    python3 speed.py --bin <luoke-engine> --models <dir> --model <id> [--mails 380] [--rounds 3]

Each round has a prompt of its own (nothing resumed). A rough look: one process, no repeats of it.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--mails", type=int, default=380)
ap.add_argument("--rounds", type=int, default=3)
args = ap.parse_args()
engine = common.Engine(args.bin, args.models, args.model).start()
try:
    engine.stream({"messages": [{"role": "user", "content": "你好"}], "max_tokens": 8})
    rows = []
    for turn in range(args.rounds):
        body = "".join(f"第 {turn} 轮第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, args.mails + 1))
        got = engine.stream({"messages": [{"role": "user", "content": "先看这些邮件：\n" + body + "把每一封的主题和时间逐条列出来。"}], "max_tokens": 400, "temperature": 0})
        rows.append({"prompt_tokens": got["prompt_tokens"], "completion_tokens": got["completion_tokens"],
                     "read_tps": round(got["prompt_tokens"] / got["ttft"], 0),
                     "write_tps": round((got["completion_tokens"] - 1) / (got["total"] - got["ttft"]), 1)})
    print(json.dumps({"version": common.version(args.bin), "rounds": rows}, ensure_ascii=False))
finally:
    engine.stop()
