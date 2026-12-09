#!/usr/bin/env python3
"""长对话里三种做法的每轮用时：不设上限、每轮刚好裁到放得下（切口每轮都挪）、引擎的 truncation=auto（切口按块取整）。

    LUOKE_ENGINE_BIN=<引擎> LUOKE_ENGINE_MODELS=<模型目录的上一级> LUOKE_ENGINE_MODEL=<模型目录名> \\
        python3 context_trim.py <仓库里的 contract 目录> [--turns 120] [--limit 8192] [--modes none,client,auto] [--prefix-cache-mb N]

对话是合成的：每轮一条用户消息、一条写好的答复（不用模型自己的答复，三种做法喂的历史才一样）。每轮只出 8 个 token，
所以每轮的用时基本就是读提示词的时间。只用标准库，引擎只听回环地址。
"""
import argparse
import json
import statistics
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("contract")
p.add_argument("--turns", type=int, default=120)
p.add_argument("--limit", type=int, default=8192)
p.add_argument("--modes", default="none,client,auto")
p.add_argument("--prefix-cache-mb", type=int)
args = p.parse_args()
sys.path.insert(0, args.contract)
import harness  # noqa: E402

SYSTEM = "你是仓库的值班助手。回答要短，只说和问题有关的。" * 12
USER = "第 {i} 天的记录：三号门的温度是 {t} 度，下午进了 {b} 箱货，放在靠里的第 {r} 排；夜班十点查了封条，有 {s} 处要重贴。请记下来，并说一句今天要注意什么。"
REPLY = "记下了：第 {i} 天，三号门 {t} 度，进货 {b} 箱放在第 {r} 排，封条有 {s} 处要重贴。今天要注意的是先把封条重贴好，再核一遍第 {r} 排的箱数，温度超过二十度的话把门关上。"


def turn(i):
    v = dict(i=i, t=12 + i % 9, b=30 + i * 7 % 40, r=1 + i % 6, s=i % 4)
    return {"role": "user", "content": USER.format(**v)}, {"role": "assistant", "content": REPLY.format(**v)}


def run(mode):
    extra = ["--max-context-tokens", str(args.limit)] if mode != "none" else []
    if args.prefix_cache_mb is not None:
        extra += ["--prefix-cache-mb", str(args.prefix_cache_mb)]
    e = harness.Engine(extra=extra)
    rows = []
    try:
        e.wait_ready()
        assert e.load()[0] == 200
        history, start = [], 0          # start：自己裁的时候从第几轮起留着
        for i in range(args.turns):
            user, reply = turn(i)
            over = {"max_tokens": 8}
            if mode == "auto":
                over["truncation"] = "auto"
            while True:
                kept = [m for pair in history[start:] for m in pair]
                t0 = time.time()
                st, got = e.chat(messages=[{"role": "system", "content": SYSTEM}] + kept + [user], **over)
                wall = time.time() - t0
                if st == 400 and mode == "client" and got["error"].get("code") == "context_length_exceeded":
                    start += 1          # 放不下：多丢一轮再发（被拒的那次不碰 GPU，不计时）
                    continue
                assert st == 200, (st, got)
                break
            u = got["usage"]
            rows.append({"turn": i, "wall": wall, "prompt": u["prompt_tokens"], "cached": u["prompt_tokens_details"]["cached_tokens"],
                         "dropped": u.get("dropped_messages", 2 * start)})
            history.append((user, reply))
        status = e.request("GET", "/v1/status")[1]
    finally:
        e.stop()
    return rows, status


names = {"none": "不设上限", "client": "每轮刚好裁到放得下", "auto": "引擎裁（切口按块取整）"}
out = {}
print(f"模型 {harness.MODEL}，{args.turns} 轮，上限 {args.limit} 个 token" + (f"，前缀缓存 {args.prefix_cache_mb} MB" if args.prefix_cache_mb is not None else "") + "\n")
print("| 做法 | 全部轮的用时（秒） | 一轮用时的中位数（秒） | 最慢的一轮（秒） | 重算的 token（提示词减去接上缓存的） | 最后一轮的提示词（token） | 切口挪了几次 |")
print("|---|---|---|---|---|---|---|")
for mode in args.modes.split(","):
    rows, status = run(mode)
    out[mode] = rows
    moves = sum(1 for a, b in zip(rows, rows[1:]) if b["dropped"] != a["dropped"])
    print(f"| {names[mode]} | {sum(r['wall'] for r in rows):.1f} | {statistics.median(r['wall'] for r in rows):.2f} | {max(r['wall'] for r in rows):.2f} | "
          f"{sum(r['prompt'] - r['cached'] for r in rows)} | {rows[-1]['prompt']} | {moves} |", flush=True)
print()
print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
