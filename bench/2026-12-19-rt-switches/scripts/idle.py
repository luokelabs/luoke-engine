#!/usr/bin/env python3
"""空闲以后的第一条请求慢多少（保温，#600）。

    idle.py --engine <luoke-engine> --models <模型的上一级目录> --model <模型> --out <结果.jsonl> --label <名字>
            [--serve-args "..."] [--idles 0.5,5,30,120] [--reps 3]

起一个引擎、加载模型、热身三条，然后每种空闲时长各 reps 遍：睡这么久，发一条短请求（系统提示在前缀缓存里，
自己的约 250 个 token，出 24 个 token，流式），记首字和首字以后各块的间隔。每遍的请求各不相同（开头带编号）。
每种时长的各遍轮着来（0.5、5、30、120、0.5、5……），不是同一种连着跑。"""
import argparse
import json
import random
import time

from common import Engine, public, version

WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have an had they "
         "invoice meeting project schedule payment account deadline review contract delivery budget office client order "
         "request update server ticket release travel flight hotel receipt renewal reminder notice shipment survey").split()
SYSTEM = ("You sort incoming mail. Read the message and say in one short sentence what it is about. "
          + " ".join(random.Random(2).choice(WORDS) for _ in range(500)))


def body(serial):
    rng = random.Random(serial)
    mail = f"[{serial:05d}] " + " ".join(rng.choice(WORDS) for _ in range(220))
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": mail}], "max_tokens": 24,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


def main():
    p = argparse.ArgumentParser()
    for name in ("engine", "models", "model", "out", "label"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--serve-args", default="")
    p.add_argument("--idles", default="0.5,5,30,120")
    p.add_argument("--reps", default=3, type=int)
    a = p.parse_args()
    idles = [float(x) for x in a.idles.split(",")]
    e = Engine(a.engine, a.models, a.model, a.serve_args, log_path=a.out + "." + a.label + ".engine.log")
    serial = 0
    try:
        e.start()
        for _ in range(3):
            serial += 1
            e.stream(body(serial))
        with open(a.out, "a") as out:
            for rep in range(a.reps):
                for idle in idles:
                    time.sleep(idle)
                    serial += 1
                    r = e.stream(body(serial))
                    r.update(label=a.label, serve_args=a.serve_args, engine_version=version(a.engine), idle=idle, rep=rep)
                    out.write(json.dumps(public(r), ensure_ascii=False) + "\n")
                    out.flush()
                    gaps = [b - c for c, b in zip(r["times"], r["times"][1:])]
                    print(a.label, "idle", idle, "ttft %.0f ms" % (r["ttft"] * 1000), "cached", r["cached_tokens"], "/", r["prompt_tokens"],
                          "first gaps", [round(g * 1000) for g in gaps[:3]], flush=True)
    finally:
        e.stop()


if __name__ == "__main__":
    main()
