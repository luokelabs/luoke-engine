#!/usr/bin/env python3
"""一轮一轮调工具的对话（`bench/2026-12-19-rt-switches/scripts/turns.py` 的 agent 那一组）在落盘关着、开着时各接上多少，
磁盘上写了多少，重起以后还接不接得上。

    disk_turns.py --engine <luoke-engine> --models <目录> --model <模型> --payloads <mail-samples.jsonl> --out <结果.jsonl>
                  --label <名字> [--serve-args "..."]

每个 label 起两回引擎，用同一个 `--base-path`（自己建的临时目录，跑完删掉）：
  第一回  agent 那一组的 10 条请求，每条后面记 `/v1/status` 里这个模型的 `prefix_disk`
  停下    记 `prefix-cache/` 下文件的个数和字节
  第二回  重起以后把第 10 条、第 1 条各再发一遍
每条请求一行：提示词的 token 数、cached_tokens、首字、整条用时、答复的摘要；没有请求和答复的文字。"""
import argparse
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2026-12-19-rt-switches", "scripts"))
import common  # noqa: E402
import turns  # noqa: E402


class Engine(common.Engine):
    """`common.Engine`，`--base-path` 用给定的目录，停下时不删。"""

    def __init__(self, base, *args, **kwargs):
        made = tempfile.mkdtemp
        tempfile.mkdtemp = lambda prefix=None: base
        try:
            super().__init__(*args, **kwargs)
        finally:
            tempfile.mkdtemp = made

    def stop(self):
        remove = shutil.rmtree
        shutil.rmtree = lambda *a, **k: None
        try:
            super().stop()
        finally:
            shutil.rmtree = remove


def on_disk(base):
    files = bytes_ = 0
    for root, _, names in os.walk(os.path.join(base, "prefix-cache")):
        for name in names:
            files += 1
            bytes_ += os.path.getsize(os.path.join(root, name))
    return {"files": files, "bytes": bytes_}


def main():
    p = argparse.ArgumentParser()
    for name in ("engine", "models", "model", "payloads", "out", "label"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--serve-args", default="")
    a = p.parse_args()
    mails = [json.loads(line)["messages"][-1]["content"] for line in open(a.payloads, encoding="utf-8") if line.strip()]
    requests = turns.requests("agent", mails)
    base = tempfile.mkdtemp(prefix="luoke-bench-disk-")
    try:
        with open(a.out, "a") as out:
            def send(e, phase, turn):
                messages, tools = requests[turn]
                body = {"messages": messages, "temperature": 0, "max_tokens": 16, "tools": tools,
                        "chat_template_kwargs": {"enable_thinking": False}}
                r = e.stream(body)
                del r["times"]
                model = next(m for m in e.call("GET", "/v1/status")[1]["models"] if m["id"] == a.model)
                r.update(label=a.label, serve_args=a.serve_args, engine_version=common.version(a.engine), phase=phase, turn=turn,
                         prefix_disk=model.get("prefix_disk"), reclaimed=model.get("reclaimed"))
                out.write(json.dumps(common.public(r), ensure_ascii=False) + "\n")
                out.flush()
                print(a.label, phase, turn, "prompt", r.get("prompt_tokens"), "cached", r.get("cached_tokens"),
                      "ttft", None if r.get("ttft") is None else round(r["ttft"] * 1000), "disk", r["prefix_disk"],
                      r.get("error") or "", flush=True)

            for phase, order in (("first", range(len(requests))), ("restart", (len(requests) - 1, 0))):
                e = Engine(base, a.engine, a.models, a.model, a.serve_args, log_path=f"{a.out}.{a.label}.{phase}.engine.log")
                try:
                    e.start()
                    for turn in order:
                        send(e, phase, turn)
                finally:
                    e.stop()
                record = dict(label=a.label, phase=phase, stopped=True, on_disk=on_disk(base))
                out.write(json.dumps(record) + "\n")
                out.flush()
                print(a.label, phase, "stopped", record["on_disk"], flush=True)
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
