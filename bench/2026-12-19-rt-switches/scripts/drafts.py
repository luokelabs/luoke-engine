#!/usr/bin/env python3
"""邮件分拣一条一条发：出字速度和整条用时（拿前几条答复当草稿、多 token 预测层开和关，#601）。

    drafts.py --engine <luoke-engine> --models <目录> --model <模型> --payloads <mail-samples.jsonl> --out <结果.jsonl>
              --label <名字> [--serve-args "..."] [--limit 24] [--unique-system] [--plain]

payloads 是 luoke-bench 验证集的 `engine/payloads/mail-samples.jsonl`（虚构的邮件，每行一条带 JSON Schema 的分拣请求）。
起一个引擎、加载、热身一条（不带 Schema、不算），再一条一条流式发。每条一行：首字、首字以后的用时、出了几个 token、
答复的摘要；最后一行是这一格的合计，带引擎日志里各条的前向次数（`draft:`、`qwen4 mtp:` 那两种行）。"""
import argparse
import json
import re

from common import Engine, public, version

PLAIN = [
    "请写一篇大约一千五百字的文章，介绍一座江南小城一年四季的样子：春天的雨、夏天的河、秋天的桂花、冬天的早市。分段写，每段都要有具体的细节。",
    "请详细解释一台家用洗衣机从放水到甩干的整个工作过程，按步骤写，每一步说清楚里面的零件在做什么、为什么要这样设计，写得长一些。",
    "Write a long, detailed guide for someone planting their first vegetable garden: choosing the spot, preparing the soil, "
    "what to plant in spring, watering, pests, and harvest. Use several paragraphs.",
]


def main():
    p = argparse.ArgumentParser()
    for name in ("engine", "models", "model", "payloads", "out", "label"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--serve-args", default="")
    p.add_argument("--limit", default=24, type=int)
    p.add_argument("--unique-system", action="store_true",
                   help="每条请求的系统提示末尾加一个不重复的编号：各条不算同一个任务，前面的答复当不了草稿（前缀缓存也接不上）")
    p.add_argument("--plain", action="store_true", help="不发分拣请求，发 3 条写长文的（不带 Schema，各出 512 个 token）")
    a = p.parse_args()
    rows = [json.loads(line) for line in open(a.payloads, encoding="utf-8") if line.strip()][: a.limit]
    if a.plain:
        rows = [{"messages": [{"role": "user", "content": ask}], "max_tokens": 512, "temperature": 0,
                 "chat_template_kwargs": {"enable_thinking": False}} for ask in PLAIN]
    log_path = a.out + "." + a.label + ".engine.log"
    e = Engine(a.engine, a.models, a.model, a.serve_args, log_path=log_path)
    done = []
    try:
        e.start()
        e.stream({"messages": [{"role": "user", "content": "你好，用一句话介绍你自己。"}], "max_tokens": 24, "temperature": 0,
                  "chat_template_kwargs": {"enable_thinking": False}})
        with open(a.out, "a") as out:
            for i, row in enumerate(rows):
                body = {k: v for k, v in row.items() if k not in ("model", "stream", "stream_options")}
                if a.unique_system:
                    body["messages"] = [dict(m, content=m["content"] + f"\n（第 {i + 1} 封）") if m["role"] == "system" else m
                                        for m in body["messages"]]
                r = e.stream(body)
                r.update(label=a.label, index=i)
                r["decode"] = (r["times"][-1] - r["times"][0]) if r.get("times") else None
                del r["times"]
                out.write(json.dumps(public(r), ensure_ascii=False) + "\n")
                done.append(r)
    finally:
        e.stop()
    text = open(log_path).read()
    drafts = [tuple(map(int, m.groups())) for m in
              re.finditer(r"draft: (\d+) tokens in (\d+) passes, (\d+)/(\d+) drafted tokens accepted", text)]
    mtp = [tuple(map(int, m.groups())) for m in re.finditer(r"qwen4 mtp: (\d+) tokens in (\d+) passes, (\d+)/(\d+) guesses accepted", text)]
    ok = [r for r in done if r.get("ttft") is not None and r["completion_tokens"]]
    tokens = sum(r["completion_tokens"] for r in ok)
    decode = sum(r["decode"] for r in ok)
    total = {"label": a.label, "summary": True, "serve_args": a.serve_args, "engine_version": version(a.engine), "load_seconds": e.load_seconds,
             "requests": len(done), "failed": len(done) - len(ok), "completion_tokens": tokens,
             "decode_tps": round(sum(r["completion_tokens"] - 1 for r in ok) / decode, 2) if decode else None,
             "total_seconds": round(sum(r["total"] for r in ok), 3), "ttft_median_ms": round(sorted(r["ttft"] for r in ok)[len(ok) // 2] * 1000),
             "draft_lines": len(drafts), "draft_tokens": sum(d[0] for d in drafts), "draft_passes": sum(d[1] for d in drafts),
             "draft_accepted": sum(d[2] for d in drafts), "draft_offered": sum(d[3] for d in drafts),
             "mtp_lines": len(mtp), "mtp_tokens": sum(d[0] for d in mtp), "mtp_passes": sum(d[1] for d in mtp),
             "mtp_accepted": sum(d[2] for d in mtp), "mtp_offered": sum(d[3] for d in mtp),
             "answers": [r["answer_sha256"] for r in done]}
    with open(a.out, "a") as out:
        out.write(json.dumps(total, ensure_ascii=False) + "\n")
    print({k: v for k, v in total.items() if k != "answers"}, flush=True)


if __name__ == "__main__":
    main()
