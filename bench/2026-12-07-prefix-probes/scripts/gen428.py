#!/usr/bin/env python3
"""gen428.py <port> <key> <mail-samples.jsonl> <out.jsonl>: rewrite / excerpt / extract / summarise tasks over the fictional
emails, temperature 0, no thinking; saves each request's messages and the answer text (all synthetic) for the offline
copy-from-prompt simulation (#428)."""
import json, sys
from common import ask, mails

port, key, samples, outp = sys.argv[1:5]
M = mails(samples)
SYS = "你是一个写作助手。严格照要求输出，不要加解释。"
SWAP = [("的", "得"), ("在", "再"), ("，", ","), ("已", "己"), ("做", "作")]


def typos(s):
    for k, (a, b) in enumerate(SWAP):                 # the 2nd occurrence of each, deterministic
        i = s.find(a, s.find(a) + 1)
        if i > 0:
            s = s[:i] + b + s[i + len(a):]
    return s


TASKS = {
    "fix":     (2, lambda t: "修正下面文字里的错别字和标点错误，其余一个字都不要改，只输出修正后的全文：\n\n" + typos(t)),
    "formal":  (2, lambda t: "把下面的邮件改写得更正式、更礼貌，信息一条都不能少，只输出改写后的邮件：\n\n" + t),
    "excerpt": (6, lambda t: "把下面这批邮件里提到金额、日期或截止时间的句子原样摘出来，每句一行，不要改写：\n\n" + t),
    "extract": (4, lambda t: "从下面每封邮件里抽取发件人、主题、要我做的事，输出 JSON 数组，每封一个对象，键是 sender、subject、todo：\n\n" + t),
    "summary": (6, lambda t: "用三句话总结下面这批邮件：\n\n" + t),
}
with open(outp, "w", encoding="utf-8") as f:
    for task, (n, make) in TASKS.items():
        for g in range(8):
            text = "\n\n".join(M[(g * n + j) % len(M)] for j in range(n))
            msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": make(text)}]
            r = ask(port, key, {"messages": msgs, "max_tokens": 600}, keep_text=True)
            r.update({"task": task, "group": g, "messages": msgs})
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(task, g, r["prompt_tokens"], r["completion_tokens"], r["error"], flush=True)
