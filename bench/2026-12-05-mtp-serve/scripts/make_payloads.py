#!/usr/bin/env python3
"""Payloads for the MTP serve comparison: 16 triage requests (as recorded), 8 free-text replies to the same kind of mail,
and one longer free-text request. Usage: make_payloads.py <mail-samples.jsonl> <out dir>"""
import json
import sys

src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]

with open(f"{out}/triage16.jsonl", "w", encoding="utf-8") as f:
    for r in rows[:16]:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

SYSTEM = "你是用户的邮件助手。根据下面这封邮件，替用户写一封得体、简短的中文回复，只输出回复的正文，不要解释。"
with open(f"{out}/reply8.jsonl", "w", encoding="utf-8") as f:
    for r in rows[20:28]:
        user = [m for m in r["messages"] if m["role"] == "user"][0]["content"]
        f.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                            "temperature": 0, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False}},
                           ensure_ascii=False) + "\n")

LONG = ("请用中文写一篇 500 字左右的说明：一个五个人的小团队怎么安排每周例会，包括会前怎么收议题、会上怎么控制时间、"
        "会后怎么记录和跟进待办。分几段写，不用标题。")
with open(f"{out}/long1.jsonl", "w", encoding="utf-8") as f:
    f.write(json.dumps({"messages": [{"role": "user", "content": LONG}], "temperature": 0, "max_tokens": 800,
                        "chat_template_kwargs": {"enable_thinking": False}}, ensure_ascii=False) + "\n")
print(len(rows), "rows read")
