#!/usr/bin/env python3
"""p313.py <port> <key>: the same fixed prompt (fixed system prompt + one user message) twice at temperature 0 (#313),
then once with the same system prompt and a different user message. Prints one JSON line per request."""
import json, sys, time, urllib.request

port, key = sys.argv[1], sys.argv[2]
rules = []
for i in range(1, 41):
    rules.append(f"{i}. 如果邮件里提到第{i}类事项（例如编号 R{i:03d} 的流程、相关的审批、对账或排期），把它归到「类别{i % 12:02d}」，"
                 f"并在理由里写明是哪一句话触发了这条规则；同时出现几条规则时，取编号小的那一条。")
system = "你是公司的邮件分拣助手。读一封邮件，按下面的规则给出一个类别和一句理由，只输出 JSON。\n" + "\n".join(rules)

def ask(user, label):
    body = {"model": "Qwen3.5-9B-4bit", "stream": True, "temperature": 0, "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time(); first = None; usage = None; text = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            o = json.loads(line[5:])
            if o.get("usage"):
                usage = o["usage"]
            for ch in o.get("choices", []):
                c = ch.get("delta", {}).get("content")
                if c:
                    if first is None:
                        first = time.time() - t0
                    text.append(c)
    print(json.dumps({"label": label, "ttft_ms": round(first * 1000, 1), "prompt_tokens": usage.get("prompt_tokens"),
                      "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "text": "".join(text)}, ensure_ascii=False), flush=True)

mail = "主题：R007 流程的对账单\n王经理您好，上个月 R007 流程的对账单还差两张发票，财务说本周五前要补齐，麻烦您确认一下供应商那边什么时候能开出来。另外 R021 的排期是否需要顺延？谢谢。——李娜"
other = "主题：周末团建\n大家好，本周六上午九点在公司楼下集合，去郊外爬山，中午在山脚吃饭，下午四点左右回来。需要报名的同事今天下班前回复我。——赵磊"
ask(mail, "same#1")
ask(mail, "same#2")
ask(other, "other-user")
