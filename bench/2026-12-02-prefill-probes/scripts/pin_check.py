#!/usr/bin/env python3
"""pin_check.py <port> <key> <rules>: /v1/status active_bytes before and after one request with a fixed system prompt
(<rules> rules long) and a short user message; what the prefix-cache entries really hold vs their logical size."""
import json, sys, time, urllib.request

port, key, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
H = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
def status():
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/status", headers=H), timeout=10) as r:
        return json.load(r)["memory"]
rules = [f"{i}. 如果邮件里提到第{i}类事项（例如编号 R{i:03d} 的流程、相关的审批、对账或排期），把它归到「类别{i % 12:02d}」，"
         f"并在理由里写明是哪一句话触发了这条规则；同时出现几条规则时，取编号小的那一条。" for i in range(1, n + 1)]
system = "你是公司的邮件分拣助手。读一封邮件，按下面的规则给出一个类别和一句理由，只输出 JSON。\n" + "\n".join(rules)
user = "主题：R007 流程的对账单\n王经理您好，上个月 R007 流程的对账单还差两张发票，财务说本周五前要补齐，麻烦您确认一下。——李娜"
time.sleep(3)
before = status()
body = {"model": "Qwen3.5-9B-4bit", "stream": False, "temperature": 0, "max_tokens": 24,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                                   data=json.dumps(body, ensure_ascii=False).encode(), headers=H), timeout=600) as r:
    usage = json.load(r)["usage"]
time.sleep(3)
after = status()
print(json.dumps({"usage": usage, "before": before, "after": after,
                  "active_delta_mb": round((after["active_bytes"] - before["active_bytes"]) / 1e6, 1)}, ensure_ascii=False))
