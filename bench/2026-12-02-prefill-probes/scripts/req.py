#!/usr/bin/env python3
"""req.py <port> <key> <messages.json> [max_tokens] [extra-json]: one streaming chat request; prints one JSON line."""
import json, sys, time, urllib.request

port, key, path = sys.argv[1], sys.argv[2], sys.argv[3]
max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 64
extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
body = {"model": "Qwen3.5-9B-4bit", "messages": json.load(open(path)), "stream": True, "temperature": 0,
        "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
body.update(extra)
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
t0 = time.time(); first = None; text = []; usage = None; err = None
with urllib.request.urlopen(req, timeout=3600) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if "error" in obj:
            err = obj["error"]; break
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            d = ch.get("delta", {})
            piece = d.get("content") or d.get("reasoning_content") or ""
            if piece:
                if first is None:
                    first = time.time() - t0
                text.append(piece)
total = time.time() - t0
print(json.dumps({"ttft": first, "total": total, "usage": usage, "error": err, "text": "".join(text)}, ensure_ascii=False))
