#!/usr/bin/env python3
"""req.py <port> <key> <model> <messages.json> <max_tokens> <text.out>: one streaming chat request, temperature 0, no thinking.
Prints one JSON line (start time, first token, total, usage, sha256 of the answer); the answer itself goes to <text.out>."""
import hashlib, json, sys, time, urllib.request

port, key, model, path, max_tokens, text_out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
body = {"model": model, "messages": json.load(open(path)), "stream": True, "temperature": 0, "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
start = time.time(); first = None; text = []; usage = None; err = None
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
                    first = time.time() - start
                text.append(piece)
total = time.time() - start
answer = "".join(text)
open(text_out, "w").write(answer)
print(json.dumps({"start": round(start, 2), "ttft": first, "total": total, "usage": usage, "error": err,
                  "answer_sha256": hashlib.sha256(answer.encode()).hexdigest()[:16], "answer_chars": len(answer)}))
