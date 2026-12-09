#!/usr/bin/env python3
"""grammar_probe.py <port> <key> <order e.g. SML>: first-token time with no schema, then each schema 3 times (#295).
Every request starts with its own nonce, so the prefix cache never matches (cached_tokens stays 0)."""
import json, sys, time, urllib.request, uuid

port, key, order = sys.argv[1], sys.argv[2], sys.argv[3]

def obj(props, req=None):
    return {"type": "object", "properties": props, "required": req or list(props), "additionalProperties": False}

cats = [f"类别{i:02d}" for i in range(30)]
S = obj({"label": {"type": "string", "enum": ["垃圾", "工作", "个人"]}, "confidence": {"type": "number"}})
M = obj({"label": {"type": "string", "enum": cats[:12]}, "priority": {"type": "integer", "minimum": 1, "maximum": 5},
         "summary": {"type": "string"}, "needs_reply": {"type": "boolean"},
         "sender": obj({"name": {"type": "string"}, "org": {"type": "string"}}),
         "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
         "due": {"type": ["string", "null"]}, "language": {"type": "string", "enum": ["zh", "en", "ja", "other"]}})
props = {}
for i in range(12):
    props[f"field_{i:02d}"] = {"type": "string", "enum": cats}
for i in range(8):
    props[f"flag_{i:02d}"] = {"type": "boolean"}
for i in range(6):
    props[f"count_{i:02d}"] = {"type": "integer", "minimum": 0, "maximum": 1000}
props["items"] = {"type": "array", "items": obj({"name": {"type": "string"}, "qty": {"type": "integer"},
                                                  "unit": {"type": "string", "enum": ["个", "箱", "件", "kg"]},
                                                  "note": {"type": ["string", "null"]}}), "maxItems": 20}
props["contacts"] = {"type": "array", "items": obj({"name": {"type": "string"}, "email": {"type": "string"},
                                                     "role": {"type": "string", "enum": cats[:20]}})}
props["meta"] = obj({"source": {"type": "string"}, "version": {"type": "integer"},
                     "extra": obj({"a": {"type": "string"}, "b": {"type": "number"}, "c": {"type": "array", "items": {"type": "integer"}}})})
L = obj(props)
schemas = {"S": S, "M": M, "L": L}

def ask(schema, label):
    nonce = uuid.uuid4().hex[:12]
    body = {"model": "Qwen3.5-9B-4bit", "stream": True, "temperature": 0, "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": f"任务 {nonce}：读邮件，按要求输出 JSON。"},
                         {"role": "user", "content": "邮件：下周三下午两点在三号会议室开季度复盘会，请带上上季度的出货表和客户反馈汇总，有问题回复我。——王强"}]}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time(); first = None; usage = None; err = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            o = json.loads(line[5:])
            if "error" in o:
                err = o["error"]
            if o.get("usage"):
                usage = o["usage"]
            for ch in o.get("choices", []):
                if first is None and (ch.get("delta", {}).get("content")):
                    first = time.time() - t0
    print(json.dumps({"label": label, "ttft_ms": round(first * 1000, 1) if first else None, "total_ms": round((time.time() - t0) * 1000, 1),
                      "prompt_tokens": (usage or {}).get("prompt_tokens"),
                      "cached": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                      "schema_bytes": len(json.dumps(schema, ensure_ascii=False)) if schema else 0, "error": err}, ensure_ascii=False), flush=True)

for i in range(3):
    ask(None, f"none#{i+1}")
for k in order:
    for i in range(3):
        ask(schemas[k], f"{k}#{i+1}")
for i in range(2):
    ask(None, f"none-after#{i+1}")
