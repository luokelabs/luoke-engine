#!/usr/bin/env python3
"""grammar_bench.py <port> <key> <what> [label]: first-token times for requests with a JSON Schema (#295).

what:
  first  the first request with a schema after load, then the same schema twice more (one at a time)
  conc   16 requests at once, four ways, 3 rounds each: no schema; one schema all 16 share (compiled before);
         16 schemas never seen before (one each); 8 without a schema mixed with 8 new schemas (do the compiles
         hold up the others?)
Every request starts its system prompt with its own nonce, so the prefix cache never matches (cached_tokens stays 0).
Prints one JSON line per request: no request or answer text, only sizes and times."""
import hashlib, json, sys, threading, time, urllib.request, uuid

port, key, what = sys.argv[1], sys.argv[2], sys.argv[3]
label = sys.argv[4] if len(sys.argv) > 4 else ""


def obj(props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def schema(i):
    """The i-th schema: same shape as the small schema of the 12-02 probe, values differ so each compiles anew."""
    return obj({"label": {"type": "string", "enum": [f"垃圾{i}", f"工作{i}", f"个人{i}"]},
                "confidence": {"type": "number"}, "n": {"type": "integer", "minimum": 0, "maximum": 5 + i}})


def ask(s, tag, out):
    nonce = uuid.uuid4().hex[:12]
    body = {"model": "Qwen3.5-9B-4bit", "stream": True, "temperature": 0, "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": f"任务 {nonce}：读邮件，按要求输出 JSON。"},
                         {"role": "user", "content": "邮件：下周三下午两点在三号会议室开季度复盘会，请带上上季度的出货表和客户反馈汇总，有问题回复我。——王强"}]}
    if s is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": s}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    t0 = time.time(); first = None; usage = None; err = None; text = ""
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                o = json.loads(line[5:])
                if "error" in o:
                    err = str(o["error"])[:200]
                if o.get("usage"):
                    usage = o["usage"]
                for ch in o.get("choices", []):
                    piece = ch.get("delta", {}).get("content")
                    if piece:
                        text += piece
                        if first is None:
                            first = time.time() - t0
    except Exception as e:  # keep going: one failure is a data point
        err = str(e)[:200]
    rec = {"label": label, "what": what, "tag": tag, "ttft_ms": round(first * 1000, 1) if first else None,
           "total_ms": round((time.time() - t0) * 1000, 1), "prompt_tokens": (usage or {}).get("prompt_tokens"),
           "cached": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
           "answer_sha1": hashlib.sha1(text.encode()).hexdigest()[:12], "error": err}
    out.append(rec)
    return rec


def burst(schemas, tag):
    out = []
    threads = [threading.Thread(target=ask, args=(s, f"{tag}#{i}", out)) for i, s in enumerate(schemas)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in sorted(out, key=lambda r: r["tag"]):
        print(json.dumps(r, ensure_ascii=False), flush=True)


if what == "first":
    for i in range(3):
        print(json.dumps(ask(schema(0), f"S#{i + 1}", []), ensure_ascii=False), flush=True)
    print(json.dumps(ask(None, "none", []), ensure_ascii=False), flush=True)
elif what == "conc":
    ask(schema(1000), "warm", [])          # compiler built and the shared schema compiled before the bursts
    fresh = 2000
    for rnd in range(3):
        burst([None] * 16, f"r{rnd}-none")
        burst([schema(1000)] * 16, f"r{rnd}-same")
        burst([schema(fresh + i) for i in range(16)], f"r{rnd}-new")
        fresh += 16
        burst([None if i % 2 == 0 else schema(fresh + i) for i in range(16)], f"r{rnd}-mix")
        fresh += 16
else:
    sys.exit(f"unknown: {what}")
