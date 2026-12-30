#!/usr/bin/env python3
"""The tool-calling conversation of bench/2026-12-19-rt-switches/scripts/turns.py (agent, 10 requests,
temperature 0, 16 tokens each) through two builds of the engine: per request, cached_tokens of each
and whether the answers are the same once the stream's pieces are put together (the text, and each
tool call's name and arguments). The digests of turns.py are taken piece by piece, so they also
change when the same answer arrives cut at other places.

    turn_answers.py --old <luoke-engine> --new <luoke-engine> --models <dir> --model <name> --payloads <mail-samples.jsonl>

One line a request; no text of a request or an answer unless --show is given.
"""
import argparse
import hashlib
import http.client
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2026-12-19-rt-switches", "scripts"))
import common  # noqa: E402
import turns  # noqa: E402


def ask(engine, body):
    body = dict(body, model=engine.model, stream=True, stream_options={"include_usage": True})
    c = http.client.HTTPConnection("127.0.0.1", engine.port, timeout=1800)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body, ensure_ascii=False).encode(), headers=engine.headers())
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit("status %s: %s" % (r.status, r.read()[:300]))
    text, calls, pieces, usage, finish = "", {}, [], {}, None
    for raw in r:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line.startswith("data: ") or line[6:] == "[DONE]":
            continue
        obj = json.loads(line[6:])
        usage = obj.get("usage") or usage
        for ch in obj.get("choices", []):
            finish = ch.get("finish_reason") or finish
            d = ch.get("delta") or {}
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
            text += piece
            for t in d.get("tool_calls") or []:
                f = t.get("function") or {}
                call = calls.setdefault(t.get("index", 0), {"name": "", "arguments": ""})
                call["name"] += f.get("name") or ""
                call["arguments"] += f.get("arguments") or ""
                piece += json.dumps(f, ensure_ascii=False, sort_keys=True)
            if piece:
                pieces.append(piece)
    c.close()
    answer = {"text": text, "calls": [calls[i] for i in sorted(calls)], "finish": finish}
    return {"answer": answer, "pieces": len(pieces), "piece_digest": hashlib.sha256("\x00".join(pieces).encode()).hexdigest()[:16],
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")}


def run(binary, a, requests):
    engine = common.Engine(binary, a.models, a.model, a.serve_args)
    out = []
    try:
        engine.start()
        for messages, tools in requests:
            out.append(ask(engine, {"messages": messages, "temperature": 0, "max_tokens": 16, "tools": tools,
                                    "chat_template_kwargs": {"enable_thinking": False}}))
    finally:
        engine.stop()
    return out


def main():
    p = argparse.ArgumentParser()
    for name in ("old", "new", "models", "model", "payloads"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--serve-args", default="")
    p.add_argument("--show", action="store_true", help="print the answers that differ")
    a = p.parse_args()
    mails = [json.loads(line)["messages"][-1]["content"] for line in open(a.payloads, encoding="utf-8") if line.strip()]
    requests = turns.requests("agent", mails)
    old, new = run(a.old, a, requests), run(a.new, a, requests)
    again = run(a.new, a, requests)
    same = 0
    for turn, (x, y, z) in enumerate(zip(old, new, again)):
        equal = x["answer"] == y["answer"]
        same += equal
        print("turn %2d prompt %5s cached %5s / %5s completion %s / %s pieces %2d / %2d answer %s, cut %s, new build twice %s" % (
            turn + 1, y["prompt_tokens"], x["cached_tokens"], y["cached_tokens"], x["completion_tokens"], y["completion_tokens"],
            x["pieces"], y["pieces"], "same" if equal else "DIFFERENT",
            "same" if x["piece_digest"] == y["piece_digest"] else "different",
            "same" if y["answer"] == z["answer"] and y["piece_digest"] == z["piece_digest"] else "DIFFERENT"))
        if a.show and not equal:
            print("   old", json.dumps(x["answer"], ensure_ascii=False))
            print("   new", json.dumps(y["answer"], ensure_ascii=False))
    print("%d of %d answers the same" % (same, len(old)))


if __name__ == "__main__":
    main()
