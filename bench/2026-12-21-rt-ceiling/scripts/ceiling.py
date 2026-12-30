"""Long prompts under a memory ceiling: the peak against the ceiling, the result, the time.

    python3 ceiling.py --bin <luoke-engine> --models <dir> --model <id> [--mails 640,2700] [--over 0.7,1.5,2.0,3.0]
                       [--cold] [--kind chat|stream|decisions|image] [--serve-args "..."] [--out results.jsonl]

One engine process per cell (peak_bytes is the highest since the process started). In each: load, a short
request (skipped with --cold), the ceiling set to what is active at rest plus so many GiB (the §7 interface),
the same long prompt twice, then a short request. Prints a JSON line per cell. Synthetic prompts only.
--kind: the long prompt as a chat request answered at once (the default), as a stream, as the messages of
/v1/decisions, or as a chat request that starts with a picture the program draws.
"""
import argparse
import base64
import http.client
import json
import os
import sys
import struct
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

GIB = 1024 ** 3


def prompt(mails):
    body = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, mails + 1))
    return [{"role": "user", "content": body + "一共多少封？只答数字。"}]


def png(side=96):
    """A picture drawn here: a gradient with a dark square."""
    rows = b""
    for y in range(side):
        rows += b"\x00" + b"".join(bytes((40, 40, 40) if side // 3 < x < 2 * side // 3 and side // 3 < y < 2 * side // 3 else (x * 255 // side, y * 255 // side, 128)) for x in range(side))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def with_picture(messages):
    url = "data:image/png;base64," + base64.b64encode(png()).decode()
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": messages[0]["content"]}]}]


def post(engine, path, body, headers):
    c = http.client.HTTPConnection("127.0.0.1", engine.port, timeout=3600)
    c.request("POST", path, body=json.dumps(body).encode(), headers=dict({"Content-Type": "application/json"}, **headers))
    r = c.getresponse()
    raw = r.read().decode("utf-8", "replace")
    c.close()
    try:
        return r.status, json.loads(raw), dict(r.getheaders())
    except ValueError:
        return r.status, raw, dict(r.getheaders())


def memory(engine):
    return engine.call("GET", "/v1/status")[1]["memory"]


def ask(engine, messages, kind, max_tokens=16):
    began = time.time()
    if kind == "decisions":
        body = {"model": engine.model, "messages": messages, "questions": [{"id": "meeting", "question": "这些邮件说的是开会的事吗？"}]}
        status, obj = engine.call("POST", "/v1/decisions", body)
        tokens = obj.get("usage", {}).get("prompt_tokens") if isinstance(obj, dict) else None
        if status == 507 and obj["error"].get("omlx_code") != "prefill_memory_aborted":
            status = "507 without the code"
        return status, round(time.time() - began, 1), tokens
    if kind == "image":
        messages = with_picture(messages)
    if kind == "stream":
        got = engine.stream({"messages": messages, "max_tokens": max_tokens})
        status = got.get("status", 200)
        if got.get("error") and status == 200:
            status = "200 then " + ("507" if "prefill_memory_aborted" in got["error"] else "error")
        tokens = (got.get("usage") or {}).get("prompt_tokens")
    else:
        status, obj = engine.call("POST", "/v1/chat/completions", {"model": engine.model, "messages": messages, "max_tokens": max_tokens})
        tokens = obj.get("usage", {}).get("prompt_tokens") if isinstance(obj, dict) else None
        if status == 507 and obj["error"].get("omlx_code") != "prefill_memory_aborted":
            status = "507 without the code"
    return status, round(time.time() - began, 1), tokens


ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--mails", default="640,2700")
ap.add_argument("--over", default="0.7,1.5,2.0,3.0")
ap.add_argument("--cold", action="store_true")
ap.add_argument("--kind", choices=("chat", "stream", "decisions", "image"), default="chat")
ap.add_argument("--serve-args", default="")
ap.add_argument("--out")
args = ap.parse_args()
for mails in [int(x) for x in args.mails.split(",")]:
    for over in [float(x) for x in args.over.split(",")]:
        engine = common.Engine(args.bin, args.models, args.model, args.serve_args).start()
        try:
            if not args.cold:
                ask(engine, [{"role": "user", "content": "你好"}], "chat", 8)
            rest = memory(engine)["active_bytes"]
            _, _, headers = post(engine, "/admin/api/login", {"api_key": engine.key}, {})
            cookie = headers.get("Set-Cookie", "").split(";")[0]
            ceiling = rest + over * GIB
            status, _, _ = post(engine, "/admin/api/global-settings", {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": ceiling / GIB}, {"Cookie": cookie})
            assert status == 200, status
            ceiling = memory(engine)["ceiling_bytes"]
            row = {"mails": mails, "over_gib": over, "cold": args.cold, "kind": args.kind, "rest_gib": round(rest / GIB, 2), "requests": []}
            for _ in range(2):
                status, secs, tokens = ask(engine, prompt(mails), args.kind)
                peak = memory(engine)["peak_bytes"]
                row["prompt_tokens"] = tokens or row.get("prompt_tokens")
                row["requests"].append({"status": status, "secs": secs, "peak_over_ceiling_gib": round((peak - ceiling) / GIB, 2)})
            row["short_after"] = ask(engine, [{"role": "user", "content": "你好"}], "chat", 8)[0]
            with open(engine.log_path) as f:
                row["dropped"] = [line.strip()[:160] for line in f if "dropped" in line]
        finally:
            engine.stop()
        line = json.dumps(row, ensure_ascii=False)
        print(line, flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(line + "\n")
