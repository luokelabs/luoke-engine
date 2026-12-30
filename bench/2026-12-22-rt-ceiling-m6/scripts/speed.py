"""A long prompt and 400 tokens of answer, three times: tokens a second read and written, with a ceiling or without.

    python3 speed.py --bin <luoke-engine> --models <dir> --model <id> --serve-args "..." [--over none|<GiB>] [--mails 380] [--rounds 3]

--over is how far the ceiling is above what /v1/status reports as active at rest (after a short request);
"none" leaves the engine without one. Each round has a prompt of its own (nothing resumed). A rough look:
one process, no repeats of it.
"""
import argparse
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

GIB = 1024 ** 3

ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--serve-args", default="")
ap.add_argument("--over", default="none")
ap.add_argument("--mails", type=int, default=380)
ap.add_argument("--rounds", type=int, default=3)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
engine = common.Engine(args.bin, args.models, args.model, args.serve_args).start()
watch = common.Watch(engine.proc.pid)
try:
    engine.stream({"messages": [{"role": "user", "content": "你好"}], "max_tokens": 8})
    time.sleep(1)
    memory = engine.call("GET", "/v1/status")[1]["memory"]
    ceiling = None
    if args.over != "none":
        c = common.http.client.HTTPConnection("127.0.0.1", engine.port, timeout=60)
        c.request("POST", "/admin/api/login", body=json.dumps({"api_key": engine.key}).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        cookie = (r.getheader("Set-Cookie") or "").split(";")[0]
        c.request("POST", "/admin/api/global-settings", body=json.dumps({"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": memory["active_bytes"] / GIB + float(args.over)}).encode(),
                  headers={"Content-Type": "application/json", "Cookie": cookie})
        r = c.getresponse()
        r.read()
        assert r.status == 200, r.status
        c.close()
        ceiling = engine.call("GET", "/v1/status")[1]["memory"]["ceiling_bytes"]
    watch.take()
    rows = []
    for turn in range(args.rounds):
        body = "".join(f"第 {turn} 轮第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, args.mails + 1))
        got = engine.stream({"messages": [{"role": "user", "content": "先看这些邮件：\n" + body + "把每一封的主题和时间逐条列出来。"}], "max_tokens": 400, "temperature": 0})
        if got.get("error") or got.get("status") != 200 or not got.get("ttft"):
            rows.append({"status": got.get("status"), "error": got.get("error")})
            continue
        high = watch.take()
        rows.append({"prompt_tokens": got["prompt_tokens"], "completion_tokens": got["completion_tokens"],
                     "read_tps": round(got["prompt_tokens"] / got["ttft"], 0),
                     "write_tps": round((got["completion_tokens"] - 1) / (got["total"] - got["ttft"]), 1),
                     "footprint_high_gib": round(high.get("footprint", 0) / GIB, 3)})
    end = engine.call("GET", "/v1/status")[1]
    print(json.dumps({"version": common.version(args.bin), "over_gib": None if args.over == "none" else float(args.over),
                      "rest_active_gib": round(memory["active_bytes"] / GIB, 3), "ceiling_gib": None if ceiling is None else round(ceiling / GIB, 3),
                      "peak_gib": round(end["memory"]["peak_bytes"] / GIB, 3), "reclaimed": end["models"][0].get("reclaimed"), "rounds": rows}, ensure_ascii=False))
finally:
    watch.close()
    engine.stop()
