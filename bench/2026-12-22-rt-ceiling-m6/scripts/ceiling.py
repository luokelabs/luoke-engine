"""Long prompts under a memory ceiling, experts mapped from files: the result, the time, the peaks.

    python3 ceiling.py --bin <luoke-engine> --models <dir> --model <id> --serve-args "--qwen4-experts-dir D --qwen4-experts-gb 4 --prefix-disk-mb 0"
                       [--mails 380,1530] [--over 0.7,1.0,1.5,2.0,3.0,none] [--base active|<GiB>] [--cold] [--out results.jsonl]

One engine process per cell. In each: load, a short request (skipped with --cold), the ceiling set to the
base plus so many GiB with the §7 interface ("none" leaves the engine without a ceiling), the same long
prompt twice, then a short request. The base is what /v1/status reports as active at rest (--base active,
as in bench/2026-12-21-rt-ceiling) or a number of GiB given here. Beside /v1/status the process is watched
from outside: its phys_footprint (what the system counts as the memory of the process) and the pages the
whole machine has wired, each at rest and at its highest during a request. Prints a JSON line per cell.
Synthetic prompts only.
"""
import argparse
import http.client
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

GIB = 1024 ** 3


def gib(n):
    return None if n is None else round(n / GIB, 3)


def prompt(mails):
    body = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, mails + 1))
    return [{"role": "user", "content": body + "一共多少封？只答数字。"}]


def post(engine, path, body, headers):
    c = http.client.HTTPConnection("127.0.0.1", engine.port, timeout=600)
    c.request("POST", path, body=json.dumps(body).encode(), headers=dict({"Content-Type": "application/json"}, **headers))
    r = c.getresponse()
    raw = r.read().decode("utf-8", "replace")
    c.close()
    try:
        return r.status, json.loads(raw), dict(r.getheaders())
    except ValueError:
        return r.status, raw, dict(r.getheaders())


def status_of(engine):
    return engine.call("GET", "/v1/status")[1]


def ask(engine, messages, max_tokens=16):
    began = time.time()
    status, obj = engine.call("POST", "/v1/chat/completions", {"model": engine.model, "messages": messages, "max_tokens": max_tokens}, timeout=1500)
    tokens = obj.get("usage", {}).get("prompt_tokens") if isinstance(obj, dict) else None
    cached = (obj.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens") if isinstance(obj, dict) else None
    if status == 507 and obj["error"].get("omlx_code") != "prefill_memory_aborted":
        status = "507 without the code"
    return status, round(time.time() - began, 1), tokens, cached


def set_ceiling(engine, gigabytes):
    _, _, headers = post(engine, "/admin/api/login", {"api_key": engine.key}, {})
    cookie = headers.get("Set-Cookie", "").split(";")[0]
    status, _, _ = post(engine, "/admin/api/global-settings", {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": gigabytes}, {"Cookie": cookie})
    assert status == 200, status
    return status_of(engine)["memory"]["ceiling_bytes"]


def snapshot(engine):
    """What is held now: /v1/status, and the process and the machine as the system counts them."""
    memory = status_of(engine)["memory"]
    process = common.usage(engine.proc.pid) or {}
    machine = common.system_memory()
    return {"active_gib": gib(memory["active_bytes"]), "cache_gib": gib(memory["cache_bytes"]), "peak_gib": gib(memory["peak_bytes"]),
            "footprint_gib": gib(process.get("footprint")), "footprint_max_gib": gib(process.get("footprint_max")),
            "resident_gib": gib(process.get("resident")), "machine_wired_gib": gib(machine["wired"]), "swap_used_mb": machine["swap_used_mb"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mails", default="380,1530")
    ap.add_argument("--over", default="0.7,1.0,1.5,2.0,3.0,none")
    ap.add_argument("--base", default="active")
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--serve-args", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--out")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # so that the engine is stopped when this is
    for mails in [int(x) for x in args.mails.split(",")]:
        for over in [None if x == "none" else float(x) for x in args.over.split(",")]:
            engine = common.Engine(args.bin, args.models, args.model, args.serve_args).start()
            watch = common.Watch(engine.proc.pid)
            try:
                row = {"mails": mails, "over_gib": over, "base": args.base, "cold": args.cold, "note": args.note, "serve_args": args.serve_args.replace(os.path.expanduser("~"), "~"),
                       "load_secs": engine.load_seconds, "loaded": snapshot(engine)}
                if not args.cold:
                    row["short_before"] = ask(engine, [{"role": "user", "content": "你好"}], 8)[0]
                time.sleep(1)
                watch.take()
                row["rest"] = snapshot(engine)
                ceiling = None
                if over is not None:
                    base = status_of(engine)["memory"]["active_bytes"] if args.base == "active" else float(args.base) * GIB
                    ceiling = set_ceiling(engine, (base + over * GIB) / GIB)
                row["ceiling_gib"] = gib(ceiling)
                row["requests"] = []
                for _ in range(2):
                    status, secs, tokens, cached = ask(engine, prompt(mails))
                    high, now = watch.take(), snapshot(engine)
                    row["prompt_tokens"] = tokens or row.get("prompt_tokens")
                    row["requests"].append({
                        "status": status, "secs": secs, "cached_tokens": cached, "peak_gib": now["peak_gib"],
                        "peak_over_ceiling_gib": None if ceiling is None else round(now["peak_gib"] - ceiling / GIB, 2),
                        "footprint_high_gib": gib(high.get("footprint")), "footprint_max_gib": now["footprint_max_gib"],
                        "resident_high_gib": gib(high.get("resident")), "machine_wired_high_gib": gib(high.get("wired")),
                        "swap_used_high_mb": high.get("swap_used_mb"), "after": now})
                row["short_after"] = ask(engine, [{"role": "user", "content": "你好"}], 8)[0]
                row["end"] = snapshot(engine)
                row["reclaimed"] = status_of(engine)["models"][0].get("reclaimed")
                with open(engine.log_path) as f:
                    row["dropped"] = [line.strip()[:160] for line in f if "dropped" in line]
            finally:
                watch.close()
                engine.stop()
            line = json.dumps(row, ensure_ascii=False)
            print(line, flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(line + "\n")


main()
