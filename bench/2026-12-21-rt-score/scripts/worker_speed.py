"""Time a line worker: start to ready, start to the first reply, rounds of a request file, memory.

    python3 worker_speed.py --requests <file.jsonl> [--rounds 3] -- <worker command...>

The worker runs under /usr/bin/time -l, whose report (stderr) gives the process's peaks.
Prints one JSON line.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument("--requests", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("command", nargs=argparse.REMAINDER)
args = ap.parse_args()
command = args.command[1:] if args.command[:1] == ["--"] else args.command
with open(args.requests, encoding="utf-8") as f:
    requests = [line for line in f if line.strip()]

errors = tempfile.TemporaryFile(mode="w+")
began = time.time()
proc = subprocess.Popen(["/usr/bin/time", "-l"] + command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, text=True, encoding="utf-8")
ready = json.loads(proc.stdout.readline())
to_ready = time.time() - began


def ask(line):
    proc.stdin.write(line if line.endswith("\n") else line + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


first = ask(requests[0])
to_first = time.time() - began
rounds, failed, sound, units = [], 0, 0.0, 0
for _ in range(args.rounds):
    start = time.time()
    sound, units = 0.0, 0
    for line in requests:
        reply = ask(line)
        failed += "error" in reply
        sound += reply.get("audio_secs", 0.0)
        units += len(reply.get("vectors", []))
    rounds.append(time.time() - start)
ping = ask('{"op": "ping"}')
proc.stdin.close()
code = proc.wait(timeout=60)
errors.seek(0)
report = errors.read()


def peak(name):
    found = re.search(r"(\d+)\s+" + name, report)
    return int(found.group(1)) >> 20 if found else None


print(json.dumps({
    "ready_secs": round(to_ready, 2),
    "first_reply_secs": round(to_first, 2),
    "requests": len(requests),
    "round_secs": [round(r, 3) for r in rounds],
    "requests_per_sec": [round(len(requests) / r, 1) for r in rounds],
    "vectors_per_round": units,
    "sound_secs_per_round": round(sound, 2),
    "error_replies": failed,
    "peak_footprint_mb": peak("peak memory footprint"),
    "max_rss_mb": peak("maximum resident set size"),
    "ping_peak_mb": ping.get("peak_mb"),
    "ping_active_mb": ping.get("active_mb"),
    "exit": code,
    "ready": {k: v for k, v in ready.items() if k in ("backend", "module", "media", "audio")},
}, ensure_ascii=False))
