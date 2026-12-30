"""What the engine's process takes while it reads and answers prompts of about 20,000 tokens.

    python3 footprint.py --bin <luoke-engine> --models <dir> --model <id> --label <name> --workload twice|three|small
                         --serve-args "--qwen4-experts-dir D --qwen4-experts-gb 4 --prefix-disk-mb 0 ..."
                         [--mails 362] [--max-tokens 400] [--env NAME=VALUE ...] [--trace <file>] [--out results.jsonl]

One engine process per call: load, a short request, then the workload, then a short request.
  twice   the same long prompt two times (the second resumes from the prefix cache)
  three   three long prompts, each different from its first token
  small   prompts of 20, 40 and 80 mails (about 1k, 2k and 4k tokens), each different
The process is watched from outside every 20 ms: its phys_footprint (what the system counts as the memory
of the process), the highest value while each request's prompt is read and while its answer is written, and
the highest since the process started as the system keeps it (ri_lifetime_max_phys_footprint).
--env sets environment variables for the engine (the probe build reads FP639_* ones, see probe.patch);
--trace keeps the engine's "trace" log lines (probe build with FP639_TRACE_MS) in a file.
Prints a JSON line. Synthetic prompts only.
"""
import argparse
import json
import os
import re
import signal
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

GIB = 1024 ** 3


def gib(n):
    return None if n is None else round(n / GIB, 3)


class Series:
    """The footprint every 20 ms, with the time of each look."""

    def __init__(self, pid):
        self.pid, self.rows, self.stop = pid, [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            u = common.usage(self.pid)
            if u:
                self.rows.append((time.perf_counter(), u["footprint"]))
            self.stop.wait(0.02)

    def high(self, since, until):
        seen = [f for t, f in self.rows if since <= t <= until]
        return max(seen) if seen else None

    def close(self):
        self.stop.set()
        self.thread.join(5)


def mails(turn, count):
    body = "".join(f"第 {turn} 轮第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, count + 1))
    return [{"role": "user", "content": "先看这些邮件：\n" + body + "把每一封的主题和时间逐条列出来。"}]


def now(engine):
    memory = engine.call("GET", "/v1/status")[1]["memory"]
    process = common.usage(engine.proc.pid) or {}
    return {"active_gib": gib(memory["active_bytes"]), "cache_gib": gib(memory["cache_bytes"]), "peak_gib": gib(memory["peak_bytes"]),
            "footprint_gib": gib(process.get("footprint")), "footprint_max_gib": gib(process.get("footprint_max"))}


ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--workload", choices=["twice", "three", "small"], required=True)
ap.add_argument("--serve-args", default="")
ap.add_argument("--mails", type=int, default=362)
ap.add_argument("--max-tokens", type=int, default=400)
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--trace")
ap.add_argument("--timeline")
ap.add_argument("--out")
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # so that the engine is stopped when this is
for pair in args.env:
    name, _, value = pair.partition("=")
    os.environ[name] = value
log = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"engine-{os.getpid()}.log")
engine = common.Engine(args.bin, args.models, args.model, args.serve_args, log_path=log).start()
series = Series(engine.proc.pid)
row = {"label": args.label, "workload": args.workload, "version": common.version(args.bin), "env": args.env,
       "serve_args": re.sub(r"(--qwen4-experts-dir) \S+", r"\1 <dir>", args.serve_args), "load_secs": engine.load_seconds}
try:
    row["loaded"] = now(engine)
    engine.stream({"messages": [{"role": "user", "content": "你好"}], "max_tokens": 8})
    time.sleep(1)
    row["rest"] = now(engine)
    plan = {"twice": [(0, args.mails), (0, args.mails)], "three": [(1, args.mails), (2, args.mails), (3, args.mails)],
            "small": [(1, 20), (2, 40), (3, 80)]}[args.workload]
    row["requests"] = []
    origin = time.perf_counter()
    row["origin_unix"] = round(time.time(), 3)
    for turn, count in plan:
        began = time.perf_counter()
        got = engine.stream({"messages": mails(turn, count), "max_tokens": args.max_tokens, "temperature": 0})
        if got.get("error") or got.get("status") != 200 or not got.get("ttft"):
            row["requests"].append({"status": got.get("status"), "error": got.get("error")})
            continue
        first, end = began + got["ttft"], began + got["total"]
        time.sleep(0.05)
        after = now(engine)
        row["requests"].append({
            "prompt_tokens": got["prompt_tokens"], "cached_tokens": got["cached_tokens"], "completion_tokens": got["completion_tokens"],
            "read_secs": round(got["ttft"], 2), "read_tps": round((got["prompt_tokens"] - (got["cached_tokens"] or 0)) / got["ttft"], 0),
            "write_tps": round((got["completion_tokens"] - 1) / (got["total"] - got["ttft"]), 1),
            "at_secs": [round(began - origin, 2), round(first - origin, 2), round(end - origin, 2)],
            "footprint_read_high_gib": gib(series.high(began, first)), "footprint_write_high_gib": gib(series.high(first, end + 0.05)),
            "answer_sha256": got["answer_sha256"], "after": after})
        time.sleep(1)
        row["requests"][-1]["settled"] = now(engine)
    engine.stream({"messages": [{"role": "user", "content": "你好"}], "max_tokens": 8})
    time.sleep(1)
    row["end"] = now(engine)
    row["footprint_sampled_high_gib"] = gib(series.high(origin, time.perf_counter()))
    if args.timeline:
        # 每 0.1 秒里的最高值，从第一条长请求发出算起
        buckets = {}
        for t, f in series.rows:
            if t >= origin:
                k = int((t - origin) * 10)
                buckets[k] = max(buckets.get(k, 0), f)
        with open(args.timeline, "w") as f:
            json.dump({"label": args.label, "workload": args.workload, "step_secs": 0.1,
                       "footprint_gib": [gib(buckets.get(k)) for k in range(max(buckets) + 1)]}, f)
finally:
    series.close()
    engine.log.flush()
    if args.trace:
        with open(log) as f, open(args.trace, "w") as out:
            out.writelines(line for line in f if line.startswith("trace "))
    with open(log) as f:
        row["log"] = [line.strip()[:200] for line in f if not line.startswith(("trace ", "luoke-engine "))][-12:]
    engine.stop()
    os.remove(log)
line = json.dumps(row, ensure_ascii=False)
print(line, flush=True)
if args.out:
    with open(args.out, "a") as f:
        f.write(line + "\n")
