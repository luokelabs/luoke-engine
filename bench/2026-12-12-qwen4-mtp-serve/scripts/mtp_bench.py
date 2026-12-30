#!/usr/bin/env python3
"""serve --qwen4-mtp on vs off: one engine at a time (the machine cannot hold two copies of the model).

  mtp_bench.py run --bin B --models DIR --model ID --run RUNDIR --arm NAME --port P [--flags "a,b"]
                   --workload mail|plain [--payloads FILE] [--limit 12] [--reps 3] [--max-tokens 512]
  mtp_bench.py summary RUNDIR

Each run: start serve (loopback, random key), load the model, one short warm-up request (not counted), the workload
one request at a time (streamed), then stop the engine (only the PID this script started).
Writes RUNDIR/<arm>-<workload>-<n>.json: per request sizes and timings, answer hashes; the engine's log beside it.
Answers are kept only in RUNDIR/answers/ (not for publishing). Stdlib only."""
import ctypes
import hashlib
import http.client
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time

PLAIN = [
    "请写一篇大约一千五百字的文章，介绍一座江南小城一年四季的样子：春天的雨、夏天的河、秋天的桂花、冬天的早市。分段写，每段都要有具体的细节。",
    "请详细解释一台家用洗衣机从放水到甩干的整个工作过程，按步骤写，每一步说清楚里面的零件在做什么、为什么要这样设计，写得长一些。",
    "Write a long, detailed guide for someone planting their first vegetable garden: choosing the spot, preparing the soil, what to plant in spring, watering, pests, and harvest. Use several paragraphs.",
]


def footprint(pid):
    """(phys_footprint, lifetime max phys_footprint) of a process, bytes; rusage_info_v4 offsets 72 and 240."""
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.proc_pid_rusage.restype = ctypes.c_int
    buf = ctypes.create_string_buffer(1024)       # the struct is written here (rusage_info_v4 is under 400 bytes)
    if lib.proc_pid_rusage(pid, 4, ctypes.cast(buf, ctypes.c_void_p)) != 0:
        return None, None
    now = int.from_bytes(buf.raw[72:80], "little")
    peak = int.from_bytes(buf.raw[240:248], "little")
    return now, peak


def call(port, key, method, path, body=None, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request(method, path, body=None if body is None else json.dumps(body),
              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def stream(port, key, body):
    """Streamed chat: (answer, usage, seconds to first content, seconds first->last content, total seconds)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(body),
              headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit(f"HTTP {r.status}: {r.read()[:300]!r}")
    parts, usage, first, last = [], None, None, None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices", []):
            piece = (ch.get("delta") or {}).get("content")
            if piece:
                now = time.time()
                if first is None:
                    first = now
                last = now
                parts.append(piece)
    end = time.time()
    c.close()
    return "".join(parts), usage, (first or end) - t0, (last or end) - (first or end), end - t0


def run(a):
    os.makedirs(a["run"], exist_ok=True)
    os.makedirs(os.path.join(a["run"], "answers"), exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(a["run"], f"{a['arm']}-{a['workload']}-{n}.json")):
        n += 1
    tag = f"{a['arm']}-{a['workload']}-{n}"
    base = os.path.join(a["run"], tag + "-base")
    os.makedirs(base, exist_ok=True)
    key = secrets.token_hex(16)
    fd = os.open(os.path.join(base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"auth": {"api_key": key}}, f)
    port = int(a["port"])
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
        raise SystemExit(f"port {port} is already in use")
    except OSError:
        pass
    flags = [x for x in a.get("flags", "").split(",") if x]
    cmd = [a["bin"], "serve", "--base-path", base, "--model-dir", a["models"], "--host", "127.0.0.1", "--port", str(port),
           "--memory-guard-gb", "0"] + flags
    log_path = os.path.join(a["run"], tag + ".log")
    log = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    with open(os.path.join(a["run"], "pids.txt"), "a") as f:
        f.write(f"{p.pid} {tag}\n")
    out = {"arm": a["arm"], "workload": a["workload"], "flags": flags, "pid": p.pid, "requests": []}
    try:
        for _ in range(240):
            if p.poll() is not None:
                raise SystemExit(f"engine exited with {p.returncode}")
            try:
                st, _ = call(port, key, "GET", "/v1/models", timeout=5)
                if st != 200:
                    raise SystemExit(f"GET /v1/models: {st}")
                break
            except OSError:
                time.sleep(0.5)
        t = time.time()
        st, body = call(port, key, "POST", f"/v1/models/{a['model']}/load")
        if st != 200:
            raise SystemExit(f"load failed {st}: {body[:300]!r}")
        out["load_seconds"] = round(time.time() - t, 2)
        out["footprint_after_load"] = footprint(p.pid)
        stream(port, key, {"model": a["model"], "messages": [{"role": "user", "content": "你好，用一句话介绍你自己。"}],
                           "max_tokens": 24, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        if a["workload"] == "mail":
            rows = [json.loads(l) for l in open(a["payloads"]) if l.strip()][: int(a.get("limit", 12))]
            bodies = [dict(r, model=a["model"]) for r in rows]
            if "temperature" in a:
                bodies = [dict(b, temperature=float(a["temperature"])) for b in bodies]
        else:
            reps = int(a.get("reps", 1))
            bodies = [{"model": a["model"], "messages": [{"role": "user", "content": PLAIN[i % len(PLAIN)]}],
                       "max_tokens": int(a.get("max_tokens", 512)), "temperature": float(a.get("temperature", 0)),
                       "chat_template_kwargs": {"enable_thinking": False}} for i in range(len(PLAIN) * reps)]
        answers = []
        for i, b in enumerate(bodies):
            text, usage, ttft, decode, total = stream(port, key, b)
            u = usage or {}
            toks = u.get("completion_tokens", 0)
            out["requests"].append({
                "index": i, "prompt_tokens": u.get("prompt_tokens"), "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "completion_tokens": toks, "ttft": round(ttft, 3), "decode_seconds": round(decode, 3), "total_seconds": round(total, 3),
                "decode_tps": round((toks - 1) / decode, 2) if decode > 0 and toks > 1 else None,
                "answer_sha256": hashlib.sha256(text.encode()).hexdigest()[:16], "answer_chars": len(text)})
            answers.append(text)
            print(tag, i, toks, "tokens", out["requests"][-1]["decode_tps"], "tok/s", flush=True)
        out["footprint_end"] = footprint(p.pid)
        with open(os.path.join(a["run"], "answers", tag + ".json"), "w") as f:
            json.dump(answers, f, ensure_ascii=False)
    finally:
        try:
            os.kill(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        log.close()
    # the engine's own per-request lines
    out["mtp_lines"], out["draft_lines"] = parse_log(log_path)
    with open(os.path.join(a["run"], tag + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", tag, flush=True)


def parse_log(log_path):
    """Per-request lines of the engine log: mtp [tokens, passes, accepted, offered, cache from (-1: carried with the prefix cache), positions], drafts."""
    text = open(log_path).read()
    mtp = [m.groups() for m in re.finditer(r"qwen4 mtp: (\d+) tokens in (\d+) passes, (\d+)/(\d+) guesses accepted, its cache (?:from position (\d+)|carried over with the prefix cache) \((\d+) positions\)", text)]
    drafts = [m.groups() for m in re.finditer(r"chat \w+ draft: (\d+) tokens in (\d+) passes, (\d+)/(\d+) drafted tokens accepted", text)]
    return [[int(x) if x is not None else -1 for x in g] for g in mtp], [list(map(int, g)) for g in drafts]


def summary(rundir):
    files = sorted(f for f in os.listdir(rundir) if f.endswith(".json") and re.match(r".+-(mail|plain)-\d+\.json$", f))
    rows = []
    for f in files:
        d = json.load(open(os.path.join(rundir, f)))
        if os.path.exists(os.path.join(rundir, f[:-5] + ".log")):
            d["mtp_lines"], d["draft_lines"] = parse_log(os.path.join(rundir, f[:-5] + ".log"))
        reqs = d["requests"]
        toks = sum(r["completion_tokens"] for r in reqs)
        dec = sum(r["decode_seconds"] for r in reqs)
        dtoks = sum(r["completion_tokens"] - 1 for r in reqs)
        acc = sum(x[2] for x in d["mtp_lines"]); off = sum(x[3] for x in d["mtp_lines"])
        passes = sum(x[1] for x in d["mtp_lines"])
        rows.append((f[:-5], d["workload"], len(reqs), toks, dtoks / dec if dec else 0, sum(r["total_seconds"] for r in reqs),
                     f"{acc}/{off}" + (f" ({acc / off * 100:.1f}%)" if off else ""), passes,
                     (d.get("footprint_end") or [0, 0])[1] / 1e9, d.get("load_seconds")))
    print("run | workload | requests | tokens | decode tok/s | total s | mtp accepted | passes | lifetime max GB | load s")
    for r in rows:
        print(" | ".join(str(round(x, 2)) if isinstance(x, float) else str(x) for x in r))


def compare(rundir, a, b):
    """Answers of run a vs run b (tags like off0-mail-1): identical count, and for the rest the first differing character."""
    x = json.load(open(os.path.join(rundir, "answers", a + ".json")))
    y = json.load(open(os.path.join(rundir, "answers", b + ".json")))
    same, firsts = 0, []
    for s, t in zip(x, y):
        if s == t:
            same += 1
            continue
        i = next((k for k in range(min(len(s), len(t))) if s[k] != t[k]), min(len(s), len(t)))
        firsts.append(i)
    print(f"{a} vs {b}: {same}/{min(len(x), len(y))} identical; others differ from character {sorted(firsts)}")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        for pair in sys.argv[3:]:
            compare(sys.argv[2], *pair.split(":"))
        sys.exit(0)
    if sys.argv[1] == "summary":
        summary(sys.argv[2])
    else:
        args, i = {}, 2
        while i < len(sys.argv):
            args[sys.argv[i][2:].replace("-", "_")] = sys.argv[i + 1]
            i += 2
        run(args)
