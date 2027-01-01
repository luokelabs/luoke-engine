#!/usr/bin/python3 -I
"""work.py --root R --name N --ballast-gb G [--no-engine] [-- extra serve flags]

One run: the probes and the sampler start, then the engine in R/engine (LK_ENGINE_DIR names another folder under R)
is started the way its quick start says (`luoke-engine serve`, plus the extra flags if any; HOME points into R so its
folder is R/home/Library/Application Support/LuokeEngine, where the model has to be already), a model is loaded and
a fixed list of requests is sent. Each step's start and end go to marks.jsonl. R/gpuprobe is gpuprobe.swift compiled
(`xcrun swiftc -O gpuprobe.swift -o R/gpuprobe`)."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# which build under --root to start: "engine" is the released one
ENGINE_DIR = os.environ.get("LK_ENGINE_DIR", "engine")
sys.path.insert(0, HERE)
import common as bench  # noqa: E402

PORT = 8000
MODEL = "qwen4-3bit"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ballast-gb", type=float, default=0)
    ap.add_argument("--no-engine", action="store_true")
    ap.add_argument("--short", action="store_true", help="skip the 16k prompt and the concurrent round")
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()
    out = os.path.join(a.root, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    marks = open(os.path.join(out, "marks.jsonl"), "a", buffering=1)
    results = open(os.path.join(out, "results.jsonl"), "a", buffering=1)

    def mark(phase, event, **kw):
        marks.write(json.dumps({"t": round(time.time(), 3), "phase": phase, "event": event, **kw}) + "\n")
        print(time.strftime("%T"), phase, event, kw or "", flush=True)

    kids = []

    def spawn(cmd, log, env=None):
        p = subprocess.Popen(cmd, stdout=open(os.path.join(out, log), "ab"), stderr=subprocess.STDOUT, env=env)
        kids.append(p)
        return p

    def cleanup(*_):
        for p in reversed(kids):
            if p.poll() is None:
                p.terminate()
        t = time.time()
        for p in kids:
            try:
                p.wait(timeout=max(0.1, 40 - (time.time() - t)))
            except subprocess.TimeoutExpired:
                p.kill()

    def bail(*_):
        mark("run", "interrupted")
        cleanup()
        sys.exit(130)

    signal.signal(signal.SIGTERM, bail)
    signal.signal(signal.SIGINT, bail)
    signal.signal(signal.SIGHUP, bail)

    def phase(name, seconds):
        mark(name, "start")
        time.sleep(seconds)
        mark(name, "end")

    try:
        spawn(["/usr/bin/python3", "-I", os.path.join(HERE, "sampler.py"), os.path.join(out, "sys.jsonl"),
               os.path.join(a.root, ENGINE_DIR)], "sampler.log")
        spawn([os.path.join(a.root, "gpuprobe"), os.path.join(out, "gpu.jsonl")], "gpuprobe.log")
        mark("ballast", "start", gb=a.ballast_gb)
        spawn(["/usr/bin/python3", "-I", os.path.join(HERE, "probe.py"), "--gb", str(a.ballast_gb), "--out",
               os.path.join(out, "probe.jsonl")], "probe.log")
        pj = os.path.join(out, "probe.jsonl")
        t = time.time()
        while not (os.path.exists(pj) and os.path.getsize(pj) > 0):
            if time.time() - t > 300:
                raise RuntimeError("ballast did not fill")
            time.sleep(0.5)
        mark("ballast", "end")
        phase("baseline", 25)
        if a.no_engine:
            phase("no_engine", 60)
            return

        home = os.path.join(a.root, "home")
        env = dict(os.environ, HOME=home)
        eng = os.path.join(a.root, ENGINE_DIR, "luoke-engine")
        mark("starting", "start", cmd=[eng, "serve"] + a.extra)
        t0 = time.time()
        ep = spawn([eng, "serve"] + a.extra, "engine.log", env=env)
        sj = os.path.join(home, "Library/Application Support/LuokeEngine/settings.json")
        while True:
            if ep.poll() is not None:
                raise RuntimeError(f"engine exited {ep.returncode}")
            if os.path.exists(sj):
                bench.API_KEY = json.load(open(sj))["auth"]["api_key"]
                st, _ = bench.get_json(PORT, "/v1/models", timeout=2)
                if st == 200:
                    break
            if time.time() - t0 > 120:
                raise RuntimeError("engine not ready in 120 s")
            time.sleep(0.2)
        mark("starting", "end", seconds=round(time.time() - t0, 2), pid=ep.pid)
        phase("idle_empty", 15)

        mark("load", "start")
        t0 = time.time()
        st, body = bench.post_json(PORT, f"/v1/models/{MODEL}/load", {}, timeout=900)
        mark("load", "end", seconds=round(time.time() - t0, 2), status=st, body=body if st != 200 else None)
        if st != 200:
            raise RuntimeError(f"load {st}: {body}")

        def one(kind, messages, max_tokens):
            mark(kind, "start")
            r = bench.stream_chat(PORT, MODEL, messages, max_tokens, timeout=900)
            u = r.get("usage") or {}
            row = {"kind": kind, "ttft": r.get("ttft"), "t_end": r.get("t_end"), "prompt_tokens": u.get("prompt_tokens"),
                   "completion_tokens": u.get("completion_tokens"), "finish": r.get("finish"), "error": r.get("error")}
            if r.get("ttft") is not None and u.get("completion_tokens", 0) > 1 and r["t_last"] > r["t_first"]:
                row["decode_tps"] = round((u["completion_tokens"] - 1) / (r["t_last"] - r["t_first"]), 2)
            if r.get("ttft") and u.get("prompt_tokens"):
                row["prefill_tps"] = round(u["prompt_tokens"] / r["ttft"], 1)
            results.write(json.dumps(row) + "\n")
            mark(kind, "end", **{k: row.get(k) for k in ("ttft", "decode_tps", "prefill_tps", "prompt_tokens", "error")})
            return row

        one("first", [{"role": "user", "content": "Reply with OK."}], 4)
        phase("idle_loaded", 20)
        for i in range(2):
            one("decode", bench.decode_prompt(i), 256)
        one("prefill_1k", bench.prefill_prompt(1000, 0), 16)
        one("prefill_4k", bench.prefill_prompt(4000, 0), 16)
        if not a.short:
            one("prefill_16k", bench.prefill_prompt(16000, 0), 16)
            mark("conc4", "start")
            rows = [None] * 4

            def go(i):
                r = bench.stream_chat(PORT, MODEL, bench.conc_prompt(i, 0), 192, timeout=900)
                u = r.get("usage") or {}
                rows[i] = {"ttft": r.get("ttft"), "t_end": r.get("t_end"), "completion_tokens": u.get("completion_tokens"),
                           "error": r.get("error")}
            th = [threading.Thread(target=go, args=(i,)) for i in range(4)]
            t0 = time.time()
            [x.start() for x in th]
            [x.join() for x in th]
            wall = time.time() - t0
            total = sum((r or {}).get("completion_tokens") or 0 for r in rows)
            results.write(json.dumps({"kind": "conc4", "wall": round(wall, 2), "total_tokens": total,
                                      "agg_tps": round(total / wall, 1), "rows": rows}) + "\n")
            mark("conc4", "end", agg_tps=round(total / wall, 1))
        phase("idle_after", 20)
        st, status = bench.get_json(PORT, "/v1/status", timeout=10)
        json.dump(status, open(os.path.join(out, "status.json"), "w"))
        u = bench.rusage(ep.pid)
        mark("engine", "rusage", **(u or {}))
        mark("stop", "start")
        ep.terminate()
        try:
            ep.wait(timeout=40)
        except subprocess.TimeoutExpired:
            ep.kill()
        mark("stop", "end", code=ep.returncode)
        phase("after_stop", 12)
    except Exception as e:  # noqa: BLE001
        mark("run", "failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        cleanup()
        mark("run", "done")


main()
