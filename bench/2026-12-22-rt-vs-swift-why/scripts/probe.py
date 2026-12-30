#!/usr/bin/env python3
"""Start one engine, run a fixed sequence of requests against it, record where the time and the memory go. Stdlib only.

  python3 -I probe.py --bin <luoke-engine> --models <dir> --model <name> --base <dir> --label <name> --out <file.json>
                      [--serve-args "..."] [--port 18190] [--decode-tokens 512] [--phases first,decode,prefill]

What it records, for the engine process (its own PID; no sudo):
  - start to ready, the load call, and what the process used during each (CPU seconds, bytes read from disk, page-ins);
  - `first`: three prompts of the same length and different text, 16 tokens each, right after loading
    (the first request of a process against the second and third);
  - `decode`: three prompts, N tokens each, streamed. For each: the arrival time of every text chunk, so that
    the number of forward passes can be counted from the gaps (tokens decided in one pass arrive together),
    and the CPU seconds the process used while generating;
  - `prefill`: prompts of 4k and 16k tokens, two of each, one token out: time to the first token, CPU seconds;
  - `phys_footprint` sampled every 0.2 s with the phase it fell in, and the process's lifetime maximum.
All prompts are synthetic (fixed seeds). The engine is started in its own process group and stopped by that group only.
"""
import argparse
import ctypes
import http.client
import json
import os
import random
import shlex
import signal
import subprocess
import threading
import time


class _RUsage(ctypes.Structure):  # <sys/resource.h> rusage_info_v4
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
        "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
        "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
        "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive", "ri_billed_system_time",
        "ri_serviced_system_time", "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles",
        "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time")]


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_tb = _Timebase()
_libc.mach_timebase_info(ctypes.byref(_tb))
_TICK = _tb.numer / _tb.denom / 1e9


def rusage(pid):
    u = _RUsage()
    if _proc.proc_pid_rusage(int(pid), 4, ctypes.byref(u)) != 0:
        return None
    return {"fp": u.ri_phys_footprint, "fp_max": u.ri_lifetime_max_phys_footprint,
            "user": u.ri_user_time * _TICK, "sys": u.ri_system_time * _TICK,
            "rd": u.ri_diskio_bytesread, "wr": u.ri_diskio_byteswritten, "pageins": u.ri_pageins,
            "instr": u.ri_instructions, "cycles": u.ri_cycles, "wakeups": u.ri_interrupt_wkups + u.ri_pkg_idle_wkups}


def delta(a, b):
    """What the process used between two snapshots."""
    if not a or not b:
        return None
    return {"cpu_user": round(b["user"] - a["user"], 4), "cpu_sys": round(b["sys"] - a["sys"], 4),
            "read_bytes": b["rd"] - a["rd"], "written_bytes": b["wr"] - a["wr"], "pageins": b["pageins"] - a["pageins"],
            "instructions": b["instr"] - a["instr"], "cycles": b["cycles"] - a["cycles"],
            "wakeups": b["wakeups"] - a["wakeups"], "fp_after": b["fp"]}


WORDS = ("harbor lantern meadow copper river granite orchard signal timber valley window compass engine garden "
         "station bridge market ladder kettle anchor candle ribbon saddle tunnel violin walnut yonder zephyr").split()
ADJ = "quiet amber distant narrow hollow bright crooked gentle heavy silver".split()
VERBS = "follows carries crosses guards mends counts opens watches gathers leaves".split()


def synth_text(n_words, seed):
    r = random.Random(seed)
    out, k = [], 0
    while k < n_words:
        ln = r.randint(8, 16)
        s = [r.choice(ADJ).capitalize(), r.choice(WORDS), r.choice(VERBS), "the", r.choice(ADJ), r.choice(WORDS)]
        while len(s) < ln:
            s += [r.choice(("near", "beyond", "with", "under", "after", "before", "and")), "the", r.choice(WORDS)]
        out.append(" ".join(s) + ".")
        k += len(s)
        if r.random() < 0.12:
            out.append(f"Entry {r.randint(100, 9999)} was logged on day {r.randint(1, 365)}.\n")
    return " ".join(out)


def prefill_prompt(tokens, run):
    seed = 9_000_000 + tokens * 10 + run
    body = synth_text(int(tokens * 0.78), seed)
    return [{"role": "user", "content": f"Log {seed}.\n\n{body}\n\nIn one short sentence, what is the most common word in the log above?"}]


TOPICS = ["a lighthouse keeper who finds a map hidden in the wall of the lighthouse",
          "two engineers repairing a tram line in a mountain town during the first snow",
          "a young cartographer who travels down a river to measure its length"]


def decode_prompt(run):
    return [{"role": "user", "content": f"Write a long, detailed story of at least 900 words about {TOPICS[run % 3]}. "
             "Use plain prose with several paragraphs and no headings or lists."}]


class Client:
    def __init__(self, port, key):
        self.port, self.key = port, key

    def headers(self):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        return h

    def get(self, path, timeout=5):
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            c.request("GET", path, headers=self.headers())
            r = c.getresponse()
            b = r.read()
            c.close()
            return r.status, b
        except Exception as e:  # noqa: BLE001
            return None, str(e).encode()

    def post(self, path, body, timeout=900):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request("POST", path, body=json.dumps(body).encode(), headers=self.headers())
        r = c.getresponse()
        b = r.read()
        c.close()
        return r.status, b

    def chat(self, model, messages, max_tokens, timeout=1800):
        """Streamed, temperature 0, thinking off. Returns arrival times of the text chunks (seconds from sending)."""
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        res = {"arrivals": [], "text": "", "usage": None, "finish": None, "error": None}
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers=self.headers())
        r = c.getresponse()
        if r.status != 200:
            res["error"] = f"HTTP {r.status}: {r.read()[:300].decode(errors='replace')}"
            return res
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            now = time.perf_counter() - t0
            if d.get("usage"):
                res["usage"] = d["usage"]
            for ch in d.get("choices") or []:
                txt = (ch.get("delta") or {}).get("content") or ""
                if txt:
                    res["arrivals"].append(round(now, 5))
                    res["text"] += txt
                if ch.get("finish_reason"):
                    res["finish"] = ch["finish_reason"]
        res["total_s"] = round(time.perf_counter() - t0, 5)
        c.close()
        return res


class Sampler(threading.Thread):
    """phys_footprint every 0.2 s, with the phase it fell in."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.phase, self.peaks, self.stop = pid, "start", {}, False

    def run(self):
        while not self.stop:
            u = rusage(self.pid)
            if u:
                self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), u["fp"])
            time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve-args", default="")
    ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--decode-tokens", type=int, default=512)
    ap.add_argument("--phases", default="first,decode,prefill")
    ap.add_argument("--sample", default="", help="first1,decode1 ...: take stack samples of the engine during these requests")
    a = ap.parse_args()
    phases = a.phases.split(",")

    os.makedirs(a.base, exist_ok=True)
    home, tmp = os.path.join(a.base, "home"), os.path.join(a.base, "tmp")
    os.makedirs(home, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    settings = os.path.join(a.base, "settings.json")
    if not os.path.exists(settings):
        import secrets
        fd = os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": secrets.token_hex(24)}}, f)
    key = json.load(open(settings))["auth"]["api_key"]
    cmd = [a.bin, "serve", "--base-path", a.base, "--model-dir", a.models, "--host", "127.0.0.1", "--port", str(a.port),
           "--memory-guard-gb", "0"] + shlex.split(a.serve_args)
    out = {"label": a.label, "serve_args": a.serve_args, "decode_tokens": a.decode_tokens, "requests": []}
    log = open(a.out + ".engine.log", "wb")
    env = dict(os.environ, HOME=home, TMPDIR=tmp + "/")
    t_start = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    cl = Client(a.port, key)
    sampler = Sampler(p.pid)
    sampler.start()
    try:
        while time.perf_counter() - t_start < 120:
            if p.poll() is not None:
                raise RuntimeError(f"engine exited {p.returncode}")
            if cl.get("/v1/models")[0] == 200:
                break
            time.sleep(0.05)
        out["ready_s"] = round(time.perf_counter() - t_start, 3)
        r0 = rusage(p.pid)
        out["ready_used"] = delta({k: 0 for k in r0}, r0)
        sampler.phase = "load"
        t = time.perf_counter()
        st, body = cl.post(f"/v1/models/{a.model}/load", {})
        out["load_s"] = round(time.perf_counter() - t, 3)
        if st != 200:
            raise RuntimeError(f"load {st}: {body[:300]!r}")
        r1 = rusage(p.pid)
        out["load_used"] = delta(r0, r1)

        def one(kind, messages, max_tokens, **tags):
            sampler.phase = kind
            name = kind + str(tags.get("order", tags.get("run", "")))
            if name in a.sample.split(","):
                # 这条请求进行时每毫秒取一次进程各线程的调用栈（系统自带的 sample，只对自己的进程）；取样会拖慢这条请求，它的用时不算数
                secs = "8" if kind == "first" else "4"
                subprocess.Popen(["/usr/bin/sample", str(p.pid), secs, "1", "-file", f"{a.out}.{name}.sample.txt"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                tags["sampled"] = True
                time.sleep(0.3)
            before = rusage(p.pid)
            res = cl.chat(a.model, messages, max_tokens)
            after = rusage(p.pid)
            u = res.get("usage") or {}
            row = {"kind": kind, **tags, "error": res["error"], "total_s": res.get("total_s"),
                   "first_s": res["arrivals"][0] if res["arrivals"] else None,
                   "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                   "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                   "used": delta(before, after), "finish": res["finish"]}
            if kind == "decode":
                row["arrivals"] = res["arrivals"]
                row["text"] = res["text"]
            out["requests"].append(row)
            print(a.label, kind, tags, "total", row["total_s"], "first", row["first_s"], "prompt", row["prompt_tokens"],
                  "out", row["completion_tokens"], "cpu", row["used"] and round(row["used"]["cpu_user"] + row["used"]["cpu_sys"], 3),
                  flush=True)

        if "first" in phases:
            for i in range(3):
                one("first", prefill_prompt(800, 100 + i), 16, order=i + 1)
        if "decode" in phases:
            for i in range(3):
                one("decode", decode_prompt(i), a.decode_tokens, run=i)
        if "prefill" in phases:
            for n in (4096, 16384):
                for i in range(2):
                    one("prefill", prefill_prompt(n, i), 1, length=n, run=i)
        sampler.phase = "end"
        st, body = cl.get("/v1/status")
        if st == 200:
            try:
                out["status"] = json.loads(body)
            except ValueError:
                pass
        last = rusage(p.pid)
        out["lifetime_max_fp"] = last["fp_max"] if last else None
    except Exception as e:  # noqa: BLE001
        out["failed"] = f"{type(e).__name__}: {e}"
        print(a.label, "FAILED", out["failed"], flush=True)
    finally:
        sampler.stop = True
        out["peak_by_phase"] = sampler.peaks
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=40)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait(timeout=10)
        log.close()
        with open(a.out, "w") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
