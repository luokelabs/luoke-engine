#!/usr/bin/env python3
"""cmp3 bench: start one engine from engines.json, measure it, stop it. Stdlib only (macOS system Python 3.9).

  python3 -I serve_bench.py --engine main --round 1 [--phases perf,conc,quality] [--quality-set rewrite]

Every engine gets the same requests: temperature 0, thinking off through chat_template_kwargs.enable_thinking=false
(the switch luoke-mail sends), the same synthetic prompts (fixed seeds), streaming with usage. The engine is started
in its own process group and stopped by that group only (our own PIDs). The caller must hold the machine lock and
pass its token in CMP3_LOCK_TOKEN; bench.py refuses to load a model otherwise.

Writes <out>/<engine>/r<round>/: meta.json, samples.jsonl (1 s resource samples), requests.jsonl, summary.json,
engine.log, quality/ (run_triage output).
"""
from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["CMP3_ROOT"]          # 放引擎、模型、结果的目录
API_KEY = None   # engines whose API needs a key (spec "settings_file"): read or made in main()
LOCK_OWNER = os.environ["CMP3_LOCK_OWNER"]   # 机器锁的 owner 文件：第一栏是拿着锁的令牌

# ---------------------------------------------------------------- per-process accounting (no sudo)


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


def rusage(pid: int):
    u = _RUsage()
    if _proc.proc_pid_rusage(int(pid), 4, ctypes.byref(u)) != 0:
        return None
    return {"fp": u.ri_phys_footprint, "fp_max": u.ri_lifetime_max_phys_footprint, "rss": u.ri_resident_size,
            "cpu": (u.ri_user_time + u.ri_system_time) * _TICK, "rd": u.ri_diskio_bytesread, "wr": u.ri_diskio_byteswritten,
            "pageins": u.ri_pageins}


def proc_tree(root: int) -> dict:
    """{pid: command} of root and all its descendants."""
    p = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True)
    kids, cmd = {}, {}
    for line in p.stdout.splitlines():
        a = line.split(None, 2)
        if len(a) >= 2 and a[0].isdigit() and a[1].isdigit():
            kids.setdefault(int(a[1]), []).append(int(a[0]))
            cmd[int(a[0])] = a[2] if len(a) == 3 else ""
    out, todo = {}, [root]
    while todo:
        x = todo.pop()
        if x in out or x not in cmd:
            continue
        out[x] = cmd[x]
        todo += kids.get(x, [])
    return out


def sysctl(name: str) -> str:
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def swap_used_mb() -> float | None:
    m = re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage"))
    return float(m.group(1)) if m else None


def vm_stat() -> dict:
    out = {}
    try:
        p = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return out
    for line in p.splitlines():
        m = re.match(r'"?([^:"]+)"?:\s+(\d+)', line.strip())
        if m:
            out[m.group(1).strip()] = int(m.group(2))
    return out


def gpu_util():
    try:
        p = subprocess.run(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True, timeout=5)
        m = re.search(r'"Device Utilization %"=(\d+)', p.stdout)
        return int(m.group(1)) if m else None
    except Exception:  # noqa: BLE001
        return None


def system_state() -> dict:
    vs = vm_stat()
    page = 16384
    free_gb = None
    if vs:
        free_gb = round((vs.get("Pages free", 0) + vs.get("Pages speculative", 0)) * page / 1e9, 2)
    mp = ""
    try:
        mp = subprocess.run(["/usr/bin/memory_pressure", "-Q"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"free percentage: (\d+)%", mp)
    return {"t": time.time(), "loadavg": [round(x, 2) for x in os.getloadavg()], "swap_used_mb": swap_used_mb(),
            "pressure_level": sysctl("kern.memorystatus_vm_pressure_level"), "mem_free_pct": int(m.group(1)) if m else None,
            "free_gb": free_gb, "pageins": vs.get("Pageins"), "swapins": vs.get("Swapins"), "swapouts": vs.get("Swapouts"),
            "compressed_pages": vs.get("Pages occupied by compressor"), "gpu_util": gpu_util()}


class Sampler(threading.Thread):
    """Every second: the engine tree's footprint, lifetime max, disk reads; swap and pressure."""

    def __init__(self, root: int, path: str):
        super().__init__(daemon=True)
        self.root, self.path, self.stop_ev = root, path, threading.Event()
        self.lifetime_max = {}       # pid -> max seen of ri_lifetime_max_phys_footprint
        self.peak_sum_fp = 0         # max over samples of the tree's summed phys_footprint
        self.last = None
        self.cmds = {}
        self.max_swap = None
        self.max_level = 0
        self.lock = threading.Lock()

    def snap(self) -> dict:
        tree = proc_tree(self.root)
        s = {"t": time.time(), "fp": 0, "rd": 0, "wr": 0, "cpu": 0.0, "pids": {}}
        for pid, cmd in tree.items():
            u = rusage(pid)
            if not u:
                continue
            self.cmds[pid] = cmd[:200]
            s["fp"] += u["fp"]
            s["rd"] += u["rd"]
            s["wr"] += u["wr"]
            s["cpu"] += u["cpu"]
            s["pids"][pid] = {"fp": u["fp"], "fp_max": u["fp_max"], "rd": u["rd"]}
            with self.lock:
                self.lifetime_max[pid] = max(self.lifetime_max.get(pid, 0), u["fp_max"])
        sw = swap_used_mb()
        lv = sysctl("kern.memorystatus_vm_pressure_level")
        s["swap_mb"] = sw
        s["level"] = int(lv) if lv.isdigit() else None
        with self.lock:
            self.peak_sum_fp = max(self.peak_sum_fp, s["fp"])
            if sw is not None:
                self.max_swap = sw if self.max_swap is None else max(self.max_swap, sw)
            if s["level"]:
                self.max_level = max(self.max_level, s["level"])
            self.last = s
        return s

    def run(self):
        with open(self.path, "a") as f:
            while not self.stop_ev.is_set():
                try:
                    s = self.snap()
                    f.write(json.dumps(s) + "\n")
                    f.flush()
                except Exception as e:  # noqa: BLE001
                    f.write(json.dumps({"t": time.time(), "error": str(e)}) + "\n")
                self.stop_ev.wait(1.0)

    def now(self) -> dict:
        return self.snap()


# ---------------------------------------------------------------- synthetic prompts (same for every engine)

WORDS = ("river garden lantern copper winter market harbor signal meadow engine ladder violet canyon ribbon orchard "
         "compass thunder pebble velvet tunnel glacier marble sparrow beacon harvest island quartz feather canal "
         "summit circuit willow anchor saffron prairie granite meteor cobalt timber falcon pillar lagoon ember "
         "chapel fountain mosaic quiver tundra walnut zephyr bramble cinder dune estuary fjord grove hollow "
         "juniper kestrel lichen mantle nectar obsidian parchment quarry rampart sable thistle umber vessel wharf "
         "yarrow almond basalt cedar delta fennel garnet heron iris jasper kelp lotus maple nickel onyx pepper "
         "quill reef sorrel tide urchin vine wren").split()
VERBS = ("carries finds builds watches follows crosses paints measures gathers opens lifts mends counts sorts "
         "guards trades plants records repairs describes").split()
ADJ = ("quiet bright narrow ancient careful distant gentle heavy hidden honest late patient plain rapid rare "
       "silent simple steady warm wild").split()


def synth_text(n_words: int, seed: int) -> str:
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


# about 0.78 words a token for this text with the Qwen4 tokenizer (calibrated on the first engine; the real
# count is each engine's own usage.prompt_tokens, which is what the tables use)
WORDS_PER_TOKEN = 0.78


def prefill_prompt(tokens: int, run: int) -> list:
    seed = 7_000_000 + tokens * 10 + run
    body = synth_text(int(tokens * WORDS_PER_TOKEN), seed)
    return [{"role": "user", "content": f"Log {seed}.\n\n{body}\n\nIn one short sentence, what is the most common word in the log above?"}]


DECODE_TOPICS = [
    "a lighthouse keeper who finds a map hidden in the wall of the lighthouse",
    "two engineers repairing a tram line in a mountain town during the first snow",
    "a young cartographer who travels down a river to measure its length",
    "a baker in a harbor city who receives a letter from a sister she has not seen in years",
]


def decode_prompt(run: int) -> list:
    t = DECODE_TOPICS[run % len(DECODE_TOPICS)]
    return [{"role": "user", "content": f"Write a long, detailed story of at least 900 words about {t}. "
             "Use plain prose with several paragraphs and no headings or lists."}]


def conc_prompt(i: int, rnd: int) -> list:
    t = DECODE_TOPICS[(i + rnd) % len(DECODE_TOPICS)]
    return [{"role": "user", "content": f"(Request {rnd}-{i}.) Write a long, detailed story of at least 900 words about {t}. "
             "Use plain prose with several paragraphs and no headings or lists."}]


# ---------------------------------------------------------------- HTTP client (streaming, timing)


def stream_chat(port: int, model: str, messages: list, max_tokens: int, extra: dict | None = None, timeout: float = 1800,
                api_key: str | None = None) -> dict:
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if extra:
        body.update(extra)
    data = json.dumps(body).encode()
    hdr = {"Content-Type": "application/json"}
    api_key = api_key or API_KEY
    if api_key:
        hdr["Authorization"] = "Bearer " + api_key
    res = {"t_send": time.time(), "ttft": None, "t_first": None, "t_last": None, "chunks": 0, "content_chunks": 0,
           "reasoning_chunks": 0, "text": "", "reasoning": "", "usage": None, "finish": None, "error": None}
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions", body=data, headers=hdr)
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
            res["chunks"] += 1
            if d.get("usage"):
                res["usage"] = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt or rsn:
                    if res["t_first"] is None:
                        res["t_first"] = now
                    res["t_last"] = now
                if txt:
                    res["content_chunks"] += 1
                    res["text"] += txt
                if rsn:
                    res["reasoning_chunks"] += 1
                    res["reasoning"] += rsn
                if ch.get("finish_reason"):
                    res["finish"] = ch["finish_reason"]
        res["t_end"] = time.perf_counter() - t0
        res["ttft"] = res["t_first"]
        c.close()
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    return res


def get_json(port: int, path: str, timeout: float = 5):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("GET", path, headers={"Authorization": "Bearer " + API_KEY} if API_KEY else {})
        r = c.getresponse()
        b = r.read()
        c.close()
        return r.status, (json.loads(b) if b[:1] in (b"{", b"[") else b.decode(errors="replace")[:500])
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def post_json(port: int, path: str, body: dict, timeout: float = 600):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("POST", path, body=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + API_KEY} if API_KEY else {})})
        r = c.getresponse()
        b = r.read()
        c.close()
        return r.status, (json.loads(b) if b[:1] == b"{" else b.decode(errors="replace")[:500])
    except Exception as e:  # noqa: BLE001
        return None, str(e)


# ---------------------------------------------------------------- engine lifecycle


def fmt(x, eng: dict) -> str:
    return x.replace("{root}", ROOT).replace("{port}", str(eng["port"])).replace("{model}", eng.get("api_model", ""))


def start_engine(eng: dict, logpath: str):
    env = dict(os.environ)
    for k, v in (eng.get("env") or {}).items():
        env[k] = fmt(v, eng)
    cmd = [fmt(x, eng) for x in eng["cmd"]]
    log = open(logpath, "ab")
    log.write(("\n# " + time.strftime("%F %T") + " start: " + " ".join(cmd) + "\n").encode())
    log.flush()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         cwd=fmt(eng.get("cwd", "{root}"), eng), start_new_session=True)
    return p, cmd


def stop_engine(p, grace: float = 30):
    """SIGTERM to our own process group, then SIGKILL to it."""
    if p is None:
        return
    try:
        pgid = os.getpgid(p.pid)
    except ProcessLookupError:
        return
    tree = proc_tree(p.pid)
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    t0 = time.time()
    while time.time() - t0 < grace:
        if p.poll() is not None and not any(_alive(x) for x in tree):
            break
        time.sleep(0.5)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    for x in tree:          # descendants that left the group (setsid) -- still ours, by PID
        if _alive(x):
            try:
                os.kill(x, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        p.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def wait_ready(eng: dict, p, deadline_s: float) -> dict:
    """Ready = the readiness path answers 200 AND a 1-token completion comes back."""
    t0 = time.time()
    out = {"models_ok_s": None, "first_token_s": None}
    while time.time() - t0 < deadline_s:
        if p.poll() is not None:
            out["exited"] = p.returncode
            return out
        st, body = get_json(eng["port"], eng.get("ready_path", "/v1/models"), timeout=3)
        if st == 200:
            out["models_ok_s"] = round(time.time() - t0, 2)
            out["models"] = body
            if eng.get("api_model") in (None, "", "auto"):
                try:
                    eng["api_model"] = body["data"][0]["id"]
                except Exception:  # noqa: BLE001
                    eng["api_model"] = "default"
                out["api_model"] = eng["api_model"]
            break
        time.sleep(1)
    else:
        return out
    if eng.get("load_path"):
        tl = time.time()
        st, body = post_json(eng["port"], fmt(eng["load_path"], eng), {}, timeout=max(60.0, deadline_s - (time.time() - t0)))
        out["load_call"] = {"status": st, "seconds": round(time.time() - tl, 2), "body": body if st != 200 else None}
        if st != 200:
            return out
    while time.time() - t0 < deadline_s:
        r = stream_chat(eng["port"], eng["api_model"], [{"role": "user", "content": "Say OK."}], 1, timeout=600)
        if not r["error"] and (r["usage"] or r["chunks"]):
            out["first_token_s"] = round(time.time() - t0, 2)
            out["first_reply"] = r["text"][:40]
            return out
        out["last_error"] = r["error"]
        if p.poll() is not None:
            out["exited"] = p.returncode
            return out
        time.sleep(2)
    return out


# ---------------------------------------------------------------- measurement phases


def lock_ok() -> bool:
    tok = os.environ.get("CMP3_LOCK_TOKEN", "")
    try:
        cur = open(LOCK_OWNER).read().split("\t")[0]
    except OSError:
        return False
    return bool(tok) and cur == tok


def one(eng, sampler, log, kind, messages, max_tokens, **tags):
    before = sampler.now()
    sys0 = {"loadavg": [round(x, 2) for x in os.getloadavg()]}
    r = stream_chat(eng["port"], eng["api_model"], messages, max_tokens, eng.get("request_extra"))
    after = sampler.now()
    u = r["usage"] or {}
    pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
    rec = {"kind": kind, **tags, "loadavg_before": sys0["loadavg"], "error": r["error"], "prompt_tokens": pt,
           "completion_tokens": ct, "usage": u, "ttft_s": r["ttft"], "t_end_s": r.get("t_end"), "finish": r["finish"],
           "content_chunks": r["content_chunks"], "reasoning_chunks": r["reasoning_chunks"],
           "reasoning_chars": len(r["reasoning"]), "text_head": r["text"][:160], "text_chars": len(r["text"]),
           "disk_read_bytes": after["rd"] - before["rd"], "fp_before": before["fp"], "fp_after": after["fp"],
           "swap_mb_before": before["swap_mb"], "swap_mb_after": after["swap_mb"], "level_before": before["level"],
           "level_after": after["level"], "t_wall": time.strftime("%T")}
    if r["ttft"] and pt:
        rec["prefill_tps"] = round(pt / r["ttft"], 1)
    if ct and r["t_first"] is not None and r["t_last"] is not None and r["t_last"] > r["t_first"] and ct > 1:
        rec["decode_tps"] = round((ct - 1) / (r["t_last"] - r["t_first"]), 2)
    log.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.flush()
    print(f"  {kind} {tags} pt={pt} ct={ct} ttft={r['ttft'] and round(r['ttft'], 2)} "
          f"pre={rec.get('prefill_tps')} dec={rec.get('decode_tps')} rd={rec['disk_read_bytes']/1e6:.0f}MB err={r['error']}", flush=True)
    return rec


def conc(eng, sampler, log, n, rnd, max_tokens):
    before = sampler.now()
    res = [None] * n
    la = [round(x, 2) for x in os.getloadavg()]
    t0 = time.time()

    def go(i):
        res[i] = stream_chat(eng["port"], eng["api_model"], conc_prompt(i, rnd), max_tokens, eng.get("request_extra"))
        res[i]["t_abs_end"] = time.time()
    ths = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.time() - t0
    after = sampler.now()
    toks = [((r["usage"] or {}).get("completion_tokens") or 0) for r in res]
    rec = {"kind": "conc", "n": n, "round": rnd, "loadavg_before": la, "wall_s": round(wall, 2),
           "completion_tokens": toks, "total_tokens": sum(toks), "agg_tps": round(sum(toks) / wall, 2) if wall else None,
           "ttft_s": [r["ttft"] and round(r["ttft"], 2) for r in res], "errors": [r["error"] for r in res],
           "per_req_decode_tps": [round(((r["usage"] or {}).get("completion_tokens", 0) - 1) / (r["t_last"] - r["t_first"]), 2)
                                  if r["t_first"] is not None and r["t_last"] and r["t_last"] > r["t_first"] and (r["usage"] or {}).get("completion_tokens") else None
                                  for r in res],
           "end_s": [round(r["t_abs_end"] - t0, 2) for r in res],
           "reasoning_chunks": [r["reasoning_chunks"] for r in res],
           "disk_read_bytes": after["rd"] - before["rd"], "fp_after": after["fp"], "swap_mb_before": before["swap_mb"],
           "swap_mb_after": after["swap_mb"], "level_after": after["level"]}
    log.write(json.dumps(rec) + "\n")
    log.flush()
    print(f"  conc n={n} agg={rec['agg_tps']} tok/s ttft={rec['ttft_s']} toks={toks} err={[e for e in rec['errors'] if e]}", flush=True)
    return rec


def schema_probe(eng) -> dict:
    """Does the engine write a response_format schema into the prompt itself? Compare prompt tokens."""
    msgs = [{"role": "user", "content": "Classify this note: 'Meeting moved to Friday.' Reply in JSON."}]
    schema = {"type": "object", "properties": {"action": {"type": "string", "enum": ["reply", "archive", "ignore"]},
                                               "reason": {"type": "string"}}, "required": ["action", "reason"],
              "additionalProperties": False}
    a = stream_chat(eng["port"], eng["api_model"], msgs, 40)
    b = stream_chat(eng["port"], eng["api_model"], msgs, 40, {"response_format": {"type": "json_schema", "json_schema": {
        "name": "probe", "strict": True, "schema": schema}}})
    pa, pb = (a["usage"] or {}).get("prompt_tokens"), (b["usage"] or {}).get("prompt_tokens")
    return {"plain_prompt_tokens": pa, "schema_prompt_tokens": pb, "schema_reply": b["text"][:200], "schema_error": b["error"],
            "writes_schema_into_prompt": (pa is not None and pb is not None and pb - pa > 20)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--round", default="1")
    ap.add_argument("--phases", default="perf,conc")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--config", default=os.path.join(HERE, "engines.json"))
    ap.add_argument("--lengths", default="1024,4096,16384")
    ap.add_argument("--wpt", type=float, default=None, help="words per token of the synthetic text (default WORDS_PER_TOKEN)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--decode-tokens", type=int, default=512)
    ap.add_argument("--conc-n", type=int, default=4)
    ap.add_argument("--conc-rounds", type=int, default=2)
    ap.add_argument("--conc-tokens", type=int, default=256)
    ap.add_argument("--quality-set", default="rewrite")
    ap.add_argument("--quality-sample", type=int, default=0)
    ap.add_argument("--quality-extra", default="", help="extra run_triage args, space separated")
    ap.add_argument("--max-minutes", type=float, default=24, help="stop starting new phases after this")
    ap.add_argument("--hard-minutes", type=float, default=27.5, help="stop the engine at this point whatever runs (lock hold is 29 min)")
    ap.add_argument("--load-deadline", type=float, default=900)
    ap.add_argument("--keep-running", action="store_true", help="debug only: do not stop the engine")
    a = ap.parse_args()
    global WORDS_PER_TOKEN
    if a.wpt:
        WORDS_PER_TOKEN = a.wpt
    cfg = json.load(open(a.config))
    eng = cfg[a.engine]
    if eng.get("settings_file"):
        global API_KEY
        sf = fmt(eng["settings_file"], eng)
        if not os.path.exists(sf):
            import secrets
            os.makedirs(os.path.dirname(sf), exist_ok=True)
            fd = os.open(sf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump({"auth": {"api_key": secrets.token_hex(24)}}, f)
        API_KEY = json.load(open(sf))["auth"]["api_key"]
    if not lock_ok():
        sys.exit("refusing: CMP3_LOCK_TOKEN is not the current holder of the machine lock")
    t_begin = time.time()
    odir = os.path.join(a.out, a.engine, f"r{a.round}_{a.phases.replace(',', '+')}")
    os.makedirs(odir, exist_ok=True)
    meta = {"engine": a.engine, "spec": eng, "round": a.round, "phases": a.phases, "date": time.strftime("%F %T"),
            "macos": subprocess.run(["/usr/bin/sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
            "chip": sysctl("machdep.cpu.brand_string"), "mem_bytes": sysctl("hw.memsize"),
            "system_before": system_state()}
    if eng.get("version_cmd"):
        try:
            meta["version_output"] = subprocess.run([fmt(x, eng) for x in eng["version_cmd"]], capture_output=True, text=True,
                                                    timeout=60, env={**os.environ, **{k: fmt(v, eng) for k, v in (eng.get("env") or {}).items()}}).stdout.strip()[:2000]
        except Exception as e:  # noqa: BLE001
            meta["version_output"] = f"error {e}"
    print(f"[{a.engine} r{a.round}] system before: {meta['system_before']}", flush=True)
    t0 = time.time()
    p, cmd = start_engine(eng, os.path.join(odir, "engine.log"))
    meta["cmd"] = cmd
    meta["pid"] = p.pid
    with open(os.path.join(ROOT, "results", "current-pid"), "w") as f:
        f.write(f"{p.pid} {a.engine} {time.strftime('%T')}\n")
    sampler = Sampler(p.pid, os.path.join(odir, "samples.jsonl"))
    sampler.start()
    hard = {"hit": False}

    def _hard_stop():
        hard["hit"] = True
        print("HARD DEADLINE: stopping the engine", flush=True)
        stop_engine(p, grace=10)
    watchdog = threading.Timer(max(1.0, a.hard_minutes * 60 - (time.time() - t_begin)), _hard_stop)
    watchdog.daemon = True
    watchdog.start()
    summary = {"engine": a.engine, "round": a.round, "words_per_token": WORDS_PER_TOKEN}
    try:
        rd = wait_ready(eng, p, a.load_deadline)
        summary["load"] = rd
        st = sampler.now()
        summary["after_load"] = {"fp_gb": round(st["fp"] / 1e9, 3), "disk_read_gb": round(st["rd"] / 1e9, 3),
                                 "swap_mb": st["swap_mb"], "level": st["level"]}
        print(f"  ready: {rd} after-load footprint {st['fp']/1e9:.2f} GB", flush=True)
        if not rd.get("first_token_s"):
            raise RuntimeError(f"engine not ready: {rd}")
        meta["tree"] = proc_tree(p.pid)
        log = open(os.path.join(odir, "requests.jsonl"), "a")
        phases = a.phases.split(",")
        late = lambda: hard["hit"] or (time.time() - t_begin) / 60 > a.max_minutes  # noqa: E731
        # warm-up: one ~1k prompt and one short generation, not counted (first-request kernel builds)
        one(eng, sampler, log, "warmup", prefill_prompt(1024, 99), 32)
        if "calib" in phases:          # fit WORDS_PER_TOKEN to the model's tokenizer on a 4k prompt, then check every length
            r = one(eng, sampler, log, "calib", prefill_prompt(4096, 50), 8, target=4096, wpt=WORDS_PER_TOKEN)
            if r.get("prompt_tokens"):
                WORDS_PER_TOKEN = round(WORDS_PER_TOKEN * 4096 / r["prompt_tokens"], 3)
            summary["words_per_token"] = WORDS_PER_TOKEN
            print(f"  calibrated WORDS_PER_TOKEN = {WORDS_PER_TOKEN}", flush=True)
            for L in [int(x) for x in a.lengths.split(",")]:
                one(eng, sampler, log, "calib", prefill_prompt(L, 50), 8, target=L, wpt=WORDS_PER_TOKEN)
        if "probe" in phases or "perf" in phases:
            summary["schema_probe"] = schema_probe(eng)
            print(f"  schema probe: {summary['schema_probe']}", flush=True)
        if "perf" in phases:
            for L in [int(x) for x in a.lengths.split(",")]:
                for r in range(a.runs):
                    if late():
                        break
                    one(eng, sampler, log, "prefill", prefill_prompt(L, r), 16, target=L, run=r)
            for r in range(a.runs):
                if late():
                    break
                one(eng, sampler, log, "decode", decode_prompt(r), a.decode_tokens, run=r)
        if "conc" in phases:
            for rnd in range(a.conc_rounds):
                if late():
                    break
                conc(eng, sampler, log, a.conc_n, rnd, a.conc_tokens)
        if "quality" in phases and not late():
            qdir = os.path.join(odir, "quality")
            os.makedirs(qdir, exist_ok=True)
            bench = os.path.join(ROOT, "q", "luoke-bench", "mail", "run_triage.py")
            qcmd = ["/usr/bin/python3", bench, "--base-url", f"http://127.0.0.1:{eng['port']}/v1", "--model", eng["api_model"],
                    "--label", a.engine, "--out", qdir, "--set", a.quality_set]
            if a.quality_sample:
                qcmd += ["--sample", str(a.quality_sample)]
            if a.quality_extra:
                qcmd += a.quality_extra.split()
            q0 = sampler.now()
            tq = time.time()
            qenv = {**os.environ, "LUOKE_MAIL": os.path.join(ROOT, "q", "luoke-mail"), **({"LUOKE_API_KEY": API_KEY} if API_KEY else {})}
            qlog = os.path.join(qdir, "run_triage.log")
            with open(qlog, "w") as qf:
                qf.write(" ".join(qcmd) + "\n")
                qf.flush()
                qp = subprocess.Popen(qcmd, stdout=qf, stderr=subprocess.STDOUT, env=qenv, start_new_session=True)
                try:
                    rc = qp.wait(timeout=max(30, (a.hard_minutes - 0.5) * 60 - (time.time() - t_begin)))
                except subprocess.TimeoutExpired:
                    os.killpg(qp.pid, signal.SIGKILL)
                    rc = "timeout"
                    qp.wait()
            q1 = sampler.now()
            tail = open(qlog).read()[-1500:]
            summary["quality"] = {"returncode": rc, "seconds": round(time.time() - tq, 1),
                                  "disk_read_bytes": q1["rd"] - q0["rd"], "tail": tail}
            print(tail[-800:], flush=True)
        summary["finished_phases_in_s"] = round(time.time() - t_begin, 1)
    except Exception as e:  # noqa: BLE001
        summary["error"] = f"{type(e).__name__}: {e}"
        print("ERROR", summary["error"], flush=True)
    finally:
        st = sampler.now()
        with sampler.lock:
            summary["peak"] = {"sum_footprint_gb": round(sampler.peak_sum_fp / 1e9, 3),
                               "lifetime_max_by_pid_gb": {str(k): round(v / 1e9, 3) for k, v in sampler.lifetime_max.items()},
                               "lifetime_max_gb": round(max(sampler.lifetime_max.values() or [0]) / 1e9, 3),
                               "max_swap_mb": sampler.max_swap, "max_pressure_level": sampler.max_level,
                               "cmds": {str(k): v for k, v in sampler.cmds.items()}}
        summary["disk_read_total_gb"] = round(st["rd"] / 1e9, 3)
        summary["hard_deadline_hit"] = hard["hit"]
        watchdog.cancel()
        if a.keep_running:
            print("keep-running: engine left up, pid", p.pid)
        else:
            stop_engine(p)
        sampler.stop_ev.set()
        sampler.join(timeout=5)
        meta["system_after"] = system_state()
        for lp in eng.get("extra_logs") or []:
            lp = fmt(lp, eng)
            try:
                with open(lp, "rb") as src, open(os.path.join(odir, "extra-" + os.path.basename(lp)), "wb") as dst:
                    dst.write(src.read()[-4_000_000:])
            except OSError:
                pass
        try:
            os.remove(os.path.join(ROOT, "results", "current-pid"))
        except OSError:
            pass
        json.dump(meta, open(os.path.join(odir, "meta.json"), "w"), indent=1, ensure_ascii=False)
        json.dump(summary, open(os.path.join(odir, "summary.json"), "w"), indent=1, ensure_ascii=False)
        print(f"[{a.engine} r{a.round}] done in {time.time() - t_begin:.0f}s; peak {summary['peak']}; after {meta['system_after']}", flush=True)


if __name__ == "__main__":
    main()
