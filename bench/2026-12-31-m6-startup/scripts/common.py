#!/usr/bin/env python3
"""What the scripts here share: per-process and system counters read without sudo, the synthetic prompts, and a
streaming chat client that times the answer. Stdlib only (macOS system Python 3.9)."""
from __future__ import annotations

import ctypes
import http.client
import json
import random
import re
import subprocess
import time

API_KEY = None   # set by work.py from B/settings.json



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
