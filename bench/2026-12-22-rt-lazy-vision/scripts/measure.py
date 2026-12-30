#!/usr/bin/env python3
"""Start one engine, load the model, and send text and image requests in a fixed order. Stdlib only.

  python3 -I measure.py --bin <luoke-engine> --models <dir> --model <name> --base <dir> --label <name> --out <file.json>
                        [--serve-args "..."] [--port 18195] [--long-tokens 0]

The order: load; a text request; an image request (image 1); another image (image 2); image 1 again
(answered from the feature cache); a text request. With --long-tokens N, a text request of about N prompt
tokens follows, and then image 2 again. For each step: wall time, the answer, the usage the engine reports,
`phys_footprint` of the engine process right after, its highest value during the step (sampled every 0.1 s),
and `weight_bytes` from /v1/status. Images are synthetic PNGs (colour blocks from a seed); prompts are fixed.
The engine runs in its own process group and is stopped by that group only.
"""
import argparse
import base64
import ctypes
import hashlib
import http.client
import json
import os
import random
import secrets
import shlex
import signal
import struct
import subprocess
import threading
import time
import zlib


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


_proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def footprint(pid):
    u = _RUsage()
    if _proc.proc_pid_rusage(int(pid), 4, ctypes.byref(u)) != 0:
        return None, None, None
    return u.ri_phys_footprint, u.ri_lifetime_max_phys_footprint, u.ri_diskio_bytesread


def png(seed, width=448, height=448):
    """A synthetic RGB PNG: 32-pixel colour blocks, colours from the seed."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            block = (x // 32) * 7 + (y // 32) * 13 + seed * 29
            rows += bytes(((block * 37) % 256, (block * 91 + 60) % 256, (block * 53 + 120) % 256))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))


def image_message(seed):
    url = "data:image/png;base64," + base64.b64encode(png(seed)).decode("ascii")
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe the colours and the layout of this picture in three sentences."}]}]


WORDS = ("harbor lantern meadow copper river granite orchard signal timber valley window compass engine garden "
         "station bridge market ladder kettle anchor candle ribbon saddle tunnel violin walnut yonder zephyr").split()


def text_message(seed, words=120):
    rng = random.Random(seed)
    notes = " ".join(rng.choice(WORDS) for _ in range(words))
    return [{"role": "user", "content": f"Here are some notes: {notes}. Write two sentences that use three of these words."}]


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.step, self.peaks, self.stop = pid, "start", {}, False

    def run(self):
        while not self.stop:
            fp = footprint(self.pid)[0]
            if fp:
                self.peaks[self.step] = max(self.peaks.get(self.step, 0), fp)
            time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser()
    for name in ("bin", "models", "model", "base", "label", "out"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--serve-args", default="")
    ap.add_argument("--port", type=int, default=18195)
    ap.add_argument("--long-tokens", type=int, default=0)
    a = ap.parse_args()

    home, tmp = os.path.join(a.base, "home"), os.path.join(a.base, "tmp")
    os.makedirs(home, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    settings = os.path.join(a.base, "settings.json")
    if not os.path.exists(settings):
        fd = os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": secrets.token_hex(24)}}, f)
    key = json.load(open(settings))["auth"]["api_key"]
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}

    def call(method, path, body=None, timeout=1800):
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=timeout)
        c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    cmd = [a.bin, "serve", "--base-path", a.base, "--model-dir", a.models, "--host", "127.0.0.1", "--port", str(a.port),
           "--memory-guard-gb", "0"] + shlex.split(a.serve_args)
    out = {"label": a.label, "serve_args": a.serve_args, "steps": []}
    log = open(a.out + ".engine.log", "wb")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         env=dict(os.environ, HOME=home, TMPDIR=tmp + "/"), start_new_session=True)
    sampler = Sampler(p.pid)
    sampler.start()

    def weight_bytes():
        status, body = call("GET", "/v1/status", timeout=10)
        if status != 200:
            return None
        models = json.loads(body).get("models") or []
        return next((m.get("weight_bytes") for m in models if m.get("id") == a.model), None)

    def record(name, seconds, extra):
        fp, fp_max, read = footprint(p.pid)
        time.sleep(0.3)   # one more sample falls in this step
        step = {"step": name, "seconds": round(seconds, 4), "fp_after": fp,
                "fp_peak": max(sampler.peaks.get(name, 0), fp or 0), "lifetime_max_fp": fp_max, "disk_read": read,
                "weight_bytes": weight_bytes()}
        step.update(extra)
        out["steps"].append(step)
        print(a.label, name, step["seconds"], "s fp", round((fp or 0) / 1e9, 3), "GB", flush=True)

    def chat(name, messages, max_tokens=48):
        sampler.step = name
        body = {"model": a.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        began = time.perf_counter()
        status, data = call("POST", "/v1/chat/completions", body)
        seconds = time.perf_counter() - began
        extra = {"status": status}
        if status == 200:
            d = json.loads(data)
            text = d["choices"][0]["message"].get("content") or ""
            extra.update(text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(), usage=d.get("usage"),
                         finish=d["choices"][0].get("finish_reason"))
        else:
            extra["error"] = data[:300].decode(errors="replace")
        record(name, seconds, extra)

    try:
        began = time.perf_counter()
        while time.perf_counter() - began < 120:
            if p.poll() is not None:
                raise RuntimeError(f"engine exited {p.returncode}")
            try:
                if call("GET", "/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        sampler.step = "load"
        began = time.perf_counter()
        status, data = call("POST", f"/v1/models/{a.model}/load", {})
        if status != 200:
            raise RuntimeError(f"load {status}: {data[:300]!r}")
        record("load", time.perf_counter() - began, {"status": status})
        chat("text1", text_message(1))
        chat("image1", image_message(1))
        chat("image2", image_message(2))
        chat("image1_again", image_message(1))
        chat("text2", text_message(2))
        if a.long_tokens:
            # about 1.35 tokens to a word of this list
            chat("long_text", text_message(3, words=int(a.long_tokens / 1.35)), max_tokens=16)
            chat("image3_after_long", image_message(3))
    finally:
        sampler.stop = True
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        log.close()
        json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)


main()
