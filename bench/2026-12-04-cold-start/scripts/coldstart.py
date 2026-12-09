#!/usr/bin/env python3
"""Load and cold-start timings of luoke-engine: process start to ready, the first request after a restart.

    coldstart.py --bin ENGINE --models-src DIR --work DIR --payloads mail-samples.jsonl --model NAME --modes M1,M2,... [--runs N]

Modes (each starts its own engine processes, one at a time, and stops them by PID):
  warm     fresh process per run, the weight files read once beforehand so that they are all in the file cache
           (checked with mincore): spawn -> HTTP answers -> POST load -> first mail-triage request -> second one ->
           unload and load again in the same process (kernels already compiled, files cached) -> stop.
  cold     the same, but the model directory is a fresh APFS clone (clonefile, `cp -c`) under the work directory:
           a new file whose pages are not in the file cache (checked with mincore: 0 resident), sharing the blocks
           of the original, so it takes no disk space. The clone is deleted after the run.
  disk     the prefix disk tier across restarts (warm files): one priming run with --prefix-disk-mb, then restarts
           alternating "disk on" (same base path) and "disk off" (another base path, no flag); the first and the
           second mail-triage request after each restart.
  twice    the same request twice in a fresh process with the prefix cache off (--prefix-cache-mb 0): first without
           response_format (kernels only), then with it (the grammar), then another mail with the same schema.
  metal    warm files, the engine in an .app with a new bundle id: the system's Metal shader cache for it starts empty
           (run 0 builds every pipeline from scratch), later runs find the pipelines there. Removed afterwards.
  rawread  no engine: the weight files read with plain 8 MB reads from a fresh clone (disk), then again (file cache).
  idle     one process per setting (--keep-warm-seconds 0; 0 with MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=1000;
           the default 2): first token of a mail-triage request after 0, 2, 5 and 10 s without requests.

Every measurement is a line in <work>/out/<model>-<mode>.jsonl; engine logs are beside it. Requests are the
recorded mail-triage requests of luoke-bench (engine/payloads/mail-samples.jsonl, fictional mails); their text is
not written anywhere. 127.0.0.1 only, a random key in a 0600 settings.json, Python 3.9 standard library only.
"""
from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import mmap
import plistlib
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


class _RUsage(ctypes.Structure):          # <sys/resource.h> rusage_info_v4
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
        "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups", "ri_child_pageins",
        "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten", "ri_cpu_time_qos_default",
        "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
        "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive", "ri_billed_system_time",
        "ri_serviced_system_time", "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles",
        "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time")]


def disk_read(pid: int):
    u = _RUsage()
    return u.ri_diskio_bytesread if _proc.proc_pid_rusage(int(pid), 4, ctypes.byref(u)) == 0 else None


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------- the file cache ----------

def weight_files(d: str) -> list:
    return [os.path.join(d, n) for n in sorted(os.listdir(d)) if n.endswith(".safetensors")]


def resident_bytes(d: str) -> tuple:
    """(bytes of the .safetensors files in d that are in the file cache, their total size), by mincore."""
    res = tot = 0
    for path in weight_files(d):
        size = os.path.getsize(path)
        tot += size
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            if addr is None or addr == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_errno(), "mmap")
            vec = ctypes.create_string_buffer((size + PAGE - 1) // PAGE)
            ok = _libc.mincore(addr, size, vec) == 0
            _libc.munmap(addr, size)
            if not ok:
                raise OSError(ctypes.get_errno(), "mincore")
            res += sum(1 for b in vec.raw if b & 1) * PAGE
        finally:
            os.close(fd)
    return min(res, tot), tot


def read_all(d: str) -> float:
    t = time.perf_counter()
    for path in weight_files(d):
        with open(path, "rb", buffering=0) as f:
            while f.read(8 << 20):
                pass
    return time.perf_counter() - t


def free_bytes(path: str) -> int:
    return shutil.disk_usage(path).free


def fresh_clone(src_root: str, model: str, dst_root: str) -> str:
    """A clone of src_root/model under dst_root (dst_root is replaced). Refuses when it would take disk space."""
    shutil.rmtree(dst_root, ignore_errors=True)
    os.makedirs(dst_root)
    before = free_bytes(dst_root)
    subprocess.run(["/bin/cp", "-c", "-R", "-p", os.path.join(src_root, model), dst_root + "/"], check=True)
    used = before - free_bytes(dst_root)
    if used > 200 << 20:
        shutil.rmtree(dst_root, ignore_errors=True)
        raise RuntimeError(f"the clone took {used >> 20} MB of disk; not a clone, removed")
    return dst_root


# ---------- one engine ----------

def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Engine:
    def __init__(self, a, model_root: str, base: str, flags: list, logpath: str, env_extra: dict = None, binary: str = None):
        os.makedirs(base, exist_ok=True)
        self.key = secrets.token_hex(16)
        fd = os.open(os.path.join(base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": self.key}}, f)
        self.port = free_port()
        self.model = a.model
        cmd = [binary or a.bin, "serve", "--base-path", base, "--model-dir", model_root, "--host", "127.0.0.1",
               "--port", str(self.port), "--memory-guard-gb", "0"] + flags
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "MLX_"))}
        env.update(env_extra or {})
        self.logpath = logpath
        self.logstart = os.path.getsize(logpath) if os.path.exists(logpath) else 0
        self.t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, env=env, stdout=open(logpath, "a"), stderr=subprocess.STDOUT, cwd="/")

    def request(self, method: str, path: str, body=None, timeout: float = 600) -> tuple:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = {"Authorization": "Bearer " + self.key}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=h)
        r = conn.getresponse()
        out = r.read()
        conn.close()
        return r.status, out

    def wait_http(self, timeout: float = 120) -> float:
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited with {self.proc.returncode}, see {self.logpath}")
            try:
                if self.request("GET", "/v1/models", timeout=5)[0] == 200:
                    return time.perf_counter() - self.t0
            except OSError:
                pass
            if time.perf_counter() - self.t0 > timeout:
                raise RuntimeError("engine did not come up")
            time.sleep(0.005)

    def load(self) -> float:
        t = time.perf_counter()
        st, body = self.request("POST", f"/v1/models/{self.model}/load", timeout=1800)
        if st != 200:
            raise RuntimeError(f"load: HTTP {st} {body[:300]!r}")
        return time.perf_counter() - t

    def unload(self) -> None:
        st, body = self.request("POST", f"/v1/models/{self.model}/unload", timeout=600)
        if st != 200:
            raise RuntimeError(f"unload: HTTP {st} {body[:300]!r}")

    def chat(self, payload: dict, max_tokens: int = None, schema: bool = True) -> dict:
        body = {k: v for k, v in payload.items() if k != "model"}
        if not schema:
            body.pop("response_format", None)
        if max_tokens:
            body["max_tokens"] = max_tokens
        body.update(model=self.model, stream=True, stream_options={"include_usage": True})
        out = {"ok": False, "ttft": None, "total": None, "prompt_tokens": None, "cached_tokens": None,
               "completion_tokens": None, "schema": schema}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        t = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                     headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            out["error"] = f"HTTP {r.status}"
            r.read()
            conn.close()
            return out
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                out["ok"] = True
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            for c in obj.get("choices") or []:
                d = c.get("delta") or {}
                if out["ttft"] is None and (d.get("content") or d.get("reasoning_content")):
                    out["ttft"] = round(time.perf_counter() - t, 4)
            u = obj.get("usage")
            if u:
                out["prompt_tokens"] = u.get("prompt_tokens")
                out["completion_tokens"] = u.get("completion_tokens")
                out["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        out["total"] = round(time.perf_counter() - t, 4)
        conn.close()
        return out

    def disk_read(self):
        return disk_read(self.proc.pid)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)

    def log_lines(self) -> list:
        with open(self.logpath, "rb") as f:
            f.seek(self.logstart)
            return f.read().decode("utf-8", "replace").splitlines()


def phases(lines: list) -> list:
    """Every `load phases` line of this engine: {graph, first_pass, attention, batch_cal, draft_cal, read_gb}."""
    out = []
    for line in lines:
        m = re.search(r"load phases \S+: (.*)$", line)
        if not m:
            continue
        row = {}
        for part in m.group(1).split(", "):
            name, _, value = part.rpartition(" ")
            if part.startswith("read from disk"):
                name, value = "read_gb", part.split()[3]
            key = {"graph": "graph", "first pass": "first_pass", "attention warm-up": "attention",
                   "batch calibration": "batch_cal", "draft calibration": "draft_cal"}.get(name, name)
            try:
                row[key] = float(value.rstrip("s"))
            except ValueError:
                row[key] = None
        out.append(row)
    return out


def engine_lines(lines: list, pattern: str) -> list:
    return [re.sub(r"^\d\d:\d\d:\d\d ", "", x) for x in lines if pattern in x]


# ---------- the modes ----------

def machine_load() -> dict:
    la = os.getloadavg()
    gpu = None
    try:
        p = subprocess.run(["/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True, timeout=5)
        m = re.search(r'"Device Utilization %"=(\d+)', p.stdout)
        gpu = int(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        pass
    return {"loadavg_1m": round(la[0], 2), "gpu_util": gpu}


class Out:
    def __init__(self, a, mode: str):
        self.dir = os.path.join(a.work, "out")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"{a.model}-{mode}.jsonl")
        self.logpath = os.path.join(self.dir, f"{a.model}-{mode}.log")
        self.mode = mode

    def add(self, row: dict) -> None:
        row = dict(mode=self.mode, at=time.strftime("%Y-%m-%d %H:%M:%S"), **row)
        with open(self.path, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(self.mode, json.dumps({k: v for k, v in row.items() if k not in ("engine_lines",)}, ensure_ascii=False)[:600])


def startup_run(a, out: Out, run: int, cold: bool, payloads: list) -> None:
    src = os.path.join(a.models_src, a.model)
    if cold:
        root = fresh_clone(a.models_src, a.model, os.path.join(a.work, "clone"))
        res, tot = resident_bytes(os.path.join(root, a.model))
        if res > tot * 0.01:
            raise RuntimeError(f"the clone is not cold: {res / 2**30:.2f} of {tot / 2**30:.2f} GiB in the file cache")
    else:
        root = a.models_src
        prime = read_all(src)
        res, tot = resident_bytes(src)
        if res < tot * 0.99:
            raise RuntimeError(f"not warm after reading: {res / 2**30:.2f} of {tot / 2**30:.2f} GiB in the file cache")
    base = os.path.join(a.work, "run", f"startup-{run}")
    shutil.rmtree(base, ignore_errors=True)
    row = {"run": run, "files": "cold" if cold else "warm", "resident_gib": round(res / 2**30, 2), "weights_gib": round(tot / 2**30, 2),
           "machine": machine_load()}
    if not cold:
        row["prime_read_s"] = round(prime, 2)
    e = Engine(a, root, base, a.flags, out.logpath)
    try:
        row["http_s"] = round(e.wait_http(), 3)
        row["load_s"] = round(e.load(), 3)
        row["ready_s"] = round(time.perf_counter() - e.t0, 3)
        row["disk_read_gb_at_ready"] = round((e.disk_read() or 0) / 2**30, 2)
        row["first"] = e.chat(payloads[0])
        row["second"] = e.chat(payloads[2])
        e.unload()
        row["reload_s"] = round(e.load(), 3)
        row["third_after_reload"] = e.chat(payloads[3])
        row["disk_read_gb_total"] = round((e.disk_read() or 0) / 2**30, 2)
    finally:
        e.stop()
        lines = e.log_lines()
        row["phases"] = phases(lines)
        row["engine_lines"] = engine_lines(lines, "loaded ") + engine_lines(lines, "chat ")
        if cold:
            shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(base, ignore_errors=True)
    out.add(row)


def mode_startup(a, payloads: list, cold: bool) -> None:
    out = Out(a, "cold" if cold else "warm")
    for run in range(a.runs):
        startup_run(a, out, run, cold, payloads)


def dir_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for n in files:
            try:
                total += os.lstat(os.path.join(root, n)).st_size
            except OSError:
                pass
    return total


def mode_metal(a, payloads: list) -> None:
    """The engine inside an .app with a bundle id of its own, so that the system's Metal shader cache for it starts
    empty (it is kept per bundle id under DARWIN_USER_CACHE_DIR): run 0 compiles every pipeline from scratch, the later
    runs find them in that cache. Weights warm. The .app and its cache directory are removed at the end."""
    out = Out(a, "metal")
    src = os.path.join(a.models_src, a.model)
    cache_root = subprocess.run(["/usr/bin/getconf", "DARWIN_USER_CACHE_DIR"], capture_output=True, text=True).stdout.strip()
    ident = "ai.luoke.engine.coldstart." + secrets.token_hex(4)
    cache_dir = os.path.join(cache_root, ident)
    top = os.path.join(a.work, "app")
    app = os.path.join(top, "LuokeEngineColdStart.app")
    shutil.rmtree(top, ignore_errors=True)
    os.makedirs(os.path.join(app, "Contents", "MacOS"))
    with open(os.path.join(app, "Contents", "Info.plist"), "wb") as f:
        plistlib.dump({"CFBundleIdentifier": ident, "CFBundleName": "LuokeEngineColdStart", "CFBundleExecutable": "luoke-engine",
                       "CFBundlePackageType": "APPL", "LSUIElement": True}, f)
    binary = os.path.join(app, "Contents", "MacOS", "luoke-engine")
    shutil.copy2(a.bin, binary)
    if os.path.exists(cache_dir):
        raise RuntimeError("the cache directory of a new bundle id already exists")
    try:
        for run in range(a.runs):
            read_all(src)
            base = os.path.join(a.work, "run", f"metal-{run}")
            shutil.rmtree(base, ignore_errors=True)
            row = {"run": run, "metal_cache_before_mb": round(dir_bytes(cache_dir) / 2**20, 1), "machine": machine_load()}
            e = Engine(a, a.models_src, base, a.flags, out.logpath, binary=binary)
            try:
                row["http_s"] = round(e.wait_http(), 3)
                row["load_s"] = round(e.load(), 3)
                row["ready_s"] = round(time.perf_counter() - e.t0, 3)
                row["first"] = e.chat(payloads[0])
                row["second"] = e.chat(payloads[2])
                row["plain_long"] = e.chat(payloads[7], max_tokens=8, schema=False)
            finally:
                e.stop()
                lines = e.log_lines()
                row["phases"] = phases(lines)
                row["engine_lines"] = engine_lines(lines, "loaded ") + engine_lines(lines, "chat ")
                shutil.rmtree(base, ignore_errors=True)
            row["metal_cache_after_mb"] = round(dir_bytes(cache_dir) / 2**20, 1)
            out.add(row)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(top, ignore_errors=True)


def mode_rawread(a) -> None:
    """Reading the weight files with plain 8 MB reads, one thread: a fresh clone (from disk), then again (file cache)."""
    out = Out(a, "rawread")
    for run in range(a.runs):
        root = fresh_clone(a.models_src, a.model, os.path.join(a.work, "clone"))
        d = os.path.join(root, a.model)
        try:
            res, tot = resident_bytes(d)
            cold = read_all(d)
            warm = read_all(d)
            out.add({"run": run, "weights_gib": round(tot / 2**30, 2), "resident_before_gib": round(res / 2**30, 2),
                     "cold_s": round(cold, 3), "warm_s": round(warm, 3), "cold_gb_per_s": round(tot / 1e9 / cold, 2),
                     "warm_gb_per_s": round(tot / 1e9 / warm, 2)})
        finally:
            shutil.rmtree(root, ignore_errors=True)


def mode_disk(a, payloads: list) -> None:
    out = Out(a, "disk")
    src = os.path.join(a.models_src, a.model)
    on_base = os.path.join(a.work, "run", "disk-on")
    off_base = os.path.join(a.work, "run", "disk-off")
    shutil.rmtree(on_base, ignore_errors=True)
    disk_flags = ["--prefix-disk-mb", str(a.disk_mb)]

    def one(arm: str, rep: int, prime: bool = False) -> None:
        read_all(src)
        base = on_base if arm == "on" else off_base
        if arm == "off":
            shutil.rmtree(off_base, ignore_errors=True)
        e = Engine(a, a.models_src, base, a.flags + (disk_flags if arm == "on" else []), out.logpath)
        row = {"arm": arm, "rep": rep, "prime": prime, "machine": machine_load()}
        try:
            e.wait_http()
            row["load_s"] = round(e.load(), 3)
            row["first"] = e.chat(payloads[0 if prime else 5])
            row["second"] = e.chat(payloads[6])
            st, body = e.request("GET", "/v1/status")
            models = (json.loads(body).get("models") or []) if st == 200 else []
            row["prefix_disk"] = next((m.get("prefix_disk") for m in models if m.get("id") == a.model), None)
        finally:
            e.stop()
            row["engine_lines"] = engine_lines(e.log_lines(), "prefix disk") + engine_lines(e.log_lines(), "chat ")
        out.add(row)

    one("on", -1, prime=True)
    for rep in range(a.runs):
        for arm in (("on", "off") if rep % 2 == 0 else ("off", "on")):
            one(arm, rep)
    shutil.rmtree(on_base, ignore_errors=True)
    shutil.rmtree(off_base, ignore_errors=True)


def mode_twice(a, payloads: list) -> None:
    out = Out(a, "twice")
    src = os.path.join(a.models_src, a.model)
    for run in range(a.runs):
        read_all(src)
        base = os.path.join(a.work, "run", f"twice-{run}")
        shutil.rmtree(base, ignore_errors=True)
        e = Engine(a, a.models_src, base, a.flags + ["--prefix-cache-mb", "0"], out.logpath)
        row = {"run": run, "machine": machine_load()}
        try:
            e.wait_http()
            row["load_s"] = round(e.load(), 3)
            r0 = e.disk_read()
            row["plain_1"] = e.chat(payloads[0], max_tokens=8, schema=False)
            row["plain_2"] = e.chat(payloads[0], max_tokens=8, schema=False)
            row["schema_1"] = e.chat(payloads[0], max_tokens=8)
            row["schema_2"] = e.chat(payloads[0], max_tokens=8)
            row["schema_other_mail"] = e.chat(payloads[2], max_tokens=8)
            row["disk_read_mb_during_requests"] = round(((e.disk_read() or 0) - (r0 or 0)) / 2**20, 1)
        finally:
            e.stop()
            row["engine_lines"] = engine_lines(e.log_lines(), "chat ")
            shutil.rmtree(base, ignore_errors=True)
        out.add(row)


def mode_idle(a, payloads: list) -> None:
    out = Out(a, "idle")
    src = os.path.join(a.models_src, a.model)
    settings = [("keep-warm 0", ["--keep-warm-seconds", "0"], {}),
                ("keep-warm 0 + MLX residency refresh 1 s", ["--keep-warm-seconds", "0"], {"MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS": "1000"}),
                ("keep-warm 2 (default)", [], {})]
    gaps = [0, 2, 5, 10]
    for name, flags, env in settings:
        read_all(src)
        base = os.path.join(a.work, "run", "idle")
        shutil.rmtree(base, ignore_errors=True)
        e = Engine(a, a.models_src, base, a.flags + flags, out.logpath, env)
        try:
            e.wait_http()
            e.load()
            k = 4
            for i in range(2):          # the system prompt into the cache, everything compiled
                e.chat(payloads[k], max_tokens=8)
                k += 1
            for rep in range(a.runs):
                for gap in gaps:
                    time.sleep(gap)
                    r = e.chat(payloads[k], max_tokens=8)
                    k += 1
                    out.add({"setting": name, "rep": rep, "idle_s": gap, "ttft": r["ttft"], "prompt_tokens": r["prompt_tokens"],
                             "cached_tokens": r["cached_tokens"], "ok": r["ok"]})
        finally:
            e.stop()
            shutil.rmtree(base, ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bin", required=True)
    p.add_argument("--models-src", required=True, help="directory with one directory per model (read only)")
    p.add_argument("--work", required=True)
    p.add_argument("--payloads", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--modes", default="warm,cold,disk,twice,idle")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--disk-mb", type=int, default=1024)
    p.add_argument("--flags", default="", help="more serve flags, one string")
    a = p.parse_args()
    a.flags = a.flags.split()
    with open(a.payloads) as f:
        payloads = [json.loads(x) for x in f if x.strip()]
    os.makedirs(a.work, exist_ok=True)
    p2 = subprocess.run([a.bin, "--version"], capture_output=True, text=True)
    log("engine", (p2.stdout or p2.stderr).strip(), "model", a.model, "modes", a.modes)
    for mode in a.modes.split(","):
        if mode == "warm":
            mode_startup(a, payloads, cold=False)
        elif mode == "cold":
            mode_startup(a, payloads, cold=True)
        elif mode == "metal":
            mode_metal(a, payloads)
        elif mode == "rawread":
            mode_rawread(a)
        elif mode == "disk":
            mode_disk(a, payloads)
        elif mode == "twice":
            mode_twice(a, payloads)
        elif mode == "idle":
            mode_idle(a, payloads)
        else:
            raise SystemExit(f"no mode {mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
