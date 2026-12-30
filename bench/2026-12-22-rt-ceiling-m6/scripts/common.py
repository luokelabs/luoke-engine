"""起一个引擎、发请求的公用部分：只经 HTTP，只用标准库。引擎只听 127.0.0.1 的随机端口、用随机密钥，按自己起的 PID 停。

和 bench/2026-12-21-rt-ceiling/scripts/common.py 一样，多了从外面看引擎进程占多少内存的部分（`usage`、`Watch`）。"""
import ctypes
import hashlib
import http.client
import json
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Engine:
    def __init__(self, binary, models, model, serve_args="", log_path=None):
        self.model = model
        self.base = tempfile.mkdtemp(prefix="luoke-bench-")
        self.key = secrets.token_hex(16)
        self.port = free_port()
        fd = os.open(os.path.join(self.base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": self.key}}, f)
        self.cmd = [os.path.abspath(binary), "serve", "--base-path", self.base, "--model-dir", os.path.abspath(models),
                    "--host", "127.0.0.1", "--port", str(self.port), "--memory-guard-gb", "0"] + shlex.split(serve_args)
        self.log_path = log_path or os.path.join(self.base, "engine.log")
        self.log = open(self.log_path, "w")
        env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
        env["HF_HUB_OFFLINE"] = "1"
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd="/")
        self.load_seconds = None

    def headers(self):
        return {"Content-Type": "application/json", "Authorization": "Bearer " + self.key}

    def call(self, method, path, body=None, timeout=1800):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=self.headers())
        r = c.getresponse()
        raw = r.read().decode("utf-8", "replace")
        c.close()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw

    def start(self):
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited with {self.proc.returncode}, see {self.log_path}")
            try:
                if self.call("GET", "/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > 120:
                raise RuntimeError("engine did not start")
            time.sleep(0.2)
        t = time.time()
        st, obj = self.call("POST", f"/v1/models/{self.model}/load", {})
        if st != 200:
            raise RuntimeError(f"load failed: {st} {obj}")
        self.load_seconds = round(time.time() - t, 2)
        return self

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
        shutil.rmtree(self.base, ignore_errors=True)

    def stream(self, body):
        """一条流式请求。返回 dict：首字、各块到的时刻（相对发出）、usage、答复的摘要；不留答复的文字。"""
        body = dict(body, model=self.model, stream=True, stream_options={"include_usage": True})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        t0 = time.perf_counter()
        c.request("POST", "/v1/chat/completions", body=json.dumps(body, ensure_ascii=False).encode(), headers=self.headers())
        r = c.getresponse()
        if r.status != 200:
            err = r.read().decode("utf-8", "replace")[:300]
            c.close()
            return {"status": r.status, "error": err}
        times, usage, digest, error, text = [], None, hashlib.sha256(), None, []
        while True:
            raw = r.readline()
            if not raw:
                break
            now = time.perf_counter()
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            obj = json.loads(line[6:])
            if obj.get("error"):
                error = json.dumps(obj["error"], ensure_ascii=False)[:300]
                break
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if d.get("tool_calls"):
                    piece += json.dumps([(t.get("function") or {}) for t in d["tool_calls"]], ensure_ascii=False, sort_keys=True)
                if piece:
                    times.append(now - t0)
                    digest.update(piece.encode())
                    text.append(piece)
        end = time.perf_counter()
        c.close()
        u = usage or {}
        return {"status": 200, "error": error, "ttft": times[0] if times else None, "total": end - t0,
                "times": [round(t, 4) for t in times], "prompt_tokens": u.get("prompt_tokens"),
                "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "completion_tokens": u.get("completion_tokens"), "answer_sha256": digest.hexdigest()[:16],
                "_text": "".join(text)}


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


def usage(pid):
    """进程自己的内存，系统记的：phys_footprint（活动监视器的「内存」）、它起来以后的最高值、驻留的。不用特权。"""
    u = _RUsage()
    if _proc.proc_pid_rusage(int(pid), 4, ctypes.byref(u)) != 0:
        return None
    return {"footprint": u.ri_phys_footprint, "footprint_max": u.ri_lifetime_max_phys_footprint, "resident": u.ri_resident_size}


def system_memory():
    """整台机器的：钉住的（wired）页、换出去的。映射着用的专家在用时是钉住的文件页，不算在进程的 footprint 里。"""
    out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    pages = {line.split(":")[0]: int(line.split(":")[1].strip().rstrip(".")) for line in out.splitlines()[1:] if ":" in line}
    swap = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(swap.split("used = ")[1].split("M")[0]) if "used = " in swap else None
    return {"wired": pages.get("Pages wired down", 0) * page, "free": pages.get("Pages free", 0) * page, "swap_used_mb": used}


class Watch:
    """隔 0.1 秒看一次进程的 footprint、驻留，隔 1 秒看一次整台机器钉住的；`take()` 给出上次取以来的最高值。"""

    def __init__(self, pid):
        self.pid, self.lock, self.stop = pid, threading.Lock(), threading.Event()
        self.high = {}
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def note(self, values):
        with self.lock:
            for k, v in values.items():
                if v is not None:
                    self.high[k] = max(self.high.get(k, 0), v)

    def run(self):
        n = 0
        while not self.stop.is_set():
            u = usage(self.pid)
            if u:
                self.note({"footprint": u["footprint"], "resident": u["resident"]})
            if n % 10 == 0:
                try:
                    m = system_memory()
                    self.note({"wired": m["wired"], "swap_used_mb": m["swap_used_mb"]})
                except (OSError, ValueError, IndexError):
                    pass
            n += 1
            self.stop.wait(0.1)

    def take(self):
        with self.lock:
            high, self.high = self.high, {}
        return high

    def close(self):
        self.stop.set()
        self.thread.join(5)


def public(record):
    """记录里要写出去的那些：不带答复的文字。"""
    return {k: v for k, v in record.items() if not k.startswith("_")}


def version(binary):
    return subprocess.run([binary, "--version"], capture_output=True, text=True).stdout.strip()
