#!/usr/bin/env python3
"""16 GB 机器上量 rt/ 的引擎（专家映射着用）：每次起一个引擎进程，量完按 PID 停掉。只用标准库（系统自带的 Python 3.9）。

  bench16.py perf    --experts-gb 4 --label r1-cold     加载、起进程到第一个字、读 1 千 / 4 千 / 1.6 万、单路出 512 个 token
  bench16.py mail    --experts-gb 4 --payloads <mail-samples.jsonl> [--limit 20]   邮件分拣的短请求连着发
  bench16.py ballast --experts-gb 4 [--ballast-gb 7.3]   旁边另起一个占着 7.3 GB 的进程，再量出字、读 4 千
  bench16.py guard   --experts-gb 4 [--guard-gb 10]      设了内存上限：一条短请求、一条约 6000 字的请求，看 200 还是 507

目录都在这个脚本的上一层（`<根>`）：`bin/luoke-engine`、`models/`、`experts/`，结果写到 `results/<格>/`：
meta.json、samples.jsonl（每秒一行）、requests.jsonl、summary.json、engine.log。
提示词和 bench/2026-12-12-qwen4-table-reads/scripts/serve_bench.py 的一样（同样的种子），温度 0、关思考、流式。
引擎只听 127.0.0.1，HOME、TMPDIR 指到 `<根>` 里。交换区比开始时多 4 GB 或内存压力到 4 级就停掉自己的进程。
"""
from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import os
import random
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = "Qwen4-35B-A3B-oQ3e-mtp"
GIB = 2**30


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


def rusage(pid):
    u = _RUsage()
    if _proc.proc_pid_rusage(int(pid), 4, ctypes.byref(u)) != 0:
        return None
    return {"fp": u.ri_phys_footprint, "fp_max": u.ri_lifetime_max_phys_footprint, "rss": u.ri_resident_size,
            "wired": u.ri_wired_size, "rd": u.ri_diskio_bytesread, "pageins": u.ri_pageins}


def sysctl(name):
    try:
        return subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def swap_used_mb():
    m = re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage"))
    return float(m.group(1)) if m else None


def vm_stat():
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


PAGE = 16384


def system_now():
    vs = vm_stat()
    lv = sysctl("kern.memorystatus_vm_pressure_level")
    return {"swap_mb": swap_used_mb(), "level": int(lv) if lv.isdigit() else None, "pageouts": vs.get("Pageouts"),
            "pageins": vs.get("Pageins"), "swapouts": vs.get("Swapouts"), "swapins": vs.get("Swapins"),
            "sys_wired": vs.get("Pages wired down", 0) * PAGE, "sys_free": (vs.get("Pages free", 0) + vs.get("Pages speculative", 0)) * PAGE,
            "sys_file": vs.get("File-backed pages", 0) * PAGE, "sys_compressed": vs.get("Pages occupied by compressor", 0) * PAGE,
            "sys_anon": vs.get("Anonymous pages", 0) * PAGE}


class Sampler(threading.Thread):
    """每秒一行：引擎进程的 phys_footprint、一生最高值、驻留、读盘；整机的交换区、压力级别、pageouts、钉住的页。"""

    def __init__(self, path, swap_limit_mb=4096):
        super().__init__(daemon=True)
        self.path, self.stop_ev, self.lock = path, threading.Event(), threading.Lock()
        self.pid, self.extra_pids, self.phase = None, {}, "start"
        self.base = system_now()
        self.swap_limit = swap_limit_mb
        self.tripped = None
        self.kill = []           # PIDs to stop when the limits trip (our own)
        self.max = {"fp": 0, "fp_max": 0, "rss": 0, "level": 0, "swap_mb": self.base["swap_mb"] or 0, "sys_wired": 0}
        self.by_phase = {}

    def snap(self):
        s = {"t": round(time.time(), 2), "phase": self.phase}
        s.update(system_now())
        if self.pid:
            u = rusage(self.pid)
            if u:
                s.update(u)
        for name, pid in list(self.extra_pids.items()):
            u = rusage(pid)
            if u:
                s[name + "_fp"] = u["fp"]
                s[name + "_rss"] = u["rss"]
        with self.lock:
            for k in self.max:
                if s.get(k) is not None:
                    self.max[k] = max(self.max[k], s[k])
            if s.get("fp") is not None:
                self.by_phase[self.phase] = max(self.by_phase.get(self.phase, 0), s["fp"])
        grown = (s["swap_mb"] or 0) - (self.base["swap_mb"] or 0)
        if self.tripped is None and (grown > self.swap_limit or (s["level"] or 0) >= 4):
            self.tripped = {"t": s["t"], "phase": self.phase, "swap_grown_mb": grown, "level": s["level"]}
            for pid in self.kill:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return s

    def run(self):
        with open(self.path, "a") as f:
            while not self.stop_ev.is_set():
                t = time.time()
                try:
                    f.write(json.dumps(self.snap()) + "\n")
                    f.flush()
                except Exception as e:  # noqa: BLE001
                    f.write(json.dumps({"t": time.time(), "error": str(e)}) + "\n")
                self.stop_ev.wait(max(0.05, 1.0 - (time.time() - t)))


# ---------------------------------------------------------------- 提示词（和 serve_bench.py 的一样）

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
WORDS_PER_TOKEN = 0.78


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
    seed = 7_000_000 + tokens * 10 + run
    body = synth_text(int(tokens * WORDS_PER_TOKEN), seed)
    return [{"role": "user", "content": f"Log {seed}.\n\n{body}\n\nIn one short sentence, what is the most common word in the log above?"}]


DECODE_TOPICS = [
    "a lighthouse keeper who finds a map hidden in the wall of the lighthouse",
    "two engineers repairing a tram line in a mountain town during the first snow",
    "a young cartographer who travels down a river to measure its length",
    "a baker in a harbor city who receives a letter from a sister she has not seen in years",
]


def decode_prompt(run):
    t = DECODE_TOPICS[run % len(DECODE_TOPICS)]
    return [{"role": "user", "content": f"Write a long, detailed story of at least 900 words about {t}. "
             "Use plain prose with several paragraphs and no headings or lists."}]


ZH_A = "仓库 车间 会议 报表 订单 客户 合同 样品 物流 预算 排期 设备 图纸 质检 库存 发票 培训 巡检 班组 工艺".split()
ZH_B = "已经确认 需要复核 推迟到下周 按计划进行 还缺一份材料 由值班的同事跟进 本周内完成 暂时搁置 重新报价 安排在周四".split()
ZH_C = "请相关的同事留意 具体的数字见附表 有变化会另行通知 上次遗留的问题一并处理 现场的记录已经归档 负责人签字后生效".split()


def zh_text(chars, seed):
    r = random.Random(seed)
    out, n = [], 0
    while n < chars:
        s = f"第{r.randint(1, 400)}项：{r.choice(ZH_A)}和{r.choice(ZH_A)}的{r.choice(ZH_A)}{r.choice(ZH_B)}，{r.choice(ZH_C)}。"
        out.append(s)
        n += len(s)
    return "".join(out)


def zh_prompt(chars, seed):
    return [{"role": "user", "content": f"记录 {seed}。\n\n{zh_text(chars, seed)}\n\n用一句话说说上面的记录里提到最多的是哪一类事情。"}]


# ---------------------------------------------------------------- 引擎


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Engine:
    def __init__(self, odir, experts_gb, guard_gb=0.0, extra=()):
        self.base = os.path.join(ROOT, "base-" + secrets.token_hex(4))
        os.makedirs(self.base)
        for d in ("home", "tmp"):
            os.makedirs(os.path.join(ROOT, d), exist_ok=True)
        self.key, self.port = secrets.token_hex(16), free_port()
        fd = os.open(os.path.join(self.base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": self.key}}, f)
        self.cmd = [os.path.join(ROOT, "bin", "luoke-engine"), "serve", "--base-path", self.base, "--model-dir",
                    os.path.join(ROOT, "models"), "--host", "127.0.0.1", "--port", str(self.port),
                    "--memory-guard-gb", ("%g" % guard_gb), "--prefix-disk-mb", "0",
                    "--qwen4-experts-dir", os.path.join(ROOT, "experts"), "--qwen4-experts-gb", ("%g" % experts_gb)] + list(extra)
        self.log_path = os.path.join(odir, "engine.log")
        self.log = open(self.log_path, "ab")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "MLX_"))}
        env.update(HF_HUB_OFFLINE="1", HOME=os.path.join(ROOT, "home"), TMPDIR=os.path.join(ROOT, "tmp") + "/")
        self.t_spawn = time.time()
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     cwd=ROOT, start_new_session=True)

    def headers(self):
        return {"Content-Type": "application/json", "Authorization": "Bearer " + self.key}

    def call(self, method, path, body=None, timeout=1800):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request(method, path, body=None if body is None else json.dumps(body, ensure_ascii=False).encode(), headers=self.headers())
        r = c.getresponse()
        raw = r.read().decode("utf-8", "replace")
        c.close()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw

    def start(self, deadline=900):
        """起来、加载、第一个字。返回各段用时；加载不成时带 `load_error`。"""
        out = {}
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"engine exited with {self.proc.returncode}")
            try:
                if self.call("GET", "/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - self.t_spawn > 120:
                raise RuntimeError("engine did not start")
            time.sleep(0.05)
        out["listening_s"] = round(time.time() - self.t_spawn, 3)
        t = time.time()
        st, obj = self.call("POST", f"/v1/models/{MODEL}/load", {}, timeout=deadline)
        out["load_call_s"] = round(time.time() - t, 3)
        out["load_status"] = st
        if st != 200:
            out["load_error"] = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)[:400]
            return out
        r = self.stream([{"role": "user", "content": "Say OK."}], 1)
        out["first_token_s"] = round(time.time() - self.t_spawn, 3) if not r["error"] else None
        out["first_request"] = {k: r.get(k) for k in ("error", "ttft", "total", "prompt_tokens")}
        return out

    def status(self):
        try:
            st, obj = self.call("GET", "/v1/status", timeout=10)
            return obj if st == 200 else {"status": st}
        except OSError as e:
            return {"error": str(e)}

    def stream(self, messages, max_tokens, extra=None, body=None, timeout=3600):
        body = dict(body) if body else {"messages": messages, "temperature": 0, "max_tokens": max_tokens,
                                        "chat_template_kwargs": {"enable_thinking": False}}
        body.update(model=MODEL, stream=True, stream_options={"include_usage": True})
        if extra:
            body.update(extra)
        res = {"error": None, "status": None, "ttft": None, "total": None, "t_first": None, "t_last": None, "chunks": 0,
               "usage": None, "finish": None, "text": ""}
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            t0 = time.perf_counter()
            c.request("POST", "/v1/chat/completions", body=json.dumps(body, ensure_ascii=False).encode(), headers=self.headers())
            r = c.getresponse()
            res["status"] = r.status
            if r.status != 200:
                res["error"] = f"HTTP {r.status}: {r.read()[:300].decode(errors='replace')}"
                res["total"] = time.perf_counter() - t0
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
                d = json.loads(payload)
                now = time.perf_counter() - t0
                if d.get("error"):
                    res["error"] = "stream error: " + json.dumps(d["error"], ensure_ascii=False)[:300]
                    break
                if d.get("usage"):
                    res["usage"] = d["usage"]
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        res["chunks"] += 1
                        if res["t_first"] is None:
                            res["t_first"] = now
                        res["t_last"] = now
                        res["text"] += piece
                    if ch.get("finish_reason"):
                        res["finish"] = ch["finish_reason"]
            res["total"] = time.perf_counter() - t0
            res["ttft"] = res["t_first"]
            c.close()
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"
        u = res["usage"] or {}
        res["prompt_tokens"], res["completion_tokens"] = u.get("prompt_tokens"), u.get("completion_tokens")
        res["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        return res

    def stop(self):
        if self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.kill(self.proc.pid, signal.SIGKILL)
                self.proc.wait(10)
        self.log.close()
        shutil.rmtree(self.base, ignore_errors=True)
        return self.proc.returncode


class Cell:
    def __init__(self, name, a, guard_gb=0.0):
        self.odir = os.path.join(ROOT, "results", name)
        os.makedirs(self.odir, exist_ok=True)
        self.a = a
        self.sampler = Sampler(os.path.join(self.odir, "samples.jsonl"))
        self.meta = {"cell": name, "date": time.strftime("%F %T"), "chip": sysctl("machdep.cpu.brand_string"),
                     "mem_bytes": sysctl("hw.memsize"), "macos": subprocess.run(["/usr/bin/sw_vers", "-productVersion"],
                                                                               capture_output=True, text=True).stdout.strip(),
                     "experts_gb": a.experts_gb, "guard_gb": guard_gb, "label": a.label, "system_before": self.sampler.base,
                     "loadavg_before": [round(x, 2) for x in os.getloadavg()]}
        self.summary = {"cell": name}
        self.log = open(os.path.join(self.odir, "requests.jsonl"), "a")
        self.guard_gb = guard_gb
        self.eng = None

    def begin(self):
        if not self.sampler.is_alive():
            self.sampler.start()
        self.eng = Engine(self.odir, self.a.experts_gb, self.guard_gb)
        self.meta["cmd"] = [x.replace(ROOT, "<root>") for x in self.eng.cmd]
        self.meta["engine_version"] = subprocess.run([self.eng.cmd[0], "--version"], capture_output=True, text=True).stdout.strip()
        self.sampler.pid = self.eng.proc.pid
        self.sampler.kill.append(self.eng.proc.pid)
        self.sampler.phase = "load"
        rd = self.eng.start()
        u = rusage(self.eng.proc.pid) or {}
        rd["disk_read_gb"] = round(u.get("rd", 0) / 1e9, 3)
        rd["fp_after_load_gib"] = round(u.get("fp", 0) / GIB, 3)
        self.summary["load"] = rd
        print("  load:", rd, flush=True)
        return rd.get("load_status") == 200 and rd.get("first_token_s") is not None

    def one(self, kind, messages, max_tokens, extra=None, body=None, rest=3.0, **tags):
        self.sampler.phase = kind + ("-%s" % tags["target"] if "target" in tags else "")
        pid = self.eng.proc.pid
        before, sys0 = rusage(pid) or {}, system_now()
        r = self.eng.stream(messages, max_tokens, extra, body)
        after, sys1 = rusage(pid) or {}, system_now()
        pt, ct = r["prompt_tokens"], r["completion_tokens"]
        rec = {"kind": kind, **tags, "error": r["error"], "status": r["status"], "prompt_tokens": pt, "completion_tokens": ct,
               "cached_tokens": r["cached_tokens"], "ttft_s": r["ttft"] and round(r["ttft"], 3), "total_s": r["total"] and round(r["total"], 3),
               "finish": r["finish"], "text_head": r["text"][:120], "text_chars": len(r["text"]),
               "disk_read_mb": round((after.get("rd", 0) - before.get("rd", 0)) / 1e6, 1),
               "fp_before": before.get("fp"), "fp_after": after.get("fp"), "fp_max": after.get("fp_max"),
               "swap_mb_before": sys0["swap_mb"], "swap_mb_after": sys1["swap_mb"], "level_before": sys0["level"], "level_after": sys1["level"],
               "pageouts": (sys1["pageouts"] or 0) - (sys0["pageouts"] or 0), "swapouts": (sys1["swapouts"] or 0) - (sys0["swapouts"] or 0),
               "sys_wired_after": sys1["sys_wired"], "t_wall": time.strftime("%T")}
        if r["ttft"] and pt:
            rec["prefill_tps"] = round((pt - (r["cached_tokens"] or 0)) / r["ttft"], 1)
        if ct and ct > 1 and r["t_first"] is not None and r["t_last"] > r["t_first"]:
            rec["decode_tps"] = round((ct - 1) / (r["t_last"] - r["t_first"]), 2)
        st = self.eng.status()
        if isinstance(st, dict):
            mem = st.get("memory") if isinstance(st.get("memory"), dict) else st
            rec["status_memory"] = {k: v for k, v in mem.items() if isinstance(v, (int, float)) and "bytes" in k}
        self.sampler.phase = "idle"
        if rest:
            time.sleep(rest)
            idle = rusage(pid) or {}
            rec["fp_idle"] = idle.get("fp")
        rec["_text"] = r["text"]
        self.log.write(json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}, ensure_ascii=False) + "\n")
        self.log.flush()
        print(f"  {kind} {tags} pt={pt} ct={ct} ttft={rec['ttft_s']} pre={rec.get('prefill_tps')} dec={rec.get('decode_tps')} "
              f"fp={after.get('fp', 0) / GIB:.2f} idle={(rec.get('fp_idle') or 0) / GIB:.2f} po={rec['pageouts']} "
              f"swap={sys1['swap_mb']} lv={sys1['level']} err={r['error']}", flush=True)
        return rec

    def end(self, error=None):
        s = self.sampler
        if error:
            self.summary["error"] = error
        pid = self.eng.proc.pid if self.eng else None
        last = (rusage(pid) or {}) if pid else {}
        rc = self.eng.stop() if self.eng else None
        time.sleep(2)
        s.stop_ev.set()
        s.join(5)
        after = system_now()
        with s.lock:
            self.summary["peak"] = {"lifetime_max_gib": round(max(s.max["fp_max"], last.get("fp_max", 0)) / GIB, 3),
                                    "lifetime_max_gb": round(max(s.max["fp_max"], last.get("fp_max", 0)) / 1e9, 3),
                                    "sampled_fp_gib": round(s.max["fp"] / GIB, 3), "rss_gib": round(s.max["rss"] / GIB, 3),
                                    "max_level": s.max["level"], "max_swap_mb": s.max["swap_mb"],
                                    "sys_wired_max_gib": round(s.max["sys_wired"] / GIB, 3),
                                    "by_phase_gib": {k: round(v / GIB, 3) for k, v in s.by_phase.items()}}
        self.summary["tripped"] = s.tripped
        self.summary["engine_exit"] = rc
        self.summary["swap_mb"] = {"before": s.base["swap_mb"], "after": after["swap_mb"]}
        self.summary["pageouts"] = (after["pageouts"] or 0) - (s.base["pageouts"] or 0)
        self.summary["swapouts"] = (after["swapouts"] or 0) - (s.base["swapouts"] or 0)
        self.summary["sys_wired_before_gib"] = round(s.base["sys_wired"] / GIB, 3)
        self.meta["system_after"] = after
        json.dump(self.meta, open(os.path.join(self.odir, "meta.json"), "w"), indent=1, ensure_ascii=False)
        json.dump(self.summary, open(os.path.join(self.odir, "summary.json"), "w"), indent=1, ensure_ascii=False)
        print("  done:", json.dumps({k: self.summary[k] for k in ("peak", "tripped", "swap_mb", "pageouts", "swapouts")}), flush=True)


def gb_tag(x):
    return ("%g" % x).replace(".", "p")


def perf(a):
    c = Cell(f"perf-e{gb_tag(a.experts_gb)}-{a.label}", a)
    err = None
    try:
        if c.begin():
            c.one("warmup", prefill_prompt(1024, 99), 32)
            for L, runs in ((1024, a.runs), (4096, a.runs), (16384, a.long_runs)):
                for r in range(runs):
                    if c.sampler.tripped:
                        break
                    c.one("prefill", prefill_prompt(L, r), 16, target=L, run=r)
            for r in range(a.runs):
                if c.sampler.tripped:
                    break
                c.one("decode", decode_prompt(r), 512, run=r)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        print("ERROR", err, flush=True)
    c.end(err)


def mail(a):
    rows = [json.loads(line) for line in open(a.payloads, encoding="utf-8") if line.strip()][: a.limit]
    c = Cell(f"mail-e{gb_tag(a.experts_gb)}-{a.label}", a)
    err = None
    try:
        if c.begin():
            c.one("warmup", [{"role": "user", "content": "你好，用一句话介绍你自己。"}], 24)
            for i, row in enumerate(rows):
                if c.sampler.tripped:
                    break
                body = {k: v for k, v in row.items() if k not in ("model", "stream", "stream_options")}
                rec = c.one("mail", None, None, body=body, rest=0, index=i)
                try:
                    json.loads(rec["_text"])
                    ok = True
                except ValueError:
                    ok = False
                c.summary.setdefault("json_ok", []).append(ok)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        print("ERROR", err, flush=True)
    c.end(err)


def ballast(a):
    c = Cell(f"ballast-e{gb_tag(a.experts_gb)}-{a.label}", a)
    err, b = None, None
    try:
        ready = os.path.join(c.odir, "ballast.ready")
        if os.path.exists(ready):
            os.remove(ready)
        b = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "ballast.py"), str(a.ballast_gb), ready],
                             stdout=open(os.path.join(c.odir, "ballast.log"), "w"), stderr=subprocess.STDOUT, start_new_session=True)
        c.meta["ballast_pid"] = b.pid
        c.sampler.extra_pids["ballast"] = b.pid
        c.sampler.kill.append(b.pid)
        c.sampler.phase = "ballast-fill"
        # the sampler runs from here so that the fill is watched too
        s0 = c.sampler
        s0.start()
        t0 = time.time()
        while not os.path.exists(ready):
            if b.poll() is not None:
                raise RuntimeError(f"ballast exited with {b.returncode}")
            if s0.tripped:
                raise RuntimeError("limits tripped while the ballast was filling")
            if time.time() - t0 > 600:
                raise RuntimeError("ballast not ready")
            time.sleep(1)
        s0.phase = "ballast-settle"
        time.sleep(20)
        c.summary["ballast"] = {"fill_s": round(time.time() - t0 - 20, 1), "after_fill": system_now(),
                                "fp_gib": round((rusage(b.pid) or {}).get("fp", 0) / GIB, 3)}
        print("  ballast:", c.summary["ballast"], flush=True)
        if c.begin():
            c.one("warmup", prefill_prompt(1024, 99), 32)
            for r in range(2):
                if s0.tripped:
                    break
                c.one("decode", decode_prompt(r), 512, run=r)
            for r in range(2):
                if s0.tripped:
                    break
                c.one("prefill", prefill_prompt(4096, r), 16, target=4096, run=r)
            c.summary["ballast"]["fp_end_gib"] = round((rusage(b.pid) or {}).get("fp", 0) / GIB, 3)
            c.summary["ballast"]["rss_end_gib"] = round((rusage(b.pid) or {}).get("rss", 0) / GIB, 3)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        print("ERROR", err, flush=True)
    finally:
        try:
            c.end(err)
        finally:
            if b is not None and b.poll() is None:
                os.kill(b.pid, signal.SIGTERM)
                try:
                    b.wait(20)
                except subprocess.TimeoutExpired:
                    os.kill(b.pid, signal.SIGKILL)


def plain(c, kind, messages, max_tokens, **tags):
    """一次答完的请求：只看状态码和用时。"""
    c.sampler.phase = kind
    t = time.time()
    try:
        st, obj = c.eng.call("POST", "/v1/chat/completions", {"model": MODEL, "messages": messages, "temperature": 0,
                                                              "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
    except Exception as e:  # noqa: BLE001
        st, obj = None, f"{type(e).__name__}: {e}"
    u = (obj.get("usage") or {}) if isinstance(obj, dict) else {}
    err = None
    if st != 200:
        err = (json.dumps(obj.get("error"), ensure_ascii=False) if isinstance(obj, dict) else str(obj))[:300]
    r = rusage(c.eng.proc.pid) or {}
    status = c.eng.status()
    mem = status.get("memory") if isinstance(status, dict) and isinstance(status.get("memory"), dict) else status
    rec = {"kind": kind, **tags, "status": st, "seconds": round(time.time() - t, 2), "prompt_tokens": u.get("prompt_tokens"),
           "completion_tokens": u.get("completion_tokens"), "error": err, "fp": r.get("fp"), "fp_max": r.get("fp_max"),
           "status_memory": {k: v for k, v in (mem or {}).items() if isinstance(v, (int, float)) and "bytes" in k},
           "t_wall": time.strftime("%T")}
    c.log.write(json.dumps(rec, ensure_ascii=False) + "\n")
    c.log.flush()
    print("  ", rec, flush=True)
    c.sampler.phase = "idle"
    return rec


def set_ceiling(eng, gigabytes):
    """契约 §7 的兼容接口：登录拿 Cookie，再定上限。返回 /v1/status 里的 ceiling_bytes。"""
    def post(path, body, headers):
        c = http.client.HTTPConnection("127.0.0.1", eng.port, timeout=30)
        c.request("POST", path, body=json.dumps(body).encode(), headers=dict({"Content-Type": "application/json"}, **headers))
        r = c.getresponse()
        r.read()
        out = (r.status, dict(r.getheaders()))
        c.close()
        return out
    _, headers = post("/admin/api/login", {"api_key": eng.key}, {})
    cookie = headers.get("Set-Cookie", "").split(";")[0]
    st, _ = post("/admin/api/global-settings", {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": gigabytes}, {"Cookie": cookie})
    return st, (eng.status().get("memory") or {}).get("ceiling_bytes")


def guard(a):
    after = a.set_after_load
    c = Cell(f"guard{gb_tag(a.guard_gb)}{'-after' if after else ''}-e{gb_tag(a.experts_gb)}-{a.label}", a, guard_gb=0.0 if after else a.guard_gb)
    err = None
    try:
        c.sampler.start()
        c.eng = Engine(c.odir, a.experts_gb, 0.0 if after else a.guard_gb)
        c.meta["cmd"] = [x.replace(ROOT, "<root>") for x in c.eng.cmd]
        c.sampler.pid = c.eng.proc.pid
        c.sampler.kill.append(c.eng.proc.pid)
        c.sampler.phase = "load"
        while True:
            try:
                if c.eng.call("GET", "/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            if c.eng.proc.poll() is not None or time.time() - c.eng.t_spawn > 120:
                raise RuntimeError("engine did not start")
            time.sleep(0.05)
        t = time.time()
        st, obj = c.eng.call("POST", f"/v1/models/{MODEL}/load", {}, timeout=900)
        c.summary["load"] = {"load_status": st, "load_call_s": round(time.time() - t, 3),
                             "load_error": None if st == 200 else json.dumps(obj, ensure_ascii=False)[:400]}
        print("  load:", c.summary["load"], flush=True)
        if st == 200:
            if after:
                plain(c, "short-before", [{"role": "user", "content": "你好，用一句话介绍你自己。"}], 24)
                c.summary["set_ceiling"] = dict(zip(("status", "ceiling_bytes"), set_ceiling(c.eng, a.guard_gb)))
                print("  ceiling:", c.summary["set_ceiling"], flush=True)
            plain(c, "short", [{"role": "user", "content": "你好，用一句话介绍你自己。"}], 24)
            plain(c, "long", zh_prompt(6000, 1), 64, chars=6000)
            plain(c, "long-again", zh_prompt(6000, 1), 64, chars=6000)
            plain(c, "long-other", zh_prompt(6000, 2), 64, chars=6000)
            plain(c, "short-after", [{"role": "user", "content": "你好，用一句话介绍你自己。"}], 24)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {e}"
        print("ERROR", err, flush=True)
    c.end(err)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["perf", "mail", "ballast", "guard"])
    p.add_argument("--experts-gb", type=float, required=True)
    p.add_argument("--label", default="r1")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--long-runs", type=int, default=2)
    p.add_argument("--payloads")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--ballast-gb", type=float, default=7.3)
    p.add_argument("--guard-gb", type=float, default=10.0)
    p.add_argument("--set-after-load", action="store_true", help="guard：不带上限起来、加载，再用契约 §7 的接口定上限")
    a = p.parse_args()
    print(f"[{a.mode} experts-gb={a.experts_gb} {a.label}] {time.strftime('%F %T')} before: {system_now()}", flush=True)
    {"perf": perf, "mail": mail, "ballast": ballast, "guard": guard}[a.mode](a)


if __name__ == "__main__":
    main()
