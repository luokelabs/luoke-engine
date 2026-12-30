#!/usr/bin/env python3
"""一格：起一个引擎进程，量完停掉。只用标准库（macOS 自带的 Python 3.9 能跑）。

    python3 -I cell.py --root R --bin B --models M --experts-dir D --experts-gb 4|8|...|mem
                       --mode solo|hog|limit|scan [--hog-gb 10.6] [--guard G] --label L --out results.jsonl

请求和 bench/2026-12-21-rt-acceptance/ 一样（同一份 serve_bench.py 里的提示词和流式客户端，放在本脚本旁边）：温度 0、关思考、流式。

- solo：加载，一条预热，读提示词 1 千、4 千、1.6 万 token 各三条，三条各出 512 个 token，4 条同时发各出 256 个 token 做两遍。
- hog：先起 hog.py 占住 --hog-gb（十进制 GB）并隔 5 秒重写一遍，等它占好再起引擎；请求同 solo，不读 1 千的。
- limit：引擎带 `--memory-guard-gb <--guard>` 起，一条短请求、一条约 1.9 万 token 的请求、再一条短请求，各记 200 还是 507。
- scan：不设上限起，发一条短请求，然后用契约 §7 的接口把上限从低往高一档一档调，每档发一条短请求，找头一个回 200 的上限。

每秒采一次：引擎进程的 phys_footprint、驻留；整机 vm_stat（钉住的、文件页、匿名页、压缩器、空闲、pageouts、swapouts）、
交换区用量、内存压力级别。交换区比开始多 --swap-stop MB、或者压力连着 --critical-secs 秒在 4 级，就停掉自己的进程（记 `emergency`）。
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True, help="自己的目录：引擎的 base-path、HOME、TMPDIR 都放这里")
ap.add_argument("--bin", required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--model", default="Qwen4-35B-A3B-oQ3e-mtp")
ap.add_argument("--experts-dir", default="")
ap.add_argument("--experts-gb", default="4", help="数，或者 mem（专家全读进内存）")
ap.add_argument("--mode", default="solo", choices=["solo", "hog", "limit", "scan"])
ap.add_argument("--hog-gb", type=float, default=10.6)
ap.add_argument("--guard", type=float, default=0.0)
ap.add_argument("--guard-after", type=float, default=0.0, help="limit 用：加载完以后用 §7 的接口定的上限（GiB）")
ap.add_argument("--scan", default="", help="scan 用：起、止、步长（GiB），如 7.0,9.0,0.1")
ap.add_argument("--lengths", default="")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--label", required=True)
ap.add_argument("--round", default="1")
ap.add_argument("--port", type=int, default=18611)
ap.add_argument("--swap-stop", type=float, default=3000.0)
ap.add_argument("--critical-secs", type=int, default=10)
ap.add_argument("--hard-minutes", type=float, default=14.0)
ap.add_argument("--out", required=True)
ap.add_argument("--samples", default="")
ap.add_argument("--calm-gib", type=float, default=6.5, help="起之前等整机钉住的内存降到这个数以下（别人的 GPU 活走了）")
ap.add_argument("--calm-wait", type=float, default=300)
ap.add_argument("--with-others", action="store_true", help="不等别人的活走、中途来了也不停（limit、scan 只看状态码，不看速度）")
a = ap.parse_args()

os.environ.setdefault("CMP3_ROOT", a.root)
os.environ.setdefault("CMP3_LOCK_OWNER", os.path.expanduser("~/mlx-rt-bench.lock/owner"))
sys.path.insert(0, HERE)
import serve_bench as sb  # noqa: E402  提示词、流式客户端、proc_pid_rusage

GIB = 1024 ** 3


def gib(n):
    return None if n is None else round(n / GIB, 3)


def machine():
    out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    p = {}
    for line in out.splitlines()[1:]:
        m = re.match(r'"?([^:"]+)"?:\s+(\d+)', line.strip())
        if m:
            p[m.group(1).strip()] = int(m.group(2))
    g = lambda k: p.get(k, 0) * page  # noqa: E731
    lv = sb.sysctl("kern.memorystatus_vm_pressure_level")
    return {"wired": g("Pages wired down"), "free": g("Pages free") + g("Pages speculative"), "file": g("File-backed pages"),
            "anon": g("Anonymous pages"), "compressor": g("Pages occupied by compressor"), "compressed": g("Pages stored in compressor"),
            "pageouts": p.get("Pageouts"), "swapouts": p.get("Swapouts"), "swapins": p.get("Swapins"), "pageins": p.get("Pageins"),
            "swap_mb": sb.swap_used_mb(), "level": int(lv) if lv.isdigit() else None}


def others():
    """别的用户的进程里占 CPU 多或者驻留大的（这台机器是共用的）：[用户, pid, %cpu, 驻留 MB, 命令]。"""
    me = os.environ.get("USER", "")
    out = subprocess.run(["/bin/ps", "-axo", "user=,pid=,%cpu=,rss=,comm="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        x = line.split(None, 4)
        if len(x) < 5 or x[0] == me or x[0] == "root" or x[0].startswith("_"):
            continue
        try:
            cpu, rss = float(x[2]), int(x[3]) / 1024
        except ValueError:
            continue
        if cpu >= 10 or rss >= 300:
            found.append(["other", int(x[1]), cpu, round(rss), os.path.basename(x[4])[:40]])
    return found


def heavy(found):
    """里面算得上「大的活」的：驻留 1 GB 以上的（模型在 GPU 上时驻留不大，1 GB 已经是在跑模型了），
    或者正在算的 Python（在神经引擎上跑模型的进程驻留只有 0.3 GB，也让这边出字从 40 掉到 29 token/秒）。"""
    return [x for x in found if x[3] >= 1000 or ("ython" in x[4] and x[2] >= 10 and x[3] >= 200)]


def machine_gib(m):
    return {k: (gib(v) if k in ("wired", "free", "file", "anon", "compressor", "compressed") else v) for k, v in m.items()}


class Sampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.stop_ev, self.lock = path, threading.Event(), threading.Lock()
        self.pid = self.hog = None
        self.phase = "start"
        self.high = {}                 # phase -> 采到的最高 footprint
        self.fp_max = 0
        self.swap0 = None
        self.max_swap = self.max_level = 0
        self.max_wired = 0
        self.min_free = None
        self.critical = 0
        self.emergency = None
        self.on_emergency = None

    def run(self):
        f = open(self.path, "a") if self.path else None
        while not self.stop_ev.is_set():
            try:
                m = machine()
                s = {"t": round(time.time(), 2), "phase": self.phase, **m}
                self.n = getattr(self, "n", 0) + 1
                why = None
                if self.n % 3 == 1:
                    o = others()
                    if o:
                        s["others"] = o
                        self.others_seen = getattr(self, "others_seen", 0) + 1
                    self.heavy_seen = getattr(self, "heavy_seen", 0) + 1 if heavy(o) else 0
                    if self.heavy_seen >= 2 and not a.with_others:    # 别人起了大的活（连着两次看到）：这一格的数不能用，也别把人家挤进交换区
                        why = f"another user's job: {heavy(o)}"
                if self.pid:
                    u = sb.rusage(self.pid)
                    if u:
                        s.update(fp=u["fp"], rss=u["rss"], fp_max=u["fp_max"])
                        with self.lock:
                            self.high[self.phase] = max(self.high.get(self.phase, 0), u["fp"])
                            self.fp_max = max(self.fp_max, u["fp_max"])
                if self.hog:
                    u = sb.rusage(self.hog)
                    if u:
                        s["hog_fp"] = u["fp"]
                with self.lock:
                    if m["swap_mb"] is not None:
                        if self.swap0 is None:
                            self.swap0 = m["swap_mb"]
                        self.max_swap = max(self.max_swap, m["swap_mb"])
                    self.max_level = max(self.max_level, m["level"] or 0)
                    self.max_wired = max(self.max_wired, m["wired"])
                    self.min_free = m["free"] if self.min_free is None else min(self.min_free, m["free"])
                self.critical = self.critical + 1 if m["level"] == 4 else 0
                if self.swap0 is not None and m["swap_mb"] is not None and m["swap_mb"] - self.swap0 > a.swap_stop:
                    why = f"swap grew {m['swap_mb'] - self.swap0:.0f} MB"
                if self.critical >= a.critical_secs:
                    why = f"pressure level 4 for {self.critical} s"
                if why and not self.emergency:
                    self.emergency = why
                    s["emergency"] = why
                    if self.on_emergency:
                        self.on_emergency()
                if f:
                    f.write(json.dumps(s) + "\n")
                    f.flush()
            except Exception as e:  # noqa: BLE001
                if f:
                    f.write(json.dumps({"t": time.time(), "error": str(e)}) + "\n")
            self.stop_ev.wait(1.0)


def call(method, path, body=None, headers=None, timeout=1500):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=timeout)
    h = {"Content-Type": "application/json", "Authorization": "Bearer " + sb.API_KEY}
    h.update(headers or {})
    c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=h)
    r = c.getresponse()
    raw = r.read().decode("utf-8", "replace")
    hd = dict(r.getheaders())
    c.close()
    try:
        return r.status, json.loads(raw), hd
    except ValueError:
        return r.status, raw, hd


def snapshot(pid):
    st = call("GET", "/v1/status")[1]
    mem = st.get("memory", {}) if isinstance(st, dict) else {}
    u = sb.rusage(pid) or {}
    return {"active_gib": gib(mem.get("active_bytes")), "cache_gib": gib(mem.get("cache_bytes")), "peak_gib": gib(mem.get("peak_bytes")),
            "ceiling_gib": gib(mem.get("ceiling_bytes")), "footprint_gib": gib(u.get("fp")), "footprint_max_gib": gib(u.get("fp_max")),
            "resident_gib": gib(u.get("rss")), "machine": machine_gib(machine())}


def one(kind, messages, max_tokens, **tags):
    r = sb.stream_chat(a.port, a.model, messages, max_tokens)
    u = r["usage"] or {}
    pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
    rec = {"kind": kind, **tags, "error": r["error"], "prompt_tokens": pt, "completion_tokens": ct,
           "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
           "ttft_s": r["ttft"] and round(r["ttft"], 3), "t_end_s": r.get("t_end") and round(r["t_end"], 3)}
    if r["ttft"] and pt:
        rec["prefill_tps"] = round(pt / r["ttft"], 1)
    if ct and r["t_first"] is not None and r["t_last"] is not None and r["t_last"] > r["t_first"] and ct > 1:
        rec["decode_tps"] = round((ct - 1) / (r["t_last"] - r["t_first"]), 2)
    print(f"  {kind} {tags} pt={pt} ct={ct} pre={rec.get('prefill_tps')} dec={rec.get('decode_tps')} err={r['error']}", flush=True)
    return rec


def conc(n, rnd, max_tokens):
    res = [None] * n
    t0 = time.time()

    def go(i):
        res[i] = sb.stream_chat(a.port, a.model, sb.conc_prompt(i, rnd), max_tokens)
    ths = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.time() - t0
    toks = [((r["usage"] or {}).get("completion_tokens") or 0) for r in res]
    rec = {"kind": "conc", "n": n, "round": rnd, "wall_s": round(wall, 2), "completion_tokens": toks,
           "agg_tps": round(sum(toks) / wall, 2) if wall else None, "ttft_s": [r["ttft"] and round(r["ttft"], 2) for r in res],
           "errors": [r["error"] for r in res]}
    print(f"  conc agg={rec['agg_tps']} toks={toks} err={[e for e in rec['errors'] if e]}", flush=True)
    return rec


def short():
    """一条短请求，不走流：返回状态码。"""
    st, obj, _ = call("POST", "/v1/chat/completions", {"model": a.model, "messages": [{"role": "user", "content": "你好"}],
                                                        "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    return st


def long_prompt(mails=380):   # 同 bench/2026-12-22-rt-ceiling-m6/scripts/ceiling.py：380 封是 18,978 个 token
    body = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, mails + 1))
    return [{"role": "user", "content": body + "一共多少封？只答数字。"}]


def ask(messages, max_tokens=16):
    t = time.time()
    st, obj, _ = call("POST", "/v1/chat/completions", {"model": a.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                                                        "chat_template_kwargs": {"enable_thinking": False}})
    usage = obj.get("usage", {}) if isinstance(obj, dict) else {}
    code = (obj.get("error") or {}).get("omlx_code") if isinstance(obj, dict) and st != 200 else None
    return {"status": st, "seconds": round(time.time() - t, 2), "prompt_tokens": usage.get("prompt_tokens"), "code": code}


def set_ceiling(gigabytes):
    _, _, hd = call("POST", "/admin/api/login", {"api_key": sb.API_KEY})
    cookie = hd.get("Set-Cookie", "").split(";")[0]
    st, _, _ = call("POST", "/admin/api/global-settings", {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": gigabytes},
                    headers={"Cookie": cookie})
    assert st == 200, st


def main():
    for d in ("base", "home", "tmp", "results"):
        os.makedirs(os.path.join(a.root, d), exist_ok=True)
    sf = os.path.join(a.root, "base", "settings.json")
    if not os.path.exists(sf):
        import secrets
        fd = os.open(sf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": secrets.token_hex(24)}}, f)
    sb.API_KEY = json.load(open(sf))["auth"]["api_key"]
    if not sb.lock_ok():
        sys.exit("refusing: CMP3_LOCK_TOKEN is not the current holder of the machine lock")
    cmd = [a.bin, "serve", "--base-path", os.path.join(a.root, "base"), "--model-dir", a.models, "--host", "127.0.0.1",
           "--port", str(a.port), "--memory-guard-gb", str(a.guard), "--prefix-disk-mb", "0"]
    if a.experts_gb != "mem":
        cmd += ["--qwen4-experts-dir", a.experts_dir, "--qwen4-experts-gb", a.experts_gb]
    rec = {"label": a.label, "mode": a.mode, "round": a.round, "experts_gb": a.experts_gb, "guard_gb": a.guard,
           "date": time.strftime("%F %T"), "macos": subprocess.run(["/usr/bin/sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip(),
           "chip": sb.sysctl("machdep.cpu.brand_string"), "mem_bytes": int(sb.sysctl("hw.memsize") or 0),
           "version": subprocess.run([a.bin, "--version"], capture_output=True, text=True).stdout.strip(),
           "flags": " ".join(x for x in cmd[1:] if not x.startswith("/"))}
    sampler = Sampler(a.samples)
    procs = {}

    def stop_all():
        for name in ("engine", "hog"):
            p = procs.get(name)
            if p is not None and p.poll() is None:
                p.terminate()

    sampler.on_emergency = stop_all
    watchdog = threading.Timer(a.hard_minutes * 60, lambda: (rec.__setitem__("hard_deadline", True), stop_all()))
    watchdog.daemon = True
    watchdog.start()
    t = time.time()
    calm = 0
    while calm < 3 and time.time() - t < a.calm_wait and not a.with_others:      # 别人的 GPU 活还占着内存时先等
        calm = calm + 1 if machine()["wired"] < a.calm_gib * GIB and not heavy(others()) else 0
        time.sleep(1)
    rec["calm"] = {"waited_s": round(time.time() - t, 1), "ok": calm >= 3, "others": others()}
    if calm < 3 and not a.with_others:
        print(f"not calm after {a.calm_wait:.0f} s: wired {gib(machine()['wired'])} GiB, others {others()}; this cell is not run", flush=True)
        sys.exit(3)
    rec["before"] = machine_gib(machine())
    sampler.start()
    env = dict(os.environ, HOME=os.path.join(a.root, "home"), TMPDIR=os.path.join(a.root, "tmp") + "/", HF_HUB_OFFLINE="1")
    reqs = []
    try:
        if a.mode == "hog":
            ready = os.path.join(a.root, "tmp", "hog.ready")
            if os.path.exists(ready):
                os.remove(ready)
            procs["hog"] = subprocess.Popen(["/usr/bin/python3", "-I", os.path.join(HERE, "hog.py"), "--gb", str(a.hog_gb), "--ready", ready],
                                            stdout=open(os.path.join(a.root, "results", "hog.log"), "a"), stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, cwd=a.root)
            sampler.hog = procs["hog"].pid
            with open(os.path.join(a.root, "results", "hog-pid"), "w") as f:
                f.write(f"{procs['hog'].pid}\n")
            sampler.phase = "hog"
            t = time.time()
            while not os.path.exists(ready):
                if procs["hog"].poll() is not None or time.time() - t > 120 or sampler.emergency:
                    raise RuntimeError("hog did not come up")
                time.sleep(0.5)
            # 刚占好的时候系统先把这块内存塞进压缩器（文件缓存满着时），以后每重写一遍再搬出来，要一两分钟才停：
            # 等压缩器占的回到量之前的水平（多不过 1 GiB）连着 5 秒再起引擎，最多等 240 秒
            t, quiet = time.time(), 0
            while quiet < 5 and time.time() - t < 240 and not sampler.emergency:
                quiet = quiet + 1 if machine()["compressor"] <= (rec["before"]["compressor"] + 1.0) * GIB else 0
                time.sleep(1)
            rec["hog"] = {"pid": procs["hog"].pid, "gb": a.hog_gb, "footprint_gib": gib((sb.rusage(procs["hog"].pid) or {}).get("fp")),
                          "settled_s": round(time.time() - t, 1), "settled": quiet >= 5, "machine": machine_gib(machine())}
        sampler.phase = "load"
        log = open(os.path.join(a.root, "results", f"engine-{a.label}.log"), "ab")
        t0 = time.time()
        p = procs["engine"] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=a.root)
        with open(os.path.join(a.root, "results", "engine-pid"), "w") as f:
            f.write(f"{p.pid}\n")
        sampler.pid = p.pid
        eng = {"port": a.port, "api_model": a.model, "ready_path": "/v1/models", "load_path": f"/v1/models/{a.model}/load"}
        if a.mode in ("limit", "scan"):
            while call_ok() is False:
                if p.poll() is not None or time.time() - t0 > 120:
                    raise RuntimeError("engine did not start")
                time.sleep(0.2)
            tl = time.time()
            st, obj, _ = call("POST", f"/v1/models/{a.model}/load", {})
            rec["load"] = {"status": st, "seconds": round(time.time() - tl, 2), "body": obj if st != 200 else None}
            rec["loaded"] = snapshot(p.pid)
            if st == 200 and a.mode == "limit":
                sampler.phase = "limit"
                if a.guard_after:            # 起的时候不带上限（带了加载就回 507），加载完用 §7 的接口定
                    set_ceiling(a.guard_after)
                    rec["guard_after_gib"] = a.guard_after
                    rec["ceiling_set"] = snapshot(p.pid)
                rec["short_before"] = short()
                rec["rest"] = snapshot(p.pid)
                rec["long"] = [ask(long_prompt()), ask(long_prompt())]
                rec["after_long"] = snapshot(p.pid)
                rec["short_after"] = short()
            elif st == 200:
                sampler.phase = "scan"
                rec["short_before"] = short()
                rec["rest"] = snapshot(p.pid)
                lo, hi, step = [float(x) for x in a.scan.split(",")]
                rec["scan"] = []
                g = lo
                while g <= hi + 1e-9:
                    set_ceiling(round(g, 3))
                    s1 = short()
                    rec["scan"].append({"ceiling_gib": round(g, 3), "short": s1})
                    print(f"  ceiling {g:.2f}: {s1}", flush=True)
                    if s1 == 200 and "first_ok_gib" not in rec:
                        rec["first_ok_gib"] = round(g, 3)
                        small = ask(sb.prefill_prompt(1024, 0))
                        rec["at_first_ok_1k"] = small
                        g2 = g
                        while small["status"] != 200 and g2 <= hi + 2:
                            g2 += step
                            set_ceiling(round(g2, 3))
                            small = ask(sb.prefill_prompt(1024, 0))
                        rec["first_ok_1k_gib"] = round(g2, 3)
                        break
                    g += step
                rec["end"] = snapshot(p.pid)
        else:
            rd = sb.wait_ready(eng, p, 600)
            rec["load"] = {"seconds": (rd.get("load_call") or {}).get("seconds"), "status": (rd.get("load_call") or {}).get("status"),
                           "first_token_s": rd.get("first_token_s"), "models_ok_s": rd.get("models_ok_s")}
            if not rd.get("first_token_s"):
                raise RuntimeError(f"engine not ready: {rd}")
            rec["loaded"] = snapshot(p.pid)
            sampler.phase = "warmup"
            reqs.append(one("warmup", sb.prefill_prompt(1024, 99), 32))
            time.sleep(3)
            rec["rest"] = snapshot(p.pid)
            lengths = [int(x) for x in (a.lengths or ("4096,16384" if a.mode == "hog" else "1024,4096,16384")).split(",")]
            for L in lengths:
                sampler.phase = f"prefill{L}"
                for r in range(a.runs):
                    if sampler.emergency or p.poll() is not None:
                        break
                    reqs.append(one("prefill", sb.prefill_prompt(L, r), 16, target=L, run=r))
            rec["after_prefill"] = snapshot(p.pid) if p.poll() is None else None
            sampler.phase = "decode"
            for r in range(a.runs):
                if sampler.emergency or p.poll() is not None:
                    break
                reqs.append(one("decode", sb.decode_prompt(r), 512, run=r))
            rec["after_decode"] = snapshot(p.pid) if p.poll() is None else None
            sampler.phase = "conc"
            for rnd in range(2):
                if sampler.emergency or p.poll() is not None:
                    break
                reqs.append(conc(4, rnd, 256))
            sampler.phase = "idle"
            time.sleep(6)
            rec["end"] = snapshot(p.pid) if p.poll() is None else None
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        print("ERROR", rec["error"], flush=True)
    finally:
        watchdog.cancel()
        with sampler.lock:
            rec["footprint_max_gib"] = gib(sampler.fp_max)
            rec["footprint_high_by_phase_gib"] = {k: gib(v) for k, v in sampler.high.items()}
            rec["swap_mb_start"], rec["swap_mb_max"] = sampler.swap0, sampler.max_swap
            rec["level_max"] = sampler.max_level
            rec["machine_wired_max_gib"], rec["machine_free_min_gib"] = gib(sampler.max_wired), gib(sampler.min_free)
        rec["emergency"] = sampler.emergency
        rec["others_seen_samples"] = getattr(sampler, "others_seen", 0)
        rec["requests"] = reqs
        rec["before_stop"] = machine_gib(machine())
        for name in ("engine", "hog"):
            p = procs.get(name)
            if p is None:
                continue
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(60)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(10)
            rec[name + "_exit"] = p.returncode
        sampler.stop_ev.set()
        sampler.join(5)
        time.sleep(2)
        rec["after"] = machine_gib(machine())
        b, e = rec["before"], rec["before_stop"]
        rec["delta"] = {k: (e[k] - b[k] if e.get(k) is not None and b.get(k) is not None else None) for k in ("pageouts", "swapouts", "swapins", "swap_mb")}
        for f in ("engine-pid", "hog-pid"):
            try:
                os.remove(os.path.join(a.root, "results", f))
            except OSError:
                pass
        with open(a.out, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{a.label}] done: footprint max {rec['footprint_max_gib']} GiB, swap {rec['swap_mb_start']} -> max {rec['swap_mb_max']} MB, "
              f"level max {rec['level_max']}, delta {rec['delta']}, emergency {rec['emergency']}", flush=True)


def call_ok():
    try:
        return call("GET", "/v1/models", timeout=3)[0] == 200
    except OSError:
        return False


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    main()
