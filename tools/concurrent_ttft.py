#!/usr/bin/env python3
"""几条请求同时到时的首字和出字间隔：起一个引擎，只经 HTTP 量，只用标准库。

    python3 tools/concurrent_ttft.py --engine <luoke-engine> --models <模型的上一级目录> --model Qwen3.5-9B-4bit \
        --out <结果目录> [--label main] [--serve-args "--prefill-step-size 512"] [--scenarios burst,closed,join,stall,cutin,prefill,mixed]

量八样（`--scenarios` 挑着跑，不给时跑前六样）：

- burst：c 条短请求一起到（同一个系统提示、带 JSON Schema，像邮件分拣；每晚对比的重放 `--concurrency` 就是这样发的），
  一共 `--bursts` 次。按出首字的先后排：第一条、最后一条各等多久。
- closed：c 条连接一条接一条地发短请求（同上），c 取 `--concurrency`。每条的首字、整条用时、相邻两块之间的间隔。
- join：c-1 条在出字（长答复），这时来一条新的短请求：它的首字，和它等首字这段时间里旁边几条的出字间隔。
- stall：k 条在出字（k 取 `--stall-decoders`），这时来一条 `--long-tokens` 个 token、接不上缓存的提示词：
  旁边几条在它预填充期间的出字间隔（最长的、分布），它自己的首字；另量它单独来时的首字。
- cutin：一条 `--long-tokens` 的长提示词预填充到 `--cutin-after` 秒时来一条短请求：短的那条等多久出首字。
- prefill：接不上缓存的提示词，长度取 `--prefill-lengths`，一条单独来、两条同时来各要多久出首字。
  单条的「长度 → 首字」的线告诉我们每条请求有多少固定的开销；两条同时是现在排着队预填充的实际用时。
- mixed：`--mixed-clients` 条连接同时一条接一条地发，其中 `--mixed-long` 条发接不上缓存的长提示词（`--long-tokens` 个 token，
  每条连接 `--mixed-long-requests` 条），别的发短请求（同 closed）；长的都发完了，短的也不再发新的。量已经在出字的请求两块之间
  停多久（各条出首字以后相邻两块的间隔：长提示词的预填充、别的短请求的预填充都会让它们停），长提示词和短请求各自的首字，合计出字。
  每条请求的提示词只由（第几轮、第几条连接、这条连接的第几条）定，开关两边跑出来的答复能按 `key` 逐条比。
  这是闭环的：哪边短请求答得快，哪边就多发短请求，两边干的活不一样多，首字不好直接比（见 open）。
- open：先起 `--open-decoders` 条一直出字的请求，再照一张固定的时间表发：`--open-seconds` 秒里短请求按每秒 `--open-short-rate` 条
  随机到（固定的种子），`--mixed-long` 条长提示词（`--long-tokens`）均匀地到。两边发的请求、发的时刻都一样，比得了首字。
  量出字间隔（一直出字的那几条在这段时间里的，加上短请求、长提示词出首字以后的）、长短各自的首字、合计出字。

提示词是脚本自己生成的（固定的种子、常见的英文词），每条开头带一个不重复的编号，所以除了有意共用的系统提示都接不上
前缀缓存。token 数靠先发一条 `max_tokens` 为 1 的请求读 `usage.prompt_tokens` 来对，实际的数记在结果里。

结果：`records.jsonl`（每条请求一行：首字、用时、各块到的时刻、答复的摘要），`summary.md`（表），`meta.json`（引擎的版本和参数、
机器、开始和结束时的负载），`engine.log`（引擎自己的日志，里面没有提示词和答复）。

引擎默认最多 8 条同时走。`--serve-args` 里没写 `--max-concurrent-requests` 时，脚本把它放开到这次要量的最多条数
（默认的 `--concurrency` 是到 16），实际带的参数记在 `meta.json` 的 `serve_command` 里。

引擎只听 127.0.0.1 的随机端口、用随机密钥，量完按自己起的 PID 停掉。计时的数要机器上没有别的 GPU 活才作数：
`meta.json` 里记了开始和结束时的系统负载，`--note` 可以写上当时的情况。
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import random
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

WORDS = ("the of and to in is that for it as was with be by on not he this are or his from at which but have an had they "
         "you were their one all we can her has there been if more when will would who so no out up into than them only "
         "some could these two may then do first any my now such like our over man even most made after also did many "
         "before must through years where much your way well down should because each just those people how too little "
         "state good very make world still own see men work long get here between both life being under never day same "
         "another know while last might us great old year off come since against go came right used take three report "
         "invoice meeting project schedule payment account deadline review contract delivery budget office client order "
         "request update server ticket release travel flight hotel receipt renewal reminder notice shipment survey").split()

SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"category": {"type": "string", "enum": ["work", "personal", "finance", "travel", "notice", "other"]},
                         "priority": {"type": "integer", "minimum": 1, "maximum": 5},
                         "needs_reply": {"type": "boolean"},
                         "summary": {"type": "string", "maxLength": 80}},
          "required": ["category", "priority", "needs_reply", "summary"]}

SYSTEM_HEAD = ("You sort incoming mail. Read the message and answer with one JSON object with the fields category, priority, "
               "needs_reply and summary. Keep the summary to one short sentence. Rules and examples follow. ")


def text(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words))


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def pct(values: list, q: float) -> float | None:
    """分位数（最近的那个样本，不插值）。"""
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


def ms(x: float | None) -> str:
    return "—" if x is None else f"{x * 1000:.0f}"


def sec(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


class Engine:
    def __init__(self, args):
        self.model = args.model
        self.base = tempfile.mkdtemp(prefix="luoke-ttft-")
        self.key = secrets.token_hex(16)
        self.port = free_port()
        fd = os.open(os.path.join(self.base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": self.key}}, f)
        extra = shlex.split(args.serve_args)
        if "--max-concurrent-requests" not in extra:
            # 引擎默认最多 8 条同时走，多的排队；要量到 16 条同时，就得放开到用得着的条数
            want = args.concurrency + [k + 1 for k in args.stall_decoders] + [2]
            if "mixed" in args.scenarios:
                want.append(args.mixed_clients)
            if "open" in args.scenarios:
                want.append(args.open_decoders + 24)
            extra += ["--max-concurrent-requests", str(max(want))]
        self.cmd = [args.engine, "serve", "--base-path", self.base, "--model-dir", args.models, "--host", "127.0.0.1",
                    "--port", str(self.port), "--memory-guard-gb", "0"] + extra
        self.log_path = os.path.join(args.out, "engine.log")
        self.log = open(self.log_path, "w")
        env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
        env["HF_HUB_OFFLINE"] = "1"
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd="/")

    def headers(self) -> dict:
        return {"Content-Type": "application/json", "Authorization": "Bearer " + self.key}

    def call(self, method: str, path: str, body=None, timeout: float = 900):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=self.headers())
        r = c.getresponse()
        raw = r.read().decode("utf-8", "replace")
        c.close()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            return r.status, raw

    def start(self) -> None:
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"引擎没起来（退出码 {self.proc.returncode}），见 {self.log_path}")
            try:
                if self.call("GET", "/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            if time.time() - t0 > 120:
                raise RuntimeError("引擎启动超时")
            time.sleep(0.2)
        st, obj = self.call("POST", f"/v1/models/{self.model}/load", {})
        if st != 200:
            raise RuntimeError(f"模型加载失败：{st} {obj}")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
        shutil.rmtree(self.base, ignore_errors=True)


class Stream(threading.Thread):
    """一条流式请求。`times` 是每块（带文字的）到的时刻；`stop()` 关连接，引擎那边按取消算。"""

    def __init__(self, engine: Engine, body: dict, kind: str, start_gate: threading.Event | None = None):
        super().__init__(daemon=True)
        self.engine, self.kind, self.gate = engine, kind, start_gate
        self.body = dict(body, stream=True, stream_options={"include_usage": True})
        self.sent = self.finished = None
        self.times: list[float] = []
        self.usage = None
        self.status = None
        self.error = None
        self.finish = None
        self.ended = None           # 带 finish_reason 的那一块到的时刻
        self._digest = hashlib.sha256()   # 答复的摘要：比两次的答复一样不一样，不留答复本身
        self._sock = None
        self._stopped = False

    def run(self) -> None:
        if self.gate is not None:
            self.gate.wait()
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.engine.port, timeout=1800)
            data = json.dumps(self.body).encode()
            c.connect()
            self._sock = c.sock     # 答复带 Connection: close，getresponse 以后 c.sock 是 None，stop() 要用的先留一份
            self.sent = time.perf_counter()
            c.request("POST", "/v1/chat/completions", body=data, headers=self.engine.headers())
            r = c.getresponse()
            self.status = r.status
            if r.status != 200:
                self.error = r.read().decode("utf-8", "replace")[:300]
                return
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
                    self.error = json.dumps(obj["error"], ensure_ascii=False)[:300]
                    break
                if obj.get("usage"):
                    self.usage = obj["usage"]
                for ch in obj.get("choices", []):
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece:
                        self.times.append(now)
                        self._digest.update(piece.encode())
                    if ch.get("finish_reason"):
                        self.finish = ch["finish_reason"]
                        self.ended = now
        except (OSError, http.client.HTTPException, ValueError) as e:
            if not self._stopped:
                self.error = f"{type(e).__name__}: {e}"[:300]
        finally:
            self.finished = time.perf_counter()

    def stop(self) -> None:
        self._stopped = True
        try:
            if self._sock is not None:
                self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    @property
    def ttft(self) -> float | None:
        if self.sent is None:
            return None
        if self.times:
            return self.times[0] - self.sent
        # 只出了一个不带字的 token（结束符、半个字）就到头了：拿带 finish_reason 的那一块算
        return self.ended - self.sent if self.ended is not None else None

    def gaps(self, since: float | None = None, until: float | None = None) -> list[float]:
        """相邻两块之间的间隔。给了 since、until 就只要和这段时间有重叠的那些（一个停顿跨过窗口的边也算）。"""
        out = []
        for a, b in zip(self.times, self.times[1:]):
            if (since is None or b >= since) and (until is None or a <= until):
                out.append(b - a)
        return out

    def record(self, **extra) -> dict:
        r = {"kind": self.kind, "status": self.status, "error": self.error, "ttft": self.ttft,
             "wall": None if self.finished is None or self.sent is None else self.finished - self.sent,
             "chunks": len(self.times), "finish": self.finish,
             "prompt_tokens": (self.usage or {}).get("prompt_tokens"),
             "cached_tokens": ((self.usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
             "completion_tokens": (self.usage or {}).get("completion_tokens"),
             "answer_sha256": self._digest.hexdigest()[:16],
             "sent": self.sent, "times": [round(t - self.sent, 4) for t in self.times] if self.sent is not None else []}
        r.update(extra)
        return r


class Bench:
    def __init__(self, args, engine: Engine):
        self.args, self.engine = args, engine
        self.rng = random.Random(args.seed)
        self.serial = 0
        self.records = open(os.path.join(args.out, "records.jsonl"), "w")
        self.summary: list[str] = []
        self.words_per_token = 1.0
        self.system = SYSTEM_HEAD

    # ---- 提示词 ----
    def nonce(self, key: str | None = None) -> str:
        """每条请求开头不重复的编号。给了 key 就由它定（mixed 用，各次跑一样），不给就按发的先后数。"""
        if key is not None:
            return f"[{key}-{hashlib.sha256(f'{self.args.seed}-{key}'.encode()).hexdigest()[:10]}]"
        self.serial += 1
        return f"[{self.serial:05d}-{hashlib.sha256(f'{self.args.seed}-{self.serial}'.encode()).hexdigest()[:10]}]"

    def base(self, **over) -> dict:
        p = {"model": self.args.model, "temperature": 0, "top_p": 1, "top_k": 0,
             "chat_template_kwargs": {"enable_thinking": False}}
        p.update(over)
        return p

    def count(self, messages: list) -> int:
        st, obj = self.engine.call("POST", "/v1/chat/completions", self.base(messages=messages, max_tokens=1))
        if st != 200:
            raise RuntimeError(f"数 token 的请求失败：{st} {obj}")
        return obj["usage"]["prompt_tokens"]

    def calibrate(self) -> None:
        """量一个词折多少 token、对话模板自己占多少，再把系统提示凑到 --system-tokens。"""
        empty = self.count([{"role": "user", "content": "a"}])
        n = 2000
        full = self.count([{"role": "user", "content": text(random.Random(1), n)}])
        self.words_per_token = n / max(1, full - empty)
        self.overhead = empty
        self.system = SYSTEM_HEAD + text(random.Random(2), max(0, int((self.args.system_tokens - 40) * self.words_per_token)))
        self.note(f"calibration: {1 / self.words_per_token:.3f} tokens per word, chat template {empty} tokens")

    def short(self, rng: random.Random | None = None, key: str | None = None) -> dict:
        """一条像邮件分拣的短请求：共用的系统提示，各不相同的一封「信」，答复受 Schema 约束。"""
        mail = self.nonce(key) + " " + text(rng or self.rng, int(self.args.user_tokens * self.words_per_token))
        return self.base(messages=[{"role": "system", "content": self.system}, {"role": "user", "content": mail}],
                         max_tokens=self.args.short_max_tokens,
                         response_format={"type": "json_schema", "json_schema": {"name": "triage", "schema": SCHEMA}})

    def decoder(self) -> dict:
        """一条一直出字的请求：不带约束，答复够长。"""
        ask = self.nonce() + " " + self.args.decoder_prompt
        return self.base(messages=[{"role": "user", "content": ask}], max_tokens=self.args.decoder_max_tokens)

    def uncached(self, tokens: int, max_tokens: int = 1, rng: random.Random | None = None, key: str | None = None) -> dict:
        """接不上缓存的一条：开头就是不重复的编号，没有系统提示。"""
        words = max(1, int((tokens - self.overhead - 12) * self.words_per_token))
        ask = self.nonce(key) + " " + text(rng or self.rng, words) + "\nReply with the single word OK."
        return self.base(messages=[{"role": "user", "content": ask}], max_tokens=max_tokens)

    # ---- 记录 ----
    def note(self, line: str) -> None:
        print(time.strftime("%H:%M:%S"), line, flush=True)

    def write(self, stream: Stream, **extra) -> None:
        self.records.write(json.dumps(stream.record(**extra), ensure_ascii=False) + "\n")
        self.records.flush()
        if stream.error:
            self.note(f"request failed ({extra.get('scenario')}): {stream.status} {stream.error}")

    def table(self, title: str, header: list, rows: list, notes: str = "") -> None:
        self.summary += [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        self.summary += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        self.summary += ["", notes, ""] if notes else [""]
        with open(os.path.join(self.args.out, "summary.md"), "w") as f:
            f.write("\n".join(self.head + self.summary) + "\n")

    SETTLE = 1.0

    def start_decoders(self, k: int) -> list[Stream]:
        """起 k 条出字的请求，等它们都出了 30 块、并在了一批里，再让它们平平地走 SETTLE 秒才回来。"""
        ds = [Stream(self.engine, self.decoder(), "decoder") for _ in range(k)]
        for d in ds:
            d.start()
        deadline = time.time() + 120
        while any(len(d.times) < 30 and d.finished is None for d in ds) and time.time() < deadline:
            time.sleep(0.02)
        if ds:
            time.sleep(self.SETTLE)
        return ds

    def stop_decoders(self, ds: list[Stream], scenario: str, window: tuple, **extra) -> tuple[list, list, int]:
        """停掉出字的那几条。返回（窗口里的间隔，窗口之前的间隔，窗口还没完就自己结束了的条数）。"""
        early = sum(1 for d in ds if d.finished is not None and d.finished < window[1])
        for d in ds:
            d.stop()
        for d in ds:
            d.join(30)
        inside, before = [], []
        for d in ds:
            inside += d.gaps(*window)
            # 平时的间隔：窗口开始前那 SETTLE 秒里的（这时都并在一批里了，没有别的请求在预填充）
            before += [b - a for a, b in zip(d.times, d.times[1:]) if window[0] - self.SETTLE <= a and b < window[0]]
            self.write(d, scenario=scenario, window=[round(window[0] - d.sent, 4), round(window[1] - d.sent, 4)], **extra)
        self.idle()
        return inside, before, early

    def idle(self) -> None:
        """等引擎手上的请求都走完（取消是下一轮才生效的）。"""
        time.sleep(0.5)

    # ---- 六样 ----
    def burst(self) -> None:
        rows = []
        for c in self.args.concurrency:
            ttft, first, last, gaps, wall = [], [], [], [], []
            for rnd in range(self.args.bursts):
                gate = threading.Event()
                group = [Stream(self.engine, self.short(), "short", gate) for _ in range(c)]
                for s in group:
                    s.start()
                time.sleep(0.05)            # 都等在门口了再一起放
                gate.set()
                for s in group:
                    s.join()
                for s in group:
                    self.write(s, scenario="burst", concurrency=c, round=rnd)
                    if s.ttft is not None:
                        gaps += s.gaps()
                        wall.append(s.finished - s.sent)
                got = sorted(s.ttft for s in group if s.ttft is not None)
                if len(got) == c:
                    first.append(got[0])
                    last.append(got[-1])
                ttft += got
                self.idle()
            rows.append([c, len(ttft), ms(pct(ttft, 0.5)), ms(pct(ttft, 0.95)), ms(pct(first, 0.5)), ms(pct(last, 0.5)),
                         ms(pct(gaps, 0.5)), ms(pct(gaps, 0.95)), ms(max(gaps, default=None)), sec(pct(wall, 0.5))])
            self.note(f"burst c={c}: ttft p50 {ms(pct(ttft, 0.5))} ms, last {ms(pct(last, 0.5))} ms")
        self.table("burst：c 条短请求一起到",
                   ["一起到几条", "请求数", "首字 p50（毫秒）", "首字 p95", "最先出首字的那条 p50", "最后出首字的那条 p50",
                    "间隔 p50（毫秒）", "间隔 p95", "间隔最长", "整条 p50（秒）"], rows,
                   f"{self.args.bursts} 次合在一起算。提示词同 closed。")

    def closed(self) -> None:
        rows = []
        for c in self.args.concurrency:
            total = max(self.args.closed_requests, 3 * c)
            ttft, wall, gaps, tokens, spans = [], [], [], 0, []
            for rnd in range(self.args.rounds):
                bodies = [self.short() for _ in range(total)]
                lock, done = threading.Lock(), []

                def worker():
                    while True:
                        with lock:
                            if not bodies:
                                return
                            body = bodies.pop()
                        s = Stream(self.engine, body, "short")
                        s.run()
                        with lock:
                            done.append(s)

                t0 = time.perf_counter()
                workers = [threading.Thread(target=worker, daemon=True) for _ in range(c)]
                for w in workers:
                    w.start()
                for w in workers:
                    w.join()
                spans.append(time.perf_counter() - t0)
                for s in done:
                    self.write(s, scenario="closed", concurrency=c, round=rnd)
                    if s.ttft is not None:
                        ttft.append(s.ttft)
                        wall.append(s.finished - s.sent)
                        gaps += s.gaps()
                        tokens += (s.usage or {}).get("completion_tokens") or 0
                self.idle()
            n = total * self.args.rounds
            rows.append([c, n, ms(pct(ttft, 0.5)), ms(pct(ttft, 0.95)), ms(max(ttft, default=None)), ms(pct(gaps, 0.5)),
                         ms(pct(gaps, 0.95)), ms(max(gaps, default=None)), sec(pct(wall, 0.5)),
                         f"{total * 60 / pct(spans, 0.5):.1f}", f"{tokens / sum(spans):.0f}"])
            self.note(f"closed c={c}: ttft p50 {ms(pct(ttft, 0.5))} ms")
        self.table("closed：c 条连接一条接一条发短请求",
                   ["同时几条", "请求数", "首字 p50（毫秒）", "首字 p95", "首字最长", "间隔 p50（毫秒）", "间隔 p95", "间隔最长",
                    "整条 p50（秒）", "每分钟几条", "合计 token/秒"], rows,
                   f"系统提示约 {self.args.system_tokens} 个 token（头一条之后接得上缓存），每条自己的约 {self.args.user_tokens} 个，"
                   f"最多出 {self.args.short_max_tokens} 个，带 JSON Schema。{self.args.rounds} 轮合在一起算。")

    def join(self) -> None:
        rows = []
        for c in self.args.concurrency:
            ttft, inside, before, early = [], [], [], 0
            for rnd in range(self.args.rounds):
                ds = self.start_decoders(c - 1)
                s = Stream(self.engine, self.short(), "short")
                s.run()
                self.write(s, scenario="join", concurrency=c, round=rnd)
                if s.ttft is None:
                    self.stop_decoders(ds, "join", (s.sent, s.finished), concurrency=c, round=rnd)
                    continue
                ttft.append(s.ttft)
                i, b, e = self.stop_decoders(ds, "join", (s.sent, s.times[0]), concurrency=c, round=rnd)
                inside += i
                before += b
                early += e
            rows.append([c, c - 1, ms(pct(ttft, 0.5)), ms(max(ttft, default=None)), ms(pct(before, 0.5)), ms(pct(before, 0.95)),
                         ms(pct(inside, 0.5)), ms(max(inside, default=None)), early])
            self.note(f"join c={c}: ttft p50 {ms(pct(ttft, 0.5))} ms, neighbour gap max {ms(max(inside, default=None))} ms")
        self.table("join：别的在出字时来一条新的短请求",
                   ["同时几条", "在出字的", "新请求首字 p50（毫秒）", "首字最长", "旁边平时的间隔 p50（毫秒）", "平时 p95",
                    "新请求等首字时旁边的间隔 p50", "这时最长", "提前结束的"], rows,
                   f"{self.args.rounds} 轮。「提前结束的」不是 0 时那一行的间隔不全。")

    def stall(self) -> None:
        rows = []
        alone = []
        for rnd in range(self.args.rounds):
            s = Stream(self.engine, self.uncached(self.args.long_tokens, 8), "long")
            s.run()
            self.write(s, scenario="stall", decoders=0, round=rnd)
            if s.ttft is not None:
                alone.append(s.ttft)
            prompt = (s.usage or {}).get("prompt_tokens")
            self.idle()
        rows.append([0, prompt, sec(pct(alone, 0.5)), "—", "—", "—", "—", "—", "—", "—", "—", "—"])
        for k in self.args.stall_decoders:
            ttft, inside, before, early = [], [], [], 0
            for rnd in range(self.args.rounds):
                ds = self.start_decoders(k)
                s = Stream(self.engine, self.uncached(self.args.long_tokens, 8), "long")
                s.run()
                self.write(s, scenario="stall", decoders=k, round=rnd)
                prompt = (s.usage or {}).get("prompt_tokens")
                if s.ttft is None:
                    self.stop_decoders(ds, "stall", (s.sent, s.finished), decoders=k, round=rnd)
                    continue
                ttft.append(s.ttft)
                i, b, e = self.stop_decoders(ds, "stall", (s.sent, s.times[0]), decoders=k, round=rnd)
                inside += i
                before += b
                early += e
            over = [g for g in inside if g > 0.25]
            rows.append([k, prompt, sec(pct(ttft, 0.5)), ms(pct(before, 0.5)), ms(pct(before, 0.99)), ms(pct(inside, 0.5)),
                         ms(pct(inside, 0.95)), ms(pct(inside, 0.99)), ms(max(inside, default=None)),
                         f"{len(over)}/{len(inside)}", f"{len(inside) / max(1, k * self.args.rounds):.0f}", early])
            self.note(f"stall k={k}: long ttft {sec(pct(ttft, 0.5))} s, neighbour gap max {ms(max(inside, default=None))} ms")
        self.table("stall：有请求在出字时来一条长提示词",
                   ["在出字的", "长提示词（token）", "它的首字 p50（秒）", "旁边平时的间隔 p50（毫秒）", "平时 p99",
                    "预填充期间的间隔 p50", "期间 p95", "期间 p99", "期间最长", "期间超过 250 毫秒的", "期间每条出了几个 token", "提前结束的"], rows,
                   f"{self.args.rounds} 轮合在一起算。第一行是长提示词单独来。")

    def cutin(self) -> None:
        """一条 `--long-tokens` 的长提示词在预填充，过 `--cutin-after` 秒来一条短请求：短的那条等多久出首字。"""
        short_alone, short_ttft, long_ttft = [], [], []
        for rnd in range(self.args.rounds):
            s = Stream(self.engine, self.short(), "short")
            s.run()
            self.write(s, scenario="cutin", alone=True, round=rnd)
            if s.ttft is not None:
                short_alone.append(s.ttft)
            self.idle()
            long = Stream(self.engine, self.uncached(self.args.long_tokens, 8), "long")
            long.start()
            time.sleep(self.args.cutin_after)
            s = Stream(self.engine, self.short(), "short")
            s.run()
            long.join()
            self.write(s, scenario="cutin", alone=False, round=rnd)
            self.write(long, scenario="cutin", alone=False, round=rnd)
            if s.ttft is not None and long.ttft is not None:
                short_ttft.append(s.ttft)
                long_ttft.append(long.ttft)
            self.idle()
        rows = [[self.args.long_tokens, f"{self.args.cutin_after:g}", ms(pct(short_alone, 0.5)), ms(pct(short_ttft, 0.5)),
                 ms(max(short_ttft, default=None)), sec(pct(long_ttft, 0.5))]]
        self.note(f"cutin: short ttft {ms(pct(short_ttft, 0.5))} ms (alone {ms(pct(short_alone, 0.5))} ms)")
        self.table("cutin：长提示词预填充到一半来一条短请求",
                   ["长提示词（token）", "短请求晚到几秒", "短请求单独来的首字 p50（毫秒）", "这时短请求的首字 p50", "最长",
                    "长提示词的首字 p50（秒）"], rows, f"{self.args.rounds} 轮。")

    def prefill(self) -> None:
        rows = []
        for length in self.args.prefill_lengths:
            one, first, last, prompt = [], [], [], None
            for rnd in range(self.args.rounds):
                s = Stream(self.engine, self.uncached(length), "prefill")
                s.run()
                self.write(s, scenario="prefill", length=length, together=1, round=rnd)
                prompt = (s.usage or {}).get("prompt_tokens") or prompt
                if s.ttft is not None:
                    one.append(s.ttft)
                self.idle()
            for rnd in range(self.args.rounds):
                gate = threading.Event()
                pair = [Stream(self.engine, self.uncached(length), "prefill", gate) for _ in range(2)]
                for s in pair:
                    s.start()
                time.sleep(0.05)
                gate.set()
                for s in pair:
                    s.join()
                    self.write(s, scenario="prefill", length=length, together=2, round=rnd)
                got = sorted(s.ttft for s in pair if s.ttft is not None)
                if len(got) == 2:
                    first.append(got[0])
                    last.append(got[1])
                self.idle()
            a, b = pct(one, 0.5), pct(last, 0.5)
            rows.append([length, prompt, ms(a), f"{prompt / a:.0f}" if a and prompt else "—", ms(pct(first, 0.5)), ms(b),
                         f"{2 * prompt / b:.0f}" if b and prompt else "—", f"{b / a:.2f}" if a and b else "—"])
            self.note(f"prefill {length}: one {ms(a)} ms, two {ms(b)} ms")
        self.table("prefill：接不上缓存的提示词，一条单独来、两条同时来",
                   ["要的长度", "实际（token）", "一条：首字 p50（毫秒）", "一条：token/秒", "两条：先出的首字 p50", "两条：后出的首字 p50",
                    "两条：合计 token/秒", "后出的 ÷ 单独的"], rows,
                   f"{self.args.rounds} 轮取中位数。首字里除了预填充还有带输出层的那一步和 HTTP 往返。")

    def mixed(self) -> None:
        a = self.args
        gaps, short_ttft, long_ttft, spans, tokens, n_short, n_long = [], [], [], [], 0, 0, 0
        for rnd in range(a.rounds):
            stop, lock, done = threading.Event(), threading.Lock(), []

            def client(i: int) -> None:
                is_long, j = i < a.mixed_long, 0
                while not (is_long and j >= a.mixed_long_requests) and not (not is_long and stop.is_set()):
                    key = f"mixed-{rnd}-{i}-{j}"
                    rng = random.Random(f"{a.seed}-{key}")
                    body = (self.uncached(a.long_tokens, a.mixed_long_max_tokens, rng=rng, key=key) if is_long
                            else self.short(rng=rng, key=key))
                    s = Stream(self.engine, body, "long" if is_long else "short")
                    s.run()
                    with lock:
                        done.append((key, s))
                    j += 1

            t0 = time.perf_counter()
            threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(a.mixed_clients)]
            for t in threads:
                t.start()
            for t in threads[:a.mixed_long]:
                t.join()
            stop.set()
            for t in threads:
                t.join()
            spans.append(time.perf_counter() - t0)
            for key, s in sorted(done, key=lambda d: d[0]):
                self.write(s, scenario="mixed", key=key, round=rnd)
                if s.ttft is None:
                    continue
                (long_ttft if s.kind == "long" else short_ttft).append(s.ttft)
                n_long += s.kind == "long"
                n_short += s.kind == "short"
                gaps += s.gaps()
                tokens += (s.usage or {}).get("completion_tokens") or 0
            self.idle()
        over = lambda t: sum(1 for g in gaps if g > t)
        self.note(f"mixed: gap p99 {ms(pct(gaps, 0.99))} ms, max {ms(max(gaps, default=None))} ms, "
                  f"long ttft {sec(pct(long_ttft, 0.5))} s, short ttft {ms(pct(short_ttft, 0.5))} ms")
        self.table("mixed：几条连接同时一条接一条地发，有长提示词也有短请求",
                   ["连接", "其中发长提示词的", "请求数（长/短）", "长提示词首字 p50（秒）", "最长", "短请求首字 p50（毫秒）", "p95", "最长",
                    "出字间隔 p50（毫秒）", "p99", "p99.9", "最长", "超过 300 毫秒的", "超过 500 毫秒的", "合计 token/秒"],
                   [[a.mixed_clients, a.mixed_long, f"{n_long}/{n_short}", sec(pct(long_ttft, 0.5)), sec(max(long_ttft, default=None)),
                     ms(pct(short_ttft, 0.5)), ms(pct(short_ttft, 0.95)), ms(max(short_ttft, default=None)),
                     ms(pct(gaps, 0.5)), ms(pct(gaps, 0.99)), ms(pct(gaps, 0.999)), ms(max(gaps, default=None)),
                     f"{over(0.3)}/{len(gaps)}", f"{over(0.5)}/{len(gaps)}", f"{tokens / max(1e-9, sum(spans)):.0f}"]],
                   f"{a.rounds} 轮合在一起算。长提示词约 {a.long_tokens} 个 token、接不上缓存、最多出 {a.mixed_long_max_tokens} 个；"
                   f"短请求同 closed。出字间隔是各条出首字以后相邻两块之间的。")

    def open(self) -> None:
        a = self.args
        rng = random.Random(f"{a.seed}-open")
        arrivals, t = [], 0.0
        while a.open_short_rate > 0:
            t += rng.expovariate(a.open_short_rate)
            if t >= a.open_seconds:
                break
            arrivals.append((t, "short"))
        arrivals += [(i * a.open_seconds / max(1, a.mixed_long), "long") for i in range(a.mixed_long)]
        arrivals.sort()
        gaps, decoder_gaps, short_ttft, long_ttft, tokens, spans, early = [], [], [], [], 0, [], 0
        for rnd in range(a.rounds):
            streams = []
            for k, (at, kind) in enumerate(arrivals):
                key = f"open-{rnd}-{k}"
                r = random.Random(f"{a.seed}-{key}")
                body = (self.uncached(a.long_tokens, a.mixed_long_max_tokens, rng=r, key=key) if kind == "long"
                        else self.short(rng=r, key=key))
                streams.append((key, at, Stream(self.engine, body, kind)))
            ds = self.start_decoders(a.open_decoders)
            t0 = time.perf_counter()
            for key, at, s in streams:
                delay = t0 + at - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                s.start()
            for _, _, s in streams:
                s.join()
            end = time.perf_counter()
            spans.append(end - t0)
            inside, _, e = self.stop_decoders(ds, "open", (t0, end), round=rnd)
            decoder_gaps += inside
            early += e
            # 一直出字的那几条在这段时间里出的（一块约一个 token）
            tokens += sum(sum(1 for x in d.times if t0 <= x <= end) for d in ds)
            for key, at, s in streams:
                self.write(s, scenario="open", key=key, at=round(at, 3), round=rnd)
                if s.ttft is None:
                    continue
                (long_ttft if s.kind == "long" else short_ttft).append(s.ttft)
                gaps += s.gaps()
                tokens += (s.usage or {}).get("completion_tokens") or 0
        everything = gaps + decoder_gaps
        n_long, n_short = sum(1 for x in arrivals if x[1] == "long"), sum(1 for x in arrivals if x[1] == "short")
        over = lambda t: sum(1 for g in everything if g > t)
        self.note(f"open: gap p99 {ms(pct(everything, 0.99))} ms, max {ms(max(everything, default=None))} ms, "
                  f"long ttft {sec(pct(long_ttft, 0.5))} s, short ttft {ms(pct(short_ttft, 0.5))} ms")
        self.table("open：照固定的时间表发，有一直出字的、短请求和长提示词",
                   ["一直出字的", "请求数（长/短）", "长提示词首字 p50（秒）", "最长", "短请求首字 p50（毫秒）", "p95", "最长",
                    "出字间隔 p50（毫秒）", "p99", "p99.9", "最长", "一直出字的那几条最长", "超过 300 毫秒的", "超过 500 毫秒的",
                    "整段用时（秒）", "合计 token/秒", "提前结束的"],
                   [[a.open_decoders, f"{n_long}/{n_short}", sec(pct(long_ttft, 0.5)), sec(max(long_ttft, default=None)),
                     ms(pct(short_ttft, 0.5)), ms(pct(short_ttft, 0.95)), ms(max(short_ttft, default=None)),
                     ms(pct(everything, 0.5)), ms(pct(everything, 0.99)), ms(pct(everything, 0.999)), ms(max(everything, default=None)),
                     ms(max(decoder_gaps, default=None)), f"{over(0.3)}/{len(everything)}", f"{over(0.5)}/{len(everything)}",
                     sec(pct(spans, 0.5)), f"{tokens / max(1e-9, sum(spans)):.0f}", early]],
                   f"{a.rounds} 轮合在一起算。{a.open_seconds:g} 秒里短请求每秒约 {a.open_short_rate:g} 条（同 closed）、"
                   f"长提示词约 {a.long_tokens} 个 token、接不上缓存、最多出 {a.mixed_long_max_tokens} 个，均匀地到；"
                   f"整段用时是第一条发出到最后一条答完。「提前结束的」不是 0 时一直出字的那几条没撑到最后。")

    def run(self) -> None:
        a = self.args
        self.head = [f"# 并发时的首字：{a.label}", "",
                     f"模型 {a.model}；引擎参数 `{a.serve_args or '（默认）'}`；{time.strftime('%Y-%m-%d %H:%M')} 开始。"
                     + (f" {a.note}" if a.note else ""), ""]
        self.calibrate()
        # 热身：系统提示进缓存，核和显存驻留都就位
        for _ in range(2):
            s = Stream(self.engine, self.short(), "short")
            s.run()
            self.write(s, scenario="warmup")
        for name in a.scenarios:
            getattr(self, name)()


SCENARIOS = ("burst", "closed", "join", "stall", "cutin", "prefill", "mixed", "open")


def numbers(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--engine", required=True, help="luoke-engine 的可执行文件")
    p.add_argument("--models", required=True, help="模型的上一级目录")
    p.add_argument("--model", required=True, help="模型的目录名")
    p.add_argument("--out", required=True, help="结果放哪（会建）")
    p.add_argument("--label", default="run")
    p.add_argument("--note", default="", help="写进结果里的一句话（当时机器上的负载）")
    p.add_argument("--serve-args", default="", help="多带给 serve 的参数，照 shell 的写法")
    p.add_argument("--scenarios", default=",".join(SCENARIOS[:6]), type=lambda v: [x for x in v.split(",") if x])
    p.add_argument("--concurrency", default="1,4,8,16", type=numbers)
    p.add_argument("--bursts", default=6, type=int, help="burst 每档发几次")
    p.add_argument("--stall-decoders", default="1,4", type=numbers)
    p.add_argument("--long-tokens", default=8192, type=int)
    p.add_argument("--cutin-after", default=1.0, type=float, help="cutin：长提示词开始预填充以后几秒来短请求")
    p.add_argument("--prefill-lengths", default="128,256,512,1024,2048,4096", type=numbers)
    p.add_argument("--rounds", default=3, type=int)
    p.add_argument("--closed-requests", default=24, type=int, help="closed 每轮发几条（不少于并发的 3 倍）")
    p.add_argument("--system-tokens", default=600, type=int)
    p.add_argument("--user-tokens", default=250, type=int)
    p.add_argument("--short-max-tokens", default=64, type=int)
    p.add_argument("--decoder-max-tokens", default=6000, type=int)
    p.add_argument("--decoder-prompt", default="Count from 1 to 5000, one number per line, no other text. Do not stop early.",
                   help="一直出字的那几条问什么：模型照着数数会早早停下时换一个它写得长的（「提前结束的」那一列不是 0 就是停早了）")
    p.add_argument("--mixed-clients", default=16, type=int, help="mixed：几条连接同时发")
    p.add_argument("--mixed-long", default=4, type=int, help="mixed：其中几条发长提示词")
    p.add_argument("--mixed-long-requests", default=2, type=int, help="mixed：发长提示词的连接每条发几条")
    p.add_argument("--mixed-long-max-tokens", default=16, type=int)
    p.add_argument("--open-decoders", default=8, type=int, help="open：一直出字的几条")
    p.add_argument("--open-seconds", default=48.0, type=float, help="open：时间表多长")
    p.add_argument("--open-short-rate", default=1.0, type=float, help="open：短请求每秒几条（随机到）")
    p.add_argument("--seed", default=20261202, type=int)
    args = p.parse_args()
    unknown = [s for s in args.scenarios if s not in SCENARIOS]
    if unknown:
        p.error(f"不认识的 scenario：{unknown}")
    # 引擎在根目录下起（cwd="/"）：相对路径先变成绝对的
    args.engine, args.models, args.out = (os.path.abspath(x) for x in (args.engine, args.models, args.out))
    os.makedirs(args.out, exist_ok=True)

    version = subprocess.run([args.engine, "--version"], capture_output=True, text=True).stdout.strip()
    with open(args.engine, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    meta = {"label": args.label, "note": args.note, "model": args.model, "serve_args": args.serve_args, "engine_version": version,
            "engine_sha256": digest, "machine": platform.machine(), "macos": platform.mac_ver()[0],
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "load_start": os.getloadavg(),
            "args": {k: v for k, v in vars(args).items() if k not in ("engine", "models", "out")}}
    engine = Engine(args)
    meta["serve_command"] = [a for a in engine.cmd[1:] if a not in (engine.base, args.models)]
    try:
        engine.start()
        Bench(args, engine).run()
    finally:
        engine.stop()
        meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), load_end=os.getloadavg())
        with open(os.path.join(args.out, "meta.json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
