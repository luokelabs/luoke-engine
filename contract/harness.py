"""契约测试的公共部分：起一个引擎、发请求。只用标准库，只经 HTTP。

要三个环境变量，缺了整套跳过：
    LUOKE_ENGINE_BIN     引擎的命令（可以带参数，如 "/path/python /path/server.py"）
    LUOKE_ENGINE_MODELS  模型目录
    LUOKE_ENGINE_MODEL   用哪个模型（目录名）
可选：
    LUOKE_ENGINE_GUARD_GB  内存上限，默认 0（不设）
    LUOKE_ENGINE_SERVE_ARGS  每个引擎的 serve 都多带的参数（照 shell 的写法分开），如 "--json-compact"
    LUOKE_ENGINE_FAST      设成 1 只跑快的：标了 @harness.slow 的（一条要十秒以上的那些）不跑

引擎只在 127.0.0.1 的随机端口上起，用完按自己起的 PID 结束。
"""
from __future__ import annotations

import http.client
import json
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.parse
import base64
import struct
import zlib

BIN = os.environ.get("LUOKE_ENGINE_BIN")
MODELS = os.environ.get("LUOKE_ENGINE_MODELS")
MODEL = os.environ.get("LUOKE_ENGINE_MODEL")
GUARD = os.environ.get("LUOKE_ENGINE_GUARD_GB", "0")
SERVE_ARGS = shlex.split(os.environ.get("LUOKE_ENGINE_SERVE_ARGS", ""))


# 契约 §3 的短名：目录名 -> 短名
SHORT = {"Qwen4-35B-A3B-oQ3e-mtp": "qwen4-3bit", "Qwen4-35B-A3B-oQ4e-mtp": "qwen4-4bit"}


def kept_experts_bytes() -> int:
    """专家映射着用时（SERVE_ARGS 里有 --qwen4-experts-dir），引擎在内存预算里记的「留用的专家」：--qwen4-experts-gb 那么多（默认 4）。
    /v1/status 的 weight_bytes 不含它，设内存上限的测试要自己加上。专家全读进内存时是 0。"""
    if "--qwen4-experts-dir" not in SERVE_ARGS:
        return 0
    gb = 4.0
    if "--qwen4-experts-gb" in SERVE_ARGS:
        gb = float(SERVE_ARGS[SERVE_ARGS.index("--qwen4-experts-gb") + 1])
    return int(gb * 2 ** 30)
READY = bool(BIN and MODELS and MODEL)
# 只跑快的那些（LUOKE_ENGINE_FAST=1）：标了 @slow 的不跑。PR 上这样跑，发版时全跑（contract/run.py）
FAST = os.environ.get("LUOKE_ENGINE_FAST", "") not in ("", "0")
slow = unittest.skipIf(FAST, "慢的留到发版时跑（LUOKE_ENGINE_FAST）")
SKIP = "要设 LUOKE_ENGINE_BIN、LUOKE_ENGINE_MODELS、LUOKE_ENGINE_MODEL"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Engine:
    def __init__(self, host: str = "127.0.0.1", extra: list | None = None, base: str | None = None, keep_base: bool = False):
        """base：用已有的 base-path（上一个引擎留下的），不另建；keep_base：停的时候不删它，留给下一个引擎。"""
        self.base = base or tempfile.mkdtemp(prefix="luoke-engine-contract-")
        self.keep_base = keep_base
        self.key = secrets.token_hex(16)
        self.port = free_port()
        fd = os.open(os.path.join(self.base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": self.key}}, f)
        self.cmd = shlex.split(BIN) + ["serve", "--base-path", self.base, "--model-dir", MODELS, "--host", host,
                                       "--port", str(self.port), "--memory-guard-gb", GUARD] + SERVE_ARGS + (extra or [])
        self.log = open(os.path.join(self.base, "engine.log"), "a")
        env = {k: v for k, v in os.environ.items() if not k.startswith("HF_")}
        env["HF_HUB_OFFLINE"] = "1"
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, cwd="/")

    def wait_ready(self, timeout: float = 120) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"引擎没起来（退出码 {self.proc.returncode}）：\n{self.tail()}")
            try:
                if self.get("/v1/models")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(0.3)
        raise RuntimeError("引擎启动超时")

    def tail(self, n: int = 30) -> str:
        self.log.flush()
        with open(self.log.name) as f:
            return "".join(f.readlines()[-n:])

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
        if not self.keep_base:
            shutil.rmtree(self.base, ignore_errors=True)

    # ---- 请求 ----
    def conn(self, timeout: float = 300) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def headers(self, key="default") -> dict:
        h = {"Content-Type": "application/json"}
        k = self.key if key == "default" else key
        if k is not None:
            h["Authorization"] = "Bearer " + k
        return h

    def request(self, method: str, path: str, body=None, key="default", headers: dict | None = None, timeout: float = 300):
        """返回 (状态码, 解出来的 JSON 或原文, 答复头)。body 是 bytes 时原样发。"""
        c = self.conn(timeout)
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode("utf-8")
        h = self.headers(key)
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read().decode("utf-8", "replace")
        c.close()
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = raw
        return r.status, obj, dict(r.getheaders())

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def post(self, path: str, body=None, **kw):
        return self.request("POST", path, body=body if body is not None else {}, **kw)

    def load(self, model: str = None):
        return self.post(f"/v1/models/{urllib.parse.quote(model or MODEL, safe='')}/load", timeout=600)

    def unload(self, model: str = None, timeout: float = 120):
        return self.post(f"/v1/models/{urllib.parse.quote(model or MODEL, safe='')}/unload", timeout=timeout)

    def chat(self, **over):
        """一次答完。返回 (状态码, 答复)。"""
        st, obj, _ = self.post("/v1/chat/completions", payload(**over))
        return st, obj

    def stream(self, **over) -> dict:
        """流式。返回 {"status", "chunks": [解出来的每块], "done": 见没见到 [DONE], "content", "reasoning", "finish", "usage", "error"}。"""
        c = self.conn()
        c.request("POST", "/v1/chat/completions", body=json.dumps(payload(stream=True, **over)).encode("utf-8"), headers=self.headers())
        r = c.getresponse()
        out = {"status": r.status, "chunks": [], "done": False, "content": "", "reasoning": "", "finish": None, "usage": None,
               "error": None, "content_type": r.getheader("Content-Type", "")}
        if r.status != 200:
            out["error"] = r.read().decode("utf-8", "replace")
            c.close()
            return out
        while True:
            raw = r.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line.startswith("data: "):
                continue
            if line[6:] == "[DONE]":
                out["done"] = True
                continue
            obj = json.loads(line[6:])
            out["chunks"].append(obj)
            if obj.get("error"):
                out["error"] = obj["error"]
                break
            if obj.get("usage"):
                out["usage"] = obj["usage"]
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                out["content"] += d.get("content") or ""
                out["reasoning"] += d.get("reasoning_content") or ""
                if ch.get("finish_reason"):
                    out["finish"] = ch["finish_reason"]
        c.close()
        return out


def png(seed: int, width: int = 256, height: int = 256) -> bytes:
    """一张合成的 PNG（RGB）：32 像素见方的色块，颜色由 seed 定。"""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            block = (x // 32) * 7 + (y // 32) * 13 + seed * 29
            rows += bytes(((block * 37) % 256, (block * 91 + 60) % 256, (block * 53 + 120) % 256))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))


def image_part(data: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode("ascii")}}


SYSTEM = "你是一个邮件分拣助手。只按要求回答，不要多说。" * 8      # 长一点，前缀缓存才有东西可接


def payload(**over) -> dict:
    p = {"model": MODEL,
         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "用一句话介绍杭州。"}],
         "max_tokens": 48, "temperature": 0, "top_p": 1, "top_k": 0, "chat_template_kwargs": {"enable_thinking": False}}
    p.update(over)
    return p
