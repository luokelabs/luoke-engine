#!/usr/bin/env python3
"""Start one engine, load the model, and send N image requests at the same moment as its first image requests.
Prints the status of each and how many times the engine's log says it read the vision tower. Stdlib only.

  python3 -I together.py --bin <luoke-engine> --models <dir> --model <name> --base <dir> [--requests 4] [--port 18196]
"""
import argparse
import base64
import http.client
import json
import os
import secrets
import signal
import struct
import subprocess
import threading
import time
import zlib


def png(seed, width=448, height=448):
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


def main():
    ap = argparse.ArgumentParser()
    for name in ("bin", "models", "model", "base"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--requests", type=int, default=4)
    ap.add_argument("--port", type=int, default=18196)
    a = ap.parse_args()
    home, tmp = os.path.join(a.base, "home"), os.path.join(a.base, "tmp")
    os.makedirs(home, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    settings = os.path.join(a.base, "settings.json")
    if not os.path.exists(settings):
        fd = os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": secrets.token_hex(24)}}, f)
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + json.load(open(settings))["auth"]["api_key"]}

    def call(method, path, body=None, timeout=600):
        c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=timeout)
        c.request(method, path, body=None if body is None else json.dumps(body).encode(), headers=headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    log_path = os.path.join(a.base, "together.engine.log")
    log = open(log_path, "wb")
    p = subprocess.Popen([a.bin, "serve", "--base-path", a.base, "--model-dir", a.models, "--host", "127.0.0.1",
                          "--port", str(a.port), "--memory-guard-gb", "0", "--prefix-disk-mb", "0"],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         env=dict(os.environ, HOME=home, TMPDIR=tmp + "/"), start_new_session=True)
    try:
        began = time.perf_counter()
        while time.perf_counter() - began < 120:
            try:
                if call("GET", "/v1/models", timeout=5)[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.05)
        status, data = call("POST", f"/v1/models/{a.model}/load", {})
        assert status == 200, data[:200]
        start, got = threading.Barrier(a.requests), [None] * a.requests

        def one(n):
            url = "data:image/png;base64," + base64.b64encode(png(10 + n)).decode("ascii")
            body = {"model": a.model, "temperature": 0, "max_tokens": 16, "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                              {"type": "text", "text": "Name two colours in this picture."}]}]}
            start.wait()
            t = time.perf_counter()
            status, _ = call("POST", "/v1/chat/completions", body)
            got[n] = (status, round(time.perf_counter() - t, 3))

        threads = [threading.Thread(target=one, args=(n,)) for n in range(a.requests)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        p.wait(timeout=30)
        log.close()
    reads = sum(1 for line in open(log_path, errors="replace") if line.startswith("images:") and "vision tower read" in line)
    print("requests", got, "| vision tower read", reads, "time(s)")


main()
