#!/usr/bin/env python3
"""Start / stop several luoke-engine serve processes (loopback, random key) for one comparison.

  engines.py start <run dir> <engine bin> <models dir> <model id> NAME=PORT:flag,flag ...   -> writes <run dir>/engines.json
  engines.py stop <run dir>

Each engine logs to <run dir>/<NAME>.log. Stops only the PIDs it started."""
import json
import os
import secrets
import signal
import subprocess
import sys
import time
import urllib.request


def call(port, key, method, path, body=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def start(run, binary, models, model, specs):
    os.makedirs(run, exist_ok=True)
    engines = {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        port, _, flags = rest.partition(":")
        base = os.path.join(run, name + "-base")
        os.makedirs(base, exist_ok=True)
        key = secrets.token_hex(16)
        fd = os.open(os.path.join(base, "settings.json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"auth": {"api_key": key}}, f)
        cmd = [binary, "serve", "--base-path", base, "--model-dir", models, "--host", "127.0.0.1", "--port", port,
               "--memory-guard-gb", "0"] + [x for x in flags.split(",") if x]
        log = open(os.path.join(run, name + ".log"), "w")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        engines[name] = {"pid": p.pid, "port": int(port), "key": key, "flags": flags}
        with open(os.path.join(run, "engines.json"), "w") as f:
            json.dump(engines, f)
    for name, e in engines.items():
        for _ in range(240):
            try:
                call(e["port"], e["key"], "GET", "/v1/models", timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        st, _ = call(e["port"], e["key"], "POST", f"/v1/models/{model}/load")
        print(name, "loaded", st, flush=True)


def stop(run):
    with open(os.path.join(run, "engines.json")) as f:
        engines = json.load(f)
    for name, e in engines.items():
        try:
            os.kill(e["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    for name, e in engines.items():
        for _ in range(60):
            try:
                os.kill(e["pid"], 0)
                time.sleep(0.5)
            except ProcessLookupError:
                break
        print(name, "stopped", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "start":
        start(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6:])
    else:
        stop(sys.argv[2])
