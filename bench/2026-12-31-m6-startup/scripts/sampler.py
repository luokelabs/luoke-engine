#!/usr/bin/python3 -I
"""sampler.py OUT.jsonl MATCH : one line a second with the machine's memory state and the processes whose
command line contains MATCH (their footprint, CPU seconds, disk bytes). Stops on SIGTERM."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as bench  # noqa: E402

KEEP = ["Pages free", "Pages active", "Pages inactive", "Pages speculative", "Pages wired down", "Pages purgeable",
        "Pages occupied by compressor", "Pages stored in compressor", "Pageins", "Pageouts", "Swapins", "Swapouts",
        "Compressions", "Decompressions", "File-backed pages", "Anonymous pages"]
stop = False


def _stop(*_):
    global stop
    stop = True


def procs(match: str) -> dict:
    p = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True)
    out = {}
    me = os.getpid()
    for line in p.stdout.splitlines():
        a = line.split(None, 2)
        if len(a) == 3 and a[0].isdigit() and match in a[2] and int(a[0]) != me and "sampler.py" not in a[2]:
            u = bench.rusage(int(a[0]))
            if u:
                u["cmd"] = a[2][:160]
                out[a[0]] = u
    return out


def main():
    out, match = sys.argv[1], sys.argv[2]
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    nxt = time.time()
    with open(out, "a", buffering=1) as f:
        while not stop:
            vs = bench.vm_stat()
            row = {"t": round(time.time(), 3), "pressure": bench.sysctl("kern.memorystatus_vm_pressure_level"),
                   "swap_mb": bench.swap_used_mb(), "load": round(os.getloadavg()[0], 2), "gpu": bench.gpu_util(),
                   "vm": {k: vs.get(k) for k in KEEP}, "procs": procs(match)}
            f.write(json.dumps(row) + "\n")
            nxt += 1.0
            d = nxt - time.time()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.time()


main()
