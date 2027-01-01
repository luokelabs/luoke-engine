#!/usr/bin/python3 -I
"""probe.py --gb G --out OUT.jsonl : stands in for the other apps on the machine.

Holds G GB of touched memory (each 16 KB page half random bytes, half zeros, so it compresses about 2:1 like
ordinary app memory). Every 100 ms it reads and writes one byte in 180 pages of a hot fifth of that memory and in
20 pages of the rest, and notes how long that took and how late the 100 ms timer fired. One line a second:
the slowest and mean hot/cold round and the worst lateness. An app whose pages were compressed or swapped out pays
for it here the same way: the touch waits for the page to come back."""
from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import signal
import time

PAGE = 16384
stop = False


def _stop(*_):
    global stop
    stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gb", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    size = max(int(a.gb * (1 << 30)), 256 << 20) // PAGE * PAGE
    pages = size // PAGE
    m = mmap.mmap(-1, size)
    pool = os.urandom(4 << 20)
    r = random.Random(1)
    t0 = time.time()
    for i in range(pages):
        k = r.randrange(0, len(pool) - 8192)
        m[i * PAGE:i * PAGE + 8192] = pool[k:k + 8192]
    hot = max(pages // 5, 1)
    with open(a.out, "a", buffering=1) as f:
        f.write(json.dumps({"t": round(time.time(), 3), "filled_gb": round(size / (1 << 30), 2),
                            "fill_s": round(time.time() - t0, 1)}) + "\n")
        nxt = time.perf_counter()
        sec = int(time.time())
        hs, cs, late = [], [], []
        while not stop:
            now = time.perf_counter()
            late.append(max(0.0, (now - nxt) * 1e3))
            a0 = time.perf_counter()
            for _ in range(180):
                o = r.randrange(0, hot) * PAGE + 9000
                m[o] = (m[o] + 1) & 255
            a1 = time.perf_counter()
            for _ in range(20):
                o = r.randrange(hot, pages) * PAGE + 9000 if pages > hot else 9000
                m[o] = (m[o] + 1) & 255
            a2 = time.perf_counter()
            hs.append((a1 - a0) * 1e3)
            cs.append((a2 - a1) * 1e3)
            if int(time.time()) != sec:
                f.write(json.dumps({"t": round(time.time(), 3), "n": len(hs), "hot_max": round(max(hs), 2),
                                    "hot_mean": round(sum(hs) / len(hs), 3), "cold_max": round(max(cs), 2),
                                    "cold_mean": round(sum(cs) / len(cs), 3), "late_max": round(max(late), 2)}) + "\n")
                sec = int(time.time())
                hs, cs, late = [], [], []
            nxt += 0.1
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()


main()
