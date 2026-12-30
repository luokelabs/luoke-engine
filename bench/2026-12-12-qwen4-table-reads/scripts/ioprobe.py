"""Random row reads from the on-disk n-gram table: serial vs N threads, cold rows (fresh random ids each run).

python3 -I ioprobe.py <model dir> [reads_per_config]
Each "row" is three preads (weight, scales, biases of one shard row), like DiskRows.
"""
import json
import os
import random
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

model = sys.argv[1]
per = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
headers = {}


def entry(name):
    f = idx[name]
    if f not in headers:
        with open(os.path.join(model, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            headers[f] = (json.loads(fh.read(n)), 8 + n)
    h, base = headers[f]
    e = h[name]
    return f, base + e["data_offsets"][0], e["shape"], e["dtype"]


size = {"U32": 4, "BF16": 2, "F16": 2, "F32": 4, "U8": 1}
prefix = [k for k in idx if k.endswith("ngram_embedding.shards.0.weight")][0][: -len("0.weight")]
shards = []
fds = {}
for s in range(128):
    parts = []
    for kind in ("weight", "scales", "biases"):
        f, off, shape, dt = entry(f"{prefix}{s}.{kind}")
        if f not in fds:
            fds[f] = os.open(os.path.join(model, f), os.O_RDONLY)
        parts.append((fds[f], off, shape[1] * size[dt]))
    shards.append((shape[0], parts))
print("rows per shard", shards[0][0], "row bytes", [p[2] for p in shards[0][1]], flush=True)

rng = random.Random(int(time.time()))


def jobs(n_rows):
    out = []
    for _ in range(n_rows):
        rows, parts = shards[rng.randrange(128)]
        r = rng.randrange(rows)
        for fd, off, rb in parts:
            out.append((fd, off + r * rb, rb))
    return out


def one(j):
    fd, off, rb = j
    return len(os.pread(fd, rb, off))


pools = {}


def run(threads, js):
    if threads > 1 and threads not in pools:
        pools[threads] = ThreadPoolExecutor(threads)
        list(pools[threads].map(lambda x: x, range(threads * 4)))
    t = time.perf_counter()
    if threads == 1:
        for j in js:
            one(j)
    else:
        list(pools[threads].map(one, js, chunksize=max(1, len(js) // (threads * 8))))
    return time.perf_counter() - t


for rep in range(2):
    for threads in (1, 4, 12, 32, 64):
        js = jobs(per // 3)
        dt = run(threads, js)
        warm = run(threads, js)
        print(f"rep {rep} threads {threads:3d}: {len(js)} reads cold {dt*1000:8.1f} ms ({dt/len(js)*1e6:6.1f} us/read, "
              f"{len(js)/dt/1000:6.1f} k/s); same again warm {warm*1000:7.1f} ms", flush=True)
# decode-sized: 16 rows (48 reads) at a time, serial vs 48 threads
for threads in (1, 16, 48):
    tot = 0
    for _ in range(40):
        tot += run(threads, jobs(16))
    print(f"decode-size 48 reads, threads {threads}: {tot/40*1000:.2f} ms per token (cold)", flush=True)
