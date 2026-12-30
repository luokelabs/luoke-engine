#!/usr/bin/env python3
"""从 Hugging Face 上的 safetensors 分片按字节范围取名字带某些前缀的张量，写成一个小的 safetensors（只用标准库）。"""
import json, sys, urllib.request
base, dst, shards, prefixes = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4:]
def rng(url, a, b):
    for _ in range(5):
        try:
            r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}"})
            d = urllib.request.urlopen(r, timeout=120).read()
            if len(d) == b - a: return d
        except Exception as e: err = e
    raise SystemExit(f"取不到 {url} {a}-{b}: {err}")
picked = []
for s in shards:
    url = f"{base}/{s}"
    n = int.from_bytes(rng(url, 0, 8), "little")
    head = json.loads(rng(url, 8, 8 + n)); head.pop("__metadata__", None)
    for name, meta in head.items():
        if any(name.startswith(p) for p in prefixes): picked.append((name, meta, url, 8 + n))
picked.sort()
out, off = {}, 0
for name, meta, _, _ in picked:
    a, b = meta["data_offsets"]; out[name] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [off, off + b - a]}; off += b - a
hb = json.dumps(out, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
with open(dst, "wb") as o:
    o.write(len(hb).to_bytes(8, "little")); o.write(hb)
    for name, meta, url, b0 in picked:
        a, b = meta["data_offsets"]; o.write(rng(url, b0 + a, b0 + b))
print(len(picked), "tensors", off, "bytes")
