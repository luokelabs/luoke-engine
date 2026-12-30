#!/usr/bin/env python3
"""把模型目录里「专家映射着用时加载要读的字节」和专家文件打成一条流，给磁盘小的机器用。只用标准库，不用 GPU。

专家文件（`<experts>/layer-<n>.rows`，引擎第一次加载时写的）在的时候，加载器不读分片里专家的那些数组
（每层 `switch_mlp` 三摞的 weight、scales、biases）。这里把分片里那些数组以外的字节、别的小文件、专家文件
按文件一条一条写到标准输出；另一头的 unpack.py 照原来的长度建文件，没传的那些字节留成空洞（不占磁盘）。

  pack.py plan   <模型目录> <专家目录>            打印每个文件要传多少（JSON，一行一个文件）
  pack.py verify <模型目录> <专家目录>            核专家文件每一行和分片里的字节相同
  pack.py send   <模型目录> <专家目录> <文件名>   把这一个文件要传的字节写到标准输出，标准错误里一行 sha256

文件名：模型目录里的照原名，专家文件写成 `experts/layer-<n>.rows`。
"""
import hashlib
import json
import os
import struct
import sys

MAGIC = b"mlx-rt rows 1\n\0\0"
ST = {"U8": 1, "I8": 1, "BOOL": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8,
      "I64": 8, "F64": 8}


def shard_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        head = json.loads(f.read(n))
    out = {}
    for name, e in head.items():
        if name == "__metadata__":
            continue
        b, end = e["data_offsets"]
        out[name] = (8 + n + b, 8 + n + end, e["dtype"], e["shape"])
    return out


def rows_header(path):
    with open(path, "rb") as f:
        if f.read(16) != MAGIC:
            raise SystemExit(f"{path}: not a rows file")
        (n,) = struct.unpack("<Q", f.read(8))
        head = json.loads(f.read(n))
    page = head["page"]
    first = -(-(24 + n) // page) * page
    return head, first


def layout(model, experts):
    """{分片名: [(起, 止)]} 专家数组在各分片里占的字节；[(层文件, 头, 第一行的位置, [(数组名, 分片, 起, 一行的字节)])]"""
    arrays = {}
    for name in sorted(os.listdir(model)):
        if name.endswith(".safetensors"):
            for k, v in shard_header(os.path.join(model, name)).items():
                arrays[k] = (name,) + v
    holes, layers = {}, []
    for name in sorted(os.listdir(experts)):
        if not name.endswith(".rows"):
            continue
        head, first = rows_header(os.path.join(experts, name))
        pieces = []
        for p in head["pieces"]:
            shard, b, e, dtype, shape = arrays[p["name"]]
            row = ST[p["dtype"]]
            for d in p["shape"]:
                row *= d
            if shape[0] != head["rows"] or list(shape[1:]) != list(p["shape"]) or dtype != p["dtype"] \
                    or e - b != row * head["rows"]:
                raise SystemExit(f"{name}: {p['name']} does not match the checkpoint")
            holes.setdefault(shard, []).append((b, e))
            pieces.append((p["name"], shard, b, row))
        layers.append((name, head, first, pieces))
    return holes, layers


def kept(size, holes, block=16384):
    """文件里要传的那些段：专家数组的字节往里收到整块的边界，别的都传。"""
    out, at = [], 0
    for b, e in sorted(holes):
        b2, e2 = -(-b // block) * block, e // block * block
        if e2 <= b2:
            continue
        if b2 > at:
            out.append((at, b2 - at))
        at = e2
    if size > at:
        out.append((at, size - at))
    return out


def files(model, experts):
    holes, _ = layout(model, experts)
    out = []
    for name in sorted(os.listdir(model)):
        path = os.path.join(model, name)
        if not os.path.isfile(path) or name.startswith("."):
            continue
        size = os.path.getsize(path)
        out.append({"name": name, "path": path, "size": size, "ranges": kept(size, holes.get(name, []))})
    for name in sorted(os.listdir(experts)):
        if name.endswith(".rows"):
            path = os.path.join(experts, name)
            size = os.path.getsize(path)
            out.append({"name": "experts/" + name, "path": path, "size": size, "ranges": [(0, size)]})
    return out


def verify(model, experts):
    _, layers = layout(model, experts)
    bad = 0
    for name, head, first, pieces in layers:
        page = head["page"]
        fds = {shard: open(os.path.join(model, shard), "rb") for _, shard, _, _ in pieces}
        with open(os.path.join(experts, name), "rb") as rows:
            rows.seek(first)
            for r in range(head["rows"]):
                for _, shard, start, row in pieces:
                    padded = -(-row // page) * page
                    got = rows.read(padded)
                    fds[shard].seek(start + r * row)
                    want = fds[shard].read(row)
                    if got[:row] != want or any(got[row:]):
                        bad += 1
            if rows.read(1):
                bad += 1
        for f in fds.values():
            f.close()
        print(name, "rows", head["rows"], "bad", bad, flush=True)
    print("verify:", "ok" if not bad else f"{bad} mismatches")
    return bad


def send(model, experts, which):
    for f in files(model, experts):
        if f["name"] != which:
            continue
        h, out = hashlib.sha256(), sys.stdout.buffer
        out.write((json.dumps({"name": f["name"], "size": f["size"], "ranges": f["ranges"]}) + "\n").encode())
        with open(f["path"], "rb") as src:
            for off, n in f["ranges"]:
                src.seek(off)
                while n:
                    b = src.read(min(n, 8 << 20))
                    if not b:
                        raise SystemExit("short read")
                    h.update(b)
                    out.write(b)
                    n -= len(b)
        out.flush()
        print(h.hexdigest(), file=sys.stderr)
        return
    raise SystemExit(f"no file {which}")


if __name__ == "__main__":
    cmd, model, experts = sys.argv[1:4]
    if cmd == "plan":
        total = 0
        for f in files(model, experts):
            n = sum(x[1] for x in f["ranges"])
            total += n
            print(json.dumps({"name": f["name"], "size": f["size"], "send": n, "ranges": len(f["ranges"])}))
        print(json.dumps({"total_send": total, "gib": round(total / 2**30, 2)}))
    elif cmd == "verify":
        sys.exit(1 if verify(model, experts) else 0)
    elif cmd == "send":
        send(model, experts, sys.argv[4])
