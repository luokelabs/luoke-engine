#!/usr/bin/env python3
"""pack.py send 的另一头：从标准输入读一个文件要传的字节，照原来的长度建文件，没传的留成空洞。只用标准库。

  unpack.py <模型目录> <专家目录> [--min-free-gib 8]

写之前、每写 256 MiB 看一次磁盘可用空间，不到 --min-free-gib 就停下（退出码 3，已经写的那个文件删掉）。
最后打印一行 sha256（收到的字节的），和 pack.py 在标准错误里打的那一行比。
"""
import hashlib
import json
import os
import shutil
import sys


def main():
    model, experts = sys.argv[1:3]
    floor = 8.0
    if "--min-free-gib" in sys.argv:
        floor = float(sys.argv[sys.argv.index("--min-free-gib") + 1])
    src = sys.stdin.buffer
    head = json.loads(src.readline())
    name = head["name"]
    path = os.path.join(experts, name[len("experts/"):]) if name.startswith("experts/") else os.path.join(model, name)
    if "/" in os.path.relpath(path, experts if name.startswith("experts/") else model):
        raise SystemExit("bad name")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    need = sum(n for _, n in head["ranges"])
    free = shutil.disk_usage(os.path.dirname(path)).free
    if free - need < floor * 2**30:
        print(f"refusing {name}: free {free / 2**30:.1f} GiB, needs {need / 2**30:.1f}", file=sys.stderr)
        sys.exit(3)
    h, tmp, since = hashlib.sha256(), path + ".part", 0
    with open(tmp, "wb") as out:
        out.truncate(head["size"])
        for off, n in head["ranges"]:
            out.seek(off)
            while n:
                b = src.read(min(n, 8 << 20))
                if not b:
                    os.remove(tmp)
                    raise SystemExit("stream ended early")
                h.update(b)
                out.write(b)
                n -= len(b)
                since += len(b)
                if since >= 256 << 20:
                    since = 0
                    if shutil.disk_usage(os.path.dirname(path)).free < floor * 2**30:
                        out.close()
                        os.remove(tmp)
                        print("stopping: disk below the floor", file=sys.stderr)
                        sys.exit(3)
    os.rename(tmp, path)
    print(h.hexdigest(), name, need)


if __name__ == "__main__":
    main()
