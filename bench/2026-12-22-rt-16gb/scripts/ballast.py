#!/usr/bin/env python3
"""占住一块匿名内存并一直碰它，当作同时开着的别的模型进程（打分、嵌入、转写）。只用标准库。

  ballast.py <GB> <写好以后建的文件>

内容是随机字节（压不动），每 3 秒把每一页（16 KiB）写一个字节。SIGTERM 就退出。
和真的模型进程不一样的地方：这些页系统可以换出去，真的模型的权重在显存里是钉住的。
"""
import os
import signal
import sys
import time

CHUNK = 256 << 20
PAGE = 16384


def main():
    total = int(float(sys.argv[1]) * 1e9)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    chunks = []
    while total > 0:
        n = min(CHUNK, total)
        chunks.append(bytearray(os.urandom(n)))
        total -= n
    print("filled", sum(len(c) for c in chunks), "pid", os.getpid(), flush=True)
    open(sys.argv[2], "w").write(str(os.getpid()))
    k = 0
    while True:
        k = (k + 1) % 251
        t = time.time()
        for c in chunks:
            pages = len(c[::PAGE])
            c[::PAGE] = bytes([k]) * pages
        print("touched in %.2f s" % (time.time() - t), flush=True)
        time.sleep(3)


if __name__ == "__main__":
    main()
