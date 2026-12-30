#!/usr/bin/env python3
"""占住一块匿名内存、隔几秒重写一遍：顶替和引擎同时在的别的进程（打分、嵌入、转写三个工作进程）。

    python3 -I hog.py --gb 10.6 [--every 5] [--ready <文件>]

内容是随机字节（系统压不动，和模型权重一样），每一遍换一个偏移重写，所以这些页一直是「刚用过的」。
占好以后往 --ready 写一行（PID、占了多少）。收到 SIGTERM 就退出。只用标准库。
"""
import argparse
import os
import signal
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--gb", type=float, required=True, help="占多少，十进制 GB")
ap.add_argument("--every", type=float, default=5.0, help="隔几秒重写一遍")
ap.add_argument("--ready", default="")
a = ap.parse_args()

BLOCK = 64 << 20
total = -(-int(a.gb * 1e9) // BLOCK) * BLOCK      # 向上取到 64 MiB 的整数倍
pattern = os.urandom(BLOCK + 4096)
buf = bytearray(total)
view = memoryview(buf)
stop = [False]
signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))


def rewrite(shift):
    src = memoryview(pattern)[shift:shift + BLOCK]
    for off in range(0, total, BLOCK):
        view[off:off + BLOCK] = src
        if stop[0]:
            return


rewrite(0)
if a.ready:
    with open(a.ready, "w") as f:
        f.write(f"{os.getpid()} {total}\n")
print(f"hog: pid {os.getpid()} holds {total / 1e9:.2f} GB", flush=True)
n = 0
while not stop[0]:
    time.sleep(a.every)
    n += 1
    t = time.time()
    rewrite(n % 4096)
    if n % 12 == 0:
        print(f"hog: pass {n} took {time.time() - t:.2f} s", flush=True)
print("hog: leaving", flush=True)
sys.exit(0)
