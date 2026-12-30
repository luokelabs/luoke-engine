"""占住内存、把系统的文件缓存挤掉：分配 N GB，每页写一遍，然后每 5 秒再碰一遍，直到被停掉。"""
import sys, time, mmap
gb = float(sys.argv[1]); n = int(gb * (1 << 30)); m = mmap.mmap(-1, n)
step = 16384
def touch(v):
    for i in range(0, n, step): m[i] = v
touch(1); print("held", gb, flush=True)
v = 2
while True:
    time.sleep(5); touch(v); v = (v + 1) % 250 + 1
