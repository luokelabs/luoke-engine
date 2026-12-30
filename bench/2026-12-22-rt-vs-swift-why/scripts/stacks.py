#!/usr/bin/env python3
"""读 macOS `sample` 写出来的调用栈（probe.py --sample 取的），给一个线程算：取到几次、其中几次在等（栈顶是等待的系统调用）、
其余的落在哪些函数里（自己的次数和含下面的次数）。只用标准库。

  stacks.py <sample.txt> <线程名里的一段，比如 scheduler 或模型名> [含下面的次数要看的函数名片段 ...]

取样每毫秒一次，取样本身会拖慢被取的进程；这里只看比例，不看绝对时间。
"""
import re
import sys

WAITS = ("__psynch_cvwait", "__ulock_wait", "semaphore_wait_trap", "semaphore_timedwait_trap", "__semwait_signal", "mach_msg2_trap",
         "kevent", "__workq_kernreturn", "__accept", "__select", "read  (in libsystem_kernel", "__psynch_mutexwait", "recvfrom", "poll")
# 这些函数下面的都算在等：等 GPU 的事件时栈顶是 iokit_user_client_trap，和往 GPU 提交命令时的栈顶同名，只看栈顶分不开
WAITS_UNDER = ("mlx::core::Event::wait", "waitUntilSignaledValue", "waitUntilCompleted", "waitUntilScheduled")
LINE = re.compile(r"^([ +!:|]*?)(\d+) (.*)$")


def blocks(path):
    """各线程的那一段：(线程那一行, [(缩进, 次数, 名字)])"""
    out, cur = [], None
    for raw in open(path, errors="replace"):
        line = raw.rstrip("\n")
        if line.startswith("Total number in stack") or line.startswith("Sort by top of stack"):
            break
        m = LINE.match(line)
        if not m:
            continue
        depth, count, name = len(m.group(1)), int(m.group(2)), m.group(3)
        if name.startswith("Thread_"):
            cur = (name, [])
            out.append(cur)
        elif cur is not None:
            cur[1].append((depth, count, name))
    return out


def clean(name):
    name = re.sub(r"\s+\+ \d+.*$", "", name)
    return re.sub(r"\s+\(in [^)]*\)$", "", name)[:110]


def kind(name):
    """栈顶那个函数算哪一类。"""
    if "mlx::core" in name or "mlx_" in name:
        return "MLX"
    if any(s in name for s in ("AGX", "MTL", "IOGPU", "IOKit", "Metal", "iokit_", "IOConnect", "IOAccel")):
        return "Metal and GPU driver"
    if any(s in name for s in ("libsystem_malloc", "operator new", "operator delete", "malloc", "_free")):
        return "malloc/free"
    if any(s in name for s in ("libswiftCore", "libobjc", "swift_", "objc_", "libswift")):
        return "Swift/ObjC runtime"
    if "(in luoke-engine)" in name or "luoke-engine" in name or ".swift:" in name or ".rs:" in name:
        return "engine code"
    if any(s in name for s in ("libsystem_kernel", "libsystem_pthread", "libsystem_platform", "libdispatch", "libc++", "libsystem_c")):
        return "libc, kernel calls"
    return "other"


def main():
    path, thread = sys.argv[1], sys.argv[2]
    wanted = sys.argv[3:]
    for head, rows in blocks(path):
        if thread not in head:
            continue
        total = rows[0][1] if rows else 0
        self_counts, waits, incl, busy_in = {}, 0, {w: 0 for w in wanted}, {w: 0 for w in wanted}
        kinds = {}
        open_wanted = []          # (缩进, 片段)：正在某个要看的函数下面
        wait_depth = None         # 正在某个「下面都算在等」的函数下面时，它的缩进
        gpu_waits = 0
        for i, (depth, count, name) in enumerate(rows):
            if wait_depth is not None and depth <= wait_depth:
                wait_depth = None
            if wait_depth is None and any(w in name for w in WAITS_UNDER):
                wait_depth = depth
            kids = 0
            for d2, c2, _ in rows[i + 1:]:
                if d2 <= depth:
                    break
                if d2 == min(d for d, _, _ in rows[i + 1:i + 2]):
                    kids += c2
            own = count - kids
            open_wanted = [(d, w) for d, w in open_wanted if d < depth]
            for w in wanted:
                if w in name and all(w != ow for _, ow in open_wanted):
                    incl[w] += count
                    open_wanted.append((depth, w))
            if own > 0:
                n = clean(name)
                if wait_depth is not None:
                    waits += own
                    gpu_waits += own
                elif any(w in name for w in WAITS):
                    waits += own
                else:
                    self_counts[n] = self_counts.get(n, 0) + own
                    kinds[kind(name)] = kinds.get(kind(name), 0) + own
                    for _, w in open_wanted:
                        busy_in[w] += own
        busy = total - waits
        print(f"{head.strip()}: {total} samples, waiting {waits} ({100 * waits / max(total, 1):.0f}%), on CPU {busy} ({100 * busy / max(total, 1):.0f}%)")
        print(f"  of the waiting, on a GPU event: {gpu_waits} ({100 * gpu_waits / max(total, 1):.0f}% of samples)")
        for w in wanted:
            print(f"  under {w}: {incl[w]} ({100 * incl[w] / max(total, 1):.0f}%), on CPU {busy_in[w]} ({100 * busy_in[w] / max(total, 1):.1f}%)")
        print("  kinds: " + ", ".join(f"{k} {c} ({100 * c / max(busy, 1):.0f}%)" for k, c in sorted(kinds.items(), key=lambda kv: -kv[1])))
        for n, c in sorted(self_counts.items(), key=lambda kv: -kv[1])[:14]:
            print(f"  self {c:5d}  {n}")


if __name__ == "__main__":
    main()
