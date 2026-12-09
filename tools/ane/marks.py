"""量功耗用的时间标记（只用标准库）。

环境变量 LK_MARKS 指一个文件时，每段计时的开始、结束各追加一行 {"label", "phase": "start"|"end", "t": Unix 秒, …}；
power_summary.py 按这些时刻从 lk-power 的样本里算这一段用了多少能量。没设 LK_MARKS 时什么都不写。
LK_POWER_SECS（秒）：各测试程序额外跑一段「功耗循环」的长度，0 或没设就不跑（只量用时）。
LK_MARK_PREFIX：标记名字的前缀（比如 asr-ane），由跑测试的脚本给。
"""
from __future__ import annotations

import json
import os
import time


def _write(rec: dict) -> None:
    path = os.environ.get("LK_MARKS")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def label(name: str) -> str:
    pre = os.environ.get("LK_MARK_PREFIX", "")
    return f"{pre}:{name}" if pre else name


def start(name: str) -> float:
    t = time.time()
    _write({"label": label(name), "phase": "start", "t": t})
    return t


def end(name: str, items: int, **extra) -> float:
    t = time.time()
    _write({"label": label(name), "phase": "end", "t": t, "items": items, **extra})
    return t


def power_secs() -> float:
    try:
        return float(os.environ.get("LK_POWER_SECS", "0") or 0)
    except ValueError:
        return 0.0


def loop_for(name: str, secs: float, step, items_per_step: int = 1) -> int:
    """step() 反复跑满 secs 秒（至少一次），前后打标记；返回跑了几次"""
    n = 0
    t0 = start(name)
    while True:
        step()
        n += 1
        if time.time() - t0 >= secs:
            break
    end(name, n * items_per_step, steps=n)
    return n


if __name__ == "__main__":
    # 给脚本用：python3 marks.py start|end <名字> [条数]
    import sys
    if len(sys.argv) < 3 or sys.argv[1] not in ("start", "end"):
        raise SystemExit("用法：marks.py start|end <名字> [条数]")
    if sys.argv[1] == "start":
        start(sys.argv[2])
    else:
        end(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
