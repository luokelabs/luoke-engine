#!/usr/bin/env python3
"""跑契约测试，跑完报每条用了多久。CI 和发版用的是这个入口；环境变量见 harness.py。

    python3 contract/run.py [--fast] [--slowest 25] [测试名 ...]

--fast      只跑快的（等于 LUOKE_ENGINE_FAST=1）：标了 @harness.slow 的不跑。PR 上这样跑，合进 main 以后和发版时全跑。
--slowest   最后列出最慢的多少条（默认 25，0 是全列）。
测试名      只跑这些（unittest 的写法，如 test_tray.TrayStateTest）；不给就是这个目录下所有 test_*.py。

一条的用时只算它自己；一个类开头起引擎、加载模型的时间算在「各类」那一栏的「另有」里。只用标准库，不挑 Python 的版本。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class Timed(unittest.TextTestResult):
    """照常报结果，另外记下每条从开始到结束用了多久。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.took: list[tuple[float, str]] = []
        self._began = 0.0

    def startTest(self, test):
        self._began = time.monotonic()
        super().startTest(test)

    def stopTest(self, test):
        self.took.append((time.monotonic() - self._began, test.id()))
        super().stopTest(test)


def report(took: list[tuple[float, str]], wall: float, slowest: int) -> str:
    """用时的那几段字：总数、最慢的几条、各类合计。`took` 是（秒，测试的全名）。"""
    lines = []
    inside = sum(seconds for seconds, _ in took)
    lines.append(f"用时：{len(took)} 条共 {wall:.0f} 秒，其中测试自己 {inside:.0f} 秒，另有 {max(wall - inside, 0):.0f} 秒在各类的开头结尾（起引擎、加载模型）")
    ranked = sorted(took, reverse=True)
    shown = ranked if slowest <= 0 else ranked[:slowest]
    lines.append(f"最慢的 {len(shown)} 条：")
    lines += [f"  {seconds:8.1f}  {name}" for seconds, name in shown]
    by_class: dict[str, float] = {}
    for seconds, name in took:
        owner = name.rsplit(".", 1)[0]
        by_class[owner] = by_class.get(owner, 0.0) + seconds
    lines.append("各类：")
    lines += [f"  {seconds:8.1f}  {owner}" for owner, seconds in sorted(by_class.items(), key=lambda item: -item[1])]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="跑契约测试，报每条的用时")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--slowest", type=int, default=25)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args(argv)
    if args.fast:
        os.environ["LUOKE_ENGINE_FAST"] = "1"       # harness 在导入时读，所以要在装载测试之前设
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(args.names) if args.names else loader.discover(HERE, pattern="test_*.py")
    began = time.monotonic()
    result = unittest.TextTestRunner(resultclass=Timed, verbosity=2).run(suite)
    print(report(result.took, time.monotonic() - began, args.slowest), flush=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
