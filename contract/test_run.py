"""contract/run.py 报用时的那几段字（不起引擎）。    python3 -m unittest discover -s contract -p test_run.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run  # noqa: E402


class ReportTest(unittest.TestCase):
    TOOK = [(1.5, "test_a.B.test_x"), (10.0, "test_a.B.test_y"), (2.0, "test_a.C.test_z")]

    def test_the_slowest_come_first_and_only_as_many_as_asked(self):
        lines = run.report(self.TOOK, 20, 2).split("\n")
        at = lines.index("最慢的 2 条：")
        self.assertEqual([line.split()[-1] for line in lines[at + 1:at + 3]], ["test_a.B.test_y", "test_a.C.test_z"])
        self.assertEqual(lines[at + 3], "各类：")
        # 0 是全列
        self.assertIn("最慢的 3 条：", run.report(self.TOOK, 20, 0))

    def test_time_outside_the_tests_is_told_apart(self):
        first = run.report(self.TOOK, 20, 1).split("\n")[0]
        self.assertIn("3 条共 20 秒", first)
        self.assertIn("测试自己 14 秒", first)
        self.assertIn("另有 6 秒", first)

    def test_classes_are_summed_and_ranked(self):
        lines = run.report(self.TOOK, 20, 1).split("\n")
        classes = [line.split() for line in lines[lines.index("各类：") + 1:]]
        self.assertEqual(classes, [["11.5", "test_a.B"], ["2.0", "test_a.C"]])


if __name__ == "__main__":
    unittest.main()
