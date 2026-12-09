"""tools/ane/bucket_probe.py 里不用引擎、不用模型的部分：定 use、并表、写进清单。

    python3 -m unittest discover -s tools -p 'test_plugin_*.py'
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ane"))
import bucket_probe as bp  # noqa: E402

FUNCTIONS = {f"embed_s{s}": {"op": "embed", "seq": s} for s in (128, 256, 512, 1024, 2048)}


class DecideRowTests(unittest.TestCase):
    def buckets(self, pairs):
        return {f"embed_s{s}": {"seq": s, "ane_ms": a, "gpu_ms": g} for s, a, g in pairs}

    def test_keeps_buckets_within_k_times_the_gpu(self):
        b = self.buckets([(128, 5, 5), (256, 9, 6), (512, 22, 10), (1024, 56, 25), (2048, 159, 70)])
        self.assertEqual(bp.decide_row(b, 1.0), ["embed_s128"])
        self.assertEqual(bp.decide_row(b, 1.5), ["embed_s128", "embed_s256"])
        self.assertEqual(bp.decide_row(b, 2.5), list(b))

    def test_order_is_by_length_not_by_name(self):
        b = self.buckets([(1024, 1, 5), (128, 1, 5), (256, 1, 5)])
        self.assertEqual(bp.decide_row(b, 1.0), ["embed_s128", "embed_s256", "embed_s1024"])

    def test_none_good_enough_keeps_the_shortest_measured(self):
        b = self.buckets([(128, 50, 5), (256, 90, 6)])
        b["embed_s64"] = {"seq": 64, "gpu_ms": 4, "error": "ANECCompile FAILED"}
        self.assertEqual(bp.decide_row(b, 2.0), ["embed_s128"])

    def test_failed_buckets_are_left_out(self):
        b = self.buckets([(128, 5, 5)])
        b["embed_s256"] = {"seq": 256, "gpu_ms": 6, "error": "x"}
        row = bp.make_row(b, 2.0, "2026-12-03, macOS 27.0.1")
        self.assertEqual(row["use"], ["embed_s128"])
        self.assertEqual(row["ane_ms"], {"embed_s128": 5})
        self.assertNotIn("ms", row)
        self.assertEqual(row["gpu_ms"], {"embed_s128": 5, "embed_s256": 6})
        self.assertEqual(bp.decide_row({}, 2.0), [])


class TableTests(unittest.TestCase):
    def test_merge_replaces_the_row_and_keeps_default_last(self):
        t = {"default": {"use": ["embed_s128"]}, "Apple M3 Ultra": {"use": ["embed_s128"]}}
        out = bp.merge(t, "Apple M6", {"use": ["embed_s256"]})
        self.assertEqual(list(out), ["Apple M3 Ultra", "Apple M6", "default"])
        out = bp.merge(out, "Apple M3 Ultra", {"use": ["embed_s512"]})
        self.assertEqual(out["Apple M3 Ultra"], {"use": ["embed_s512"]})
        self.assertEqual(list(out)[-1], "default")

    def test_apply_writes_profiles_and_checks_names(self):
        manifest = {"format": 1, "functions": FUNCTIONS}
        table = {"Apple M6": {"use": ["embed_s128", "embed_s256"], "ms": {"embed_s128": 3.1}, "gpu_ms": {"embed_s128": 3.3}},
                 "default": {"use": ["embed_s128"]}}
        out = bp.apply(table, manifest)
        # ms 先不写进包（探针量的是整次请求，bench.ane_calls 只算图）；只给人看的键照写
        self.assertEqual(out["profiles"], {"Apple M6": {"use": ["embed_s128", "embed_s256"], "gpu_ms": {"embed_s128": 3.3}},
                                           "default": {"use": ["embed_s128"]}})
        self.assertIn("ms", table["Apple M6"])
        self.assertNotIn("profiles", manifest)
        for bad, word in [({"Apple M6": {"use": ["embed_s128"]}}, "default"),
                          ({"default": {"use": []}}, "use"),
                          ({"default": {"use": ["embed_s128", "embed_s128"]}}, "use"),
                          ({"default": {"use": ["embed_s64"]}}, "embed_s64"),
                          ({"default": {"use": ["embed_s128"], "ms": {"embed_s64": 1}}}, "embed_s64"),
                          ({"default": {"use": ["embed_s128"], "ms": {"embed_s128": 0}}}, "ms"),
                          ({"default": {"use": ["embed_s128"], "ms": {"embed_s128": True}}}, "ms")]:
            with self.assertRaises(ValueError) as e:
                bp.apply(bad, manifest)
            self.assertIn(word, str(e.exception))

    def test_the_table_in_the_repo_fits_the_default_buckets(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ane", "profiles", "embeddinggemma2.json")
        with open(path, encoding="utf-8") as f:
            table = json.load(f)
        bp.check_table(table, set(FUNCTIONS))


if __name__ == "__main__":
    unittest.main()
