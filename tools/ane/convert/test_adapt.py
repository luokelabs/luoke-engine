#!/usr/bin/env python3
"""adapt.py、compare.py 里不用转模型就能测的部分（只用标准库，不要 torch、coremltools）：

    python3 -m unittest discover -s tools/ane/convert -p 'test_*.py'
"""
from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stderr, redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import adapt  # noqa: E402
import compare  # noqa: E402

def adapter_limits(name: str) -> dict:
    """适配器源码里的 VERIFY_LIMITS（适配器顶上就导入 torch，这里不导入它，从源码里读那一个字面量）：
    下限只有适配器里那一处，测试用的就是它"""
    import ast
    with open(os.path.join(HERE, "adapters", name + ".py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VERIFY_LIMITS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"adapters/{name}.py 里没有 VERIFY_LIMITS")


SCORER_LIMITS = adapter_limits("qwen35_scorer")
EMBED_LIMITS = adapter_limits("embeddinggemma2")


# ane-qwen35-scorer 1.1.0 的清单里 verify 量到的数（M3 Ultra、macOS 26.4.1；每个函数只留下限用得到的几项）
def _fn(cos_min, worst, h_last=None, lse_last=None):
    d = {}
    if h_last is not None:
        d["h_last"] = {"cos": h_last, "max_abs": 0.3, "ref_max_abs": 30.0}
    if lse_last is not None:
        d["lse_last"] = {"cos": 1.0, "max_abs": lse_last, "ref_max_abs": 18.0}
    return {"outputs": 50, "cos_min": cos_min, "cos_min_output": worst, "max_abs_max": 1.0, "detail": d}


SCORER_1_1_0 = {
    "vs_torch_fp32": {
        "extend_t8": _fn(0.999456, "v2_new", 0.99987, 0.018234),
        "extend_t32": _fn(0.999316, "v2_new", 0.999757, 0.02869),
        "extend_t128": _fn(0.998516, "v2_new", 0.999018, 0.032387),
        "xscore_e16_b16_t4": _fn(0.998788, "h", 0.999813, 0.01165),
        "xscore_e16_b16_t8": _fn(0.997419, "h", 0.999813, 0.01165),
        "xscore_e16_b16_t16": _fn(0.994897, "h", 0.999813, 0.01165),
        "xscore_e16_b8_t4": _fn(0.998702, "h", 0.999813, 0.01165),
        "gen_b8_t4": _fn(0.999902, "logits"),
        "gen_b8_t8": _fn(0.999918, "logits"),
        "head_b8": _fn(1.0, "logits"),
    },
    "rewrite_vs_naive": {"tokens": 20, "h_last": {"cos": 1.0, "max_abs": 0.000134, "ref_max_abs": 41.458569},
                         "lse_last": {"cos": 1.0, "max_abs": 0.0, "ref_max_abs": 17.988426}},
}


class VerifyLimits(unittest.TestCase):
    def test_the_released_scorer_passes(self):
        self.assertEqual(adapt.verify_failures(SCORER_1_1_0, SCORER_LIMITS), [])

    def test_a_low_cosine_names_the_function_and_the_output(self):
        res = copy.deepcopy(SCORER_1_1_0)
        res["vs_torch_fp32"]["extend_t8"]["cos_min"] = 0.41
        res["vs_torch_fp32"]["extend_t8"]["cos_min_output"] = "s0_out"
        bad = adapt.verify_failures(res, SCORER_LIMITS)
        self.assertEqual(len(bad), 1)
        for part in ("extend_t8", "s0_out", "0.41", "0.99"):
            self.assertIn(part, bad[0])

    def test_each_limit(self):
        res = copy.deepcopy(SCORER_1_1_0)
        res["vs_torch_fp32"]["extend_t32"]["detail"]["h_last"]["cos"] = 0.9975
        res["vs_torch_fp32"]["extend_t32"]["detail"]["lse_last"]["max_abs"] = 0.3
        res["rewrite_vs_naive"]["h_last"]["max_abs"] = 0.02
        bad = adapt.verify_failures(res, SCORER_LIMITS)
        self.assertEqual(len(bad), 3)
        self.assertTrue(any("h_last" in b and "0.9975" in b and "extend_t32" in b for b in bad))
        self.assertTrue(any("lse_last" in b and "0.3" in b and "上限 0.1" in b for b in bad))
        self.assertTrue(any("朴素" in b and "0.02" in b for b in bad))

    def test_a_number_that_cannot_be_read_fails(self):
        res = copy.deepcopy(SCORER_1_1_0)
        res["vs_torch_fp32"]["head_b8"]["cos_min"] = float("nan")
        self.assertEqual(len(adapt.verify_failures(res, SCORER_LIMITS)), 1)
        del res["rewrite_vs_naive"]
        self.assertEqual(len(adapt.verify_failures(res, SCORER_LIMITS)), 3)

    def test_the_limits_are_the_adapters_own(self):
        self.assertEqual(set(SCORER_LIMITS), {"cos_min", "outputs", "rewrite_vs_naive"})
        self.assertEqual(set(SCORER_LIMITS["outputs"]), {"h_last", "lse_last"})
        self.assertEqual(set(EMBED_LIMITS), {"cos_min", "per_function"})
        for limits in (SCORER_LIMITS, EMBED_LIMITS):
            self.assertTrue(0.9 < limits["cos_min"] < 1)

    def test_every_function_of_the_manifest_must_be_verified(self):
        names = list(SCORER_1_1_0["vs_torch_fp32"])
        self.assertEqual(adapt.verify_failures(SCORER_1_1_0, SCORER_LIMITS, names), [])
        # 档位和转换时不一样：清单里 10 个函数只核到 1 个
        one = {"vs_torch_fp32": {"extend_t8": SCORER_1_1_0["vs_torch_fp32"]["extend_t8"]},
               "rewrite_vs_naive": SCORER_1_1_0["rewrite_vs_naive"]}
        self.assertEqual(adapt.verify_failures(one, SCORER_LIMITS), [])          # 不说该核哪些：照旧
        bad = adapt.verify_failures(one, SCORER_LIMITS, names)
        self.assertEqual(len(bad), 9)
        for n in names[1:]:
            self.assertTrue(any(f"函数 {n}：没核到" in b for b in bad), n)
        self.assertFalse(any("extend_t8" in b for b in bad))

    def test_with_only_just_those_names_are_required(self):
        one = {"vs_torch_fp32": {"extend_t8": SCORER_1_1_0["vs_torch_fp32"]["extend_t8"]},
               "rewrite_vs_naive": SCORER_1_1_0["rewrite_vs_naive"]}
        self.assertEqual(adapt.verify_failures(one, SCORER_LIMITS, ["extend_t8"], partial=True), [])
        bad = adapt.verify_failures(one, SCORER_LIMITS, ["extend_t8", "head_b8"], partial=True)
        self.assertEqual(len(bad), 1)
        self.assertIn("函数 head_b8：没核到", bad[0])
        # 一个都没核到：每个要的函数一条，不另加笼统的那一句
        none = {"vs_torch_fp32": {}, "rewrite_vs_naive": SCORER_1_1_0["rewrite_vs_naive"]}
        self.assertEqual(len(adapt.verify_failures(none, SCORER_LIMITS, ["extend_t8", "head_b8"], partial=True)), 2)

    def test_a_limit_no_function_was_checked_against_fails(self):
        res = copy.deepcopy(SCORER_1_1_0)
        for r in res["vs_torch_fp32"].values():          # detail 的写法变了：哪个函数都没有 h_last
            r["detail"].pop("h_last", None)
        self.assertEqual(adapt.unchecked_outputs(res, SCORER_LIMITS), ["h_last"])
        bad = adapt.verify_failures(res, SCORER_LIMITS, list(res["vs_torch_fp32"]))
        self.assertEqual(len(bad), 1)
        self.assertIn("输出 h_last 的下限一个函数都没查到", bad[0])
        # 有的函数本来就没有（gen、head），别的函数查到了：不报
        self.assertEqual(adapt.unchecked_outputs(SCORER_1_1_0, SCORER_LIMITS), [])
        # 只核 head_b8（--only）：两条都查不到，只提示，不算没过
        head = {"vs_torch_fp32": {"head_b8": SCORER_1_1_0["vs_torch_fp32"]["head_b8"]},
                "rewrite_vs_naive": SCORER_1_1_0["rewrite_vs_naive"]}
        self.assertEqual(adapt.unchecked_outputs(head, SCORER_LIMITS), ["h_last", "lse_last"])
        self.assertEqual(adapt.verify_failures(head, SCORER_LIMITS, ["head_b8"], partial=True), [])
        self.assertEqual(len(adapt.verify_failures(head, SCORER_LIMITS, ["head_b8"])), 2)

    def test_nothing_verified_fails(self):
        self.assertEqual(len(adapt.verify_failures({"vs_torch_fp32": {}}, {"cos_min": 0.99})), 1)

    def test_what_the_adapter_adds_per_function(self):
        limits = EMBED_LIMITS
        ok = {"vs_torch_fp32": {"embed_s128": {"cos_min": 0.99997, "cos_min_output": "embedding", "detail": {}, "text_cos_min": 0.99996}}}
        self.assertEqual(adapt.verify_failures(ok, limits), [])
        ok["vs_torch_fp32"]["embed_s128"]["text_cos_min"] = 0.93
        bad = adapt.verify_failures(ok, limits)
        self.assertEqual(len(bad), 1)
        self.assertIn("text_cos_min 0.93", bad[0])


class VerifyStep(unittest.TestCase):
    """adapt.py --steps verify 整条走一遍：假的适配器（verify 直接给结果）、假的 torch 和 coremltools 模块，不加载模型"""

    def run_verify(self, manifest_functions, verified, only="", limits=SCORER_LIMITS):
        import types
        tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, tmp, ignore_errors=True)
        out = os.path.join(tmp, "pkg")
        os.makedirs(out)
        with open(os.path.join(out, "ane.json"), "w", encoding="utf-8") as f:
            json.dump({"format": 1, "lut": 0, "functions": {n: {} for n in manifest_functions}}, f)
        fake = types.ModuleType("adapters.fake_verify")
        fake.KIND = "scorer"
        if limits is not None:
            fake.VERIFY_LIMITS = limits
        fake.verify = lambda pkg, model, opts: {"vs_torch_fp32": {n: copy.deepcopy(SCORER_1_1_0["vs_torch_fp32"][n]) for n in verified},
                                                "rewrite_vs_naive": SCORER_1_1_0["rewrite_vs_naive"]}
        mods = {"adapters.fake_verify": fake, "torch": types.ModuleType("torch"), "coremltools": types.ModuleType("coremltools")}
        argv = sys.argv
        sys.argv = ["adapt.py", "--adapter", "fake_verify", "--model", tmp, "--out", out, "--steps", "verify"] + \
            (["--only", only] if only else [])
        code = 0
        try:
            with unittest.mock.patch.dict(sys.modules, mods), redirect_stdout(io.StringIO()) as log:
                try:
                    adapt.main()
                except SystemExit as e:
                    code = e.code
        finally:
            sys.argv = argv
        with open(os.path.join(out, "ane.json"), encoding="utf-8") as f:
            return code, json.load(f)["verify"], log.getvalue()

    def test_all_functions_verified_passes(self):
        names = list(SCORER_1_1_0["vs_torch_fp32"])
        code, verify, log = self.run_verify(names, names)
        self.assertEqual((code, verify["failed"]), (0, []))
        self.assertIn("verify 过了", log)
        self.assertNotIn("only", verify)                # 核了全部函数：没有这一项

    def test_one_of_ten_verified_fails_and_names_the_rest(self):
        names = list(SCORER_1_1_0["vs_torch_fp32"])
        code, verify, log = self.run_verify(names, ["extend_t8"])
        self.assertNotIn(code, (0, None))
        self.assertEqual(len(verify["failed"]), 9)
        self.assertTrue(all("没核到" in line for line in verify["failed"]))
        self.assertNotIn("verify 过了", log)

    def test_only_head_passes_with_a_note(self):
        names = list(SCORER_1_1_0["vs_torch_fp32"])
        code, verify, log = self.run_verify(names, ["head_b8"], only="head_b8")
        self.assertEqual((code, verify["failed"]), (0, []))
        self.assertIn("h_last 的下限这次没查到", log)
        self.assertEqual(verify["only"], ["head_b8"])   # 清单里记着这次只核了哪几个

    def test_only_a_name_that_was_not_verified_fails(self):
        names = list(SCORER_1_1_0["vs_torch_fp32"])
        code, verify, _ = self.run_verify(names, ["head_b8"], only="head_b8,gen_b8_t4")
        self.assertNotIn(code, (0, None))
        self.assertEqual(len(verify["failed"]), 1)
        self.assertIn("gen_b8_t4", verify["failed"][0])
        self.assertEqual(verify["only"], ["head_b8", "gen_b8_t4"])

    def test_only_is_recorded_without_limits_too(self):
        """适配器没定下限（只报数）时也记"""
        names = list(SCORER_1_1_0["vs_torch_fp32"])
        code, verify, log = self.run_verify(names, ["head_b8"], only="head_b8", limits=None)
        self.assertEqual(code, 0)
        self.assertEqual(verify["only"], ["head_b8"])
        self.assertNotIn("failed", verify)
        code, verify, _ = self.run_verify(names, names, limits=None)
        self.assertNotIn("only", verify)


class StaleResults(unittest.TestCase):
    OLD = {"format": 1, "lut": 0, "built_on": {"macos": "26.4.1"}, "functions": {"f": {}},
           "verify": {"vs_torch_fp32": {}}, "bench": {"ane_calls": {"f": {"ms": 3.1}}}}

    def test_converting_again_drops_the_last_packages_results(self):
        for steps in ({"build", "convert", "place"}, {"build"}, {"convert"}, {"build", "convert", "place", "verify", "bench"}):
            man = copy.deepcopy(self.OLD)
            self.assertEqual(adapt.drop_stale(man, steps), ["verify", "bench"])
            self.assertNotIn("verify", man)
            self.assertNotIn("bench", man)
            self.assertEqual(man["built_on"], {"macos": "26.4.1"})

    def test_verifying_or_timing_alone_keeps_everything(self):
        for steps in ({"verify"}, {"bench"}, {"verify", "bench"}, {"place"}):
            man = copy.deepcopy(self.OLD)
            self.assertEqual(adapt.drop_stale(man, steps), [])
            self.assertEqual(man, self.OLD)


class CompareOnly(unittest.TestCase):
    def test_missing_names(self):
        fa, fb = {"extend_t8": {}, "head_b8": {}}, {"extend_t8": {}}
        self.assertEqual(compare.missing_names(["extend_t8"], {"包 A": fa, "包 B": fb}), [])
        lines = compare.missing_names(["extend_t8", "head_b8", "nope"], {"包 A": fa, "包 B": fb})
        self.assertEqual(len(lines), 2)
        self.assertIn("nope", lines[0])
        self.assertNotIn("head_b8；", lines[0].split("；")[0])
        self.assertIn("head_b8、nope", lines[1])
        self.assertIn("extend_t8", lines[1].split("；")[1])

    def test_only_without_a_name_exits_with_a_message(self):
        """--only , ：拆出来一个名字都没有。以前什么都不比、退出码 0"""
        with tempfile.TemporaryDirectory() as tmp:
            for pkg in ("a", "b"):
                os.makedirs(os.path.join(tmp, pkg, "model.mlmodelc"))
                with open(os.path.join(tmp, pkg, "ane.json"), "w", encoding="utf-8") as f:
                    json.dump({"functions": {"extend_t8": {"inputs": [], "outputs": []}}}, f)
            os.makedirs(os.path.join(tmp, "adapters"))
            with open(os.path.join(tmp, "adapters", "nothing2.py"), "w", encoding="utf-8") as f:
                f.write("def sample_feeds(model, opts):\n    raise AssertionError('不该走到算输入')\n")
            import adapters
            adapters.__path__.append(os.path.join(tmp, "adapters"))
            argv = sys.argv
            try:
                for only in (",", ",,", " ".strip() or ","):
                    sys.argv = ["compare.py", "--adapter", "nothing2", "--model", tmp, os.path.join(tmp, "a"), os.path.join(tmp, "b"),
                                "--only", only, "--no-hash"]
                    out = io.StringIO()
                    with redirect_stdout(out), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
                        compare.main()
                    self.assertNotEqual(stop.exception.code, 0)
                    self.assertIn("--only 里没有函数名", str(stop.exception.code))
                    self.assertEqual(out.getvalue(), "")
            finally:
                sys.argv = argv
                adapters.__path__.pop()

    def test_a_name_neither_package_has_exits_with_a_message(self):
        """跑到核名字那一步为止：两个只有清单的包、一个什么都不做的适配器，不加载模型"""
        with tempfile.TemporaryDirectory() as tmp:
            for pkg, names in (("a", ["extend_t8", "head_b8"]), ("b", ["extend_t8"])):
                os.makedirs(os.path.join(tmp, pkg, "model.mlmodelc"))
                with open(os.path.join(tmp, pkg, "ane.json"), "w", encoding="utf-8") as f:
                    json.dump({"functions": {n: {"inputs": [], "outputs": []} for n in names}}, f)
            os.makedirs(os.path.join(tmp, "adapters"))
            with open(os.path.join(tmp, "adapters", "nothing.py"), "w", encoding="utf-8") as f:
                f.write("def sample_feeds(model, opts):\n    raise AssertionError('不该走到算输入')\n")
            import adapters
            adapters.__path__.append(os.path.join(tmp, "adapters"))
            argv = sys.argv
            sys.argv = ["compare.py", "--adapter", "nothing", "--model", tmp, os.path.join(tmp, "a"), os.path.join(tmp, "b"),
                        "--only", "extend_t8,head_b8,typo_t9", "--no-hash"]
            out, err = io.StringIO(), io.StringIO()
            try:
                with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                    compare.main()
            finally:
                sys.argv = argv
                adapters.__path__.pop()
            msg = str(stop.exception.code)
            self.assertNotEqual(stop.exception.code, 0)
            self.assertIn("typo_t9", msg)
            self.assertIn("包 A", msg)
            self.assertIn("包 B", msg)
            self.assertIn("head_b8", msg)
            self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
