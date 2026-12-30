"""对拍脚本自己的判法（worker_parity.py 的 cross、decide_parity.py 的 reference）：不起引擎、不要模型。"""
import copy
import json
import math
import os
import unittest

import decide_parity
import worker_parity as wp

HERE = os.path.dirname(os.path.abspath(__file__))


def cross():
    return wp.Cross(dict(wp.CROSS), wp.STRICT["score"])


class ScoreAcrossImplementations(unittest.TestCase):
    REQUEST = {"ctx": "今天天气", "cands": ["很好", "不错", "真的非常不错"]}

    def test_a_grid_step_passes_where_the_strict_tolerance_fails(self):
        ref = {"lp": [-1.0, -3.0, -9.0], "hit": True, "ms": 3, "path": "builtin"}
        new = {"lp": [-1.0625, -3.0, -8.875], "hit": True, "ms": 9, "path": "builtin"}
        self.assertFalse(wp.compare(ref, new, wp.STRICT["score"])[0])
        ok, worst, why = cross().judge(self.REQUEST, ref, new)
        self.assertTrue(ok, why)
        self.assertAlmostEqual(worst, 0.125)

    def test_the_limit_grows_with_the_length_of_the_candidate(self):
        ref = {"lp": [-1.0, -3.0, -9.0], "hit": True}
        self.assertTrue(cross().judge(self.REQUEST, ref, {"lp": [-1.0, -3.0, -9.6], "hit": True})[0])      # 6 个字：0.6 / √6
        self.assertFalse(cross().judge(self.REQUEST, ref, {"lp": [-1.6, -3.0, -9.0], "hit": True})[0])     # 2 个字：0.6 / √2

    def test_hit_has_to_agree(self):
        ok, _, why = cross().judge(self.REQUEST, {"lp": [-1.0, -3.0, -9.0], "hit": True}, {"lp": [-1.0, -3.0, -9.0], "hit": False})
        self.assertFalse(ok)
        self.assertIn("hit", why)

    def test_a_swap_is_a_tie_or_a_failure(self):
        request = {"ctx": "x", "cands": ["甲乙丙丁戊己庚辛", "子丑寅卯辰巳午未"]}
        c = cross()
        ok, _, why = c.judge(request, {"lp": [-5.0, -5.1], "hit": False}, {"lp": [-5.2, -5.1], "hit": False})
        self.assertTrue(ok, why)
        self.assertEqual((c.ties, c.orders), (1, [0, 1]))
        ok, _, why = cross().judge(request, {"lp": [-5.0, -5.4], "hit": False}, {"lp": [-5.5, -5.4], "hit": False})
        self.assertFalse(ok)
        self.assertIn("先后", why)

    def test_minus_infinity_on_one_side_fails(self):
        request = {"ctx": "x", "cands": ["甲", ""]}
        inf = -math.inf
        self.assertTrue(cross().judge(request, {"lp": [-1.0, inf], "hit": False}, {"lp": [-1.0, inf], "hit": False})[0])
        self.assertFalse(cross().judge(request, {"lp": [-1.0, inf], "hit": False}, {"lp": [-1.0, -30.0], "hit": False})[0])

    def test_the_mean_is_judged_at_the_end(self):
        c = cross()
        request = {"ctx": "x", "cands": ["甲", "乙", "丙", "丁"]}
        self.assertTrue(c.judge(request, {"lp": [-1.0, -2.0, -3.0, -4.0], "hit": False}, {"lp": [-1.2, -2.2, -3.2, -4.2], "hit": False})[0])
        self.assertTrue(c.summary()[1])        # 每个数都在门槛以内，平均 0.2 超过了
        c = cross()
        self.assertTrue(c.judge(request, {"lp": [-1.0, -2.0, -3.0, -4.0], "hit": False}, {"lp": [-1.2, -2.0, -3.0, -4.0], "hit": False})[0])
        self.assertFalse(c.summary()[1])

    def test_predict_entries_pair_by_first_token(self):
        ref = {"cont": [["咖啡", -3.88, "咖啡", -2.75], ["啤酒", -4.23, "啤酒", -3.25], ["酒", -4.31, "酒", -3.13]], "hit": False}
        new = {"cont": [["咖啡", -3.89, "咖啡", -2.75], ["酒", -4.23, "酒", -3.06], ["啤酒", -4.30, "啤酒", -3.31]], "hit": False}
        self.assertFalse(wp.compare(ref, new, wp.STRICT["score"])[0])
        c = cross()
        ok, _, why = c.judge({"op": "predict", "ctx": "我想喝一杯", "k": 3, "n": 6}, ref, new)
        self.assertTrue(ok, why)
        self.assertEqual(c.ties, 1)

    def test_predict_a_start_on_one_side_only(self):
        request = {"op": "predict", "ctx": "只要一个", "k": 1, "n": 1}
        ref = {"cont": [["地方", -3.90, "地方", -3.90]], "hit": True}
        self.assertTrue(cross().judge(request, ref, {"cont": [["国家的", -3.83, "国家的", -3.83]], "hit": True})[0])
        ok, _, why = cross().judge(request, ref, {"cont": [["国家的", -2.0, "国家的", -2.0]], "hit": True})
        self.assertFalse(ok)
        self.assertIn("只有", why)

    def test_continue_stops_comparing_where_the_branches_part(self):
        def reply(third, lp, finish="length"):
            return {"branches": [{"tokens": [{"text": "咖啡", "logprob": -2.75}, {"text": "，", "logprob": -1.13}, {"text": third, "logprob": lp},
                                             {"text": "喝", "logprob": -2.9 if third == "我" else -7.0}], "finish": finish}], "hit": False}
        request = {"op": "continue", "ctx": "我想喝一杯", "k": 1, "max_tokens": 4}
        c = cross()
        ok, _, why = c.judge(request, reply("我", -2.68), reply("你", -2.70))
        self.assertTrue(ok, why)
        self.assertEqual(c.branches, [1, 1])
        self.assertFalse(cross().judge(request, reply("我", -2.68), reply("你", -1.0))[0])
        ok, _, why = cross().judge(request, reply("我", -2.68), reply("我", -2.68, finish="stop"))
        self.assertFalse(ok)
        self.assertIn("结束原因", why)

    def test_errors_and_pings_are_judged_as_before(self):
        self.assertTrue(cross().judge({"op": "predict", "ctx": "x", "k": -1}, {"error": "ValueError: k"}, {"error": "ValueError: k"})[0])
        self.assertFalse(cross().judge({"op": "predict", "ctx": "x", "k": -1}, {"error": "ValueError: k"}, {"cont": [], "hit": False})[0])
        self.assertTrue(cross().judge({"op": "ping"}, {"ok": True, "backend": "mlx", "active_mb": 1}, {"ok": True, "backend": "mlx", "active_mb": 9})[0])


class EmbedAcrossImplementations(unittest.TestCase):
    @staticmethod
    def unit(values):
        norm = math.sqrt(sum(v * v for v in values))
        return [v / norm for v in values]

    def setUp(self):
        self.base = self.unit([math.sin(i * 0.37) for i in range(768)])

    def moved(self, by):
        return self.unit([v + by * math.cos(i * 1.3) for i, v in enumerate(self.base)])

    def judge(self, request, a, b, errors=(None, None)):
        c = wp.Cross(dict(wp.CROSS), wp.STRICT["embed"])
        ref = {"vectors": a, "dims": 768, "ms": 1, "path": "builtin"}
        new = {"vectors": b, "dims": 768, "ms": 2, "path": "builtin"}
        if errors[0] is not None:
            ref["errors"], new["errors"] = errors
        return c.judge(request, ref, new) + (c,)

    def test_a_small_rotation_passes_where_the_strict_tolerance_fails(self):
        near = self.moved(0.0012)
        self.assertGreater(max(abs(x - y) for x, y in zip(self.base, near)), wp.STRICT["embed"])
        ok, worst, why, c = self.judge({"op": "embed", "texts": ["x"]}, [self.base], [near])
        self.assertTrue(ok, why)
        self.assertEqual(list(c.vectors), ["文字"])
        self.assertFalse(self.judge({"op": "embed", "texts": ["x"]}, [self.base], [self.moved(0.003)])[0])

    def test_jpeg_has_its_own_limits(self):
        far = self.moved(0.002)
        self.assertLess(wp.cosine(self.base, far), wp.CROSS["cosine"])
        self.assertGreater(wp.cosine(self.base, far), wp.CROSS["jpeg_cosine"])
        png = {"op": "embed_inputs", "inputs": [{"image": "iVBORw0KGgoAAAANSUhEUg", "budget": 280}]}
        jpeg = {"op": "embed_inputs", "inputs": [{"image": "/9j/4AAQSkZJRgABAQAASABIAAD", "budget": 280}]}
        self.assertFalse(self.judge(png, [self.base], [far])[0])
        ok, _, why, c = self.judge(jpeg, [self.base], [far])
        self.assertTrue(ok, why)
        self.assertEqual(list(c.vectors), ["JPEG"])

    def test_missing_vectors_and_errors_have_to_agree(self):
        request = {"op": "embed_inputs", "inputs": [{"audio": "UklGR"}, {"audio": "x"}]}
        self.assertTrue(self.judge(request, [self.base, None], [self.base, None], ([None, "audio_unreadable"],) * 2)[0])
        self.assertFalse(self.judge(request, [self.base, None], [self.base, self.base], ([None, "audio_unreadable"], [None, None]))[0])
        self.assertFalse(self.judge(request, [None], [None], (["audio_unreadable"], ["embed_failed"]))[0])


class DecisionsAgainstTheReference(unittest.TestCase):
    def setUp(self):
        self.requests = decide_parity.all_requests()
        # 一份合成的参照：是否题的对数几率一正一负、离零远，选择题头一个选项领先
        self.reference = []
        yes_no = 0
        for n, r in enumerate(self.requests):
            answers = []
            for i, q in enumerate(r["questions"]):
                qid = q.get("id", str(i))
                if q.get("options") is None:
                    odds = 8.0 if yes_no % 2 else -8.0
                    yes_no += 1
                    answers.append({"id": qid, "log_odds": odds, "probability": 1 / (1 + math.exp(-odds))})
                else:
                    ids = [o["id"] if isinstance(o, dict) else chr(65 + k) for k, o in enumerate(q["options"])]
                    rest = 0.001 / (len(ids) - 1)
                    answers.append({"id": qid, "choice": ids[0], "probabilities": {k: (0.999 if k == ids[0] else rest) for k in ids}})
            self.reference.append({"prompt_tokens": 100 + n, "answers": answers})

    def engine(self, shift=lambda k: 0.0):
        """照参照造一份引擎的答复，第 k 道是否题的对数几率加 shift(k)。"""
        got, k = [], 0
        for want in self.reference:
            answers = []
            for b in want["answers"]:
                if "log_odds" in b:
                    odds = b["log_odds"] + shift(k)
                    k += 1
                    answers.append({"id": b["id"], "mass": 0.99, "probability": 1 / (1 + math.exp(-odds))})
                else:
                    answers.append({"id": b["id"], "mass": 0.99, "choice": b["choice"], "probabilities": dict(b["probabilities"])})
            got.append({"answers": answers, "usage": {"prompt_tokens": want["prompt_tokens"]}})
        return got

    def test_the_requests(self):
        self.assertEqual(len(self.requests), 21)
        self.assertEqual(sum(len(r["questions"]) for r in self.requests), 29)

    def test_noise_the_size_of_half_precision_passes(self):
        r = decide_parity.judge_reference(self.engine(lambda k: 2.0 * math.sin(k * 2.1)), self.reference)
        self.assertEqual(r["problems"], [])
        self.assertEqual((len(r["diffs"]), len(r["distinct"]), r["questions"]), (20, 17, 29))

    def test_a_steady_lean_fails(self):
        r = decide_parity.judge_reference(self.engine(lambda k: 2.0), self.reference)
        self.assertTrue(any("均值" in p for p in r["problems"]), r["problems"])

    def test_too_wide_a_spread_fails(self):
        r = decide_parity.judge_reference(self.engine(lambda k: 6.0 * math.sin(k * 2.1)), self.reference)
        self.assertTrue(any("标准差" in p for p in r["problems"]), r["problems"])

    def test_another_first_choice_fails_only_where_the_reference_is_clear(self):
        got = self.engine()
        got[4]["answers"][0]["probabilities"] = {"A": 0.2, "B": 0.8}
        r = decide_parity.judge_reference(got, self.reference)
        self.assertTrue(any("首选" in p for p in r["problems"]), r["problems"])
        close = copy.deepcopy(self.reference)
        close[4]["answers"][0]["probabilities"] = {"A": 0.6, "B": 0.4}
        r = decide_parity.judge_reference(got, close)
        self.assertEqual(r["problems"], [])
        self.assertEqual((r["flips"], r["unclear"]), ([(4, "0", False)], 1))

    def test_prompt_tokens_have_to_match(self):
        got = self.engine()
        got[7]["usage"]["prompt_tokens"] += 1
        self.assertTrue(any("token 数" in p for p in decide_parity.judge_reference(got, self.reference)["problems"]))

    def test_log_odds_are_clipped(self):
        self.assertEqual(decide_parity.log_odds(1.0), decide_parity.ODDS_CLIP)
        self.assertEqual(decide_parity.log_odds(0.0), -decide_parity.ODDS_CLIP)
        self.assertAlmostEqual(decide_parity.log_odds(0.25), math.log(1 / 3))

    def test_the_stored_references_are_for_these_requests(self):
        folder = os.path.join(HERE, "decide_reference")
        files = [f for f in os.listdir(folder) if f.endswith(".json")]
        self.assertTrue(files)
        for name in files:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                reference = json.load(f)
            self.assertEqual(reference["requests_sha256"], decide_parity.digest(self.requests), name)
            self.assertEqual([len(r["answers"]) for r in reference["requests"]], [len(r["questions"]) for r in self.requests], name)


if __name__ == "__main__":
    unittest.main()
