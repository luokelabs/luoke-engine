"""`GET /v1/metrics`（rt/README.md）：给自家的界面看的数。不在契约里，没有这个接口的实现上这些测试自己跳过。

    LUOKE_ENGINE_BIN=rt/target/release/luoke-engine LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> \
        python3 -m unittest discover -s contract -p test_metrics.py -v
"""
import json
import os
import secrets
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_contract as contract  # noqa: E402
from harness import MODEL, payload, slow  # noqa: E402


class MetricsTest(contract.Base):
    def metrics(self, query: str = "") -> dict:
        st, obj, _ = self.e.get("/v1/metrics" + query)
        if st == 404:
            self.skipTest("这个引擎没有 /v1/metrics")
        self.assertEqual(st, 200, obj)
        return obj

    def test_01_needs_the_key(self):
        self.metrics()
        self.assertEqual(self.e.get("/v1/metrics", key=None)[0], 401)
        self.assertEqual(self.e.get("/v1/metrics", key="wrong")[0], 401)

    def test_02_shape(self):
        m = self.metrics()
        self.assertEqual(m["object"], "metrics")
        st, status, _ = self.e.get("/v1/status")
        self.assertEqual(st, 200)
        self.assertEqual(m["version"], status["version"])
        self.assertEqual(sorted(m["memory"]), sorted(status["memory"]))
        self.assertEqual([x["id"] for x in m["models"]], [MODEL])
        for key in ("weight_bytes", "running", "waiting", "steps"):
            self.assertIn(key, m["models"][0])
        self.assertEqual(m["running"], 0)
        self.assertGreaterEqual(m["uptime_s"], 0)
        # 契约里的 /v1/status 不跟着多出字段
        for key in ("running", "waiting", "steps"):
            self.assertNotIn(key, status["models"][0])

    def test_03_a_chat_is_one_more_request_with_the_numbers_of_its_usage(self):
        before = self.metrics()
        st, obj = self.e.chat()
        self.assertEqual(st, 200, obj)
        after = self.metrics(f"?since={before['seq']}")
        self.assertEqual(after["seq"], before["seq"] + 1)
        self.assertEqual(len(after["requests"]), 1)
        r, usage = after["requests"][0], obj["usage"]
        self.assertEqual((r["seq"], r["kind"], r["model"], r["stream"]), (after["seq"], "chat", MODEL, False))
        self.assertEqual(r["prompt_tokens"], usage["prompt_tokens"])
        self.assertEqual(r["completion_tokens"], usage["completion_tokens"])
        self.assertEqual(r["cached_tokens"], usage["prompt_tokens_details"]["cached_tokens"])
        self.assertEqual(r["result"], obj["choices"][0]["finish_reason"])
        self.assertGreater(r["first_ms"], 0)
        self.assertGreaterEqual(r["total_ms"], r["first_ms"])
        for key in ("requests", "prompt_tokens", "completion_tokens", "cached_tokens"):
            self.assertGreaterEqual(after["totals"][key], before["totals"][key])
        self.assertEqual(after["totals"]["requests"], before["totals"]["requests"] + 1)
        self.assertEqual(after["totals"]["completion_tokens"],
                         before["totals"]["completion_tokens"] + usage["completion_tokens"])
        tokens = lambda m: sum(sample[1] for sample in m["samples"])  # noqa: E731
        self.assertGreater(tokens(self.metrics()), tokens(before), "出字的那几秒要有采样")
        # 只要新的：编号不小于现在的就没有请求，`after` 到现在就没有采样
        newest = self.metrics(f"?since={after['seq']}&after={after['now'] + 1}")
        self.assertEqual((newest["requests"], newest["samples"]), ([], []))

    def test_04_a_stream_and_a_decision_are_told_apart(self):
        before = self.metrics()
        s = self.e.stream()
        self.assertEqual(s["status"], 200)
        questions = [{"id": "meeting", "question": "这封邮件说的是开会的事吗？"},
                     {"id": "suspicious", "question": "这封邮件像不像诈骗或钓鱼？"}]
        st, obj, _ = self.e.post("/v1/decisions", {"model": MODEL, "messages": contract.MAIL, "questions": questions})
        self.assertEqual(st, 200, obj)
        told = self.metrics(f"?since={before['seq']}")["requests"]
        self.assertEqual([(r["kind"], r["stream"]) for r in told], [("chat", True), ("decide", False)])
        self.assertEqual(told[0]["result"], s["finish"])
        self.assertEqual((told[1]["questions"], told[1]["first_ms"], told[1]["result"]), (2, None, "ok"))
        self.assertEqual(told[1]["prompt_tokens"], obj["usage"]["prompt_tokens"])

    def test_05_no_text_of_a_request_or_an_answer_is_told(self):
        before = self.metrics()
        st, obj = self.e.chat(messages=contract.MAIL, max_tokens=60)
        self.assertEqual(st, 200, obj)
        st, _ = self.e.chat(model="没有这个模型")
        self.assertEqual(st, 400)
        told = self.metrics()
        # 没加载的模型在进引擎之前就答了 400，不算一条请求
        self.assertEqual(told["seq"], before["seq"] + 1)
        text = json.dumps(told, ensure_ascii=False)
        self.assertNotIn("家长会", text, "请求的文字不进 /v1/metrics")
        answer = obj["choices"][0]["message"]["content"].strip()
        if len(answer) >= 4:
            self.assertNotIn(answer[:8], text, "答复的文字不进 /v1/metrics")

    def newest(self, before: dict) -> dict:
        """`before` 那一刻以后记下的那一条请求。取消的要等引擎发现对端走了才记。"""
        until = time.time() + 20
        while time.time() < until:
            m = self.metrics(f"?since={before['seq']}")
            if m["requests"]:
                self.assertEqual(len(m["requests"]), 1, m["requests"])
                return m["requests"][0]
            time.sleep(0.1)
        self.fail("请求没有记进 /v1/metrics")

    def test_06_a_cancelled_request_tells_what_it_took_from_the_cache_like_a_finished_one(self):
        """接上缓存的 token 数不看请求怎么结束：出字中途被对端取消的也照实记，没接上的记 0。"""
        newest = self.newest

        def finished(messages: list) -> dict:
            before = self.metrics()
            st, obj = self.e.chat(messages=messages, max_tokens=8)
            self.assertEqual(st, 200, obj)
            got = newest(before)
            self.assertEqual(got["cached_tokens"], obj["usage"]["prompt_tokens_details"]["cached_tokens"], got)
            self.assertNotEqual(got["result"], "cancelled", got)
            self.assertIs(got.get("cached_known"), True, got)
            return got

        def cancelled(messages: list) -> dict:
            before = self.metrics()
            c = self.e.conn(60)
            c.request("POST", "/v1/chat/completions", headers=self.e.headers(),
                      body=json.dumps(payload(stream=True, messages=messages, max_tokens=400)).encode("utf-8"))
            r = c.getresponse()
            self.assertEqual(r.status, 200)
            said = 0
            while said < 6:  # 出了几块字就走人
                line = r.readline()
                self.assertTrue(line, "流在取消之前就结束了")
                if line.startswith(b"data: {"):
                    delta = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
                    said += bool(delta.get("content"))
            r.close()  # 答复也握着这条连接：只关 c 的话连接还开着，引擎看不到对端走了
            c.close()
            got = newest(before)
            self.assertEqual(got["result"], "cancelled", f"这条请求在取消之前自己做完了，这条测试的前提不成立：{got}")
            self.assertGreater(got["completion_tokens"], 0, got)
            self.assertIs(got.get("cached_known"), True, got)
            return got

        # 每次从不一样的数数起：提示词开头就不一样（接不上别的请求留下的），又都要出很多字，来得及取消
        def ask() -> list:
            n = 100000 + secrets.randbelow(800000)
            return [{"role": "user", "content": f"从 {n} 数到 {n + 3000}，每个数字单独一行，不要省略。"}]

        again = ask()
        # 没见过的提示词：做完的、取消的都是 0
        self.assertEqual(finished(again)["cached_tokens"], 0)
        self.assertEqual(cancelled(ask())["cached_tokens"], 0)
        # 见过的：做完的接上了，取消的记的是同一个数
        warm = finished(again)
        self.assertGreater(warm["cached_tokens"], 0, warm)
        self.assertEqual(cancelled(again)["cached_tokens"], warm["cached_tokens"])

    @slow
    def test_07_a_cancelled_decision_tells_what_its_first_question_took_from_the_cache(self):
        """读概率的请求第一道题读到一半被取消：从缓存接上的照实记，没接上的记 0。"""
        line = "周五下午三点开家长会，请回复是否参加；本周六上午九点到十二点停水，请提前储水。"
        more = "另外，下周一起食堂改到二楼，菜单贴在门口，带饭的同事请用一楼的微波炉。"

        # 开头一样（第几号邮件）的接得上前一封留下的；后半截每封不一样，又长，读它要好几秒，来得及取消
        def mail(number: int, part: str) -> dict:
            text = f"第 {number} 号邮件。" + line * 300 + f"\n\n附言{part}：" + more * 1200
            return {"model": MODEL, "messages": [{"role": "user", "content": text}],
                    "questions": [{"id": "meeting", "question": "这封邮件说的是开会的事吗？"}]}

        def finished(body: dict) -> dict:
            before = self.metrics()
            st, obj, _ = self.e.post("/v1/decisions", body, timeout=600)
            self.assertEqual(st, 200, obj)
            got = self.newest(before)
            self.assertEqual((got["kind"], got["result"]), ("decide", "ok"), got)
            self.assertEqual(got["cached_tokens"], obj["usage"]["prompt_tokens_details"]["cached_tokens"], got)
            self.assertIs(got.get("cached_known"), True, got)
            return got

        def cancelled(body: dict, after: float) -> dict:
            before = self.metrics()
            c = self.e.conn(60)
            c.request("POST", "/v1/decisions", headers=self.e.headers(), body=json.dumps(body).encode("utf-8"))
            time.sleep(after)
            c.close()
            got = self.newest(before)
            self.assertEqual(got["kind"], "decide", got)
            self.assertEqual(got["result"], "cancelled", f"这条请求在取消之前自己做完了，这条测试的前提不成立：{got}")
            # 放掉请求时等并批答，有上限；这里引擎不忙，该等得到，等不到的（记 0、标成不准）在这儿现出来
            self.assertIs(got.get("cached_known"), True, got)
            self.assertLess(got["total_ms"], (after + 5) * 1000, got)
            return got

        seen, fresh = (100000 + secrets.randbelow(400000), 500000 + secrets.randbelow(400000))
        # 没见过的：做完的、取消的都是 0
        cold = finished(mail(seen, "甲"))
        self.assertEqual(cold["cached_tokens"], 0, cold)
        self.assertEqual(cancelled(mail(fresh, "甲"), min(1.5, cold["total_ms"] / 3000))["cached_tokens"], 0)
        # 开头见过的：做完的接上了；读到一半取消的记的是同一个数
        warm = finished(mail(seen, "乙"))
        self.assertGreater(warm["cached_tokens"], 0, f"开头一样的第二封没接上缓存，这条测试的前提不成立：{warm}")
        self.assertGreater(warm["total_ms"], 600, f"接上以后读得太快，来不及取消，这条测试的前提不成立：{warm}")
        hit = cancelled(mail(seen, "丙"), min(1.5, warm["total_ms"] / 3000))
        self.assertEqual(hit["cached_tokens"], warm["cached_tokens"], hit)
