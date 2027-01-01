"""契约测试（docs/contract.md）：只经 HTTP，不看引擎是用什么写的。

    LUOKE_ENGINE_BIN=rt/target/release/luoke-engine LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> \
        python3 -m unittest discover -s contract -v

对着 Python 对照版（luoke_engine/）跑时 LUOKE_ENGINE_BIN="<python> luoke_engine/server.py"；它没有的那几样（请求的上限、
落盘、草稿、图片等）对应的测试自己跳过。

测试按名字的顺序跑；一个类共用一个引擎进程。
"""
import base64
import concurrent.futures
import json
import re
import shutil
import os
import resource
import socket
import struct
import tempfile
import subprocess
import sys
import threading
import time
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402
from harness import MODEL  # noqa: E402

SCHEMA = {"type": "object",
          "properties": {"action": {"type": "string", "enum": ["reply", "archive", "ignore"]},
                         "suspicious": {"type": "boolean"},
                         "reason": {"type": "string", "maxLength": 60}},
          "required": ["action", "suspicious", "reason"], "additionalProperties": False}
MAIL = [{"role": "system", "content": harness.SYSTEM},
        {"role": "user", "content": "邮件：\n发件人：王老师 <wang@school.example>\n主题：周五家长会\n正文：周五下午三点开家长会，请回复是否参加。\n\n按要求输出 JSON。"}]


@unittest.skipUnless(harness.READY, harness.SKIP)
class Base(unittest.TestCase):
    extra: list = []
    load_model = True

    @classmethod
    def setUpClass(cls):
        cls.e = harness.Engine(extra=cls.extra)
        try:
            cls.e.wait_ready()
            if cls.load_model:
                st, obj, _ = cls.e.load()
                assert st == 200, (st, obj)
        except BaseException:
            cls.e.stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.e.stop()


class ProcessTest(unittest.TestCase):
    """§1 进程"""

    @unittest.skipUnless(harness.READY, harness.SKIP)
    def test_refuses_non_loopback_host(self):
        e = harness.Engine(host="0.0.0.0")
        try:
            code = e.proc.wait(60)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            e.stop()
        self.assertNotIn(code, (None, 0), "--host 0.0.0.0 应该退出，退出码非 0")

    @unittest.skipUnless(harness.READY, harness.SKIP)
    def test_refuses_a_port_out_of_range(self):
        for port in ("0", "65536"):
            e = harness.Engine(extra=["--port", port])       # 后给的算数
            try:
                code = e.proc.wait(30)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                e.stop()
            self.assertNotIn(code, (None, 0), f"--port {port} 应该退出，退出码非 0")


class AuthAndModelsTest(Base):
    """§2 鉴权、§3 模型"""
    load_model = False

    def test_01_no_key_or_wrong_key_is_401(self):
        for key in (None, "wrong", self.e.key + "x"):
            self.assertEqual(self.e.get("/v1/models", key=key)[0], 401)
            self.assertEqual(self.e.post("/v1/chat/completions", harness.payload(), key=key)[0], 401)
            self.assertEqual(self.e.post(f"/v1/models/{MODEL}/load", key=key)[0], 401)

    def test_02_models_lists_the_directory(self):
        st, obj, _ = self.e.get("/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual(obj["object"], "list")
        self.assertIn(MODEL, [m["id"] for m in obj["data"]])
        self.assertTrue(all(m["object"] == "model" for m in obj["data"]))

    def test_03_unknown_path_is_404(self):
        self.assertEqual(self.e.get("/v1/nothing")[0], 404)
        self.assertEqual(self.e.post("/v1/nothing")[0], 404)

    def test_04_chat_before_load_is_400(self):
        self.assertEqual(self.e.chat()[0], 400)

    def test_05_load_unknown_model_is_404(self):
        self.assertEqual(self.e.load("no-such-model")[0], 404)

    def test_06_unload_when_not_loaded_is_200(self):
        st, obj, _ = self.e.unload()
        self.assertEqual((st, obj.get("loaded")), (200, False))

    def test_07_load_blocks_until_usable_and_is_idempotent(self):
        st, obj, _ = self.e.load()
        self.assertEqual((st, obj.get("id"), obj.get("loaded")), (200, MODEL, True))
        self.assertEqual(self.e.chat(max_tokens=4)[0], 200)        # 答复回来就能用
        self.assertEqual(self.e.load()[0], 200)

    def test_08_unload_is_synchronous(self):
        st, obj, _ = self.e.unload()
        self.assertEqual((st, obj.get("loaded")), (200, False))
        self.assertEqual(self.e.chat(max_tokens=4)[0], 400)
        self.assertEqual(self.e.load()[0], 200)                    # 卸完马上能再加载
        self.assertEqual(self.e.chat(max_tokens=4)[0], 200)

    def test_09_a_short_name_means_the_listed_model(self):
        short = harness.SHORT.get(MODEL)
        if short is None:
            self.skipTest(f"{MODEL} 没有短名")
        st, obj, _ = self.e.unload(short)
        self.assertEqual((st, obj.get("id"), obj.get("loaded")), (200, MODEL, False))
        self.assertEqual(self.e.chat(max_tokens=4)[0], 400)        # 用短名卸的就是这个模型
        st, obj, _ = self.e.load(short)
        self.assertEqual((st, obj.get("id"), obj.get("loaded")), (200, MODEL, True))
        for name in (short, MODEL):
            st, obj = self.e.chat(model=name, max_tokens=4)
            self.assertEqual((st, obj.get("model")), (200, MODEL), name)
        st, obj, _ = self.e.post("/v1/decisions", {"model": short, "messages": [{"role": "user", "content": "1+1=2"}],
                                                   "questions": [{"id": "right", "question": "对吗？"}]})
        self.assertEqual(st, 200, obj)
        # 大小写不同的、别的名字不是短名；列表里只有目录名
        self.assertEqual(self.e.load(short.upper())[0], 404)
        self.assertNotIn(short, [m["id"] for m in self.e.get("/v1/models")[1]["data"]])


@unittest.skipUnless(harness.READY, harness.SKIP)
class LinkedModelTest(unittest.TestCase):
    """契约 §1：`M` 下的模型可以是指到别处的软链接；指不到模型的链接不算。"""

    def test_a_model_that_is_a_link_loads_and_answers(self):
        models = tempfile.mkdtemp(prefix="luoke-engine-contract-links-")
        os.symlink(os.path.join(harness.MODELS, MODEL), os.path.join(models, MODEL))
        os.symlink(os.path.join(models, "gone"), os.path.join(models, "dangling"))
        e = harness.Engine(extra=["--model-dir", models])
        try:
            e.wait_ready()
            st, obj, _ = e.get("/v1/models")
            self.assertEqual((st, [m["id"] for m in obj["data"]]), (200, [MODEL]))
            self.assertEqual(e.load("dangling")[0], 404)
            self.assertEqual(e.load()[0], 200)
            self.assertEqual(e.chat(max_tokens=4)[0], 200)
        finally:
            e.stop()
            shutil.rmtree(models)


class LimitsTest(Base):
    """§2 先验密钥再读请求体；请求的上限"""
    load_model = False

    def raw(self, data: bytes, wait: float = 5.0):
        """发一段原始字节，收到对端关掉（或者等了 wait 秒）为止。返回 (收到的, 用了几秒)。"""
        s = socket.create_connection(("127.0.0.1", self.e.port), timeout=wait)
        t0 = time.time()
        out = b""
        try:
            s.sendall(data)
            while True:
                b = s.recv(65536)
                if not b:
                    break
                out += b
        except (socket.timeout, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            s.close()
        return out, time.time() - t0

    @staticmethod
    def status_of(reply: bytes):
        parts = reply.split(b" ", 2)
        return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None

    def skip_on_reference(self):
        if self.e.get("/v1/status")[0] == 404:
            self.skipTest("对照实现没有这几条上限")

    def test_01_no_key_is_401_before_the_body_is_sent(self):
        # 只发头、不发请求体：引擎要是等请求体，这里就收不到答复
        for auth in ("", "Authorization: Bearer wrong\r\n"):
            for path in ("/v1/chat/completions", f"/v1/models/{MODEL}/load", "/v1/decisions"):
                out, secs = self.raw(f"POST {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\n"
                                     f"Content-Length: {200 << 20}\r\n\r\n".encode())
                self.assertEqual(self.status_of(out), 401, out[:300])
                self.assertEqual(json.loads(out.split(b"\r\n\r\n", 1)[1]), {"error": {"message": "unauthorized"}})
                self.assertLess(secs, 3)

    def test_02_idle_connections_do_not_block_requests(self):
        self.skip_on_reference()
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < 1024:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(1024, hard), hard))      # 只改测试进程自己
        n = min(600, resource.getrlimit(resource.RLIMIT_NOFILE)[0] - 100)
        idle = []
        try:
            for _ in range(n):
                idle.append(socket.create_connection(("127.0.0.1", self.e.port), timeout=10))
            self.assertEqual(self.e.get("/v1/models", timeout=30)[0], 200, f"开着 {n} 条空连接")
            self.assertEqual(self.e.post("/v1/chat/completions", {"model": "no-such-model", "messages": [{"role": "user", "content": "x"}]},
                                         timeout=30)[0], 400)
        finally:
            for s in idle:
                s.close()

    def test_03_body_limits(self):
        self.skip_on_reference()
        auth = f"Authorization: Bearer {self.e.key}\r\n"
        mb = 1 << 20
        # 对话能带图片，上限 64 MB；别的接口 8 MB
        out, secs = self.raw(f"POST /v1/chat/completions HTTP/1.1\r\n{auth}Content-Length: {64 * mb + 1}\r\n\r\n".encode())
        self.assertEqual(self.status_of(out), 413, out[:300])
        self.assertLess(secs, 3)
        out, secs = self.raw(f"POST /v1/decisions HTTP/1.1\r\n{auth}Content-Length: {8 * mb + 1}\r\n\r\n".encode())
        self.assertEqual(self.status_of(out), 413, out[:300])
        self.assertLess(secs, 3)
        # 正好 64 MB 收：验过密钥回 100 Continue，等请求体
        s = socket.create_connection(("127.0.0.1", self.e.port), timeout=5)
        s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\n{auth}Content-Length: {64 * mb}\r\nExpect: 100-continue\r\n\r\n".encode())
        self.assertTrue(s.recv(64).startswith(b"HTTP/1.1 100 Continue"))
        s.close()
        # 没密钥不回 100 Continue
        out, _ = self.raw(f"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {mb}\r\nExpect: 100-continue\r\n\r\n".encode())
        self.assertEqual(self.status_of(out), 401, out[:300])
        self.assertNotIn(b"100 Continue", out)
        # 登录的请求体最多 4 KB
        out, _ = self.raw(f"POST /admin/api/login HTTP/1.1\r\nContent-Length: {4096 + 1}\r\n\r\n".encode())
        self.assertEqual(self.status_of(out), 413, out[:300])
        body = json.dumps({"api_key": "wrong", "pad": ""}).encode()
        body = body[:-2] + b"a" * (4096 - len(body)) + b'"}'
        self.assertEqual(len(body), 4096)
        self.assertEqual(self.e.post("/admin/api/login", body, key=None)[0], 401)

    @harness.slow
    def test_04_idle_connection_is_closed(self):
        self.skip_on_reference()
        out, secs = self.raw(b"", wait=30)
        self.assertEqual(out, b"")
        self.assertGreater(secs, 5)
        self.assertLess(secs, 20, "连上 10 秒不发完请求头要关掉")


class ChatTest(Base):
    """§4 对话"""

    def test_01_non_stream_shape(self):
        st, obj = self.e.chat()
        self.assertEqual(st, 200)
        self.assertEqual(obj["object"], "chat.completion")
        self.assertEqual(obj["model"], MODEL)
        ch = obj["choices"][0]
        self.assertEqual(ch["message"]["role"], "assistant")
        self.assertTrue(ch["message"]["content"].strip())
        self.assertIn(ch["finish_reason"], ("stop", "length"))
        u = obj["usage"]
        self.assertGreater(u["prompt_tokens"], 0)
        self.assertGreater(u["completion_tokens"], 0)
        self.assertEqual(u["total_tokens"], u["prompt_tokens"] + u["completion_tokens"])
        self.assertIn("cached_tokens", u["prompt_tokens_details"])

    def test_02_stream_shape(self):
        s = self.e.stream(stream_options={"include_usage": True})
        self.assertEqual(s["status"], 200)
        self.assertTrue(s["content_type"].startswith("text/event-stream"))
        self.assertTrue(s["done"], "要以 [DONE] 结束")
        first = s["chunks"][0]
        self.assertEqual(first["object"], "chat.completion.chunk")
        self.assertEqual(first["choices"][0]["delta"], {"role": "assistant", "content": ""})
        self.assertIn(s["finish"], ("stop", "length"))
        self.assertTrue(s["content"].strip())
        last = s["chunks"][-1]
        self.assertEqual(last["choices"], [])
        self.assertEqual(last["usage"]["total_tokens"], last["usage"]["prompt_tokens"] + last["usage"]["completion_tokens"])
        ids = {c["id"] for c in s["chunks"]}
        self.assertEqual(len(ids), 1)

    def test_03_stream_without_usage_has_no_usage_chunk(self):
        s = self.e.stream()
        self.assertIsNone(s["usage"])
        self.assertTrue(s["done"])

    def test_04_temperature_zero_is_deterministic_and_stream_matches(self):
        a = self.e.chat()[1]["choices"][0]["message"]["content"]
        b = self.e.chat()[1]["choices"][0]["message"]["content"]
        self.assertEqual(a, b)
        self.assertEqual(self.e.stream()["content"], a)

    def test_05_max_tokens_gives_length(self):
        st, obj = self.e.chat(max_tokens=5, messages=[{"role": "user", "content": "从一数到一百，用中文数字，逗号隔开。"}])
        self.assertEqual(st, 200)
        self.assertEqual(obj["choices"][0]["finish_reason"], "length")
        self.assertEqual(obj["usage"]["completion_tokens"], 5)
        st, obj = self.e.chat(max_completion_tokens=5, max_tokens=None, messages=[{"role": "user", "content": "从一数到一百，用中文数字，逗号隔开。"}])
        self.assertEqual(obj["usage"]["completion_tokens"], 5)

    def test_06_stop_string(self):
        msgs = [{"role": "user", "content": "原样输出这一行，不要别的：甲,乙,丙,丁"}]
        full = self.e.chat(messages=msgs)[1]["choices"][0]["message"]["content"]
        self.assertIn("丙", full, "模型没按要求输出，这条测不了停止词")
        st, obj = self.e.chat(messages=msgs, stop=["丙"])
        got = obj["choices"][0]["message"]["content"]
        self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
        self.assertTrue(got.endswith("丙"), got)
        self.assertNotIn("丁", got)
        self.assertEqual(self.e.chat(messages=msgs, stop="丙")[1]["choices"][0]["message"]["content"], got)

    def test_07_json_schema_constrains_output(self):
        st, obj = self.e.chat(messages=MAIL, max_tokens=200,
                              response_format={"type": "json_schema", "json_schema": {"name": "triage", "strict": True, "schema": SCHEMA}})
        self.assertEqual(st, 200)
        self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
        out = json.loads(obj["choices"][0]["message"]["content"])
        self.assertEqual(sorted(out), ["action", "reason", "suspicious"])
        self.assertIn(out["action"], SCHEMA["properties"]["action"]["enum"])
        self.assertIsInstance(out["suspicious"], bool)
        self.assertIsInstance(out["reason"], str)

    def test_08_json_schema_streamed_equals_non_streamed(self):
        # 不带系统提示：带了的话第二遍会拿第一遍的答复当草稿（§6，默认开），不保证逐字一样，比不出流式和非流式
        rf = {"type": "json_schema", "json_schema": {"name": "triage", "strict": True, "schema": SCHEMA}}
        a = self.e.chat(messages=MAIL[1:], max_tokens=200, response_format=rf)[1]["choices"][0]["message"]["content"]
        self.assertEqual(self.e.stream(messages=MAIL[1:], max_tokens=200, response_format=rf)["content"], a)

    def test_09_json_object(self):
        st, obj = self.e.chat(messages=MAIL, max_tokens=200, response_format={"type": "json_object"})
        self.assertEqual(st, 200)
        if obj["choices"][0]["finish_reason"] == "stop":
            json.loads(obj["choices"][0]["message"]["content"])

    def test_10_thinking_off_has_no_reasoning(self):
        st, obj = self.e.chat()
        msg = obj["choices"][0]["message"]
        self.assertFalse(msg.get("reasoning_content"))
        self.assertNotIn("<think>", msg["content"])
        self.assertNotIn("</think>", msg["content"])

    def test_11_text_parts_are_joined(self):
        a = self.e.chat(messages=[{"role": "user", "content": "用一句话介绍杭州。"}])[1]["choices"][0]["message"]["content"]
        b = self.e.chat(messages=[{"role": "user", "content": [{"type": "text", "text": "用一句话"}, {"type": "text", "text": "介绍杭州。"}]}])[1]
        self.assertEqual(b["choices"][0]["message"]["content"], a)

    def test_12_bad_requests_are_400(self):
        self.assertEqual(self.e.post("/v1/chat/completions", b"{not json")[0], 400)
        self.assertEqual(self.e.chat(messages=[])[0], 400)
        self.assertEqual(self.e.chat(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])[0], 400)
        self.assertEqual(self.e.chat(model="no-such-model")[0], 400)
        self.assertEqual(self.e.chat(response_format={"type": "json_schema", "json_schema": {"schema": {"type": "no-such-type"}}})[0], 400)
        self.assertEqual(self.e.chat(max_tokens=4)[0], 200)        # 坏请求以后还能用

    def test_13_unknown_fields_and_seed_are_ignored(self):
        a = self.e.chat()[1]["choices"][0]["message"]["content"]
        st, obj = self.e.chat(seed=7, no_such_field={"x": 1})
        self.assertEqual((st, obj["choices"][0]["message"]["content"]), (200, a))

    def test_14_frequency_penalty_makes_repeats_rarer(self):
        msgs = [{"role": "user", "content": "把“哈”字连着写四十遍，中间不要加别的字，也不要解释。"}]
        plain = self.e.chat(messages=msgs, max_tokens=40)[1]["choices"][0]["message"]["content"]
        if plain.count("哈") < 20:
            self.skipTest("这个模型不照着重复，比不出来")
        st, obj = self.e.chat(messages=msgs, max_tokens=40, frequency_penalty=2.0)
        self.assertEqual(st, 200, obj)
        got = obj["choices"][0]["message"]["content"]
        # 比连着的最长一串，不比总数：带惩罚的答复可能断开以后换个写法接着写到 max_tokens，总数反而多
        def run(text):
            return max((len(m) for m in re.findall("哈+", text)), default=0)
        self.assertLess(run(got), run(plain), f"带 frequency_penalty 的答复连着重复得一样长：{got!r}")
        self.assertEqual(self.e.chat(frequency_penalty="2")[0], 400)

    def test_15_log_line_has_the_counts_and_no_text(self):
        """§1：每条对话请求结束时日志一行，有出了几个 token（out=）和其中只出空白的几个（blank=），没有请求和答复的文字。"""
        def lines():
            return [ln for ln in self.e.tail(200).splitlines() if re.search(r"\bout=\d+", ln)]
        before = len(lines())
        st, obj = self.e.chat(messages=MAIL, max_tokens=200,
                              response_format={"type": "json_schema", "json_schema": {"name": "triage", "strict": True, "schema": SCHEMA}})
        self.assertEqual(st, 200, obj)
        t0 = time.time()
        while len(lines()) <= before and time.time() - t0 < 5:
            time.sleep(0.1)
        if not lines():
            self.skipTest("这个实现的日志里没有 out= 那一行")
        self.assertGreater(len(lines()), before, "这条请求结束时日志里要有一行")
        line = lines()[-1]
        blank = re.search(r"\bblank=(\d+)", line)
        self.assertIsNotNone(blank, f"日志行里没有 blank=：{line}")
        self.assertLessEqual(int(blank.group(1)), int(re.search(r"\bout=(\d+)", line).group(1)))
        log = self.e.tail(400)
        self.assertNotIn("家长会", log, "请求的文字不进日志")
        reason = json.loads(obj["choices"][0]["message"]["content"])["reason"]
        if len(reason) >= 4:
            self.assertNotIn(reason, log, "答复的文字不进日志")


class ThinkingDefaultTest(Base):
    def test_01_without_enable_thinking_a_thinking_model_thinks(self):
        # 契约 §4：调用方没给 enable_thinking 时，会思考的模型当它是 true（和 mlx-lm 一样），不管模型自己的模板没给时怎么写。
        # harness.payload 默认给每条请求都写明这个键，所以「没给」的三种写法这里自己拼：整个 chat_template_kwargs 不带、带个空的、只带别的键。
        def prompt_tokens(body):
            st, obj, _ = self.e.post("/v1/chat/completions", body)
            self.assertEqual(st, 200, obj)
            return obj["usage"]["prompt_tokens"]
        base = harness.payload(max_tokens=1)
        on = prompt_tokens(dict(base, chat_template_kwargs={"enable_thinking": True}))
        off = prompt_tokens(dict(base, chat_template_kwargs={"enable_thinking": False}))
        self.assertNotEqual(on, off, "这个模型的模板不看 enable_thinking，这条测不出东西")
        absent = {k: v for k, v in base.items() if k != "chat_template_kwargs"}
        self.assertNotIn("chat_template_kwargs", absent)
        for name, body in (("不带 chat_template_kwargs", absent), ("空的", dict(base, chat_template_kwargs={})),
                           ("只带别的键", dict(base, chat_template_kwargs={"unused_key": 1}))):
            self.assertNotIn("enable_thinking", body.get("chat_template_kwargs", {}))
            self.assertEqual(prompt_tokens(body), on, name)


class CancelTest(Base):
    """§4 取消：对端关掉连接。一次只跑一条，这样没停的话下一条要等它跑完"""
    extra = ["--max-concurrent-requests", "1"]

    @harness.slow
    def test_closing_the_connection_stops_the_request(self):
        long = [{"role": "user", "content": "写一篇两千字的文章，介绍杭州的历史。"}]
        t0 = time.time()
        full = self.e.stream(messages=long, max_tokens=400)
        full_secs = time.time() - t0
        self.assertEqual(full["finish"], "length", "这条要跑满 400 个 token 才能比")
        c = self.e.conn()
        c.request("POST", "/v1/chat/completions", body=json.dumps(harness.payload(stream=True, messages=long, max_tokens=400)).encode(),
                  headers=self.e.headers())
        r = c.getresponse()
        seen = 0
        while seen < 6:
            if r.readline().startswith(b"data: "):
                seen += 1
        r.close()       # 流式答复不带长度，套接字在答复手里：关它就是断开
        c.close()
        t0 = time.time()
        st, obj = self.e.chat(max_tokens=8)
        secs = time.time() - t0
        self.assertEqual(st, 200)
        self.assertLess(secs, max(3.0, full_secs / 2), f"取消以后下一条等了 {secs:.1f}s（整条要 {full_secs:.1f}s），像是没停")

    @harness.slow
    def test_closing_the_connection_while_the_prompt_is_read_stops_the_request(self):
        # 提示词长到要读好几秒，只出一个 token：用时几乎都在读提示词上
        def long(mark):
            mails = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, 600))
            return [{"role": "user", "content": mark + mails + "一共多少封？"}]

        t0 = time.time()
        st, obj = self.e.chat(messages=long("甲"), max_tokens=1)
        full_secs = time.time() - t0
        self.assertEqual(st, 200, obj)
        for mark, stream in (("乙", False), ("丙", True)):
            with self.subTest(stream=stream):
                # 开头换一个字：前缀缓存接不上，要从头读。发完请求不收答复，1 秒以后关连接
                c = self.e.conn()
                c.request("POST", "/v1/chat/completions", body=json.dumps(harness.payload(stream=stream, messages=long(mark), max_tokens=1)).encode(),
                          headers=self.e.headers())
                time.sleep(1.0)
                c.close()
                t0 = time.time()
                st, obj = self.e.chat(max_tokens=8)
                secs = time.time() - t0
                self.assertEqual(st, 200, obj)
                self.assertLess(secs, max(3.0, full_secs / 2), f"读提示词当中取消以后下一条等了 {secs:.1f}s（整条要 {full_secs:.1f}s），像是没停")


class ConcurrencyTest(Base):
    """§5 同时来几条请求"""

    PROMPTS = ["用一句话介绍杭州。", "用一句话介绍苏州。", "用一句话介绍成都。", "用一句话介绍西安。"]

    def single_and_together(self, engine):
        """四条一条一条问、再一起问，各自的答复"""
        msgs = [[{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": p}] for p in self.PROMPTS]
        single = [engine.chat(messages=m)[1]["choices"][0]["message"]["content"] for m in msgs]
        got = [None] * len(msgs)

        def run(i):
            st, obj = engine.chat(messages=msgs[i])
            got[i] = obj["choices"][0]["message"]["content"] if st == 200 else f"status {st}"

        ts = [threading.Thread(target=run, args=(i,)) for i in range(len(msgs))]
        [t.start() for t in ts]
        [t.join(300) for t in ts]
        for g in got:
            self.assertTrue(g and not g.startswith("status "), g)
        return single, got

    def test_batched_answers_match_single_answers(self):
        single, got = self.single_and_together(self.e)
        # Qwen4 并批的答复开头几个字以后就和单独来时分开（契约 §5）：只核每条都答出来了
        if "qwen4" in harness.MODEL.lower():
            return
        # 批着跑和单条跑用同一套算法，但不保证逐字一样（契约 §5）：核的是每条都答出来了、开头一样、多数整条一样
        for g, s in zip(got, single):
            self.assertEqual(g[:6], s[:6])
        same = sum(g == s for g, s in zip(got, single))
        self.assertGreaterEqual(same, len(single) // 2, f"{same}/{len(single)} 条和单条跑一样：{got} | {single}")

    @harness.slow
    def test_qwen4_without_batching_answers_as_alone(self):
        if "qwen4" not in harness.MODEL.lower():
            self.skipTest("只有 Qwen4 看 --no-qwen4-batching")
        off = harness.Engine(extra=["--no-qwen4-batching"])
        try:
            off.wait_ready()
            self.assertEqual(off.load()[0], 200)
            single, got = self.single_and_together(off)
        finally:
            off.stop()
        # 不并批时几条轮流各走一步，每条和单独来时相同（契约 §5）
        self.assertEqual(got, single)

    def test_one_bad_request_does_not_break_the_others(self):
        ok = [None]

        def good():
            ok[0] = self.e.chat(max_tokens=64)[0]

        t = threading.Thread(target=good)
        t.start()
        self.assertEqual(self.e.chat(messages=[])[0], 400)
        t.join(300)
        self.assertEqual(ok[0], 200)


class PrefixCacheTest(Base):
    """§6 前缀缓存"""

    def test_second_request_reuses_the_system_prompt(self):
        a = self.e.chat(messages=[{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": "用一句话介绍南京。"}])[1]
        b = self.e.chat(messages=[{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": "用一句话介绍武汉。"}])[1]
        self.assertGreater(b["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertLess(b["usage"]["prompt_tokens_details"]["cached_tokens"], b["usage"]["prompt_tokens"])
        self.assertTrue(a["choices"][0]["message"]["content"])

    def test_decisions_share_the_system_prompt_state_with_chat(self):
        """§6、§8：读概率和对话共用系统提示结束处的那一份，谁在前都接得上"""
        def decide(system, user):
            st, obj, _ = self.e.post("/v1/decisions", {"model": MODEL, "questions": DecisionsTest.QUESTIONS,
                                                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            if st == 404:
                self.skipTest("这个引擎没有读概率的接口")
            self.assertEqual(st, 200, obj)
            return obj["usage"]["prompt_tokens_details"]["cached_tokens"], obj["usage"]["prompt_tokens"]

        def chat(system, user):
            st, obj = self.e.chat(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=4)
            self.assertEqual(st, 200, obj)
            return obj["usage"]["prompt_tokens_details"]["cached_tokens"]

        # 读概率在前：换了用户消息的第二条从系统提示结束处接，对话也接这一份
        first = "这一组先读概率。" + harness.SYSTEM
        self.assertEqual(decide(first, "邮件：周五下午三点开家长会，请回复是否参加。")[0], 0)
        cached, total = decide(first, "邮件：您的快递已到驿站，请凭取件码取件。")
        self.assertGreater(cached, 0)
        self.assertLess(cached, total)
        self.assertEqual(chat(first, "用一句话介绍南京。"), cached)
        # 对话在前
        second = "这一组先对话。" + harness.SYSTEM
        self.assertEqual(chat(second, "用一句话介绍武汉。"), 0)
        cached = decide(second, "邮件：周五下午三点开家长会，请回复是否参加。")[0]
        self.assertGreater(cached, 0)
        self.assertEqual(chat(second, "用一句话介绍杭州。"), cached)


class NoPrefixCacheTest(Base):
    """§6：关掉缓存答案一样"""
    extra = ["--prefix-cache-mb", "0"]

    def test_answers_equal_with_cache_off(self):
        msgs = [{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": "用一句话介绍武汉。"}]
        off = [self.e.chat(messages=msgs)[1] for _ in range(2)]
        self.assertEqual(off[1]["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        on = harness.Engine()
        try:
            on.wait_ready()
            self.assertEqual(on.load()[0], 200)
            on.chat(messages=[{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": "用一句话介绍南京。"}])
            got = on.chat(messages=msgs)[1]
        finally:
            on.stop()
        self.assertGreater(got["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(got["choices"][0]["message"]["content"], off[0]["choices"][0]["message"]["content"])
        self.assertEqual(off[0]["choices"][0]["message"]["content"], off[1]["choices"][0]["message"]["content"])

    def test_decisions_equal_with_cache_off(self):
        """§6、§8：读概率从缓存接上和从头算，概率一样"""
        def body(user):
            return {"model": MODEL, "questions": DecisionsTest.QUESTIONS,
                    "messages": [{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": user}]}
        parcel = "邮件：\n发件人：快递驿站\n主题：取件通知\n正文：您的快递已到驿站，请凭取件码取件。"
        st, off, _ = self.e.post("/v1/decisions", body(parcel))
        if st == 404:
            self.skipTest("这个引擎没有读概率的接口")
        self.assertEqual(st, 200, off)
        self.assertEqual(off["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        on = harness.Engine()
        try:
            on.wait_ready()
            self.assertEqual(on.load()[0], 200)
            self.assertEqual(on.post("/v1/decisions", body(MAIL[1]["content"]))[0], 200)     # 留下系统提示结束处的那一份
            st, got, _ = on.post("/v1/decisions", body(parcel))
        finally:
            on.stop()
        self.assertEqual(st, 200, got)
        self.assertGreater(got["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(got["answers"], off["answers"])


class PrefixSnapshotsTest(Base):
    """§6「多存几处」（--prefix-snapshots）：一轮一轮的工具调用从上一条的提示词结束处接上，开、关缓存答案一样"""
    extra = ["--prefix-snapshots"]
    TOOLS = [{"type": "function", "function": {"name": "read_mail", "description": "读一封邮件的全文。",
                                               "parameters": {"type": "object", "properties": {"id": {"type": "string"}},
                                                              "required": ["id"]}}}]
    RESULTS = ["发件人：王老师\n主题：周五家长会\n正文：周五下午三点开家长会，请回复是否参加。",
               "发件人：物业\n主题：停水通知\n正文：本周六上午九点到十二点停水，请提前储水。"]

    def rounds(self) -> list:
        """用户问一次，之后每条多一次调用和结果：三条请求的消息"""
        msgs = [{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": "看看 m1、m2 两封邮件要不要我回复。"}]
        out = [list(msgs)]
        for i, text in enumerate(self.RESULTS):
            msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {
                         "name": "read_mail", "arguments": json.dumps({"id": f"m{i + 1}"})}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": text}]
            out.append(list(msgs))
        return out

    def ask(self, engine, msgs):
        st, obj = engine.chat(messages=msgs, tools=self.TOOLS, max_tokens=16)
        self.assertEqual(st, 200, obj)
        m = obj["choices"][0]["message"]
        # 工具调用的 id 每次随机，比内容、函数名和参数
        said = (m.get("content"), [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []])
        return obj["usage"]["prompt_tokens_details"]["cached_tokens"], obj["usage"]["prompt_tokens"], said

    def test_tool_rounds_resume_where_the_last_prompt_ended(self):
        got = [self.ask(self.e, m) for m in self.rounds()]
        # 第二条、第三条都从上一条的提示词结束处接：只重读新加的调用和结果（加上生成提示那几个 token）。
        # 缓存按块存的实现从结束处往前的整块边界接，一块不超过 32 个 token
        for (cached, total, _), (_, before, _) in zip(got[1:], got):
            self.assertGreater(cached, 0)
            self.assertLess(total - cached, total - before + 8 + 32, (cached, total, before))
        off = harness.Engine(extra=["--prefix-snapshots", "--prefix-cache-mb", "0"])
        try:
            off.wait_ready()
            self.assertEqual(off.load()[0], 200)
            cold = [self.ask(off, m) for m in self.rounds()]
        finally:
            off.stop()
        self.assertEqual([c[0] for c in cold], [0, 0, 0])
        self.assertEqual([g[2] for g in got], [c[2] for c in cold])


class ContextLimitTest(Base):
    """§4：上下文的上限（--max-context-tokens、max_context_tokens）和 truncation"""
    extra = ["--max-context-tokens", "400"]

    @staticmethod
    def talk(turns):
        msgs = [{"role": "system", "content": harness.SYSTEM}]
        for i in range(turns):
            msgs.append({"role": "user", "content": f"第 {i} 个问题：请用一句话介绍编号是 {i} 的那座城市，说说它的气候、河流和有名的桥。"})
            msgs.append({"role": "assistant", "content": f"编号 {i} 的城市四季分明，有一条大河穿城而过，河上最有名的是一座石桥。"})
        msgs.append({"role": "user", "content": "只回答一个字：好。"})
        return msgs

    def test_short_prompts_are_untouched(self):
        st, got = self.e.chat(messages=self.talk(1), max_tokens=4)
        self.assertEqual(st, 200)
        self.assertNotIn("dropped_messages", got["usage"])

    def test_over_the_limit_is_an_error_unless_truncation_is_auto(self):
        st, got = self.e.chat(messages=self.talk(30), max_tokens=4)
        self.assertEqual(st, 400)
        self.assertEqual(got["error"]["code"], "context_length_exceeded")
        st, got = self.e.chat(messages=self.talk(30), max_tokens=4, truncation="auto")
        self.assertEqual(st, 200)
        self.assertGreater(got["usage"]["dropped_messages"], 0)
        self.assertEqual(got["usage"]["dropped_messages"] % 2, 0, "整轮整轮地丢")
        self.assertLessEqual(got["usage"]["prompt_tokens"], 400)
        self.assertGreater(got["usage"]["prompt_tokens"], 200)

    def test_request_can_only_lower_the_limit(self):
        """请求里的 max_context_tokens 抬不高、也关不掉启动时定的上限"""
        for value in (100000, 0):
            st, got = self.e.chat(messages=self.talk(30), max_tokens=4, max_context_tokens=value)
            self.assertEqual(st, 400, value)
            self.assertEqual(got["error"]["code"], "context_length_exceeded")
            st, got = self.e.chat(messages=self.talk(30), max_tokens=4, max_context_tokens=value, truncation="auto")
            self.assertEqual(st, 200, value)
            self.assertLessEqual(got["usage"]["prompt_tokens"], 400)
        st, got = self.e.chat(messages=self.talk(30), max_tokens=4, max_context_tokens=300, truncation="auto")
        self.assertEqual(st, 200)
        self.assertLessEqual(got["usage"]["prompt_tokens"], 300, "更小的照请求的")

    def test_bad_request_limits_are_rejected(self):
        for value in (-5, True, "2048", 12.5):
            st, got = self.e.chat(messages=self.talk(1), max_tokens=4, max_context_tokens=value)
            self.assertEqual(st, 400, value)
            self.assertEqual(got["error"]["code"], "invalid_max_context_tokens")
            self.assertEqual(got["error"]["type"], "invalid_request_error")


class ContextLimitFromRequestTest(Base):
    """§4：启动时没定上限，用请求里的 max_context_tokens"""
    talk = staticmethod(ContextLimitTest.talk)

    @harness.slow
    def test_request_sets_the_limit_when_the_server_has_none(self):
        st, got = self.e.chat(messages=self.talk(30), max_tokens=4)
        self.assertEqual(st, 200)
        self.assertNotIn("dropped_messages", got["usage"])
        st, got = self.e.chat(messages=self.talk(30), max_tokens=4, max_context_tokens=400)
        self.assertEqual(st, 400)
        self.assertEqual(got["error"]["code"], "context_length_exceeded")
        st, got = self.e.chat(messages=self.talk(3), max_tokens=4, max_context_tokens=40, truncation="auto")
        self.assertEqual(st, 400, "只留系统提示和最后一轮也放不下")
        self.assertEqual(got["error"]["code"], "context_length_exceeded")

    def test_following_turns_reuse_the_cache_after_trimming(self):
        """裁过以后对话接着往下走：切口隔一块（上限的四分之一）才挪一次，不挪的那几轮接得上前缀缓存。"""
        msgs = self.talk(40)
        reused = 0
        for i in range(3):
            st, got = self.e.chat(messages=msgs, max_tokens=8, truncation="auto", max_context_tokens=1200)
            self.assertEqual(st, 200)
            usage = got["usage"]
            self.assertGreater(usage["dropped_messages"], 0)
            self.assertLessEqual(usage["prompt_tokens"], 1200)
            if i > 0 and usage["prompt_tokens_details"]["cached_tokens"] > usage["prompt_tokens"] // 2:
                reused += 1
            msgs = msgs + [{"role": "assistant", "content": got["choices"][0]["message"]["content"] or "好"},
                           {"role": "user", "content": f"再回答一个字：行。（第 {i} 次）"}]
        self.assertGreaterEqual(reused, 1, "三轮只长几十个 token，切口最多挪一次")


@unittest.skipUnless(harness.READY, harness.SKIP)
class PrefixDiskTest(unittest.TestCase):
    """§6：前缀缓存落盘（--prefix-disk-mb）。重起以后第一条请求就接得上系统提示，答案和冷算的一样。"""

    MSGS = [{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": "用一句话介绍武汉。"}]

    def run_once(self, extra, base=None, keep=False, before_chat=None):
        """起一个引擎，发一条，停掉。返回（答复，/v1/status 里这个模型的那一项，base-path）。
        before_chat(base-path) 在加载模型以后、发请求之前调。"""
        e = harness.Engine(extra=extra, base=base, keep_base=keep)
        try:
            e.wait_ready()
            if e.get("/v1/status")[0] == 404:
                self.skipTest("对照实现没有前缀缓存落盘")
            self.assertEqual(e.load()[0], 200)
            if before_chat:
                before_chat(e.base)
            st, obj = e.chat(messages=self.MSGS)
            self.assertEqual(st, 200, obj)
            model = next(m for m in e.get("/v1/status")[1]["models"] if m["id"] == MODEL)
            return obj, model, e.base
        finally:
            e.stop()

    def files(self, base):
        out = []
        for root, _, names in os.walk(os.path.join(base, "prefix-cache")):
            out += [os.path.join(root, n) for n in names]
        return out

    def test_01_restart_reuses_the_system_prompt_and_answers_the_same(self):
        on = ["--prefix-disk-mb", "512"]
        cold, model, base = self.run_once(on, keep=True)
        try:
            self.assertEqual(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            # 停下以前写没写由实现定（契约 §6），这里只核上限；停下以后磁盘上要有
            self.assertEqual(model["prefix_disk"]["limit_bytes"], 512 << 20)
            # 只有自己读得了；磁盘上没有系统提示的文字
            root = os.path.join(base, "prefix-cache")
            self.assertEqual(os.stat(root).st_mode & 0o777, 0o700)
            files = self.files(base)
            self.assertGreater(len(files), 0)
            for f in files:
                self.assertEqual(os.stat(f).st_mode & 0o777, 0o600, f)
                self.assertEqual(os.stat(os.path.dirname(f)).st_mode & 0o777, 0o700)
                with open(f, "rb") as fh:
                    data = fh.read()
                self.assertNotIn("邮件分拣助手".encode("utf-8"), data)
                self.assertNotIn("邮件分拣助手".encode("utf-16-le"), data)

            # 重起，同一个 base-path：第一条就接上了系统提示，答复逐字相同
            warm, model, _ = self.run_once(on, base=base, keep=True)
            cached = warm["usage"]["prompt_tokens_details"]["cached_tokens"]
            self.assertGreater(cached, 0)
            self.assertLess(cached, warm["usage"]["prompt_tokens"])
            self.assertEqual(warm["choices"][0]["message"]["content"], cold["choices"][0]["message"]["content"])
            self.assertEqual(warm["usage"]["prompt_tokens"], cold["usage"]["prompt_tokens"])
            self.assertGreater(model["prefix_disk"]["entries"], 0)
            self.assertGreater(model["prefix_disk"]["bytes"], 0)

            # 磁盘上的都坏了（截短）：当没有，照样答对，坏的删掉、停下以后重新存了
            arrays = [f for f in self.files(base) if f.endswith(".safetensors")]
            size = sum(os.path.getsize(f) for f in arrays)
            for name in arrays:
                with open(name, "r+b") as f:
                    f.truncate(os.path.getsize(name) // 2)
            again, model, _ = self.run_once(on, base=base, keep=True)
            self.assertEqual(again["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertEqual(again["choices"][0]["message"]["content"], cold["choices"][0]["message"]["content"])
            arrays = [f for f in self.files(base) if f.endswith(".safetensors")]
            self.assertGreater(sum(os.path.getsize(f) for f in arrays), size * 0.99)

            # 关着再起（`--prefix-disk-mb 0`）：不接、状态里没有这一项，上一次留下的清掉
            off, model, _ = self.run_once(["--prefix-disk-mb", "0"], base=base, keep=True)
            self.assertEqual(off["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertEqual(off["choices"][0]["message"]["content"], cold["choices"][0]["message"]["content"])
            self.assertNotIn("prefix_disk", model)
            self.assertEqual(self.files(base), [])
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def model_dir(self, base):
        """prefix-cache 下这个模型的那一层目录（加载时建的，只有一个）。"""
        root = os.path.join(base, "prefix-cache")
        names = os.listdir(root)
        self.assertEqual(len(names), 1, names)
        return os.path.join(root, names[0])

    def log(self, base):
        with open(os.path.join(base, "engine.log"), encoding="utf-8", errors="replace") as f:
            return f.read()

    def test_03_models_no_longer_in_the_model_dir_are_removed_at_start(self):
        on = ["--prefix-disk-mb", "512"]
        cold, _, base = self.run_once(on, keep=True)
        outside = tempfile.mkdtemp(prefix="luoke-engine-contract-outside-")
        try:
            # 换过模型、改过模型目录名留下的：一个目录（里面有个指到外面的链接）、一个指到外面的链接
            root = os.path.join(base, "prefix-cache")
            with open(os.path.join(outside, "keep.txt"), "w") as f:
                f.write("keep")
            old = os.path.join(root, "renamed-model-0123456789ab")
            os.mkdir(old, 0o700)
            with open(os.path.join(old, "a" * 64 + ".json"), "w") as f:
                f.write("{}")
            os.symlink(outside, os.path.join(old, "link"))
            os.symlink(outside, os.path.join(root, "linked-model-ba9876543210"))
            warm, model, _ = self.run_once(on, base=base, keep=True)
            # 别的都没了，外面的原样在；现有模型的那份还在、照样接得上
            self.assertEqual(len(os.listdir(root)), 1, os.listdir(root))
            with open(os.path.join(outside, "keep.txt")) as f:
                self.assertEqual(f.read(), "keep")
            self.assertGreater(warm["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertEqual(warm["choices"][0]["message"]["content"], cold["choices"][0]["message"]["content"])
            self.assertGreater(model["prefix_disk"]["entries"], 0)
            self.assertIn("prefix disk: removed 2 leftovers of models no longer in the model directory", self.log(base))
        finally:
            shutil.rmtree(base, ignore_errors=True)
            shutil.rmtree(outside, ignore_errors=True)

    def test_04_a_save_that_fails_is_logged_and_the_request_still_answers(self):
        want = self.run_once(["--prefix-disk-mb", "0"])[0]          # 不落盘时的答复，拿来比
        on = ["--prefix-disk-mb", "512"]

        def removed(b):
            shutil.rmtree(self.model_dir(b))

        def read_only(b):
            os.chmod(self.model_dir(b), 0o500)

        for name, spoil in (("模型那层目录被删掉", removed), ("模型那层目录只读", read_only)):
            with self.subTest(name):
                base = tempfile.mkdtemp(prefix="luoke-engine-contract-")
                try:
                    obj, model, _ = self.run_once(on, base=base, keep=True, before_chat=spoil)
                    self.assertEqual(obj["choices"][0]["message"]["content"], want["choices"][0]["message"]["content"])
                    self.assertEqual(model["prefix_disk"]["entries"], 0)
                    self.assertEqual(self.files(base), [])
                    self.assertIn("prefix disk: save failed on " + MODEL, self.log(base))
                finally:
                    for d, _, _ in os.walk(os.path.join(base, "prefix-cache")):
                        os.chmod(d, 0o700)
                    shutil.rmtree(base, ignore_errors=True)

        # 单独一条就比上限大：照规矩不存，记的是另一行
        base = tempfile.mkdtemp(prefix="luoke-engine-contract-")
        try:
            obj, model, _ = self.run_once(["--prefix-disk-mb", "1"], base=base, keep=True)
            self.assertEqual(obj["choices"][0]["message"]["content"], want["choices"][0]["message"]["content"])
            self.assertEqual(model["prefix_disk"]["entries"], 0)
            # 比上限大的那些都没存；按块存的实现里比上限小的块可以存下，加起来不过上限
            self.assertLessEqual(sum(os.path.getsize(f) for f in self.files(base)), 1 << 20)
            log = self.log(base)
            self.assertIn("prefix disk: not saved on " + MODEL + ", larger than the limit (", log)
            self.assertNotIn("save failed", log)
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_02_off_with_zero_and_with_the_memory_cache_off(self):
        for extra in (["--prefix-disk-mb", "0"], ["--prefix-disk-mb", "512", "--prefix-cache-mb", "0"], ["--prefix-cache-mb", "0"]):
            obj, model, base = self.run_once(extra, keep=True)
            try:
                self.assertNotIn("prefix_disk", model)
                self.assertEqual(self.files(base), [])
                self.assertFalse(os.path.exists(os.path.join(base, "prefix-cache")), extra)
            finally:
                shutil.rmtree(base, ignore_errors=True)

    def test_05_without_the_flag_the_implementation_decides(self):
        """不带开关时开不开由实现定（契约 §6）：关着的和 `--prefix-disk-mb 0` 一样；开着的报自己定的上限，
        停下以后磁盘上有、只有自己读得了，带 `--prefix-disk-mb 0` 再起就清掉。"""
        obj, model, base = self.run_once([], keep=True)
        try:
            if "prefix_disk" not in model:
                self.assertEqual(self.files(base), [])
                self.assertFalse(os.path.exists(os.path.join(base, "prefix-cache")))
                return
            self.assertGreater(model["prefix_disk"]["limit_bytes"], 0)
            free = shutil.disk_usage(base).free
            self.assertLessEqual(model["prefix_disk"]["limit_bytes"], free * 0.55)
            self.assertIn("prefix disk: automatic limit ", self.log(base))
            files = self.files(base)
            self.assertGreater(len(files), 0)
            for f in files:
                self.assertEqual(os.stat(f).st_mode & 0o777, 0o600, f)
                self.assertEqual(os.stat(os.path.dirname(f)).st_mode & 0o777, 0o700)
            warm, _, _ = self.run_once([], base=base, keep=True)
            self.assertGreater(warm["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            self.assertEqual(warm["choices"][0]["message"]["content"], obj["choices"][0]["message"]["content"])
            self.run_once(["--prefix-disk-mb", "0"], base=base, keep=True)
            self.assertEqual(self.files(base), [])
        finally:
            shutil.rmtree(base, ignore_errors=True)


class UnloadStalledTest(Base):
    """§3：答复写不出去（对端不收）的请求不拖住卸载"""

    @harness.slow
    def test_unload_answers_while_a_peer_does_not_read_and_the_request_is_not_cut(self):
        st, obj, _ = self.e.get("/v1/status")
        if st == 404:
            self.skipTest("这个引擎没有状态接口")
        weights = obj["models"][0]["weight_bytes"]
        # 答复要比连接两头的缓冲加起来大（本机回环上约 0.5 MB，一个 token 一块、一块约 0.2 KB），引擎才写得满
        body = json.dumps(harness.payload(stream=True, max_tokens=3200,
                                          messages=[{"role": "user", "content": "写一篇一万字的文章，介绍杭州的历史。"}])).encode()
        head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" \
               f"Authorization: Bearer {self.e.key}\r\nContent-Length: {len(body)}\r\n\r\n"
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)       # 收的缓冲小一点，引擎那头早点写满
        s.settimeout(300)
        s.connect(("127.0.0.1", self.e.port))
        try:
            s.sendall(head.encode() + body)
            time.sleep(1.0)
            # 这条在出字，一个字节都不收：引擎写满了就停在写上。卸载要答复，不能等到写超时（30 秒）把这条当断开
            t0 = time.time()
            self.assertEqual(self.e.unload(timeout=900)[0], 200)
            waited = time.time() - t0
            self.assertEqual(self.e.get("/v1/status")[1]["models"], [])
            # 现在才收：这条没被打断，照常收到结尾
            got = b""
            while True:
                piece = s.recv(1 << 16)
                if not piece:
                    break
                got += piece
        finally:
            s.close()
        self.assertTrue(got.startswith(b"HTTP/1.1 200"), got[:80])
        self.assertIn(b"data: [DONE]", got, f"卸载等了 {waited:.1f}s 才答复，那条请求被打断了")
        # 那条收完尾以后内存才还
        t0 = time.time()
        while time.time() - t0 < 60:
            memory = self.e.get("/v1/status")[1]["memory"]
            if memory["active_bytes"] < weights // 2:
                break
            time.sleep(0.5)
        self.assertLess(memory["active_bytes"], weights // 2, "那条请求收完尾以后内存要还掉")


class DecisionsTest(Base):
    """§8 读概率"""
    QUESTIONS = [
        {"id": "action", "question": "这封邮件怎么处理？", "options": [{"id": "reply", "text": "需要回复"}, {"id": "archive", "text": "看过归档"}, {"id": "ignore", "text": "不用管"}]},
        {"id": "suspicious", "question": "这封邮件像不像诈骗或钓鱼？"},
        {"id": "meeting", "question": "这封邮件说的是开会的事吗？"},
    ]

    def ask(self, **over):
        body = {"model": MODEL, "messages": MAIL, "questions": self.QUESTIONS}
        body.update(over)
        st, obj, _ = self.e.post("/v1/decisions", body)
        if st == 404:
            self.skipTest("这个引擎没有读概率的接口")
        return st, obj

    def test_01_shape_and_probabilities(self):
        st, obj = self.ask()
        self.assertEqual(st, 200)
        self.assertEqual(obj["object"], "decision")
        a = {x["id"]: x for x in obj["answers"]}
        self.assertEqual(list(a), ["action", "suspicious", "meeting"])
        p = a["action"]["probabilities"]
        self.assertEqual(sorted(p), ["archive", "ignore", "reply"])
        self.assertAlmostEqual(sum(p.values()), 1.0, places=4)
        self.assertEqual(a["action"]["choice"], max(p, key=p.get))
        for k in ("suspicious", "meeting"):
            self.assertTrue(0.0 <= a[k]["probability"] <= 1.0)
            self.assertNotIn("choice", a[k])
        for x in obj["answers"]:
            self.assertTrue(0.0 < x["mass"] <= 1.0001)
        self.assertGreater(a["meeting"]["probability"], 0.5, "合成邮件说的是会议改期")
        self.assertLess(a["suspicious"]["probability"], 0.5)
        self.assertGreater(obj["usage"]["prompt_tokens"], 0)

    def test_02_same_request_gives_same_probabilities_and_questions_are_independent(self):
        first = self.ask()[1]["answers"]
        again = self.ask()[1]["answers"]
        self.assertEqual(first, again)
        alone = self.ask(questions=[self.QUESTIONS[1]])[1]["answers"][0]
        self.assertAlmostEqual(alone["probability"], first[1]["probability"], places=2)

    def test_03_bad_requests_are_400(self):
        self.assertEqual(self.ask(questions=[])[0], 400)
        self.assertEqual(self.ask(questions=[{"id": "x"}])[0], 400)
        self.assertEqual(self.ask(questions=[{"question": "选哪个？", "options": ["只有一个"]}])[0], 400)
        self.assertEqual(self.ask(questions=[self.QUESTIONS[1], self.QUESTIONS[1]])[0], 400)
        self.assertEqual(self.ask(model="no-such-model")[0], 400)
        self.assertEqual(self.ask(messages=[])[0], 400)
        self.assertEqual(self.e.post("/v1/decisions", {"model": MODEL}, key="wrong")[0], 401)
        self.assertEqual(self.ask()[0], 200)

    def test_04_plain_string_options(self):
        st, obj = self.ask(questions=[{"question": "这封邮件用的是什么语言？", "options": ["中文", "英文"]}])
        self.assertEqual(st, 200)
        self.assertEqual(sorted(obj["answers"][0]["probabilities"]), ["A", "B"])
        self.assertEqual(obj["answers"][0]["choice"], "A")


class StatusAndMemoryTest(Base):
    """§9 状态；§3 卸载以后内存还掉；§4 预填充超上限中止"""
    load_model = False

    def status(self):
        st, obj, _ = self.e.get("/v1/status")
        if st == 404:
            self.skipTest("这个引擎没有状态接口")
        self.assertEqual(st, 200)
        return obj

    def test_01_status_shape_and_auth(self):
        self.assertEqual(self.e.get("/v1/status", key="wrong")[0], 401)
        s = self.status()
        self.assertEqual(s["object"], "status")
        self.assertRegex(s["version"], r"^\d+\.\d+\.\d+")
        self.assertEqual(s["models"], [])
        self.assertIsNone(s["memory"]["ceiling_bytes"])
        for k in ("active_bytes", "cache_bytes", "peak_bytes"):
            self.assertGreaterEqual(s["memory"][k], 0)

    def test_02_unload_gives_the_memory_back(self):
        before = self.status()["memory"]["active_bytes"]
        self.assertEqual(self.e.load()[0], 200)
        self.assertEqual(self.e.chat(max_tokens=16)[0], 200)
        loaded = self.status()
        self.assertEqual([m["id"] for m in loaded["models"]], [MODEL])
        weights = loaded["models"][0]["weight_bytes"]
        self.assertGreater(weights, 0)
        self.assertGreater(loaded["memory"]["active_bytes"], before + weights // 2)
        self.assertEqual(self.e.unload()[0], 200)
        self.assert_memory_is_back(before, weights)

    def assert_memory_is_back(self, before, weights):
        """卸载的答复一回来就读，不另外等：模型不在了，占着的回到加载前，卸下来的权重也没留在准备复用的缓冲里。"""
        after = self.status()
        self.assertEqual(after["models"], [])
        self.assertLess(after["memory"]["active_bytes"], before + weights // 20, "卸载以后内存要降回去")
        self.assertLess(after["memory"]["cache_bytes"], weights // 20, "卸下来的权重不能留在准备复用的缓冲里")

    def test_02a_unload_during_a_request_waits_and_gives_the_memory_back(self):
        before = self.status()["memory"]["active_bytes"]
        self.assertEqual(self.e.load()[0], 200)
        weights = self.status()["models"][0]["weight_bytes"]
        got = {}
        t = threading.Thread(target=lambda: got.update(self.e.stream(max_tokens=128)))
        t.start()
        try:
            # 这条还在做的时候卸：卸载要等它做完、收完尾才答复
            time.sleep(0.5)
            self.assertEqual(self.e.unload()[0], 200)
            self.assert_memory_is_back(before, weights)
        finally:
            t.join()
        self.assertEqual(got.get("status"), 200, got)
        self.assertTrue(got.get("done"), "卸载不打断在做的请求")
        self.assertIn(got.get("finish"), ("stop", "length"))

    def test_02b_load_right_after_unload(self):
        before = self.status()["memory"]["active_bytes"]
        self.assertEqual(self.e.load()[0], 200)
        self.assertEqual(self.e.chat(max_tokens=16)[0], 200)
        loaded = self.status()
        weights = loaded["models"][0]["weight_bytes"]
        self.assertEqual(self.e.unload()[0], 200)
        # 接着加载不用等，占的也还是一份
        self.assertEqual(self.e.load()[0], 200)
        self.assertEqual(self.e.chat(max_tokens=16)[0], 200)
        again = self.status()["memory"]
        self.assertLess(again["active_bytes"] + again["cache_bytes"], loaded["memory"]["active_bytes"] + loaded["memory"]["cache_bytes"] + weights // 2)
        self.assertEqual(self.e.unload()[0], 200)
        self.assert_memory_is_back(before, weights)

    def test_03_prefill_over_the_ceiling_is_aborted(self):
        self.status()
        self.assertEqual(self.e.load()[0], 200)
        weights = self.status()["models"][0]["weight_bytes"]
        st, _, h = self.e.post("/admin/api/login", {"api_key": self.e.key}, key=None)
        ck = h.get("Set-Cookie", "").split(";")[0]
        # 上限定在权重上面一点点：模型留得住，一段很长的提示词读不完
        ceiling_gb = (weights + harness.kept_experts_bytes() + 300 * 1024 ** 2) / 1024 ** 3
        self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": ceiling_gb}, key=None, headers={"Cookie": ck})[0], 200)
        self.assertAlmostEqual(self.status()["memory"]["ceiling_bytes"] / 1024 ** 3, ceiling_gb, places=2)
        long = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, 1200))
        st, obj = self.e.chat(messages=[{"role": "user", "content": long + "一共多少封？"}], max_tokens=8)
        self.assertEqual(st, 507, obj)
        self.assertEqual(obj["error"]["omlx_code"], "prefill_memory_aborted")
        self.assertEqual(self.e.chat(max_tokens=8)[0], 200, "中止以后短的请求照样能做")
        self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 0}, key=None, headers={"Cookie": ck})[0], 200)
        self.e.unload()

    def test_04_long_prompt_that_fits_under_the_ceiling_is_not_aborted(self):
        # 带系统提示的长提示词（一个整段多一点）：预填充第一段停在系统提示结束处，只有十几个 token。
        # 上限给到这条实际多占的两倍多：放得下就要答完，不能按第一段推算成放不下
        self.status()
        self.assertEqual(self.e.load()[0], 200)
        st, _, h = self.e.post("/admin/api/login", {"api_key": self.e.key}, key=None)
        ck = h.get("Set-Cookie", "").split(";")[0]
        long = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, 64))

        def ask(system):
            return self.e.chat(messages=[{"role": "system", "content": system}, {"role": "user", "content": long + "一共多少封？只答数字。"}], max_tokens=8)

        before = self.status()["memory"]["active_bytes"]
        st, obj = ask("你是邮件助手，只用中文回答。")
        self.assertEqual(st, 200, obj)
        self.assertGreater(obj["usage"]["prompt_tokens"], 2100)
        used = self.status()["memory"]["peak_bytes"] - before
        self.assertGreater(used, 0)
        ceiling_gb = (before + 2.2 * used) / 1024 ** 3
        self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": ceiling_gb}, key=None, headers={"Cookie": ck})[0], 200)
        try:
            # 系统提示换一句：前缀缓存接不上，第一段照样只到系统提示结束处
            st, obj = ask("你是邮件助手，请只用中文回答。")
            self.assertEqual(st, 200, obj)
        finally:
            self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 0}, key=None, headers={"Cookie": ck})[0], 200)
            self.e.unload()

    def over_the_ceiling(self):
        """加载，把上限定在权重上面一点点，回 (一段读不完的提示词, 改上限用的 Cookie)。"""
        self.status()
        self.assertEqual(self.e.load()[0], 200)
        weights = self.status()["models"][0]["weight_bytes"]
        st, _, h = self.e.post("/admin/api/login", {"api_key": self.e.key}, key=None)
        ck = h.get("Set-Cookie", "").split(";")[0]
        ceiling_gb = (weights + harness.kept_experts_bytes() + 300 * 1024 ** 2) / 1024 ** 3
        self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": ceiling_gb}, key=None, headers={"Cookie": ck})[0], 200)
        long = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到下午 {i % 5 + 1} 点，请带上第 {i} 号材料。\n" for i in range(1, 1200))
        return [{"role": "user", "content": long + "一共多少封？"}], ck

    def test_05_stream_over_the_ceiling_ends_with_the_error(self):
        messages, ck = self.over_the_ceiling()
        try:
            got = self.e.stream(messages=messages, max_tokens=8)
            if got["status"] == 200:
                # 流已经开始：一块错误，然后关连接，没有 [DONE]
                self.assertIsNotNone(got["error"], got)
                self.assertFalse(got["done"], "中止的流不发 [DONE]")
                err = got["error"]
            else:
                self.assertEqual(got["status"], 507, got)
                err = json.loads(got["error"])["error"]
            self.assertEqual(err["omlx_code"], "prefill_memory_aborted")
            self.assertEqual(err["type"], "server_error")
            ok = self.e.stream(max_tokens=8)
            self.assertEqual(ok["status"], 200, ok)
            self.assertTrue(ok["done"], "中止以后短的请求照样能做")
        finally:
            self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 0}, key=None, headers={"Cookie": ck})[0], 200)
            self.e.unload()

    def test_06_aborted_twice_in_a_row_and_short_requests_still_answer(self):
        # 同一条再来还是 507，夹在中间的短请求都答得了
        messages, ck = self.over_the_ceiling()
        try:
            for _ in range(2):
                st, obj = self.e.chat(messages=messages, max_tokens=8)
                self.assertEqual(st, 507, obj)
                self.assertEqual(obj["error"]["omlx_code"], "prefill_memory_aborted")
                self.assertEqual(self.e.chat(max_tokens=8)[0], 200, "中止以后短的请求照样能做")
        finally:
            self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 0}, key=None, headers={"Cookie": ck})[0], 200)
            self.e.unload()

    def test_07_decisions_over_the_ceiling_are_aborted(self):
        # §8：读概率放不下也是 507、同一个 omlx_code；之后短的照常答
        messages, ck = self.over_the_ceiling()
        try:
            question = [{"id": "meeting", "question": "这些邮件说的是开会的事吗？"}]
            st, obj, _ = self.e.post("/v1/decisions", {"model": MODEL, "messages": messages, "questions": question})
            if st == 404:
                self.skipTest("这个引擎没有读概率的接口")
            self.assertEqual(st, 507, obj)
            self.assertEqual(obj["error"]["omlx_code"], "prefill_memory_aborted")
            self.assertEqual(obj["error"]["type"], "server_error")
            self.assertEqual(self.e.chat(max_tokens=8)[0], 200, "中止以后短的请求照样能做")
        finally:
            self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 0}, key=None, headers={"Cookie": ck})[0], 200)
            self.e.unload()

    def test_08_image_request_over_the_ceiling_is_aborted(self):
        # 带图片的请求放不下同样是 507（图片已经编码过也一样），一次答完和流式各一遍
        messages, ck = self.over_the_ceiling()
        messages = [{"role": "user", "content": [harness.image_part(harness.png(3)), {"type": "text", "text": messages[0]["content"]}]}]
        try:
            st, obj = self.e.chat(messages=messages, max_tokens=8)
            if st == 400 and "images_not_supported" in json.dumps(obj):
                self.skipTest("这个模型不读图片")
            self.assertEqual(st, 507, obj)
            self.assertEqual(obj["error"]["omlx_code"], "prefill_memory_aborted")
            got = self.e.stream(messages=messages, max_tokens=8)
            if got["status"] == 200:
                self.assertIsNotNone(got["error"], got)
                self.assertFalse(got["done"], "中止的流不发 [DONE]")
                err = got["error"]
            else:
                self.assertEqual(got["status"], 507, got)
                err = json.loads(got["error"])["error"]
            self.assertEqual(err["omlx_code"], "prefill_memory_aborted")
        finally:
            self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 0}, key=None, headers={"Cookie": ck})[0], 200)
            # 上限放开以后短的请求照常（视觉部分这时已经在内存里，上限还在时不一定放得下）
            self.assertEqual(self.e.chat(max_tokens=8)[0], 200)
            self.e.unload()


class RevocationsTest(Base):
    """§10 撤回清单"""
    load_model = False

    def start_with(self, text):
        """带一份清单起一个引擎，返回退出码；起得来就是 None。"""
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            f.write(text)
        e = harness.Engine(extra=["--revocations", f.name])
        try:
            try:
                return e.proc.wait(20)
            except subprocess.TimeoutExpired:
                e.wait_ready()
                self.assertEqual(e.get("/v1/models")[0], 200)
                return None
        finally:
            e.stop()
            os.unlink(f.name)

    def setUp(self):
        st, obj, _ = self.e.get("/v1/status")
        if st == 404 or "backends" not in obj:
            self.skipTest("这个引擎不认撤回清单")
        self.status = obj

    def test_01_listed_engine_version_does_not_start(self):
        v = self.status["version"]
        self.assertEqual(self.start_with(json.dumps({"schema": 1, "engine_versions": ["0.0.0", v]})), 3)

    def test_02_listed_backend_does_not_start(self):
        b = self.status["backends"][0]
        self.assertEqual(self.start_with(json.dumps({"schema": 1, "backends": {b["name"]: [b["version"]]}})), 3)
        self.assertEqual(self.start_with(json.dumps({"schema": 1, "backends": {b["name"]: ["*"]}})), 3)

    @harness.slow
    def test_03_unlisted_versions_start(self):
        v = self.status["version"]
        text = json.dumps({"schema": 1, "engine_versions": [v + ".1"], "backends": {"other": ["*"], "mlx": ["0.0.0"]}, "signature": None})
        self.assertIsNone(self.start_with(text))

    def test_04_unusable_list_does_not_start(self):
        for text in ("", "[]", "{}", '{"schema": 2}', '{"schema": 1, "engine_versions": "0.1.0"}'):
            self.assertEqual(self.start_with(text), 4, text)


class CeilingTest(Base):
    """§7 改内存上限（兼容接口）、§3 放不下回 507"""
    load_model = False

    def cookie(self):
        st, _, h = self.e.post("/admin/api/login", {"api_key": self.e.key}, key=None)
        self.assertEqual(st, 200)
        return h.get("Set-Cookie", "").split(";")[0]

    def test_01_login_needs_the_key(self):
        self.assertEqual(self.e.post("/admin/api/login", {"api_key": "wrong"}, key=None)[0], 401)
        self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 1}, key=None)[0], 401)
        self.assertEqual(self.e.post("/admin/api/global-settings", {"memory_guard_custom_ceiling_gb": 1}, key=None,
                                     headers={"Cookie": "thin_session=wrong"})[0], 401)

    def test_02_lower_ceiling_makes_load_507_and_raising_it_back_works(self):
        ck = self.cookie()
        body = {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": 0.25}
        self.assertEqual(self.e.post("/admin/api/global-settings", body, key=None, headers={"Cookie": ck})[0], 200)
        self.assertEqual(self.e.load()[0], 507)
        self.assertEqual(self.e.chat(max_tokens=4)[0], 400)        # 没加载上
        body["memory_guard_custom_ceiling_gb"] = 512.0
        self.assertEqual(self.e.post("/admin/api/global-settings", body, key=None, headers={"Cookie": ck})[0], 200)
        self.assertEqual(self.e.load()[0], 200)
        self.assertEqual(self.e.chat(max_tokens=4)[0], 200)

    def test_03_load_is_refused_by_what_stays_in_memory_not_by_the_size_of_the_files(self):
        # §3：算的是加载完在内存里的权重。留在硬盘上按行读的（Qwen4 的 n-gram 表）、后读的视觉部分不算：
        # 上限比加载完占的高 1 GiB 就加载得了，只有它的一半还是 507
        if "--qwen4-experts-dir" in harness.SERVE_ARGS:
            self.skipTest("专家映射着用时 weight_bytes 不含留用的专家，这里不比")
        ck = self.cookie()

        def ceiling(gb):
            body = {"memory_guard_tier": "custom", "memory_guard_custom_ceiling_gb": gb}
            self.assertEqual(self.e.post("/admin/api/global-settings", body, key=None, headers={"Cookie": ck})[0], 200)

        ceiling(0)
        self.assertEqual(self.e.load()[0], 200)
        st, status, _ = self.e.get("/v1/status")
        if st == 404:
            self.skipTest("这个引擎没有状态接口")
        weights = status["models"][0]["weight_bytes"] / 2 ** 30
        self.assertGreater(weights, 0)
        self.assertEqual(self.e.unload()[0], 200)
        ceiling(weights + 1.0)
        self.assertEqual(self.e.load()[0], 200, f"加载完占 {weights:.2f} GiB，上限 {weights + 1.0:.2f} GiB 该加载得了")
        self.assertEqual(self.e.unload()[0], 200)
        ceiling(weights / 2)
        self.assertEqual(self.e.load()[0], 507)
        ceiling(0)
        self.assertEqual(self.e.load()[0], 200)



@unittest.skipUnless(harness.READY, harness.SKIP)
class DraftTokensTest(unittest.TestCase):
    """§6：拿前几条答复当草稿（--draft-tokens，默认 16，0 是不用）。答复照旧合 Schema，草稿的文字不进日志，不同任务之间不通。"""

    RF = {"type": "json_schema", "json_schema": {"name": "triage", "strict": True, "schema": SCHEMA}}
    MAILS = ["发件人：王老师 <wang@school.example>\n主题：周五家长会\n正文：周五下午三点开家长会，请回复是否参加。",
             "发件人：物业 <service@estate.example>\n主题：本周六停水通知\n正文：周六上午九点到十二点停水，请提前储水。",
             "发件人：李工 <li@vendor.example>\n主题：报价单已更新\n正文：附件是新的报价单，请确认数量后回复。",
             "发件人：图书馆 <lib@city.example>\n主题：借书到期提醒\n正文：您借的两本书下周一到期，可在线续借。"]

    @staticmethod
    def drafted(e):
        """日志里用了草稿的请求，每条一行：(对上几个, 喂了几个)。"""
        out = []
        for ln in e.tail(400).splitlines():
            if " draft: " in ln:
                hit, offered = ln.split(" passes, ")[1].split(" ")[0].split("/")
                out.append((int(hit), int(offered)))
        return out

    OTHER_SYSTEM = "你是一个日程助手。把邮件里提到的安排整理出来，只按要求回答。" * 8

    def ask(self, e, mail, system=harness.SYSTEM, **over):
        messages = [{"role": "user", "content": "邮件：\n" + mail + "\n\n按要求输出 JSON。"}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body = dict(messages=messages, max_tokens=200, response_format=self.RF)
        body.update(over)
        st, obj = e.chat(**body)
        self.assertEqual(st, 200, obj)
        return obj

    def start(self, extra):
        e = harness.Engine(extra=extra)
        try:
            e.wait_ready()
        except RuntimeError:
            e.stop()
            self.skipTest("对照实现没有草稿的参数")
        self.assertEqual(e.load()[0], 200)
        return e

    def test_01_answers_fit_the_schema_and_drafts_are_used(self):
        e = self.start(["--draft-tokens", "16"])
        try:
            answers = []
            for mail in self.MAILS:
                obj = self.ask(e, mail)
                self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
                out = json.loads(obj["choices"][0]["message"]["content"])
                self.assertEqual(sorted(out), ["action", "reason", "suspicious"])
                self.assertIn(out["action"], SCHEMA["properties"]["action"]["enum"])
                self.assertIsInstance(out["suspicious"], bool)
                self.assertGreater(obj["usage"]["completion_tokens"], 0)
                answers.append(out)
            # 不带 response_format 的请求照旧，不用草稿
            st, obj = e.chat(max_tokens=8)
            self.assertEqual(st, 200, obj)
            log = e.tail(400)
            lines = self.drafted(e)
            self.assertEqual(len(lines), len(self.MAILS), log)
            # 第一条没有前面的答复可用；后面的至少有一条草稿对上了
            self.assertEqual(lines[0], (0, 0))
            self.assertGreater(sum(hit for hit, _ in lines[1:]), 0, lines)
            # 日志里没有答复的文字
            for out in answers:
                if len(out["reason"]) >= 4:
                    self.assertNotIn(out["reason"], log)
        finally:
            e.stop()

    @harness.slow
    def test_02_tasks_do_not_share_drafts(self):
        e = self.start(["--draft-tokens", "16"])
        try:
            for mail in self.MAILS[:2]:
                self.ask(e, mail)
            self.assertEqual(len(self.drafted(e)), 2)
            self.assertGreater(self.drafted(e)[1][1], 0)          # 同一个任务的第二条有草稿可喂
            # 同一个 Schema、另一段系统提示：前面的答复不给它当草稿
            self.ask(e, self.MAILS[0], system=self.OTHER_SYSTEM)
            self.assertEqual(self.drafted(e)[2], (0, 0))
            # 没有系统提示的：不用草稿（日志里没有它那一行），也不留下当草稿
            self.ask(e, self.MAILS[0], system=None)
            self.assertEqual(len(self.drafted(e)), 3)
            # json_object 也按系统提示分，和带 Schema 的那几条不是一组
            for system in (harness.SYSTEM, harness.SYSTEM, self.OTHER_SYSTEM):
                self.ask(e, self.MAILS[0], system=system, response_format={"type": "json_object"})
            lines = self.drafted(e)
            self.assertEqual(len(lines), 6)
            self.assertEqual(lines[3], (0, 0))
            self.assertGreater(lines[4][1], 0)
            self.assertEqual(lines[5], (0, 0))
            # 卸载再加载：留着的答复清掉了
            self.assertEqual(e.unload()[0], 200)
            self.assertEqual(e.load()[0], 200)
            self.ask(e, self.MAILS[0])
            self.assertEqual(self.drafted(e)[6], (0, 0))
        finally:
            e.stop()

    @harness.slow
    def test_03_on_by_default_and_off_with_zero(self):
        # 不带参数：默认就用草稿（同一个任务的第二条有草稿可喂），加载时量了每次带几个
        e = self.start([])
        try:
            for _ in range(2):
                self.ask(e, self.MAILS[0])
            lines = self.drafted(e)
            if not lines:
                self.skipTest("对照实现没有草稿")
            self.assertEqual(len(lines), 2)
            self.assertGreater(lines[1][1], 0)
            st, s, _ = e.get("/v1/status")
            self.assertEqual(st, 200)
            # 加载时量草稿的实现才有这一项（§9）
            if "draft_pass_ms" in s["models"][0]:
                self.assertTrue(s["models"][0]["draft_pass_ms"], s)
        finally:
            e.stop()
        # --no-calibrate-drafts：照旧用草稿，加载时不量
        e = self.start(["--no-calibrate-drafts"])
        try:
            for _ in range(2):
                self.ask(e, self.MAILS[0])
            self.assertEqual(len(self.drafted(e)), 2)
            self.assertGreater(self.drafted(e)[1][1], 0)
            self.assertNotIn("draft_pass_ms", e.get("/v1/status")[1]["models"][0])
        finally:
            e.stop()
        # --draft-tokens 0：不用，也不量
        e = self.start(["--draft-tokens", "0"])
        try:
            for _ in range(2):
                self.ask(e, self.MAILS[0])
            self.assertEqual(self.drafted(e), [])
            self.assertNotIn("draft_pass_ms", e.get("/v1/status")[1]["models"][0])
        finally:
            e.stop()

    def test_04_requests_that_arrive_together_are_answered_and_drafts_go_on(self):
        e = self.start(["--draft-tokens", "16"])
        try:
            for mail in self.MAILS[:2]:
                self.ask(e, mail)
            self.assertEqual(len(self.drafted(e)), 2)
            # 四条一起到：都答了、都合 Schema（ask 里核）；并着跑的几条用不用草稿由实现定（§6），最多一条一行
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                for obj in pool.map(lambda mail: self.ask(e, mail), self.MAILS):
                    json.loads(obj["choices"][0]["message"]["content"])
            self.assertLessEqual(len(self.drafted(e)), 2 + len(self.MAILS))
            # 之后一条一条来的照旧用
            self.ask(e, self.MAILS[0])
            self.assertGreater(self.drafted(e)[-1][1], 0)
        finally:
            e.stop()


@unittest.skipUnless(harness.READY, harness.SKIP)
class JSONCompactTest(unittest.TestCase):
    """§1 --json-compact：带 Schema 的答复字符串外面没有空白；值照常从原文里取（#478：值的开头不多出 `: `、`,` 这类字，整个值也不会只剩它）。"""

    SENTENCE = "下周三下午三点在三年级二班教室开家长会。"
    RF = {"type": "json_schema", "json_schema": {"name": "t", "schema": {
        "type": "object", "properties": {k: {"type": "string"} for k in ("time", "place", "what")},
        "required": ["time", "place", "what"], "additionalProperties": False}}}

    @staticmethod
    def outside_strings(text: str) -> str:
        out, in_string, escaped = [], False, False
        for ch in text:
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            else:
                out.append(ch)
        return "".join(out)

    def test_values_come_from_the_text_and_nothing_is_between_them(self):
        e = harness.Engine(extra=["--json-compact"])
        try:
            try:
                e.wait_ready()
            except RuntimeError:
                self.skipTest("对照实现没有 --json-compact")
            self.assertEqual(e.load()[0], 200)
            body = dict(messages=[{"role": "user", "content": f"从这句话里取出时间、地点、事情：{self.SENTENCE}输出 JSON，字段 time、place、what。"}],
                        max_tokens=200, response_format=self.RF)
            st, obj = e.chat(**body)
            self.assertEqual(st, 200, obj)
            self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
            text = obj["choices"][0]["message"]["content"]
            self.assertEqual(self.outside_strings(text), "{:,:,:}", text)
            out = json.loads(text)
            for k in ("time", "place", "what"):
                self.assertTrue(out[k] and out[k] in self.SENTENCE, text)
            self.assertEqual(e.stream(**body)["content"], text)

            # stop 和发出去的文字比：紧凑写法的对得上，停在它的结尾；带字符串外面空白的对不上，答复照常是完整的
            st, obj = e.chat(**body, stop=['","'])
            self.assertEqual(st, 200, obj)
            self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
            cut = obj["choices"][0]["message"]["content"]
            self.assertEqual(cut, text[:text.index('","') + 3])
            self.assertEqual(e.stream(**body, stop=['","'])["content"], cut)
            spaced = ['", "', '",\n', '": "', '"\n}', '{\n']
            st, obj = e.chat(**body, stop=spaced)
            self.assertEqual(st, 200, obj)
            self.assertEqual(obj["choices"][0]["message"]["content"], text)
            self.assertEqual(e.stream(**body, stop=spaced)["content"], text)
        finally:
            e.stop()


class ImageLimitsTest(Base):
    """§4 图片：不收的图片、一条请求最多几张、图片加起来最多占几个 token。"""
    extra = ["--max-image-tokens", "64", "--max-request-image-tokens", "128"]
    QUESTION = {"type": "text", "text": "这张图里主要是什么颜色？用一句话回答。"}

    def ask(self, *parts, system=None):
        messages = [{"role": "system", "content": system}] if system is not None else []
        return self.e.chat(messages=messages + [{"role": "user", "content": list(parts) + [self.QUESTION]}], max_tokens=8)

    def setUp(self):
        st, obj = self.ask(harness.image_part(harness.png(1)))
        if st == 400 and obj.get("error", {}).get("code") == "images_not_supported":
            self.skipTest("这个模型不看图")
        if st == 400 and "code" not in obj.get("error", {}):
            self.skipTest("对照实现不收图片")

    def refused(self, got, code):
        st, obj = got
        self.assertEqual(st, 400, obj)
        self.assertEqual(obj["error"]["code"], code, obj)

    def test_01_an_image_within_the_limits_is_read_and_counted(self):
        st, text_only = self.ask()
        self.assertEqual(st, 200, text_only)
        # 256×256 的图照 --max-image-tokens 缩到 64 个 token 以内，没超过一条请求的 128
        st, obj = self.ask(harness.image_part(harness.png(1)))
        self.assertEqual(st, 200, obj)
        more = obj["usage"]["prompt_tokens"] - text_only["usage"]["prompt_tokens"]
        self.assertGreater(more, 0)
        self.assertLessEqual(more, 64 + 8)

    def test_02_what_is_not_a_whole_png_or_jpeg_in_a_data_url_is_invalid_image(self):
        whole = harness.png(1)
        url = lambda u: {"type": "image_url", "image_url": {"url": u}}
        b64 = lambda data: base64.b64encode(data).decode("ascii")
        # 头里写着 8001×8000（超过 6400 万像素）的 PNG：只读文件头就拒
        huge = bytearray(whole)
        huge[16:24] = struct.pack(">II", 8001, 8000)
        huge[29:33] = struct.pack(">I", zlib.crc32(bytes(huge[12:29])))
        for name, part in [
            ("http", url("http://127.0.0.1:9/a.png")),
            ("https", url("https://example.invalid/a.png")),
            ("file", url("file:///tmp/a.png")),
            ("不是 base64", url("data:image/png," + b64(whole))),
            ("GIF", url("data:image/png;base64," + b64(b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"))),
            ("截断的", harness.image_part(whole[:-40])),
            ("头里的像素太多", harness.image_part(bytes(huge))),
        ]:
            with self.subTest(name):
                self.refused(self.ask(part), "invalid_image")

    def test_03_a_system_message_with_an_image_is_invalid_image(self):
        got = self.e.chat(messages=[{"role": "system", "content": [{"type": "text", "text": "看图回答。"}, harness.image_part(harness.png(1))]},
                                    {"role": "user", "content": "图里是什么颜色？"}], max_tokens=8)
        self.refused(got, "invalid_image")

    def test_04_more_than_64_images_is_too_many_images(self):
        small = harness.image_part(harness.png(3, 32, 32))
        self.refused(self.ask(*[small] * 65), "too_many_images")

    def test_05_images_over_the_request_limit_are_too_many_image_tokens(self):
        # 每张 64 个 token，四张 256，超过 --max-request-image-tokens 128
        parts = [harness.image_part(harness.png(seed)) for seed in (1, 2, 3, 4)]
        self.refused(self.ask(*parts), "too_many_image_tokens")

    def test_06_the_engine_serves_after_refusals(self):
        self.refused(self.ask({"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/a.png"}}), "invalid_image")
        self.assertEqual(self.ask(harness.image_part(harness.png(2)))[0], 200)


@unittest.skipUnless(harness.READY, harness.SKIP)
class ImageFeatureCacheTest(unittest.TestCase):
    """§4 图片特征缓存：同一张图再问不重跑视觉编码器（看日志）；开、关这个缓存，温度 0 时答案一样。"""

    QUESTIONS = ["这张图里主要是什么颜色？用一句话回答。", "这张图里有几种颜色的方块？用一句话回答。", "这张图的左上角是什么颜色？用一句话回答。"]

    @staticmethod
    def images(e):
        """日志里带图片的请求，每条一行：(跑了视觉编码器的张数, 从缓存拿的张数)。"""
        out = []
        for ln in e.tail(400).splitlines():
            m = re.search(r" images: (\d+) encoded, (\d+) from the feature cache", ln)
            if m:
                out.append((int(m.group(1)), int(m.group(2))))
        return out

    def ask(self, e, picture, question):
        st, obj = e.chat(messages=[{"role": "user", "content": [harness.image_part(picture), {"type": "text", "text": question}]}], max_tokens=32)
        if st == 400 and "images_not_supported" in json.dumps(obj):
            self.skipTest("这个模型不看图")
        self.assertEqual(st, 200, obj)
        return obj["choices"][0]["message"]["content"]

    def start(self, extra):
        e = harness.Engine(extra=extra)
        try:
            e.wait_ready()
        except RuntimeError:
            e.stop()
            self.skipTest("对照实现没有图片特征缓存")
        self.assertEqual(e.load()[0], 200)
        return e

    def test_same_image_is_encoded_once_and_answers_equal_with_the_cache_off(self):
        first, second = harness.png(1), harness.png(2)
        asks = [(first, self.QUESTIONS[0]), (first, self.QUESTIONS[1]), (second, self.QUESTIONS[1]), (first, self.QUESTIONS[2])]
        off = self.start(["--image-cache-mb", "0"])
        try:
            want = [self.ask(off, picture, question) for picture, question in asks]
            if not self.images(off):
                self.skipTest("对照实现没有图片特征缓存")
            self.assertEqual(self.images(off), [(1, 0)] * 4)
            self.assertNotIn("; cache ", off.tail(400))
        finally:
            off.stop()
        on = self.start([])
        try:
            got = [self.ask(on, picture, question) for picture, question in asks]
            # 第一张图只在第一次跑视觉编码器；换一张图照常跑
            self.assertEqual(self.images(on), [(1, 0), (0, 1), (1, 0), (0, 1)])
            self.assertIn("; cache 2 images, ", on.tail(400))
            # 卸载再加载：存着的清掉了
            self.assertEqual(on.unload()[0], 200)
            self.assertEqual(on.load()[0], 200)
            again = self.ask(on, first, self.QUESTIONS[1])
            self.assertEqual(self.images(on)[-1], (1, 0))
        finally:
            on.stop()
        self.assertEqual(got, want)
        self.assertEqual(again, want[1])
        self.assertTrue(all(want), want)


if __name__ == "__main__":
    unittest.main()
