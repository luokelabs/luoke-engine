"""`serve --tray`（rt/README.md 的「看护进程」）：带看护进程起的引擎，对外和直接起的一样。不加载模型。

    LUOKE_ENGINE_BIN=rt/target/release/luoke-engine LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> \
        python3 -m unittest discover -s contract -p test_tray.py -v
"""
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402


def children(pid: int) -> list:
    """这个进程的子进程号。"""
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
    return [int(line) for line in out.split()]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


# 「看得到它在做」的那两条要一条做得久的请求：比关着菜单时问一次的间隔（5 秒）长得多就够。出字快的机器上 1500 个 token 是半分钟上下；
# 专家留在硬盘上的 16 GB 虚拟机里一秒只出几个，所以等它做完的时间另给，不和别的请求共用 300 秒。
LONG_TOKENS = 1500
LONG_WAIT = 1500


def gone(pid: int, timeout: float = 15) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not alive(pid):
            return True
        time.sleep(0.1)
    return False


@unittest.skipUnless(harness.READY, harness.SKIP)
def without_tray(e) -> bool:
    """引擎自己说了这一版编的时候没带托盘（`--tray` 不起作用）。只有这样才算「不适用」：
    该有看护进程、该写状态文件的版本没做到，是失败，不是跳过。"""
    e.log.flush()
    with open(e.log.name, encoding="utf-8", errors="replace") as f:
        return "没带托盘" in f.read()


class TrayTest(unittest.TestCase):
    def start(self, extra=None):
        e = harness.Engine(extra=["--tray"] + (extra or []))
        self.addCleanup(e.stop)
        return e

    def served(self):
        """带 --tray 起一个引擎，等它能答；返回引擎和 serve 子进程的 PID。不认 --tray 的实现上跳过。"""
        e = self.start()
        try:
            e.wait_ready()
        except RuntimeError:
            if "--tray" in e.tail():
                self.skipTest("这个引擎不认 --tray")
            raise
        kids = children(e.proc.pid)
        if not kids and without_tray(e):
            self.skipTest("这个引擎编的时候没带托盘，--tray 不起看护进程")
        self.assertEqual(len(kids), 1, kids)
        return e, kids[0]

    def test_01_serves_through_a_child(self):
        e, child = self.served()
        st, obj, _ = e.get("/v1/models")
        self.assertEqual(st, 200, obj)
        self.assertEqual(e.get("/v1/models", key=None)[0], 401)
        self.assertNotEqual(child, e.proc.pid)

    def test_02_sigterm_stops_both_like_plain_serve(self):
        plain = harness.Engine()
        self.addCleanup(plain.stop)
        plain.wait_ready()
        plain.proc.terminate()
        expected = plain.proc.wait(30)
        e, child = self.served()
        e.proc.terminate()
        self.assertEqual(e.proc.wait(30), expected)
        self.assertTrue(gone(child), "serve 子进程还在")

    def test_03_exit_code_of_the_child_passes_through(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            f.write(json.dumps({"schema": 2}))
        self.addCleanup(os.unlink, f.name)
        plain = harness.Engine(extra=["--revocations", f.name])
        self.addCleanup(plain.stop)
        expected = plain.proc.wait(20)
        self.assertNotEqual(expected, 0)
        e = self.start(extra=["--revocations", f.name])
        self.assertEqual(e.proc.wait(20), expected)

    def test_04_unknown_flag_line_is_still_there(self):
        e = self.start(extra=["--no-such-flag"])
        self.assertNotEqual(e.proc.wait(20), 0)
        self.assertIn("不认识的参数：--no-such-flag", e.tail().splitlines())

    def test_05_child_killed_ends_the_supervisor_without_a_restart(self):
        e, child = self.served()
        os.kill(child, signal.SIGKILL)
        self.assertEqual(e.proc.wait(20), 128 + signal.SIGKILL)
        self.assertEqual(children(e.proc.pid), [])

    def test_06_supervisor_killed_stops_the_child(self):
        e, child = self.served()
        e.proc.kill()
        e.proc.wait(10)
        self.assertTrue(gone(child), "看护进程没了以后 serve 子进程还在")


@unittest.skipUnless(harness.READY, harness.SKIP)
class TrayStateTest(unittest.TestCase):
    """托盘要显示的内容（LUOKE_ENGINE_TRAY_STATE 给的文件）：从子进程的 /v1/metrics 来。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="luoke-engine-tray-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = os.path.join(self.dir, "state.json")
        os.environ["LUOKE_ENGINE_TRAY_STATE"] = self.path
        self.addCleanup(os.environ.pop, "LUOKE_ENGINE_TRAY_STATE", None)
        # 下面核的是中文的那一套字：不跟着这台机器的首选语言走
        os.environ["LUOKE_ENGINE_LANG"] = "zh"
        self.addCleanup(os.environ.pop, "LUOKE_ENGINE_LANG", None)
        self.e = harness.Engine(extra=["--tray"])
        self.addCleanup(self.e.stop)
        self.e.wait_ready()

    def state(self, until, timeout: float = 20) -> dict:
        """等到文件里的内容让 until 说行；等不到就把最后看到的交给断言去报。"""
        t0, seen = time.time(), None
        while time.time() - t0 < timeout:
            try:
                with open(self.path, encoding="utf-8") as f:
                    seen = json.load(f)
                if until(seen):
                    return seen
            except (OSError, ValueError):
                pass
            time.sleep(0.3)
        if seen is None:
            if without_tray(self.e):
                self.skipTest("这个引擎编的时候没带托盘，不写 LUOKE_ENGINE_TRAY_STATE")
            self.fail("带托盘的引擎没有写 LUOKE_ENGINE_TRAY_STATE 给的文件")
        return seen

    def child(self) -> int:
        """serve 子进程的 PID。带托盘的引擎起一个看护进程、看护进程起一个 serve 子进程：不是正好一个就是失败。"""
        kids = children(self.e.proc.pid)
        self.assertEqual(len(kids), 1, "带托盘的引擎该有正好一个 serve 子进程，现在是 %s" % kids)
        return kids[0]

    def test_01_idle_engine(self):
        st, status, _ = self.e.get("/v1/status")
        self.assertEqual(st, 200)
        s = self.state(lambda s: s["status"].endswith("无生成"))
        self.assertEqual(s["title"], "螺壳")
        self.assertEqual(s["status"], "● 引擎运行中 · 无生成")
        self.assertTrue(s["memory"].startswith("引擎内存"), s["memory"])
        self.assertEqual(s["models"], ["没有加载模型"])
        self.assertEqual(s["requests"], ["还没有请求"])
        self.assertIn(f"版本　{status['version']}", s["details"])
        self.assertIn(f"监听　127.0.0.1:{self.e.port}", s["details"])

    def test_02_a_finished_request_shows_up_without_its_text(self):
        self.e.load()
        marker = "托盘里不该有这句话"
        st, obj = self.e.chat(messages=[{"role": "user", "content": marker}], max_tokens=8)[:2]
        self.assertEqual(st, 200, obj)
        s = self.state(lambda s: s["requests"] not in ([], ["还没有请求"]))
        self.assertEqual(len(s["requests"]), 1)
        self.assertIn("对话", s["requests"][0])
        self.assertTrue(s["models"][0].startswith(harness.MODEL), s["models"])
        text = json.dumps(s, ensure_ascii=False)
        self.assertNotIn(marker, text)
        self.assertNotIn(self.e.key, text)
        answer = (obj["choices"][0]["message"].get("content") or "").strip()
        if len(answer) >= 4:
            self.assertNotIn(answer, text)

    @harness.slow
    def test_03_the_key_is_read_again_each_time(self):
        self.state(lambda s: s["status"].endswith("无生成"))
        settings = os.path.join(self.e.base, "settings.json")
        with open(settings, "w", encoding="utf-8") as f:
            json.dump({"auth": {"api_key": "not-the-key"}}, f)
        # 连得上、只是密钥对不上：说的是密钥，不说连不上
        s = self.state(lambda s: s["status"].startswith("✕"))
        self.assertEqual(s["status"], "✕ 引擎无法识别 settings.json 里的密钥")
        os.rename(settings, settings + ".away")
        s = self.state(lambda s: "读不到" in s["status"])
        self.assertEqual(s["status"], "✕ 读不到 settings.json 里的密钥")
        with open(settings, "w", encoding="utf-8") as f:
            json.dump({"auth": {"api_key": self.e.key}}, f)
        s = self.state(lambda s: s["status"].endswith("无生成"))
        self.assertEqual(s["status"], "● 引擎运行中 · 无生成")

    @harness.slow
    def test_04_a_request_in_progress_is_listed_before_it_ends(self):
        self.e.load()
        out = {}
        # 要做得比关着菜单时问一次的间隔（5 秒）长得多，才看得到它在做
        ask = [{"role": "user", "content": "从 1 数到 3000，每个数占一行，不要省略，不要解释。"}]
        t = threading.Thread(target=lambda: out.update(self.e.stream(messages=ask, max_tokens=LONG_TOKENS)))
        t.start()
        try:
            s = self.state(lambda s: any("进行中" in row for row in s["requests"]), timeout=30)
            rows = [row for row in s["requests"] if "进行中" in row]
            self.assertEqual(len(rows), 1, s["requests"])
            self.assertIn("对话", rows[0])
            self.assertEqual(s["requests"][0], rows[0])
            # 每一行说得出是哪条请求；在做的那一条的号，做完以后还是它
            self.assertEqual(len(s["request_ids"]), len(s["requests"]))
            running_id = s["request_ids"][0]
            self.assertGreater(running_id, 0)
            st, m, _ = self.e.get("/v1/metrics")
            if t.is_alive() and st == 200 and m["running"]:
                self.assertEqual(len(m["active"]), m["running"])
                self.assertEqual((m["active"][0]["kind"], m["active"][0]["stream"]), ("chat", True))
                self.assertEqual(m["active"][0]["model"], harness.MODEL)
                self.assertEqual(m["active"][0]["id"], running_id)
        finally:
            t.join(LONG_WAIT)
        self.assertEqual(out.get("status"), 200, out.get("error"))
        s = self.state(lambda s: s["status"].endswith("无生成") and not any("进行中" in r for r in s["requests"]))
        self.assertFalse([row for row in s["requests"] if "进行中" in row], s["requests"])
        self.assertIn("#", s["requests"][0])
        self.assertEqual(s["request_ids"][0], running_id)
        st, m, _ = self.e.get("/v1/metrics")
        self.assertEqual((st, m["running"], m["active"]), (200, 0, []))
        self.assertEqual(m["requests"][-1]["id"], running_id)

    def test_05_a_request_is_never_listed_twice(self):
        """一条请求做完的那一刻：不会既在 active 里又在 requests 里，也不会两边都不在。"""
        self.e.load()
        out = {}
        ask = [{"role": "user", "content": "从 1 数到 3000，每个数占一行，不要省略，不要解释。"}]
        t = threading.Thread(target=lambda: out.update(self.e.stream(messages=ask, max_tokens=400)))
        t.start()
        seen, both, neither = 0, [], []
        while t.is_alive() or seen < 5:
            st, m, _ = self.e.get("/v1/metrics")
            if st == 200:
                seen += 1
                active = {r["id"] for r in m["active"]}
                done = {r["id"] for r in m["requests"]}
                if active & done:
                    both.append((sorted(active), sorted(done)))
                if seen > 1 and m["running"] == 0 and not done and not t.is_alive():
                    neither.append(m["seq"])
            if not t.is_alive() and seen >= 5:
                break
        t.join(300)
        self.assertEqual(out.get("status"), 200, out.get("error"))
        self.assertEqual(both, [])
        self.assertEqual(neither, [])
        st, m, _ = self.e.get("/v1/metrics")
        self.assertEqual((m["running"], m["active"], len(m["requests"])), (0, [], 1))

    @harness.slow
    def test_06_a_silent_engine_is_not_shown_as_generating(self):
        """serve 子进程停住不答（SIGSTOP）十几秒：托盘不再写停住前的「生成中」，继续以后回来。"""
        if without_tray(self.e):
            self.skipTest("这个引擎编的时候没带托盘，--tray 不起看护进程")
        # 先认出子进程再发请求：认不出就在这里失败，不留一条没人等的流
        child = self.child()
        self.e.load()
        out = {}
        ask = [{"role": "user", "content": "从 1 数到 3000，每个数占一行，不要省略，不要解释。"}]
        t = threading.Thread(target=lambda: out.update(self.e.stream(messages=ask, max_tokens=LONG_TOKENS)))
        t.start()
        try:
            s = self.state(lambda s: s["status"].startswith("● 生成中"), timeout=30)
            self.assertTrue(s["status"].startswith("● 生成中"), s["status"])
            os.kill(child, signal.SIGSTOP)
            try:
                s = self.state(lambda s: "没有应答" in s["status"], timeout=40)
            finally:
                os.kill(child, signal.SIGCONT)
            self.assertRegex(s["status"], r"^◐ 引擎 \d+ 秒没有应答 · 下面是 \d\d:\d\d:\d\d 的数$")
            self.assertEqual(s["title"], "螺壳 …")
            # 行还在原位，标着是哪一刻的；图标旁和状态行不再写速度
            self.assertRegex(s["snapshot"], r"^\d\d:\d\d:\d\d$")
            self.assertIn("进行中", s["requests"][0])
            self.assertTrue(s["memory"].endswith(f"（{s['snapshot']} 时）"), s["memory"])
            s = self.state(lambda s: s["status"].startswith("●"), timeout=30)
            self.assertTrue(s["status"].startswith("●"), s["status"])
            self.assertEqual(s["snapshot"], "")
        finally:
            try:
                os.kill(child, signal.SIGCONT)
            except ProcessLookupError:
                pass
            t.join(LONG_WAIT)
        self.assertEqual(out.get("status"), 200, out.get("error"))

    @harness.slow
    def test_07_silent_without_numbers_shows_no_old_numbers(self):
        """密钥对不上（手上没有能画的数）以后子进程又停住不答：只说没有应答，不拿更早的数出来；密钥改回、继续以后回来。"""
        self.e.load()
        st, _ = self.e.chat(max_tokens=8)
        self.assertEqual(st, 200)
        s = self.state(lambda s: any("#1" in row for row in s["requests"]), timeout=30)
        self.assertIn("#1", s["requests"][0])
        settings = os.path.join(self.e.base, "settings.json")
        child = self.child()
        try:
            with open(settings, "w", encoding="utf-8") as f:
                json.dump({"auth": {"api_key": "not-the-key"}}, f)
            s = self.state(lambda s: s["status"].startswith("✕"))
            self.assertEqual(s["status"], "✕ 引擎无法识别 settings.json 里的密钥")
            # 密钥对不上时旧数就不画了
            self.assertEqual((s["requests"], s["models"], s["snapshot"]), ([], [], ""))
            # 「详情」那一层只剩监听的地址，没有版本、计数这些旧数；内存那一行是空的
            self.assertEqual(len(s["details"]), 1, s["details"])
            self.assertTrue(s["details"][0].startswith("监听"), s["details"])
            self.assertEqual(s["memory"], "")
            os.kill(child, signal.SIGSTOP)
            try:
                s = self.state(lambda s: "没有应答" in s["status"], timeout=40)
            finally:
                os.kill(child, signal.SIGCONT)
            self.assertRegex(s["status"], r"^◐ 引擎 \d+ 秒没有应答$")
            self.assertEqual((s["requests"], s["models"], s["snapshot"]), ([], [], ""))
            # 「详情」那一层只剩监听的地址，没有版本、计数这些旧数；内存那一行是空的
            self.assertEqual(len(s["details"]), 1, s["details"])
            self.assertTrue(s["details"][0].startswith("监听"), s["details"])
            self.assertEqual(s["memory"], "")
        finally:
            try:
                os.kill(child, signal.SIGCONT)
            except ProcessLookupError:
                pass
            with open(settings, "w", encoding="utf-8") as f:
                json.dump({"auth": {"api_key": self.e.key}}, f)
        s = self.state(lambda s: s["status"].startswith("●"), timeout=30)
        self.assertEqual(s["snapshot"], "")
        self.assertIn("#1", s["requests"][0])
        # 三层都回来了
        self.assertEqual(len(s["models"]), 1)
        self.assertTrue(s["details"][0].startswith("版本"), s["details"])
        self.assertTrue(s["memory"].startswith("引擎内存"), s["memory"])


    def test_08_an_answer_that_calls_a_tool_has_its_own_word(self):
        self.e.load()
        tools = [{"type": "function", "function": {
            "name": "read_mail", "description": "读一封邮件的全文。",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}]
        ask = [{"role": "user", "content": "请用 read_mail 工具读编号是 7 的那封邮件，不要自己编内容。"}]
        st, got = self.e.chat(messages=ask, tools=tools, max_tokens=200)
        self.assertEqual(st, 200, got)
        if got["choices"][0]["finish_reason"] != "tool_calls":
            self.skipTest("这个模型这一次没有调工具（finish_reason %s）" % got["choices"][0]["finish_reason"])
        st, m, _ = self.e.get("/v1/metrics")
        self.assertEqual((st, m["requests"][-1]["result"]), (200, "tool_calls"))
        s = self.state(lambda s: any("调工具" in row for row in s["requests"]))
        self.assertIn("完成（调工具）", s["requests"][0])
        self.assertIn("对话", s["requests"][0])
        # 调工具的也算完成
        self.assertTrue(any(row.startswith("完成 1 ·") for row in s["details"]), s["details"])

    @harness.slow
    def test_09_reading_probabilities_shows_while_it_is_being_done(self):
        self.e.load()
        # 提示词要长到读它比关着菜单时问一次的间隔（5 秒）久，才看得到它在做
        long = "下面是一封很长的邮件。" + "周五下午三点开家长会，请回复是否参加；本周六上午九点到十二点停水，请提前储水。" * 1500
        body = {"model": harness.MODEL, "messages": [{"role": "user", "content": long}],
                "questions": [{"id": "meeting", "question": "这封邮件说的是开会的事吗？"}]}
        out = {}
        t = threading.Thread(target=lambda: out.update(zip(("status", "body", "headers"), self.e.post("/v1/decisions", body))))
        t.start()
        try:
            s = self.state(lambda s: any("进行中" in row and "读概率" in row for row in s["requests"]) or not t.is_alive(), timeout=120)
            rows = [row for row in s["requests"] if "进行中" in row and "读概率" in row]
        finally:
            t.join(300)
        if out.get("status") != 200:
            self.skipTest("这么长的读概率请求引擎没有答 200（%s），看不了它在做的样子" % out.get("status"))
        if not rows:
            self.skipTest("读概率做得比托盘问一次还快，没赶上它在做的样子")
        self.assertEqual(len(rows), 1, s["requests"])
        self.assertEqual(s["requests"][0], rows[0])
        s = self.state(lambda s: s["status"].endswith("无生成") and not any("进行中" in r for r in s["requests"]))
        self.assertIn("读概率", s["requests"][0])
        self.assertIn("完成", s["requests"][0])

    def test_10_the_file_says_who_wrote_it_and_when(self):
        s = self.state(lambda s: "pid" in s)
        self.assertEqual(s.get("pid"), self.e.proc.pid, "状态文件里该有写它的看护进程号")
        self.assertLess(abs(time.time() - s["at"]), 15, s)
        later = self.state(lambda n: n["at"] > s["at"], timeout=15)
        self.assertGreater(later["at"], s["at"], "写的那一刻该跟着每次写往前走")

    def test_11_the_file_is_gone_once_the_supervisor_is_told_to_stop(self):
        self.state(lambda s: s.get("pid") == self.e.proc.pid)
        self.e.proc.terminate()
        self.e.proc.wait(30)
        self.assertFalse(os.path.exists(self.path), "看护进程停下以后状态文件还在：读的一方会当引擎还在")
        # 留下的只有锁文件（一直留着：删它会让两个实例拿到不同的锁）
        self.assertEqual(os.listdir(self.dir), ["state.json.lock"])

    def test_12_the_file_is_gone_once_the_supervisor_ends_because_its_child_did(self):
        self.state(lambda s: s.get("pid") == self.e.proc.pid)
        os.kill(self.child(), signal.SIGKILL)
        self.assertEqual(self.e.proc.wait(20), 128 + signal.SIGKILL)
        self.assertFalse(os.path.exists(self.path), "子进程没了、看护进程也结束以后状态文件还在")

    def test_13_a_killed_supervisor_leaves_a_file_that_tells_it_is_dead_and_the_next_one_takes_it_over(self):
        s = self.state(lambda s: s.get("pid") == self.e.proc.pid)
        child, dead = self.child(), self.e.proc.pid
        self.e.proc.kill()
        self.e.proc.wait(10)
        self.assertTrue(gone(child), "看护进程没了以后 serve 子进程还在")
        # 来不及拿掉：文件留着，但写它的进程号是那个已经不在的，写的那一刻不再往前走
        with open(self.path, encoding="utf-8") as f:
            left = json.load(f)
        self.assertEqual(left["pid"], dead)
        self.assertGreaterEqual(left["at"], s["at"])
        with self.assertRaises(ProcessLookupError):
            os.kill(left["pid"], 0)
        time.sleep(6)
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(json.load(f), left)
        # 下一个给了同一个路径的实例：换成它自己的，它停下时拿掉
        e = harness.Engine(extra=["--tray"])
        self.addCleanup(e.stop)
        e.wait_ready()
        mine = self.state(lambda n: n.get("pid") == e.proc.pid)
        self.assertEqual(mine["pid"], e.proc.pid, "新起的实例没有把留下的状态文件换成自己的")
        e.proc.terminate()
        e.proc.wait(30)
        self.assertFalse(os.path.exists(self.path))

    def test_14_a_file_that_another_instance_wrote_is_not_taken_away(self):
        # 等它刚写完一次（空闲时下一次在几秒以后），换成别的实例写的样子，马上让它停
        first = self.state(lambda s: s.get("pid") == self.e.proc.pid and s["status"].endswith("无生成"))
        self.state(lambda n: n["at"] > first["at"], timeout=15)
        other = {"pid": self.e.proc.pid + 100000, "at": 1, "status": "别的实例写的"}
        with open(self.path + ".other", "w", encoding="utf-8") as f:
            json.dump(other, f)
        os.replace(self.path + ".other", self.path)
        self.e.proc.terminate()
        self.e.proc.wait(30)
        with open(self.path, encoding="utf-8") as f:
            left = json.load(f)
        if left.get("pid") == self.e.proc.pid:
            self.skipTest("换上去的文件在停下之前又被这个实例写回去了：这一回没量到")
        self.assertEqual(left, other)

    def read(self):
        """状态文件现在的内容；不在是 None。读到写了一半的是失败（写的一方是改名换上去的，不该有）。"""
        try:
            with open(self.path, encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            return None
        try:
            return json.loads(text)
        except ValueError:
            self.fail("读到了不完整的状态文件：%r" % text[:200])

    @harness.slow
    def test_15_two_instances_on_one_path_do_not_break_the_file_and_one_leaving_leaves_the_others(self):
        """两个真的看护进程给了同一个路径。跑出来的是这两个进程实际的先后，不是每一种交错。"""
        a = self.e
        b = harness.Engine(extra=["--tray"])
        self.addCleanup(b.stop)
        b.wait_ready()
        pids, seen = {a.proc.pid, b.proc.pid}, set()
        until = time.time() + 30
        while time.time() < until and seen != pids:
            s = self.read()
            self.assertIsNotNone(s, "两个实例都在，状态文件却不在")
            self.assertIn(s.get("pid"), pids, s)
            seen.add(s["pid"])
            time.sleep(0.01)
        self.assertEqual(seen, pids, "30 秒里没有看到两个实例各写过一次")
        # A 走：它只拿自己的。B 还在，最迟下一轮（几秒）文件是 B 的，之后一直是
        a.proc.terminate()
        a.proc.wait(30)
        until, mine = time.time() + 10, None
        while time.time() < until and mine is None:
            s = self.read()
            if s is not None:
                self.assertIn(s.get("pid"), pids, s)
                mine = s if s["pid"] == b.proc.pid else None
            time.sleep(0.01)
        self.assertIsNotNone(mine, "A 走了 10 秒，B 还在，状态文件却不是 B 的")
        until = time.time() + 7
        while time.time() < until:
            s = self.read()
            self.assertIsNotNone(s, "A 走了以后 B 的状态文件不见了")
            self.assertEqual(s.get("pid"), b.proc.pid, s)
            time.sleep(0.01)
        b.proc.terminate()
        b.proc.wait(30)
        self.assertEqual(os.listdir(self.dir), ["state.json.lock"])

    def test_16_while_another_holds_the_lock_it_neither_writes_nor_takes_the_file_away_and_still_stops(self):
        """换上去、拿掉都在 `<路径>.lock` 的文件锁里做。这里由测试进程拿着这把锁，当作正在换文件的另一个实例。"""
        self.state(lambda s: s.get("pid") == self.e.proc.pid and s["status"].endswith("无生成"))
        with open(self.path + ".lock", "r+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            held = self.read()
            time.sleep(8)  # 空闲时几秒写一次：拿不到锁，这几轮都不写
            self.assertEqual(self.read(), held, "别人拿着锁的时候它还是写了")
            began = time.time()
            self.e.proc.terminate()
            code = self.e.proc.wait(30)
            self.assertEqual(code, 0, self.e.tail())
            self.assertLess(time.time() - began, 5, "拿不到锁就该不拿了，不该一直等")
            self.assertEqual(self.read(), held, "别人拿着锁的时候它还是把文件拿掉了")
            self.assertEqual(sorted(os.listdir(self.dir)), ["state.json", "state.json.lock"])
        # 留下的那一份看得出没人在写了：写它的进程不在
        with self.assertRaises(ProcessLookupError):
            os.kill(held["pid"], 0)

    def test_17_a_broken_record_is_replaced_by_the_next_write(self):
        self.state(lambda s: s.get("pid") == self.e.proc.pid)
        with open(self.path + ".broken", "w", encoding="utf-8") as f:
            f.write('{"pid": ')
        os.replace(self.path + ".broken", self.path)
        s = self.state(lambda s: s.get("pid") == self.e.proc.pid)
        self.assertEqual(s.get("pid"), self.e.proc.pid, "坏掉的状态文件没有被下一次写换掉")
        self.e.proc.terminate()
        self.e.proc.wait(30)
        self.assertEqual(os.listdir(self.dir), ["state.json.lock"])


@unittest.skipUnless(harness.READY, harness.SKIP)
class StopWhileGeneratingTest(unittest.TestCase):
    """正在出字的时候让引擎停：手上的请求当成取消放掉，引擎很快退出，不等它出完；模型照常卸载（落盘的缓存在那时写出去）。"""

    # 这条答复自己出完要几十秒，比下面等退出的时限长得多：在时限里退出了，就不是等它出完的
    ASK = [{"role": "user", "content": "写一篇很长很长的文章，讲一座虚构小城一年四季的变化，每个季节至少写两千字，不要停下来问我。"}]

    def stopped(self, extra: list):
        e = harness.Engine(extra=extra)
        self.addCleanup(e.stop)
        e.wait_ready()
        if "--tray" in extra and without_tray(e):
            self.skipTest("这一版编的时候没带托盘")
        e.load()
        out = {}

        def run():
            try:
                out.update(e.stream(messages=self.ASK, max_tokens=8000))
            except Exception as why:  # 连接被切断时读的一方会报错：记下来，不让线程带着异常结束
                out["broken"] = type(why).__name__

        t = threading.Thread(target=run)
        t.start()
        deadline = time.time() + 60
        while time.time() < deadline:
            st, m, _ = e.get("/v1/metrics")
            if st == 200 and m["running"]:
                break
            time.sleep(0.2)
        else:
            self.fail("请求没开始做")
        time.sleep(2)
        kids = children(e.proc.pid)
        began = time.time()
        e.proc.terminate()
        try:
            code = e.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.fail("让它停下 20 秒以后还没退出：\n" + e.tail())
        took = time.time() - began
        t.join(15)
        self.assertFalse(t.is_alive(), "读答复的一方没有等到连接关上")
        return e, code, took, out, kids

    def check(self, e, code, took, out):
        self.assertEqual(code, 0, e.tail())
        self.assertLess(took, 10, e.tail())
        # 没出完：没有 [DONE]，也没有结束原因
        self.assertFalse(out.get("done"), out.get("finish"))
        self.assertIsNone(out.get("finish"))
        log = e.tail(50)
        self.assertIn("result=cancelled", log)
        self.assertIn("unload model=" + harness.MODEL, log)
        self.assertNotIn("强行结束", log)

    def test_01_plain_serve_lets_go_of_the_request_and_exits(self):
        e, code, took, out, kids = self.stopped([])
        self.assertEqual(kids, [])
        self.check(e, code, took, out)

    def test_04_with_the_disk_cache_off_the_request_is_still_logged_as_cancelled(self):
        """落盘关着时没有缓存要写，但手上的请求照样记成取消再退出，不是带着它直接结束进程。"""
        e, code, took, out, kids = self.stopped(["--prefix-disk-mb", "0"])
        self.assertEqual(kids, [])
        self.assertEqual(code, 0, e.tail())
        self.assertLess(took, 10, e.tail())
        self.assertFalse(out.get("done"), out.get("finish"))
        self.assertIsNone(out.get("finish"))
        log = e.tail(50)
        self.assertIn("result=cancelled", log)
        self.assertNotIn("still busy", log)

    @harness.slow
    def test_03_a_request_stuck_writing_to_a_peer_that_does_not_read_does_not_hold_the_stop(self):
        """对端发了请求就不收：引擎写满以后停在写上（最长 30 秒）。这时让它停，不用等到写的时限。"""
        import socket
        e = harness.Engine()
        self.addCleanup(e.stop)
        e.wait_ready()
        e.load()
        raw = socket.socket()
        self.addCleanup(raw.close)
        raw.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
        raw.connect(("127.0.0.1", e.port))
        body = json.dumps(harness.payload(stream=True, messages=self.ASK, max_tokens=30000)).encode("utf-8")
        head = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer %s\r\n" % e.key
        raw.sendall((head + "Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)).encode() + body)
        # 等到它确实停在写上：请求还在，最近一次有 token 出来已经是 3 秒以前
        deadline, stuck = time.time() + 120, False
        while time.time() < deadline and not stuck:
            time.sleep(1)
            st, m, _ = e.get("/v1/metrics")
            if st != 200:
                continue
            newest = max([at for at, tokens, _ in m["samples"] if tokens > 0] or [0])
            if newest and not m["running"]:
                self.skipTest("请求没等到停在写上就结束了")
            stuck = bool(newest) and m["now"] - newest >= 3
        if not stuck:
            self.skipTest("120 秒以内没等到引擎停在写上（对端的缓冲比预想的大）")
        began = time.time()
        e.proc.terminate()
        try:
            code = e.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.fail("让它停下 20 秒以后还没退出：\n" + e.tail())
        self.assertEqual(code, 0, e.tail())
        self.assertLess(time.time() - began, 10, e.tail())
        log = e.tail(50)
        self.assertIn("result=cancelled", log)
        self.assertIn("unload model=" + harness.MODEL, log)

    def test_02_under_the_tray_supervisor_it_exits_without_being_killed(self):
        e, code, took, out, kids = self.stopped(["--tray"])
        self.assertEqual(len(kids), 1, "带托盘的引擎该有正好一个 serve 子进程，现在是 %s" % kids)
        self.check(e, code, took, out)
        self.assertTrue(gone(kids[0]), "看护进程退出以后子进程还在")


if __name__ == "__main__":
    unittest.main()
