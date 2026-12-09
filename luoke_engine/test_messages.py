"""luoke_engine/messages.py：不依赖 mlx 的部分。

    python3 -m unittest discover -s luoke_engine
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import messages  # noqa: E402


class EngineMessagesTest(unittest.TestCase):
    m = messages

    def test_text_parts_joined_images_refused(self):
        got = self.m.plain_messages([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
        self.assertEqual(got[0]["content"], "ab")
        with self.assertRaises(ValueError):
            self.m.plain_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])
        with self.assertRaises(ValueError):
            self.m.plain_messages([])

    def test_history_tool_arguments_become_objects(self):
        got = self.m.plain_messages([{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}]}])
        self.assertEqual(got[0]["tool_calls"][0]["function"]["arguments"], {"a": 1})
        self.assertEqual(got[0]["content"], "")

    def test_tool_text_split_across_chunks(self):
        t = self.m.ToolText("<tool_call>", "</tool_call>")
        out = ""
        for piece in ["好的", "<to", "ol_call>", "<function=f", ">x</tool_", "call>", "完"]:
            out += t.feed(piece)
        self.assertEqual(out + t.close(), "好的完")
        self.assertEqual(t.calls, ["<function=f>x"])

    def test_tool_text_false_start_is_text(self):
        t = self.m.ToolText("<tool_call>", "</tool_call>")
        self.assertEqual(t.feed("a <to") + t.feed("day") + t.close(), "a <today")
        t = self.m.ToolText("<tool_call>", "</tool_call>")
        self.assertEqual(t.feed("结尾 <to") + t.close(), "结尾 <to")
        self.assertEqual(t.calls, [])

    def test_truncated_call_still_goes_to_parser(self):
        t = self.m.ToolText("<tool_call>", "</tool_call>")
        t.feed("<tool_call><function=f")
        self.assertEqual(t.close(), "")
        self.assertEqual(t.calls, ["<function=f"])

    def test_format_calls(self):
        got = self.m.format_calls(["ok"], lambda text, tools: {"name": "f", "arguments": {"a": "中"}}, [], print)
        self.assertEqual(got[0]["index"], 0)
        self.assertEqual(got[0]["function"], {"name": "f", "arguments": '{"a": "中"}'})

    def test_unparsable_call_logged_without_text(self):
        logs = []
        def bad(text, tools):
            raise ValueError(text)
        self.assertEqual(self.m.format_calls(["秘密"], bad, [], logs.append), [])
        self.assertEqual(logs, ["tool call dropped: ValueError"])



if __name__ == "__main__":
    unittest.main()
