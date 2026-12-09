"""请求里不碰 GPU 的部分：消息整理、工具调用的流式切分。不依赖 mlx，单独能测。"""
from __future__ import annotations

import json
import uuid
from typing import Callable, Optional


def plain_messages(messages) -> list:
    """分段的 content（OpenAI 的 [{"type": "text", ...}]）拼成字符串，别的段（图片）明确拒绝：这个引擎只做文字。
    历史里 tool_calls 的 arguments 是 JSON 字符串，聊天模板要的是对象（同 mlx-lm server）。"""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages 要是非空列表")
    out = []
    for x in messages:
        if not isinstance(x, dict):
            raise ValueError("每条消息要是对象")
        x = dict(x)
        c = x.get("content")
        if isinstance(c, list):
            if any(not isinstance(part, dict) or part.get("type") != "text" for part in c):
                raise ValueError("这个引擎只支持文字消息")
            x["content"] = "".join(str(part.get("text", "")) for part in c)
        elif c is None:
            x["content"] = ""
        if x.get("tool_calls"):
            x["tool_calls"] = [called(t) for t in x["tool_calls"]]
        out.append(x)
    return out


def called(t: dict) -> dict:
    f = t.get("function") if isinstance(t, dict) else None
    if not isinstance(f, dict) or not isinstance(f.get("arguments"), str):
        return t
    try:
        return dict(t, function=dict(f, arguments=json.loads(f["arguments"])))
    except ValueError:
        return t


class ToolText:
    """把生成的文字切成给用户看的和工具调用：start、end 之间的攒着不出，末尾可能是半个 start 的也先留着。"""

    def __init__(self, start: str, end: str):
        self.start, self.end = start, end
        self.buf = ""
        self.inside = False
        self.calls: list = []

    def feed(self, text: str) -> str:
        self.buf += text
        out = ""
        while True:
            if self.inside:
                j = self.buf.find(self.end)
                if j < 0:
                    return out
                self.calls.append(self.buf[:j])
                self.buf = self.buf[j + len(self.end):]
                self.inside = False
            else:
                i = self.buf.find(self.start)
                if i >= 0:
                    out += self.buf[:i]
                    self.buf = self.buf[i + len(self.start):]
                    self.inside = True
                    continue
                keep = next((k for k in range(min(len(self.start) - 1, len(self.buf)), 0, -1)
                             if self.start.startswith(self.buf[-k:])), 0)
                cut = len(self.buf) - keep
                out += self.buf[:cut]
                self.buf = self.buf[cut:]
                return out

    def close(self) -> str:
        """生成结束：没写完的调用也交给解析（解析不了就丢），留着的半个 start 其实是普通文字。"""
        rest, self.buf = self.buf, ""
        if self.inside:
            self.calls.append(rest)
            return ""
        return rest


def format_calls(texts: list, parser: Callable, tools: Optional[list], log: Callable[[str], None]) -> list:
    """同 mlx-lm server 的 ToolCallFormatter，流式要的 index 总带上。解析不了的只记类型：内容不进日志。"""
    out = []
    for text in texts:
        try:
            parsed = parser(text, tools)
        except Exception as e:  # noqa: BLE001  解析器抛什么的都有，截断的调用尤其多
            log(f"tool call dropped: {type(e).__name__}")
            continue
        for tc in parsed if isinstance(parsed, list) else [parsed]:
            tc = dict(tc)
            tid = tc.pop("id", None) or "call_" + uuid.uuid4().hex[:24]
            tc["arguments"] = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
            out.append({"index": len(out), "id": tid, "type": "function", "function": tc})
    return out
