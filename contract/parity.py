"""两个引擎起起来，同样的温度 0 请求各发一遍，比答复（内容、思考、工具调用、结束原因、token 数）。

    LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> python3 contract/parity.py "<引擎甲的命令>" "<引擎乙的命令>"

请求都是合成的。两个引擎先后起，各自只听回环地址。

Swift 版默认拿同一个任务前几条答复当草稿（契约 §6），带 Schema 的几条不保证和不带草稿时逐字一样。要逐字比，给它关掉：
`LUOKE_PARITY_ARGS_A`、`LUOKE_PARITY_ARGS_B` 是只给引擎甲、乙的 serve 多带的参数（如 "--draft-tokens 0"；Python 对照实现不认这个参数）。
"""
import json, os, shlex, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness
SCHEMA = {"type": "object", "properties": {"action": {"type": "string", "enum": ["reply", "archive", "ignore"]},
          "suspicious": {"type": "boolean"}, "reason": {"type": "string"}}, "required": ["action", "suspicious", "reason"], "additionalProperties": False}
SCHEMA2 = {"type": "object", "properties": {"summary": {"type": "string"}, "priority": {"type": "string", "enum": ["high", "medium", "low"]},
           "dates": {"type": "array", "items": {"type": "string"}}, "score": {"type": "integer"}}, "required": ["summary", "priority", "dates", "score"]}
def mail(i): return [{"role": "system", "content": harness.SYSTEM}, {"role": "user", "content": f"发件人 user{i}@example.com，主题「合成邮件 {i}」，正文：会议改到周{'一二三四五'[i % 5]}下午 {i % 5 + 1} 点，请在 11 月 {i + 3} 日前回复是否参加。"}]
CASES = []
for i in range(6):
    CASES.append((f"plain{i}", dict(messages=mail(i), max_tokens=120)))
    CASES.append((f"schema{i}", dict(messages=mail(i), max_tokens=200, response_format={"type": "json_schema", "json_schema": {"name": "t", "strict": True, "schema": SCHEMA}})))
    CASES.append((f"schema2-{i}", dict(messages=mail(i), max_tokens=300, response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": SCHEMA2}})))
CASES.append(("json_object", dict(messages=mail(1), max_tokens=200, response_format={"type": "json_object"})))
CASES.append(("think", dict(messages=[{"role": "user", "content": "17 乘以 23 等于多少？"}], max_tokens=400, chat_template_kwargs={"enable_thinking": True})))
CASES.append(("think+schema", dict(messages=mail(2), max_tokens=600, chat_template_kwargs={"enable_thinking": True},
              response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": SCHEMA}})))
CASES.append(("stop", dict(messages=[{"role": "user", "content": "原样输出这一行，不要别的：甲,乙,丙,丁"}], stop=["丙"])))
CASES.append(("penalty", dict(messages=[{"role": "user", "content": "从一数到三十，用阿拉伯数字，逗号隔开。"}], max_tokens=120, repetition_penalty=1.3)))
CASES.append(("presence", dict(messages=[{"role": "user", "content": "从一数到三十，用阿拉伯数字，逗号隔开。"}], max_tokens=120, presence_penalty=1.5, frequency_penalty=0.5)))
CASES.append(("long", dict(messages=[{"role": "user", "content": "写一篇八百字的文章，介绍杭州的历史。"}], max_tokens=600)))
TOOLS = [{"type": "function", "function": {"name": "set_meeting", "description": "在日历上建一个会议", "parameters": {"type": "object", "properties": {
    "title": {"type": "string", "description": "会议标题"}, "day": {"type": "integer", "description": "11 月的几号"},
    "hour": {"type": "number"}, "online": {"type": "boolean"}, "people": {"type": "array", "items": {"type": "string"}}},
    "required": ["title", "day"]}}},
    {"type": "function", "function": {"name": "search_mail", "description": "按关键词搜邮件", "parameters": {"type": "object",
     "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}}]
ASK = [{"role": "user", "content": "帮我在 11 月 14 日下午三点建一个线上会议，标题叫「引擎评审」，参加的人有甲和乙。"}]
CASES.append(("tool-call", dict(messages=ASK, tools=TOOLS, max_tokens=300)))
CASES.append(("tool-search", dict(messages=[{"role": "user", "content": "搜一下标题里有「发票」的邮件，最多五封。"}], tools=TOOLS, max_tokens=300)))
CASES.append(("tool-none", dict(messages=ASK, tools=TOOLS, tool_choice="none", max_tokens=120)))
CASES.append(("tool-notneeded", dict(messages=[{"role": "user", "content": "用一句话介绍杭州。"}], tools=TOOLS, max_tokens=120)))
CASES.append(("tool-result", dict(messages=ASK + [
    {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "set_meeting",
     "arguments": json.dumps({"title": "引擎评审", "day": 14, "hour": 15, "online": True, "people": ["甲", "乙"]}, ensure_ascii=False)}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"ok": True, "id": "m-77"})}], tools=TOOLS, max_tokens=200)))
CASES.append(("tool-think", dict(messages=ASK, tools=TOOLS, max_tokens=800, chat_template_kwargs={"enable_thinking": True})))
out = {}
cached = {}
for name, cmd in (("a", sys.argv[1]), ("b", sys.argv[2])):
    harness.BIN = cmd
    e = harness.Engine(extra=shlex.split(os.environ.get(f"LUOKE_PARITY_ARGS_{name.upper()}", "")))
    try:
        e.wait_ready(); assert e.load()[0] == 200
        out[name] = []
        for label, kw in CASES:
            st, obj = e.chat(**kw)
            m = obj["choices"][0]["message"] if st == 200 else {}
            calls = [(c["function"]["name"], c["function"]["arguments"], c["type"], sorted(c)) for c in m.get("tool_calls") or []]
            cached.setdefault(name, []).append(obj.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens"))
            out[name].append((st, m.get("content"), m.get("reasoning_content"), calls, obj["choices"][0]["finish_reason"] if st == 200 else None,
                              obj.get("usage", {}).get("prompt_tokens"), obj.get("usage", {}).get("completion_tokens")))
    finally:
        e.stop()
same = 0
for (label, _), x, y in zip(CASES, out["a"], out["b"]):
    ok = x == y; same += ok
    if not ok:
        print("不一样:", label)
        for k, (p, q) in enumerate(zip(x, y)):
            if p != q:
                if isinstance(p, str) and isinstance(q, str):
                    n = next((i for i, (c, d) in enumerate(zip(p, q)) if c != d), min(len(p), len(q)))
                    print(f"   第 {k} 项从第 {n} 个字起不同（共 {len(p)} / {len(q)}）：{p[max(0,n-20):n+30]!r} | {q[max(0,n-20):n+30]!r}")
                else:
                    print(f"   第 {k} 项 {p!r} | {q!r}")
print(f"{same}/{len(CASES)} 条完全一样（内容、思考、工具调用、结束原因、token 数）")

print("接上缓存的 token 数不一样的：", [(l, x, y) for (l, _), x, y in zip(CASES, cached["a"], cached["b"]) if x != y])
