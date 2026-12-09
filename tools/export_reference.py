#!/usr/bin/env python3
"""从 Python 版（mlx-lm）导出对照数据，给别的实现的测试读。

    python tools/export_reference.py --model <模型目录> --out <输出目录>

输出：
    meta.json          每条提示词的文字、token、贪心接着生成的 token（整段提示词一次算完再逐个接）、
                       mlx-lm 自己的生成循环在两种预填充分段下生成的 token、最后一个位置概率最高的 20 个 token，
                       以及 mlx、mlx-lm 的版本和模型目录名
    ref.safetensors    float32：
        p{i}.embed     嵌入层输出（只取下面说的那些位置）
        p{i}.layer{j}  第 j 层输出
        p{i}.norm      最后一次归一化以后
        p{i}.logits    最后一个位置的 logits（整个词表）

位置：提示词不超过 --full-positions 个 token 的，各层输出取全部位置；更长的只取最后一个位置。

提示词是固定的、合成的。只读本地文件，不联网。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "luoke_engine"))

LONG = "".join(f"第 {i} 封：发件人 user{i}@example.com，主题「合成邮件 {i}」，正文说会议改到周{'一二三四五'[i % 5]}下午 {i % 5 + 1} 点。\n"
               for i in range(1, 41))

TOOLS = [
    {"type": "function", "function": {"name": "set_meeting", "description": "在日历上建一个会议", "parameters": {"type": "object", "properties": {
        "title": {"type": "string", "description": "会议标题"}, "day": {"type": "integer", "description": "11 月的几号"},
        "hour": {"type": "number"}, "online": {"type": "boolean"}, "people": {"type": "array", "items": {"type": "string"}}},
        "required": ["title", "day"]}}},
    {"type": "function", "function": {"name": "search_mail", "description": "按关键词搜邮件", "parameters": {"type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}},
]

PROMPTS = [
    {"name": "raw-en", "text": "The capital of France is"},
    {"name": "raw-zh", "text": "杭州是浙江省的省会，西湖在"},
    {"name": "chat", "messages": [{"role": "system", "content": "你是一个邮件分拣助手。只按要求回答，不要多说。"},
                                  {"role": "user", "content": "用一句话介绍杭州。"}]},
    {"name": "chat-tools", "tools": TOOLS, "messages": [
        {"role": "user", "content": "帮我在 11 月 14 日下午三点建一个线上会议，标题叫「引擎评审」，参加的人有甲和乙。"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "set_meeting", "arguments": '{"title": "引擎评审", "day": 14, "hour": 15.5, "online": true, "people": ["甲", "乙"], "note": null}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true, "id": "m-77"}'},
        {"role": "user", "content": "再搜一下标题里有「发票」的邮件，最多五封。"}]},
    {"name": "chat-long", "messages": [{"role": "system", "content": "你是一个邮件分拣助手。只按要求回答，不要多说。"},
                                       {"role": "user", "content": LONG + "哪几封说的是周三？只列编号。"}]},
]


class Tap:
    """包住一层，记下它的输出，别的照旧。"""

    def __init__(self, layer, sink: list):
        self._layer = layer
        self._sink = sink

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __call__(self, *a, **kw):
        out = self._layer(*a, **kw)
        self._sink.append(out[0] if isinstance(out, tuple) else out)
        return out


def find_stack(model):
    """找到放着各层的那个模块（它有 layers、embed_tokens、norm）。"""
    for _, m in model.named_modules():
        if isinstance(m.get("layers"), list) and "embed_tokens" in m and "norm" in m:
            return m
    raise SystemExit("这个模型的结构不认识：找不到带 layers、embed_tokens、norm 的模块")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--greedy-tokens", type=int, default=200)
    ap.add_argument("--full-positions", type=int, default=64)
    a = ap.parse_args()

    import torch_stub  # noqa: F401  先于 mlx_lm：环境里没有 torch
    from messages import plain_messages
    import mlx.core as mx
    import mlx_lm
    from mlx_lm import load, stream_generate

    model, tok = load(a.model)
    model.eval()
    stack = find_stack(model)
    sink: list = []
    layers = stack["layers"]
    stack["layers"] = [Tap(l, sink) for l in layers]

    def forward(ids, cache=None):
        return model(mx.array([ids]), cache=cache)

    arrays, meta = {}, {"model": os.path.basename(os.path.normpath(a.model)), "mlx": mx.__version__,
                        "mlx_lm": mlx_lm.__version__, "layers": len(layers), "prompts": []}
    for i, p in enumerate(PROMPTS):
        if "messages" in p:
            # 和引擎一样：历史里工具调用的参数先从 JSON 字符串解成对象；工具定义原样给模板
            kw = {"tools": p["tools"]} if p.get("tools") else {}
            ids = tok.apply_chat_template(plain_messages(p["messages"]), add_generation_prompt=True, enable_thinking=False, **kw)
        else:
            ids = tok.encode(p["text"])
        ids = [int(t) for t in ids]
        full = len(ids) <= a.full_positions

        def keep(x):
            x = x[0] if full else x[0, -1:]
            return x.astype(mx.float32)

        # 一遍整段前向，取各层输出
        sink.clear()
        logits = forward(ids)
        arrays[f"p{i}.embed"] = keep(stack["embed_tokens"](mx.array([ids])))
        for j, h in enumerate(sink):
            arrays[f"p{i}.layer{j}"] = keep(h)
        arrays[f"p{i}.norm"] = keep(stack["norm"](sink[-1]))
        last = logits[0, -1].astype(mx.float32)
        arrays[f"p{i}.logits"] = last
        logp = last - mx.logsumexp(last)
        order = mx.argsort(-logp)[:20]
        mx.eval(arrays, logp, order)
        top = [{"token": int(t), "logprob": float(logp[int(t)])} for t in order.tolist()]

        # 贪心接着生成：带缓存、一次一个 token，和引擎的走法一样
        cache = model.make_cache()
        out = forward(ids, cache)
        greedy = []
        eos = set(tok.eos_token_ids) if hasattr(tok, "eos_token_ids") else {tok.eos_token_id}
        for _ in range(a.greedy_tokens):
            t = int(mx.argmax(out[0, -1]).item())
            greedy.append(t)
            if t in eos:
                break
            out = forward([t], cache)
        sink.clear()

        # mlx-lm 自己的生成循环（先分段预填充，最后一个 token 单独一步）：算的分段不同，个别 token 会和上面那种不一样
        stream = {}
        for step in (2048, 512):
            toks, reason = [], None
            for r in stream_generate(model, tok, ids, max_tokens=a.greedy_tokens, prefill_step_size=step):
                toks.append(int(r.token))
                reason = r.finish_reason
            if reason == "stop":
                toks = toks[:-1]        # 最后一个是结束符
            stream[str(step)] = {"tokens": toks, "finish": reason}
        sink.clear()

        meta["prompts"].append({"name": p["name"], **{k: p[k] for k in ("text", "messages", "tools") if k in p}, "tokens": ids,
                                "positions": "all" if full else "last", "top": top, "greedy": greedy,
                                "greedy_text": tok.decode(greedy), "generate": stream})
        print(f"{p['name']}: {len(ids)} token，贪心 {len(greedy)} 个", flush=True)

    os.makedirs(a.out, exist_ok=True)
    mx.save_safetensors(os.path.join(a.out, "ref.safetensors"), arrays)
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"写到 {a.out}：{len(arrays)} 个数组")


if __name__ == "__main__":
    main()
