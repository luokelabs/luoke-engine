#!/usr/bin/env python3
"""读概率的对照实现：用 mlx-lm 把 /v1/decisions 的一条请求照契约 §8 算一遍，结果写到标准输出（JSON）。

    python tools/decide_reference.py --model <模型目录> --request <请求体的 JSON 文件> [--prefill-step-size 2048]

提示词的拼法、分段的办法（共同的开头先算，在系统提示结束处、最后一条用户消息之前断开；每道题最后一个 token 单独一步）
都和引擎一样，所以概率应该对得上。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "luoke_engine"))
LETTERS = [chr(65 + i) for i in range(26)]


def block(question: str, options: list) -> str:
    return question + "\n\n" + "".join(f"{LETTERS[i]}. {o}\n" for i, o in enumerate(options)) + "\n只回答一个字母。"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--request", required=True)
    ap.add_argument("--prefill-step-size", type=int, default=2048)
    a = ap.parse_args()

    import torch_stub  # noqa: F401
    import mlx.core as mx
    from mlx_lm import load
    from messages import plain_messages

    body = json.load(open(a.request, encoding="utf-8"))
    model, tok = load(a.model)
    model.eval()
    ctk = dict(body.get("chat_template_kwargs") or {})
    ctk["enable_thinking"] = False
    messages = plain_messages(body["messages"])

    def checkpoints(turn, prompt):
        """共同的开头里断开的位置：系统提示结束处、最后一条用户消息之前（同引擎的 Chat.checkpoints）。"""
        def end(probe):
            head = [int(t) for t in tok.apply_chat_template(probe, add_generation_prompt=False, **ctk)]
            k = next((i for i, (x, y) in enumerate(zip(head, prompt)) if x != y), None)
            return k if k is not None and 0 < k < len(prompt) else None
        if not turn or turn[-1].get("role") != "user":
            return []
        points = []
        systems = next((i for i, m in enumerate(turn) if m.get("role") != "system"), len(turn))
        if systems > 0:
            k = end(turn[:systems] + [{"role": "user", "content": ""}])
            if k:
                points.append(k)
        if len(turn) > systems + 1:
            k = end(turn[:-1] + [{"role": "user", "content": ""}])
            if k and k > (points[-1] if points else 0):
                points.append(k)
        return points

    items = []
    first_turn = None
    for n, q in enumerate(body["questions"]):
        opts = q.get("options")
        ids = None if opts is None else [o["id"] if isinstance(o, dict) and "id" in o else LETTERS[i] for i, o in enumerate(opts)]
        texts = ["是", "否"] if opts is None else [o["text"] if isinstance(o, dict) else o for o in opts]
        turn = copy.deepcopy(messages)
        ask = block(q["question"], texts)
        if turn and turn[-1].get("role") == "user":
            turn[-1]["content"] = turn[-1]["content"] + "\n\n" + ask
        else:
            turn.append({"role": "user", "content": ask})
        if first_turn is None:
            first_turn = turn
        prompt = [int(t) for t in tok.apply_chat_template(turn, add_generation_prompt=True, **ctk)]
        letters = [tok.encode(l, add_special_tokens=False) for l in LETTERS[:len(texts)]]
        assert all(len(t) == 1 for t in letters)
        items.append((q.get("id", str(n)), ids, prompt, [t[0] for t in letters]))

    shared = min(len(p) - 1 for _, _, p, _ in items)
    first = items[0][2]
    for _, _, p, _ in items[1:]:
        k = next((i for i, (x, y) in enumerate(zip(first, p)) if x != y), min(len(first), len(p)))
        shared = min(shared, k)

    def advance(tokens, cache, want_logits):
        stop = len(tokens) - 1 if want_logits else len(tokens)
        at = 0
        while at < stop:
            n = min(a.prefill_step_size, stop - at)
            model(mx.array([tokens[at:at + n]]), cache=cache)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
            at += n
        return model(mx.array([tokens[at:at + 1]]), cache=cache)[0, 0] if want_logits else None

    base = model.make_cache()
    at = 0
    for stop in [p for p in checkpoints(first_turn, first) if p < shared] + [shared]:
        if stop > at:
            advance(first[at:stop], base, False)
            at = stop
    answers = []
    for qid, ids, prompt, letters in items:
        logits = advance(prompt[shared:], copy.deepcopy(base), True)
        probs = mx.softmax(logits.astype(mx.float32), axis=-1)
        picked = [float(probs[t]) for t in letters]
        mass = sum(picked)
        out = {"id": qid, "mass": mass}
        if ids is None:
            out["probability"] = picked[0] / mass
        else:
            out["probabilities"] = {i: p / mass for i, p in zip(ids, picked)}
            out["choice"] = max(out["probabilities"], key=out["probabilities"].get)
        answers.append(out)
    json.dump({"answers": answers, "shared_prefix": shared, "prompt_tokens": shared + sum(len(p) - shared for _, _, p, _ in items)},
              sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
