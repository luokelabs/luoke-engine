"""tok.py <model dir>: helpers to render and tokenize chat prompts offline with the model's own tokenizer and template."""
import json
import sys
from transformers import AutoTokenizer

_tok = None


def tok(model_dir):
    global _tok
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(model_dir)
    return _tok


def _norm(messages):
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.loads(c["function"]["arguments"])
                                                         if isinstance(c["function"].get("arguments"), str) else c["function"].get("arguments")))
                                    for c in m["tool_calls"]])
        out.append(m)
    return out


def ids(model_dir, messages, tools=None):
    t = tok(model_dir)
    messages = _norm(messages)
    s = t.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return t(s, add_special_tokens=False)["input_ids"]


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i
