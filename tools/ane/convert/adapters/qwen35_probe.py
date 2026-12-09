"""Qwen3.5（0.8B、9B）的文字生成放神经引擎要多久：读提示、出字各一步的用时。只为量，不进引擎。

    python tools/ane/convert/adapt.py --adapter qwen35_probe --model <Qwen3.5-…-4bit> --out <包目录> \
        [--opt layers=0:4] [--opt extend=1,128] [--opt kv=256] [--opt head=1] [--steps build,convert,place,verify]

  layers  只转这几层（左闭右开，默认全部）。输入是上一层出来的隐状态（第 0 层接嵌入），输出全部位置的隐状态 h（没归一化），
          下一段接着用；状态（DeltaNet 的递归状态、卷积尾巴、注意力的 K/V）只是这几层的。
  extend  extend_t{T}：从前文状态往后接 T 个 token。默认 8、128：T=128 是读一段 128 个 token 的提示；出字的一步用 T=8
          （只有 1 个是真的，其余补齐）。T=1 在神经引擎上算错（同一个包在 CPU 上对，第 0 层 DeltaNet 的输出就偏了），
          而神经引擎一次调用的时间主要花在读权重上，接 8 个和接 1 个差不多。
  head    1：只转输出层 head_b1（归一化之后的隐状态 → 整张 logits 和 logsumexp）。9B 的输出层不和嵌入表共用，用 lm_head。

层的写法、ANE 上绕开的坑都和 qwen35_scorer 一样（直接用它的 DeltaLayer、AttnLayer、Head）。另外：9B 的 DeltaNet 是 16 个
k 头、32 个 v 头，q、k 每个头复制给相邻的两个 v 头再算（同 mlx-lm 的 mx.repeat）；配置里不要求 k、v 头数相等，也不要求输出层
和嵌入表共用（见 Cfg）。
整个模型走一步 ≈ 各段 extend 加起来 + 输出层。9B 有 32 层，每 4 层是 3 层 DeltaNet + 1 层注意力，只转一段（4 层），乘 8 推算。
verify：一段样文的嵌入（层从 0 开始时）或随机的隐状态，torch fp32 先接 128 个 token 当前文，各函数从这个状态往后接，
Core ML（CPU_AND_NE）对 torch fp32 逐个输出比。比的是同一份 torch 写法：余弦只说明转换没走样，不说明和原模型（mlx-lm）
算的一样；拿来量用时够用。用到的输入存进包目录的 feeds.npz，tools/ane/convert/time_package.py 在别的机器上（不用 torch）
拿它量用时。
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

CONVERT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # tools/ane/convert
if CONVERT not in sys.path:
    sys.path.insert(0, CONVERT)

from adapt import Function, run_torch, time_calls, verify_against_torch  # noqa: E402
from adapters import qwen35_scorer as S  # noqa: E402
from qwen35_weights import NEG, Embedding, QwenWeights, dequant, load_tokenizer, rope_cos_sin  # noqa: E402

KIND = "probe"
PREFIX_TOKENS = 128


def _opts(opts: dict) -> dict:
    layers = opts.get("layers", "")
    a, b = (int(x) for x in layers.split(":")) if layers else (0, None)
    return {"layers": (a, b), "extend": [int(x) for x in str(opts.get("extend", "8,128")).split(",") if x],
            "kv": int(opts.get("kv", 256)), "chunk": int(opts.get("chunk", 8)), "head": opts.get("head", "0") == "1"}


class Cfg:
    """同 qwen35_scorer.Cfg 的各项，但不断言 k 头数 = v 头数、输出层和嵌入表共用（9B 两样都不是）。"""

    def __init__(self, model_dir: str):
        c = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        t = c.get("text_config", c)
        self.hidden = t["hidden_size"]
        self.inter = t["intermediate_size"]
        self.eps = t["rms_norm_eps"]
        self.vocab = t["vocab_size"]
        self.n_layers = t["num_hidden_layers"]
        self.interval = t.get("full_attention_interval", 4)
        self.types = ["attn" if (i + 1) % self.interval == 0 else "delta" for i in range(self.n_layers)]
        self.nh, self.nkv, self.hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
        rp = t.get("rope_parameters") or {}
        self.rot = int(self.hd * rp.get("partial_rotary_factor", 0.25))
        self.theta = float(rp.get("rope_theta", 1e7))
        self.hk, self.hv = t["linear_num_key_heads"], t["linear_num_value_heads"]
        self.dk, self.dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
        self.ck = t["linear_conv_kernel_dim"]
        self.key_dim, self.value_dim = self.hk * self.dk, self.hv * self.dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        assert self.hv % self.hk == 0 and self.dk == self.dv, "v 头数要是 k 头数的整数倍，k、v 每头一样宽"


@contextlib.contextmanager
def _shared_k(r: int):
    """k 头比 v 头少时（9B：16 对 32，r = 2），只在这一次 forward 里把 qwen35_scorer.delta_core 换成先把 q、k 每个头
    复制给相邻的 r 个 v 头、再照原来的算的版本，出来就换回去。DeltaLayer.mix 调的是 qwen35_scorer 模块里的 delta_core。
    r 跟着各自的配置走，是 Python 的常数（trace 时不能从张量的形状算）；r = 1 什么都不换，qwen35_scorer 自己的转换不受影响"""
    if r == 1:
        yield
        return
    core = S.delta_core

    def shared(q, k, v, beta, lg, s, ctx, geo, H, D, want_state):
        hk = H // r

        def rep(x):
            x = x.reshape(1, hk, 1, D * geo.N)
            return torch.cat([x] * r, dim=2).reshape(1, hk * r * D, 1, geo.N)
        return core(rep(q), rep(k), v, beta, lg, s, ctx, geo, H, D, want_state)

    S.delta_core = shared
    try:
        yield
    finally:
        S.delta_core = core


def head_matrix(W: QwenWeights) -> np.ndarray:
    """输出层的权重：有 lm_head 用 lm_head（9B），没有就和嵌入表共用（0.8B）"""
    full = "language_model.lm_head.weight"
    if full in W.where:
        base = "language_model.lm_head."
        return dequant(W.where[full].get(full), W.where[base + "scales"].get(base + "scales"),
                       W.where[base + "biases"].get(base + "biases"), W.bits, W.group)
    return W.get("embed_tokens.weight")


class Slice(nn.Module):
    """几层（或只有输出层）的权重。"""

    def __init__(self, model_dir: str, o: dict):
        super().__init__()
        self.cfg = cfg = Cfg(model_dir)
        self.repeat = cfg.hv // cfg.hk         # v 头数 ÷ k 头数（_shared_k）
        W = QwenWeights(model_dir)
        a, b = o["layers"]
        b = cfg.n_layers if b is None else b
        self.range = (a, b)
        if o["head"]:
            self.types, self.layers = [], nn.ModuleList()
            self.head = S.Head(head_matrix(W))
        else:
            self.types = cfg.types[a:b]
            self.layers = nn.ModuleList((S.DeltaLayer if cfg.types[i] == "delta" else S.AttnLayer)(W, i, cfg) for i in range(a, b))
            self.head = None


class SliceFn(nn.Module):
    """extend：x、cos、sin、kv_mask、valid、sel_conv、各层状态 → 各层新状态、全部位置的 h。head：h → logits、lse。"""

    def __init__(self, body: Slice, geo: S.Geo):
        super().__init__()
        self.body, self.geo = body, geo
        for k, v in S._consts(geo).items():
            self.register_buffer(k, v)

    def forward(self, *args):
        b, geo = self.body, self.geo
        if geo.mode == "head":
            return b.head.logits_lse(args[0])
        ctx = {k: getattr(self, k) for k in S.CONST_KEYS}
        x, ctx["cos"], ctx["sin"], ctx["kv_mask"], ctx["valid"], ctx["sel_conv"] = args[:6]
        nd, na = b.types.count("delta"), b.types.count("attn")
        rest = args[6:]
        St, Cs, K, V = rest[:nd], rest[nd:2 * nd], rest[2 * nd:2 * nd + na], rest[2 * nd + na:2 * nd + 2 * na]
        h = x
        s_out, c_out, k_new, v_new = [], [], [], []
        di = ai = 0
        with _shared_k(b.repeat):
            for layer in b.layers:
                if isinstance(layer, S.DeltaLayer):
                    h, so, co = layer(h, St[di], Cs[di], ctx, geo)
                    s_out.append(so)
                    c_out.append(co)
                    di += 1
                else:
                    h, kn, vn = layer(h, K[ai], V[ai], ctx, geo)
                    k_new.append(kn)
                    v_new.append(vn)
                    ai += 1
        return (*s_out, *c_out, *k_new, *v_new, h)


def io_spec(body: Slice, geo: S.Geo):
    cfg = body.cfg
    if geo.mode == "head":
        return [("h", (1, cfg.hidden, 1, geo.B), "fp16")], ["logits", "lse"]
    nd, na = body.types.count("delta"), body.types.count("attn")
    N, L = geo.N, geo.L
    ins = [("x", (1, cfg.hidden, 1, N), "fp16"), ("cos", (1, cfg.rot, 1, N), "fp16"), ("sin", (1, cfg.rot, 1, N), "fp16"),
           ("kv_mask", (1, L, 1, 1), "fp16"), ("valid", (1, 1, 1, N), "fp16"), ("sel_conv", (1, cfg.ck - 1, N + cfg.ck - 1), "fp16")]
    ins += [(f"s{i}", (1, cfg.hv, cfg.dv, cfg.dk), "fp16") for i in range(nd)]
    ins += [(f"c{i}", (1, cfg.ck - 1, 1, cfg.conv_dim), "fp16") for i in range(nd)]
    ins += [(f"k{j}", (1, cfg.nkv * cfg.hd, 1, L), "fp16") for j in range(na)]
    ins += [(f"v{j}", (1, cfg.nkv * cfg.hd, 1, L), "fp16") for j in range(na)]
    outs = [f"s{i}_out" for i in range(nd)] + [f"c{i}_out" for i in range(nd)] + [f"k{j}_new" for j in range(na)] + \
           [f"v{j}_new" for j in range(na)] + ["h"]
    return ins, outs


_BODY = {}


def body_for(model_dir: str, o: dict) -> Slice:
    key = (model_dir, o["layers"], o["head"])
    if key not in _BODY:
        torch.set_num_threads(8)
        _BODY[key] = Slice(model_dir, o).eval()
    return _BODY[key]


def geos(o: dict) -> list:
    if o["head"]:
        return [("head_b1", S.Geo("head", 1, 1, o["kv"], o["chunk"]))]
    return [(f"extend_t{T}", S.Geo("extend", 1, T, o["kv"], o["chunk"])) for T in o["extend"]]


def functions(model_dir: str, opts: dict) -> list:
    o = _opts(opts)
    body = body_for(model_dir, o)
    fns = []
    for name, geo in geos(o):
        ins, outs = io_spec(body, geo)
        meta = {"op": geo.mode, "seq": geo.T, "kv": geo.L, "layers": list(body.range)}
        if geo.mode == "extend":
            meta["chunk"] = geo.C
        fns.append(Function(name, SliceFn(body, geo), ins, outs, meta))
    return fns


def runtime_meta(model_dir: str, opts: dict) -> dict:
    o = _opts(opts)
    cfg = Cfg(model_dir)
    a, b = o["layers"]
    b = cfg.n_layers if b is None else b
    return {"probe": "只为量用时，不进引擎", "n_layers": cfg.n_layers, "hidden": cfg.hidden, "vocab": cfg.vocab,
            "layers": [] if o["head"] else [a, b], "layer_types": [] if o["head"] else cfg.types[a:b], "head": o["head"],
            "kv_cap": o["kv"], "chunk": o["chunk"]}


# ---------------------------------------------------------------- 核对和计时的输入

def _ext_inputs(cfg, n: int, width: int, start: int) -> dict:
    tail = cfg.ck - 1
    valid = np.zeros((1, 1, 1, width), np.float16)
    valid[..., :n] = 1
    sel_conv = np.zeros((1, tail, width + tail), np.float16)
    for j in range(tail):
        sel_conv[0, j, n + j] = 1
    c, s = rope_cos_sin(range(start, start + width), cfg.rot, cfg.theta)
    return {"valid": valid, "sel_conv": sel_conv, "cos": c[None, :, None, :].astype(np.float16), "sin": s[None, :, None, :].astype(np.float16)}


def make_feeds(model_dir: str, opts: dict) -> dict:
    """{函数名: 输入}。extend：torch fp32 先从全零状态接 PREFIX_TOKENS 个 token 当前文，各函数从这个状态往后接满 T 个；
    head：随机的归一化隐状态。"""
    o = _opts(opts)
    body = body_for(model_dir, o)
    cfg = body.cfg
    rng = np.random.default_rng(0)
    if o["head"]:
        return {"head_b1": {"h": rng.standard_normal((1, cfg.hidden, 1, 1)).astype(np.float16)}}
    L = o["kv"]
    assert PREFIX_TOKENS + max(o["extend"]) <= L, "前文加上最长的 extend 要放得进 kv"
    tok = load_tokenizer(model_dir)
    ids = tok.encode(S.SAMPLE_TEXT)
    need = PREFIX_TOKENS + max(o["extend"])
    ids = (ids * (need // len(ids) + 1))[:need]

    def xs(span) -> np.ndarray:
        if body.range[0] == 0:
            x = Embedding(QwenWeights(model_dir)).rows(span)
        else:                                          # 中间的一段：没有真的上一段，用随机的隐状态（量用时不受影响）
            x = (rng.standard_normal((len(span), cfg.hidden)) * 0.5).astype(np.float16)
        return x.T[None, :, None, :].copy()

    nd, na = body.types.count("delta"), body.types.count("attn")
    state = {f"s{i}": np.zeros((1, cfg.hv, cfg.dv, cfg.dk), np.float16) for i in range(nd)}
    state.update({f"c{i}": np.zeros((1, cfg.ck - 1, 1, cfg.conv_dim), np.float16) for i in range(nd)})
    state.update({f"k{j}": np.zeros((1, cfg.nkv * cfg.hd, 1, L), np.float16) for j in range(na)})
    state.update({f"v{j}": np.zeros((1, cfg.nkv * cfg.hd, 1, L), np.float16) for j in range(na)})
    geo = S.Geo("extend", 1, PREFIX_TOKENS, L, o["chunk"])
    feed = {"x": xs(ids[:PREFIX_TOKENS]), "kv_mask": np.full((1, L, 1, 1), NEG, np.float16), **state,
            **_ext_inputs(cfg, PREFIX_TOKENS, PREFIX_TOKENS, 0)}
    ins, outs = io_spec(body, geo)
    out = run_torch(Function("prefix", SliceFn(body, geo), ins, outs), feed)
    after = {f"s{i}": np.asarray(out[f"s{i}_out"], np.float16) for i in range(nd)}
    after.update({f"c{i}": np.asarray(out[f"c{i}_out"], np.float16) for i in range(nd)})
    for j in range(na):
        for kind in ("k", "v"):
            a = np.zeros((1, cfg.nkv * cfg.hd, 1, L), np.float16)
            a[..., :PREFIX_TOKENS] = np.asarray(out[f"{kind}{j}_new"], np.float16)
            after[f"{kind}{j}"] = a
    kv_mask = np.full((1, L, 1, 1), NEG, np.float16)
    kv_mask[0, :PREFIX_TOKENS] = 0
    feeds = {}
    for name, g in geos(o):
        span = ids[PREFIX_TOKENS:PREFIX_TOKENS + g.T]
        feeds[name] = {"x": xs(span), "kv_mask": kv_mask, **after, **_ext_inputs(cfg, g.T, g.T, PREFIX_TOKENS)}
    return feeds


def save_feeds(pkg_dir: str, feeds: dict) -> None:
    np.savez(os.path.join(pkg_dir, "feeds.npz"), **{f"{fn}/{k}": v for fn, d in feeds.items() for k, v in d.items()})


def verify(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    t0 = time.time()
    feeds = make_feeds(model_dir, opts)
    save_feeds(pkg_dir, feeds)
    res = verify_against_torch(pkg_dir, functions(model_dir, opts), feeds, detail=("h", "logits", "lse"))
    res["secs"] = round(time.time() - t0, 1)
    return res


def bench(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    return time_calls(pkg_dir, make_feeds(model_dir, opts), reps=int(opts.get("reps", 12)))
