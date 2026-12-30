"""Qwen4（qwen4_moe）一层里放神经引擎的那一段要多久：只为量，不进引擎。

    python tools/ane/convert/adapt.py --adapter qwen4_mixer_probe --model <Qwen4-35B-A3B-…> --out <包目录> \
        [--opt delta=0] [--opt attn=3] [--opt extend=1,8] [--opt kv=2048] [--steps build,convert,place,verify,bench]

Qwen4 的一层是：几路表示混成一路 → 混合层（线性注意力或注意力）→ 加回各路 → 再混成一路 → 专家前馈 → 加回各路。
专家按路由现挑，权重不是编译时的常量，留在 GPU；其余的权重固定，可以放神经引擎。所以出字时一层在神经引擎上的那一段是：

    上一层专家的输出加回各路 → 这一层的混合 → 混合层 → 加回 → 给专家的那一路（连同加回专家输出用的各路权重）

一层调一次，两次调用之间是 GPU 上的专家。这里每种层各转一个这样的函数：

  delta_t{T}  线性注意力层（--opt delta=层号）。输入 h（各路并排）、e 和 ew（上一层专家的输出和加回的权重）、递推状态、卷积尾巴；
              输出 h、m（给专家的一路）、ew（加回专家输出用的权重）、新状态。
  attn_t{T}   注意力层（--opt attn=层号）。另收 cos、sin、前文的 key、value（kv 个，引擎挑好块取出来的）和它们的 mask；
              另出新的 key、value 和打分头的投影 idx（挑块在主机上做）。

T 是一次算几个位置。层的写法（1×1 卷积、按头拆开的注意力、fp16 下不溢出的归一和 DeltaNet 的分块）用 qwen35_scorer 的；
带 n-gram 表的层（第 2 层）这里不转：表的那一项是主机按行读出来的，另算。

verify：随机的各路表示，torch fp32 先走一步 T=8 得到状态，各函数从这个状态往后接；Core ML（CPU_AND_NE）对 torch fp32 逐个输出比。
比的是同一份 torch 写法在 fp16、神经引擎上走样多少，不说明和引擎（MLX）算的一样：输入是随机数，不是真的隐状态。
用到的输入存进包目录的 feeds.npz，time_package.py 拿它量用时。
"""
from __future__ import annotations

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

import blocks  # noqa: E402
from adapt import Function, run_torch, time_calls, verify_against_torch  # noqa: E402
from adapters import qwen35_scorer as S  # noqa: E402
from adapters.qwen35_probe import _shared_k  # noqa: E402
from qwen35_weights import QwenWeights, rope_cos_sin  # noqa: E402

KIND = "probe"


def _opts(opts: dict) -> dict:
    return {"delta": int(opts.get("delta", 0)), "attn": int(opts.get("attn", 3)),
            "extend": [int(x) for x in str(opts.get("extend", "1,8")).split(",") if x],
            "kv": int(opts.get("kv", 2048)), "chunk": int(opts.get("chunk", 8)),
            "only": [x for x in str(opts.get("kinds", "delta,attn")).split(",") if x]}


class Weights(QwenWeights):
    """Qwen4 的权重是混合位数的：每个矩阵的位数和组宽在 config.json 的 quantization 里按名字记着。反量化交给 MLX 自己做。"""

    def get(self, name: str, rows=None) -> np.ndarray:
        full = self.PRE + name
        if not (full.endswith(".weight") and full[:-len("weight")] + "scales" in self.where):
            return self.where[full].get(full, rows)
        import mlx.core as mx
        base = full[:-len("weight")]
        q = self.config.get("quantization") or {}
        per = q.get(base[:-1]) or {}
        bits, group = int(per.get("bits", self.bits)), int(per.get("group_size", self.group))
        w = mx.array(self.where[full].get(full))
        s = mx.array(self.where[base + "scales"].get(base + "scales"))
        b = mx.array(self.where[base + "biases"].get(base + "biases"))
        return np.array(mx.dequantize(w, s, b, group_size=group, bits=bits).astype(mx.float32))


class Cfg:
    def __init__(self, model_dir: str):
        c = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        t = c.get("text_config", c)
        self.hidden = t["hidden_size"]
        self.eps = t["rms_norm_eps"]
        self.types = ["delta" if x == "linear_attention" else "attn" for x in t["layer_types"]]
        self.table_layers = list(t.get("ple_layer_ids", []))
        self.nh, self.nkv, self.hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
        rp = t.get("rope_parameters") or {}
        self.rot = int(self.hd * rp.get("partial_rotary_factor", 0.25))
        self.theta = float(rp.get("rope_theta", 1e7))
        self.hk, self.hv = t["linear_num_key_heads"], t["linear_num_value_heads"]
        self.dk, self.dv = t["linear_key_head_dim"], t["linear_value_head_dim"]
        self.ck = t["linear_conv_kernel_dim"]
        self.key_dim, self.value_dim = self.hk * self.dk, self.hv * self.dv
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.streams, self.lowrank = t["hc_count"], t["hc_lowrank"]
        self.wide = self.streams * self.hidden
        self.index_dim = (t["indexer_n_heads"] + 1) * t["indexer_head_dim"]
        self.sigmoid_gate = t.get("output_gate_type") == "sigmoid"
        assert self.hv % self.hk == 0 and self.dk == self.dv


class Streams(nn.Module):
    """几路表示的混合和加回（引擎的 Qwen4.GatedResidual）。h 是 [1, 路数 × hidden, 1, N]。"""

    def __init__(self, W: Weights, p: str, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("scale", (1 + torch.from_numpy(W.get(p + "hc_norm.weight").astype(np.float32))).reshape(1, -1, 1, 1))
        self.down = blocks.Linear(W.get(p + "input_mix_weight_down.weight"))
        self.up = blocks.Linear(W.get(p + "input_mix_weight_up.weight"))
        self.inject = blocks.Linear(W.get(p + "block_inject_weight.weight"))

    def forward(self, h):
        cfg = self.cfg
        n = float(cfg.streams)
        normed = torch.cat([S._norm(x, 1, cfg.eps, mean=True) for x in torch.split(h, cfg.hidden, dim=1)], dim=1) * self.scale
        gate = S.sigmoid(self.up(S.silu(self.down(normed) / n)))
        parts = torch.split(gate * normed, cfg.hidden, dim=1)
        mixed = parts[0]
        for x in parts[1:]:
            mixed = mixed + x
        return mixed / n, 2.0 * S.sigmoid(self.inject(normed) / n)

    def add(self, branch, h, weights):
        """分支的输出 [1, hidden, 1, N] 乘各路的权重 [1, 路数, 1, N]，加回 h。"""
        hs = torch.split(h, self.cfg.hidden, dim=1)
        ws = torch.split(weights, 1, dim=1)
        return torch.cat([x + branch * w for x, w in zip(hs, ws)], dim=1)


class DeltaMixer(S.DeltaLayer):
    """线性注意力的混合层：qwen35_scorer.DeltaLayer 去掉层前的归一和 MLP（Qwen4 的归一在几路混合里）。"""

    def __init__(self, W: Weights, i: int, cfg: Cfg):
        nn.Module.__init__(self)
        a = f"layers.{i}.linear_attn."
        self.cfg = cfg
        parts = [W.get(a + n) for n in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight")]
        self.splits = [x.shape[0] for x in parts]
        self.proj = blocks.Linear(np.concatenate(parts, 0))
        cw = W.get(a + "conv1d.weight")[:, :, 0]
        self.register_buffer("cw", torch.from_numpy(np.ascontiguousarray(cw.T)).float().reshape(cfg.ck, 1, 1, 1, cfg.conv_dim))
        self.register_buffer("negA", -torch.exp(torch.from_numpy(W.get(a + "A_log").astype(np.float32))).reshape(1, -1, 1, 1))
        self.register_buffer("dtb", torch.from_numpy(W.get(a + "dt_bias").astype(np.float32)).reshape(1, -1, 1, 1))
        self.register_buffer("nw", torch.from_numpy(W.get(a + "norm.weight").astype(np.float32)))
        self.out = blocks.Linear(W.get(a + "out_proj.weight"))

    def forward(self, x, s, c, ctx, geo):
        qkv, z, a, b = torch.split(self.proj(x), self.splits, dim=1)
        y, s_out, c_out = self.mix(qkv, a, b, s, c, ctx, geo)
        gate = S.sigmoid(z) if self.cfg.sigmoid_gate else S.silu(z)
        return self.out(y * gate), s_out, c_out


class AttnMixer(nn.Module):
    """注意力的混合层：前文的 key、value 是引擎挑好块取出来的（kv 个），这里只算 新位置 对 前文 + 新位置。
    另出打分头的投影（挑块在主机上做）。"""

    def __init__(self, W: Weights, i: int, cfg: Cfg):
        super().__init__()
        a = f"layers.{i}.self_attn."
        self.cfg = cfg
        qw = W.get(a + "q_proj.weight").reshape(cfg.nh, 2, cfg.hd, cfg.hidden)       # 每头 [query; gate]
        rows = [qw[:, 0].reshape(-1, cfg.hidden), qw[:, 1].reshape(-1, cfg.hidden), W.get(a + "k_proj.weight"),
                W.get(a + "v_proj.weight"), W.get(a + "indexer.index_qk_proj.weight")]
        self.splits = [r.shape[0] for r in rows]
        self.proj = blocks.Linear(np.concatenate(rows, 0))
        self.qn = S.RMSNorm(W.get(a + "q_norm.weight"), eps=cfg.eps, offset=1.0)
        self.kn = S.RMSNorm(W.get(a + "k_norm.weight"), eps=cfg.eps, offset=1.0)
        self.o = blocks.Linear(W.get(a + "o_proj.weight"))

    def forward(self, x, Kp, Vp, ctx, geo):
        cfg = self.cfg
        q, gate, k, v, idx = torch.split(self.proj(x), self.splits, dim=1)
        cos, sin = ctx["cos"], ctx["sin"]
        qh = [blocks.apply_rope(self.qn(t), cos, sin, cfg.rot) for t in torch.split(q, cfg.hd, dim=1)]
        kh = [blocks.apply_rope(self.kn(t), cos, sin, cfg.rot) for t in torch.split(k, cfg.hd, dim=1)]
        vh = list(torch.split(v, cfg.hd, dim=1))
        kp, vp = torch.split(Kp, cfg.hd, dim=1), torch.split(Vp, cfg.hd, dim=1)
        scale = cfg.hd ** -0.5
        group = cfg.nh // cfg.nkv
        ein = lambda a_, b_: torch.einsum("bchq,bchk->bkhq", a_, b_)      # noqa: E731
        mix = lambda w, v_: torch.einsum("bkhq,bchk->bchq", w, v_)        # noqa: E731
        outs = []
        for i in range(cfg.nh):
            j = i // group
            qs = qh[i] * scale
            w = torch.softmax(torch.cat([ein(qs, kp[j]) + ctx["kv_mask"], ein(qs, kh[j]) + ctx["new_mask"]], dim=1), dim=1)
            w1, w2 = torch.split(w, [geo.L, geo.N], dim=1)
            outs.append(mix(w1, vp[j]) + mix(w2, vh[j]))
        y = self.o(torch.cat(outs, dim=1) * S.sigmoid(gate))
        return y, torch.cat(kh, dim=1), torch.cat(vh, dim=1), idx


class Segment(nn.Module):
    """一层在神经引擎上的那一段的权重。"""

    def __init__(self, model_dir: str, i: int):
        super().__init__()
        self.cfg = cfg = Cfg(model_dir)
        assert i not in cfg.table_layers, "带 n-gram 表的层这里不转"
        W = Weights(model_dir)
        self.index, self.kind = i, cfg.types[i]
        self.before_mixer = Streams(W, f"layers.{i}.attn_hyper_connection.", cfg)
        self.before_experts = Streams(W, f"layers.{i}.mlp_hyper_connection.", cfg)
        self.mixer = (DeltaMixer if self.kind == "delta" else AttnMixer)(W, i, cfg)
        self.repeat = cfg.hv // cfg.hk


class SegmentFn(nn.Module):
    def __init__(self, body: Segment, geo: S.Geo):
        super().__init__()
        self.body, self.geo = body, geo
        for k, v in S._consts(geo).items():
            self.register_buffer(k, v)

    def forward(self, *args):
        b, geo = self.body, self.geo
        ctx = {k: getattr(self, k) for k in S.CONST_KEYS}
        h, e, ew = args[:3]
        h = b.before_experts.add(e, h, ew)                 # 上一层专家的输出加回各路（权重是上一层算的，形状一样）
        x, w = b.before_mixer(h)
        if b.kind == "delta":
            ctx["valid"], ctx["sel_conv"], s, c = args[3:7]
            with _shared_k(b.repeat):
                y, s_out, c_out = b.mixer(x, s, c, ctx, geo)
            state = (s_out, c_out)
        else:
            ctx["cos"], ctx["sin"], ctx["kv_mask"], K, V = args[3:8]
            y, k_new, v_new, idx = b.mixer(x, K, V, ctx, geo)
            state = (k_new, v_new, idx)
        h = b.before_mixer.add(y, h, w)
        m, ew_out = b.before_experts(h)
        return (h, m, ew_out, *state)


def io_spec(body: Segment, geo: S.Geo):
    cfg, N, L = body.cfg, geo.N, geo.L
    ins = [("h", (1, cfg.wide, 1, N), "fp16"), ("e", (1, cfg.hidden, 1, N), "fp16"), ("ew", (1, cfg.streams, 1, N), "fp16")]
    if body.kind == "delta":
        ins += [("valid", (1, 1, 1, N), "fp16"), ("sel_conv", (1, cfg.ck - 1, N + cfg.ck - 1), "fp16"),
                ("s", (1, cfg.hv, cfg.dv, cfg.dk), "fp16"), ("c", (1, cfg.ck - 1, 1, cfg.conv_dim), "fp16")]
        outs = ["h_out", "m", "ew_out", "s_out", "c_out"]
    else:
        ins += [("cos", (1, cfg.rot, 1, N), "fp16"), ("sin", (1, cfg.rot, 1, N), "fp16"), ("kv_mask", (1, L, 1, 1), "fp16"),
                ("k", (1, cfg.nkv * cfg.hd, 1, L), "fp16"), ("v", (1, cfg.nkv * cfg.hd, 1, L), "fp16")]
        outs = ["h_out", "m", "ew_out", "k_new", "v_new", "idx"]
    return ins, outs


_BODY = {}


def body_for(model_dir: str, i: int) -> Segment:
    if (model_dir, i) not in _BODY:
        torch.set_num_threads(8)
        _BODY[(model_dir, i)] = Segment(model_dir, i).eval()
    return _BODY[(model_dir, i)]


def plan(model_dir: str, o: dict) -> list:
    """[(函数名, 层, 形状)]"""
    out = []
    for kind in o["only"]:
        for T in o["extend"]:
            out.append((f"{kind}_t{T}", o[kind], S.Geo("extend", 1, T, o["kv"], o["chunk"])))
    return out


def functions(model_dir: str, opts: dict) -> list:
    o = _opts(opts)
    fns = []
    for name, i, geo in plan(model_dir, o):
        body = body_for(model_dir, i)
        assert body.kind == name.split("_")[0], f"第 {i} 层是 {body.kind}"
        ins, outs = io_spec(body, geo)
        fns.append(Function(name, SegmentFn(body, geo), ins, outs, {"op": body.kind, "layer": i, "seq": geo.T, "kv": geo.L, "chunk": geo.C}))
    return fns


def runtime_meta(model_dir: str, opts: dict) -> dict:
    o = _opts(opts)
    cfg = Cfg(model_dir)
    return {"probe": "只为量用时，不进引擎", "hidden": cfg.hidden, "streams": cfg.streams, "delta_layer": o["delta"],
            "attn_layer": o["attn"], "kv": o["kv"], "chunk": o["chunk"]}


# ---------------------------------------------------------------- 核对和计时的输入

def make_feeds(model_dir: str, opts: dict) -> dict:
    o = _opts(opts)
    cfg = Cfg(model_dir)
    rng = np.random.default_rng(0)
    L, tail = o["kv"], cfg.ck - 1

    def base(T: int) -> dict:
        return {"h": rng.standard_normal((1, cfg.wide, 1, T)).astype(np.float16),
                "e": (rng.standard_normal((1, cfg.hidden, 1, T)) * 0.1).astype(np.float16),
                "ew": np.ones((1, cfg.streams, 1, T), np.float16)}

    def delta_extra(T: int, s, c) -> dict:
        sel = np.zeros((1, tail, T + tail), np.float16)
        for j in range(tail):
            sel[0, j, T + j] = 1
        return {"valid": np.ones((1, 1, 1, T), np.float16), "sel_conv": sel, "s": s, "c": c}

    def attn_extra(T: int, start: int, k, v) -> dict:
        c, s = rope_cos_sin(range(start, start + T), cfg.rot, cfg.theta)
        return {"cos": c[None, :, None, :].astype(np.float16), "sin": s[None, :, None, :].astype(np.float16),
                "kv_mask": np.zeros((1, L, 1, 1), np.float16), "k": k, "v": v}

    feeds = {}
    by_name = {f.name: f for f in functions(model_dir, opts)}
    if "delta" in o["only"]:
        body = body_for(model_dir, o["delta"])
        geo = S.Geo("extend", 1, 8, L, o["chunk"])
        ins, outs = io_spec(body, geo)
        zero = delta_extra(8, np.zeros((1, cfg.hv, cfg.dv, cfg.dk), np.float16), np.zeros((1, tail, 1, cfg.conv_dim), np.float16))
        out = run_torch(Function("prefix", SegmentFn(body, geo), ins, outs), {**base(8), **zero})
        s, c = np.asarray(out["s_out"], np.float16), np.asarray(out["c_out"], np.float16)
        for T in o["extend"]:
            feeds[f"delta_t{T}"] = {**base(T), **delta_extra(T, s, c)}
    if "attn" in o["only"]:
        # 前文的 key：单位长度上下的随机向量（真的 key 过了归一）；value：随机数
        k = rng.standard_normal((1, cfg.nkv * cfg.hd, 1, L)).astype(np.float16)
        v = (rng.standard_normal((1, cfg.nkv * cfg.hd, 1, L)) * 0.5).astype(np.float16)
        for T in o["extend"]:
            feeds[f"attn_t{T}"] = {**base(T), **attn_extra(T, L, k, v)}
    return {k_: v_ for k_, v_ in feeds.items() if k_ in by_name}


def save_feeds(pkg_dir: str, feeds: dict) -> None:
    np.savez(os.path.join(pkg_dir, "feeds.npz"), **{f"{fn}/{k}": v for fn, d in feeds.items() for k, v in d.items()})


def verify(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    t0 = time.time()
    feeds = make_feeds(model_dir, opts)
    save_feeds(pkg_dir, feeds)
    res = verify_against_torch(pkg_dir, functions(model_dir, opts), feeds, detail=("h_out", "m", "ew_out", "s_out", "k_new", "idx"))
    res["secs"] = round(time.time() - t0, 1)
    return res


def bench(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    return time_calls(pkg_dir, make_feeds(model_dir, opts), reps=int(opts.get("reps", 30)))
