"""Qwen3-ASR 声音编码器在神经引擎上为什么掉精度：每 6 层留一个出口，转成 Core ML，在神经引擎（和 CPU）上跑，逐个出口和 torch fp32 比余弦。
再换几种写法转，看哪种能把精度拉回来。

    python tools/ane/asr_encoder_precision.py --model <Qwen3-ASR 目录> --requests <请求 jsonl> --out <目录> \\
        [--variants base,gelu_tanh,ln_plain,attn_f32ish] [--limit 20]

写法：
- base：现在的（精确 gelu、按最大值缩放的 LayerNorm）；
- gelu_tanh：gelu 用 tanh 近似（神经引擎上 erf 可能是近似的）；
- ln_plain：LayerNorm 不先按最大值缩放（少一次除法和取倒数）；
- ln_mean_first：LayerNorm 先减均值再按最大值缩放；
- softmax_manual：softmax 自己写成 exp(x − max) / sum。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import blocks  # noqa: E402
import qwen3_asr as q  # noqa: E402
from coreml_build import Function, build_package, load_function, log  # noqa: E402

TAPS = (0, 6, 12, 18, 24)      # 出口：卷积和位置之后（0）、第 6、12、18、24 层之后；再加最后的投影


class LNPlain(nn.Module):
    def __init__(self, ln: q.LayerNorm):
        super().__init__()
        self.eps, self.w, self.b = ln.eps, ln.w, ln.b

    def forward(self, x):
        d = x - x.mean(dim=1, keepdim=True)
        return d * torch.rsqrt((d * d).mean(dim=1, keepdim=True) + self.eps) * self.w + self.b


class LNMeanFirst(nn.Module):
    def __init__(self, ln: q.LayerNorm):
        super().__init__()
        self.eps, self.w, self.b = ln.eps, ln.w, ln.b

    def forward(self, x):
        d = x - x.mean(dim=1, keepdim=True)
        m = d.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
        ds = d / m
        e = math.sqrt(self.eps) / m
        return ds * torch.rsqrt((ds * ds).mean(dim=1, keepdim=True) + e * e) * self.w + self.b


def gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


def softmax_manual(w, dim):
    m = w.amax(dim=dim, keepdim=True)
    e = torch.exp(w - m)
    return e / e.sum(dim=dim, keepdim=True)


class Tapped(nn.Module):
    """编码器（一个窗口），出各个出口的表示：[1, 宽度, 1, S] × len(TAPS)，再加最后的 emb"""

    def __init__(self, enc: q.Encoder, variant: str):
        super().__init__()
        self.enc, self.variant = enc, variant
        self.act = gelu_tanh if variant == "gelu_tanh" else F.gelu
        if variant in ("ln_plain", "ln_mean_first"):
            Cls = LNPlain if variant == "ln_plain" else LNMeanFirst
            for layer in enc.layers:
                layer.ln1, layer.ln2 = Cls(layer.ln1), Cls(layer.ln2)
            enc.ln_post = Cls(enc.ln_post)

    def layer(self, L, x, mask):
        h = L.ln1(x)
        if self.variant == "softmax_manual":
            qh = list(torch.split(L.q(h) * (1.0 / math.sqrt(L.hd)), L.hd, dim=1))
            ks, vs = torch.split(L.k(h), L.hd, dim=1), torch.split(L.v(h), L.hd, dim=1)
            outs = []
            for i in range(L.heads):
                w = torch.einsum("bchq,bchk->bkhq", qh[i], ks[i]) + mask
                outs.append(torch.einsum("bkhq,bchk->bchq", softmax_manual(w, 1), vs[i]))
            a = torch.cat(outs, dim=1)
        else:
            a = blocks.attention(L.q(h), L.k(h), L.v(h), mask, L.heads, L.heads, L.hd)
        x = x + L.o(a)
        return x + L.fc2(self.act(L.fc1(L.ln2(x))))

    def forward(self, mel, mask):
        e = self.enc
        x = mel
        for conv in e.convs:
            x = self.act(conv(x))
        C, ch, f, t = e.C, e.ch, e.f, q.POS_PER_CHUNK
        x = x.reshape(C, ch * f, t).permute(1, 0, 2).reshape(1, ch * f, 1, C * t)
        x = e.conv_out(x) + e.pos
        outs = [x]
        for i, L in enumerate(e.layers):
            x = self.layer(L, x, mask)
            if i + 1 in TAPS:
                outs.append(x)
        outs.append(e.proj2(self.act(e.proj1(e.ln_post(x)))))
        return tuple(outs)


def cos_stats(a, b, valid):
    a, b = a[0, :, 0, :valid], b[0, :, 0, :valid]
    c = (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12)
    return float(c.min()), float(np.median(c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="base,gelu_tanh,ln_plain,ln_mean_first,softmax_manual")
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()
    cfg, W = q.Cfg(a.model), q.Weights(a.model)
    reqs = [json.loads(l) for l in open(a.requests)][:a.limit]
    windows = []
    for r in reqs:
        wav = q.pcm(r)
        if len(wav) < 16000:
            wav = np.concatenate([wav, np.zeros(16000 - len(wav), np.float32)])
        windows += q.encoder_windows(q.logmel(wav, cfg.mels), cfg)
    ref_mod = Tapped(q.Encoder(W, cfg).eval(), "base").eval()
    with torch.no_grad():
        refs = [[o.numpy() for o in ref_mod(torch.from_numpy(m), torch.from_numpy(k))] for m, k, _ in windows]
    names = [f"tap{t}" for t in TAPS] + ["emb"]
    S = cfg.chunks_per_window * q.POS_PER_CHUNK
    res = {}
    for v in a.variants.split(","):
        mod = Tapped(q.Encoder(W, cfg).eval(), v).eval()
        # 这个写法在 fp32 下和原式差多少（近似本身带来的）
        with torch.no_grad():
            own = [[o.numpy() for o in mod(torch.from_numpy(m), torch.from_numpy(k))] for m, k, _ in windows]
        d = os.path.join(a.out, v)
        build_package([Function("encode", mod, [("mel", (cfg.chunks_per_window, 1, cfg.mels, q.CHUNK_FRAMES), "fp16"), ("mask", (1, S, 1, S), "fp16")],
                                names, {})], d, place=False)
        row = {"fp32_vs_base": {}}
        for j, n in enumerate(names):
            mins = [cos_stats(own[i][j], refs[i][j], w[2])[0] for i, w in enumerate(windows)]
            row["fp32_vs_base"][n] = round(min(mins), 5)
        for units in ("ane", "cpu"):
            m, load = load_function(d, "encode", units)
            per = {n: [] for n in names}
            for i, (mel, mask, valid) in enumerate(windows):
                out = m.predict({"mel": mel.astype(np.float16), "mask": mask.astype(np.float16)})
                for j, n in enumerate(names):
                    per[n].append(cos_stats(np.asarray(out[n], np.float32), refs[i][j], valid))
            row[units] = {n: {"min": round(min(x[0] for x in per[n]), 5), "median": round(statistics.median(x[1] for x in per[n]), 5)} for n in names}
        res[v] = row
        log(f"{v}: ane emb {row['ane']['emb']}，cpu emb {row['cpu']['emb']}；各出口 ane 最低 " + ", ".join(f"{n} {row['ane'][n]['min']}" for n in names))
        json.dump(res, open(os.path.join(a.out, "precision.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
