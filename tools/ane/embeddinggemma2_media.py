"""EmbeddingGemma 2 的图片、声音两部分放到神经引擎上：图片编码器（Gemma 4 的视觉部分）、声音编码器（Gemma 4 的 Conformer）
各转一个 Core ML 多函数包；编码器出来的表示照引擎的做法填进提示词，交给现成的文字部分（插件 ane-embeddinggemma2 的
embed_s* 函数，它的逐层输入是在图里由 x 算的，所以媒体的表示直接放进 x 就行），整条在神经引擎上出向量。
和引擎（MLX，GPU）比向量和用时。实验用，不进引擎包。

    python tools/ane/embeddinggemma2_media.py build-vision --model <embeddinggemma-2 目录> --out <目录>
    python tools/ane/embeddinggemma2_media.py build-audio  --model <…> --out <目录>
    python tools/ane/embeddinggemma2_media.py check --model <…> --cases <mm 目录> [--vision <目录>] [--audio <目录>] [--text-plugin <插件目录>] [--torch]
    python tools/ane/embeddinggemma2_media.py bench --model <…> --cases <mm 目录> --vision <目录> --audio <目录> --text-plugin <插件目录>

结构照以前的 Swift 实现（git 历史里，提交 c08b7ed 及以前）的 EmbeddingGemma2Vision.swift、EmbeddingGemma2Audio.swift（它们照 mlx-vlm 的 gemma4），
按 blocks.py 的规矩改写：

图片（一个函数一个预算：70、280、560 个 token，块数 = 预算 × 9）：
  入 pixels [1, 768, 1, L]（0–1 的像素，每块 16×16×3）、place [1, 768, 1, L]（两张位置表查好、加好，补位是 0；查表在 CPU 上）、
  cos/sin [1, 64, 1, L]（头的前 32 维按 x、后 32 维按 y 转，每 32 维里前后两半换位）、mask [1, L, 1, L]（盖补位的 key）、
  pool [1, T, 1, L]（每 3×3 块取平均：第 t 行在属于第 t 格的真块上是 1/9）。出 [1, 512, 1, T]。
  注意力按 q_block_for(L) 个 query 一块算：预算 70 整段一次算，280 每块 320 个，560 每块 640 个（块的边界 16 对齐）。
声音（一个函数一个长度：特征 128、512、1120 帧，出 32、128、280 个位置）：
  入 feat [1, 1, F, 128]、valid0 [1, 1, F, 1]、valid1 [1, 1, F/2, 1]（两层降采样前把补的帧清零）、valid2 [1, 1, 1, T]、
  mask [1, T, 1, T]（每个位置只看自己和前面 11 个、不看补的）。出 [1, 512, 1, T]。
  分块的局部注意力写成整段的 [T, T]：内容项 q·k，相对位置项 q·R[i−j] 用 12 个常数的对角带矩阵乘出来
  （ANE 不接沿最后一维的错位切片，参照里的「错一格」技巧换成这个）；软上限 tanh(x/50)·50 之后再加 mask。
  夹住的线性层（ClippedLinear）的上下界照存的数；gradient_clipping（1e10）在 fp16 里不起作用，略过。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import blocks  # noqa: E402
from coreml_build import Function, build_package, load_function, log  # noqa: E402
import marks  # noqa: E402

NEG = blocks.NEG
VISION_BUDGETS = [70, 280, 560]
AUDIO_FRAMES = [128, 512, 1120]


def q_block_for(L: int) -> int:
    """图片注意力每块几个 query，按 key 的个数 L 定（0：整段一次算）：预算 70（L = 630）整段，280（L = 2520）320 一块，560（L = 5040）640 一块。"""
    if L <= 640:
        return 0
    return 320 if L <= 2520 else 640


class Weights:
    def __init__(self, model_dir: str):
        from safetensors import safe_open
        self.f = safe_open(os.path.join(model_dir, "model.safetensors"), "pt")
        self.keys = set(self.f.keys())
        self.prefix = "" if "language_model.embed_tokens.weight" in self.keys else "model."
        self.cfg = json.load(open(os.path.join(model_dir, "config.json")))

    def t(self, name: str) -> torch.Tensor:
        return self.f.get_tensor(self.prefix + name).float()

    def has(self, name: str) -> bool:
        return self.prefix + name in self.keys

    def rows(self, name: str, ids) -> np.ndarray:
        """词表的几行（bf16 → float32），不把整张表读进来"""
        sl = self.f.get_slice(self.prefix + name)
        return np.stack([sl[int(i):int(i) + 1].float().numpy()[0] for i in ids])


def lin(W: Weights, name: str) -> blocks.Linear:
    return blocks.Linear(W.t(name + ".weight"), W.t(name + ".bias") if W.has(name + ".bias") else None)


def gelu(x):
    return F.gelu(x, approximate="tanh")


# ---------------------------------------------------------------- 图片

def rotate_halves32(x: torch.Tensor) -> torch.Tensor:
    """头的 64 维分成 x、y 两段各 32 维，每段里前后两半换位、前半取负"""
    a, b = torch.chunk(x, 2, dim=1)
    return torch.cat([blocks.rotate_half(a), blocks.rotate_half(b)], dim=1)


class VisionLayer(nn.Module):
    def __init__(self, W: Weights, p: str, c: dict):
        super().__init__()
        eps = c.get("rms_norm_eps", 1e-6)
        self.heads, self.hd = c["num_attention_heads"], c["head_dim"]
        self.q, self.k, self.v, self.o = (lin(W, p + f"self_attn.{n}_proj.linear") for n in "qkvo")
        self.qn = blocks.RMSNorm(W.t(p + "self_attn.q_norm.weight"), eps)
        self.kn = blocks.RMSNorm(W.t(p + "self_attn.k_norm.weight"), eps)
        self.vn = blocks.RMSNorm(None, eps)
        self.gate, self.up, self.down = (lin(W, p + f"mlp.{n}_proj.linear") for n in ("gate", "up", "down"))
        self.n_in = blocks.RMSNorm(W.t(p + "input_layernorm.weight"), eps)
        self.n_post_attn = blocks.RMSNorm(W.t(p + "post_attention_layernorm.weight"), eps)
        self.n_pre_ff = blocks.RMSNorm(W.t(p + "pre_feedforward_layernorm.weight"), eps)
        self.n_post_ff = blocks.RMSNorm(W.t(p + "post_feedforward_layernorm.weight"), eps)

    def forward(self, x, cos, sin, mask, L: int, q_block: int):
        h = self.n_in(x)
        hd = self.hd
        qs = [self.qn(t) for t in torch.split(self.q(h), hd, dim=1)]
        qs = [t * cos + rotate_halves32(t) * sin for t in qs]
        ks = [self.kn(t) for t in torch.split(self.k(h), hd, dim=1)]
        k = torch.cat([t * cos + rotate_halves32(t) * sin for t in ks], dim=1)
        v = torch.cat([self.vn(t) for t in torch.split(self.v(h), hd, dim=1)], dim=1)
        if not q_block or q_block >= L:
            a = blocks.attention(None, k, v, mask, self.heads, self.heads, hd, scale=1.0, q_heads=qs)
        else:
            outs = []
            for q0 in range(0, L, q_block):
                q1 = min(L, q0 + q_block)
                outs.append(blocks.attention(None, k, v, mask[..., q0:q1], self.heads, self.heads, hd, scale=1.0,
                                             q_heads=[t[..., q0:q1] for t in qs]))
            a = torch.cat(outs, dim=3)
        x = x + self.n_post_attn(self.o(a))
        y = self.n_pre_ff(x)
        return x + self.n_post_ff(self.down(gelu(self.gate(y)) * self.up(y)))


class VisionTower(nn.Module):
    def __init__(self, W: Weights, L: int, q_block: int | None = None):
        super().__init__()
        c = W.cfg["vision_config"]
        self.L, self.q_block = L, q_block_for(L) if q_block is None else q_block
        self.inp = lin(W, "vision_tower.patch_embedder.input_proj")
        self.layers = nn.ModuleList(VisionLayer(W, f"vision_tower.encoder.layers.{i}.", c) for i in range(c["num_hidden_layers"]))
        self.scale = float(math.sqrt(c["hidden_size"]))
        self.norm = blocks.RMSNorm(None, c.get("rms_norm_eps", 1e-6))
        self.proj = lin(W, "embed_vision.embedding_projection")

    def forward(self, pixels, place, cos, sin, mask, pool):
        h = self.inp(pixels * 2.0 - 1.0) + place
        for layer in self.layers:
            h = layer(h, cos, sin, mask, self.L, self.q_block)
        pooled = torch.einsum("bchs,bphs->bchp", h, pool) * self.scale
        return self.proj(self.norm(pooled))


class VisionPrep:
    """CPU 这边：位置表查表、2D RoPE 的 cos/sin、mask、池化矩阵（照 EmbeddingGemma2Vision.callAsFunction）"""

    def __init__(self, W: Weights):
        c = W.cfg["vision_config"]
        self.table = W.f.get_tensor(W.prefix + "vision_tower.patch_embedder.position_embedding_table").float().numpy()   # [2, N, 768]
        self.hd, self.pool_k = c["head_dim"], c["pooling_kernel_size"]
        half = self.hd // 4
        base = float((c.get("rope_parameters") or {}).get("rope_theta", 100))
        self.timescale = np.power(np.float32(base), np.arange(half, dtype=np.float32) / np.float32(half)).astype(np.float32)

    def __call__(self, pixels: np.ndarray, positions: np.ndarray, L: int):
        """pixels [n, 768]、positions [n, 2]（补位是 −1），补到 L 块。返回各输入和真的 token 数"""
        n = pixels.shape[0]
        pad = np.zeros((L, 2), dtype=np.int64) - 1
        pad[:n] = positions
        padding = (pad == -1).all(-1)
        cl = np.maximum(pad, 0)
        px = np.zeros((L, pixels.shape[1]), dtype=np.float32)
        px[:n] = pixels
        place = self.table[0][cl[:, 0]] + self.table[1][cl[:, 1]]
        place[padding] = 0
        cs, ss = [], []
        for d in range(2):
            ang = cl[:, d].astype(np.float32)[:, None] / self.timescale[None, :]          # 补位按 0 算（参照里也是钳到 0）
            ang = pad[:, d].astype(np.float32)[:, None] / self.timescale[None, :]          # 参照用没钳过的位置转（补位 −1）
            cs.append(np.concatenate([np.cos(ang), np.cos(ang)], 1))
            ss.append(np.concatenate([np.sin(ang), np.sin(ang)], 1))
        cos = np.concatenate(cs, 1).T[None, :, None, :]
        sin = np.concatenate(ss, 1).T[None, :, None, :]
        mask = np.zeros((1, L, 1, L), dtype=np.float32)
        mask[0, padding, 0, :] = NEG
        k = self.pool_k
        T = L // (k * k)
        widest = cl[:, 0].max() + 1
        cell = cl // k
        bucket = cell[:, 0] + (widest // k) * cell[:, 1]
        pool = np.zeros((1, T, 1, L), dtype=np.float32)
        ok = (~padding) & (bucket < T)
        pool[0, bucket[ok], 0, np.nonzero(ok)[0]] = 1.0 / (k * k)
        filled = int((pool[0, :, 0, :] != 0).any(-1).sum())
        return {"pixels": px.T[None, :, None, :], "place": place.T[None, :, None, :].astype(np.float32), "cos": cos.astype(np.float32),
                "sin": sin.astype(np.float32), "mask": mask, "pool": pool}, filled


# ---------------------------------------------------------------- 声音

class Clipped(nn.Module):
    def __init__(self, W: Weights, name: str):
        super().__init__()
        self.lin = lin(W, name + ".linear")
        self.b = [float(W.t(name + k).reshape(-1)[0]) for k in (".input_min", ".input_max", ".output_min", ".output_max")]

    def forward(self, x):
        return torch.clamp(self.lin(torch.clamp(x, self.b[0], self.b[1])), self.b[2], self.b[3])


class ChannelNorm(nn.Module):
    """沿通道维的 LayerNorm（不带偏置），fp16 不溢出（同 qwen3_asr.LayerNorm）"""

    def __init__(self, w: torch.Tensor, eps: float):
        super().__init__()
        self.eps = eps
        self.register_buffer("w", w.reshape(1, -1, 1, 1))

    def forward(self, x):
        m = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
        xs = x / m
        d = xs - xs.mean(dim=1, keepdim=True)
        var = (d * d).mean(dim=1, keepdim=True)
        e = math.sqrt(self.eps) / m
        return d * torch.rsqrt(var + e * e) * self.w


class FeedForward(nn.Module):
    def __init__(self, W: Weights, p: str, eps: float, rw: float):
        super().__init__()
        self.pre = blocks.RMSNorm(W.t(p + "pre_layer_norm.weight"), eps)
        self.post = blocks.RMSNorm(W.t(p + "post_layer_norm.weight"), eps)
        self.l1, self.l2 = Clipped(W, p + "ffw_layer_1"), Clipped(W, p + "ffw_layer_2")
        self.rw = rw

    def forward(self, x):
        return x + self.post(self.l2(F.silu(self.l1(self.pre(x))))) * self.rw


class AudioAttention(nn.Module):
    def __init__(self, W: Weights, p: str, c: dict, T: int):
        super().__init__()
        self.N = c["num_attention_heads"]
        self.H = c["hidden_size"] // self.N
        self.cap = float(c.get("attention_logit_cap", 50.0))
        self.past = max(0, c.get("attention_context_left", 13) - 1)
        self.q, self.k, self.v, self.post = (Clipped(W, p + n) for n in ("q_proj", "k_proj", "v_proj", "post"))
        pds = W.t(p + "per_dim_scale")
        qscale = F.softplus(pds) * (1.0 / math.sqrt(self.H) / math.log(2.0))
        self.register_buffer("qscale", qscale.repeat(self.N).reshape(1, -1, 1, 1))
        self.kscale = float(math.log(1 + math.e) / math.log(2.0))
        # 相对位置：距离 d = 0…past−1 的那几项（别的距离都被 mask 盖掉），relative_k_proj 先乘好
        width = c["hidden_size"]
        n = width // 2
        inc = math.log(10000.0) / max(n - 1, 1)
        inv = np.exp(np.arange(n, dtype=np.float32) * -inc)
        d = np.arange(self.past, dtype=np.float32)[:, None] * inv[None, :]
        sig = torch.from_numpy(np.concatenate([np.sin(d), np.cos(d)], 1))          # [past, width]
        R = sig @ W.t(p + "relative_k_proj.weight").T                               # [past, width]
        self.rel = nn.ModuleList(blocks.Linear(R[:, h * self.H:(h + 1) * self.H]) for h in range(self.N))   # q_h → [past] 项
        band = np.zeros((self.past, T, 1, T), dtype=np.float32)                     # band[d, k, 0, q] = 1 当 q − k = d
        for dd in range(self.past):
            idx = np.arange(dd, T)
            band[dd, idx - dd, 0, idx] = 1
        self.register_buffer("band", torch.from_numpy(band))

    def forward(self, x, mask):
        q = self.q(x) * self.qscale
        k = self.k(x) * self.kscale
        v = self.v(x)
        H = self.H
        outs = []
        for h, (qh, kh, vh) in enumerate(zip(torch.split(q, H, 1), torch.split(k, H, 1), torch.split(v, H, 1))):
            s = torch.einsum("bchq,bchk->bkhq", qh, kh)                          # [1, Tk, 1, Tq]
            pos = (self.band * self.rel[h](qh).reshape(self.past, 1, 1, -1)).sum(dim=0, keepdim=True)
            logits = torch.tanh((s + pos) / self.cap) * self.cap + mask
            w = torch.softmax(logits, dim=1)
            outs.append(torch.einsum("bkhq,bchk->bchq", w, vh))
        return self.post(torch.cat(outs, dim=1))


class LightConv(nn.Module):
    def __init__(self, W: Weights, p: str, eps: float, T: int):
        super().__init__()
        self.pre = blocks.RMSNorm(W.t(p + "pre_layer_norm.weight"), eps)
        self.cnorm = blocks.RMSNorm(W.t(p + "conv_norm.weight"), eps)
        self.start, self.end = Clipped(W, p + "linear_start"), Clipped(W, p + "linear_end")
        k = W.t(p + "depthwise_conv1d.weight")                                       # [C, 1, K]
        C, _, K = k.shape
        self.conv = nn.Conv2d(C, C, (1, K), groups=C, padding=(0, K - 1), bias=False)
        self.conv.weight.data = k.reshape(C, 1, 1, K).contiguous()
        self.T = T

    def forward(self, x):
        a, b = torch.chunk(self.start(self.pre(x)), 2, dim=1)
        y = a * torch.sigmoid(b)
        y = self.conv(y)[..., :self.T]                                              # 两边补 K−1、取前 T 个 = 只看前面的
        return self.end(F.silu(self.cnorm(y))) + x


class AudioBlock(nn.Module):
    def __init__(self, W: Weights, p: str, c: dict, T: int):
        super().__init__()
        eps, rw = c.get("rms_norm_eps", 1e-6), c.get("residual_weight", 0.5)
        self.ff1, self.ff2 = FeedForward(W, p + "feed_forward1.", eps, rw), FeedForward(W, p + "feed_forward2.", eps, rw)
        self.attn = AudioAttention(W, p + "self_attn.", c, T)
        self.conv = LightConv(W, p + "lconv1d.", eps, T)
        self.n_pre = blocks.RMSNorm(W.t(p + "norm_pre_attn.weight"), eps)
        self.n_post = blocks.RMSNorm(W.t(p + "norm_post_attn.weight"), eps)
        self.n_out = blocks.RMSNorm(W.t(p + "norm_out.weight"), eps)

    def forward(self, x, mask, valid):
        x = self.ff1(x)
        x = x + self.n_post(self.attn(self.n_pre(x), mask))
        x = x * valid
        return self.n_out(self.ff2(self.conv(x)))


class AudioTower(nn.Module):
    def __init__(self, W: Weights, frames: int):
        super().__init__()
        c = W.cfg["audio_config"]
        eps = c.get("rms_norm_eps", 1e-6)
        self.F, self.T = frames, frames // 4
        convs, norms = [], []
        for i in (0, 1):
            w = W.t(f"audio_tower.subsample_conv_projection.layer{i}.conv.weight")      # [out, in, 3, 3]
            conv = nn.Conv2d(w.shape[1], w.shape[0], 3, stride=2, padding=1, bias=False)
            conv.weight.data = w.contiguous()
            convs.append(conv)
            norms.append(ChannelNorm(W.t(f"audio_tower.subsample_conv_projection.layer{i}.norm.weight"), eps))
        self.convs, self.cnorms = nn.ModuleList(convs), nn.ModuleList(norms)
        self.ch = convs[-1].weight.shape[0]
        self.fq = 128 // 4
        self.inp = lin(W, "audio_tower.subsample_conv_projection.input_proj_linear")
        self.blocks = nn.ModuleList(AudioBlock(W, f"audio_tower.layers.{i}.", c, self.T) for i in range(c["num_hidden_layers"]))
        self.out = lin(W, "audio_tower.output_proj") if W.has("audio_tower.output_proj.weight") else None
        self.norm = blocks.RMSNorm(None, eps)
        self.proj = lin(W, "embed_audio.embedding_projection")

    def forward(self, feat, valid0, valid1, valid2, mask):
        x = feat * valid0                                                            # [1, 1, F, 128]
        x = F.relu(self.cnorms[0](self.convs[0](x)))                                 # [1, 128, F/2, 64]
        x = x * valid1
        x = F.relu(self.cnorms[1](self.convs[1](x)))                                 # [1, 32, F/4, 32]
        x = x.permute(0, 3, 1, 2).reshape(1, self.fq * self.ch, 1, self.T)           # 通道 = 频率·32 + 通道号（同参照的 [T, F, C] 摊平）
        x = self.inp(x)
        for b in self.blocks:
            x = b(x, mask, valid2)
        if self.out is not None:
            x = self.out(x)
        x = x * valid2
        return self.proj(self.norm(x))


def audio_prep(features: np.ndarray, valid: np.ndarray, frames: int, past: int = 12):
    """features [n, 128]、valid [n] → 各输入（补到 frames 帧）和真的位置数"""
    n = features.shape[0]
    f = np.zeros((frames, 128), dtype=np.float32)
    f[:n] = features
    v0 = np.zeros(frames, dtype=bool)
    v0[:n] = valid
    v1 = v0[::2][:frames // 2]
    v2 = v1[::2][:frames // 4]
    T = frames // 4
    q = np.arange(T)[None, :]
    k = np.arange(T)[:, None]
    allowed = ((q - k) >= 0) & ((q - k) < past) & v2[:, None]
    mask = np.where(allowed, 0.0, NEG).astype(np.float32)[None, :, None, :]
    return {"feat": f[None, None], "valid0": v0.astype(np.float32)[None, None, :, None], "valid1": v1.astype(np.float32)[None, None, :, None],
            "valid2": v2.astype(np.float32)[None, None, None, :], "mask": mask}, int(v2.sum())


# ---------------------------------------------------------------- 文字部分（插件里的 embed_s*）

class TextPart:
    """把一行 x（[n, 512]，已乘好系数的嵌入 / 媒体的表示）交给文字部分，出一条向量。
    plugin：插件目录（Core ML，神经引擎）；torch_enc：11-03 适配器的 torch 模块（fp32，核对用）。"""

    BUCKETS = [128, 256, 512, 1024, 2048]

    def __init__(self, W: Weights, plugin: str = "", torch_enc=None):
        man = json.load(open(os.path.join(plugin, "ane.json"))) if plugin else None
        self.rt = man["runtime"] if man else {"hidden": 512, "embed_scale": 22.625, "sliding_window": 512,
                                               "rope": {"local": {"theta": 10000.0, "dim": 256}, "global": {"theta": 1000000.0, "dim": 512}}}
        self.funcs = man["functions"] if man else {}
        self.plugin, self.torch_enc = plugin, torch_enc
        self.models, self.load_secs = {}, {}
        self.W = W

    def fn(self, S: int):
        name = f"embed_s{S}"
        if name not in self.models:
            import coremltools as ct
            t0 = time.time()
            self.models[name] = ct.models.CompiledMLModel(os.path.join(self.plugin, "model.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE,
                                                          function_name=name)
            self.load_secs[name] = round(time.time() - t0, 1)
        return self.models[name]

    def x_rows(self, ids: np.ndarray, media_token: int, media: np.ndarray) -> np.ndarray:
        """照 EmbeddingGemma2.callAsFunction：别的 token 查词表 × 系数，占位的按先后换成媒体的表示"""
        out = np.zeros((len(ids), self.rt["hidden"]), dtype=np.float32)
        slots = np.nonzero(ids == media_token)[0]
        other = np.nonzero(ids != media_token)[0]
        rows = self.W.rows("language_model.embed_tokens.weight", ids[other])
        out[other] = rows * np.float32(self.rt["embed_scale"])
        out[slots] = media[:len(slots)]
        return out

    def feeds(self, x: np.ndarray, S: int):
        n = x.shape[0]
        P = 32
        X = np.zeros((1, x.shape[1], 1, S), dtype=np.float32)
        X[0, :, 0, :n] = x.T
        mask = np.full((1, S, 1, S), NEG, dtype=np.float32)
        mask[0, :n, 0, :n] = 0
        f = {"x": X, "mask": mask}
        if S > self.rt["sliding_window"] + 1:
            i = np.arange(S)
            near = np.abs(i[:, None] - i[None, :]) <= self.rt["sliding_window"]
            f["mask_local"] = np.where(near, mask[0, :, 0, :], NEG).astype(np.float32)[None, :, None, :]
        pos = np.zeros(S, dtype=np.float64)
        pos[:n] = np.arange(n)
        for key, suf in (("local", "l"), ("global", "g")):
            d, th = self.rt["rope"][key]["dim"], self.rt["rope"][key]["theta"]
            fr = 1.0 / (th ** (np.arange(0, d, 2, dtype=np.float64) / d))
            ang = pos[:, None] * fr[None, :]
            f[f"cos_{suf}"] = np.concatenate([np.cos(ang), np.cos(ang)], 1).T[None, :, None, :].astype(np.float32)
            f[f"sin_{suf}"] = np.concatenate([np.sin(ang), np.sin(ang)], 1).T[None, :, None, :].astype(np.float32)
        pool = np.zeros((1, P, 1, S), dtype=np.float32)
        pool[0, 0, 0, :n] = 1.0 / n
        f["pool"] = pool
        return f

    def __call__(self, x: np.ndarray):
        n = x.shape[0]
        S = next(b for b in self.BUCKETS if b >= n)
        f = self.feeds(x, S)
        if self.torch_enc is not None:
            enc = self.torch_enc
            long = "mask_local" in f
            args = [torch.from_numpy(f[k]) for k in ("x", "mask")]
            args.append(torch.from_numpy(f["mask_local"]) if long else args[1])
            args += [torch.from_numpy(f[k]) for k in ("cos_l", "sin_l", "cos_g", "sin_g", "pool")]
            with torch.no_grad():
                e = enc(*args, S, 256 if long else 0).numpy()
        else:
            e = self.fn(S).predict({k: v.astype(np.float16) for k, v in f.items()})["embedding"]
        v = np.asarray(e, dtype=np.float32)[0]
        return v / (np.linalg.norm(v) + 1e-9), S


def torch_text_encoder(model_dir: str):
    """11-03 的文字适配器（luoke-core thin-engine-ane 分支 tools/ane/adapters/embeddinggemma2.py，原样拷在
    tools/ane/embeddinggemma2_text.py）里的 torch 模块"""
    import types
    if "adapt" not in sys.modules:
        shim = types.ModuleType("adapt")
        shim.Function, shim.log = Function, log
        shim.wait_release = lambda *a, **k: 0.0
        sys.modules["adapt"] = shim
    import embeddinggemma2_text as t
    return t.Encoder(model_dir).eval()


# ---------------------------------------------------------------- 命令

def load_case(path: str) -> dict:
    from safetensors.numpy import load_file
    return load_file(path)


def image_budgets_allowed():
    """LK_EG2_IMAGE_BUDGETS（比如 70,280）：只跑这几档预算的图片（包里没转的档跳过）；没设就全跑"""
    v = os.environ.get("LK_EG2_IMAGE_BUDGETS", "")
    return {int(x) for x in v.split(",") if x.strip()} or None


def cases(mm: str):
    meta = json.load(open(os.path.join(mm, "cases.json")))
    allowed = image_budgets_allowed()
    for c in meta["cases"]:
        p = os.path.join(mm, c["name"] + ".safetensors")
        if c["kind"] == "image" and allowed is not None and int(c.get("budget", 280)) not in allowed:
            continue
        if os.path.exists(p):
            yield c, p


def bucket_for(n: int, sizes):
    return next((s for s in sizes if s >= n), None)


class Towers:
    def __init__(self, W: Weights, vision_dir: str = "", audio_dir: str = "", use_torch: bool = False):
        self.W, self.use_torch = W, use_torch
        self.vprep = VisionPrep(W)
        self.vdir, self.adir = vision_dir, audio_dir
        self.models, self.load_secs = {}, {}
        self.cache = {}

    def _model(self, kind: str, size: int):
        key = (kind, size)
        if key not in self.models:
            t0 = time.time()
            if self.use_torch:
                self.models[key] = (VisionTower(self.W, size * 9) if kind == "vision" else AudioTower(self.W, size)).eval()
            else:
                d = self.vdir if kind == "vision" else self.adir
                name = f"vision_b{size}" if kind == "vision" else f"audio_f{size}"
                self.models[key], _ = load_function(d, name)
            self.load_secs[f"{kind}_{size}"] = round(time.time() - t0, 1)
        return self.models[key]

    def run(self, kind: str, size: int, feeds: dict) -> np.ndarray:
        m = self._model(kind, size)
        if self.use_torch:
            order = ["pixels", "place", "cos", "sin", "mask", "pool"] if kind == "vision" else ["feat", "valid0", "valid1", "valid2", "mask"]
            with torch.no_grad():
                return m(*[torch.from_numpy(feeds[k]) for k in order]).numpy()
        return m.predict(feeds)["features"]

    def image(self, case: dict, budget: int):
        px = case["pixel_values"][0]
        pos = case["image_position_ids"][0]
        n = int((pos != -1).any(-1).sum())
        feeds, filled = self.vprep(px[:n], pos[:n], budget * 9)
        if not self.use_torch:
            feeds = {k: v.astype(np.float16) for k, v in feeds.items()}       # 转换放在计时外面
        self._model("vision", budget)
        t0 = time.perf_counter()
        out = self.run("vision", budget, feeds)
        ms = (time.perf_counter() - t0) * 1000
        return np.asarray(out, dtype=np.float32)[0, :, 0, :filled].T, ms

    def audio(self, case: dict):
        feat = case["input_features"][0]
        valid = case["input_features_mask"][0].astype(bool)
        frames = bucket_for(feat.shape[0], AUDIO_FRAMES)
        feeds, n = audio_prep(feat, valid, frames)
        if not self.use_torch:
            feeds = {k: v.astype(np.float16) for k, v in feeds.items()}       # 转换放在计时外面
        t0 = time.perf_counter()
        out = self.run("audio", frames, feeds)
        ms = (time.perf_counter() - t0) * 1000
        return np.asarray(out, dtype=np.float32)[0, :, 0, :n].T, ms, frames


def embed_case(towers: Towers, text: TextPart, c: dict, case: dict, cfg: dict):
    ids = case["input_ids"][0]
    if c["kind"] == "image":
        feats, tower_ms = towers.image(case, c.get("budget", 280))
        tok, size = cfg["image_token_id"], c.get("budget", 280)
    else:
        feats, tower_ms, size = towers.audio(case)
        tok = cfg["audio_token_id"]
    slots = int((ids == tok).sum())
    x = text.x_rows(ids, tok, feats)
    t0 = time.perf_counter()
    v, S = text(x)
    text_ms = (time.perf_counter() - t0) * 1000
    return v, {"tower_ms": tower_ms, "text_ms": text_ms, "slots": slots, "rows": int(feats.shape[0]), "size": size, "text_seq": S,
               "features": feats}


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def cmd_check(a):
    W = Weights(a.model)
    towers = Towers(W, a.vision, a.audio, a.torch)
    enc = torch_text_encoder(a.model) if a.torch_text else None
    text = TextPart(W, "" if enc is not None else a.text_plugin, enc)
    ref_feats = dict(np.load(a.ref_features)) if a.ref_features else {}
    out, save = [], {}
    for c, p in cases(a.cases):
        if a.only and c["kind"] != a.only:
            continue
        case = load_case(p)
        v, info = embed_case(towers, text, c, case, W.cfg)
        feats = info.pop("features")
        save[c["name"]] = feats
        row = {"name": c["name"], "kind": c["kind"], **{k: round(x, 2) if isinstance(x, float) else x for k, x in info.items()},
               "cos_vs_mlx": round(cosine(v, case["vector"]), 6)}
        if c["name"] in ref_feats:
            r = ref_feats[c["name"]]
            per = [cosine(feats[i], r[i]) for i in range(min(len(r), len(feats)))]
            row["tower_cos_min"], row["tower_cos_mean"] = round(min(per), 6), round(float(np.mean(per)), 6)
        out.append(row)
        log(json.dumps(row, ensure_ascii=False))
    if a.save_features:
        np.savez(a.save_features, **save)
    res = {"cases": out, "load_secs": {**towers.load_secs, **text.load_secs}}
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


def cmd_bench(a):
    """神经引擎这边的用时：每个例子先跑 warm 次，再跑 reps 次取中位"""
    W = Weights(a.model)
    towers = Towers(W, a.vision, a.audio, False)
    text = TextPart(W, a.text_plugin)
    out = []
    for c, p in cases(a.cases):
        case = load_case(p)
        for _ in range(a.warm):
            embed_case(towers, text, c, case, W.cfg)
        tw, tx = [], []
        for _ in range(a.reps):
            _, info = embed_case(towers, text, c, case, W.cfg)
            tw.append(info["tower_ms"])
            tx.append(info["text_ms"])
        row = {"name": c["name"], "kind": c["kind"], "size": info["size"], "rows": info["rows"], "text_seq": info["text_seq"],
               "tower_ms": round(statistics.median(tw), 2), "text_ms": round(statistics.median(tx), 2),
               "total_ms": round(statistics.median([x + y for x, y in zip(tw, tx)]), 2)}
        out.append(row)
        log(json.dumps(row, ensure_ascii=False))
    if marks.power_secs() > 0:
        # 功耗循环：同一组（图片按预算、声音按用到的那档）的例子轮着跑满 LK_POWER_SECS 秒
        loaded = {c["name"]: (c, load_case(p)) for c, p in cases(a.cases)}
        groups: dict = {}
        for row in out:
            groups.setdefault(f"{row['kind']}-{row['size']}", []).append(row["name"])
        for g, names in groups.items():
            k = [0]

            def step():
                c, case = loaded[names[k[0] % len(names)]]
                k[0] += 1
                embed_case(towers, text, c, case, W.cfg)
            marks.loop_for(g, marks.power_secs(), step)
    json.dump({"cases": out, "load_secs": {**towers.load_secs, **text.load_secs}, "reps": a.reps}, open(a.out, "w"), ensure_ascii=False, indent=1)


def cmd_build_vision(a):
    W = Weights(a.model)
    budgets = [int(x) for x in a.sizes.split(",")] if a.sizes else VISION_BUDGETS
    fns = []
    for b in budgets:
        L = b * 9
        tower = VisionTower(W, L, a.q_block)
        ins = [("pixels", (1, 768, 1, L), "fp16"), ("place", (1, 768, 1, L), "fp16"), ("cos", (1, 64, 1, L), "fp16"), ("sin", (1, 64, 1, L), "fp16"),
               ("mask", (1, L, 1, L), "fp16"), ("pool", (1, b, 1, L), "fp16")]
        fns.append(Function(f"vision_b{b}", tower, ins, ["features"], {"op": "vision", "budget": b, "patches": L,
                                                                        "q_block": tower.q_block if L > tower.q_block else 0}))
    build_package(fns, a.out, place=not a.no_place, min_free_gb=8.0)


def cmd_build_audio(a):
    W = Weights(a.model)
    sizes = [int(x) for x in a.sizes.split(",")] if a.sizes else AUDIO_FRAMES
    fns = []
    for fr in sizes:
        T = fr // 4
        tower = AudioTower(W, fr)
        ins = [("feat", (1, 1, fr, 128), "fp16"), ("valid0", (1, 1, fr, 1), "fp16"), ("valid1", (1, 1, fr // 2, 1), "fp16"),
               ("valid2", (1, 1, 1, T), "fp16"), ("mask", (1, T, 1, T), "fp16")]
        fns.append(Function(f"audio_f{fr}", tower, ins, ["features"], {"op": "audio", "frames": fr, "positions": T}))
    man = build_package(fns, a.out, place=not a.no_place, min_free_gb=8.0)
    # 引擎里的适配器（ANEAudioTower）读的清单；接着用 tools/plugin_manifest.py --adapter embeddinggemma2_audio 生成 plugin.json
    c = W.cfg["audio_config"]
    ane = {"format": 1, "backend": "coreml",
           "runtime": {"mels": 128, "width": W.cfg["text_config"]["hidden_size"], "past": max(0, c.get("attention_context_left", 13) - 1)},
           "functions": {name: {"op": "audio", "seq": f["frames"], "inputs": f["inputs"], "outputs": f["outputs"],
                                **({"default": True} if man.get("single_function") else {})}
                         for name, f in man["functions"].items()}}
    with open(os.path.join(a.out, "ane.json"), "w", encoding="utf-8") as fh:
        json.dump(ane, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build-vision", "build-audio"):
        b = sub.add_parser(name)
        b.add_argument("--model", required=True)
        b.add_argument("--out", required=True)
        b.add_argument("--sizes", default="")
        b.add_argument("--q-block", type=int, default=None, help="图片注意力每块几个 query（0：整段一次算）；默认按 key 的个数定（q_block_for）")
        b.add_argument("--no-place", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--model", required=True)
    c.add_argument("--cases", required=True)
    c.add_argument("--vision", default="")
    c.add_argument("--audio", default="")
    c.add_argument("--text-plugin", default="")
    c.add_argument("--torch", action="store_true", help="编码器用 torch（fp32，CPU）")
    c.add_argument("--torch-text", action="store_true", help="文字部分也用 torch（11-03 适配器的模块）")
    c.add_argument("--only", default="")
    c.add_argument("--ref-features", default="")
    c.add_argument("--save-features", default="")
    c.add_argument("--out", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--model", required=True)
    b.add_argument("--cases", required=True)
    b.add_argument("--vision", required=True)
    b.add_argument("--audio", required=True)
    b.add_argument("--text-plugin", required=True)
    b.add_argument("--warm", type=int, default=2)
    b.add_argument("--reps", type=int, default=7)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build-vision": cmd_build_vision, "build-audio": cmd_build_audio, "check": cmd_check, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
