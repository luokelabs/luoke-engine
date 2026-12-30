"""Qwen3-ASR（转写）放到神经引擎上：声音编码器、文字解码器各转一个 Core ML 包，整条转写在 Python 里跑，
和引擎（MLX，GPU / CPU）比速度和写出来的字。实验用，不进引擎包。

    python tools/ane/qwen3_asr.py build-encoder --model <Qwen3-ASR 目录> --out <目录>
    python tools/ane/qwen3_asr.py build-decoder --model <…> --out <目录> [--kv 256] [--prefill 128] [--int8 64]
    python tools/ane/qwen3_asr.py run --model <…> --encoder <目录> [--decoder <目录>] --requests <jsonl> --out <结果 jsonl>
    python tools/ane/qwen3_asr.py run --model <…> --torch …      不转、直接用 torch（fp32，CPU）跑同一份模块：核对改写对不对

结构照以前的 Swift 实现（git 历史里，提交 c08b7ed 及以前）的 Qwen3ASR.swift（它照 mlx-audio 的 qwen3_asr.py），按 blocks.py 的规矩改写：

- 声音编码器：特征每 100 帧一块，三层 3×3、步长 2 的卷积降到每块 13 个位置，加正弦位置（每块从 0 数），24 层变换器；
  注意力只在 8 块（800 帧，8 秒）的窗口里看，所以**一个窗口就是一次固定形状的调用**：入 [8, 1, 128, 100] 的特征和
  [1, 104, 1, 104] 的加性 mask（最后一个窗口不满时盖掉补的位置），出 [1, 2048, 1, 104]。窗口之间互不相干。
- 文字解码器（Qwen3，28 层）：一个函数从已有的 K/V（固定 kv 个位置，没用到的位置用 mask 盖掉）往后接 T 个位置，
  出接上的这几个位置的 K/V 和 sel 选中的那个位置的整张 logits（输出层和词表共享权重）。读提示用 T = prefill，出字用 T = 1。
  K/V 由 Python 这边存、每次调用整份传进去。词表查找、把声音的表示填进提示词、取最大的 token 都在 CPU 上。
- 权重：编码器原本就是 16 位的（模型里没量化）；解码器是 MLX 的 8 位仿射量化（每 64 个一组），这里先还原成浮点，
  转 Core ML 时再按每 64 个一组做 8 位线性量化（--int8 64）。
"""
from __future__ import annotations

import argparse
import base64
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

CHUNK_FRAMES = 100          # 每块帧数（n_window × 2）
POS_PER_CHUNK = 13          # 每块卷积后剩的位置数
NEG = blocks.NEG


# ---------------------------------------------------------------- 权重

def dequant(packed: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int, group: int) -> np.ndarray:
    """MLX 的仿射量化还原：每个 uint32 里按低位在前放 32/bits 个数，w = q × scale + bias（每 group 个一组）。"""
    per = 32 // bits
    shifts = (np.arange(per, dtype=np.uint32) * bits)
    q = (packed[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    out_dim = packed.shape[0]
    q = q.reshape(out_dim, -1).astype(np.float32)
    in_dim = q.shape[1]
    w = q.reshape(out_dim, in_dim // group, group) * scales[..., None] + biases[..., None]
    return w.reshape(out_dim, in_dim)


class Weights:
    def __init__(self, model_dir: str):
        from safetensors import safe_open
        self.dir = model_dir
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            self.map = json.load(open(idx))["weight_map"]
        else:
            with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
                self.map = {k: "model.safetensors" for k in f.keys()}
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        q = cfg.get("quantization") or cfg.get("quantization_config") or {}
        self.bits, self.group = int(q.get("bits", 8)), int(q.get("group_size", 64))
        self.prefix = "" if "model.norm.weight" in self.map else "thinker."
        self._pt, self._np = {}, {}
        self._safe_open = safe_open

    def has(self, name: str) -> bool:
        return self.prefix + name in self.map

    def _handle(self, name: str, kind: str):
        f = self.map[self.prefix + name]
        cache = self._pt if kind == "pt" else self._np
        if f not in cache:
            cache[f] = self._safe_open(os.path.join(self.dir, f), framework="pt" if kind == "pt" else "np")
        return cache[f]

    def tensor(self, name: str) -> torch.Tensor:
        """浮点张量（bf16 也行），转成 float32"""
        return self._handle(name, "pt").get_tensor(self.prefix + name).float()

    def matrix(self, name: str) -> np.ndarray:
        """线性层 / 词表的权重 [out, in]，量化的先还原。float32。"""
        if self.has(name + ".scales"):
            packed = self._handle(name + ".weight", "np").get_tensor(self.prefix + name + ".weight")
            s = self.tensor(name + ".scales").numpy()
            b = self.tensor(name + ".biases").numpy()
            return dequant(packed, s, b, self.bits, self.group)
        return self.tensor(name + ".weight").numpy()

    def linear(self, name: str) -> blocks.Linear:
        b = self.tensor(name + ".bias") if self.has(name + ".bias") else None
        return blocks.Linear(torch.from_numpy(self.matrix(name)), b)


class Cfg:
    def __init__(self, model_dir: str):
        root = json.load(open(os.path.join(model_dir, "config.json")))
        t = root["thinker_config"]
        a, x = t["audio_config"], t["text_config"]
        self.mels = a.get("num_mel_bins", 128)
        self.audio_width = a.get("d_model", 1024)
        self.audio_heads = a.get("encoder_attention_heads", 16)
        self.audio_layers = a.get("encoder_layers", 24)
        self.max_positions = a.get("max_source_positions", 1500)
        self.window = a.get("n_window", 50)
        self.infer_window = a.get("n_window_infer", 800)
        self.hidden = x["hidden_size"]
        self.layers = x["num_hidden_layers"]
        self.heads = x["num_attention_heads"]
        self.kv_heads = x["num_key_value_heads"]
        self.head_dim = x.get("head_dim", self.hidden // self.heads)
        self.eps = x.get("rms_norm_eps", 1e-6)
        self.theta = x.get("rope_theta", 1e6)
        self.vocab = x["vocab_size"]
        self.audio_token = t.get("audio_token_id", 151676)
        self.languages = root.get("support_languages", [])
        self.chunks_per_window = self.infer_window // (self.window * 2)        # 8


# ---------------------------------------------------------------- 声音编码器

class LayerNorm(nn.Module):
    """沿通道维的 LayerNorm（带偏置），fp16 不溢出：先按每个位置的最大绝对值缩放（同 blocks.RMSNorm 的办法）"""

    def __init__(self, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("w", w.reshape(1, -1, 1, 1))
        self.register_buffer("b", b.reshape(1, -1, 1, 1))

    def forward(self, x):
        m = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
        xs = x / m
        d = xs - xs.mean(dim=1, keepdim=True)
        var = (d * d).mean(dim=1, keepdim=True)
        e = math.sqrt(self.eps) / m
        return d * torch.rsqrt(var + e * e) * self.w + self.b


class AudioLayer(nn.Module):
    def __init__(self, W: Weights, p: str, heads: int, width: int):
        super().__init__()
        self.heads, self.hd = heads, width // heads
        self.ln1 = LayerNorm(W.tensor(p + "self_attn_layer_norm.weight"), W.tensor(p + "self_attn_layer_norm.bias"))
        self.ln2 = LayerNorm(W.tensor(p + "final_layer_norm.weight"), W.tensor(p + "final_layer_norm.bias"))
        self.q, self.k, self.v = (W.linear(p + f"self_attn.{n}_proj") for n in "qkv")
        self.o = W.linear(p + "self_attn.out_proj")
        self.fc1, self.fc2 = W.linear(p + "fc1"), W.linear(p + "fc2")

    def forward(self, x, mask):
        h = self.ln1(x)
        a = blocks.attention(self.q(h), self.k(h), self.v(h), mask, self.heads, self.heads, self.hd)
        x = x + self.o(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


def sinusoids(n: int, width: int) -> np.ndarray:
    """[n, width]：前一半 sin、后一半 cos（同 Qwen3ASR.swift 的 positions）"""
    half = width // 2
    inc = -math.log(10000.0) / (half - 1)
    scaled = np.arange(n, dtype=np.float32)[:, None] * np.exp(np.arange(half, dtype=np.float32) * inc)[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1)


class Encoder(nn.Module):
    """一个窗口：[C, 1, mels, 100] 的特征（C = 每窗块数）→ [1, 输出宽度, 1, C × 13]"""

    def __init__(self, W: Weights, cfg: Cfg):
        super().__init__()
        self.C = cfg.chunks_per_window
        convs = []
        for i in (1, 2, 3):
            w = W.tensor(f"audio_tower.conv2d{i}.weight")           # MLX 的布局 [out, kh, kw, in]
            if w.shape[1] == w.shape[2] == 3 and w.shape[3] != 3:
                w = w.permute(0, 3, 1, 2)
            conv = nn.Conv2d(w.shape[1], w.shape[0], 3, stride=2, padding=1)
            conv.weight.data = w.contiguous()
            conv.bias.data = W.tensor(f"audio_tower.conv2d{i}.bias")
            convs.append(conv)
        self.convs = nn.ModuleList(convs)
        # 形状都用常数（torch.jit.trace 里读 x.shape 会变成 aten::Int，coremltools 转不了）
        self.ch, self.f = convs[-1].weight.shape[0], cfg.mels // 8
        self.conv_out = W.linear("audio_tower.conv_out")
        pos = sinusoids(POS_PER_CHUNK, cfg.audio_width)                  # 每块从 0 数
        self.register_buffer("pos", torch.from_numpy(np.tile(pos.T, (1, self.C))).reshape(1, cfg.audio_width, 1, -1))
        self.layers = nn.ModuleList(AudioLayer(W, f"audio_tower.layers.{i}.", cfg.audio_heads, cfg.audio_width)
                                    for i in range(cfg.audio_layers))
        self.ln_post = LayerNorm(W.tensor("audio_tower.ln_post.weight"), W.tensor("audio_tower.ln_post.bias"))
        self.proj1, self.proj2 = W.linear("audio_tower.proj1"), W.linear("audio_tower.proj2")

    def forward(self, mel, mask):
        x = mel
        for conv in self.convs:
            x = F.gelu(conv(x))                                          # [C, ch, f, t]
        C, ch, f, t = self.C, self.ch, self.f, POS_PER_CHUNK
        x = x.reshape(C, ch * f, t).permute(1, 0, 2).reshape(1, ch * f, 1, C * t)   # 通道 = 通道号·f + 频率，序列 = 块号·13 + 位置
        x = self.conv_out(x) + self.pos
        for layer in self.layers:
            x = layer(x, mask)
        return self.proj2(F.gelu(self.proj1(self.ln_post(x))))


def output_length(frames: int) -> int:
    """多少帧经过三层卷积后剩多少个位置（同 Qwen3ASR.outputLength）"""
    rest = frames % 100
    first = (rest - 1) // 2 + 1
    return ((first - 1) // 2 + 1 - 1) // 2 + 1 + frames // 100 * 13


def encoder_windows(features: np.ndarray, cfg: Cfg):
    """特征 [mels, 帧数] → 每个窗口的 (mel [C,1,mels,100], mask [1,S,1,S], 有效位置数)"""
    mels, frames = features.shape
    C = cfg.chunks_per_window
    lengths = [min(CHUNK_FRAMES, frames - s) for s in range(0, frames, CHUNK_FRAMES)]
    S = C * POS_PER_CHUNK
    out = []
    for w0 in range(0, len(lengths), C):
        mel = np.zeros((C, 1, mels, CHUNK_FRAMES), dtype=np.float32)
        valid = 0
        for j, n in enumerate(lengths[w0:w0 + C]):
            start = (w0 + j) * CHUNK_FRAMES
            mel[j, 0, :, :n] = features[:, start:start + n]
            valid += output_length(n) if n < CHUNK_FRAMES else POS_PER_CHUNK
        mask = np.zeros((1, S, 1, S), dtype=np.float32)
        mask[:, valid:, :, :] = NEG
        out.append((mel, mask, valid))
    return out


# ---------------------------------------------------------------- 文字解码器

class TextLayer(nn.Module):
    def __init__(self, W: Weights, p: str, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.inn = blocks.RMSNorm(W.tensor(p + "input_layernorm.weight"), eps=cfg.eps)
        self.post = blocks.RMSNorm(W.tensor(p + "post_attention_layernorm.weight"), eps=cfg.eps)
        self.qn = blocks.RMSNorm(W.tensor(p + "self_attn.q_norm.weight"), eps=cfg.eps)
        self.kn = blocks.RMSNorm(W.tensor(p + "self_attn.k_norm.weight"), eps=cfg.eps)
        self.q, self.k, self.v, self.o = (W.linear(p + f"self_attn.{n}_proj") for n in "qkvo")
        self.gate, self.up, self.down = (W.linear(p + f"mlp.{n}_proj") for n in ("gate", "up", "down"))

    def forward(self, x, cos, sin, kp, vp, mask):
        c = self.cfg
        h = self.inn(x)
        qh = [blocks.apply_rope(self.qn(t), cos, sin, c.head_dim) for t in torch.split(self.q(h), c.head_dim, dim=1)]
        k_new = torch.cat([blocks.apply_rope(self.kn(t), cos, sin, c.head_dim) for t in torch.split(self.k(h), c.head_dim, dim=1)], dim=1)
        v_new = self.v(h)
        keys = torch.cat([kp, k_new], dim=3)
        values = torch.cat([vp, v_new], dim=3)
        a = blocks.attention(None, keys, values, mask, c.heads, c.kv_heads, c.head_dim, q_heads=qh)
        x = x + self.o(a)
        y = self.post(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y)), k_new, v_new


class Decoder(nn.Module):
    """从已有的 K/V 往后接 T 个位置。forward(x, cos, sin, mask, sel, k0, v0, …) → (logits, k0', v0', …)"""

    def __init__(self, W: Weights, cfg: Cfg, embed: np.ndarray, layers: int = 0):
        super().__init__()
        n = layers or cfg.layers
        self.layers = nn.ModuleList(TextLayer(W, f"model.layers.{i}.", cfg) for i in range(n))
        self.norm = blocks.RMSNorm(W.tensor("model.norm.weight"), eps=cfg.eps)
        head = W.matrix("lm_head") if W.has("lm_head.weight") else embed
        self.head = blocks.ChunkedLogits(torch.from_numpy(head))

    def forward(self, x, cos, sin, mask, sel, *kv):
        new = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, cos, sin, kv[2 * i], kv[2 * i + 1], mask)
            new += [k, v]
        h = self.norm((x * sel).sum(dim=3, keepdim=True))
        return (self.head(h), *new)


class DecoderChunk(nn.Module):
    """解码器的一段（第 first 到 last-1 层）：神经引擎的编译器接不了整个 28 层的图（3 万多个算子，整张退回 CPU），
    切成几段依次调。forward(x, cos, sin, mask, k_a, v_a, …) → (x, k_a', v_a', …)"""

    def __init__(self, W: Weights, cfg: Cfg, first: int, last: int):
        super().__init__()
        self.layers = nn.ModuleList(TextLayer(W, f"model.layers.{i}.", cfg) for i in range(first, last))

    def forward(self, x, cos, sin, mask, *kv):
        new = []
        for i, layer in enumerate(self.layers):
            x, k, v = layer(x, cos, sin, kv[2 * i], kv[2 * i + 1], mask)
            new += [k, v]
        return (x, *new)


class Head(nn.Module):
    """最后的归一化 + 输出层（和词表共享权重）：[1, hidden, 1, 1] → [1, 词表, 1, 1]"""

    def __init__(self, W: Weights, cfg: Cfg, embed: np.ndarray):
        super().__init__()
        self.norm = blocks.RMSNorm(W.tensor("model.norm.weight"), eps=cfg.eps)
        head = W.matrix("lm_head") if W.has("lm_head.weight") else embed
        self.head = blocks.ChunkedLogits(torch.from_numpy(head))

    def forward(self, h):
        return self.head(self.norm(h))


def decoder_parts(dec_dir: str):
    """解码器的包：dec_dir/chunks.json 列出各段，每段一个包 dec_dir/c<j>（函数 c<j>_prefill、c<j>_step），输出层 dec_dir/head。
    分开转是为了几段能并行转（每段转一次要好几分钟）。返回 ([(j, 起, 止, 包目录)], 输出层的包目录)"""
    bounds = json.load(open(os.path.join(dec_dir, "chunks.json")))
    return [(j, lo, hi, os.path.join(dec_dir, f"c{j}")) for j, (lo, hi) in enumerate(bounds)], os.path.join(dec_dir, "head")


def chunk_bounds(cfg: Cfg, per: int):
    return [(a, min(a + per, cfg.layers)) for a in range(0, cfg.layers, per)]


def chunk_io(cfg: Cfg, T: int, K: int, first: int, last: int):
    kvw = cfg.kv_heads * cfg.head_dim
    inputs = [("x", (1, cfg.hidden, 1, T), "fp16"), ("cos", (1, cfg.head_dim, 1, T), "fp16"), ("sin", (1, cfg.head_dim, 1, T), "fp16"),
              ("mask", (1, K + T, 1, T), "fp16")]
    outputs = ["x_out"]
    for i in range(first, last):
        inputs += [(f"k{i}", (1, kvw, 1, K), "fp16"), (f"v{i}", (1, kvw, 1, K), "fp16")]
        outputs += [f"k{i}_new", f"v{i}_new"]
    return inputs, outputs


def decoder_io(cfg: Cfg, T: int, K: int, layers: int = 0):
    n = layers or cfg.layers
    kvw = cfg.kv_heads * cfg.head_dim
    inputs = [("x", (1, cfg.hidden, 1, T), "fp16"), ("cos", (1, cfg.head_dim, 1, T), "fp16"), ("sin", (1, cfg.head_dim, 1, T), "fp16"),
              ("mask", (1, K + T, 1, T), "fp16"), ("sel", (1, 1, 1, T), "fp16")]
    outputs = ["logits"]
    for i in range(n):
        inputs += [(f"k{i}", (1, kvw, 1, K), "fp16"), (f"v{i}", (1, kvw, 1, K), "fp16")]
        outputs += [f"k{i}_new", f"v{i}_new"]
    return inputs, outputs


def rope_tables(cfg: Cfg, positions: np.ndarray):
    inv = 1.0 / (cfg.theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float64) / cfg.head_dim))
    ang = positions[:, None].astype(np.float64) * inv[None, :]
    cos = np.concatenate([np.cos(ang), np.cos(ang)], axis=1).T            # [head_dim, T]
    sin = np.concatenate([np.sin(ang), np.sin(ang)], axis=1).T
    return cos[None, :, None, :].astype(np.float32), sin[None, :, None, :].astype(np.float32)


# ---------------------------------------------------------------- 特征（同 LogMel.swift / Whisper）

def _mel_filters(mels: int, rate: int = 16000, n_fft: int = 400) -> np.ndarray:
    bins = n_fft // 2 + 1

    def hz_to_mel(f):
        return 15 + math.log(f / 1000) * (27 / math.log(6.4)) if f >= 1000 else 3 * f / 200

    def mel_to_hz(m):
        return 1000 * math.exp(math.log(6.4) / 27 * (m - 15)) if m >= 15 else 200 * m / 3

    low, high = hz_to_mel(0), hz_to_mel(rate / 2)
    edges = np.array([mel_to_hz(low + (high - low) * i / (mels + 1)) for i in range(mels + 2)])
    f = (rate / 2) * np.arange(bins) / (bins - 1)
    down = (f[:, None] - edges[None, :-2]) / (edges[1:-1] - edges[:-2])[None, :]
    up = (edges[None, 2:] - f[:, None]) / (edges[2:] - edges[1:-1])[None, :]
    return np.maximum(0, np.minimum(down, up)) * (2 / (edges[2:] - edges[:-2]))[None, :]     # [bins, mels]


_FILTERS: dict = {}


def logmel(samples: np.ndarray, mels: int) -> np.ndarray:
    n, hop, nfft = len(samples), 160, 400
    frames = n // hop
    if frames <= 0 or n <= nfft // 2:
        return np.zeros((mels, 0), dtype=np.float32)
    bank = _FILTERS.setdefault(mels, _mel_filters(mels))
    x = samples.astype(np.float64)
    idx = np.arange(frames)[:, None] * hop + np.arange(nfft)[None, :] - nfft // 2
    idx = np.where(idx < 0, -idx, idx)
    idx = np.where(idx >= n, 2 * (n - 1) - idx, idx)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nfft) / nfft)
    framed = x[idx] * window[None, :]
    k = np.arange(nfft // 2 + 1)
    ang = 2 * np.pi * ((np.arange(nfft)[:, None] * k[None, :]) % nfft) / nfft
    re, im = framed @ np.cos(ang), framed @ np.sin(ang)
    mel = (re * re + im * im) @ bank
    mel = np.log10(np.maximum(mel, 1e-10))
    mel = np.maximum(mel, mel.max() - 8)
    return ((mel + 4) / 4).T.astype(np.float32)                          # [mels, frames]


# ---------------------------------------------------------------- 跑：后端

class TorchBackend:
    """不转，直接用 torch（fp32，CPU）跑同一份模块：核对改写对不对"""

    def __init__(self, model_dir: str, cfg: Cfg, W: Weights, embed: np.ndarray):
        torch.set_num_threads(max(1, (os.cpu_count() or 8) // 2))
        self.enc = Encoder(W, cfg).eval()
        self.dec = Decoder(W, cfg, embed).eval()
        self.load_secs = {"encoder": 0.0, "decoder": 0.0}

    @torch.no_grad()
    def encode(self, mel, mask):
        return self.enc(torch.from_numpy(mel), torch.from_numpy(mask)).numpy()

    @torch.no_grad()
    def extend(self, T: int, feeds: dict, layers: int):
        args = [torch.from_numpy(feeds[k].astype(np.float32)) for k in ("x", "cos", "sin", "mask", "sel")]
        args += [torch.from_numpy(feeds[f"{c}{i}"].astype(np.float32)) for i in range(layers) for c in "kv"]
        out = self.dec(*args)
        res = {"logits": out[0].numpy()}
        for i in range(layers):
            res[f"k{i}_new"], res[f"v{i}_new"] = out[1 + 2 * i].numpy(), out[2 + 2 * i].numpy()
        return res


class CoreMLBackend:
    def __init__(self, enc_dir: str, dec_dir: str, prefill: int, units: str = "ane", enc_units: str = ""):
        self.enc, t_enc = load_function(enc_dir, "encode", enc_units or units)
        self.load_secs = {"encoder": round(t_enc, 1)}
        self.dec, self.chunks, self.head = {}, [], None
        if dec_dir:
            parts, head_dir = decoder_parts(dec_dir)
            t = 0.0
            for j, lo, hi, pkg in parts:
                self.chunks.append((lo, hi))
                for name, T in ((f"c{j}_prefill", prefill), (f"c{j}_step", 1)):
                    m, s = load_function(pkg, name, units)
                    self.dec[(j, T)] = m
                    t += s
            self.head, s = load_function(head_dir, "head", units)
            t += s
            self.load_secs["decoder"] = round(t, 1)

    def encode(self, mel, mask):
        return self.enc.predict({"mel": mel.astype(np.float16), "mask": mask.astype(np.float16)})["emb"]

    def extend(self, T: int, feeds: dict, layers: int):
        f16 = lambda v: v if v.dtype == np.float16 else v.astype(np.float16)
        x = f16(feeds["x"])
        common = {k: f16(feeds[k]) for k in ("cos", "sin", "mask")}
        res = {}
        for j, (a, b) in enumerate(self.chunks):
            ins = dict(common, x=x)
            for i in range(a, b):
                ins[f"k{i}"], ins[f"v{i}"] = feeds[f"k{i}"], feeds[f"v{i}"]
            out = self.dec[(j, T)].predict(ins)
            x = out["x_out"]
            for i in range(a, b):
                res[f"k{i}_new"], res[f"v{i}_new"] = out[f"k{i}_new"], out[f"v{i}_new"]
        sel = feeds["sel"].reshape(-1)
        h = np.ascontiguousarray(x[..., int(np.argmax(sel)):int(np.argmax(sel)) + 1]).astype(np.float16)
        res["logits"] = self.head.predict({"h": h})["logits"]
        return res


# ---------------------------------------------------------------- 跑：整条转写

class Transcriber:
    def __init__(self, model_dir: str, backend, cfg: Cfg, embed: np.ndarray, kv: int, prefill: int, gpu_decoder=None):
        from transformers import AutoTokenizer
        self.cfg, self.backend, self.embed, self.K, self.P = cfg, backend, embed, kv, prefill
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        stop = set()
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0:
                stop.add(i)
        if self.tok.eos_token_id is not None:
            stop.add(self.tok.eos_token_id)
        self.stop = stop or {151645, 151643}

    def prompt(self, audio_tokens: int, context: str, language):
        system = (context + "\n") if context else ""
        tail = ""
        if language:
            known = next((l for l in self.cfg.languages if l.lower() == language.lower()), language)
            tail = f"language {known}<asr_text>"
        enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        return (enc(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n<|audio_start|>")
                + [self.cfg.audio_token] * audio_tokens + enc(f"<|audio_end|><|im_end|>\n<|im_start|>assistant\n{tail}"))

    def encode_audio(self, features):
        parts = []
        for mel, mask, valid in encoder_windows(features, self.cfg):
            emb = self.backend.encode(mel, mask)                   # [1, 2048, 1, S]
            parts.append(np.asarray(emb, dtype=np.float32)[0, :, 0, :valid].T)
        return np.concatenate(parts, axis=0)                       # [位置, 2048]

    def _call(self, T, xs, positions, past, cache, n_layers):
        """xs: [n, hidden]（n ≤ T），从 past 个已有位置往后接。返回最后一个真位置的 logits，cache 原地写入新 K/V"""
        n = xs.shape[0]
        K = self.K
        x = np.zeros((1, self.cfg.hidden, 1, T), dtype=np.float32)
        x[0, :, 0, :n] = xs.T
        pos = np.zeros(T, dtype=np.float64)
        pos[:n] = positions
        cos, sin = rope_tables(self.cfg, pos)
        mask = np.full((1, K + T, 1, T), NEG, dtype=np.float32)
        mask[0, :past, 0, :] = 0
        for i in range(T):
            mask[0, K:K + min(i, n - 1) + 1, 0, i] = 0
        sel = np.zeros((1, 1, 1, T), dtype=np.float32)
        sel[0, 0, 0, n - 1] = 1
        feeds = {"x": x, "cos": cos, "sin": sin, "mask": mask, "sel": sel}
        for i in range(n_layers):
            feeds[f"k{i}"], feeds[f"v{i}"] = cache[2 * i], cache[2 * i + 1]
        out = self.backend.extend(T, feeds, n_layers)
        for i in range(n_layers):
            cache[2 * i][..., past:past + n] = out[f"k{i}_new"][..., :n]
            cache[2 * i + 1][..., past:past + n] = out[f"v{i}_new"][..., :n]
        return np.asarray(out["logits"], dtype=np.float32).reshape(-1)

    def transcribe(self, wav: np.ndarray, context: str = "", language=None, max_tokens: int = 512):
        cfg, K = self.cfg, self.K
        timing = {}
        if len(wav) < 16000:
            wav = np.concatenate([wav, np.zeros(16000 - len(wav), dtype=np.float32)])
        t0 = time.perf_counter()
        feats = logmel(wav, cfg.mels)
        timing["features_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        audio = self.encode_audio(feats)
        timing["encode_ms"] = (time.perf_counter() - t0) * 1000
        ids = self.prompt(output_length(feats.shape[1]), context, language)
        t0 = time.perf_counter()
        emb = self.embed[np.array(ids)].copy()
        first = ids.index(cfg.audio_token)
        n_audio = min(sum(1 for t in ids[first:] if t == cfg.audio_token), audio.shape[0])
        emb[first:first + n_audio] = audio[:n_audio]
        n_layers = cfg.layers
        kvw = cfg.kv_heads * cfg.head_dim
        cache = [np.zeros((1, kvw, 1, K), dtype=np.float16) for _ in range(2 * n_layers)]
        if len(ids) + max_tokens > K:
            max_tokens = max(0, K - len(ids))
        done = 0
        logits = None
        while done < len(ids):
            n = min(self.P, len(ids) - done)
            logits = self._call(self.P, emb[done:done + n], np.arange(done, done + n), done, cache, n_layers)
            done += n
        timing["prefill_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        out = []
        pos = len(ids)
        while len(out) < max_tokens:
            tok = int(np.argmax(logits))
            if tok in self.stop:
                break
            out.append(tok)
            if len(out) >= max_tokens or pos >= K:
                break
            logits = self._call(1, self.embed[tok][None, :], np.array([pos]), pos, cache, n_layers)
            pos += 1
        timing["decode_ms"] = (time.perf_counter() - t0) * 1000
        timing["prompt_tokens"], timing["tokens"] = len(ids), len(out)
        text = self.tok.decode(out, skip_special_tokens=True)
        if not language:
            if text.startswith("language ") and "<asr_text>" in text:
                text = text.split("<asr_text>", 1)[1]
        return text.strip(), timing


def load_embed(W: Weights) -> np.ndarray:
    return W.matrix("model.embed_tokens")


def pcm(req: dict) -> np.ndarray:
    raw = base64.b64decode(req["audio"])
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768


def cmd_run(a):
    cfg, W = Cfg(a.model), Weights(a.model)
    t0 = time.time()
    embed = load_embed(W)
    log(f"词表还原好（{time.time() - t0:.0f} s）")
    if a.torch:
        backend = TorchBackend(a.model, cfg, W, embed)
        if a.encoder:
            # 编码器用神经引擎的包、解码器用 torch：只看编码器的误差会不会改字
            ane_enc, t_enc = load_function(a.encoder, "encode")
            backend.encode = lambda mel, mask: ane_enc.predict({"mel": mel.astype(np.float16), "mask": mask.astype(np.float16)})["emb"]
            backend.load_secs["encoder"] = round(t_enc, 1)
    else:
        backend = CoreMLBackend(a.encoder, a.decoder, a.prefill, a.units, a.enc_units)
        log(f"加载（含神经引擎编译）：{backend.load_secs}")
    if not a.torch and not a.decoder:
        raise SystemExit("只有编码器的包时用 encode-only")
    tr = Transcriber(a.model, backend, cfg, embed, a.kv, a.prefill)
    reqs = [json.loads(l) for l in open(a.requests)]
    if a.limit:
        reqs = reqs[a.offset:a.offset + a.limit]
    with open(a.out, "w", encoding="utf-8") as fo:
        if a.warmup:
            tr.transcribe(np.zeros(16000, dtype=np.float32), max_tokens=8)
        marks.start("utt")
        for i, r in enumerate(reqs):
            wav = pcm(r)
            t0 = time.perf_counter()
            text, timing = tr.transcribe(wav, r.get("context", ""), r.get("language") or None, r.get("max_tokens") or 512)
            ms = (time.perf_counter() - t0) * 1000
            fo.write(json.dumps({"i": i + a.offset, "text": text, "audio_secs": round(len(wav) / 16000, 2), "ms": round(ms, 2),
                                 "timing": {k: round(v, 2) if isinstance(v, float) else v for k, v in timing.items()}},
                                ensure_ascii=False) + "\n")
            fo.flush()
            if i % 20 == 0:
                log(f"{i + 1}/{len(reqs)} {ms:.0f} ms {text[:30]}")
        marks.end("utt", len(reqs))
    if hasattr(backend, "load_secs"):
        json.dump({"load_secs": backend.load_secs}, open(a.out + ".load.json", "w"))


def cmd_encode_only(a):
    """只量编码器：每条请求的特征 → 声音的表示，存下来和参照比（--ref 是另一个后端存的 npz）"""
    cfg, W = Cfg(a.model), Weights(a.model)
    if a.torch:
        enc = Encoder(W, cfg).eval()

        def run(mel, mask):
            with torch.no_grad():
                return enc(torch.from_numpy(mel), torch.from_numpy(mask)).numpy()
        load = 0.0
    else:
        m, load = load_function(a.encoder, "encode", a.units)

        def run(mel, mask):
            return m.predict({"mel": mel.astype(np.float16), "mask": mask.astype(np.float16)})["emb"]
    reqs = [json.loads(l) for l in open(a.requests)]
    if a.limit:
        reqs = reqs[a.offset:a.offset + a.limit]
    outs, times = {}, []
    for i, r in enumerate(reqs):
        wav = pcm(r)
        if len(wav) < 16000:
            wav = np.concatenate([wav, np.zeros(16000 - len(wav), dtype=np.float32)])
        feats = logmel(wav, cfg.mels)
        t0 = time.perf_counter()
        parts = []
        for mel, mask, valid in encoder_windows(feats, cfg):
            parts.append(np.asarray(run(mel, mask), dtype=np.float32)[0, :, 0, :valid].T)
        times.append((time.perf_counter() - t0) * 1000)
        outs[str(i + a.offset)] = np.concatenate(parts, axis=0)
    np.savez(a.out, **outs)
    res = {"n": len(reqs), "load_secs": round(load, 1), "ms_p50": round(statistics.median(times), 2), "ms_mean": round(statistics.mean(times), 2)}
    if a.ref:
        ref = np.load(a.ref)
        cos = []
        for k, v in outs.items():
            r = ref[k]
            c = (v * r).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(r, axis=1) + 1e-12)
            cos.append(float(c.min()))
        res["cos_min"], res["cos_p50"] = round(min(cos), 6), round(statistics.median(cos), 6)
    print(json.dumps(res, ensure_ascii=False))
    json.dump(res, open(a.out + ".json", "w"))


def cmd_micro(a):
    """只量单次调用：编码器一个窗口、解码器读提示一次（prefill 个位置）、出一个字一次。输入是固定的随机数，不经 Python 的转写流程。"""
    cfg = Cfg(a.model)
    rng = np.random.default_rng(0)
    res = {"units": a.units, "reps": a.reps}

    def timeit(m, feeds):
        m.predict(feeds)
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            m.predict(feeds)
            ts.append((time.perf_counter() - t0) * 1000)
        return {"p50": round(statistics.median(ts), 2), "min": round(min(ts), 2)}
    if a.encoder:
        m, load = load_function(a.encoder, "encode", a.units)
        S = cfg.chunks_per_window * POS_PER_CHUNK
        res["encode_window"] = dict(timeit(m, {"mel": rng.standard_normal((cfg.chunks_per_window, 1, cfg.mels, CHUNK_FRAMES)).astype(np.float16) * 0.5,
                                               "mask": np.zeros((1, S, 1, S), np.float16)}), load_secs=round(load, 1))
    if a.decoder:
        kvw = cfg.kv_heads * cfg.head_dim
        parts, head_dir = decoder_parts(a.decoder)
        for kind, T in (("prefill", a.prefill), ("step", 1)):
            total, load_total = 0.0, 0.0
            for j, lo, hi, pkg in parts:
                m, load = load_function(pkg, f"c{j}_{kind}", a.units)
                feeds = {"x": (rng.standard_normal((1, cfg.hidden, 1, T)) * 0.02).astype(np.float16),
                         "cos": np.ones((1, cfg.head_dim, 1, T), np.float16), "sin": np.zeros((1, cfg.head_dim, 1, T), np.float16),
                         "mask": np.zeros((1, a.kv + T, 1, T), np.float16)}
                for i in range(lo, hi):
                    feeds[f"k{i}"] = np.zeros((1, kvw, 1, a.kv), np.float16)
                    feeds[f"v{i}"] = np.zeros((1, kvw, 1, a.kv), np.float16)
                r = timeit(m, feeds)
                res[f"c{j}_{kind}"] = dict(r, load_secs=round(load, 1))
                total += r["p50"]
                load_total += load
            res[kind] = {"p50_sum_of_chunks": round(total, 2), "load_secs": round(load_total, 1), "positions": T}
        m, load = load_function(head_dir, "head", a.units)
        res["head"] = dict(timeit(m, {"h": (rng.standard_normal((1, cfg.hidden, 1, 1)) * 0.5).astype(np.float16)}), load_secs=round(load, 1))
        res["per_token_ms"] = round(res["step"]["p50_sum_of_chunks"] + res["head"]["p50"], 2)
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False)


def cmd_build_encoder(a):
    cfg, W = Cfg(a.model), Weights(a.model)
    S = cfg.chunks_per_window * POS_PER_CHUNK
    fn = Function("encode", Encoder(W, cfg), [("mel", (cfg.chunks_per_window, 1, cfg.mels, CHUNK_FRAMES), "fp16"), ("mask", (1, S, 1, S), "fp16")],
                  ["emb"], {"op": "encode", "seq": S})
    man = build_package([fn], a.out, int8_block=a.int8, place=not a.no_place)
    # 引擎里的适配器（ANEAudioEncoder）读的清单；接着用 tools/plugin_manifest.py --adapter qwen3_asr_encoder 生成 plugin.json
    ane = {"format": 1, "backend": "coreml",
           "runtime": {"chunks_per_window": cfg.chunks_per_window, "chunk_frames": CHUNK_FRAMES, "positions_per_chunk": POS_PER_CHUNK,
                       "mels": cfg.mels, "width": cfg.hidden},
           "functions": {name: {"op": f["op"], "seq": f["seq"], "inputs": f["inputs"], "outputs": f["outputs"], "default": True}
                         for name, f in man["functions"].items()}}
    with open(os.path.join(a.out, "ane.json"), "w", encoding="utf-8") as fh:
        json.dump(ane, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")


def cmd_build_decoder(a):
    """--part c<j> 只转第 j 段、--part head 只转输出层（各进程并行转，见 decoder_parts）；--part all 全部转进一个包。"""
    cfg, W = Cfg(a.model), Weights(a.model)
    bounds = chunk_bounds(cfg, a.chunk_layers)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(bounds, open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "chunks.json"), "w"))
    picked = list(enumerate(bounds))
    if a.part.startswith("c"):
        picked = [picked[int(a.part[1:])]]
    elif a.part == "head":
        picked = []
    fns = []
    for j, (lo, hi) in picked:
        mod = DecoderChunk(W, cfg, lo, hi)
        for name, T in ((f"c{j}_prefill", a.prefill), (f"c{j}_step", 1)):
            if a.only_step and T != 1:
                continue
            ins, outs = chunk_io(cfg, T, a.kv, lo, hi)
            fns.append(Function(name, mod, ins, outs, {"op": "extend", "seq": T, "kv": a.kv, "layers": [lo, hi]}))
    if a.part in ("all", "head") and not a.no_head:
        fns.append(Function("head", Head(W, cfg, load_embed(W)), [("h", (1, cfg.hidden, 1, 1), "fp16")], ["logits"], {"op": "head"}))
    q = a.int8 if not a.int8.isdigit() else int(a.int8)
    man = build_package(fns, a.out, int8_block=q, place=not a.no_place, place_only=a.place_only)
    man["chunks"] = [list(b) for _, b in picked]
    man["kv"], man["prefill"] = a.kv, a.prefill
    json.dump(man, open(os.path.join(a.out, "build.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-encoder")
    b.add_argument("--model", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--int8", type=int, default=0)
    b.add_argument("--no-place", action="store_true")
    d = sub.add_parser("build-decoder")
    d.add_argument("--model", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--kv", type=int, default=256)
    d.add_argument("--prefill", type=int, default=128)
    d.add_argument("--int8", default="64", help="64（每 64 个一组 8 位）、channel（每通道 8 位）、lut8 / lut6 / lut4（查表）、0（不压缩）")
    d.add_argument("--chunk-layers", type=int, default=7, help="每段几层")
    d.add_argument("--part", default="all", help="c0、c1…（只转这一段）、head（只转输出层）、all")
    d.add_argument("--only-step", action="store_true", help="只转出字用的那个函数（调试）")
    d.add_argument("--no-head", action="store_true")
    d.add_argument("--no-place", action="store_true")
    d.add_argument("--place-only", action="store_true", help="只看放置，不合包、不编译")
    mc = sub.add_parser("micro")
    mc.add_argument("--model", required=True)
    mc.add_argument("--encoder", default="")
    mc.add_argument("--decoder", default="")
    mc.add_argument("--units", default="ane", choices=("ane", "cpu", "gpu"))
    mc.add_argument("--kv", type=int, default=256)
    mc.add_argument("--prefill", type=int, default=128)
    mc.add_argument("--reps", type=int, default=30)
    mc.add_argument("--out", default="")
    for name in ("run", "encode-only"):
        r = sub.add_parser(name)
        r.add_argument("--model", required=True)
        r.add_argument("--encoder", default="")
        r.add_argument("--decoder", default="")
        r.add_argument("--torch", action="store_true")
        r.add_argument("--requests", required=True)
        r.add_argument("--out", required=True)
        r.add_argument("--limit", type=int, default=0)
        r.add_argument("--offset", type=int, default=0)
        r.add_argument("--kv", type=int, default=256)
        r.add_argument("--prefill", type=int, default=128)
        r.add_argument("--warmup", action="store_true")
        r.add_argument("--ref", default="")
        r.add_argument("--units", default="ane", choices=("ane", "cpu", "gpu"), help="Core ML 用哪块：神经引擎、只用 CPU、GPU")
        r.add_argument("--enc-units", default="", choices=("", "ane", "cpu", "gpu"), help="编码器另用哪块（默认同 --units）")
    a = ap.parse_args()
    {"build-encoder": cmd_build_encoder, "build-decoder": cmd_build_decoder, "run": cmd_run, "encode-only": cmd_encode_only,
     "micro": cmd_micro}[a.cmd](a)


if __name__ == "__main__":
    main()
