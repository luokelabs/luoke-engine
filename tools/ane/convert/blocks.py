"""ANE 适配的积木（torch）。照 Apple「Deploying Transformers on the Apple Neural Engine」的规矩写：

- 张量一律 [B, C, 1, S]：通道在第 1 维，序列在最后一维（ANE 按最后一维 64 字节对齐，序列放这里不浪费）；
- 线性层换 1×1 卷积（权重 [N, K, 1, 1]）；
- 注意力按头拆开，用 einsum 算，不做 reshape/transpose；
- RoPE 的 cos/sin、注意力 mask 由调用方算好当输入传进来（ANE 的三角函数是分段近似）；
- 归一化写成 fp16 不溢出的形式；大词表的输出层切块，在图里合 logsumexp。

同一份模块现在交给 coremltools（Core ML，macOS 15+），以后交给 Core AI（coreai_torch，torch.export，macOS 27+）。
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

NEG = -1.0e4          # 加性 mask 用的「负无穷」：fp16 能表示，softmax 后为 0


def to_bc1s(x: torch.Tensor) -> torch.Tensor:
    """[B, S, C] → [B, C, 1, S]"""
    return x.transpose(1, 2).unsqueeze(2)


def from_bc1s(x: torch.Tensor) -> torch.Tensor:
    """[B, C, 1, S] → [B, S, C]"""
    return x.squeeze(2).transpose(1, 2)


def _t(a) -> torch.Tensor:
    return a.detach().float() if isinstance(a, torch.Tensor) else torch.as_tensor(a, dtype=torch.float32)


class Linear(nn.Module):
    """nn.Linear 的 ANE 写法：1×1 卷积，输入输出 [B, C, 1, S]。weight 是 [out, in]（和 nn.Linear 一样）。"""

    def __init__(self, weight, bias=None):
        super().__init__()
        w = _t(weight)
        self.conv = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=bias is not None)
        self.conv.weight.data = w[:, :, None, None].contiguous()
        if bias is not None:
            self.conv.bias.data = _t(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class RMSNorm(nn.Module):
    """沿通道维（dim=1）的 RMSNorm，fp16 不溢出：先按每个位置的最大绝对值缩放再平方，比值里缩放约掉，
    eps 跟着缩放（y = (x/m) / sqrt(mean((x/m)^2) + eps/m^2)，和原式相等）。eps/m^2 写成 (sqrt(eps)/m)^2：
    m 小时 m*m 在 fp16 里是非规格化数（m = 1e-3 时 1e-6），ANE 把它冲成 0，eps/0 = inf，整个向量变成 0。
    offset=1.0 是 Gemma、Qwen3.5 的 (1 + weight) 写法；weight=None 是不带增益的（如 q/k 的 L2 前处理用不到它）。"""

    def __init__(self, weight=None, eps: float = 1e-6, offset: float = 0.0, channels: Optional[int] = None):
        super().__init__()
        self.eps = eps
        if weight is not None:
            w = _t(weight) + offset
            self.register_buffer("w", w.reshape(1, -1, 1, 1))
        else:
            self.w = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
        xs = x / m
        var = (xs * xs).mean(dim=1, keepdim=True)
        e = math.sqrt(self.eps) / m
        y = xs * torch.rsqrt(var + e * e)
        return y * self.w if self.w is not None else y


def l2norm(x: torch.Tensor, dim: int = 1, eps: float = 1e-6) -> torch.Tensor:
    """fp16 不溢出的 L2 归一化（同上的缩放法）"""
    m = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-3)
    xs = x / m
    e = math.sqrt(eps) / m                                   # 同上：不算 m*m，免得 fp16 下冲成 0
    return xs * torch.rsqrt((xs * xs).sum(dim=dim, keepdim=True) + e * e)


def rotate_half(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """非交错的 rotate_half：沿通道维把前后两半换位、前半取负。交错（interleaved）的 RoPE 请在适配器里置换 q/k 投影的行，化成这种。"""
    a, b = torch.chunk(x, 2, dim=dim)      # 不用 x.shape 算切点：torch.jit.trace 会把形状算术记成 aten::Int，coremltools 9 转不了
    return torch.cat([-b, a], dim=dim)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rot_dim: int) -> torch.Tensor:
    """x: [B, D, 1, S]（一个头）；cos/sin: [1 或 B, rot_dim, 1, S]，调用方算好传进来。只转前 rot_dim 个通道（部分旋转）。"""
    if rot_dim == x.shape[1]:
        return x * cos + rotate_half(x) * sin
    xr, xp = x[:, :rot_dim], x[:, rot_dim:]      # 常数切片，同上不用形状算术
    return torch.cat([xr * cos + rotate_half(xr) * sin, xp], dim=1)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: Optional[torch.Tensor], n_heads: int, n_kv: int,
              head_dim: int, scale: Optional[float] = None, q_heads: Optional[Sequence[torch.Tensor]] = None) -> torch.Tensor:
    """按头拆开的注意力（Apple split_einsum 的写法）。
    q: [B, H*D, 1, Sq]；k, v: [B, KV*D, 1, Sk]；mask: 加性，[B 或 1, Sk, 1, Sq]（被盖的位置是 NEG）。
    q_heads 给了就直接用（已经按头切好、转好 RoPE 的 [B, D, 1, Sq] 列表）。返回 [B, H*D, 1, Sq]。"""
    scale = scale if scale is not None else 1.0 / math.sqrt(head_dim)
    qs = list(q_heads) if q_heads is not None else list(torch.split(q, head_dim, dim=1))
    ks = torch.split(k, head_dim, dim=1)
    vs = torch.split(v, head_dim, dim=1)
    group = n_heads // n_kv
    outs = []
    for h in range(n_heads):
        kh, vh = ks[h // group], vs[h // group]
        w = torch.einsum("bchq,bchk->bkhq", qs[h] * scale, kh)        # [B, Sk, 1, Sq]
        if mask is not None:
            w = w + mask
        w = torch.softmax(w, dim=1)
        outs.append(torch.einsum("bkhq,bchk->bchq", w, vh))            # [B, D, 1, Sq]
    return torch.cat(outs, dim=1)


class ChunkedLogSumExp(nn.Module):
    """大词表输出层：权重 [V, C] 切成每块 ≤ chunk 行的 1×1 卷积，图里合出每个位置的 logsumexp（[B, 1, 1, S]）。
    目标 token 的 logit 不在这里算：tie_word_embeddings 的模型由调用方把目标 token 的嵌入行当输入传进来，点乘即可，
    不用把整张 logits 传回 CPU。"""

    def __init__(self, weight, chunk: int = 16384, scale: float = 1.0):
        super().__init__()
        w = _t(weight)
        self.scale = scale
        self.parts = nn.ModuleList(Linear(p) for p in torch.split(w, chunk, dim=0))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        ms, ss = [], []
        for p in self.parts:
            z = p(h) * self.scale if self.scale != 1.0 else p(h)       # [B, Vc, 1, S]
            m = z.amax(dim=1, keepdim=True)
            ms.append(m)
            ss.append(torch.exp(z - m).sum(dim=1, keepdim=True))
        M = torch.stack(ms, dim=0).amax(dim=0)
        tot = sum(s * torch.exp(m - M) for s, m in zip(ss, ms))
        return M + torch.log(tot)


class ChunkedLogits(nn.Module):
    """要整张 logits 时（联想取前 k 个）：切块算、在通道维拼回 [B, V, 1, S]。只给最后一个位置用，别对整段序列用。"""

    def __init__(self, weight, chunk: int = 16384):
        super().__init__()
        self.parts = nn.ModuleList(Linear(p) for p in torch.split(_t(weight), chunk, dim=0))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.cat([p(h) for p in self.parts], dim=1)
