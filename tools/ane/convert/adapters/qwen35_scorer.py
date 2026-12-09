"""输入法打分模型（Qwen3.5-0.8B-Base，mlx-lm 4 位仿射量化）的 ANE 适配器。

    python tools/ane/convert/adapt.py --adapter qwen35_scorer --model <Qwen3.5-0.8B-Base-4bit> --out <包目录> \
        [--opt kv=256] [--opt chunk=8] [--opt extend=8,32,128] [--opt xscore_e=16] [--opt xscore=16x4,16x8,16x16,8x4] \
        [--opt score=] [--opt gen_b=8] [--opt gen_t=4,8]

权重：4 位量化反量化成 fp16 进图（和 GPU 那条路算的是同一个量化模型；反量化见 qwen35_weights.py，引擎查词表用同一种算法）。

函数（全部 B=1 的共享前缀状态进、合并成一条序列的 [1, C, 1, N] 布局，N = 行数 × 每行 token 数）：
  extend_t{T}          从一个前缀状态往后接 T 个 token（右补齐，valid 标出真的几个）。出：新的递归状态、卷积尾巴、新位置的 K/V、
                       最后一个真位置的隐状态和 logsumexp。从头算前文就是从全零状态接。
  xscore_e{E}_b{B}_t{T} 打分的主力：先把前缀接上 ≤ E 个 token（同 extend），再从接好的状态给 B 个候选、每个 T 个 token 打分，
                       一次调用。ANE 每次调用都要把 1.5 GB 权重读一遍（约 20 ms），打字时「快照之后差一两个 token + 一批候选」
                       合成一次调用比分两次快一倍。投影和 MLP 对两段一起算，只有混合序列的部分分开。
  score_b{B}_t{T}      （默认不做）只打分不接前缀；xscore 的前缀增量为空时等价。
  gen_b{B}_t{T}        联想 / 续写用：同 score，但出每行最后一个位置（sel 选）的整张 logits。
  head_b{B}            只有输出层：隐状态 → 整张 logits（联想的第一个 token）。
目标 token 的 logit（隐状态·嵌入行，权重共享）由引擎在 CPU 上用 float32 点乘；图里只出隐状态和 logsumexp。

ANE 上踩到、已绕开的坑（都在 M3 Ultra、macOS 26.4.1、coremltools 9 上实测）：
  1. 核长 4 的深度卷积 ANE 不接；沿最后一维的错位切片（偏移 1/2/3）也不接 → 短卷积这段把序列换到通道维再错位相加；
     沿最后一维的切分 / 拼接只放在 16 对齐的地方。
  2. softplus 不接 → relu(x) + log(1 + exp(−|x|))。
  3. matmul 的两个输入是同一个张量时 ANE 编译整个失败（ANECCompile FAILED，整图退回 CPU）→ P² 写成 −matmul(P, −P)。
     批维广播的 matmul 也避开（把行和位置并成一维）。
  4. 归一化里的 eps/(m·m) 在 fp16 下落进非规格化数被冲成 0 → 写成 (√eps/m)²（blocks.RMSNorm / l2norm 也有这个问题，这里另写）。
  5. ANE 的 sigmoid / silu 在 0 附近有 2–5e-3 的绝对误差，DeltaNet 的 q/k 随后做 L2 归一化会把它放大 → 都用 exp 写。
  6. DeltaNet 的输出 y 很小（中位 RMS 3e-4），fp16 下精度不够 → q 乘 Y_SCALE，门控 RMSNorm 的 eps 乘 Y_SCALE²。

Gated DeltaNet 的写法（README 规矩 9）：块内用 WY 形式。块长 C 内：
  Δ[t,i] = Σ_{i<j≤t} log g_j 用常数矩阵一次乘出来（不用前缀和相减，fp16 下误差跟 |Δ| 走而不是跟累计的 |Γ| 走）；
  A[t,i] = β_t·exp(Δ[t,i])·(k_t·k_i)（i<t），(I+A)⁻¹ = Π_k (I + (−A)^{2^k})，log₂C 次倍增；
  D = (I+A)⁻¹(βV − βγK·S₀ᵀ)，Y = γQ·S₀ᵀ + (exp(Δ)∘QKᵀ)·D，S_end = γ_end·S₀ + Dᵀ·diag(exp(Δ_end))·K。
  extend 里一个块接一个块（块数固定，图里展开）；score / gen（和 xscore 的候选）T ≤ chunk 时一行就是一块，
  T > chunk 时每行切成 T/chunk 块，第一块从共用的前缀状态起，之后各行带着自己的状态接下去。
块长默认 8：(I+A)⁻¹ 的倍增在 fp16 下随块长丢精度，块长 16 时每块最后几个位置误差陡增（第 16 位对 fp32 的 top-1 只有 92%），
块长 8 时各位置一样平。块长 4 时 extend_t128 是 32 块的图，系统编译几个小时编不完。
补齐：extend 右补齐，补的位置 β=0、log g=0（状态原样传过去）；因果关系保证真位置看不到后面补的；卷积尾巴用 sel_conv 选最后 3 个真位置。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONVERT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # tools/ane/convert
if CONVERT not in sys.path:
    sys.path.insert(0, CONVERT)

import blocks  # noqa: E402
from adapt import Function, diff, log, run_torch, time_calls, verify_against_torch  # noqa: E402
from qwen35_weights import NEG, PREFIX, Embedding, QwenWeights, load_tokenizer, rope_cos_sin  # noqa: E402

KIND = "score"


class Cfg:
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
        assert self.hk == self.hv, "这个适配器只写了 k 头数 = v 头数（0.8B 是 16/16）"
        assert t.get("tie_word_embeddings", c.get("tie_word_embeddings")), "输出层用嵌入行点乘，要求权重共享"


class Geo:
    """一个函数的形状。mode：
      extend  B=1，T 个新 token（分块顺序算），出新状态；
      score / gen  B 行各 T 个 token，都从同一个前缀状态起；T > chunk 时每行再分块，各行带自己的状态往后接；
      xscore  先把前缀接上 E 个 token（同 extend），再从接好的状态起给 B×T 个候选打分——打字时最常见的一次请求只要一次 ANE 调用
              （ANE 每次调用要把 1.5 GB 权重整个读一遍，约 20 ms，调用次数比算多少 token 要紧）；
      head  只有输出层。"""

    def __init__(self, mode: str, B: int, T: int, L: int, chunk: int, E: int = 0):
        self.mode, self.B, self.T, self.L, self.E = mode, B, T, L, E
        self.N = B * T
        self.sub = 1                     # score / gen 每行分几块
        if mode == "extend":
            self.C = min(T, chunk)
            assert T % self.C == 0
            self.G = T // self.C
        elif mode in ("score", "gen"):
            self.C = min(T, chunk)
            assert T % self.C == 0
            self.sub = T // self.C
            self.G = B * self.sub
        else:
            self.C, self.G = T, B
        assert self.C & (self.C - 1) == 0, "块长要是 2 的幂（倍增求逆）"
        if mode == "xscore":
            self.ext = Geo("extend", 1, E, L, chunk)
            self.cand = Geo("score", B, T, L, chunk)
            assert E % 16 == 0 and self.N % 16 == 0, "沿最后一维切开的地方要 16 对齐（ANE 不接错位切片）"


# DeltaNet 的输出 y = S·q 很小（中位数 RMS 约 3e-4，不少头 1e-5 以下），fp16 里落进非规格化数、ANE 上直接冲成 0，
# 后面的 RMSNorm 又把它放大回单位量级，误差就成了 O(1)。q 乘上 Y_SCALE（只影响 y，不影响状态），RMSNorm 的 eps 乘 Y_SCALE²，
# 数学上不变。
Y_SCALE = 256.0


def silu(x: torch.Tensor) -> torch.Tensor:
    """x·sigmoid(x) 写成 x / (1 + exp(−x))。ANE 的 silu / sigmoid 算子在 0 附近有 2–5e-3 的绝对误差（实测：真值 ~1e-5 的输出
    给出 −1.7e-3）；DeltaNet 的 q/k 随后做 L2 归一化，整头都很小的向量会被这点误差放大成方向错的单位向量（第 0 层相对误差 0.7）。
    换成 exp 写法后同一处误差 3e-3 → 落回 fp16 的舍入量级。exp 溢出成 inf 时 x/inf = 0，正确。"""
    return x / (1.0 + torch.exp(-x))


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """同上的原因，sigmoid 也用 exp 写。"""
    return 1.0 / (1.0 + torch.exp(-x))


def softplus(x: torch.Tensor) -> torch.Tensor:
    """softplus 的稳定写法（ANE 不接 softplus 算子）：max(x, 0) + log(1 + exp(−|x|))。"""
    return torch.relu(x) + torch.log(1.0 + torch.exp(-x.abs()))


# 归一化：blocks.RMSNorm / blocks.l2norm 的缩放写法里 eps/(m·m) 在 m < 8e-3 时 m·m 落进 fp16 非规格化数，ANE 冲成 0，
# eps/0 = inf，整个向量变 0（实测第 0 层 q/k 的 l2norm 在 ANE 上相对误差 0.7）。这里改成 (√eps/m)²：m ≥ 1e-3 时比值 ≤ 1 不溢出，
# m 大时下溢成 0 也无妨（Σ(x/m)² ≥ 1）。数学上和原式相等。
def _norm(x: torch.Tensor, dim: int, eps: float, mean: bool) -> torch.Tensor:
    m = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-3)
    xs = x / m
    r = (eps ** 0.5) / m
    ss = (xs * xs).mean(dim=dim, keepdim=True) if mean else (xs * xs).sum(dim=dim, keepdim=True)
    return xs * torch.rsqrt(ss + r * r)


def l2norm(x: torch.Tensor, dim: int = 1, eps: float = 1e-6) -> torch.Tensor:
    return _norm(x, dim, eps, mean=False)


def rms_last(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """沿最后一维的 RMSNorm。"""
    return _norm(x, -1, eps, mean=True) * w


class RMSNorm(blocks.RMSNorm):
    """沿通道维的 RMSNorm（同 blocks.RMSNorm，换成上面不下溢的写法）。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = _norm(x, 1, self.eps, mean=True)
        return y * self.w if self.w is not None else y


class MLP(nn.Module):
    def __init__(self, W: QwenWeights, p: str):
        super().__init__()
        g, u = W.get(p + "mlp.gate_proj.weight"), W.get(p + "mlp.up_proj.weight")
        self.inter = g.shape[0]
        self.gu = blocks.Linear(np.concatenate([g, u], 0))
        self.down = blocks.Linear(W.get(p + "mlp.down_proj.weight"))

    def forward(self, x):
        g, u = torch.split(self.gu(x), [self.inter, self.inter], dim=1)
        return self.down(silu(g) * u)


class DeltaLayer(nn.Module):
    """Gated DeltaNet 层（qwen3_5.GatedDeltaNet + MLP）。"""

    def __init__(self, W: QwenWeights, i: int, cfg: Cfg):
        super().__init__()
        p, a = f"layers.{i}.", f"layers.{i}.linear_attn."
        self.cfg = cfg
        self.ln = RMSNorm(W.get(p + "input_layernorm.weight"), eps=cfg.eps)
        parts = [W.get(a + n) for n in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight")]
        self.splits = [x.shape[0] for x in parts]
        self.proj = blocks.Linear(np.concatenate(parts, 0))
        cw = W.get(a + "conv1d.weight")[:, :, 0]                                 # [conv_dim, K]
        # 深度卷积（核长 4）ANE 不接（MLComputePlan 报 conv 不支持），沿最后一维错位切片也不接：
        # 卷积这一段把序列换到通道维（[1, 位置, 行, conv_dim]），沿通道维错位切片、乘每通道权重再相加
        self.register_buffer("cw", torch.from_numpy(np.ascontiguousarray(cw.T)).float().reshape(cfg.ck, 1, 1, 1, cfg.conv_dim))
        self.register_buffer("negA", -torch.exp(torch.from_numpy(W.get(a + "A_log").astype(np.float32))).reshape(1, -1, 1, 1))
        self.register_buffer("dtb", torch.from_numpy(W.get(a + "dt_bias")).reshape(1, -1, 1, 1))
        self.register_buffer("nw", torch.from_numpy(W.get(a + "norm.weight")))
        self.out = blocks.Linear(W.get(a + "out_proj.weight"))
        self.ln2 = RMSNorm(W.get(p + "post_attention_layernorm.weight"), eps=cfg.eps)
        self.mlp = MLP(W, p)

    def causal_conv(self, ci, T: int):
        """ci: [1, T+K-1, R, conv] → [1, T, R, conv]：out[t] = Σ_j w[j]·ci[t+j]（mlx Conv1d 的互相关，valid）。"""
        K = self.cfg.ck
        out = None
        for j in range(K):
            part = torch.split(ci, [j, T, K - 1 - j], dim=1)[1] if 0 < j < K - 1 else \
                (torch.split(ci, [T, K - 1], dim=1)[0] if j == 0 else torch.split(ci, [K - 1, T], dim=1)[1])
            out = part * self.cw[j] if out is None else out + part * self.cw[j]
        return out

    def mix(self, qkv, a, b, s, c, ctx, geo: Geo):
        """短卷积 + DeltaNet 核心 + 门控前的 RMSNorm。返回 y [1, H*Dv, 1, N]、（extend 时）新状态和新卷积尾巴。"""
        cfg = self.cfg
        H, D = cfg.hv, cfg.dk
        K1 = cfg.ck - 1
        # 卷积尾巴 c 的布局是 [1, K-1, 1, conv_dim]（位置在通道维）
        if geo.mode == "extend":
            ci = torch.cat([c, qkv.transpose(1, 3)], dim=1)                   # [1, T+K-1, 1, conv]
            c_out = torch.matmul(ctx["sel_conv"], ci.reshape(1, geo.T + K1, cfg.conv_dim)).reshape(1, K1, 1, cfg.conv_dim)
            co = self.causal_conv(ci, geo.T).transpose(1, 3)                  # [1, conv, 1, T]
        else:
            q4 = qkv.reshape(1, cfg.conv_dim, geo.B, geo.T).transpose(1, 3)   # [1, T, B, conv]
            ci = torch.cat([c.expand(1, K1, geo.B, cfg.conv_dim), q4], dim=1)
            co = self.causal_conv(ci, geo.T).transpose(1, 3).reshape(1, cfg.conv_dim, 1, geo.N)
            c_out = None
        co = silu(co)
        q, k, v = torch.split(co, [cfg.key_dim, cfg.key_dim, cfg.value_dim], dim=1)
        beta = sigmoid(b)
        lg = self.negA * softplus(a + self.dtb)                               # log g ≤ 0
        if geo.mode == "extend":
            beta = beta * ctx["valid"]
            lg = lg * ctx["valid"]
        y, s_out = delta_core(q, k, v, beta, lg, s, ctx, geo, H, D, want_state=geo.mode == "extend")
        y = rms_last(y, self.nw, cfg.eps * Y_SCALE ** 2)                      # [H, G, C, Dv]；y 放大过，eps 跟着放大
        return y.permute(0, 3, 1, 2).reshape(1, H * D, 1, geo.N), s_out, c_out

    def forward(self, h, s, c, ctx, geo: Geo):
        qkv, z, a, b = torch.split(self.proj(self.ln(h)), self.splits, dim=1)
        if geo.mode == "xscore":
            # 投影、MLP 对前缀增量和候选一起算（一份权重读一次），只有混合序列的部分分开：候选从接好前缀后的状态起
            sp = [geo.ext.N, geo.cand.N]
            (qe, qc), (ae, ac), (be, bc) = (torch.split(t, sp, dim=3) for t in (qkv, a, b))
            ye, s_out, c_out = self.mix(qe, ae, be, s, c, ctx["ext"], geo.ext)
            yc, _, _ = self.mix(qc, ac, bc, s_out, c_out, ctx["cand"], geo.cand)
            y = torch.cat([ye, yc], dim=3)
        else:
            y, s_out, c_out = self.mix(qkv, a, b, s, c, ctx, geo)
        h = h + self.out(y * silu(z))
        h = h + self.mlp(self.ln2(h))
        return h, s_out, c_out


def delta_core(q, k, v, beta, lg, s, ctx, geo: Geo, H: int, D: int, want_state: bool):
    """块内 WY 形式的 gated delta rule。q/k/v: [1, H*D, 1, N]；beta/lg: [1, H, 1, N]；s: [1, H, Dv, Dk]。
    返回 y [H, G, C, Dv] 和（want_state 时）最后的状态 [1, H, Dv, Dk]。"""
    G, C = geo.G, geo.C

    def heads(x):
        return x.reshape(H, D, G, C).permute(0, 2, 3, 1)                     # [H, G, C, D]

    qh = l2norm(heads(q), dim=-1) * (Y_SCALE * D ** -0.5)              # y 整体放大 Y_SCALE 倍，见 Y_SCALE
    kh = l2norm(heads(k), dim=-1)
    vh = heads(v)
    bt = beta.reshape(H, G, C, 1)
    lgr = lg.reshape(H * G, C)
    dl = torch.matmul(lgr, ctx["Wd"]).reshape(H, G, C, C)                    # Δ[t,i]，上三角处为 0
    lcum = torch.matmul(lgr, ctx["U1"]).reshape(H, G, C, 1)                  # log γ_t（含 t）
    dec = torch.exp(dl) * ctx["tril"]                                        # exp(Δ)，i ≤ t
    kt = kh.transpose(-1, -2)
    A = bt * dec * torch.matmul(kh, kt) * ctx["stril"]                        # 严格下三角
    # (I+A)⁻¹ = Π (I + P^{2^k})，P = −A。ANE 编译器在 matmul 两个输入是同一个张量时失败（ANECCompile FAILED），
    # 所以平方写成 P² = −matmul(P, −P)，两边是不同的张量（负号那份顺手留着当下一轮的 −P）
    P, negP = -A, A
    X = ctx["eye"] + P
    for _ in range(int(math.log2(C)) - 1):
        negP = torch.matmul(P, negP)
        P = -negP
        X = X + torch.matmul(X, P)
    gam = torch.exp(lcum)
    U = torch.matmul(X, bt * vh)                                             # [H, G, C, Dv]
    Wk = torch.matmul(X, (bt * gam) * kh)                                    # [H, G, C, Dk]
    Mq = dec * torch.matmul(qh, kt)
    Qg = qh * gam
    S = s.reshape(H, 1, D, D)                                                # [H, 1, Dv, Dk]
    if geo.mode != "extend" and geo.sub == 1:
        # 各行共用 S₀：把行和位置并成一维做 [H, G*C, D] @ [H, D, D]（不靠批维广播，ANE 编译器不接广播的 matmul）
        St = s.reshape(H, D, D).transpose(-1, -2)
        Dd = U - torch.matmul(Wk.reshape(H, G * C, D), St).reshape(H, G, C, D)
        return torch.matmul(Qg.reshape(H, G * C, D), St).reshape(H, G, C, D) + torch.matmul(Mq, Dd), None
    if geo.mode != "extend":
        # 每行切成 sub 块（块 g = 行 b × sub + 第 m 块）：第 0 块从共用的 S₀ 起（同上），之后每行带着自己的状态 [H, B, Dv, Dk] 往后接
        sub, B = geo.sub, G // geo.sub

        def blk(x, m, last):
            return torch.chunk(x.reshape(H, B, sub, C, last), sub, dim=2)[m].reshape(H, B, C, last)
        lend = torch.matmul(lgr, ctx["E1"]).reshape(H, G, C, 1)
        gtot = torch.exp(torch.matmul(lgr, ctx["ones"]).reshape(H, G, 1, 1))
        St = s.reshape(H, D, D).transpose(-1, -2)
        S0 = s.reshape(H, 1, D, D)
        Sr = None
        ys = []
        for m in range(sub):
            Um, Wm, Qm, Mm = blk(U, m, D), blk(Wk, m, D), blk(Qg, m, D), blk(Mq, m, C)
            if m == 0:
                Dd = Um - torch.matmul(Wm.reshape(H, B * C, D), St).reshape(H, B, C, D)
                ys.append(torch.matmul(Qm.reshape(H, B * C, D), St).reshape(H, B, C, D) + torch.matmul(Mm, Dd))
            else:
                Srt = Sr.transpose(-1, -2)
                Dd = Um - torch.matmul(Wm, Srt)
                ys.append(torch.matmul(Qm, Srt) + torch.matmul(Mm, Dd))
            if m < sub - 1:
                e = torch.exp(blk(lend, m, 1))
                gend = torch.chunk(gtot.reshape(H, B, sub, 1, 1), sub, dim=2)[m].reshape(H, B, 1, 1)
                Sr = gend * (S0 if m == 0 else Sr) + torch.matmul((Dd * e).transpose(-1, -2), blk(kh, m, D))
        return torch.stack(ys, dim=2).reshape(H, G, C, D), None
    lend = torch.matmul(lgr, ctx["E1"]).reshape(H, G, C, 1)                  # log(γ_end/γ_i)
    gtot = torch.exp(torch.matmul(lgr, ctx["ones"]).reshape(H, G, 1, 1))     # γ_end（整块的衰减）
    ys = []
    for g in range(G):
        sl = slice(g, g + 1)
        St = S.transpose(-1, -2)
        Dd = U[:, sl] - torch.matmul(Wk[:, sl], St)
        ys.append(torch.matmul(Qg[:, sl], St) + torch.matmul(Mq[:, sl], Dd))
        if want_state or g < G - 1:
            e = torch.exp(lend[:, sl])
            gend = gtot[:, sl]                                               # [H, 1, 1, 1]
            S = gend * S + torch.matmul((Dd * e).transpose(-1, -2), kh[:, sl])
    y = ys[0] if G == 1 else torch.cat(ys, dim=1)
    return y, S.reshape(1, H, D, D)


class AttnLayer(nn.Module):
    """全注意力层（qwen3_next.Qwen3NextAttention：带输出门、q/k 各自 RMSNorm、部分 RoPE）+ MLP。"""

    def __init__(self, W: QwenWeights, i: int, cfg: Cfg):
        super().__init__()
        p, a = f"layers.{i}.", f"layers.{i}.self_attn."
        self.cfg = cfg
        self.ln = RMSNorm(W.get(p + "input_layernorm.weight"), eps=cfg.eps)
        qw = W.get(a + "q_proj.weight").reshape(cfg.nh, 2, cfg.hd, cfg.hidden)  # 每头 [query; gate]
        rows = [qw[:, 0].reshape(-1, cfg.hidden), qw[:, 1].reshape(-1, cfg.hidden), W.get(a + "k_proj.weight"), W.get(a + "v_proj.weight")]
        self.splits = [r.shape[0] for r in rows]
        self.proj = blocks.Linear(np.concatenate(rows, 0))
        self.qn = RMSNorm(W.get(a + "q_norm.weight"), eps=cfg.eps)
        self.kn = RMSNorm(W.get(a + "k_norm.weight"), eps=cfg.eps)
        self.o = blocks.Linear(W.get(a + "o_proj.weight"))
        self.ln2 = RMSNorm(W.get(p + "post_attention_layernorm.weight"), eps=cfg.eps)
        self.mlp = MLP(W, p)

    def forward(self, h, Kp, Vp, ctx, geo: Geo):
        cfg = self.cfg
        q, gate, k, v = torch.split(self.proj(self.ln(h)), self.splits, dim=1)
        cos, sin = ctx["cos"], ctx["sin"]
        qh = [blocks.apply_rope(self.qn(t), cos, sin, cfg.rot) for t in torch.split(q, cfg.hd, dim=1)]
        kh = [blocks.apply_rope(self.kn(t), cos, sin, cfg.rot) for t in torch.split(k, cfg.hd, dim=1)]
        vh = list(torch.split(v, cfg.hd, dim=1))
        kp, vp = torch.split(Kp, cfg.hd, dim=1), torch.split(Vp, cfg.hd, dim=1)
        scale = cfg.hd ** -0.5
        group = cfg.nh // cfg.nkv
        ein = lambda a, b: torch.einsum("bchq,bchk->bkhq", a, b)      # noqa: E731  [1, Sk, 1, Sq]
        mix = lambda w, v_: torch.einsum("bkhq,bchk->bchq", w, v_)    # noqa: E731
        outs = []
        if geo.mode == "xscore":
            sp = [geo.ext.N, geo.cand.N]
            ks = [torch.split(t, sp, dim=3) for t in kh]
            vs = [torch.split(t, sp, dim=3) for t in vh]
            for i in range(cfg.nh):
                j = i // group
                qe, qc = torch.split(qh[i] * scale, sp, dim=3)
                (ke, kc), (ve, vc) = ks[j], vs[j]
                # 前缀增量：看旧前缀 + 自己（因果）
                w = torch.softmax(torch.cat([ein(qe, kp[j]) + ctx["kv_mask"], ein(qe, ke) + ctx["ext"]["new_mask"]], dim=1), dim=1)
                w1, w2 = torch.split(w, [geo.L, sp[0]], dim=1)
                oe = mix(w1, vp[j]) + mix(w2, ve)
                # 候选：看旧前缀 + 前缀增量里真的那几个 + 自己这一行（因果）
                w = torch.softmax(torch.cat([ein(qc, kp[j]) + ctx["kv_mask"], ein(qc, ke) + ctx["ext_mask"],
                                             ein(qc, kc) + ctx["cand"]["new_mask"]], dim=1), dim=1)
                w1, w2, w3 = torch.split(w, [geo.L, sp[0], sp[1]], dim=1)
                oc = mix(w1, vp[j]) + mix(w2, ve) + mix(w3, vc)
                outs.append(torch.cat([oe, oc], dim=3))
            k_new = torch.cat([t[0] for t in ks], dim=1)
            v_new = torch.cat([t[0] for t in vs], dim=1)
        else:
            for i in range(cfg.nh):
                j = i // group
                qs = qh[i] * scale
                w = torch.softmax(torch.cat([ein(qs, kp[j]) + ctx["kv_mask"], ein(qs, kh[j]) + ctx["new_mask"]], dim=1), dim=1)
                w1, w2 = torch.split(w, [geo.L, geo.N], dim=1)
                outs.append(mix(w1, vp[j]) + mix(w2, vh[j]))
            k_new, v_new = torch.cat(kh, dim=1), torch.cat(vh, dim=1)
        h = h + self.o(torch.cat(outs, dim=1) * sigmoid(gate))
        h = h + self.mlp(self.ln2(h))
        return h, k_new, v_new


class Head(nn.Module):
    """权重共享的输出层：嵌入表切块的 1×1 卷积。lse() 图里合 logsumexp，logits() 拼回整张。"""

    def __init__(self, E: np.ndarray, chunk: int = 16384):
        super().__init__()
        self.parts = nn.ModuleList(blocks.Linear(p) for p in np.split(E, range(chunk, E.shape[0], chunk), axis=0))

    def lse(self, h):
        return self._lse([p(h) for p in self.parts])

    def logits_lse(self, h):
        """整张 logits 和 logsumexp，输出层权重只读一遍。"""
        zs = [p(h) for p in self.parts]
        return torch.cat(zs, dim=1), self._lse(zs)

    @staticmethod
    def _lse(zs):
        ms, ss = [], []
        for z in zs:
            m = z.amax(dim=1, keepdim=True)
            ms.append(m)
            ss.append(torch.exp(z - m).sum(dim=1, keepdim=True))
        M = ms[0]
        for m in ms[1:]:
            M = torch.maximum(M, m)
        tot = ss[0] * torch.exp(ms[0] - M)
        for s, m in zip(ss[1:], ms[1:]):
            tot = tot + s * torch.exp(m - M)
        return M + torch.log(tot)

    def logits(self, h):
        return torch.cat([p(h) for p in self.parts], dim=1)


class Body(nn.Module):
    """全部权重（各函数共用一份）。"""

    def __init__(self, model_dir: str):
        super().__init__()
        self.cfg = cfg = Cfg(model_dir)
        W = QwenWeights(model_dir)
        self.layers = nn.ModuleList((DeltaLayer if t == "delta" else AttnLayer)(W, i, cfg) for i, t in enumerate(cfg.types))
        self.norm = RMSNorm(W.get("norm.weight"), eps=cfg.eps)
        self.head = Head(W.get("embed_tokens.weight"))


CONST_KEYS = ("Wd", "U1", "E1", "tril", "stril", "eye", "ones", "new_mask")


def _consts(geo: Geo) -> dict:
    if geo.mode == "xscore":
        out = {"e_" + k: v for k, v in _consts(geo.ext).items()}
        out.update({"c_" + k: v for k, v in _consts(geo.cand).items()})
        return out
    C = geo.C
    idx = torch.arange(C)
    tril = (idx[:, None] >= idx[None, :]).float()
    Wd = torch.zeros(C, C, C)                    # Wd[j, t, i] = 1 当 i < j ≤ t
    for t in range(C):
        for i in range(t + 1):
            Wd[i + 1:t + 1, t, i] = 1.0
    out = {"Wd": Wd.reshape(C, C * C), "U1": (idx[:, None] <= idx[None, :]).float(),          # U1[j, t] = 1 当 j ≤ t
           "E1": (idx[:, None] > idx[None, :]).float(),                                       # E1[j, i] = 1 当 j > i
           "tril": tril, "stril": tril - torch.eye(C), "eye": torch.eye(C), "ones": torch.ones(C, 1)}
    if geo.mode != "head":
        n = torch.arange(geo.N)
        same = (n[:, None] // geo.T) == (n[None, :] // geo.T)
        causal = n[:, None] <= n[None, :]                                   # [k, q]：k ≤ q
        m = torch.where(same & causal, torch.zeros(()), torch.full((), NEG))
        out["new_mask"] = m.reshape(1, geo.N, 1, geo.N)
    return out


class Fn(nn.Module):
    """一个函数（一个固定形状）。权重在共用的 Body 里。"""

    def __init__(self, body: Body, geo: Geo):
        super().__init__()
        self.body, self.geo = body, geo
        for k, v in _consts(geo).items():
            self.register_buffer(k, v)
        cfg = body.cfg
        self.n_delta = cfg.types.count("delta")
        self.n_attn = cfg.types.count("attn")

    def forward(self, *args):
        geo, b = self.geo, self.body
        if geo.mode == "head":
            return b.head.logits_lse(args[0])
        if geo.mode == "xscore":
            ctx = {"ext": {k: getattr(self, "e_" + k) for k in CONST_KEYS}, "cand": {k: getattr(self, "c_" + k) for k in CONST_KEYS}}
            x, ctx["cos"], ctx["sin"], ctx["kv_mask"], ctx["ext_mask"] = args[:5]
            ctx["ext"]["valid"], ctx["ext"]["sel_conv"], sel_last = args[5:8]
            ctx["ext"]["kv_mask"] = ctx["cand"]["kv_mask"] = ctx["kv_mask"]
            i = 8
        else:
            ctx = {k: getattr(self, k) for k in CONST_KEYS}
            x, ctx["cos"], ctx["sin"], ctx["kv_mask"] = args[:4]
            i = 4
            if geo.mode == "extend":
                ctx["valid"], ctx["sel_conv"], sel_last = args[4:7]
                i = 7
            elif geo.mode == "gen":
                ctx["sel"] = args[4]
                i = 5
        nd, na = self.n_delta, self.n_attn
        S, Cs, K, V = args[i:i + nd], args[i + nd:i + 2 * nd], args[i + 2 * nd:i + 2 * nd + na], args[i + 2 * nd + na:i + 2 * nd + 2 * na]
        h = x
        s_out, c_out, k_new, v_new = [], [], [], []
        di = ai = 0
        for layer in b.layers:
            if isinstance(layer, DeltaLayer):
                h, so, co = layer(h, S[di], Cs[di], ctx, geo)
                s_out.append(so)
                c_out.append(co)
                di += 1
            else:
                h, kn, vn = layer(h, K[ai], V[ai], ctx, geo)
                k_new.append(kn)
                v_new.append(vn)
                ai += 1
        hn = b.norm(h)
        if geo.mode == "score":
            return hn, b.head.lse(hn)
        if geo.mode == "gen":
            return b.head.logits_lse(torch.matmul(hn, ctx["sel"]))
        if geo.mode == "xscore":
            he, hc = torch.split(hn, [geo.ext.N, geo.cand.N], dim=3)
            hl = torch.matmul(he, sel_last)                                  # [1, C, 1, 1]
            lse = b.head.lse(torch.cat([hc, hl], dim=3))                     # 输出层只读一遍：候选和前缀最后一个位置拼在一起
            lc, ll = torch.split(lse, [geo.cand.N, 1], dim=3)
            return (*s_out, *c_out, *k_new, *v_new, hl, ll, hc, lc)
        hl = torch.matmul(hn, sel_last)                                      # [1, C, 1, 1]
        return (*s_out, *c_out, *k_new, *v_new, hl, b.head.lse(hl))


def io_spec(cfg: Cfg, geo: Geo):
    """(inputs, outputs)，顺序和 Fn.forward 一致。"""
    nd, na = cfg.types.count("delta"), cfg.types.count("attn")
    if geo.mode == "head":
        return [("h", (1, cfg.hidden, 1, geo.B), "fp16")], ["logits", "lse"]
    L = geo.L
    N = geo.ext.N + geo.cand.N if geo.mode == "xscore" else geo.N
    ins = [("x", (1, cfg.hidden, 1, N), "fp16"), ("cos", (1, cfg.rot, 1, N), "fp16"), ("sin", (1, cfg.rot, 1, N), "fp16"),
           ("kv_mask", (1, L, 1, 1), "fp16")]
    if geo.mode in ("extend", "xscore"):
        Ne = geo.ext.N if geo.mode == "xscore" else N
        if geo.mode == "xscore":
            ins += [("ext_mask", (1, Ne, 1, 1), "fp16")]
        ins += [("valid", (1, 1, 1, Ne), "fp16"), ("sel_conv", (1, cfg.ck - 1, Ne + cfg.ck - 1), "fp16"), ("sel_last", (1, 1, Ne, 1), "fp16")]
    elif geo.mode == "gen":
        ins += [("sel", (1, 1, N, geo.B), "fp16")]
    ins += [(f"s{i}", (1, cfg.hv, cfg.dv, cfg.dk), "fp16") for i in range(nd)]
    ins += [(f"c{i}", (1, cfg.ck - 1, 1, cfg.conv_dim), "fp16") for i in range(nd)]
    ins += [(f"k{j}", (1, cfg.nkv * cfg.hd, 1, L), "fp16") for j in range(na)]
    ins += [(f"v{j}", (1, cfg.nkv * cfg.hd, 1, L), "fp16") for j in range(na)]
    if geo.mode == "score":
        outs = ["h", "lse"]
    elif geo.mode == "gen":
        outs = ["logits", "lse"]
    else:
        outs = [f"s{i}_out" for i in range(nd)] + [f"c{i}_out" for i in range(nd)] + [f"k{j}_new" for j in range(na)] + \
               [f"v{j}_new" for j in range(na)] + ["h_last", "lse_last"]
        if geo.mode == "xscore":
            outs += ["h", "lse"]
    return ins, outs


def _opts(opts: dict) -> dict:
    ints = lambda s: [int(x) for x in str(s).split(",") if x]     # noqa: E731
    pairs = lambda s: [tuple(int(v) for v in x.split("x")) for x in str(s).split(",") if x]     # noqa: E731
    return {"kv": int(opts.get("kv", 256)), "chunk": int(opts.get("chunk", 8)),
            "extend": ints(opts.get("extend", "8,32,128")), "score": pairs(opts.get("score", "")),
            "xscore_e": int(opts.get("xscore_e", 16)), "xscore": pairs(opts.get("xscore", "16x4,16x8,16x16,8x4")),
            # 16x1、16x2、8x2（短候选少补齐，打字探针的 p90 54.6 → 40.0 ms）核对时 log 概率误差大了一个量级（最大 0.3 → 7.5），
            # 首选仍一致；查清之前不进默认档位，要试用 --opt xscore=16x1,16x2,16x4,16x8,16x16,8x2,8x4
            "gen_b": int(opts.get("gen_b", 8)), "gen_t": ints(opts.get("gen_t", "4,8"))}


_BODY = {}


def body_for(model_dir: str) -> Body:
    if model_dir not in _BODY:
        torch.set_num_threads(8)
        _BODY[model_dir] = Body(model_dir).eval()
    return _BODY[model_dir]


def geos(o: dict) -> list:
    out = [(f"extend_t{T}", Geo("extend", 1, T, o["kv"], o["chunk"])) for T in o["extend"]]
    out += [(f"score_b{B}_t{T}", Geo("score", B, T, o["kv"], o["chunk"])) for B, T in o["score"]]
    out += [(f"xscore_e{o['xscore_e']}_b{B}_t{T}", Geo("xscore", B, T, o["kv"], o["chunk"], o["xscore_e"])) for B, T in o["xscore"]]
    if o["gen_t"]:
        out += [(f"gen_b{o['gen_b']}_t{T}", Geo("gen", o["gen_b"], T, o["kv"], o["chunk"])) for T in o["gen_t"]]
        out += [(f"head_b{o['gen_b']}", Geo("head", o["gen_b"], 1, o["kv"], o["chunk"]))]
    return out


def functions(model_dir: str, opts: dict) -> list:
    o = _opts(opts)
    body = body_for(model_dir)
    fns = []
    for name, geo in geos(o):
        ins, outs = io_spec(body.cfg, geo)
        meta = {"op": geo.mode, "batch": geo.B, "seq": geo.T, "kv": geo.L}
        if geo.mode == "extend":
            meta["chunk"] = geo.C
        if geo.mode == "xscore":
            meta.update(ext=geo.E, chunk=geo.ext.C)
            if geo.cand.sub > 1:
                meta["cand_chunk"] = geo.cand.C
        fns.append(Function(name, Fn(body, geo), ins, outs, meta))
    return fns


def runtime_meta(model_dir: str, opts: dict) -> dict:
    o = _opts(opts)
    cfg = Cfg(model_dir)
    return {"prefix": PREFIX, "kv_cap": o["kv"], "hidden": cfg.hidden, "vocab": cfg.vocab,
            "n_delta": cfg.types.count("delta"), "n_attn": cfg.types.count("attn"), "layer_types": cfg.types,
            "rot_dim": cfg.rot, "rope_theta": cfg.theta, "conv_kernel": cfg.ck, "chunk": o["chunk"],
            "state_shapes": {"s": [1, cfg.hv, cfg.dv, cfg.dk], "c": [1, cfg.ck - 1, 1, cfg.conv_dim], "kv": [1, cfg.nkv * cfg.hd, 1, o["kv"]]},
            "embedding": "运行时从模型目录的 4 位嵌入表按行反量化（同 qwen35_weights.Embedding）",
            "worker_ops": {"score": "ane", "predict": "ane" if o["gen_t"] else "mlx", "continue": "ane" if o["gen_t"] else "mlx"}}


# ---------------------------------------------------------------- 朴素的 float32 参照（核对用：逐 token 递推，独立于上面的分块写法）

class Naive:
    """同一个量化模型的 float32 朴素实现（torch，CPU）：DeltaNet 逐 token 递推，注意力显式算。用来分出误差来自哪儿：
    ANE（fp16）对它、线上 MLX（bf16 激活）对它。"""

    def __init__(self, model_dir: str):
        torch.set_num_threads(8)
        self.cfg = cfg = Cfg(model_dir)
        W = QwenWeights(model_dir)
        g = lambda n: torch.from_numpy(np.ascontiguousarray(W.get(n), dtype=np.float32))   # noqa: E731
        self.E = g("embed_tokens.weight")
        self.norm = g("norm.weight")
        self.L = []
        for i, t in enumerate(cfg.types):
            p = f"layers.{i}."
            d = {"ln": g(p + "input_layernorm.weight"), "ln2": g(p + "post_attention_layernorm.weight"),
                 "gate": g(p + "mlp.gate_proj.weight"), "up": g(p + "mlp.up_proj.weight"), "down": g(p + "mlp.down_proj.weight")}
            if t == "delta":
                a = p + "linear_attn."
                d.update(qkv=g(a + "in_proj_qkv.weight"), z=g(a + "in_proj_z.weight"), pa=g(a + "in_proj_a.weight"), pb=g(a + "in_proj_b.weight"),
                         conv=g(a + "conv1d.weight")[:, :, 0], A=torch.exp(g(a + "A_log")), dtb=g(a + "dt_bias"), nw=g(a + "norm.weight"),
                         out=g(a + "out_proj.weight"))
            else:
                a = p + "self_attn."
                d.update(q=g(a + "q_proj.weight"), k=g(a + "k_proj.weight"), v=g(a + "v_proj.weight"), o=g(a + "o_proj.weight"),
                         qn=g(a + "q_norm.weight"), kn=g(a + "k_norm.weight"))
            self.L.append(d)
        inv = cfg.theta ** (-torch.arange(0, cfg.rot, 2, dtype=torch.float64) / cfg.rot)
        self.inv = inv

    @staticmethod
    def rms(x, w, eps):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w

    def empty(self, B=1):
        c = self.cfg
        st = []
        for t in c.types:
            if t == "delta":
                st.append({"conv": torch.zeros(B, c.ck - 1, c.conv_dim), "S": torch.zeros(B, c.hv, c.dv, c.dk)})
            else:
                st.append({"K": torch.zeros(B, c.nkv, 0, c.hd), "V": torch.zeros(B, c.nkv, 0, c.hd)})
        return {"n": 0, "layers": st}

    @staticmethod
    def repeat(st, B):
        return {"n": st["n"], "layers": [{k: v.expand(B, *v.shape[1:]).clone() for k, v in d.items()} for d in st["layers"]]}

    def rope(self, x, pos):
        r = self.cfg.rot
        ang = (pos[:, None].double() * self.inv[None, :]).float()           # [S, r/2]
        cos, sin = torch.cos(ang), torch.sin(ang)
        x1, x2, xp = x[..., :r // 2], x[..., r // 2:r], x[..., r:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos, xp], -1)

    @torch.no_grad()
    def forward(self, ids, st):
        """ids: [B, S]（各行从同一位置 st['n'] 起）。返回归一化后的隐状态 [B, S, C]，就地更新 st。"""
        c = self.cfg
        B, S = ids.shape
        h = self.E[ids]
        pos = torch.arange(st["n"], st["n"] + S)
        for d, t, ls in zip(self.L, c.types, st["layers"]):
            x = self.rms(h, d["ln"], c.eps)
            if t == "delta":
                qkv = x @ d["qkv"].T
                z = (x @ d["z"].T).reshape(B, S, c.hv, c.dv)
                b = x @ d["pb"].T
                a = x @ d["pa"].T
                ci = torch.cat([ls["conv"], qkv], 1)                            # [B, K-1+S, conv]
                ls["conv"] = ci[:, -(c.ck - 1):].clone()
                co = sum(ci[:, j:j + S] * d["conv"][:, j] for j in range(c.ck))
                co = F.silu(co)
                q, k, v = torch.split(co, [c.key_dim, c.key_dim, c.value_dim], -1)
                q = q.reshape(B, S, c.hk, c.dk)
                k = k.reshape(B, S, c.hk, c.dk)
                q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * c.dk ** -0.5      # gated_delta.normalize_qk
                k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
                v = v.reshape(B, S, c.hv, c.dv)
                beta = sigmoid(b)
                g = torch.exp(-d["A"] * F.softplus(a + d["dtb"]))
                Sx = ls["S"]
                ys = []
                for tt in range(S):
                    Sx = Sx * g[:, tt, :, None, None]
                    kv = (Sx * k[:, tt, :, None, :]).sum(-1)
                    delta = (v[:, tt] - kv) * beta[:, tt, :, None]
                    Sx = Sx + k[:, tt, :, None, :] * delta[..., None]
                    ys.append((Sx * q[:, tt, :, None, :]).sum(-1))
                ls["S"] = Sx
                y = torch.stack(ys, 1)                                          # [B, S, H, Dv]
                y = self.rms(y, d["nw"], c.eps) * F.silu(z)
                r = y.reshape(B, S, -1) @ d["out"].T
            else:
                qg = (x @ d["q"].T).reshape(B, S, c.nh, 2 * c.hd)
                q, gate = qg[..., :c.hd], qg[..., c.hd:].reshape(B, S, -1)
                k = (x @ d["k"].T).reshape(B, S, c.nkv, c.hd)
                v = (x @ d["v"].T).reshape(B, S, c.nkv, c.hd).transpose(1, 2)
                q = self.rope(self.rms(q, d["qn"], c.eps).transpose(1, 2), pos)
                k = self.rope(self.rms(k, d["kn"], c.eps).transpose(1, 2), pos)
                K = torch.cat([ls["K"], k], 2)
                V = torch.cat([ls["V"], v], 2)
                ls["K"], ls["V"] = K, V
                rep = c.nh // c.nkv
                Kr, Vr = K.repeat_interleave(rep, 1), V.repeat_interleave(rep, 1)
                w = (q @ Kr.transpose(-1, -2)) * c.hd ** -0.5                    # [B, H, S, P+S]
                P = K.shape[2] - S
                mask = torch.ones(S, P + S, dtype=torch.bool).tril(P)
                w = w.masked_fill(~mask, float("-inf")).softmax(-1)
                o = (w @ Vr).transpose(1, 2).reshape(B, S, -1)
                r = (o * torch.sigmoid(gate)) @ d["o"].T
            h = h + r
            x2 = self.rms(h, d["ln2"], c.eps)
            h = h + (F.silu(x2 @ d["gate"].T) * (x2 @ d["up"].T)) @ d["down"].T
        st["n"] += S
        return self.rms(h, self.norm, c.eps)

    def logprobs(self, hn):
        z = hn @ self.E.T
        return z - torch.logsumexp(z, -1, keepdim=True)


# ---------------------------------------------------------------- 核对、量速度用的输入（合成的文字，不用任何人的输入记录）

SAMPLE_TEXT = ("今天下午三点在会议室讨论下一版的发布计划，请把这份合同的第三条和第七条对照一下。"
               "Please find attached the invoice for October; payment is due within 30 days. "
               "北京明天有小雨，最高气温十二度，出门记得带伞。我想找上个月关于报销流程的那封邮件，里面有发票的照片。"
               "The quarterly numbers look better than expected, but we still need to review the plan. "
               "老师说下周三之前要交读书报告，麻烦帮我订一张明天早上去上海的高铁票。")
PREFIX_TOKENS = 20       # 各函数共用的前文：先从全零状态接这么多个 token（用 extend_t32，右补齐）


class Sampler:
    """照引擎（Swift 的 ANEScorer）的写法给每个函数配一组输入。前文先由 torch（fp32）的 extend 从全零状态接上 PREFIX_TOKENS 个
    token，各函数都从这个状态往后接；状态和输入都存成 fp16，转好的包和 torch 模块（或两个包之间）吃同一份。"""

    def __init__(self, model_dir: str, o: dict):
        self.o = o
        self.body = body_for(model_dir)
        cfg = self.cfg = self.body.cfg
        tok = load_tokenizer(model_dir)
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        self.ids = tok.encode(PREFIX + SAMPLE_TEXT)
        self.emb = Embedding(QwenWeights(model_dir))
        self.L = o["kv"]
        nd, na = cfg.types.count("delta"), cfg.types.count("attn")
        self.n = 0
        self.s = [np.zeros((1, cfg.hv, cfg.dv, cfg.dk), np.float16) for _ in range(nd)]
        self.c = [np.zeros((1, cfg.ck - 1, 1, cfg.conv_dim), np.float16) for _ in range(nd)]
        self.k = [np.zeros((1, cfg.nkv * cfg.hd, 1, self.L), np.float16) for _ in range(na)]
        self.v = [np.zeros((1, cfg.nkv * cfg.hd, 1, self.L), np.float16) for _ in range(na)]
        need = PREFIX_TOKENS + max([o["xscore_e"] + B + T for B, T in o["xscore"]] + [max(o["extend"] or [0]) + 1, 64])
        if len(self.ids) < need:
            self.ids = (self.ids * (need // len(self.ids) + 1))[:need]
        geo = Geo("extend", 1, 32, self.L, o["chunk"])
        feed = self.state()
        feed.update(self.extend_inputs(self.ids[:PREFIX_TOKENS], geo.T))
        self.prefix_out = run_torch(self.torch_fn("prefix", geo), feed)
        self.after(self.prefix_out, PREFIX_TOKENS)

    def torch_fn(self, name: str, geo: Geo) -> Function:
        ins, outs = io_spec(self.cfg, geo)
        return Function(name, Fn(self.body, geo), ins, outs)

    def cols(self, ids, count: int) -> np.ndarray:
        """嵌入行 → [1, hidden, 1, count]；不够的列是 0"""
        x = np.zeros((count, self.cfg.hidden), np.float16)
        if ids:
            x[:len(ids)] = self.emb.rows(ids)
        return x.T[None, :, None, :].copy()

    def rope(self, positions) -> tuple:
        c, s = rope_cos_sin(positions, self.cfg.rot, self.cfg.theta)
        return c[None, :, None, :].astype(np.float16), s[None, :, None, :].astype(np.float16)

    def state(self) -> dict:
        feed = {"kv_mask": np.full((1, self.L, 1, 1), NEG, np.float16)}
        feed["kv_mask"][0, :self.n] = 0
        feed.update({f"s{i}": a for i, a in enumerate(self.s)})
        feed.update({f"c{i}": a for i, a in enumerate(self.c)})
        feed.update({f"k{j}": a for j, a in enumerate(self.k)})
        feed.update({f"v{j}": a for j, a in enumerate(self.v)})
        return feed

    def ext_inputs(self, n: int, width: int) -> dict:
        tail = self.cfg.ck - 1
        valid = np.zeros((1, 1, 1, width), np.float16)
        valid[..., :n] = 1
        sel_conv = np.zeros((1, tail, width + tail), np.float16)
        for j in range(tail):
            sel_conv[0, j, n + j] = 1
        sel_last = np.zeros((1, 1, width, 1), np.float16)
        if n:
            sel_last[0, 0, n - 1, 0] = 1
        return {"valid": valid, "sel_conv": sel_conv, "sel_last": sel_last}

    def after(self, out: dict, n: int) -> None:
        """extend 的输出 → 接了 n 个 token 之后的状态（存成 fp16）"""
        self.s = [np.asarray(out[f"s{i}_out"], np.float16) for i in range(len(self.s))]
        self.c = [np.asarray(out[f"c{i}_out"], np.float16) for i in range(len(self.c))]
        for j in range(len(self.k)):
            self.k[j][..., self.n:self.n + n] = np.asarray(out[f"k{j}_new"], np.float16)[..., :n]
            self.v[j][..., self.n:self.n + n] = np.asarray(out[f"v{j}_new"], np.float16)[..., :n]
        self.n += n

    def rows(self, B: int, T: int, start: int) -> list:
        """B 行候选，第 b 行 1 + b % T 个 token，取样文里不同的位置"""
        return [self.ids[start + b:start + b + 1 + b % T] for b in range(B)]

    def extend_inputs(self, toks: list, width: int) -> dict:
        """从现在的状态往后接 toks（右补到 width）：x、cos、sin 和 valid、sel_conv、sel_last"""
        feed = {"x": self.cols(toks, width)}
        feed["cos"], feed["sin"] = self.rope(range(self.n, self.n + width))
        feed.update(self.ext_inputs(len(toks), width))
        return feed

    def feed(self, name: str, geo: Geo) -> dict:
        if geo.mode == "head":
            return {"h": self.head_input(geo.B)}
        n = self.n                       # 样文前 n 个 token 已经在状态里，往后从第 n 个接
        feed = self.state()
        if geo.mode == "extend":
            feed.update(self.extend_inputs(self.ids[n:n + max(1, geo.T - 3)], geo.T))
            return feed
        if geo.mode == "xscore":
            E, N, T = geo.E, geo.cand.N, geo.T
            r = max(1, E - 5)
            rows = self.rows(geo.B, T, n + r)
            ids = [t for row in rows for t in row + [self.pad] * (T - len(row))]
            feed["x"] = np.concatenate([self.cols(self.ids[n:n + r], E), self.cols(ids, N)], axis=3)
            feed["cos"], feed["sin"] = self.rope([n + i for i in range(E)] + [n + r + i % T for i in range(N)])
            feed.update(self.ext_inputs(r, E))
            feed["ext_mask"] = np.full((1, E, 1, 1), NEG, np.float16)
            feed["ext_mask"][0, :r] = 0
            return feed
        # score / gen：B 行各 T 个 token（右补 pad），都从同一个前文状态起
        T, N = geo.T, geo.N
        rows = self.rows(geo.B, T, n)
        ids = [t for row in rows for t in row + [self.pad] * (T - len(row))]
        feed["x"] = self.cols(ids, N)
        feed["cos"], feed["sin"] = self.rope([n + i % T for i in range(N)])
        if geo.mode == "gen":
            feed["sel"] = np.zeros((1, 1, N, geo.B), np.float16)
            for b, row in enumerate(rows):
                feed["sel"][0, 0, b * T + len(row) - 1, b] = 1
        return feed

    def head_input(self, B: int) -> np.ndarray:
        """输出层的输入：前文之后 B 个位置归一化后的隐状态（score 形状的 torch 模块算出来）"""
        T = 1 << max(0, (B - 1).bit_length())
        geo = Geo("score", 1, T, self.L, self.o["chunk"])
        out = run_torch(self.torch_fn("head_input", geo), self.feed("head_input", geo))
        return np.asarray(out["h"], np.float16)[..., :B].copy()


def sample_feeds(model_dir: str, opts: dict, sampler: Sampler = None) -> dict:
    """{函数名: 输入}，按默认参数（或 --opt 给的档位）的全部函数；--only 给了就只要那几个"""
    o = _opts(opts)
    keep = set(opts["only"].split(",")) if opts.get("only") else None
    sp = sampler or Sampler(model_dir, o)
    return {name: sp.feed(name, geo) for name, geo in geos(o) if keep is None or name in keep}


def _rewrite_check(model_dir: str, sp: Sampler) -> dict:
    """改写对不对（都是 fp32、都在 CPU）：分块写法的 extend 接前文后最后一个位置的隐状态和 logsumexp，
    对逐 token 递推的朴素写法（Naive）"""
    naive = Naive(model_dir)
    hn = naive.forward(torch.tensor([sp.ids[:PREFIX_TOKENS]]), naive.empty())[0, -1]
    lse = torch.logsumexp(hn @ naive.E.T, -1)
    return {"tokens": PREFIX_TOKENS, "h_last": diff(sp.prefix_out["h_last"], hn.numpy()),
            "lse_last": diff(sp.prefix_out["lse_last"], lse.reshape(1).numpy())}


# verify 的下限（adapt.verify_failures 查；低于就退出码 1）。按默认参数那 10 个函数量到的数留了余量定的
# （M3 Ultra、macOS 26.4.1，1.1.0 的清单）：
#   每个函数余弦最低的输出：0.994897（xscore_e16_b16_t16 的 h）到 1.0            → 不低于 0.99
#   h_last 的余弦：0.999018（extend_t128）到 0.99987                              → 不低于 0.998
#   lse_last 的最大差：0.0117 到 0.0324（值本身 18 到 26）                         → 不高于 0.1
#   分块对逐 token 递推（都是 fp32）：h_last 最大差 0.000134，lse_last 0.0         → 不高于 0.001
# xscore 的 h、lse 逐候选的最大差不设限：候选行越长差越大（lse 到 1.75），余弦已经管着。
# 这些数都是 lut 0（不做查表量化）的包量的；--lut 4、6、8 的包没量过，可能过不了这些下限。
VERIFY_LIMITS = {
    "cos_min": 0.99,
    "outputs": {"h_last": {"cos": 0.998}, "lse_last": {"max_abs": 0.1}},
    "rewrite_vs_naive": {"h_last": {"max_abs": 0.001}, "lse_last": {"max_abs": 0.001}},
}


def verify(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    t0 = time.time()
    fns = functions(model_dir, opts)
    sp = Sampler(model_dir, _opts(opts))
    res = verify_against_torch(pkg_dir, fns, sample_feeds(model_dir, opts, sp), detail=("h_last", "lse_last", "h", "lse", "logits"))
    res["rewrite_vs_naive"] = _rewrite_check(model_dir, sp)
    log("verify 改写对朴素写法：" + json.dumps(res["rewrite_vs_naive"], ensure_ascii=False))
    res["secs"] = round(time.time() - t0, 1)
    return res


def bench(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    return time_calls(pkg_dir, sample_feeds(model_dir, opts), reps=int(opts.get("reps", 12)))
