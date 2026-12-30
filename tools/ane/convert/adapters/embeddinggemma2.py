"""EmbeddingGemma 2 文字部分（嵌入）的 ANE 适配器：按 blocks.py 的规矩重写 24 层双向编码器。

    python tools/ane/convert/adapt.py --adapter embeddinggemma2 --model <embeddinggemma-2-bf16> --out <包目录> \
        [--opt buckets=128,256,512,1024,2048] [--opt segments=32] [--opt q_block=256]

照 mlx-vlm 的 embedding_gemma2（GPU 那条路用的实现）和模型目录 config.json 的 text_config 逐项对过：
- 输入：词表行 × sqrt(hidden)（参照按权重 dtype 乘，bf16 下 22.625）——词表查找在运行时（引擎的 ANEEmbedder），不进图；
- 每层：input_layernorm → 注意力 → post_attention_layernorm → 残差；pre_feedforward_layernorm → MLP（gate/up/down，
  gelu tanh 近似）→ post_feedforward_layernorm → 残差；逐层输入（PLE）→ 残差；最后整体乘 layer_scalar；
- 所有 RMSNorm 都是 weight 直接乘（Gemma 4 的 scale_shift=0，不是 1 + weight；检查点里 input_layernorm 的权重均值约 6.6
  也说明这一点），v_norm 不带增益；
- 注意力：双向（不分因果），scale = 1（靠 q_norm/k_norm），GQA；局部层（sliding_attention）4 头、2 个 kv 头、head_dim 256、
  RoPE theta 1e4、只看 |i-j| <= 512 的位置；全局层（第 6、12、18、24 层）4 头、1 个 kv 头、head_dim 512、theta 1e6；
  RoPE 非交错（两半），整个 head_dim 都转；
- 逐层输入（PLE）：per_layer_model_projection（512 → 24×512）作用在输入嵌入上 × hidden^-0.5，按层切成 512 维、
  共享一个 per_layer_projection_norm；层里 gelu(per_layer_input_gate(h)) × 它 → per_layer_projection → post_per_layer_input_norm；
  这里每层只算自己那 512 行（把 hidden^-0.5 并进权重），不一次算出 24 份占着内存；
- 末尾：norm → 均值池化（mask 里有效位置平均）→ embedding_projection（512 → 768）→ L2 归一化。
  投影是线性的，先池化再投影和参照（先投影再池化）数学上相同，少算 S-1 个位置的投影。

**函数都是 batch 1、固定 seq，一次调用里首尾相接放多条文本（拼接，最多 segments 条）**：每条只看自己那一段
（块对角的加性 mask），RoPE 位置每段从 0 数起，池化矩阵每行是一段的 1/n——和每条单独算数学上相同。
M3 Ultra 上实测 batch > 1 在 ANE 上每 token 反而更慢：(1, 256) 9.5 ms（2.7 万 token/s），(8, 256) 121 ms
（1.7 万 token/s）；(2, 512) 63 ms，(1, 512) 两次共 45 ms；(2, 1024) 150 ms，(1, 1024) 两次共 127 ms。
短文本补齐到 64 也白算。所以档位只分 seq，见 BUCKETS。

图的输入（都是 fp16）：x [1, 512, 1, S]（已乘好系数的嵌入）、mask [1, S, 1, S]（加性：同段可见，别的段和补的位置盖掉）、
mask_local [1, S, 1, S]（另外盖 |i-j| > 512；只有 S > 513 的档位才有，短档滑窗盖不到任何位置，局部层也用 mask）、
cos_l/sin_l [1, 256, 1, S]、cos_g/sin_g [1, 512, 1, S]（按每个位置在自己那段里的位置取）、pool [1, P, 1, S]
（第 p 行在第 p 段的位置上是 1/n）。输出 embedding [P, 768]（没用到的段是 0 向量）。
没有取决于数据的分支；以后 macOS 27 上 torch.export → Core AI 用同一份模块（torch.export.export 试过能导出）。

长档（S > 513，即 1024、2048）的注意力按 Q_BLOCK 个 query 一块算：滑窗层每块只取窗口里的 key
（[q0 - 512, q1 + 512)，其余位置 mask_local 本来就盖掉，结果不变），全局层每块对全部 key。块的边界都是 Python 常数，
图仍是固定形状。M3 Ultra 上实测（同样的输入，余弦 1.0）：2048 档 227 → 159 ms，1024 档 63 → 56 ms；按 512 一块 2048 档是 178 ms。
512 及以下滑窗盖不到任何位置，切块不省算力，不切。
"""
from __future__ import annotations

import json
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
from adapt import Function, time_calls, verify_against_torch  # noqa: E402
from qwen35_weights import NEG, SafeTensors  # noqa: E402

KIND = "embed"
# seq 档位（batch 都是 1）。128、256 每 token 最省（约 2.7 万 token/s），短文本拼进去；512、1024、2048 给长文本。
# 没有 64：单条短问句 (1, 64) 3.9 ms、(1, 128) 4.8 ms，差得不多，少一个函数少一次首次编译（每个 20~50 s）。
# 每次最多拼 SEGMENTS 条。可以用 --opt buckets=128,256,... 和 --opt segments=32 换。
BUCKETS = [128, 256, 512, 1024, 2048]
SEGMENTS = 32
Q_BLOCK = 256        # 长档注意力每块的 query 数；--opt q_block=0 关掉
PREFIX = "language_model."


# ---------------------------------------------------------------- 模型

def text_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tc = dict(cfg.get("text_config") or cfg)
    n = tc["num_hidden_layers"]
    tc.setdefault("layer_types", ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(n)])
    tc["layer_types"] = list(tc["layer_types"])
    tc["layer_types"][-1] = "full_attention"                     # 同参照的 TextConfig.__post_init__
    tc["per_layer_config"] = {f"{int(k):02d}": v for k, v in (tc.get("per_layer_config") or {}).items()}
    return tc


def layer_shape(tc: dict, i: int) -> tuple:
    """(头数, kv 头数, head_dim)"""
    o = tc["per_layer_config"].get(f"{i:02d}", {})
    return (o.get("num_attention_heads", tc["num_attention_heads"]), o.get("num_key_value_heads", tc["num_key_value_heads"]),
            o.get("head_dim", tc["head_dim"]))


def rope_dims(tc: dict) -> dict:
    out = {}
    for i, lt in enumerate(tc["layer_types"]):
        key = "local" if lt == "sliding_attention" else "global"
        out.setdefault(key, {"theta": float(tc["rope_parameters"][lt]["rope_theta"]), "dim": layer_shape(tc, i)[2]})
    return out


def load_weights(model_dir: str) -> dict:
    """文字部分的权重（fp32），不含词表（词表在运行时查）"""
    from safetensors import safe_open
    out = {}
    with safe_open(os.path.join(model_dir, "model.safetensors"), "pt") as f:
        for k in f.keys():
            kk = k.removeprefix("model.")
            if kk.startswith(PREFIX) and not kk.endswith("embed_tokens.weight"):
                out[kk[len(PREFIX):]] = f.get_tensor(k).float()
    return out


def gelu(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class Attention(nn.Module):
    def __init__(self, w: dict, pre: str, tc: dict, i: int):
        super().__init__()
        self.nh, self.nkv, self.hd = layer_shape(tc, i)
        eps = tc["rms_norm_eps"]
        self.q = blocks.Linear(w[pre + "q_proj.weight"])
        self.k = blocks.Linear(w[pre + "k_proj.weight"])
        self.v = blocks.Linear(w[pre + "v_proj.weight"])
        self.o = blocks.Linear(w[pre + "o_proj.weight"])
        self.q_norm = blocks.RMSNorm(w[pre + "q_norm.weight"], eps)
        self.k_norm = blocks.RMSNorm(w[pre + "k_norm.weight"], eps)
        self.v_norm = blocks.RMSNorm(None, eps)

    def forward(self, x, mask, cos, sin, seq: int = 0, q_block: int = 0, window: int = 0):
        """seq、q_block、window 都是 Python 常数（按档位定）：q_block 为 0 或不小于 seq 时整段一次算；
        否则按 q_block 个 query 一块，window > 0（滑窗层）时每块只取 [q0 - window, q1 + window) 的 key。"""
        hd = self.hd
        qs = [blocks.apply_rope(self.q_norm(t), cos, sin, hd) for t in torch.split(self.q(x), hd, dim=1)]
        ks = [blocks.apply_rope(self.k_norm(t), cos, sin, hd) for t in torch.split(self.k(x), hd, dim=1)]
        vs = [self.v_norm(t) for t in torch.split(self.v(x), hd, dim=1)]
        k = ks[0] if len(ks) == 1 else torch.cat(ks, dim=1)
        v = vs[0] if len(vs) == 1 else torch.cat(vs, dim=1)
        if not q_block or q_block >= seq:
            return self.o(blocks.attention(None, k, v, mask, self.nh, self.nkv, hd, scale=1.0, q_heads=qs))
        outs = []
        for q0 in range(0, seq, q_block):
            q1 = min(seq, q0 + q_block)
            k0, k1 = (max(0, q0 - window), min(seq, q1 + window)) if window else (0, seq)
            outs.append(blocks.attention(None, k[..., k0:k1], v[..., k0:k1], mask[:, k0:k1, :, q0:q1], self.nh, self.nkv, hd,
                                         scale=1.0, q_heads=[t[..., q0:q1] for t in qs]))
        return self.o(torch.cat(outs, dim=3))


class Layer(nn.Module):
    def __init__(self, w: dict, tc: dict, i: int):
        super().__init__()
        pre = f"layers.{i}."
        eps = tc["rms_norm_eps"]
        width = tc["hidden_size_per_layer_input"]
        self.local = tc["layer_types"][i] == "sliding_attention"
        self.window = tc["sliding_window"] if self.local else 0
        self.ln_in = blocks.RMSNorm(w[pre + "input_layernorm.weight"], eps)
        self.attn = Attention(w, pre + "self_attn.", tc, i)
        self.ln_post_attn = blocks.RMSNorm(w[pre + "post_attention_layernorm.weight"], eps)
        self.ln_pre_ff = blocks.RMSNorm(w[pre + "pre_feedforward_layernorm.weight"], eps)
        self.gate = blocks.Linear(w[pre + "mlp.gate_proj.weight"])
        self.up = blocks.Linear(w[pre + "mlp.up_proj.weight"])
        self.down = blocks.Linear(w[pre + "mlp.down_proj.weight"])
        self.ln_post_ff = blocks.RMSNorm(w[pre + "post_feedforward_layernorm.weight"], eps)
        # 逐层输入：这一层自己那 512 行投影，hidden^-0.5 并进权重
        proj = w["ple.per_layer_model_projection.weight"][i * width:(i + 1) * width] * (tc["hidden_size"] ** -0.5)
        self.ple_in = blocks.Linear(proj)
        self.ple_norm = blocks.RMSNorm(w["ple.per_layer_projection_norm.weight"], eps)
        self.ple_gate = blocks.Linear(w[pre + "ple_block.per_layer_input_gate.weight"])
        self.ple_proj = blocks.Linear(w[pre + "ple_block.per_layer_projection.weight"])
        self.ln_ple = blocks.RMSNorm(w[pre + "ple_block.post_per_layer_input_norm.weight"], eps)
        self.scalar = float(w[pre + "layer_scalar"].reshape(-1)[0])

    def forward(self, h, x0, mask, cos, sin, seq: int = 0, q_block: int = 0):
        h = h + self.ln_post_attn(self.attn(self.ln_in(h), mask, cos, sin, seq, q_block, self.window))
        a = self.ln_pre_ff(h)
        h = h + self.ln_post_ff(self.down(gelu(self.gate(a)) * self.up(a)))
        g = gelu(self.ple_gate(h)) * self.ple_norm(self.ple_in(x0))
        h = h + self.ln_ple(self.ple_proj(g))
        return h * self.scalar


class Encoder(nn.Module):
    """x [1, 512, 1, S] → embedding [P, 768]（已 L2 归一化）"""

    def __init__(self, model_dir: str, tc: dict = None, w: dict = None):
        super().__init__()
        tc = tc or text_config(model_dir)
        w = w if w is not None else load_weights(model_dir)
        self.layers = nn.ModuleList(Layer(w, tc, i) for i in range(tc["num_hidden_layers"]))
        self.norm = blocks.RMSNorm(w["norm.weight"], tc["rms_norm_eps"])
        self.proj = blocks.Linear(w["embedding_projection.weight"])

    def forward(self, x, mask, mask_local, cos_l, sin_l, cos_g, sin_g, pool, seq: int = 0, q_block: int = 0):
        h = x
        for layer in self.layers:
            if layer.local:
                h = layer(h, x, mask_local, cos_l, sin_l, seq, q_block)
            else:
                h = layer(h, x, mask, cos_g, sin_g, seq, q_block)
        h = self.norm(h)
        pooled = torch.einsum("bchs,bphs->bchp", h, pool)        # [1, 512, 1, P]：每段的均值（pool 每行是 1/n 或 0）
        e = blocks.l2norm(self.proj(pooled), dim=1)              # [1, 768, 1, P]
        return e.flatten(0, 2).transpose(0, 1)                   # [P, 768]


class ShortSeq(nn.Module):
    """S <= 滑窗 + 1：滑窗盖不到任何位置，局部层和全局层用同一个 mask"""

    def __init__(self, enc: Encoder):
        super().__init__()
        self.enc = enc

    def forward(self, x, mask, cos_l, sin_l, cos_g, sin_g, pool):
        return self.enc(x, mask, mask, cos_l, sin_l, cos_g, sin_g, pool)


class LongSeq(nn.Module):
    """S > 滑窗 + 1：滑窗层用 mask_local；注意力按 q_block 切块"""

    def __init__(self, enc: Encoder, seq: int, q_block: int):
        super().__init__()
        self.enc = enc
        self.seq, self.q_block = seq, q_block

    def forward(self, x, mask, mask_local, cos_l, sin_l, cos_g, sin_g, pool):
        return self.enc(x, mask, mask_local, cos_l, sin_l, cos_g, sin_g, pool, self.seq, self.q_block)


def buckets(opts: dict) -> list:
    """[(seq, segments), ...]"""
    seqs = [int(v) for v in opts["buckets"].split(",")] if opts.get("buckets") else BUCKETS
    seg = int(opts.get("segments", SEGMENTS))
    return [(s, min(seg, s // 2)) for s in seqs]                 # 每条至少 2 个 token（<bos> <eos>）


def functions(model_dir: str, opts: dict, enc: Encoder = None) -> list:
    tc = text_config(model_dir)
    enc = enc or Encoder(model_dir, tc)
    rd = rope_dims(tc)
    hidden = tc["hidden_size"]
    q_block = int(opts.get("q_block", Q_BLOCK))
    out = []
    for S, P in buckets(opts):
        long = S > tc["sliding_window"] + 1
        ins = [("x", (1, hidden, 1, S), "fp16"), ("mask", (1, S, 1, S), "fp16")]
        if long:
            ins.append(("mask_local", (1, S, 1, S), "fp16"))
        for key, suf in (("local", "l"), ("global", "g")):
            d = rd[key]["dim"]
            ins += [(f"cos_{suf}", (1, d, 1, S), "fp16"), (f"sin_{suf}", (1, d, 1, S), "fp16")]
        ins.append(("pool", (1, P, 1, S), "fp16"))
        mod = LongSeq(enc, S, q_block) if long else ShortSeq(enc)
        meta = {"op": "embed", "batch": 1, "seq": S, "segments": P}
        if long and q_block and q_block < S:
            meta["q_block"] = q_block
        out.append(Function(f"embed_s{S}", mod, ins, ["embedding"], meta))
    return out


def runtime_meta(model_dir: str, opts: dict) -> dict:
    tc = text_config(model_dir)
    with open(os.path.join(model_dir, "model.safetensors"), "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    key = next(k for k in header if k.removeprefix("model.") == PREFIX + "embed_tokens.weight")
    dtype = header[key]["dtype"]
    tdt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[dtype]
    return {"dims": tc["embedding_dim"], "hidden": tc["hidden_size"], "vocab": tc["vocab_size"],
            "weights_file": "model.safetensors", "embed_key": key, "embed_dtype": dtype,
            # 参照：embeddings * mx.array(hidden ** 0.5, dtype=embeddings.dtype)，系数先舍入到权重的 dtype
            "embed_scale": float(torch.tensor(tc["hidden_size"] ** 0.5, dtype=tdt).item()),
            "sliding_window": tc["sliding_window"], "pad_token_id": tc.get("pad_token_id", 0),
            "rope": rope_dims(tc), "layer_types": tc["layer_types"],
            "tokenizer": "AutoTokenizer(模型目录)；truncation=True、max_length=max_tokens（含特殊 token）",
            "max_tokens": max(s for s, _ in buckets(opts)), "pooling": "mean", "normalize": "l2",
            "output_dtype": "fp16", "packing": "一次调用首尾相接放多条：块对角 mask、每段位置从 0 起、池化矩阵每行一段",
            "buckets": [{"seq": s, "segments": p} for s, p in buckets(opts)]}



# ---------------------------------------------------------------- 核对、量速度用的输入（合成的文字）

ZH = ["今天下午三点在会议室讨论下一版的发布计划。",
      "这个模型把一段文字变成一个 768 维的向量，意思相近的文字向量也相近。",
      "如果磁盘空间不足，安装会在开始前提示，不会装到一半才失败。",
      "我想找上个月关于报销流程的那封邮件，里面有发票的照片。",
      "北京明天有小雨，最高气温十二度，出门记得带伞。",
      "把输入法的候选按语言模型的概率重新排序，常用的词排在前面。",
      "请把这份合同的第三条和第七条对照一下，看看有没有冲突。"]
EN = ["The quick brown fox jumps over the lazy dog.",
      "How do I reset my password if I no longer have access to my email?",
      "Embedding models map text to vectors so that similar meanings end up close together.",
      "Meeting notes: ship the beta on Friday, fix the installer bug first, then update the docs.",
      "The Apple Neural Engine runs fixed-shape fp16 programs with very low power draw.",
      "Quarterly revenue grew 12% year over year, driven mostly by subscriptions in Asia.",
      "A sliding-window attention layer only looks at nearby tokens, a global layer sees everything."]
MIXED = ["用 Python 的 numpy 把 bf16 转成 float32：先 view 成 uint16 再左移 16 位。",
         "macOS 27 上用 Core AI，macOS 26 先用 Core ML 的 CPU_AND_NE。",
         "错误码 E_NOSPC 表示磁盘满了 (no space left on device)，请清理后重试。",
         "def l2norm(x, eps=1e-6):\n    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)\n",
         "| 城市 | 人口（万） | 面积 |\n|---|---|---|\n| 上海 | 2487 | 6340 km² |\n| Tokyo | 1400 | 2194 km² |"]
QUERY = "task: search result | query: "
DOC = "title: none | text: "


def _bf16_round(a: np.ndarray) -> np.ndarray:
    """fp32 → 最近的 bf16（就近舍入到偶数），仍以 fp32 存"""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.view(np.float32)


def _rope_table(theta: float, dim: int, seq: int) -> tuple:
    """(cos, sin)，各 [dim, seq]，第 p 列是位置 p。fp32 算角度，非交错（两半重复）"""
    freq = 1.0 / (np.float32(theta) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))
    ang = np.arange(seq, dtype=np.float32)[:, None] * freq[None, :]
    ang = np.concatenate([ang, ang], axis=1).T
    return np.cos(ang).astype(np.float16), np.sin(ang).astype(np.float16)


def _pack(tok, S: int, P: int) -> list:
    """一次调用里首尾相接的几条文本（token id）：先一条长的占大约一半，再放短的直到放满或到 P 条"""
    pool = ZH + EN + MIXED
    rows = [tok(DOC + " ".join(pool * (S // 64 + 1)), truncation=True, max_length=max(2, S // 2))["input_ids"]]
    used, i = len(rows[0]), 0
    while len(rows) < P and i < 4 * P:
        t = tok((QUERY if i % 2 == 0 else DOC) + pool[i % len(pool)])["input_ids"]
        if used + len(t) <= S:
            rows.append(t)
            used += len(t)
        i += 1
    return rows


def sample_feeds(model_dir: str, opts: dict) -> dict:
    """{函数名: 输入}：照引擎（嵌入的适配器，rt/src/ane_embed.rs）的拼法，每个档位放满合成的文字"""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    rt = runtime_meta(model_dir, opts)
    table = SafeTensors(os.path.join(model_dir, rt["weights_file"]))
    scale = np.float32(rt["embed_scale"])
    keep = set(opts["only"].split(",")) if opts.get("only") else None
    feeds = {}
    for S, P in buckets(opts):
        name = f"embed_s{S}"
        if keep is not None and name not in keep:
            continue
        rows = _pack(tok, S, P)
        ids = np.full(S, rt["pad_token_id"], dtype=np.int64)
        seg = np.full(S, -1, dtype=np.int64)
        pos = np.zeros(S, dtype=np.int64)
        pool = np.zeros((P, S), dtype=np.float32)
        o = 0
        for p, t in enumerate(rows):
            n = len(t)
            ids[o:o + n], seg[o:o + n], pos[o:o + n] = t, p, np.arange(n)
            pool[p, o:o + n] = 1.0 / n
            o += n
        x = table.get(rt["embed_key"], ids) * scale
        if rt["embed_dtype"] == "BF16":
            x = _bf16_round(x)                                          # 照参照：bf16 的嵌入乘 bf16 的 sqrt(hidden)
        same = (seg[:, None] == seg[None, :]) & (seg[:, None] >= 0)     # [Sk, Sq]：同一段才看得见；补的位置谁也不看
        feed = {"x": x.T[None, :, None, :].astype(np.float16),
                "mask": np.where(same, 0.0, NEG).astype(np.float16)[None, :, None, :],
                "pool": pool.astype(np.float16)[None, :, None, :]}
        if S > rt["sliding_window"] + 1:
            k = np.arange(S)
            band = np.abs(k[:, None] - k[None, :]) <= rt["sliding_window"]
            feed["mask_local"] = np.where(same & band, 0.0, NEG).astype(np.float16)[None, :, None, :]
        for key, suf in (("local", "l"), ("global", "g")):
            cos, sin = _rope_table(rt["rope"][key]["theta"], rt["rope"][key]["dim"], S)
            feed[f"cos_{suf}"] = cos[:, pos][None, :, None, :]                # 每段从位置 0 数起
            feed[f"sin_{suf}"] = sin[:, pos][None, :, None, :]
        feeds[name] = feed
    return feeds


def _per_text(name, feed, got, ref) -> dict:
    """每条文本的向量（放了文字的那几段）：余弦最低多少"""
    used = int((np.asarray(feed["pool"]).reshape(-1, feed["pool"].shape[-1]) > 0).any(axis=1).sum())
    a = np.asarray(got["embedding"], dtype=np.float64).reshape(ref["embedding"].shape)[:used]
    b = np.asarray(ref["embedding"], dtype=np.float64)[:used]
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return {"texts": used, "text_cos_min": round(float(cos.min()), 6), "text_cos_mean": round(float(cos.mean()), 6)}


# verify 的下限（adapt.verify_failures 查；低于就退出码 1）。1.0.0 的包量到的（M3 Ultra、macOS 26.4.1，5 个函数）：
# 每个函数的输出余弦 0.999955 到 0.999979，每条文本的向量最低 0.999845 到 0.999974。两样都不低于 0.999。
# 量的是 lut 0（不做查表量化）的包；--lut 4、6、8 的包没量过，可能过不了这个下限。
VERIFY_LIMITS = {"cos_min": 0.999, "per_function": {"text_cos_min": 0.999}}


def verify(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    t0 = time.time()
    fns = functions(model_dir, opts)
    res = verify_against_torch(pkg_dir, fns, sample_feeds(model_dir, opts), extra=_per_text)
    res["secs"] = round(time.time() - t0, 1)
    return res


def bench(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    """每个函数单独一次调用的用时；引擎按 bench.ane_calls 的 ms 挑档位（没有就用粗估）"""
    res = time_calls(pkg_dir, sample_feeds(model_dir, opts), reps=int(opts.get("reps", 10)))
    for name, r in res["ane_calls"].items():
        r["tok_s"] = round(int(name.rsplit("_s", 1)[1]) / (r["ms"] / 1000))
    return res
