# 原样拷自 luoke-core thin-engine-ane-16gb 分支的 tools/ane/adapters/embeddinggemma2.py（插件 ane-embeddinggemma2-1.0.0 就是用它转的）。
# 这里只用它的 torch 模块（Encoder）当 fp32 的参照：embeddinggemma2_media.py check --torch-text。
"""EmbeddingGemma 2 文字部分（digup.embed）的 ANE 版：按 tools/ane/blocks.py 的规矩重写 24 层双向编码器。

照线上那份（mlx-vlm 的 embedding_gemma2，luoke_core/worker/vendor/embedding_gemma2/language.py，和引擎包 0.7.11 自带的逐字相同）
和模型目录 config.json 的 text_config 逐项对过：
- 输入：词表行 × sqrt(hidden)（参照按权重 dtype 乘，bf16 下 22.625）——词表查找在运行时（luoke_core/worker/ane_embed.py），不进图；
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
M3 Ultra 测量机上实测 batch > 1 在 ANE 上每 token 反而更慢：(1, 256) 9.5 ms（2.7 万 token/s），(8, 256) 121 ms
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

import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # tools/ane
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import blocks  # noqa: E402
from adapt import Function, log, wait_release  # noqa: E402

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


class TorchPackage:
    """和 ane_runtime.AnePackage 同样的接口，跑 torch 模块（fp32，CPU）：核对时当「改写后、转换前」的那一份，
    分清误差来自改写还是来自 fp16 / ANE。"""

    def __init__(self, model_dir: str, opts: dict, enc: Encoder = None):
        fns = functions(model_dir, opts, enc)
        self.mods = {f.name: f.module.eval() for f in fns}
        self.functions = {f.name: {"inputs": [{"name": n, "shape": list(s), "dtype": d} for n, s, d in f.inputs],
                                   "outputs": f.outputs, **f.meta} for f in fns}
        self.manifest = {"runtime": runtime_meta(model_dir, opts), "functions": self.functions}

    def warm(self, names=None) -> dict:
        return {}

    def run(self, name: str, feed: dict) -> dict:
        args = [torch.from_numpy(np.ascontiguousarray(feed[i["name"]], dtype=np.float32)) for i in self.functions[name]["inputs"]]
        with torch.no_grad():
            return {"embedding": self.mods[name](*args).numpy()}


# ---------------------------------------------------------------- 核对用的文本

SHORT = ["", "a", "hi", "OK", "?", "你好", "螺壳", "👍", "2026-11-02", "search", "嵌入", "ANE",
         "task: search result | query: 你好", "title: none | text: hello"]
ZH = ["今天下午三点在会议室讨论下一版的发布计划。",
      "这个模型把一段文字变成一个 768 维的向量，意思相近的文字向量也相近。",
      "如果磁盘空间不足，安装会在开始前提示，不会装到一半才失败。",
      "我想找上个月关于报销流程的那封邮件，里面有发票的照片。",
      "北京明天有小雨，最高气温十二度，出门记得带伞。",
      "把输入法的候选按语言模型的概率重新排序，常用的词排在前面。",
      "螺壳是一个在本机运行的助手，所有推理都在你自己的电脑上完成。",
      "请把这份合同的第三条和第七条对照一下，看看有没有冲突。"]
EN = ["The quick brown fox jumps over the lazy dog.",
      "How do I reset my password if I no longer have access to my email?",
      "Embedding models map text to vectors so that similar meanings end up close together.",
      "Meeting notes: ship the beta on Friday, fix the installer bug first, then update the docs.",
      "The Apple Neural Engine runs fixed-shape fp16 programs with very low power draw.",
      "Quarterly revenue grew 12% year over year, driven mostly by subscriptions in Asia.",
      "Please find attached the invoice for October; payment is due within 30 days.",
      "A sliding-window attention layer only looks at nearby tokens, a global layer sees everything."]
MIXED = ["用 Python 的 numpy 把 bf16 转成 float32：先 view 成 uint16 再左移 16 位。",
         "macOS 27 上用 Core AI，macOS 26 先用 Core ML 的 CPU_AND_NE。",
         "digup 的 query 前缀是 task: search result | query:，文档前缀是 title: none | text:。",
         "测量机是 M3 Ultra 256 GB，跑大模型评测的时候 GPU 很忙。",
         "错误码 E_NOSPC 表示磁盘满了 (no space left on device)，请清理后重试。",
         "会议改到 Tuesday 10:30 JST，地点 Zoom，议程见 Notion 页面。"]
CODE = ["def l2norm(x, eps=1e-6):\n    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)\n",
        "SELECT id, title FROM docs WHERE updated_at > now() - interval '7 days' ORDER BY updated_at DESC LIMIT 20;",
        "for (let i = 0; i < items.length; i++) { if (items[i].done) continue; render(items[i]); }",
        "```bash\npython tools/ane/adapt.py --adapter embeddinggemma2 --model models/eg2 --out pkgs/eg2\n```",
        "| 城市 | 人口（万） | 面积 |\n|---|---|---|\n| 上海 | 2487 | 6340 km² |\n| Tokyo | 1400 | 2194 km² |"]
QUERY = "task: search result | query: "
DOC = "title: none | text: "
CORPUS_FILES = ["docs/V1.md", "docs/DESIGN.md", "README.md", "README.en.md", "CONTRIBUTING.md", "CONTEXT.md",
                "luoke_core/worker/embed_worker.py", "tools/ane/blocks.py", "tools/ane/adapt.py", "luoke_core/worker/ane_runtime.py"]


def _read(rel: str) -> str:
    try:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def verify_texts() -> list:
    """≥ 60 条：极短、中文、英文、中英混排、代码和 markdown，长度从 2 个 token 到截断的 2048 个，带和不带 digup 的前缀。
    长文本取仓库里的文档和代码（固定的切片）；这些文件会改，所以 verify 记下整套文本的 sha256，前后两次可以对上是不是同一套。"""
    texts = list(SHORT)
    for i, t in enumerate(ZH + EN + MIXED):
        texts.append(t)
        texts.append((QUERY if i % 2 == 0 else DOC) + t)
    texts += CODE + [DOC + c for c in CODE[:3]]
    sizes = [200, 450, 900, 1600, 2600, 4200, 7000, 12000]
    k = 0
    for rel in CORPUS_FILES:
        src = _read(rel)
        if not src:
            continue
        for j, n in enumerate(sizes):
            if len(src) < n // 2:
                break
            start = (k * 997) % max(1, len(src) - n) if len(src) > n else 0
            chunk = src[start:start + n]
            pre = ("", DOC, "title: " + os.path.basename(rel) + " | text: ", QUERY)[(k + j) % 4]
            texts.append(pre + chunk)
            k += 1
    return texts


RETRIEVAL_QUERIES = ["嵌入模型在主控里怎么加载", "how are engine releases built and signed", "输入法候选怎么打分",
                     "请求内容会不会写到磁盘上", "which models are assigned to each memory tier", "digup 搜索怎么调用主控",
                     "ANE 只在哪个系统版本以上用", "how does the installer handle updates"]


def retrieval_docs(n: int = 40) -> list:
    paras = []
    for rel in CORPUS_FILES:
        if not rel.endswith(".md"):
            continue
        for p in _read(rel).split("\n\n"):
            p = p.strip()
            if 80 <= len(p) <= 1500:
                paras.append(p)
    if len(paras) <= n:
        return [DOC + p for p in paras]
    step = len(paras) / n
    return [DOC + paras[int(i * step)] for i in range(n)]


# ---------------------------------------------------------------- 核对

def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def _stats(c: np.ndarray, thr: float = 0.999) -> dict:
    return {"min": round(float(c.min()), 6), "mean": round(float(c.mean()), 6), "below_0.999": int((c < thr).sum()),
            "n": int(len(c))}


def _reference(model_dir: str, opts: dict):
    from reference import Reference, engine_app_of
    return Reference("embed", model_dir, engine_app_of(opts))


def _ref_embed(ref, texts: list, max_tokens: int = 2048) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 64):
        r = ref.ask({"op": "embed", "texts": texts[i:i + 64], "max_tokens": max_tokens})
        if "vectors" not in r:
            raise RuntimeError(f"参照出错：{r}")
        out.extend(r["vectors"])
    return np.asarray(out, dtype=np.float32)


def _retrieval(q_ref, d_ref, q_x, d_x, k: int = 5) -> dict:
    s_ref, s_x = q_ref @ d_ref.T, q_x @ d_x.T
    top1, overlap, same_order, tau = 0, [], 0, []
    for i in range(len(s_ref)):
        a, b = np.argsort(-s_ref[i]), np.argsort(-s_x[i])
        top1 += int(a[0] == b[0])
        overlap.append(len(set(a[:k]) & set(b[:k])) / k)
        same_order += int((a[:10] == b[:10]).all())
        ra, rb = np.argsort(a), np.argsort(b)                     # 每个文档的名次
        n = len(ra)
        conc = sum(np.sign(ra[x] - ra[y]) == np.sign(rb[x] - rb[y]) for x in range(n) for y in range(x + 1, n))
        tau.append(2 * conc / (n * (n - 1) / 2) - 1)
    return {"queries": len(s_ref), "docs": s_ref.shape[1], "top1_same": top1, f"top{k}_overlap_mean": round(float(np.mean(overlap)), 4),
            "top10_order_identical": same_order, "kendall_tau_min": round(float(min(tau)), 4),
            "max_abs_score_diff": round(float(np.abs(s_ref - s_x).max()), 5)}


def verify(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    from luoke_core.worker.ane_embed import AneEmbedder
    from luoke_core.worker.ane_runtime import ane_policy
    ok, why = ane_policy(pkg_dir, "on", allow_below_min=True)
    if not ok:
        raise RuntimeError(f"ANE 用不了：{why}")
    emb = AneEmbedder(pkg_dir, model_dir)
    t0 = time.time()
    first_load = emb.warm()
    log(f"verify：首次加载 {first_load}（{time.time() - t0:.0f} s）")
    texts = verify_texts()
    mt = min(2048, emb.max_seq)                                   # 只转了部分档位（--only）时按最大档位截断，参照同样截断
    ids = emb.tokenize(texts, mt)
    lens = np.array([len(t) for t in ids])
    t0 = time.time()
    v_ane = emb.embed_ids(ids).astype(np.float32)
    ane_secs = time.time() - t0
    ref = _reference(model_dir, opts)
    try:
        v_ref = _ref_embed(ref, texts, mt)
        docs = retrieval_docs()
        queries = [QUERY + q for q in RETRIEVAL_QUERIES]
        r_q, r_d = _ref_embed(ref, queries), _ref_embed(ref, docs)
    finally:
        ref.close()
    c = _cos(v_ane, v_ref)
    seqs = sorted({s for _, s, _ in emb.buckets})
    by_seq = {}
    for s_lo, s in zip([0] + seqs, seqs):
        m = (lens > s_lo) & (lens <= s)
        if m.any():
            by_seq[f"<={s}"] = _stats(c[m])
    worst = np.argsort(c)[:5]
    out = {"texts": len(texts), "texts_sha256": hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest()[:16], "max_tokens": mt,
           "tokens": {"min": int(lens.min()), "max": int(lens.max()), "mean": round(float(lens.mean()), 1),
                      "truncated": int((lens >= mt).sum())},
           "cosine_vs_reference": _stats(c), "by_seq": by_seq,
           "worst": [{"i": int(i), "tokens": int(lens[i]), "cos": round(float(c[i]), 6)} for i in worst],
           "first_load_secs": first_load, "ane_embed_secs": round(ane_secs, 2), "calls": dict(emb.calls)}
    a_q, a_d = emb.embed_array(queries).astype(np.float32), emb.embed_array(docs).astype(np.float32)
    out["retrieval"] = _retrieval(r_q, r_d, a_q, a_d)
    # 拼接对不对：同样的文本一条一次 vs 拼在一起，向量应当一样（只差不同档位的 fp16 舍入）
    few = [i for i in np.argsort(lens) if lens[i] <= 200][::2][:40]
    alone = np.stack([emb.embed_ids([ids[i]])[0] for i in few]).astype(np.float32)
    out["packing_vs_alone"] = _stats(_cos(alone, v_ane[few]))
    if opts.get("fp32", "1") != "0":
        # 改写后、转换前的 torch fp32：分清误差来自哪里（参照自己是 bf16，ANE 是 fp16）
        torch.set_num_threads(8)
        t0 = time.time()
        tp = AneEmbedder(pkg_dir, model_dir, tokenizer=emb.tok, package=TorchPackage(model_dir, opts))
        v_32 = tp.embed_ids(ids).astype(np.float32)
        f_q, f_d = tp.embed_array(queries).astype(np.float32), tp.embed_array(docs).astype(np.float32)
        out["torch_fp32"] = {"vs_reference": _stats(_cos(v_32, v_ref)), "ane_vs_fp32": _stats(_cos(v_ane, v_32)),
                             # 检索的对照：参照（bf16）和 fp32 之间本来就有多少名次差，ANE 对 fp32 又有多少
                             "retrieval_fp32_vs_reference": _retrieval(r_q, r_d, f_q, f_d),
                             "retrieval_ane_vs_fp32": _retrieval(f_q, f_d, a_q, a_d),
                             "secs": round(time.time() - t0, 1)}
    return out


# ---------------------------------------------------------------- 速度

def texts_of_tokens(tok, n_tokens: int, count: int, seed: int = 0) -> list:
    """count 条、每条（含前缀和特殊 token）约 n_tokens 个 token 的文档文本，取自仓库文档的不同位置"""
    src = "\n\n".join(_read(r) for r in ("docs/V1.md", "README.en.md", "docs/DESIGN.md"))
    out = []
    for j in range(count):
        start = ((seed + j) * 7919) % max(1, len(src) - 40000)
        lo, hi = 1, 40000
        while lo < hi:                                           # 二分字符数
            mid = (lo + hi + 1) // 2
            if len(tok(DOC + src[start:start + mid])["input_ids"]) <= n_tokens:
                lo = mid
            else:
                hi = mid - 1
        out.append(DOC + src[start:start + lo])
    return out


def _timed(fn, reps: int) -> dict:
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {"ms": round(statistics.median(ts), 2), "p90": round(ts[min(len(ts) - 1, int(len(ts) * 0.9))], 2)}


def bench(pkg_dir: str, model_dir: str, opts: dict) -> dict:
    from luoke_core.worker.ane_embed import AneEmbedder
    import resource
    waited = wait_release()
    reps = int(opts.get("reps", "10"))
    t0 = time.time()
    emb = AneEmbedder(pkg_dir, model_dir)
    init_secs = time.time() - t0
    t0 = time.time()
    loads = emb.warm()
    out = {**({"note": opts["note"]} if opts.get("note") else {}),       # --opt note=…：量的时候机器上还有什么在跑
           "waited_for_release_secs": round(waited), "ane": {"init_secs": round(init_secs, 2), "load_secs_cached": loads,
                                                            "load_all_secs": round(time.time() - t0, 2)}}
    calls = {}
    for name, s, _ in emb.buckets:                               # 每个函数一次调用（只算图，不含分词和准备输入）
        rows = [list(range(1000, 1000 + s))]                     # 一条占满（拼多条的开销一样，mask 不省算力）
        feed = emb.inputs(name, rows)
        emb.pkg.run(name, feed)
        r = _timed(lambda: emb.pkg.run(name, feed), reps)
        r["tok_s"] = round(s / (r["ms"] / 1000))
        calls[name] = r
        log(f"bench {name}：{r}")
    out["ane_calls"] = calls
    emb.cost = {n: r["ms"] for n, r in calls.items()}             # 下面端到端的挑档位按实测开销（运行时读清单里的这一份）
    out["ane"]["max_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    cases = {}
    for n_tok, batch in ((24, 64), (64, 64), (256, 32), (1024, 16)):      # ~24：检索问句那么短
        cases[n_tok] = {"single": texts_of_tokens(emb.tok, n_tok, 1, seed=n_tok)[0],
                        "batch": texts_of_tokens(emb.tok, n_tok, batch, seed=n_tok + 1)}
    e2e = {}
    for n_tok, c in cases.items():
        one = _timed(lambda: emb.embed([c["single"]]), reps)
        many = _timed(lambda: emb.embed(c["batch"]), max(3, reps // 2))
        e2e[f"~{n_tok}tok"] = {"single_ms": one["ms"], f"batch{len(c['batch'])}_ms": many["ms"],
                               "texts_s": round(len(c["batch"]) / (many["ms"] / 1000), 1)}
    out["ane_e2e"] = e2e
    t0 = time.time()
    ref = _reference(model_dir, opts)
    ref_start = time.time() - t0
    try:
        r_e2e = {}
        for n_tok, c in cases.items():
            for _ in range(2):
                ref.ask({"op": "embed", "texts": c["batch"][:4]})
            one = _timed(lambda: ref.ask({"op": "embed", "texts": [c["single"]]}), reps)
            many = _timed(lambda: ref.ask({"op": "embed", "texts": c["batch"]}), max(3, reps // 2))
            r_e2e[f"~{n_tok}tok"] = {"single_ms": one["ms"], f"batch{len(c['batch'])}_ms": many["ms"],
                                     "texts_s": round(len(c["batch"]) / (many["ms"] / 1000), 1)}
        out["reference_gpu"] = {"start_secs": round(ref_start, 2), "ready": ref.ready, "e2e": r_e2e}
    finally:
        ref.close()
    return out
