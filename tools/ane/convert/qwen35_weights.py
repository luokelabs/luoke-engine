"""Qwen3.5 打分模型（mlx-lm 存的 4 位仿射量化）的权重读取和反量化，转换和核对用。

图里的权重是反量化成 fp16 的同一个量化模型，和 GPU 那条路算的是同一份。词表查找不进图：引擎在运行时从模型目录的
4 位嵌入表按行反量化（Swift 的 ANEScorer），算法和这里的 dequant 一样。
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

PREFIX = "\n"            # 打分时前文前面加的前缀，写进清单的 runtime.prefix
NEG = -1.0e4             # 加性 mask 用的「负无穷」：fp16 能表示，softmax 后为 0


class SafeTensors:
    """只读、内存映射的 safetensors 读取（不依赖 safetensors 包；BF16 转成 float32）。"""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def keys(self):
        return self.header.keys()

    def get(self, name: str, rows: Optional[np.ndarray] = None) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        raw = self.mm[self.base + a:self.base + b]
        dt = h["dtype"]
        np_dt = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "U32": np.uint32}[dt]
        arr = raw.view(np_dt).reshape(h["shape"])
        if rows is not None:
            arr = arr[rows]
        if dt == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return np.array(arr)


def dequant(w: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int = 4, group: int = 64) -> np.ndarray:
    """MLX 的仿射量化（mode affine）反量化：w 是 uint32 打包（低位在前），每 group 个输入共用一对 scale/bias。
    值 = scale·q + bias，按 float32 算（和 MLX 量化矩阵乘里的算法一样），返回 float32 [行, 列]。"""
    per = 32 // bits
    mask = (1 << bits) - 1
    shifts = (np.arange(per, dtype=np.uint32) * bits)
    q = ((w[..., None] >> shifts) & mask).reshape(*w.shape[:-1], w.shape[-1] * per).astype(np.float32)
    s = np.repeat(scales.astype(np.float32), group, axis=-1)
    b = np.repeat(biases.astype(np.float32), group, axis=-1)
    return q * s + b


class QwenWeights:
    """模型目录里的权重（mlx-lm 存的 4 位仿射量化）。get(name) 给反量化后的 float32；名字不带 language_model.model. 前缀。"""
    PRE = "language_model.model."

    def __init__(self, model_dir: str):
        self.dir = model_dir
        self.config = json.load(open(os.path.join(model_dir, "config.json"), encoding="utf-8"))
        q = self.config.get("quantization") or {}
        self.bits, self.group = int(q.get("bits", 4)), int(q.get("group_size", 64))
        files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))
        self.where = {}
        self.files = [SafeTensors(os.path.join(model_dir, f)) for f in files]
        for st in self.files:
            for k in st.keys():
                self.where[k] = st

    def has(self, name: str) -> bool:
        return self.PRE + name in self.where

    def get(self, name: str, rows: Optional[np.ndarray] = None) -> np.ndarray:
        full = self.PRE + name
        if full.endswith(".weight") and full[:-len("weight")] + "scales" in self.where:
            base = full[:-len("weight")]
            w = self.where[full].get(full, rows)
            return dequant(w, self.where[base + "scales"].get(base + "scales", rows),
                           self.where[base + "biases"].get(base + "biases", rows), self.bits, self.group)
        return self.where[full].get(full, rows)


class Embedding:
    """词表查找：按行反量化成 fp16（只碰用到的行）。"""

    def __init__(self, weights: QwenWeights):
        self.w = weights

    def rows(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        uniq, inv = np.unique(ids, return_inverse=True)
        return self.w.get("embed_tokens.weight", uniq).astype(np.float16)[inv]


def rope_cos_sin(positions, rot_dim: int, theta: float):
    """非交错 RoPE（mlx nn.RoPE traditional=False）的 cos/sin：[rot_dim, n]，前后两半相同。"""
    pos = np.asarray(positions, dtype=np.float64)
    inv = theta ** (-np.arange(0, rot_dim, 2, dtype=np.float64) / rot_dim)
    ang = pos[None, :] * inv[:, None]
    return np.concatenate([np.cos(ang), np.cos(ang)], 0), np.concatenate([np.sin(ang), np.sin(ang)], 0)


def load_tokenizer(model_dir: str):
    """模型目录里的 tokenizer.json（transformers 的 AutoTokenizer）。"""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir)
