#!/usr/bin/env python3
"""从 MLX-VLM 导出 Qwen4 的对照数据，给 Qwen4ReferenceTests 读。

    python -I tools/export_qwen4_reference.py --model <模型目录> --tokens <export_qwen4_tokens.py 的输出> --out <输出目录> [--float32]

只装模型的图和权重，不执行模型目录里的程序；提示词的 token 从 --tokens 的文件里取。

输出：
    meta.json          每条提示词的名字、token、各层输出取哪些位置（all 或 last）、贪心接着生成的 token，以及 mlx、mlx-vlm 的版本
    ref.safetensors    float32：
        p{i}.layer{j}  第 j 层输出（并排的几路，[位置数, 路数 × hidden]）
        p{i}.logits    最后一个位置的 logits（整个词表）

位置：提示词不超过 --full-positions 个 token 的，各层输出取全部位置；更长的只取最后一个位置。
最后一条是把最长的那条提示词接两遍：超过注意力每次能看的 token 数，走「只看挑中的块」那条路。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

NAMES = ["system-user", "thinking-off", "tool-round", "long"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-positions", type=int, default=512)
    ap.add_argument("--greedy", type=int, default=24)
    ap.add_argument("--float32", action="store_true", help="浮点的权重都改成 float32 再算（对照时两边都这样，差里就没有半精度的舍入）")
    a = ap.parse_args()

    import mlx.core as mx
    import mlx_vlm
    from mlx_vlm.models.qwen4_exp import language
    from mlx_vlm.utils import load_model

    chats = {c["name"]: c for c in json.load(open(a.tokens, encoding="utf-8"))["chats"]}
    prompts = [{"name": n, "tokens": chats[n]["tokens"]} for n in NAMES]
    prompts.append({"name": "long-twice", "tokens": chats["long"]["tokens"] * 2})

    model = load_model(Path(a.model))
    if a.float32:
        from mlx.utils import tree_map
        model.update(tree_map(lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()))
    lm = model.language_model
    seen: list = []
    plain = language.Qwen4ExpDecoderLayer.__call__

    def tapped(self, *args, **kwargs):
        out = plain(self, *args, **kwargs)
        seen.append(out)
        return out

    arrays = {}
    for i, p in enumerate(prompts):
        ids = mx.array([p["tokens"]])
        language.Qwen4ExpDecoderLayer.__call__ = tapped
        seen.clear()
        logits = lm(ids).logits
        language.Qwen4ExpDecoderLayer.__call__ = plain
        p["positions"] = "all" if len(p["tokens"]) <= a.full_positions else "last"
        for j, h in enumerate(seen):
            arrays[f"p{i}.layer{j}"] = (h[0] if p["positions"] == "all" else h[0, -1:]).astype(mx.float32)
        arrays[f"p{i}.logits"] = logits[0, -1].astype(mx.float32)
        mx.eval(*[v for k, v in arrays.items() if k.startswith(f"p{i}.")])
        layers = len(seen)
        seen.clear()

        cache = lm.make_cache()
        out = lm(ids, cache=cache).logits
        greedy = []
        for _ in range(a.greedy):
            token = int(mx.argmax(out[0, -1]).item())
            greedy.append(token)
            out = lm(mx.array([[token]]), cache=cache).logits
        p["greedy"] = greedy
        print(p["name"], len(p["tokens"]), "tokens ->", greedy[:8], flush=True)
        mx.clear_cache()

    os.makedirs(a.out, exist_ok=True)
    mx.save_safetensors(os.path.join(a.out, "ref.safetensors"), arrays)
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"layers": layers, "prompts": prompts, "mlx": mx.__version__, "mlx_vlm": mlx_vlm.__version__,
                   "model": os.path.basename(os.path.abspath(a.model)), "float32": a.float32}, f, ensure_ascii=False)
    print("done", a.out)


if __name__ == "__main__":
    main()
