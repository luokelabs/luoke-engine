#!/usr/bin/env python3
"""对照：用 mlx-vlm 把探针记下来的提示词 token 算一遍，答案位置的整行分数写成 float32。

    python -I reference.py --model <模型目录> --dump <探针的目录> --prefix rt-q --out <输出目录> [--float32]

每道题算两种读法：
    whole  整段提示词一次前向，取最后一个位置
    split  前面的 token 一次读进缓存，最后一个 token 单独一步（引擎两个实现都是这么读的）
输出 <out>/ref-<bf16|f32>-<whole|split>-qNNN.f32。带 --float32 时浮点权重先转成 float32（量化的权重照旧，
它们的 scale、bias 转），这样比的就不是半精度的舍入。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--prefix", default="rt-q")
    ap.add_argument("--out", required=True)
    ap.add_argument("--float32", action="store_true")
    a = ap.parse_args()

    import numpy as np
    import mlx.core as mx
    import mlx_vlm
    from mlx_vlm.utils import load_model

    model = load_model(Path(a.model))
    if a.float32:
        from mlx.utils import tree_map
        model.update(tree_map(lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x, model.parameters()))
    lm = model.language_model
    kind = "f32" if a.float32 else "bf16"
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.dump, a.prefix + "*.json")))
    for path in files:
        n = os.path.basename(path)[len(a.prefix):-len(".json")]
        tokens = json.load(open(path, encoding="utf-8"))["prompt"]
        whole = lm(mx.array([tokens])).logits[0, -1]
        cache = lm.make_cache()
        mx.eval(lm(mx.array([tokens[:-1]]), cache=cache).logits)
        split = lm(mx.array([tokens[-1:]]), cache=cache).logits[0, -1]
        for name, row in (("whole", whole), ("split", split)):
            np.array(row.astype(mx.float32), dtype=np.float32).tofile(os.path.join(a.out, f"ref-{kind}-{name}-q{n}.f32"))
        print(kind, n, len(tokens), "tokens, dtype", whole.dtype, flush=True)
        del cache
        mx.clear_cache()
    with open(os.path.join(a.out, f"ref-{kind}.json"), "w", encoding="utf-8") as f:
        json.dump({"mlx": mx.__version__, "mlx_vlm": mlx_vlm.__version__, "float32": a.float32, "questions": len(files),
                   "model": os.path.basename(os.path.abspath(a.model))}, f)
    print("done", kind, len(files))


if __name__ == "__main__":
    main()
