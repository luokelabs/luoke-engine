"""EmbeddingGemma 2 的图片、声音在 MLX（GPU）上各段的用时：编码器、整条（编码器 + 文字部分），并存下编码器出来的表示
（和神经引擎那份逐行比余弦）。用 oMLX 自带的 Python 和 mlx-vlm（≥ 0.7.8 自带 embedding_gemma2 的视觉、声音部分）：

    PYTHONPATH=<oMLX.app>/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages \\
      <oMLX.app>/Contents/Resources/Python/cpython-3.11/bin/python3 tools/ane/embeddinggemma2_mlx_bench.py \\
      --model <embeddinggemma-2 目录> --cases <mm 目录> --out <结果 json> [--features <npz>] [--warm 2] [--reps 7]

输入用 mm 目录里每个例子存好的预处理结果（pixel_values、image_position_ids、input_features……），不含解码和缩放。
"""
import argparse
import json
import os
import statistics
import time

import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import marks  # noqa: E402

AUDIO_FRAMES = [128, 512, 1120]      # 神经引擎那边声音的几档（embeddinggemma2_media.py），功耗按同样的分组记


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--features", default="")
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    from mlx_vlm import load
    from safetensors.numpy import load_file
    t0 = time.time()
    model, _ = load(a.model)
    mx.eval(model.parameters())
    load_secs = round(time.time() - t0, 1)
    meta = json.load(open(os.path.join(a.cases, "cases.json")))
    rows, feats, steps = [], {}, {}
    allowed = {int(x) for x in os.environ.get("LK_EG2_IMAGE_BUDGETS", "").split(",") if x.strip()} or None
    for c in meta["cases"]:
        p = os.path.join(a.cases, c["name"] + ".safetensors")
        if not os.path.exists(p):
            continue
        if c["kind"] == "image" and allowed is not None and int(c.get("budget", 280)) not in allowed:
            continue          # 神经引擎那边没转这一档：两边比同一批例子
        d = load_file(p)
        ids = mx.array(d["input_ids"])
        am = mx.array(d["attention_mask"])
        if c["kind"] == "image":
            kw = {"pixel_values": mx.array(d["pixel_values"]), "image_position_ids": mx.array(d["image_position_ids"])}

            def tower():
                return model.get_image_features(kw["pixel_values"], kw["image_position_ids"])
        else:
            kw = {"input_features": mx.array(d["input_features"]), "input_features_mask": mx.array(d["input_features_mask"])}

            def tower():
                return model.get_audio_features(kw["input_features"], kw["input_features_mask"])

        def full():
            return model(input_ids=ids, attention_mask=am, **kw).text_embeds

        f = tower()
        f = f[0] if isinstance(f, (tuple, list)) else f
        mx.eval(f)
        arr = np.array(f.astype(mx.float32))
        arr = arr.reshape(-1, arr.shape[-1])
        token = 258880 if c["kind"] == "image" else 258881
        arr = arr[:int((d["input_ids"] == token).sum())]           # 占位有几个，真的表示就有几行（后面是补的）
        feats[c["name"]] = arr
        v = full()
        mx.eval(v)
        vec = np.array(v.astype(mx.float32))[0]
        cos = float((vec * d["vector"]).sum() / (np.linalg.norm(vec) * np.linalg.norm(d["vector"])))
        for _ in range(a.warm):
            mx.eval(tower())
            mx.eval(full())
        tw, tf = [], []
        for _ in range(a.reps):
            s = time.perf_counter()
            r = tower()
            mx.eval(r[0] if isinstance(r, (tuple, list)) else r)
            tw.append((time.perf_counter() - s) * 1000)
            s = time.perf_counter()
            mx.eval(full())
            tf.append((time.perf_counter() - s) * 1000)
        row = {"name": c["name"], "kind": c["kind"], "rows": int(arr.shape[0]), "seq": int(d["input_ids"].shape[1]),
               "tower_ms": round(statistics.median(tw), 2), "total_ms": round(statistics.median(tf), 2),
               "text_ms_est": round(statistics.median(tf) - statistics.median(tw), 2), "cos_vs_stored": round(cos, 6)}
        if c["kind"] == "image":
            row["size"] = int(c.get("budget", 280))
        else:
            frames = int(d["input_features"].shape[1])
            row["size"] = next((f for f in AUDIO_FRAMES if f >= frames), AUDIO_FRAMES[-1])
        # 留到最后的功耗循环用：把这一例的输入绑进去（循环里定义的 full 引用的是循环变量，到最后都会指向最后一例）
        steps.setdefault(f"{c['kind']}-{row['size']}", []).append(
            lambda ids=ids, am=am, kw=kw: model(input_ids=ids, attention_mask=am, **kw).text_embeds)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if marks.power_secs() > 0:
        for g, fns in steps.items():
            k = [0]

            def step():
                mx.eval(fns[k[0] % len(fns)]())
                k[0] += 1
            marks.loop_for(g, marks.power_secs(), step)
    json.dump({"cases": rows, "load_secs": load_secs, "reps": a.reps, "mlx": mx.__version__}, open(a.out, "w"), ensure_ascii=False, indent=1)
    if a.features:
        np.savez(a.features, **feats)


if __name__ == "__main__":
    main()
