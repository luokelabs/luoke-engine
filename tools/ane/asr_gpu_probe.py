"""Qwen3-ASR 的声音编码器在 MLX（GPU）上，时间都花在哪：分段计时（每段之后 mx.eval 等 GPU 做完），再试把整段编成一张图（mx.compile）。
用 mlx-audio 的 qwen3_asr（和引擎同一套 MLX 核；引擎的 Swift 版照它写）。

    <有 mlx、mlx-audio 的 python> tools/ane/asr_gpu_probe.py --model <Qwen3-ASR 目录> [--secs 1,5,10] [--reps 20] [--out 结果.json]

分段：特征（numpy）、切块补齐和 mask（Python + 小的 MLX 操作）、三层卷积、conv_out + 位置、24 层变换器、收尾投影。
「整段」是 mlx-audio 原样的 get_audio_features；「编成一张图」是卷积到收尾全部放进 mx.compile（同样的形状第二次起直接用编好的）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def timed(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--secs", default="1,5,10")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    from mlx_audio.stt.utils import load
    model = load(a.model)
    enc = model.audio_tower
    rng = np.random.default_rng(0)
    res = {"mlx": mx.__version__, "rows": []}
    for secs in [float(x) for x in a.secs.split(",")]:
        wav = (rng.standard_normal(int(secs * 16000)) * 0.05).astype(np.float32)
        feats, fmask, n_tokens = model._preprocess_audio(wav)
        mx.eval(feats, fmask)
        row = {"secs": secs, "positions": n_tokens}
        row["features_ms"] = timed(lambda: mx.eval(*model._preprocess_audio(wav)[:2]), a.reps)
        row["whole_ms"] = timed(lambda: mx.eval(model.get_audio_features(feats, fmask)), a.reps)

        # 照 AudioEncoder.__call__ 拆开：先把切块、补齐、mask 这些准备好（形状只和长度有关）
        frames = int(fmask.sum())
        chunk = enc.n_window * 2
        lens = [min(chunk, frames - s) for s in range(0, frames, chunk)]
        pieces = [feats[0][:, s:s + n] for s, n in zip(range(0, frames, chunk), lens)]
        longest = max(lens)
        pieces = [mx.pad(p, [(0, 0), (0, longest - p.shape[1])]) if p.shape[1] < longest else p for p in pieces]
        x_in = mx.stack(pieces, axis=0)[:, :, :, None]
        mx.eval(x_in)

        def prep():
            # 切块补齐 + 块对角 mask（mlx-audio 在 Python 里逐块写 mx.full 的切片）
            ps = [feats[0][:, s:s + n] for s, n in zip(range(0, frames, chunk), lens)]
            ps = [mx.pad(p, [(0, 0), (0, longest - p.shape[1])]) if p.shape[1] < longest else p for p in ps]
            xx = mx.stack(ps, axis=0)
            m = enc._create_block_attention_mask(n_tokens, [0, n_tokens], mx.float32)
            mx.eval(xx, m)
        row["prep_ms"] = timed(prep, a.reps)

        def convs():
            x = nn.gelu(enc.conv2d1(x_in))
            x = nn.gelu(enc.conv2d2(x))
            return nn.gelu(enc.conv2d3(x))
        row["conv_ms"] = timed(lambda: mx.eval(convs()), a.reps)
        xc = convs()
        mx.eval(xc)
        b, f, t, c = xc.shape

        def proj():
            x = enc.conv_out(xc.transpose(0, 2, 3, 1).reshape(b, t, c * f))
            return x + enc.positional_embedding(x.shape[1])[None]
        row["conv_out_ms"] = timed(lambda: mx.eval(proj()), a.reps)
        xp = proj()
        hidden = mx.concatenate([xp[i, :min(t, n_tokens - i * t)] for i in range(b) if n_tokens - i * t > 0], axis=0)[None]
        mask = enc._create_block_attention_mask(hidden.shape[1], [0, hidden.shape[1]], hidden.dtype)[None, None]
        mx.eval(hidden, mask)

        def layers(h, m):
            for layer in enc.layers:
                h = layer(h, mask=m)
            return h
        row["layers_ms"] = timed(lambda: mx.eval(layers(hidden, mask)), a.reps)
        hl = layers(hidden, mask)
        mx.eval(hl)

        def post(h):
            h = enc.ln_post(h[0])
            return enc.proj2(nn.gelu(enc.proj1(h)))
        row["post_ms"] = timed(lambda: mx.eval(post(hl)), a.reps)

        compiled = mx.compile(lambda x, m: post(layers(x, m)))
        row["layers_post_compiled_ms"] = timed(lambda: mx.eval(compiled(hidden, mask)), a.reps)
        compiled_all = mx.compile(lambda x: convs_of(x))

        def convs_of(x):
            x = nn.gelu(enc.conv2d1(x))
            x = nn.gelu(enc.conv2d2(x))
            return nn.gelu(enc.conv2d3(x))
        row["conv_compiled_ms"] = timed(lambda: mx.eval(compiled_all(x_in)), a.reps)
        res["rows"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
