#!/usr/bin/env python3
"""Qwen4 的混合层放神经引擎、专家留在 GPU 时，一层来回一次要多久，进程的内存记在哪。只为量（#568），不进引擎。

    python tools/ane/qwen4_handoff_probe.py <qwen4_mixer_probe 转的包目录> [--layers 40] [--tokens 30] [--out <结果.json>]

量三样（都用包里 feeds.npz 的输入；T 取包里有的最大的那个 delta_t{T}、attn_t{T}）：

  ane    神经引擎上的那一段单独一次调用（Core ML，CPU_AND_NE）。
  gpu    GPU 上一层的专家（MLX）：路由（hidden → 专家数）、挑 8 个、gather_qmm 算 gate/up/down、共享专家。权重是随机的
         量化矩阵，形状和 Qwen4-35B-A3B 一层的专家一样（256 个专家、512 宽、4 位），只为量用时。
  step   一个 token 的来回：每层 神经引擎 → 取出 m → GPU 的专家 → 取回 e → 下一层的神经引擎。层的次序照模型的
         （每 4 层 3 层线性注意力、1 层注意力），各层用的是同一个函数（权重相同，只量用时）。
         step 的用时减去各段单独量的和，就是来回交接多出来的。

内存：读进程的 phys_footprint（proc_pid_rusage），在加载前、加载神经引擎的函数后、跑过以后各读一次。

这是 Python 这一头的量法：numpy ↔ Core ML、numpy ↔ MLX 之间各拷一次，引擎里用共享缓冲可以更少，所以交接的数是偏大的一头。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import time

import numpy as np


def footprint() -> int:
    """这个进程的 phys_footprint（字节）"""
    buf = (ctypes.c_uint64 * 64)()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) != 0:
        return -1
    return int(buf[2 + 7])          # ri_uuid 占 16 字节，之后第 8 个 uint64 是 ri_phys_footprint


def med(ts: list) -> dict:
    ts = sorted(ts)
    return {"ms": round(statistics.median(ts), 3), "p90": round(ts[min(len(ts) - 1, int(0.9 * len(ts)))], 3), "n": len(ts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--tokens", type=int, default=30)
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("--inter", type=int, default=512)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--rows", type=int, default=0, help="用 delta_t{rows}、attn_t{rows}；0 取包里最大的")
    ap.add_argument("--units", default="CPU_AND_NE")
    ap.add_argument("--out")
    a = ap.parse_args()

    mem = {"start": footprint()}
    import coremltools as ct
    import mlx.core as mx
    mem["imports"] = footprint()

    man = json.load(open(os.path.join(a.pkg, "ane.json"), encoding="utf-8"))
    data = np.load(os.path.join(a.pkg, "feeds.npz"))
    feeds: dict = {}
    for key in data.files:
        fn, name = key.split("/", 1)
        feeds.setdefault(fn, {})[name] = np.ascontiguousarray(data[key], dtype=np.float16)
    rows = a.rows or max(int(n.split("_t")[1]) for n in man["functions"])
    names = {"delta": f"delta_t{rows}", "attn": f"attn_t{rows}"}
    path = os.path.join(a.pkg, "model.mlmodelc")
    models, load = {}, {}
    for kind, name in names.items():
        t0 = time.time()
        models[kind] = ct.models.CompiledMLModel(path, compute_units=getattr(ct.ComputeUnit, a.units), function_name=name)
        load[name] = round(time.time() - t0, 2)
        mem[f"loaded_{kind}"] = footprint()
    hidden = feeds[names["delta"]]["e"].shape[1]

    # ---- GPU 上一层的专家（随机的 4 位量化权重，形状同 Qwen4-35B-A3B）
    def quantized(shape):
        w = mx.random.normal(shape) * 0.02
        q, s, b = mx.quantize(w, group_size=64, bits=4)
        mx.eval(q, s, b)
        return q, s, b

    E, I, K = a.experts, a.inter, a.top
    router = mx.random.normal((E, hidden)).astype(mx.float16) * 0.02
    gate_w, up_w, down_w = quantized((E, I, hidden)), quantized((E, I, hidden)), quantized((E, hidden, I))
    sg, su, sd = quantized((I, hidden)), quantized((I, hidden)), quantized((hidden, I))
    mx.eval(router)

    def experts(m: mx.array) -> mx.array:
        """m: [1, T, hidden] → [1, T, hidden]"""
        logits = m @ router.T
        idx = mx.argpartition(-logits, kth=K - 1, axis=-1)[..., :K]
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        x = mx.expand_dims(m, (-2, -3))                                     # [1, T, 1, 1, hidden]
        g = mx.gather_qmm(x, *gate_w, rhs_indices=idx, transpose=True, group_size=64, bits=4)
        u = mx.gather_qmm(x, *up_w, rhs_indices=idx, transpose=True, group_size=64, bits=4)
        y = mx.gather_qmm(g * mx.sigmoid(g) * u, *down_w, rhs_indices=idx, transpose=True, group_size=64, bits=4)
        y = (y.squeeze(-2) * mx.expand_dims(w, -1)).sum(axis=-2)
        sgv = mx.quantized_matmul(m, *sg, transpose=True, group_size=64, bits=4)
        suv = mx.quantized_matmul(m, *su, transpose=True, group_size=64, bits=4)
        return y + mx.quantized_matmul(sgv * mx.sigmoid(sgv) * suv, *sd, transpose=True, group_size=64, bits=4)

    def gpu_step(m_np: np.ndarray) -> np.ndarray:
        """Core ML 出来的 m [1, hidden, 1, T] → e [1, hidden, 1, T]"""
        m = mx.array(m_np[:, :, 0, :]).transpose(0, 2, 1)
        e = experts(m).transpose(0, 2, 1)[:, :, None, :].astype(mx.float16)
        mx.eval(e)
        return np.array(e)

    def ane(kind: str, feed: dict) -> dict:
        return models[kind].predict(feed)

    # ---- 预热
    f = {k: dict(feeds[n]) for k, n in names.items()}
    for kind in names:
        for _ in range(3):
            out = ane(kind, f[kind])
    for _ in range(5):
        gpu_step(np.asarray(out["m"], np.float16))
    mem["warm"] = footprint()

    # ---- 各段单独量
    res = {"rows": rows, "load_secs": load}
    for kind in names:
        ts = []
        for _ in range(40):
            t = time.perf_counter()
            ane(kind, f[kind])
            ts.append((time.perf_counter() - t) * 1000)
        res[f"ane_{kind}"] = med(ts)
    m_np = np.asarray(out["m"], np.float16)
    ts = []
    for _ in range(80):
        t = time.perf_counter()
        gpu_step(m_np)
        ts.append((time.perf_counter() - t) * 1000)
    res["gpu_experts"] = med(ts)

    # ---- 一个 token 的来回
    kinds = ["attn" if (i + 1) % 4 == 0 else "delta" for i in range(a.layers)]
    ts = []
    for _ in range(a.tokens):
        h = f["delta"]["h"]
        e, ew = f["delta"]["e"], f["delta"]["ew"]
        t = time.perf_counter()
        for kind in kinds:
            feed = f[kind]
            feed["h"], feed["e"], feed["ew"] = h, e, ew
            o = ane(kind, feed)
            h = np.ascontiguousarray(o["h_out"], dtype=np.float16)
            ew = np.ascontiguousarray(o["ew_out"], dtype=np.float16)
            e = gpu_step(np.asarray(o["m"], np.float16))
        ts.append((time.perf_counter() - t) * 1000)
    res["step"] = med(ts)
    nd, na = kinds.count("delta"), kinds.count("attn")
    parts = nd * res["ane_delta"]["ms"] + na * res["ane_attn"]["ms"] + a.layers * res["gpu_experts"]["ms"]
    res["step_parts_sum_ms"] = round(parts, 2)
    res["handoff_extra_ms_per_layer"] = round((res["step"]["ms"] - parts) / a.layers, 3)
    res["tokens_per_sec"] = round(1000 / res["step"]["ms"] * 1, 2)
    mem["end"] = footprint()
    res["phys_footprint_mb"] = {k: round(v / 1e6, 1) for k, v in mem.items()}
    res["package_bytes"] = man.get("package_bytes")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
