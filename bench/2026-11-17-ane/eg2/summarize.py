"""把 raw/ 里这一轮的结果并成 eg2.json：python3 summarize.py raw eg2.json

raw/ 里的文件（各脚本原样写的）：
  check-torch.json          torch（fp32，CPU）的编码器 + 文字部分，和存着的 MLX 向量比（核对改写）
  check-ane-image.json      神经引擎：图片编码器 + 文字部分（插件），和 MLX 的向量比；编码器逐行和 torch fp32 比；load_secs 是头一次加载（含编译）
  check-ane-audio.json      同上，声音
  tower-torch-vs-mlx.json   编码器逐行：torch fp32 对 MLX（GPU）
  ane-bench.json            神经引擎的用时（缓存住编译结果以后；load_secs 是缓存住以后的加载）
  mlx-bench.json            MLX（GPU，Python + mlx-vlm）的用时：编码器、整条
  swift-gpu.json            引擎 embed-worker（GPU）：文字三种长度、图片和声音整条（含解码、缩放、算特征）
  swift-ane.json            引擎 embed-worker 走神经引擎插件：文字三种长度
  build-vision.json / build-audio.json   转换：各函数的放置（算子落在哪、按估计开销的占比）、转换用时、包的大小
  uptime.log / run.log      每段开始时的负载、同时在跑的别的进程
"""
import json
import os
import sys


def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def by_name(x, key="cases"):
    return {r["name"]: r for r in (x or {}).get(key, [])}


def main():
    d, out = sys.argv[1], sys.argv[2]
    ane, mlx = by_name(load(d, "ane-bench.json")), by_name(load(d, "mlx-bench.json"))
    swg = load(d, "swift-gpu.json") or {}
    swa = load(d, "swift-ane.json") or {}
    sw = by_name(swg, "media")
    chk = {**by_name(load(d, "check-ane-image.json")), **by_name(load(d, "check-ane-audio.json"))}
    tor = by_name(load(d, "check-torch.json"))
    tvm = load(d, "tower-torch-vs-mlx.json") or {}
    cases = []
    for name, a in ane.items():
        m, c = mlx.get(name, {}), chk.get(name, {})
        cases.append({
            "name": name, "kind": a["kind"], "size": a["size"], "media_rows": a["rows"], "text_seq_bucket": a["text_seq"],
            "ane_ms": {"tower": a["tower_ms"], "text": a["text_ms"], "total": a["total_ms"]},
            "gpu_mlx_ms": {"tower": m.get("tower_ms"), "text_est": m.get("text_ms_est"), "total": m.get("total_ms")},
            "gpu_engine_ms_incl_decode": sw.get(name, {}).get("ms"),
            "ane_over_gpu_total": round(a["total_ms"] / m["total_ms"], 2) if m.get("total_ms") else None,
            "cos_vs_mlx": {"ane": c.get("cos_vs_mlx"), "torch_fp32": tor.get(name, {}).get("cos_vs_mlx")},
            "tower_rows_cos": {"ane_vs_fp32_min": c.get("tower_cos_min"), "ane_vs_fp32_mean": c.get("tower_cos_mean"),
                               "mlx_vs_fp32_min": tvm.get(name, {}).get("min"), "mlx_vs_fp32_mean": tvm.get(name, {}).get("mean")},
        })
    placement, sizes = {}, {}
    for f in ("build-vision.json", "build-audio.json"):
        b = load(d, f) or {}
        sizes[f[6:-5]] = b.get("compiled_bytes")
        for k, v in b.get("functions", {}).items():
            pl = v.get("placement", {})
            placement[k] = {"ane_cost_share": pl.get("cost_share", {}).get("ane"), "ops": pl.get("ops"), "not_on_ane": pl.get("not_on_ane"),
                            "convert_secs": v.get("convert_secs")}
    # 声音那次的 embed_s128 已经是缓存住的（图片那次先编过），以图片那次的为准
    first = {**(load(d, "check-ane-audio.json") or {}).get("load_secs", {}), **(load(d, "check-ane-image.json") or {}).get("load_secs", {})}
    res = {
        "machine": "M3 Ultra 256 GB, macOS 26 (Core ML, CPU_AND_NE; product policy is macOS 27+)",
        "inputs": "the synthetic multimodal reference cases (mm-ref.py): 10 images at budgets 70/280/560, 5 audio clips; preprocessing stored, so ANE and MLX timings exclude decode/resize/features",
        "cases": cases,
        "text_part_engine": {"gpu": swg.get("text"), "ane": swa.get("text"), "ane_plugin_loaded_secs": swa.get("ane_loaded_secs"),
                             "gpu_ready_secs": swg.get("ready_secs")},
        "placement": placement, "compiled_bytes": sizes,
        "load_secs": {"first_load_incl_compile": first, "cached": (load(d, "ane-bench.json") or {}).get("load_secs"),
                      "first_load_note": "measured 11:13-11:30 while a release build and other jobs ran (load 6-8)"},
        "uptime": open(os.path.join(d, "uptime.log")).read().splitlines() if os.path.exists(os.path.join(d, "uptime.log")) else [],
    }
    json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
    for c in cases:
        print(c["name"], c["size"], c["ane_ms"]["total"], c["gpu_mlx_ms"]["total"], c["ane_over_gpu_total"], c["cos_vs_mlx"]["ane"])


if __name__ == "__main__":
    main()
