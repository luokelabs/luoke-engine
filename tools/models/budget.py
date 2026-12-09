#!/usr/bin/env python3
"""纸面筛：不跑模型，从权重文件算它在每一档机器上放不放得下、大约多快（docs/models/01-budget.md）。

    python3 tools/models/budget.py <模型目录> [<模型目录> ...] [--reply-tokens 170] [--seconds 10]
        [--active-gb G]    专家混合、层循环这类每个 token 只走一部分权重的：每个 token 真读的 GB（不给就按全部权重算，是下限的速度）
        [--json]

读每个 *.safetensors 的头（不读权重本身），按名字把张量分成几部分：
  不加载的     视觉、声音的部件（名字里有 vision / visual / audio 的），自带的多 token 预测头（mtp.safetensors）
  只查一行的   输入的词表（embed_tokens）
  每个 token 读的   其余全部（各层和输出层）
然后照 01-budget.md 的式子：上限 = GPU 带宽 ÷ 每个 token 读的字节；估出来的速度 = 上限 × 用到上限的几成。
带宽、内存两张表里标了「推算」的是没在真机上量过的；出来的结果只用来排先后，不拿来下结论。只用标准库。
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

GB = 1e9
# 机器的内存（GB）-> 留给底座模型的（GB），是不是没在真机上量过。没有真机、也没有配方的档照前一档算（docs/models/01-budget.md）：
# 24 GB 照 16 GB，64 GB 照 32 GB。8 GB 前面没有档，数是推算的。
MEMORY = [(8, 3.0, True), (16, 6.5, False), (24, 6.5, True), (32, 16.0, False), (64, 16.0, True), (128, 100.0, True)]
# 芯片 -> GPU 带宽（GB/秒），是不是推算，拿它估速度时用到上限的几成
CHIPS = [("M1", 60, True, 0.9), ("M2", 96, False, 0.9), ("M3/M4", 100, True, 0.9), ("M3 Pro", 135, True, 0.8),
         ("M1 Pro/M2 Pro", 180, True, 0.7), ("M4 Pro", 245, True, 0.6), ("M1 Max", 348, False, 0.6), ("M3 Ultra", 719, False, 0.78)]
OVERHEAD = 1.07      # 进程占的内存 ÷ 加载的权重（Qwen3.5-9B 4bit 分拣时实测 1.03–1.07）
SKIPPED = ("vision", "visual", "audio")


def tensors(path: str) -> dict:
    """一个 safetensors 文件里每个张量的字节数（只读头）。"""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 200 << 20:
            raise ValueError(f"{path}: 头有 {n} 字节，不像 safetensors")
        head = json.loads(f.read(n))
    return {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in head.items() if k != "__metadata__"}


def measure(root: str) -> dict:
    parts = {"skipped": 0, "lookup": 0, "read": 0}
    files = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
    if not files:
        raise ValueError(f"{root}: 没有 .safetensors 文件")
    for name in files:
        for key, size in tensors(os.path.join(root, name)).items():
            low = key.lower()
            if name.startswith("mtp") or any(s in low for s in SKIPPED):
                parts["skipped"] += size
            elif "embed_tokens" in low:
                parts["lookup"] += size
            else:
                parts["read"] += size
    quant = {}
    try:
        with open(os.path.join(root, "config.json"), encoding="utf-8") as f:
            q = json.load(f).get("quantization") or {}
        quant = {"bits": q.get("bits"), "group_size": q.get("group_size"), "per_layer": sum(1 for v in q.values() if isinstance(v, dict))}
    except (OSError, ValueError):
        pass
    return {"name": os.path.basename(os.path.normpath(root)), "file_gb": sum(parts.values()) / GB, "skipped_gb": parts["skipped"] / GB,
            "lookup_gb": parts["lookup"] / GB, "read_gb": parts["read"] / GB, "loaded_gb": (parts["lookup"] + parts["read"]) / GB, "quantization": quant}


def budget(m: dict, reply_tokens: int, seconds: float, active_gb: float | None) -> dict:
    read = active_gb if active_gb else m["read_gb"]
    need = m["loaded_gb"] * OVERHEAD
    fits = [{"memory_gb": mem, "for_model_gb": room, "fits": need <= room, "estimated": est} for mem, room, est in MEMORY]
    speed = []
    for chip, band, est, used in CHIPS:
        ceiling = band / read
        tps = ceiling * used
        speed.append({"chip": chip, "bandwidth": band, "estimated": est, "ceiling_tps": round(ceiling, 1), "tps": round(tps, 1),
                      "reply_seconds": round(reply_tokens / tps, 1), "fast_enough": reply_tokens / tps <= seconds})
    return dict(m, needs_gb=need, read_per_token_gb=read, read_is_upper_bound_only=bool(active_gb), fits=fits, speed=speed,
                reply_tokens=reply_tokens, seconds=seconds)


def text(b: dict) -> str:
    q = b["quantization"]
    lines = [f"{b['name']}：权重 {b['file_gb']:.2f} GB"
             + (f"（{q['bits']} 位，每组 {q['group_size']}" + (f"，单独设的层 {q['per_layer']} 个" if q.get("per_layer") else "") + "）" if q.get("bits") else ""),
             f"  不加载 {b['skipped_gb']:.2f} GB，只查一行 {b['lookup_gb']:.2f} GB，每个 token 读 {b['read_per_token_gb']:.2f} GB"
             + ("（照 --active-gb；估出来的是上限，专家混合的实际可能只到一半）" if b["read_is_upper_bound_only"] else ""),
             f"  装着约占 {b['needs_gb']:.1f} GB（加载的权重 × {OVERHEAD}）",
             "  内存：" + "，".join(f"{f['memory_gb']} GB {'放得下' if f['fits'] else '放不下'}{'*' if f['estimated'] else ''}" for f in b["fits"]),
             f"  速度（一条答复 {b['reply_tokens']} 个 token，要 {b['seconds']:g} 秒以内）："]
    for s in b["speed"]:
        lines.append(f"    {s['chip']:14s} 约 {s['tps']:6.1f} token/秒（上限 {s['ceiling_tps']}），一条约 {s['reply_seconds']} 秒，"
                     f"{'够' if s['fast_enough'] else '不够'}{'*' if s['estimated'] else ''}")
    lines.append("  * 带宽或内存的数是推算的，没在真机上量过")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--reply-tokens", type=int, default=170)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--active-gb", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    out = []
    for root in a.models:
        try:
            out.append(budget(measure(root), a.reply_tokens, a.seconds, a.active_gb))
        except (OSError, ValueError, KeyError, struct.error) as e:
            sys.exit(f"{root}: {e}")
    print(json.dumps(out, ensure_ascii=False, indent=2) if a.json else "\n\n".join(text(b) for b in out))


if __name__ == "__main__":
    main()
