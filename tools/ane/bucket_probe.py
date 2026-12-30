#!/usr/bin/env python3
"""嵌入插件按芯片分的档位表（ane.json 的 profiles，docs/plugins.md「按芯片选档位」）：量一台机器、并进表、写进插件。只用标准库。

    # 在一台机器上量：每个档位一条正好那么长的文字，神经引擎、GPU 各跑 reps 次取中位；出这类芯片的一行
    python3 tools/ane/bucket_probe.py probe --engine <实验室包的 luoke-engine> --model <embeddinggemma-2 目录> \\
        --plugin <ane-embeddinggemma2 插件目录> --out <结果.json> [--reps 10] [--warm 2] [--k 2.0] [--table <表.json>]

    # 表写进转好的包的 ane.json（再用 tools/plugin_manifest.py 出 plugin.json）
    python3 tools/ane/bucket_probe.py apply --table tools/ane/profiles/embeddinggemma2.json --package <包目录>

probe：
- 插件用以前 Swift 实现的实验室包的 `--ane-profile '*'` 起（现在的引擎没有这个开关，见 docs/plugins.md）：不管清单里有没有 profiles，各档都编、都量。
- 每档一次调用：一条截到正好 seq 个 token 的文字（只比 seq 长一点，分词的用时不盖过算的用时），单独一次请求（神经引擎上就是这一档的一次调用）；GPU 上同样的请求。
  记两边答复里的 `ms`（引擎里从收到请求到算完）的中位和 p90，头一次加载（为神经引擎编译）的秒数取自 ping 的 `load_secs`。
- 定 `use`：神经引擎的中位不超过 GPU 的 k 倍的档位（k 默认 2：神经引擎省电、把 GPU 空给大模型，慢一点也划算；取多少由产品定）。
  一档都不合的，留最短的一档。加载出错的档位不进 `use`。
- 行名是芯片名（`sysctl machdep.cpu.brand_string`，和引擎对行名用的 Metal 设备名同一种写法，如 `Apple M3 Ultra`）。
  给了 `--table` 就把这一行并进表（同名的换掉）。
- 行里的 `ane_ms`、`gpu_ms`、`k`、`measured` 只给人看。引擎读 `use` 和 `ms`，但 `apply` 现在不写 `ms`（见 `apply`）。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import time

DEFAULT = "default"
EVERY = "*"

# 截到 seq 个 token 用的文字：中英混排的一段（约 40 个 token）重复到够长。只比要的长一点：分词器先分完整段再截，
# 太长的话分词的用时会盖过算的用时
UNIT = ("螺壳在本机整理邮件、日程和文件，所有内容都留在这台电脑上。"
        "The quarterly report is attached; please review the numbers before Friday's meeting. ")


def filler(seq: int) -> str:
    return UNIT * (seq // 20 + 2)


def embed_functions(manifest: dict) -> list[tuple[str, int]]:
    """清单里的 embed 函数（名字、seq），按 seq 从短到长。"""
    out = [(n, int(f["seq"])) for n, f in (manifest.get("functions") or {}).items() if f.get("op") == "embed"]
    return sorted(out, key=lambda x: (x[1], x[0]))


def median(xs: list[float]) -> float:
    return round(statistics.median(xs), 2)


def p90(xs: list[float]) -> float:
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(0.9 * len(s)))], 2)


def decide_row(buckets: dict, k: float) -> list[str]:
    """buckets：名字 → {"seq", "ane_ms", "gpu_ms"}（量不成的没有 ane_ms）。返回 use：神经引擎不超过 GPU 的 k 倍的档位，按 seq 排；
    一档都不合就留量成了的最短的一档；一档都没量成是空的。"""
    measured = sorted(((b["seq"], n) for n, b in buckets.items() if b.get("ane_ms") and b.get("gpu_ms")))
    use = [n for _, n in measured if buckets[n]["ane_ms"] <= k * buckets[n]["gpu_ms"]]
    if not use and measured:
        use = [measured[0][1]]
    return use


def make_row(buckets: dict, k: float, measured: str) -> dict:
    use = decide_row(buckets, k)
    return {"use": use,
            "ane_ms": {n: b["ane_ms"] for n, b in buckets.items() if b.get("ane_ms")},
            "gpu_ms": {n: b["gpu_ms"] for n, b in buckets.items() if b.get("gpu_ms")},
            "k": k, "measured": measured}


def check_table(table: dict, functions: set[str] | None = None) -> None:
    """表要有 default，每行的 use 至少一个、不重复；给了 functions 就要都在里面（ms 的键也是，表里手写了 ms 时）。不对就 ValueError。"""
    if not isinstance(table, dict):
        raise ValueError("表要是一个 JSON 对象")
    if DEFAULT not in table:
        raise ValueError(f"表里要有 {DEFAULT} 这一行")
    for name, row in table.items():
        if not name or not isinstance(row, dict):
            raise ValueError(f"{name!r} 这一行不对")
        use = row.get("use")
        if not isinstance(use, list) or not use or len(set(use)) != len(use) or not all(isinstance(u, str) for u in use):
            raise ValueError(f"{name} 的 use 要是不重复、至少一个的函数名")
        for key, value in (row.get("ms") or {}).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not value > 0:
                raise ValueError(f"{name} 的 ms.{key} 要是大于 0 的数")
        if functions is not None:
            missing = [u for u in use + list(row.get("ms") or {}) if u not in functions]
            if missing:
                raise ValueError(f"{name} 里的 {', '.join(sorted(set(missing)))} 不是包里的函数")


def merge(table: dict, name: str, row: dict) -> dict:
    """把一行并进表（同名的换掉），行按名字排、default 在最后。"""
    out = {k: v for k, v in table.items() if k != name}
    out[name] = row
    return dict(sorted(out.items(), key=lambda kv: (kv[0] == DEFAULT, kv[0])))


def apply(table: dict, manifest: dict) -> dict:
    """表写进清单的 profiles（核过函数名）。返回新的清单。

    行里的 `ms` 先不写进包：探针量的是整次请求的用时（含分词、拼输入），而没有 `ms` 时引擎用的 `bench.ane_calls`
    只算图。两种数混着喂给挑档位的 `plan`，带 `ms` 的行会偏向大档。等探针改成只量图（或者减掉 1 个 token 那次请求的底数）
    再写 `ms`。"""
    check_table(table, set((manifest.get("functions") or {}).keys()))
    out = dict(manifest)
    out["profiles"] = {name: {k: v for k, v in row.items() if k != "ms"} for name, row in table.items()}
    return out


class Worker:
    def __init__(self, argv: list):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.ready = json.loads(self.p.stdout.readline())

    def ask(self, req: dict) -> dict:
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


def time_buckets(w: Worker, buckets: list[tuple[str, int]], warm: int, reps: int) -> dict:
    """每档一条正好 seq 个 token 的文字，返回 名字 → {"ms": [...], "path": 最后一次的 path}。"""
    out = {}
    for name, seq in buckets:
        req = {"op": "embed", "texts": [filler(seq)], "max_tokens": seq}
        for _ in range(warm):
            w.ask(req)
        ms, path = [], None
        for _ in range(reps):
            r = w.ask(req)
            ms.append(float(r["ms"]))
            path = r.get("path")
        out[name] = {"ms": ms, "path": path}
        print(f"{name}：{median(ms)} ms（{path}）", file=sys.stderr, flush=True)
    return out


def machine() -> dict:
    def sysctl(key):
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    mem = sysctl("hw.memsize")
    return {"chip": sysctl("machdep.cpu.brand_string"), "memory_gb": round(int(mem) / 2**30) if mem.isdigit() else None,
            "macos": platform.mac_ver()[0]}


def probe(a) -> None:
    manifest = json.load(open(os.path.join(a.plugin, "ane.json"), encoding="utf-8"))
    buckets = embed_functions(manifest)
    if not buckets:
        raise SystemExit("插件里没有 embed 函数")
    info = machine()
    t0 = time.time()
    ane = Worker([a.engine, "embed-worker", a.model, "--backend", "ane", "--plugin", a.plugin, "--plugin-unpinned",
                  "--ane-below-minimum-os", "--ane-profile", EVERY])
    if ane.ready.get("ane") != "ok":
        raise SystemExit(f"神经引擎没用上：{ane.ready}")
    # 各档在后台加载（头一次为神经引擎编译）：都加载过（成或不成）再量
    while True:
        fn = ane.ask({"op": "ping"}).get("ane_functions") or {}
        if fn.get("total") and len(fn.get("load_secs") or {}) >= fn["total"] and "loading" not in fn:
            break
        if time.time() - t0 > a.load_timeout:
            raise SystemExit(f"{a.load_timeout} 秒还没加载完：{fn}")
        time.sleep(2)
    failed = fn.get("failed") or {}
    loaded = [(n, s) for n, s in buckets if n not in failed]
    on_ane = time_buckets(ane, loaded, a.warm, a.reps)
    ane.close()
    gpu = Worker([a.engine, "embed-worker", a.model])
    on_gpu = time_buckets(gpu, buckets, a.warm, a.reps)
    gpu.close()
    result = {}
    for name, seq in buckets:
        b = {"seq": seq, "load_secs": (fn.get("load_secs") or {}).get(name), "gpu_ms": median(on_gpu[name]["ms"]),
             "gpu_p90": p90(on_gpu[name]["ms"])}
        if name in failed:
            b["error"] = failed[name]
        elif on_ane[name]["path"] in (None, "builtin"):
            b["error"] = f"答复没走插件（path {on_ane[name]['path']}）"
        else:
            b["ane_ms"], b["ane_p90"] = median(on_ane[name]["ms"]), p90(on_ane[name]["ms"])
            b["ratio"] = round(b["ane_ms"] / b["gpu_ms"], 2)
        result[name] = b
    measured = f"{datetime.date.today().isoformat()}, macOS {info['macos']}"
    row = make_row(result, a.k, measured)
    out = {"machine": info, "plugin": os.path.basename(os.path.normpath(a.plugin)), "reps": a.reps, "buckets": result,
           "row": {info["chip"]: row}}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.table:
        table = json.load(open(a.table, encoding="utf-8")) if os.path.exists(a.table) else {}
        table = merge(table, info["chip"], row)
        json.dump(table, open(a.table, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def apply_cmd(a) -> None:
    path = os.path.join(a.package, "ane.json")
    manifest = json.load(open(path, encoding="utf-8"))
    table = json.load(open(a.table, encoding="utf-8"))
    try:
        new = apply(table, manifest)
    except ValueError as e:
        raise SystemExit(str(e))
    json.dump(new, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{path}：profiles 有 {len(table)} 行（{', '.join(table)}）")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--engine", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--plugin", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warm", type=int, default=2)
    p.add_argument("--k", type=float, default=2.0)
    p.add_argument("--load-timeout", type=int, default=3600)
    p.add_argument("--table")
    q = sub.add_parser("apply")
    q.add_argument("--table", required=True)
    q.add_argument("--package", required=True)
    a = ap.parse_args()
    probe(a) if a.cmd == "probe" else apply_cmd(a)


if __name__ == "__main__":
    main()
