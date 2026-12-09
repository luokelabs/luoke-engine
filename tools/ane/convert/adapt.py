#!/usr/bin/env python3
"""把一个模型转成神经引擎（ANE）插件的产物。步骤固定，模型相关的部分在 adapters/<名字>.py：

    python tools/ane/convert/adapt.py --adapter <名字> --model <模型目录> --out <包目录> [--lut 0|4|6|8] \
        [--steps build,convert,place,verify,bench] [--only <函数,…>] [--opt 键=值 …]

  build    适配器按 ANE 规矩重写模型（blocks.py 的积木），给出若干「函数」，每个函数一个固定形状（档位）
  convert  每个函数 torch.jit.trace → coremltools（ML Program，fp16，CPU_AND_NE，macOS 15），可选查表量化（LUT），
           合成一个多函数包 model.mlpackage（相同的权重只存一份），再编译成 model.mlmodelc
  place    每个函数用 MLComputePlan 看算子落在哪：ANE / GPU / CPU 各几个、按估计开销算 ANE 占多少
  verify   同样的输入，Core ML（CPU_AND_NE）跑转好的包，torch（fp32，CPU）跑改写后的模块，逐个输出比；
           低于适配器定的下限（VERIFY_LIMITS）就报出是哪个函数、哪个输出，退出码 1
  bench    每个函数单独调用的用时（Core ML，CPU_AND_NE），写进清单的 bench.ane_calls

产物：<包目录>/model.mlpackage、model.mlmodelc、ane.json（清单：函数和档位、输入输出、模型文件哈希、各步结果）。
引擎只读 ane.json 和 model.mlmodelc（Sources/LuokeEngine/ANE/）。插件目录还要 plugin.json，由 tools/plugin_manifest.py 生成。
转换的环境（torch + coremltools）见同目录的 requirements.txt 和 README.md，不进引擎包。
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FORMAT = 1


@dataclass
class Function:
    """一个固定形状的函数。inputs/outputs 的顺序就是 module.forward 的参数和返回顺序。
    dtype 只用 "fp16" 或 "int32"（ANE 只吃 fp16；int32 只给索引类输入）。"""
    name: str
    module: object                      # torch.nn.Module
    inputs: list                        # [(名字, 形状, dtype), ...]
    outputs: list                       # [名字, ...]
    meta: dict = field(default_factory=dict)   # 档位等，原样写进清单


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def model_hashes(model_dir: str) -> dict:
    out = {}
    for name in sorted(os.listdir(model_dir)):
        p = os.path.join(model_dir, name)
        if os.path.isfile(p) and (name.endswith((".safetensors", ".json", ".model", ".jinja"))):
            out[name] = sha256(p)
    return out


def machine() -> str:
    """芯片和内存，比如「Apple M3 Ultra 256 GB」（量速度时记下来）"""
    def sysctl(key: str) -> str:
        r = subprocess.run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True)
        return r.stdout.strip()
    try:
        return f"{sysctl('machdep.cpu.brand_string')} {round(int(sysctl('hw.memsize')) / 2**30)} GB"
    except ValueError:
        return platform.machine()


def convert_function(fn: Function, out_path: str, lut: int) -> None:
    import numpy as np
    import torch
    import coremltools as ct
    dt = {"fp16": np.float16, "int32": np.int32}
    tdt = {"fp16": torch.float32, "int32": torch.int32}     # 追踪用 fp32，转换时按 FLOAT16 精度出图
    examples = tuple(torch.zeros(shape, dtype=tdt[d]) for _, shape, d in fn.inputs)
    mod = fn.module.eval()
    with torch.no_grad():
        traced = torch.jit.trace(mod, examples, check_trace=False)
    ml = ct.convert(
        traced,
        inputs=[ct.TensorType(name=n, shape=s, dtype=dt[d]) for n, s, d in fn.inputs],
        outputs=[ct.TensorType(name=n, dtype=np.float16) for n in fn.outputs],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.macOS15,
        # 不在转换进程里加载：加载会让系统为神经引擎编一遍（编出来的用不上），系统的编译服务一次只编一个，会把别的进程的编译堵住。
        # 查表量化（--lut）要加载好的模型，那时照旧加载。
        skip_model_load=not lut,
    )
    made = [ml]
    if lut:
        from coremltools.optimize.coreml import OpPalettizerConfig, OptimizationConfig, palettize_weights
        cfg = OptimizationConfig(global_config=OpPalettizerConfig(nbits=lut, mode="kmeans", granularity="per_grouped_channel",
                                                                  group_size=16, weight_threshold=2048))
        ml = palettize_weights(ml, cfg)
        made.append(ml)
    ml.save(out_path)
    # ct.convert / palettize_weights 在 $TMPDIR 生成的临时 .mlpackage，coremltools 9 只在进程退出时（atexit）才删，
    # 一次转很多函数时会一个个堆在 $TMPDIR（大模型每个 1.4 GB），能把磁盘撑满。
    # 另存之后立刻释放：只删这次生成、路径确定的那几个临时包（atexit 的清理发现不在了会跳过）。
    temps = [m.package_path for m in made if getattr(m, "is_temp_package", False) and getattr(m, "package_path", None)]
    del ml, made
    gc.collect()
    for tmp in temps:
        if os.path.exists(tmp) and os.path.realpath(tmp) != os.path.realpath(out_path):
            shutil.rmtree(tmp, ignore_errors=True)


def placement(pkg_path: str) -> dict:
    """MLComputePlan：每个算子的首选设备、按估计开销算的占比。"""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    compiled = ct.models.utils.compile_model(pkg_path)
    try:
        plan = MLComputePlan.load_from_path(path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
        counts, cost, total = {}, {}, 0.0
        cpu_ops = []
        for fname, func in plan.model_structure.program.functions.items():
            for op in func.block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                dev = type(usage.preferred_compute_device).__name__ if usage else "none"
                dev = {"MLNeuralEngineComputeDevice": "ane", "MLGPUComputeDevice": "gpu", "MLCPUComputeDevice": "cpu"}.get(dev, dev)
                est = plan.get_estimated_cost_for_mlprogram_operation(op)
                w = est.weight if est else 0.0
                counts[dev] = counts.get(dev, 0) + 1
                cost[dev] = cost.get(dev, 0.0) + w
                total += w
                if dev != "ane" and op.operator_name not in ("const",):
                    cpu_ops.append(f"{op.operator_name}@{dev}")
        return {"ops": counts, "cost_share": {k: round(v / total, 4) if total else None for k, v in cost.items()},
                "not_on_ane": sorted(set(cpu_ops))[:40]}
    finally:
        shutil.rmtree(compiled, ignore_errors=True)


# ---------------------------------------------------------------- verify / bench 用：跑转好的包、跑 torch、比输出

class CoreMLPackage:
    """包里的 model.mlmodelc 按函数名加载（Core ML）。第一次加载某个函数时系统要为神经引擎编译（几十秒，按路径缓存）。"""

    def __init__(self, pkg_dir: str, compute_units: str = "CPU_AND_NE"):
        self.dir = pkg_dir
        with open(os.path.join(pkg_dir, "ane.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.functions = self.manifest.get("functions", {})
        self.path = os.path.join(pkg_dir, "model.mlmodelc")
        self.units = compute_units
        self.models: dict = {}
        self.load_secs: dict = {}

    def load(self, name: str):
        if name not in self.models:
            import coremltools as ct
            t0 = time.time()
            self.models[name] = ct.models.CompiledMLModel(self.path, compute_units=getattr(ct.ComputeUnit, self.units),
                                                          function_name=name)
            self.load_secs[name] = round(time.time() - t0, 2)
        return self.models[name]

    def run(self, name: str, feed: dict) -> dict:
        import numpy as np
        spec = self.functions[name]
        x = {i["name"]: np.ascontiguousarray(feed[i["name"]], dtype=np.float16 if i["dtype"] == "fp16" else np.int32)
             for i in spec["inputs"]}
        return self.load(name).predict(x)


def run_torch(fn: Function, feed: dict) -> dict:
    """改写后的 torch 模块（fp32，CPU）跑同样的输入（fp16 的输入原样升成 fp32）"""
    import numpy as np
    import torch
    args = [torch.from_numpy(np.ascontiguousarray(feed[n], dtype=np.float32 if d == "fp16" else np.int32)) for n, _, d in fn.inputs]
    with torch.no_grad():
        out = fn.module.eval()(*args)
    out = out if isinstance(out, (tuple, list)) else (out,)
    return {name: o.numpy() for name, o in zip(fn.outputs, out)}


def diff(got, ref) -> dict:
    """一个输出和参照比：余弦（展平）、最大绝对差、参照自己的最大绝对值"""
    import numpy as np
    x = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    if x.shape != r.shape:
        raise ValueError(f"形状不一样：{x.shape} 对 {r.shape}")
    den = float(np.linalg.norm(x) * np.linalg.norm(r))
    cos = float(x @ r) / den if den > 0 else (1.0 if not x.any() and not r.any() else 0.0)
    return {"cos": round(cos, 6), "max_abs": round(float(np.abs(x - r).max()), 6), "ref_max_abs": round(float(np.abs(r).max()), 6)}


def compare_outputs(got: dict, ref: dict, detail=()) -> dict:
    """一个函数的全部输出：余弦最低的是哪个、多少；detail 里的输出另列每一项"""
    per = {k: diff(got[k], ref[k]) for k in ref}
    worst = min(per, key=lambda k: per[k]["cos"])
    return {"outputs": len(per), "cos_min": per[worst]["cos"], "cos_min_output": worst,
            "max_abs_max": max(v["max_abs"] for v in per.values()),
            "detail": {k: per[k] for k in detail if k in per}}


def verify_against_torch(pkg_dir: str, fns: list, feeds: dict, detail=(), extra=None) -> dict:
    """feeds：{函数名: 输入}。每个函数：Core ML（CPU_AND_NE）跑包里的，torch fp32 跑改写后的模块，逐个输出比。
    extra(名字, 输入, Core ML 的输出, torch 的输出) 给了就把它返回的 dict 并进这个函数的结果（适配器自己的比法）"""
    pkg = CoreMLPackage(pkg_dir)
    by_name = {f.name: f for f in fns}
    out = {}
    for name, feed in feeds.items():
        if name not in pkg.functions or name not in by_name:
            continue
        got = pkg.run(name, feed)
        ref = run_torch(by_name[name], feed)
        out[name] = compare_outputs(got, ref, detail)
        if extra:
            out[name].update(extra(name, feed, got, ref))
        log(f"verify {name}：{json.dumps({k: v for k, v in out[name].items() if k != 'detail'}, ensure_ascii=False)}")
    return {"vs_torch_fp32": out, "load_secs": pkg.load_secs}


def unchecked_outputs(res: dict, limits: dict) -> list:
    """limits["outputs"] 里一个函数都没查到的输出名：核到的函数的 detail 里都没有它，这条下限等于没生效"""
    fns = res.get("vs_torch_fp32") or {}
    return [name for name in (limits.get("outputs") or {}) if not any(name in (r.get("detail") or {}) for r in fns.values())]


def verify_failures(res: dict, limits: dict, expected=None, partial: bool = False) -> list:
    """verify 的结果过不过下限（适配器的 VERIFY_LIMITS）。返回没过的每一条：哪个函数、哪个输出、多少、下限多少。
    expected：该核到的函数名（清单里的全部函数，或 --only 给的那几个）；里面没核到的每个算一条没过。
    partial：只核了一部分函数（--only）。这时 outputs 里某条下限一个函数都没查到不算没过（只核 head、gen 时本来就没有
    h_last）；核全部函数时算没过：下限悄悄不生效和读不出数一样，不能当过了。
    limits 的键（都可以不给）：
      cos_min            每个函数全部输出里最低的余弦，不低于它
      outputs            {输出名: {"cos": 不低于, "max_abs": 不高于}}，查每个函数 detail 里有的那几个输出
      per_function       {键: 不低于}，查每个函数结果里适配器自己加的数（比如嵌入的 text_cos_min）
      rewrite_vs_naive   {输出名: {"cos": 不低于, "max_abs": 不高于}}，查 res["rewrite_vs_naive"]
    读不出的数（NaN、缺了）也算没过。一个函数都没核到也算没过。"""
    bad = []

    def low(where: str, what: str, v, floor) -> None:
        if not (isinstance(v, (int, float)) and v >= floor):
            bad.append(f"{where}：{what} {v}，下限 {floor}")

    def high(where: str, what: str, v, ceiling) -> None:
        if not (isinstance(v, (int, float)) and v <= ceiling):
            bad.append(f"{where}：{what} {v}，上限 {ceiling}")

    def output(where: str, name: str, got: dict, lim: dict) -> None:
        if "cos" in lim:
            low(where, f"输出 {name} 的余弦", got.get("cos"), lim["cos"])
        if "max_abs" in lim:
            high(where, f"输出 {name} 的最大差", got.get("max_abs"), lim["max_abs"])

    fns = res.get("vs_torch_fp32") or {}
    missed = [n for n in (expected or []) if n not in fns]
    for n in missed:
        bad.append(f"函数 {n}：没核到（适配器按这次的 --opt 没给它输入或没出这个函数；档位要和转换时一样）")
    if not fns and not missed:
        bad.append("一个函数都没核到（包里没有这些函数，或者适配器没给输入）")
    if fns and not partial:
        for name in unchecked_outputs(res, limits):
            bad.append(f"输出 {name} 的下限一个函数都没查到（核到的函数的 detail 里都没有它），这条下限没生效")
    for fname, r in fns.items():
        where = f"函数 {fname}（Core ML 对 torch fp32）"
        if "cos_min" in limits:
            low(where, f"余弦最低的输出 {r.get('cos_min_output')}", r.get("cos_min"), limits["cos_min"])
        for name, lim in (limits.get("outputs") or {}).items():
            if name in (r.get("detail") or {}):
                output(where, name, r["detail"][name], lim)
        for key, floor in (limits.get("per_function") or {}).items():
            low(where, key, r.get(key), floor)
    if limits.get("rewrite_vs_naive"):
        rw = res.get("rewrite_vs_naive") or {}
        for name, lim in limits["rewrite_vs_naive"].items():
            output("改写对朴素写法（都是 fp32）", name, rw.get(name) or {}, lim)
    return bad


def drop_stale(man: dict, steps: set) -> list:
    """重新转了包（做了 build 或 convert）：旧清单里上一个包的 verify、bench 不能留着（引擎还会按 bench.ane_calls 的
    旧用时挑档位）。这次的步骤里有 verify、bench 的会重新写。返回去掉了哪几个。只做 verify / bench 时什么都不动。"""
    if not ({"build", "convert"} & steps):
        return []
    gone = [k for k in ("verify", "bench") if k in man]
    for k in gone:
        del man[k]
    return gone


def time_calls(pkg_dir: str, feeds: dict, reps: int = 12, warm: int = 2) -> dict:
    """每个函数单独一次调用的用时（毫秒，含把输入拷进 Core ML）：先跑 warm 次不计，再跑 reps 次取中位和 p90"""
    pkg = CoreMLPackage(pkg_dir)
    calls = {}
    for name, feed in feeds.items():
        if name not in pkg.functions:
            continue
        for _ in range(warm):
            pkg.run(name, feed)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            pkg.run(name, feed)
            ts.append((time.perf_counter() - t) * 1000)
        ts.sort()
        calls[name] = {"ms": round(statistics.median(ts), 2), "p90": round(ts[min(len(ts) - 1, int(0.9 * len(ts)))], 2)}
        log(f"bench {name}：{calls[name]}")
    return {"ane_calls": calls, "load_secs": pkg.load_secs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lut", type=int, default=0, choices=(0, 4, 6, 8))
    ap.add_argument("--steps", default="build,convert,place,verify,bench")
    ap.add_argument("--only", default="", help="只转、只核、只量这几个函数（逗号分隔，调试用）")
    ap.add_argument("--opt", action="append", default=[], help="传给适配器的 键=值")
    a = ap.parse_args()
    steps = set(a.steps.split(","))
    opts = dict(kv.split("=", 1) for kv in a.opt)
    if a.only:
        opts["only"] = a.only
    adapter = importlib.import_module(f"adapters.{a.adapter}")
    os.makedirs(a.out, exist_ok=True)
    man_path = os.path.join(a.out, "ane.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    import coremltools as ct
    import torch
    gone = drop_stale(man, steps)
    if gone:
        log(f"重新转：去掉旧清单里上一次的 {'、'.join(gone)}")
    if "build" in steps or "convert" in steps:
        # 只在转换时写：只做 verify / bench 时不动（换一台机器核，built_on、lut 还是转换时的）
        man.update({"format": FORMAT, "adapter": a.adapter, "kind": adapter.KIND, "backend": "coreml", "lut": a.lut,
                    "model": {"dir": os.path.basename(os.path.normpath(a.model))},
                    "min_macos_product": "27.0",      # 产品里只在 macOS 27 及以上用神经引擎；实验室包可以越过（--ane-below-minimum-os）
                    "built_on": {"macos": platform.mac_ver()[0], "machine": platform.machine(), "coremltools": ct.__version__,
                                 "torch": torch.__version__, "python": platform.python_version()}})
        log(f"build：{a.adapter} ← {a.model}")
        man["model"]["sha256"] = model_hashes(a.model)
        fns = adapter.functions(a.model, opts)
        if a.only:
            keep = set(a.only.split(","))
            fns = [f for f in fns if f.name in keep]
        man["runtime"] = adapter.runtime_meta(a.model, opts)
        man["functions"] = {f.name: {"inputs": [{"name": n, "shape": list(s), "dtype": d} for n, s, d in f.inputs],
                                     "outputs": list(f.outputs), **f.meta} for f in fns}
    if "convert" in steps:
        tmp = tempfile.mkdtemp(prefix="ane-", dir=a.out)
        # 边转边合：每转好（并量好放置）一个函数就并进多函数包、删掉单个的包。共享权重的大模型（如 1.5 GB 的打分模型）
        # 磁盘上最多同时有 3 份权重，而不是「函数个数」份。产物和一次合并相同。
        merged, done = None, []
        for f in fns:
            t0 = time.time()
            p = os.path.join(tmp, f"{f.name}.mlpackage")
            convert_function(f, p, a.lut)
            man["functions"][f.name]["convert_secs"] = round(time.time() - t0, 1)
            log(f"convert {f.name}：{time.time() - t0:.0f} s")
            if "place" in steps:
                t0 = time.time()
                man["functions"][f.name]["placement"] = placement(p)
                log(f"place {f.name}：{json.dumps(man['functions'][f.name]['placement'], ensure_ascii=False)[:300]}（{time.time() - t0:.0f} s）")
            desc = ct.utils.MultiFunctionDescriptor()
            for name in done:
                desc.add_function(merged, src_function_name=name, target_function_name=name)
            desc.add_function(p, src_function_name="main", target_function_name=f.name)
            desc.default_function_name = (done or [f.name])[0]
            nxt = os.path.join(tmp, f"merged{len(done)}.mlpackage")
            ct.utils.save_multifunction(desc, nxt)
            shutil.rmtree(p, ignore_errors=True)
            if merged:
                shutil.rmtree(merged, ignore_errors=True)
            merged = nxt
            done.append(f.name)
        pkg = os.path.join(a.out, "model.mlpackage")
        shutil.rmtree(pkg, ignore_errors=True)
        shutil.move(merged, pkg)
        comp = os.path.join(a.out, "model.mlmodelc")
        shutil.rmtree(comp, ignore_errors=True)
        built = ct.models.utils.compile_model(pkg)
        shutil.move(built, comp)
        shutil.rmtree(tmp, ignore_errors=True)
        man["package_bytes"] = sum(os.path.getsize(os.path.join(d, x)) for d, _, xs in os.walk(comp) for x in xs)
        log(f"多函数包 {pkg}；编译好 {comp}（{man['package_bytes'] / 1e6:.0f} MB）")
        json.dump(man, open(man_path, "w"), ensure_ascii=False, indent=1)
    if "verify" in steps:
        log("verify")
        man["verify"] = adapter.verify(a.out, a.model, opts)
        limits = getattr(adapter, "VERIFY_LIMITS", None)
        # 该核到的：给了 --only 就是那几个，不然是清单里的全部函数（只核到一部分不算过）
        only = [n for n in a.only.split(",") if n]
        if only:
            # 这次只核了这几个：清单里原来（全量）的 verify 整个换成了这次的，记下来，读清单的一方才分得出。
            # 核了全部函数时没有这一项。有没有定下限都记。
            man["verify"]["only"] = only
        expected = only or list(man.get("functions", {}))
        failed = verify_failures(man["verify"], limits, expected, partial=bool(only)) if limits else []
        if limits:
            man["verify"]["limits"], man["verify"]["failed"] = limits, failed
            if only:
                for name in unchecked_outputs(man["verify"], limits):
                    log(f"verify：输出 {name} 的下限这次没查到（--only 的这几个函数没有这个输出）")
        json.dump(man, open(man_path, "w"), ensure_ascii=False, indent=1)
        if failed:
            for line in failed:
                log("verify 没过：" + line)
            log(f"清单 {man_path}（verify 的结果照样写了）")
            sys.exit(f"verify 没过：{len(failed)} 处低于下限，这个包不能用")
        log("verify 过了" if limits else f"verify：适配器 {a.adapter} 没定下限（VERIFY_LIMITS），只报数")
    if "bench" in steps:
        log("bench")
        res = adapter.bench(a.out, a.model, opts)
        man["bench"] = {"machine": machine(), "macos": platform.mac_ver()[0],
                        **({"note": opts["note"]} if opts.get("note") else {}), **res}
    json.dump(man, open(man_path, "w"), ensure_ascii=False, indent=1)
    log(f"清单 {man_path}")


if __name__ == "__main__":
    main()
