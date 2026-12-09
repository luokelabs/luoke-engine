"""把 torch 模块转成 Core ML、看算子落在哪、合成多函数包。只给实验用（tools/ane 下的几个模型），不进引擎包。

照 luoke-core thin-engine-ane 分支的 tools/ane/adapt.py 挑出来的：固定形状的函数、fp16、CPU_AND_NE、macOS 15；
转一个并一个，磁盘上同时最多两三份权重；编译好就删 .mlpackage（磁盘紧时省地方）。
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field


@dataclass
class Function:
    """一个固定形状的函数。inputs/outputs 的顺序就是 module.forward 的参数和返回顺序。dtype 只用 "fp16" 或 "int32"。"""
    name: str
    module: object
    inputs: list                        # [(名字, 形状, dtype), ...]
    outputs: list                       # [名字, ...]
    meta: dict = field(default_factory=dict)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def free_gb(path: str) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


def need_disk(path: str, gb: float) -> None:
    """磁盘剩的不到 gb 就停（机器可能是共用的，不能把它写满）"""
    left = free_gb(path)
    if left < gb:
        raise SystemExit(f"磁盘只剩 {left:.1f} GB，要 {gb} GB 以上才往下做")


def convert_function(fn: Function, out_path: str, int8_block=0) -> None:
    """权重压缩：int8_block 是整数 n > 0 时按每 n 个一组做 8 位线性量化（和 MLX 的 8 位仿射量化同样的分组）；
    "channel"：每个输出通道一组的 8 位线性量化；"lut8"、"lut6"、"lut4"：查表（每 16 个通道一张表）；0 / "" 不压缩。"""
    import numpy as np
    import torch
    import coremltools as ct
    dt = {"fp16": np.float16, "int32": np.int32}
    tdt = {"fp16": torch.float32, "int32": torch.int32}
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
        # 不在转换进程里加载（会让系统为神经引擎白编一遍、堵住共用的编译服务）；查表量化要加载好的模型，那时照旧加载
        skip_model_load=not (isinstance(int8_block, str) and int8_block.startswith("lut")),
    )
    del traced
    made = [ml]
    if isinstance(int8_block, str) and int8_block.startswith("lut"):
        from coremltools.optimize.coreml import OpPalettizerConfig, OptimizationConfig, palettize_weights
        cfg = OptimizationConfig(global_config=OpPalettizerConfig(nbits=int(int8_block[3:]), mode="kmeans", granularity="per_grouped_channel",
                                                                  group_size=16, weight_threshold=4096))
        ml = palettize_weights(ml, cfg)
        made.append(ml)
    elif int8_block:
        from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
        if int8_block == "channel":
            q = OpLinearQuantizerConfig(mode="linear", dtype="int8", granularity="per_channel", weight_threshold=4096)
        else:
            q = OpLinearQuantizerConfig(mode="linear", dtype="int8", granularity="per_block", block_size=int(int8_block), weight_threshold=4096)
        ml = linear_quantize_weights(ml, OptimizationConfig(global_config=q))
        made.append(ml)
    ml.save(out_path)
    # ct.convert 在 $TMPDIR 生成的临时包要到进程退出才删：另存之后立刻删掉
    temps = [m.package_path for m in made if getattr(m, "is_temp_package", False) and getattr(m, "package_path", None)]
    del ml, made
    gc.collect()
    for tmp in temps:
        if os.path.exists(tmp) and os.path.realpath(tmp) != os.path.realpath(out_path):
            shutil.rmtree(tmp, ignore_errors=True)


def placement(pkg_path: str) -> dict:
    """MLComputePlan：每个算子的首选设备、按估计开销算的占比、不在神经引擎上的算子。"""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    compiled = ct.models.utils.compile_model(pkg_path)
    try:
        plan = MLComputePlan.load_from_path(path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
        counts, cost, total, off = {}, {}, 0.0, {}
        for _, func in plan.model_structure.program.functions.items():
            for op in func.block.operations:
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                dev = type(usage.preferred_compute_device).__name__ if usage else "none"
                dev = {"MLNeuralEngineComputeDevice": "ane", "MLGPUComputeDevice": "gpu", "MLCPUComputeDevice": "cpu"}.get(dev, dev)
                est = plan.get_estimated_cost_for_mlprogram_operation(op)
                w = est.weight if est else 0.0
                counts[dev] = counts.get(dev, 0) + 1
                cost[dev] = cost.get(dev, 0.0) + w
                total += w
                if dev != "ane" and op.operator_name != "const":
                    off[f"{op.operator_name}@{dev}"] = off.get(f"{op.operator_name}@{dev}", 0) + 1
        return {"ops": counts, "cost_share": {k: round(v / total, 4) if total else None for k, v in cost.items()},
                "not_on_ane": dict(sorted(off.items(), key=lambda kv: -kv[1])[:30])}
    finally:
        shutil.rmtree(compiled, ignore_errors=True)


def build_package(fns: list, out_dir: str, int8_block=0, place: bool = True, keep_mlpackage: bool = False,
                  min_free_gb: float = 8.0, place_only: bool = False) -> dict:
    """几个函数转好、并成一个多函数包、编译成 out_dir/model.mlmodelc。返回清单（各函数的形状、用时、放置）。"""
    import coremltools as ct
    os.makedirs(out_dir, exist_ok=True)
    man = {"functions": {}, "int8_block": int8_block}
    tmp = tempfile.mkdtemp(prefix="ane-", dir=out_dir)
    merged, done = None, []
    try:
        for f in fns:
            need_disk(out_dir, min_free_gb)
            t0 = time.time()
            p = os.path.join(tmp, f"{f.name}.mlpackage")
            convert_function(f, p, int8_block)
            entry = {"inputs": [{"name": n, "shape": list(s), "dtype": d} for n, s, d in f.inputs], "outputs": list(f.outputs),
                     "convert_secs": round(time.time() - t0, 1), **f.meta}
            log(f"转好 {f.name}：{entry['convert_secs']} s")
            if place:
                t0 = time.time()
                entry["placement"] = placement(p)
                log(f"放置 {f.name}：{json.dumps(entry['placement'], ensure_ascii=False)[:400]}（{time.time() - t0:.0f} s）")
            man["functions"][f.name] = entry
            if place_only:
                shutil.rmtree(p, ignore_errors=True)
                continue
            if len(fns) == 1:
                merged = p
                done.append(f.name)
                break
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
        if place_only:
            return man
        comp = os.path.join(out_dir, "model.mlmodelc")
        shutil.rmtree(comp, ignore_errors=True)
        built = ct.models.utils.compile_model(merged)
        shutil.move(built, comp)
        if keep_mlpackage:
            pkg = os.path.join(out_dir, "model.mlpackage")
            shutil.rmtree(pkg, ignore_errors=True)
            shutil.move(merged, pkg)
        man["compiled_bytes"] = sum(os.path.getsize(os.path.join(d, x)) for d, _, xs in os.walk(comp) for x in xs)
        man["single_function"] = len(fns) == 1
        log(f"编译好 {comp}（{man['compiled_bytes'] / 1e6:.0f} MB）")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(out_dir, "build.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    return man


UNITS = {"ane": "CPU_AND_NE", "cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU"}


def load_function(out_dir: str, name: str, units: str = "ane"):
    """加载编好的包里的一个函数。units：ane（CPU_AND_NE）、cpu（CPU_ONLY）、gpu（CPU_AND_GPU）。
    返回 (模型, 加载秒数)：第一次在神经引擎上加载要为它编译。"""
    import coremltools as ct
    man = json.load(open(os.path.join(out_dir, "build.json"), encoding="utf-8"))
    t0 = time.time()
    kw = {} if man.get("single_function") else {"function_name": name}
    m = ct.models.CompiledMLModel(os.path.join(out_dir, "model.mlmodelc"), compute_units=getattr(ct.ComputeUnit, UNITS[units]), **kw)
    return m, time.time() - t0
