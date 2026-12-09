#!/usr/bin/env python3
"""luoke-bench 扫描两套（设置题 posture、进程题 process，照规则判），gemma-4-26B 每个位置走 8（照 config）、6、4 个专家各跑一遍。
引擎照 contract/harness.py 起（只听回环、随机端口）。
用法：scan.py <引擎的检出> <luoke-engine> <模型的上一级目录> <模型目录名> <luoke-bench 的检出> <结果目录>"""
import os
import subprocess
import sys
import time

src, engine, models, model, bench, out = sys.argv[1:7]
sys.path.insert(0, os.path.join(src, "contract"))
os.environ.update(LUOKE_ENGINE_BIN=engine, LUOKE_ENGINE_MODELS=models, LUOKE_ENGINE_MODEL=model)
import harness  # noqa: E402

for label, extra in (("gemma26b-k8-1204", []), ("gemma26b-k6-1204", ["--moe-top-k", "6"]), ("gemma26b-k4-1204", ["--moe-top-k", "4"])):
    e = harness.Engine(extra=extra)
    try:
        e.wait_ready(300)
        assert e.load()[0] == 200, "模型没加载上"
        env = dict(os.environ, LUOKE_API_KEY=e.key)
        for group in ("posture", "process"):
            t = time.time()
            r = subprocess.run([sys.executable, os.path.join(bench, "scan", "run_judge.py"), "--base-url", f"http://127.0.0.1:{e.port}/v1",
                                "--model", model, "--label", label, "--set", group, "--mode", "rules", "--schema-in-prompt", "--no-thinking",
                                "--overwrite", "--out", out, "--note", "engine_args=" + " ".join(extra)],
                               env=env, capture_output=True, text=True)
            print(f"{label} {group} exit {r.returncode}，{time.time() - t:.0f} 秒 {(r.stdout + r.stderr)[-400:]}", flush=True)
    finally:
        e.stop()
