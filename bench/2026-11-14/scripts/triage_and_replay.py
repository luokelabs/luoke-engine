#!/usr/bin/env python3
"""2026-11-14 那一轮：螺壳引擎跑 luoke-bench 的邮件分拣三套题；再和 oMLX、Python 对照版同时起着，重放 24 条分拣请求
（一次一条、四条同时）。两个底座模型各一遍。

    python3 triage_and_replay.py --engine <luoke-engine> --python-ref "<python> <仓库>/luoke_engine/server.py" \\
        --omlx <oMLX.app>/Contents/MacOS/omlx-cli --contract <仓库>/contract --bench <luoke-bench> --mail <luoke-mail> \\
        --model 9b=<模型目录>:Qwen3.5-9B-4bit --model gemma26b=<模型目录>:gemma-4-26b-a4b-it-8bit --commit <引擎的提交>

和当时跑的那份只差在路径改成了参数；起引擎的参数、题、重放的设置都没改。
分拣结果写进 <luoke-bench>/mail/results/engine/triage/<套>/<标签>-luoke-1114.json，重放写进 <luoke-bench>/engine/results/。
"""
import argparse
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--engine", required=True)
ap.add_argument("--python-ref", required=True)
ap.add_argument("--omlx", required=True)
ap.add_argument("--contract", required=True)
ap.add_argument("--bench", required=True)
ap.add_argument("--mail", required=True)
ap.add_argument("--model", action="append", required=True, help="标签=模型所在目录:模型名")
ap.add_argument("--commit", required=True)
a = ap.parse_args()
sys.path.insert(0, a.contract)
import harness  # noqa: E402


def start(cmd, extra=(), guard="0"):
    harness.BIN, harness.GUARD = cmd, guard
    e = harness.Engine(extra=list(extra))
    e.wait_ready(300)
    assert e.load()[0] == 200, cmd
    return e


for spec in a.model:
    tag, rest = spec.split("=", 1)
    models, model = rest.rsplit(":", 1)
    harness.MODELS, harness.MODEL = models, model
    e = start(a.engine)
    try:
        env = dict(os.environ, LUOKE_MAIL=a.mail, LUOKE_API_KEY=e.key)
        for s in ("samples", "real", "rewrite"):
            t0 = time.time()
            r = subprocess.run([sys.executable, a.bench + "/mail/run_triage.py", "--base-url", "http://127.0.0.1:%d/v1" % e.port, "--model", model,
                                "--label", tag + "-luoke-1114", "--set", s, "--out", a.bench + "/mail/results/engine/triage", "--warmup",
                                "--note", "engine=luoke-engine main " + a.commit, "--note", "machine=M3 Ultra 256 GB"], env=env, capture_output=True, text=True)
            print("== %s %s %.0fs exit=%d" % (tag, s, time.time() - t0, r.returncode), flush=True)
            print("\n".join((r.stdout + r.stderr).strip().splitlines()[-3:])[:700], flush=True)
    finally:
        e.stop()
    engines = []
    try:
        arms = []
        # oMLX 带 --no-cache：它的缓存在分拣请求上接不上（docs/engine-bench.md「oMLX 自己的缓存为什么帮不上分拣」），开着只多占内存
        for name, cmd, extra, guard in (("omlx", a.omlx, ["--no-cache", "--no-hf-cache"], "128"),
                                        ("python", a.python_ref, [], "0"),
                                        ("luoke", a.engine, [], "0")):
            e = start(cmd, extra, guard)
            engines.append(e)
            arms += ["--arm", "%s=http://127.0.0.1:%d,model=%s,key=%s" % (name, e.port, model, e.key)]
        r = subprocess.run([sys.executable, a.bench + "/engine/replay.py", "--payloads", a.bench + "/engine/payloads/mail-samples.jsonl",
                            "--label", "2026-11-14-%s-main" % tag, "--limit", "24", "--concurrency", "1,4", "--warmup", "2"] + arms,
                           capture_output=True, text=True)
        print("== replay %s exit=%d" % (tag, r.returncode), flush=True)
        print((r.stdout + r.stderr)[-600:], flush=True)
    finally:
        for e in engines:
            e.stop()
print("done", flush=True)
