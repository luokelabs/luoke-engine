"""长提示词的首字：oMLX、Python 对照版、螺壳引擎同时起着，轮流发。每条都是新的文字（开头换一个编号），前缀缓存帮不上；
max_tokens 1，三轮，取中位数。
    python3 long_prefill.py <contract 目录> <模型所在目录> <模型> <luoke-engine> "<python> <仓库>/luoke_engine/server.py" <omlx-cli>
和当时跑的那份只差在 Python 对照版的命令改成了参数。
"""
import json
import statistics
import sys
import time

sys.path.insert(0, sys.argv[1])
import harness  # noqa: E402

models, model, swift, python, omlx = sys.argv[2:7]
harness.MODELS, harness.MODEL = models, model


def start(cmd, extra=(), guard="0"):
    harness.BIN, harness.GUARD = cmd, guard
    e = harness.Engine(extra=list(extra))
    e.wait_ready(300)
    assert e.load()[0] == 200, cmd
    return e


engines = {}
try:
    engines["oMLX"] = start(omlx, ["--no-cache", "--no-hf-cache"], "128")
    engines["Python"] = start(python)
    engines["Swift"] = start(swift)
    filler = "螺壳在本机整理邮件、日程和文件，所有内容都留在这台电脑上。今天下午三点开会，讨论下一版的发布计划和评测结果。"
    sizes = {"1k": 30, "4k": 120, "16k": 480}
    rounds = 3
    out = {n: {k: [] for k in sizes} for n in engines}
    tokens = {}
    names = list(engines)
    serial = 0
    for r in range(rounds):
        for label, repeat in sizes.items():
            order = names[r % len(names):] + names[:r % len(names)]
            for n in order:
                serial += 1
                text = f"第 {serial} 份材料。" + filler * repeat + "\n\n用一个字回答：这份材料讲的是什么？"
                t0 = time.time()
                st, obj = engines[n].chat(messages=[{"role": "user", "content": text}], max_tokens=1)
                dt = time.time() - t0
                assert st == 200, (n, st, obj)
                out[n][label].append(dt)
                tokens[label] = obj.get("usage", {}).get("prompt_tokens")
    print(f"model {model}; prompt tokens: " + ", ".join(f"{k} = {tokens[k]}" for k in sizes))
    print("| | " + " | ".join(f"{k}" for k in sizes) + " |")
    print("|---|" + "---|" * len(sizes))
    for n in names:
        print(f"| {n} | " + " | ".join(f"{statistics.median(out[n][k]):.2f} s" for k in sizes) + " |")
    print("raw: " + json.dumps(out))
finally:
    for e in engines.values():
        e.stop()
