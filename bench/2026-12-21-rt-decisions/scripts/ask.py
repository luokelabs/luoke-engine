"""把 questions.py 的请求一条一条交给一个引擎的 /v1/decisions，答复存成 JSON。

    LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> [LUOKE_DECIDE_DUMP=<目录>] \\
        python3 ask.py "<引擎的命令>" <输出.json> [引擎的其他参数 ...]

带 LUOKE_DECIDE_DUMP 时，装了探针的引擎把每道题的提示词 token 和答案位置的整行分数写到那个目录。
每条请求连着交两遍：第二遍从前缀缓存接上，两遍的答复都存（`again`），用来看接上和从头读是不是一样。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "contract"))
import harness  # noqa: E402
import questions  # noqa: E402


def main():
    engine_cmd, out = sys.argv[1], sys.argv[2]
    extra = sys.argv[3:]
    twice = os.environ.get("ASK_TWICE", "0") == "1"
    harness.BIN = engine_cmd
    e = harness.Engine(extra=extra)
    got, again = [], []
    try:
        e.wait_ready()
        assert e.load()[0] == 200
        for r in questions.requests():
            st, obj, _ = e.post("/v1/decisions", dict(r, model=harness.MODEL))
            assert st == 200, (st, obj)
            got.append(obj)
            if twice:
                st, obj, _ = e.post("/v1/decisions", dict(r, model=harness.MODEL))
                assert st == 200, (st, obj)
                again.append(obj)
    finally:
        log = [line for line in e.tail(600).splitlines() if line.startswith(("decide ", "load ")) or "decide" in line[:40]]
        e.stop()
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"engine": os.path.basename(engine_cmd), "extra": extra, "answers": got, "again": again,
                   "labels": questions.labels(), "engine_log": log}, f, ensure_ascii=False, indent=1)
    print("asked", sum(len(g["answers"]) for g in got), "questions ->", out)


if __name__ == "__main__":
    main()
