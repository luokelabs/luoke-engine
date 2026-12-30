#!/usr/bin/env python3
"""起一个引擎、加载模型，打印 `/v1/status` 里这个模型的那一项和加载用时（加载时量出来的 `batch_limit`、`draft_pass_ms`，#601）。

    status.py --engine <luoke-engine> --models <目录> --model <模型> --label <名字> [--serve-args "..."]"""
import argparse
import json

from common import Engine, version


def main():
    p = argparse.ArgumentParser()
    for name in ("engine", "models", "model", "label"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--serve-args", default="")
    a = p.parse_args()
    e = Engine(a.engine, a.models, a.model, a.serve_args)
    try:
        e.start()
        st, obj = e.call("GET", "/v1/status")
        print(json.dumps({"label": a.label, "serve_args": a.serve_args, "engine_version": version(a.engine), "load_seconds": e.load_seconds,
                          "models": obj.get("models") if st == 200 else obj}, ensure_ascii=False), flush=True)
    finally:
        e.stop()


if __name__ == "__main__":
    main()
