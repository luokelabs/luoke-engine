#!/usr/bin/env python3
"""第三方代码的清单和许可全文里共用的那几样：认许可（license_name）、抄文件头里的许可（header）、
找包里又带着的别人的许可文件（inside）、写两个文件（write）。打包时由 tools/rt_third_party.py 用，自己不单独跑。

写的两个文件：
  THIRD-PARTY-PACKAGES.txt   每行「名字 版本: 许可」（和主控出版时给 Python 包写的那份一个写法）；
                             包里又带着别人代码的，缩进列出那些许可文件
  THIRD-PARTY-LICENSES.txt   各包的许可全文（NOTICE、包里带的代码的许可和致谢一起）
只用标准库。
"""
from __future__ import annotations

import os

# 清单第一行的说明，由调用的脚本定（tools/rt_third_party.py）
HEADER = ""


def license_name(text: str) -> str | None:
    t = " ".join(line.strip().lstrip("/*").strip() for line in text.splitlines())     # 源码开头的注释也认
    t = " ".join(t.split())
    if "Apache License" in t and "Version 2.0" in t:
        return "Apache-2.0"
    if "Boost Software License" in t:                  # 它也有「Permission is hereby granted, free of charge」，要先认
        return "BSL-1.0"
    if "This software is provided 'as-is'" in t and "must not be misrepresented" in t:
        return "Zlib"
    if "Permission is hereby granted, free of charge" in t:
        return "MIT"
    if "Redistribution and use in source and binary forms" in t:
        return "BSD-3-Clause" if "Neither the name" in t else "BSD-2-Clause"
    return None


def header(path: str, anchor: str) -> str:
    """文件里带着 anchor 的那段注释，原样。"""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    at = next((i for i, line in enumerate(lines[:200]) if anchor in line), None)
    if at is None:
        raise ValueError(f"{path}：文件头里找不到「{anchor}」")
    if lines[at].lstrip().startswith("//"):
        a = b = at
        while a > 0 and lines[a - 1].lstrip().startswith("//"):
            a -= 1
        while b + 1 < len(lines) and lines[b + 1].lstrip().startswith("//"):
            b += 1
    else:
        a = next((i for i in range(at, -1, -1) if "/*" in lines[i]), None)
        b = next((i for i in range(at, len(lines)) if "*/" in lines[i]), None)
        if a is None or b is None:
            raise ValueError(f"{path}：「{anchor}」不在一段注释里")
    return "\n".join(lines[a:b + 1])


SKIP = ("test", "example", "docs", "node_modules", "benchmark", ".git")


def inside(root: str, top: str) -> list:
    """包自己又带着别人的代码（mlx-rt-sys 里的 MLX、mlx-c 这类）：子目录里的许可文件和致谢。"""
    out = []
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not any(k in d.lower() for k in SKIP))
        for n in sorted(names):
            full = os.path.join(base, n)
            upper = n.upper()
            if full == top or os.path.islink(full) or not upper.startswith(("LICENSE", "LICENCE", "COPYING", "ACKNOWLEDG")):
                continue
            if base == root and not upper.startswith("ACKNOWLEDG"):
                continue                                   # 顶层的另几份许可文件已经算在包自己头上
            with open(full, encoding="utf-8", errors="replace") as f:
                text = f.read()
            kind = "致谢" if upper.startswith("ACKNOWLEDG") else (license_name(text) or "见全文")
            out.append({"path": os.path.relpath(full, root), "license": kind, "text": text})
    return out


def write(rows: list, out: str) -> None:
    with open(os.path.join(out, "THIRD-PARTY-PACKAGES.txt"), "w", encoding="utf-8") as f:
        f.write(HEADER)
        for r in rows:
            note = f"（{r['note']}）" if r.get("note") else ""       # rt 的清单用：包里没带许可文件、全文是补的那些
            f.write(f"{r['name']} {r['version']}: {r['license']}{note}\n")
            for x in r["inside"]:
                f.write(f"  {r['name']}/{x['path']}: {x['license']}\n")
    with open(os.path.join(out, "THIRD-PARTY-LICENSES.txt"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write("=" * 78 + f"\n{r['name']} {r['version']} ({r['license']})\n{r['url']}\n" + "=" * 78 + "\n\n" + r["text"].rstrip() + "\n\n")
            if r["notice"].strip():
                f.write("-" * 30 + " NOTICE " + "-" * 30 + "\n\n" + r["notice"].rstrip() + "\n\n")
            for x in r["inside"]:
                f.write("-" * 20 + f" {r['name']}/{x['path']} ({x['license']}) " + "-" * 20 + "\n\n" + x["text"].rstrip() + "\n\n")
