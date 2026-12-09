#!/usr/bin/env python3
"""打引擎包 LuokeEngine.app（顶层 ADR 0020）：Python、依赖、luoke_engine 的代码，都钉死。

注意：这是 Python 对照版（luoke_engine/）的打包脚本，留着参考，不是这个仓库发的包。
  - 这个仓库发的是 Swift 版：tools/package.sh 打，.github/workflows/release.yml 出 release。这里没有东西调用这个脚本打 .app。
  - 打出来的 .app 和 Swift 版同一个 bundle id（ai.luoke.engine）、同一个名字，最低系统却是 15.0（Swift 版是 14.0）：
    两个别放在同一处，也别拿这个顶替发的包。
  - 下面说的 release.py、ADR 0020 不在这个仓库里。
  - 还在用的是 --lock：luoke_engine/requirements.lock 由它生成。

    python3 tools/build_engine.py --version 0.1.0 --out <目录>     打一份没签名的 .app（签名公证在 release.py --stage engine）
    python3 tools/build_engine.py --lock                          按 luoke_engine/requirements.in 重新生成 requirements.lock

- Python 来自 python-build-standalone，下载后按 PBS_SHA256 核对。
- 依赖是白名单（requirements.in），全部不带依赖、按 requirements.lock 的哈希装：换了包这里就停，上游多声明的依赖也进不来。
- 打分、嵌入、联想这些工作进程也用这份运行环境（配方 engine.python / engine.site）。
- 主程序是一行 sh：exec 包里的 python。-B：包是签过名的，不能在里面写 .pyc（打包时已经编译好）。
"""
import argparse
import hashlib
import json
import os
import plistlib
import shutil
import stat
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_SRC = os.path.join(ROOT, "luoke_engine")
CACHE = os.path.join(ROOT, "build.noindex", "engine-cache")
PBS_TAG = "20261026"
PBS_FILE = "cpython-3.11.18+20261026-aarch64-apple-darwin-install_only_stripped.tar.gz"
PBS_SHA256 = "f3e1cd83a7f1d70e58b0d69102c18bd6867d2f973068dc5cbfd5822e445c66df"
PBS_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_TAG}/{PBS_FILE.replace('+', '%2B')}"
BUNDLE_ID = "ai.luoke.engine"
PY = "3.11"
ENGINE_FILES = ("server.py", "messages.py", "torch_stub.py")
# 用不上的：省包大小，也少签几百个文件
PRUNE_DIRS = ("include", "share", "lib/tcl8.6", "lib/tk8.6", "lib/tcl9.0", "lib/tk9.0", f"lib/python{PY}/idlelib", f"lib/python{PY}/tkinter",
              f"lib/python{PY}/test", f"lib/python{PY}/ensurepip", f"lib/python{PY}/lib2to3", f"lib/python{PY}/turtledemo")


def run(cmd: list, **kw) -> None:
    print("$ " + " ".join(cmd[:6]) + (" …" if len(cmd) > 6 else ""), flush=True)
    subprocess.run(cmd, check=True, **kw)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def source_hash() -> str:
    """引擎包的内容由这些决定：代码、依赖锁、Python。评测和沿用打好的包都按它判断是不是同一份"""
    h = hashlib.sha256((PBS_SHA256 + "\n").encode())
    for f in ENGINE_FILES + ("requirements.lock",):
        with open(os.path.join(ENGINE_SRC, f), "rb") as fp:
            h.update(fp.read())
    return h.hexdigest()


def python_tarball() -> str:
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, PBS_FILE)
    if not os.path.exists(p) or sha256(p) != PBS_SHA256:
        print("下载 " + PBS_URL, flush=True)
        urllib.request.urlretrieve(PBS_URL, p + ".part")
        os.replace(p + ".part", p)
    got = sha256(p)
    if got != PBS_SHA256:
        os.remove(p)
        sys.exit(f"Python 的哈希不对：{got}")
    return p


def unpack_python(dest: str) -> str:
    """解到 dest，返回里面的 python。tar 里顶层是 python/"""
    os.makedirs(dest, exist_ok=True)
    run(["/usr/bin/tar", "-xzf", python_tarball(), "-C", dest])
    return os.path.join(dest, "python", "bin", f"python{PY}")


def lock() -> None:
    work = os.path.join(CACHE, "lock")
    shutil.rmtree(work, ignore_errors=True)
    py = unpack_python(work)
    report = os.path.join(work, "report.json")
    run([py, "-m", "pip", "install", "-q", "--dry-run", "--ignore-installed", "--no-deps", "--only-binary", ":all:", "--report", report,
         "-r", os.path.join(ENGINE_SRC, "requirements.in")])
    with open(report, encoding="utf-8") as f:
        rows = [f"{it['metadata']['name']}=={it['metadata']['version']} --hash=sha256:{it['download_info']['archive_info']['hashes']['sha256']}"
                for it in json.load(f)["install"]]
    with open(os.path.join(ENGINE_SRC, "requirements.lock"), "w", encoding="utf-8") as f:
        f.write("# tools/build_engine.py --lock 生成，别手改\n" + "\n".join(sorted(rows, key=str.lower)) + "\n")
    print(f"锁了 {len(rows)} 个包")


def prune(py_root: str) -> None:
    for d in PRUNE_DIRS:
        shutil.rmtree(os.path.join(py_root, d), ignore_errors=True)
    site = os.path.join(py_root, "lib", f"python{PY}", "site-packages")
    for name in os.listdir(site):
        if name in ("pip", "setuptools", "wheel") or name.startswith(("pip-", "setuptools-", "wheel-")):
            shutil.rmtree(os.path.join(site, name), ignore_errors=True)
    for base, dirs, files in os.walk(py_root):
        for d in list(dirs):
            if d in ("__pycache__", "tests", "test") and "site-packages" in base:
                shutil.rmtree(os.path.join(base, d), ignore_errors=True)
                dirs.remove(d)
        for f in files:
            if f.endswith((".a", ".h", ".hpp", ".pyi")):
                os.remove(os.path.join(base, f))
    bin_dir = os.path.join(py_root, "bin")
    for f in os.listdir(bin_dir):
        if f != f"python{PY}":
            os.remove(os.path.join(bin_dir, f))


def build(version: str, out: str) -> str:
    app = os.path.join(out, "LuokeEngine.app")
    shutil.rmtree(app, ignore_errors=True)
    res = os.path.join(app, "Contents", "Resources")
    macos = os.path.join(app, "Contents", "MacOS")
    os.makedirs(macos)
    py = unpack_python(res)
    run([py, "-m", "pip", "install", "-q", "--no-deps", "--require-hashes", "--only-binary", ":all:", "--no-compile", "--no-warn-script-location",
         "-r", os.path.join(ENGINE_SRC, "requirements.lock")])
    prune(os.path.join(res, "python"))
    eng = os.path.join(res, "engine")
    os.makedirs(eng)
    for f in ENGINE_FILES:
        shutil.copy2(os.path.join(ENGINE_SRC, f), eng)
    run([py, "-m", "compileall", "-q", "-j", "0", os.path.join(res, "python", "lib", f"python{PY}"), eng])
    main = os.path.join(macos, "luoke-engine")
    with open(main, "w", encoding="utf-8") as f:
        f.write('#!/bin/sh\nd=$(cd "$(dirname "$0")/.." && pwd)\n'
                f'exec "$d/Resources/python/bin/python{PY}" -I -B "$d/Resources/engine/server.py" "$@"\n')
    os.chmod(main, os.stat(main).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    with open(os.path.join(app, "Contents", "Info.plist"), "wb") as f:
        plistlib.dump({"CFBundleIdentifier": BUNDLE_ID, "CFBundleName": "LuokeEngine", "CFBundleExecutable": "luoke-engine", "CFBundlePackageType": "APPL",
                       "CFBundleShortVersionString": version, "CFBundleVersion": version, "LSBackgroundOnly": True, "LSMinimumSystemVersion": "15.0"}, f)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--version")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.lock:
        return lock()
    if not a.version or not a.out:
        ap.error("要 --version 和 --out")
    print(build(a.version, a.out))


if __name__ == "__main__":
    main()
