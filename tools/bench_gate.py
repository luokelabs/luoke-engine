#!/usr/bin/env python3
"""优化能不能进的门禁：luoke-bench 邮件分拣三套题的分数不下降。

    python3 tools/bench_gate.py --bench <luoke-bench 目录> --mail <luoke-mail 目录> \\
        --engine <luoke-engine 可执行文件> --models <模型目录的上一级> --model <模型目录名> \\
        --baseline <基线的 label> --label <这次的 label> [--release <上一个发布版的 label>] \\
        [--mail-commit <luoke-mail 的提交，目录不是 git 检出时给>] [-- 引擎 serve 的额外参数…]
    python3 tools/bench_gate.py --bench <luoke-bench 目录> --baseline <label> --label <label> [--release <label>] --compare-only

起引擎（只听回环、随机端口，用 contract/harness.py），对着它跑 luoke-bench 的 mail/run_triage.py 三套
（samples 发布题、real 108 道、rewrite 改写加少的类），结果存在 <bench>/mail/results/engine/triage/<套>/<label>.json，
再和基线那份比。不要求答复逐字相同，只看分数。

`--` 后面的参数原样给 serve，也记在结果的 run.notes.engine_args 里（要量不带草稿的：`-- --draft-tokens 0`，契约 §6）。
0.1.3 及以前的引擎默认不用草稿，那时 engine_args 是空的结果都是关着草稿跑的；之后的默认带草稿（16 个，加载时量每次带几个）。
拿以前不带草稿的结果当基线时，这一边要么也给 `-- --draft-tokens 0`，要么知道比的是「开草稿」这一项。

第一次出基线：--baseline 和 --label 写同一个名字跑一遍（自己和自己比，过），以后拿这个名字当 --baseline。
基线取「优化前的这个引擎」，每项优化只对自己负责。

判法：

  - 计分的发布题（basic + hard）全对的道数不能比基线少，action 对的道数也不能少。少了就是没过。
  - 观察题（三套各自的 watch）不硬卡。每套比基线少的超过 WATCH_SLACK 道，或者三套合计少的超过 WATCH_SLACK 道，
    是「要人看」：列出从对变错的题，人看过再放行。
  - 防累计：基线每次往前挪，每次少一点都能过。给了 --release 就再和上一个发布版的那份结果比，
    观察题三套合计少的超过 WATCH_SLACK_SINCE_RELEASE 道，同样是「要人看」。

留余量是因为换一种算的次序（批处理、草稿、分段）个别题会走另一条路，有多有少；同一个引擎连跑两遍是一样的。

比之前先查两份结果能不能比：题目版本（set_sha256）、模型、luoke-mail 的提交不一样，拒绝比；
机器不一样、或者哪一份没记 luoke-mail 的提交，提醒，接着比。

退出码：0 过；1 没过（计分题少了）；3 要人看（只有观察题超了余量）；4 两份结果不能比，或者找不到；2 是参数写错了。
输出里列出从对变错的题（计分题按 action 对不对，结果里逐题只记了这一项；观察题按全对），
另列判断字段（动作、分类、优先级、可疑、日期）和基线不同的封数、三套的用时，只供看，不卡。
跑出来的结果在 run.notes 里记着引擎可执行文件的 sha256 和 serve 的额外参数。
只用标准库。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

SETS = ("samples", "real", "rewrite")
WATCH_SLACK = 2                  # 和基线比：观察题每套、三套合计最多少这么多道，超了要人看
WATCH_SLACK_SINCE_RELEASE = 4    # 和上一个发布版比：观察题三套合计最多少这么多道，超了要人看。先试行
JUDGED = ("action", "category", "priority", "suspicious", "due_date")
PASS, FAIL, LOOK, INCOMPARABLE = 0, 1, 3, 4


def load(bench: str, label: str) -> dict:
    out = {}
    for s in SETS:
        for sub in ("engine/triage", "triage"):
            path = os.path.join(bench, "mail", "results", sub, s, label + ".json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    out[s] = json.load(f)
                break
        else:
            print(f"没有 {label} 的 {s} 结果")
            sys.exit(INCOMPARABLE)
    return out


def numbers(result: dict) -> dict:
    x = result["score"]
    return {"scored": x.get("basic", 0) + x.get("hard", 0), "scored_n": x.get("basic_n", 0) + x.get("hard_n", 0),
            "action": x.get("action", 0), "n": x.get("n", 0), "watch": x.get("watch", 0), "watch_n": x.get("watch_n", 0),
            "seconds": round(x.get("wall_seconds", 0))}


def mail_commit(result: dict) -> str:
    """luoke-mail 的提交：run_triage.py 在 luoke-mail 是 git 检出时记在 run.app.commit，不是时靠 --note app=… 记在 run.notes.app。"""
    run = result.get("run") or {}
    commit = (run.get("app") or {}).get("commit") or (run.get("notes") or {}).get("app") or ""
    return commit.rsplit("-", 1)[-1]


def machine(result: dict) -> str:
    m = result.get("machine") or {}
    return f"{m.get('cpu', '?')} {m.get('memory_gb', '?')} GB"


def engine_of(result: dict) -> str:
    run = result.get("run") or {}
    notes = run.get("notes") or {}
    version = ((run.get("engine") or {}).get("status") or {}).get("version")
    parts = [notes.get("engine") or (f"luoke-engine {version}" if version else (run.get("engine") or {}).get("server") or "?")]
    if notes.get("engine_sha256"):
        parts.append("sha256 " + notes["engine_sha256"])
    if notes.get("engine_args"):
        parts.append("参数 " + notes["engine_args"])
    return "，".join(parts)


def comparable(a: dict, b: dict, a_name: str, b_name: str) -> tuple[list, list]:
    """两份结果能不能比。返回（不能比的原因，提醒）。"""
    refuse, warn = [], []
    for s in SETS:
        x, y = a[s], b[s]
        if x.get("set_sha256") != y.get("set_sha256"):
            refuse.append(f"{s} 的题目版本不一样：{a_name} {str(x.get('set_sha256'))[:12]}，{b_name} {str(y.get('set_sha256'))[:12]}")
        if x.get("model") != y.get("model"):
            refuse.append(f"模型不一样：{a_name} {x.get('model')}，{b_name} {y.get('model')}")
        ca, cb = mail_commit(x), mail_commit(y)
        if ca and cb:
            if not (ca.startswith(cb) or cb.startswith(ca)):
                refuse.append(f"luoke-mail 的提交不一样：{a_name} {ca}，{b_name} {cb}")
        else:
            warn.append(f"{'、'.join(dict.fromkeys(n for n, c in ((a_name, ca), (b_name, cb)) if not c))} 没记 luoke-mail 的提交，核不了")
        if machine(x) != machine(y):
            warn.append(f"机器不一样：{a_name} {machine(x)}，{b_name} {machine(y)}。换机器本身会让个别题变")
    dedupe = lambda xs: list(dict.fromkeys(xs))
    return dedupe(refuse), dedupe(warn)


def turned_wrong(base: dict, new: dict) -> tuple[list, list]:
    """从对变错的题：（计分题里 action 从对变错的，观察题里从全对变不全对的）。
    早先的结果没逐题记是不是观察题，那时发布题那一套里 action 变错的都算在前一个里。"""
    old = {r["tag"]: r for r in base["results"]}
    scored = [r["tag"] for r in new["results"]      # real、rewrite 两套整套都是观察题（n 是 0）
              if base["score"].get("n") and not r.get("watch") and r["tag"] in old and old[r["tag"]].get("action_ok") and not r.get("action_ok")]
    was_wrong = set(base["score"].get("watch_wrong") or [])
    watch = [t for t in new["score"].get("watch_wrong") or [] if t not in was_wrong and t in old]
    return scored, watch


def compare(base: dict, new: dict, release: dict | None = None) -> tuple[int, list]:
    lines, failed, look, watch_delta = [], False, False, 0
    for s in SETS:
        b, n = numbers(base[s]), numbers(new[s])
        problems = []
        if n["scored"] < b["scored"]:
            problems.append(f"计分全对少了 {b['scored'] - n['scored']} 道（没过）")
            failed = True
        if n["action"] < b["action"]:
            problems.append(f"action 少了 {b['action'] - n['action']} 道（没过）")
            failed = True
        if n["watch"] < b["watch"] - WATCH_SLACK:
            problems.append(f"观察题少了 {b['watch'] - n['watch']} 道（余量 {WATCH_SLACK}，要人看）")
            look = True
        watch_delta += n["watch"] - b["watch"]
        old = {r["tag"]: r.get("triage") or {} for r in base[s]["results"]}
        judged = sum(1 for r in new[s]["results"] if r["tag"] in old and any((r.get("triage") or {}).get(k) != old[r["tag"]].get(k) for k in JUDGED))
        cell = lambda v: (f"计分 {v['scored']}/{v['scored_n']} action {v['action']}/{v['n']} " if v["n"] else "") + f"观察 {v['watch']}/{v['watch_n']}"
        lines.append(f"{s:8} 基线 {cell(b)}，{b['seconds']} 秒 | 这次 {cell(n)}，{n['seconds']} 秒 | 判断字段不同 {judged}/{len(new[s]['results'])} 封"
                     + ("" if not problems else "  ← " + "；".join(problems)))
        scored, watch = turned_wrong(base[s], new[s])
        if scored:
            lines.append(f"{'':8} 计分题 action 从对变错：{'、'.join(scored)}")
        if watch:
            lines.append(f"{'':8} 观察题从对变错：{'、'.join(watch)}")
    if watch_delta < -WATCH_SLACK:
        lines.append(f"三套观察题合计比基线少了 {-watch_delta} 道（余量 {WATCH_SLACK}，要人看）")
        look = True
    if release is not None:
        since = sum(numbers(new[s])["watch"] - numbers(release[s])["watch"] for s in SETS)
        over = since < -WATCH_SLACK_SINCE_RELEASE
        lines.append(f"和上一个发布版比：三套观察题合计 {since:+d} 道（最多少 {WATCH_SLACK_SINCE_RELEASE}）" + ("，要人看" if over else ""))
        if over:
            look = True
            for s in SETS:
                watch = turned_wrong(release[s], new[s])[1]
                if watch:
                    lines.append(f"{s:8} 发布版以来观察题从对变错：{'、'.join(watch)}")
    return (FAIL if failed else LOOK if look else PASS), lines


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(a, extra: list) -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "contract"))
    os.environ.update(LUOKE_ENGINE_BIN=a.engine, LUOKE_ENGINE_MODELS=a.models, LUOKE_ENGINE_MODEL=a.model)
    import harness
    e = harness.Engine(extra=extra)
    try:
        e.wait_ready(300)
        assert e.load()[0] == 200, "模型没加载上"
        env = dict(os.environ, LUOKE_MAIL=a.mail, LUOKE_API_KEY=e.key)
        notes = ["--note", "engine_sha256=" + file_sha256(a.engine), "--note", "engine_args=" + " ".join(extra)]
        if a.mail_commit:
            notes += ["--note", "app=luoke-mail-" + a.mail_commit]
        for s in SETS:
            t = time.time()
            r = subprocess.run([sys.executable, os.path.join(a.bench, "mail", "run_triage.py"), "--base-url", f"http://127.0.0.1:{e.port}/v1",
                                "--model", a.model, "--label", a.label, "--set", s, "--out", os.path.join(a.bench, "mail", "results", "engine", "triage"),
                                "--warmup", *notes], env=env, capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"{s} 没跑成：{(r.stdout + r.stderr)[-300:]}")
            print(f"{s} 跑完，{time.time() - t:.0f} 秒", flush=True)
    finally:
        e.stop()


def main() -> None:
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--release", help="上一个发布版那份结果的 label；给了就加一道防累计的比较")
    ap.add_argument("--mail-commit", help="luoke-mail 目录不是 git 检出时，它是哪个提交（是检出的话 run_triage.py 自己记）")
    ap.add_argument("--compare-only", action="store_true")
    for name in ("mail", "engine", "models", "model"):
        ap.add_argument("--" + name)
    a = ap.parse_args(argv)
    if not a.compare_only:
        missing = [n for n in ("mail", "engine", "models", "model") if not getattr(a, n)]
        if missing:
            ap.error("缺 " + "、".join("--" + n for n in missing))
        run(a, extra)
    base, new = load(a.bench, a.baseline), load(a.bench, a.label)
    release = load(a.bench, a.release) if a.release else None
    refuse, warn = comparable(base, new, a.baseline, a.label)
    if release is not None:
        more = comparable(release, new, a.release, a.label)
        refuse, warn = refuse + more[0], warn + [w for w in more[1] if w not in warn]
    if refuse:
        print("\n".join(refuse))
        print("门禁：这两份结果不能比")
        sys.exit(INCOMPARABLE)
    for w in warn:
        print("提醒：" + w)
    print(f"引擎：基线 {engine_of(base['samples'])} | 这次 {engine_of(new['samples'])}")
    status, lines = compare(base, new, release)
    print("\n".join(lines))
    print("门禁：" + {PASS: "过", FAIL: "没过", LOOK: "要人看（观察题超了余量，看过上面列的题再放行）"}[status])
    sys.exit(status)


if __name__ == "__main__":
    main()
