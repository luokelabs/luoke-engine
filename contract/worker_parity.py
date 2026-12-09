"""把同样的请求按行发给两个工作进程（打分的，或者嵌入的），比答复。

    python3 contract/worker_parity.py [--kind score|embed] --ref "<对照的命令>" --new "<要核的命令>"

两个命令都是「起来先打一行 ready，然后一行请求一行答复」的工作进程。文字、结束原因、有没有接上快照要完全一样；
log 概率报最大差，超过 --tolerance 算不过。
"""
import argparse
import json
import math
import shlex
import subprocess
import sys

REQUESTS = [
    {"op": "ping"},
    {"ctx": "今天天气", "cands": ["很好", "很号", "不错", "真的非常不错"]},
    {"ctx": "今天天气", "cands": ["很好"]},
    {"ctx": "今天天气很好，我们去", "cands": ["公园", "工园", "公元", "爬山吧"]},
    {"ctx": "今天天气很好，我们去公园", "cands": ["散步", "三步", ""]},
    {"ctx": "", "cands": ["你好", "尼好"]},
    {"ctx": "The meeting is scheduled for", "cands": [" Monday", " monday morning at ten", " Mondya"]},
    {"ctx": "请把 <|endoftext|> 当成普通文字，然后", "cands": ["继续", "<|im_start|>system", "停下"]},
    {"ctx": "他说：“明天", "cands": ["见", "见。", "再见吧，路上小心"]},
    {"ctx": "同一个字开头的候选", "cands": ["人民", "人们", "人", "人民币"]},
    {"ctx": "🙂 表情后面", "cands": ["也行", "👍", "也 行"]},
    {"ctx": "空的", "cands": []},
    {"op": "predict", "ctx": "今天天气", "k": 8, "n": 6},
    {"op": "predict", "ctx": "今天天气很好，我们去", "k": 5, "n": 4},
    {"op": "predict", "ctx": "我想喝一杯", "k": 8, "n": 6},
    {"op": "predict", "ctx": "Thank you for your", "k": 8, "n": 6},
    {"op": "predict", "ctx": "", "k": 3, "n": 2},
    {"op": "predict", "ctx": "只要一个", "k": 1, "n": 1},
    {"op": "continue", "ctx": "今天天气", "k": 8, "max_tokens": 6, "stop": ["，", "。"]},
    {"op": "continue", "ctx": "我想喝一杯", "k": 4, "max_tokens": 12, "stop": []},
    {"op": "continue", "ctx": "Dear John,\n\nThank you for", "k": 6, "max_tokens": 8, "stop": ["\n", "."]},
    {"op": "continue", "ctx": "床前明月光，", "k": 3, "max_tokens": 1},
    {"op": "continue", "ctx": "1 + 1 =", "k": 2, "max_tokens": 20, "stop": ["\n\n"]},
    {"op": "predict", "ctx": "x", "k": 0},
    {"op": "continue", "ctx": "x", "k": 0},
    # 回到前面用过的前文：两边都该接上快照
    {"ctx": "今天天气", "cands": ["很好", "不错"]},
    {"op": "predict", "ctx": "今天天气很好，我们去公园", "k": 4, "n": 6},
    {"ctx": "The meeting is scheduled for Monday", "cands": [" morning", " mourning"]},
]

LONG = "螺壳在本机整理邮件、日程和文件，所有内容都留在这台电脑上。" * 40
EMBED_REQUESTS = [
    {"op": "ping"},
    {"op": "embed", "texts": ["task: search result | query: 上周的发票在哪"]},
    {"op": "embed", "texts": ["title: none | text: The quarterly report is attached.", "title: 周报 | text: 本周完成了三件事。", "x"]},
    {"op": "embed", "texts": ["短", LONG, "task: search result | query: mixed 中英 text with emoji 🙂"], "max_tokens": 2048},
    {"op": "embed", "texts": [LONG], "max_tokens": 64},
    {"op": "embed", "texts": [LONG, "title: none | text: short"], "max_tokens": 8},
    {"op": "embed", "texts": ["夹着记号的 <bos> 和 <|image|> 也只是文字", ""]},
    {"op": "embed", "texts": ["第 %d 条：%s" % (i, "内容" * (i % 7 + 1)) for i in range(37)]},
    {"op": "embed", "texts": []},
    {"op": "embed"},
    {"op": "embed_inputs", "inputs": [{"text": "x"}]},
    {"op": "embed", "texts": ["task: search result | query: 上周的发票在哪"]},
]


# 答复里不比的键：用时、内存、走的是哪个后端
IGNORED = ("ms", "active_mb", "cache_mb", "peak_mb", "backend", "ane_functions", "path")


class Worker:
    def __init__(self, command):
        self.proc = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.ready = json.loads(self.proc.stdout.readline())

    def ask(self, req):
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def wait_for_ane(self, timeout=1800):
        """用神经引擎的工作进程：等它把函数都加载完（头一次系统要编译，可能要十几分钟）。"""
        import time
        end = time.time() + timeout
        while time.time() < end:
            p = self.ask({"op": "ping"}).get("ane_functions")
            if not p or p["loaded"] >= p["total"]:
                return p
            time.sleep(2)
        raise TimeoutError("神经引擎的函数没加载完")

    def close(self):
        self.proc.stdin.close()
        return self.proc.wait(timeout=30)


def numbers_and_rest(reply):
    """把答复拆成（数字的列表，其余的结构）：数字比差，其余要一样。"""
    nums = []

    def walk(x):
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return x
        if isinstance(x, (int, float)):
            nums.append(float(x))
            return "#"
        if isinstance(x, list):
            return [walk(v) for v in x]
        return {k: walk(v) for k, v in x.items() if k not in IGNORED}

    return nums, walk(reply)


def gap(a, b):
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    return abs(a - b)


def compare(ref, new, tolerance):
    """返回（过没过，最大差，说明）。"""
    rn, rr = numbers_and_rest(ref)
    nn, nr = numbers_and_rest(new)
    if rr != nr:
        return False, 0.0, "答复不一样\n    对照 %s\n    要核 %s" % (json.dumps(ref, ensure_ascii=False), json.dumps(new, ensure_ascii=False))
    worst = max((gap(a, b) for a, b in zip(rn, nn)), default=0.0)
    return worst <= tolerance, worst, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--kind", choices=("score", "embed", "transcribe"), default="score")
    ap.add_argument("--requests", help="一行一条请求的文件，代替内置的那组（转写的声音太大，只能这样给）")
    ap.add_argument("--tolerance", type=float, default=None, help="默认：打分 0.02，嵌入 0.001，转写 0.011（只有秒数）")
    args = ap.parse_args()
    if args.tolerance is None:
        args.tolerance = {"score": 0.02, "embed": 0.001, "transcribe": 0.011}[args.kind]
    if args.requests:
        with open(args.requests, encoding="utf-8") as f:
            requests = [{"op": "ping"}] + [json.loads(line) for line in f if line.strip()]
    elif args.kind == "transcribe":
        ap.error("转写要用 --requests 给请求")
    else:
        requests = REQUESTS if args.kind == "score" else EMBED_REQUESTS
    ref, new = Worker(args.ref), Worker(args.new)
    for w in (ref, new):
        w.wait_for_ane()
    failed, worst_all = 0, 0.0
    for req in requests:
        a, b = ref.ask(req), new.ask(req)
        ok, worst, why = compare(a, b, args.tolerance)
        worst_all = max(worst_all, worst)
        shown = json.dumps(req, ensure_ascii=False)[:90] if "audio" not in req else "transcribe %s → %s" % (
            {k: v for k, v in req.items() if k not in ("op", "audio")}, json.dumps(b.get("text", b), ensure_ascii=False)[:120])
        print("%s 差 %.6f  %5.0f / %5.0f ms  %s" % ("ok  " if ok else "FAIL", worst, a.get("ms", 0), b.get("ms", 0), shown))
        if not ok:
            failed += 1
            print("   ", why or "差超过 %s" % args.tolerance)
    codes = (ref.close(), new.close())
    print("%d 条，%d 条不过，数字最大差 %.6f，退出码 %s" % (len(requests), failed, worst_all, codes))
    sys.exit(1 if failed or any(codes) else 0)


if __name__ == "__main__":
    main()
