"""把同样的请求按行发给两个工作进程（打分的、嵌入的、转写的），比答复。

    python3 contract/worker_parity.py [--kind score|embed|transcribe] [--mode same|cross] --ref "<对照的命令>" --new "<要核的命令>"

两个命令都是「起来先打一行 ready，然后一行请求一行答复」的工作进程。过了退出码 0，不过 1。两种判法：

--mode same（默认）  同一个实现和它自己比（起两次、换了构建、换了参数）。文字、结束原因、有没有接上快照要完全一样；
    数字报最大差，超过 --tolerance 算不过（默认：打分 0.02，嵌入 0.001，转写 0.011）。

--mode cross  两个实现之间比。半精度（bfloat16）的检查点上，两个实现前向的形状不一样，末位的舍入就不一样：打分的
    log 概率落在 0.0625 一格的格子上，翻一格就超过 0.02；嵌入的向量各维差到千分之二。这时判的是：
    打分  `hit` 要一样。
          数字：一个数的差除以它那段文字字数的平方根（候选的分数是各 token 的 log 概率之和，各 token 各自舍入，差按
          token 数的平方根涨；脚本不分词，拿字数当 token 数），每个数不超过 --token-gap，全部数字平均不超过 --mean-gap。
          先后：两个候选换了先后的，对照那边两个分数要差不到 --tie-gap（并列）。
          联想、续写：各支按头一个 token 对上，对上的比头一个 token 的数，文字一样的再比后面的数。只有一边取到的开头，
          它的 log 概率不能比另一边取到的最低那个高出 --tie-gap；续写走岔的地方，两边选的 token 的 log 概率要差不到
          --tie-gap，走岔以后的不比。
    嵌入  出错的条目、没有向量的条目要一样；每条向量和对照的余弦不低于 --cosine，各维最大差不超过 --vector-gap。
          JPEG 图片另一档（--jpeg-cosine、--jpeg-vector-gap）：两个实现用的 JPEG 解码器不同，读出来的像素就不一样。
    转写、ping、出错的答复  和 same 一样。
    默认的门槛和它们的依据在 bench/2026-12-22-rt-parity-modes/README.md。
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


# 两个实现之间（--mode cross）的门槛。依据见 bench/2026-12-22-rt-parity-modes/README.md
CROSS = {
    "token_gap": 0.375,         # 打分：一个数的差 ÷ √字数，最大
    "mean_gap": 0.125,          # 打分：上面这个量在全部数字上的平均
    "tie_gap": 0.375,           # 打分：差不到这么多的两个数算并列（先后可以换、取前 k 个时可以一边有一边没有、贪心可以走岔）
    "cosine": 0.9995,           # 嵌入：和对照的余弦下限
    "vector_gap": 0.005,        # 嵌入：向量各维的最大差
    "jpeg_cosine": 0.995,       # 嵌入：JPEG 图片的余弦下限
    "jpeg_vector_gap": 0.02,    # 嵌入：JPEG 图片各维的最大差
}
STRICT = {"score": 0.02, "embed": 0.001, "transcribe": 0.011}


def swapped(a, b):
    """两边先后相反的每一对：（i, j, 对照那边两个数的差）。"""
    out = []
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            sa = (a[i] > a[j]) - (a[i] < a[j])
            sb = (b[i] > b[j]) - (b[i] < b[j])
            if sa * sb < 0:
                out.append((i, j, abs(a[i] - a[j])))
    return out


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if a == b else 0.0
    return dot / (na * nb)


def entry_kinds(request, count):
    """这条请求的每条向量是哪一种输入：文字、PNG、JPEG、图片（别的格式）、声音。"""
    if request.get("op") != "embed_inputs":
        return ["文字"] * count
    kinds = []
    for entry in request.get("inputs") or []:
        if not isinstance(entry, dict):
            kinds.append("?")
        elif "text" in entry:
            kinds.append("文字")
        elif "image" in entry:
            head = entry["image"][:8] if isinstance(entry["image"], str) else ""
            kinds.append("JPEG" if head.startswith("/9j/") else "PNG" if head.startswith("iVBORw0K") else "图片")
        elif "audio" in entry:
            kinds.append("声音")
        else:
            kinds.append("?")
    return kinds + ["?"] * (count - len(kinds))


class Cross:
    """两个实现之间的判法：一条一条判，最后再看全部数字的平均差。"""

    HANDLED = ("lp", "cont", "branches", "vectors", "errors", "hit")

    def __init__(self, limits, strict_tolerance):
        self.limits, self.strict_tolerance = limits, strict_tolerance
        self.raw, self.per_token = [], []       # 打分：比过的每个数的差、差 ÷ √字数
        self.hits = [0, 0]                      # hit 一样的条数、带 hit 的条数
        self.orders = [0, 0]                    # 候选先后完全一样的条数、打分的条数
        self.ties = 0                           # 算并列放过的：换了先后的对数 + 只有一边有的开头
        self.branches = [0, 0]                  # 走岔的支数、两边对上的支数
        self.vectors = {}                       # 哪一种输入 → [(余弦, 各维最大差)]

    def number(self, a, b, chars, what, fails):
        d = gap(a, b)
        if math.isnan(d) or math.isinf(d):
            fails.append("%s：%s / %s" % (what, a, b))
            return
        per = d / math.sqrt(max(1, chars))
        self.raw.append(d)
        self.per_token.append(per)
        if per > self.limits["token_gap"]:
            fails.append("%s 差 %.4f（÷√字数 %.4f，超过 %s）" % (what, d, per, self.limits["token_gap"]))

    def order(self, a, b, names, fails, notes):
        """a、b 是两边同一批东西的分数：换了先后的，对照那边要是并列。返回有没有换先后的。"""
        pairs = swapped(a, b)
        for i, j, d in pairs:
            if d > self.limits["tie_gap"]:
                fails.append("%s 和 %s 的先后不一样，对照那边差 %.4f（超过 %s，不是并列）" % (names[i], names[j], d, self.limits["tie_gap"]))
            else:
                self.ties += 1
                notes.append("%s 和 %s 换了先后（对照那边只差 %.4f，算并列）" % (names[i], names[j], d))
        return bool(pairs)

    def only_one_side(self, side, name, lp, other, fails, notes):
        """取前 k 个开头时只有一边取到的那个：它的 log 概率不能比另一边取到的最低那个高出一个并列。"""
        if not other:
            return
        over = lp - min(other)
        if over > self.limits["tie_gap"]:
            fails.append("只有%s有开头「%s」（%.4f），比另一边取到的最低的高 %.4f（超过 %s）" % (side, name, lp, over, self.limits["tie_gap"]))
        else:
            self.ties += 1
            notes.append("只有%s有开头「%s」（和另一边取到的最低的并列）" % (side, name))

    def cands(self, request, ref, new, fails, notes):
        a, b = ref["lp"], new["lp"]
        if len(a) != len(b):
            fails.append("分数的个数不一样（%d / %d）" % (len(a), len(b)))
            return
        texts = request.get("cands") or []
        names = ["候选 %d" % i for i in range(len(a))]
        before = len(fails)
        for i, (x, y) in enumerate(zip(a, b)):
            self.number(x, y, len(texts[i]) if i < len(texts) and isinstance(texts[i], str) else 1, names[i], fails)
        if a and len(fails) == before:
            self.orders[1] += 1
            self.orders[0] += not self.order(a, b, names, fails, notes)
        elif a:
            self.orders[1] += 1

    def cont(self, ref, new, fails, notes):
        a = {e[2]: e for e in ref["cont"]}
        b = {e[2]: e for e in new["cont"]}
        same = []
        for first in a:
            if first not in b:
                self.only_one_side("对照", first, a[first][3], [e[3] for e in b.values()], fails, notes)
                continue
            x, y = a[first], b[first]
            self.branches[1] += 1
            self.number(x[3], y[3], 1, "开头「%s」" % first, fails)
            if x[0] == y[0]:
                self.number(x[1], y[1], len(x[0]), "「%s」的总分" % x[0], fails)
                same.append(first)
            else:
                self.branches[0] += 1
                notes.append("开头「%s」后面走岔了（「%s」/「%s」），总分不比" % (first, x[0], y[0]))
        for first in b:
            if first not in a:
                self.only_one_side("要核的", first, b[first][3], [e[3] for e in a.values()], fails, notes)
        self.order([a[k][1] for k in same], [b[k][1] for k in same], ["「%s」" % a[k][0] for k in same], fails, notes)

    def continued(self, ref, new, fails, notes):
        def keyed(reply):
            return {(br["tokens"][0]["text"] if br["tokens"] else None): br for br in reply["branches"]}

        def first_lp(br):
            return br["tokens"][0]["logprob"] if br["tokens"] else 0.0

        a, b = keyed(ref), keyed(new)
        same = []
        for first in a:
            if first not in b:
                self.only_one_side("对照", first, first_lp(a[first]), [first_lp(v) for v in b.values()], fails, notes)
                continue
            same.append(first)
            self.branches[1] += 1
            x, y = a[first]["tokens"], b[first]["tokens"]
            n = 0
            while n < min(len(x), len(y)) and x[n]["text"] == y[n]["text"]:
                self.number(x[n]["logprob"], y[n]["logprob"], 1, "「%s」那一支第 %d 个 token" % (first, n), fails)
                n += 1
            if n == len(x) == len(y):
                if a[first]["finish"] != b[first]["finish"]:
                    fails.append("「%s」那一支文字一样，结束原因不一样（%s / %s）" % (first, a[first]["finish"], b[first]["finish"]))
                continue
            self.branches[0] += 1
            if n < len(x) and n < len(y):
                d = gap(x[n]["logprob"], y[n]["logprob"])
                if not d <= self.limits["tie_gap"]:
                    fails.append("「%s」那一支第 %d 个 token 走岔（「%s」/「%s」），两边选的 log 概率差 %.4f（超过 %s，不是并列）"
                                 % (first, n, x[n]["text"], y[n]["text"], d, self.limits["tie_gap"]))
                else:
                    notes.append("「%s」那一支第 %d 个 token 走岔（「%s」/「%s」，log 概率只差 %.4f），后面不比" % (first, n, x[n]["text"], y[n]["text"], d))
            else:
                notes.append("「%s」那一支一边在第 %d 个 token 停了（%s / %s），后面不比" % (first, n, a[first]["finish"], b[first]["finish"]))
        for first in b:
            if first not in a:
                self.only_one_side("要核的", first, first_lp(b[first]), [first_lp(v) for v in a.values()], fails, notes)
        self.order([first_lp(a[k]) for k in same], [first_lp(b[k]) for k in same], ["开头「%s」" % k for k in same], fails, notes)

    def embedded(self, request, ref, new, fails):
        a, b = ref["vectors"], new["vectors"]
        if ref.get("errors") != new.get("errors"):
            fails.append("出错的条目不一样：%s / %s" % (ref.get("errors"), new.get("errors")))
        if len(a) != len(b):
            fails.append("向量的条数不一样（%d / %d）" % (len(a), len(b)))
            return 0.0
        worst_all = 0.0
        for i, (x, y, kind) in enumerate(zip(a, b, entry_kinds(request, len(a)))):
            if x is None or y is None:
                if x is not y:
                    fails.append("第 %d 条（%s）只有一边给了向量" % (i, kind))
                continue
            if len(x) != len(y):
                fails.append("第 %d 条（%s）向量的长度不一样" % (i, kind))
                continue
            cos, worst = cosine(x, y), max((gap(p, q) for p, q in zip(x, y)), default=0.0)
            self.vectors.setdefault(kind, []).append((cos, worst))
            worst_all = max(worst_all, worst)
            floor, cap = ((self.limits["jpeg_cosine"], self.limits["jpeg_vector_gap"]) if kind == "JPEG"
                          else (self.limits["cosine"], self.limits["vector_gap"]))
            if not (cos >= floor and worst <= cap):
                fails.append("第 %d 条（%s）余弦 %.6f、各维最大差 %.6f，要余弦不低于 %s、最大差不超过 %s" % (i, kind, cos, worst, floor, cap))
        return worst_all

    def judge(self, request, ref, new):
        """返回（过没过，这一条里数字的最大差，说明）。"""
        fails, notes = [], []
        which = next((k for k in ("lp", "cont", "branches", "vectors") if k in ref and k in new), None)
        if which is None:       # ping、出错的答复、转写、不认识的：照同一个实现的判法
            return compare(ref, new, self.strict_tolerance)
        if "hit" in ref or "hit" in new:
            self.hits[1] += 1
            if ref.get("hit") == new.get("hit"):
                self.hits[0] += 1
            else:
                fails.append("hit 不一样（%s / %s）" % (ref.get("hit"), new.get("hit")))
        rest_a = {k: v for k, v in ref.items() if k not in self.HANDLED}
        rest_b = {k: v for k, v in new.items() if k not in self.HANDLED}
        if not compare(rest_a, rest_b, 0.0)[0]:
            fails.append("答复里别的键不一样：%s / %s" % (json.dumps(numbers_and_rest(rest_a)[1], ensure_ascii=False),
                                                 json.dumps(numbers_and_rest(rest_b)[1], ensure_ascii=False)))
        seen = len(self.raw)
        worst = 0.0
        try:
            if which == "lp":
                self.cands(request, ref, new, fails, notes)
            elif which == "cont":
                self.cont(ref, new, fails, notes)
            elif which == "branches":
                self.continued(ref, new, fails, notes)
            else:
                worst = self.embedded(request, ref, new, fails)
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            fails.append("答复的样子不认识（%s）" % type(e).__name__)
        worst = max([worst] + self.raw[seen:])
        return not fails, worst, "\n    ".join(fails + ["（%s）" % n for n in notes])

    def summary(self):
        """返回（各行，整体不过的原因）。"""
        lines, fails = [], []
        if self.raw:
            mean = sum(self.per_token) / len(self.per_token)
            lines.append("打分：比了 %d 个数，差最大 %.4f、平均 %.4f；÷√字数以后最大 %.4f（要不超过 %s）、平均 %.4f（要不超过 %s）"
                         % (len(self.raw), max(self.raw), sum(self.raw) / len(self.raw), max(self.per_token), self.limits["token_gap"],
                            mean, self.limits["mean_gap"]))
            if mean > self.limits["mean_gap"]:
                fails.append("全部数字 ÷√字数 的平均差 %.4f，超过 %s" % (mean, self.limits["mean_gap"]))
        if self.hits[1]:
            lines.append("hit 一样的 %d / %d（要全一样）；候选先后完全一样的 %d / %d；联想、续写对上的 %d 支里走岔 %d 支；算并列放过的 %d 处（差不到 %s）"
                         % (self.hits[0], self.hits[1], self.orders[0], self.orders[1], self.branches[1], self.branches[0], self.ties,
                            self.limits["tie_gap"]))
        for kind, got in sorted(self.vectors.items()):
            floor, cap = ((self.limits["jpeg_cosine"], self.limits["jpeg_vector_gap"]) if kind == "JPEG"
                          else (self.limits["cosine"], self.limits["vector_gap"]))
            lines.append("嵌入 %s：%d 条向量，余弦最小 %.6f（要不低于 %s），各维最大差 %.6f（要不超过 %s）"
                         % (kind, len(got), min(c for c, _ in got), floor, max(w for _, w in got), cap))
        return lines, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--kind", choices=("score", "embed", "transcribe"), default="score")
    ap.add_argument("--mode", choices=("same", "cross"), default="same",
                    help="same：同一个实现和它自己比，数字的差不超过 --tolerance；cross：两个实现之间比（见文件开头）")
    ap.add_argument("--requests", help="一行一条请求的文件，代替内置的那组（转写的声音太大，只能这样给）")
    ap.add_argument("--tolerance", type=float, default=None, help="same 用。默认：打分 0.02，嵌入 0.001，转写 0.011（只有秒数）")
    for name, value in CROSS.items():
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=value, help="cross 用，默认 %(default)s")
    args = ap.parse_args()
    if args.mode == "cross" and args.tolerance is not None:
        ap.error("--tolerance 是 --mode same 用的")
    if args.tolerance is None:
        args.tolerance = STRICT[args.kind]
    if args.requests:
        with open(args.requests, encoding="utf-8") as f:
            requests = [{"op": "ping"}] + [json.loads(line) for line in f if line.strip()]
    elif args.kind == "transcribe":
        ap.error("转写要用 --requests 给请求")
    else:
        requests = REQUESTS if args.kind == "score" else EMBED_REQUESTS
    cross = Cross({name: getattr(args, name) for name in CROSS}, STRICT[args.kind]) if args.mode == "cross" else None
    ref, new = Worker(args.ref), Worker(args.new)
    for w in (ref, new):
        w.wait_for_ane()
    failed, worst_all = 0, 0.0
    for req in requests:
        a, b = ref.ask(req), new.ask(req)
        ok, worst, why = cross.judge(req, a, b) if cross else compare(a, b, args.tolerance)
        worst_all = max(worst_all, worst)
        shown = json.dumps(req, ensure_ascii=False)[:90] if "audio" not in req else "transcribe %s → %s" % (
            {k: v for k, v in req.items() if k not in ("op", "audio")}, json.dumps(b.get("text", b), ensure_ascii=False)[:120])
        print("%s 差 %.6f  %5.0f / %5.0f ms  %s" % ("ok  " if ok else "FAIL", worst, a.get("ms", 0), b.get("ms", 0), shown))
        if not ok:
            failed += 1
            print("   ", why or "差超过 %s" % args.tolerance)
        elif why:
            print("   ", why)
    codes = (ref.close(), new.close())
    overall = []
    if cross:
        lines, overall = cross.summary()
        for line in lines:
            print(line)
        for line in overall:
            print("不过：" + line)
    print("%s：%d 条，%d 条不过，数字最大差 %.6f，退出码 %s" % (
        "两个实现之间（cross）" if cross else "同一个实现（same，容差 %s）" % args.tolerance, len(requests), failed, worst_all, codes))
    sys.exit(1 if failed or overall or any(codes) else 0)


if __name__ == "__main__":
    main()
