"""读概率（/v1/decisions）：引擎答的概率对不对。三种比法，请求都是合成的。

    export LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型>
    python3 contract/decide_parity.py self "<引擎的命令>"
    python3 contract/decide_parity.py reference "<引擎的命令>" [--reference <参照.json>] [--clear-margin 5.0]
    python3 contract/decide_parity.py exact "<引擎的命令>" "<带 mlx-lm 的 python>"

self       同一个实现和它自己比，概率差超过 0.001 算不过：每条请求连着交两遍（第二遍从前缀缓存接上），引擎再起一次重交一遍
           （从头读）。管的是读提示词、留状态、取选项 token 这些地方有没有错。
reference  和 float32 的参照做统计比较，给两个实现之间用。半精度（bfloat16）下答案位置的分数落在 0.0625 一格的格子上，
           两个实现、两种切法之间概率能差 0.1 到 0.2，逐题比概率没有意义。判的是：
             1. 每条请求的提示词 token 数和参照一样；
             2. 首选和参照一样。参照自己领先不到 --clear-margin 的题（是否题看「是」对「否」的对数几率，选择题看头两个选项的
                log 概率差）只报不判：那里换一组舍入就可能翻；
             3. 是否题上「是」对「否」的对数几率减参照的，同一道题配几封差不多的邮件算一道，要不少于 13 道不同的题：
                均值的绝对值不超过 3 × 2.15 / √题数（17 道题是 1.56），标准差不超过 3.2。
           门槛怎么来的见 bench/2026-12-22-rt-parity-modes/README.md。参照默认读 contract/decide_reference/<模型>.json
           （从哪来的写在文件里的 source）。
exact      原来的比法：和 tools/decide_reference.py（mlx-lm，切法和引擎一样）逐题比概率，差超过 0.001 算不过。
           只对 mlx-lm 认的模型、切法和它一样的实现有意义。不写比法、直接给两个参数时也是这一种。

过了退出码 0，不过 1。LUOKE_ENGINE_SERVE_ARGS 是给引擎的 serve 多带的参数。
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402


def mail(i):
    return [{"role": "system", "content": harness.SYSTEM},
            {"role": "user", "content": f"发件人 user{i}@example.com，主题「合成邮件 {i}」，正文：会议改到周{'一二三四五'[i % 5]}下午 {i % 5 + 1} 点，请在 11 月 {i + 3} 日前回复是否参加。"}]


QUESTIONS = [
    {"id": "action", "question": "这封邮件怎么处理？", "options": [{"id": "reply", "text": "需要回复"}, {"id": "schedule", "text": "记到日程里"},
                                                           {"id": "follow_up", "text": "以后跟进"}, {"id": "archive", "text": "看过归档"}, {"id": "ignore", "text": "不用管"}]},
    {"id": "priority", "question": "这封邮件有多急？", "options": [{"id": "high", "text": "今天就要处理"}, {"id": "medium", "text": "这几天处理"}, {"id": "low", "text": "不急"}]},
    {"id": "suspicious", "question": "这封邮件像不像诈骗或钓鱼？"},
]
REQUESTS = [{"messages": mail(i), "questions": QUESTIONS} for i in range(4)]
REQUESTS.append({"messages": [{"role": "user", "content": "The meeting moved to Friday 3 pm. Please confirm."}],
                 "questions": [{"question": "What language is this message in?", "options": ["Chinese", "English"]}]})
MAILS = 4       # 头 4 条是同样的三道题配 4 封差不多的邮件：统计的时候同一道题算一道

SORTER = "你是一个文档整理助手。只按要求回答，不要多说。"
CAREFUL = "You are a careful assistant. Answer only what is asked."
PRINTER = "下面是一段说明文字：" + "这台打印机支持双面打印，纸盒最多放 250 张纸，墨盒是分色的。" * 12
# 各带一道是否题的请求：(系统提示或 None, 用户消息, 是否题)。照字面该答「是」和该答「否」的各一半左右，
# 长短、语言、有没有系统提示都有变化。和 bench/2026-12-21-rt-decisions/scripts/questions.py 的是同一组。
YES_NO = [
    (SORTER, "通知：本周五办公室停电检修，全天不能进入，请大家提前把电脑带回家。", "这条通知是不是要求大家周五到办公室上班？"),
    (SORTER, "通知：本周五办公室停电检修，全天不能进入，请大家提前把电脑带回家。", "周五办公室是不是会停电？"),
    (None, "订单 A-1042 已于 12 月 3 日签收，签收人是前台。", "这个订单是不是已经签收了？"),
    (None, "订单 A-1042 目前在分拣中心，预计后天送达。", "这个订单是不是已经签收了？"),
    (SORTER, "会议纪要：讨论了第三季度的预算，没有形成决定，下周二继续讨论。", "这次会议有没有就预算做出决定？"),
    (SORTER, "会议纪要：一致同意把发布日期定在 3 月 18 日，由测试组负责回归。", "这次会议有没有定下发布日期？"),
    (None, "The package was returned to the sender because the address was incomplete.", "Was the package delivered to the recipient?"),
    (None, "The invoice was paid in full on the first of March by bank transfer.", "Has the invoice been paid?"),
    (CAREFUL, "Reminder: the library closes at 6 pm on weekdays and stays closed on Sundays.", "Is the library open on Sundays?"),
    (CAREFUL, "Reminder: the library closes at 6 pm on weekdays and stays closed on Sundays.", "Does the library close at 6 pm on weekdays?"),
    (None, PRINTER, "这台打印机是不是支持双面打印？"),
    (None, PRINTER, "这台打印机的纸盒是不是能放 1000 张纸？"),
    (SORTER, "体检报告摘要：血压 118/76，空腹血糖 5.1，其余各项均在参考范围内。", "这份摘要里有没有提到不在参考范围内的指标？"),
    (SORTER, "行程单：12 月 9 日 08:15 从甲地出发，10:40 到乙地，当天 19:30 返回。", "这趟行程是不是当天往返？"),
    (None, "3 + 4 = 7，7 × 2 = 14。", "14 是不是一个奇数？"),
    (None, "水在标准大气压下 100 摄氏度沸腾。", "按这句话，水在标准大气压下是不是 100 摄氏度沸腾？"),
]

TOLERANCE = 1e-3        # self、exact：概率的差
# reference 的门槛，依据见 bench/2026-12-22-rt-parity-modes/README.md
CLEAR_MARGIN = 5.0      # 参照自己领先不到这么多的题，首选只报不判
NOISE_SD = 2.15         # 参照自己从 float32 换成 bfloat16，按不同的题算对数几率差的标准差（2.11、2.18）
MEAN_SEMS = 3.0         # 均值不超过 MEAN_SEMS × NOISE_SD / √题数
SD_LIMIT = 3.2          # 对数几率差的标准差上限（NOISE_SD 的 1.5 倍）
MIN_DISTINCT = 13       # 不同的是否题至少这么多道
ODDS_CLIP = 14.0        # 对数几率截到这里：答复里的概率是 float32 时，再远 1 − p 就分不清了


def all_requests():
    """self、reference 用的 21 条请求（29 道题，其中是否题 20 道、不同的 17 道）：REQUESTS 加 YES_NO。"""
    out = list(REQUESTS)
    for system, user, question in YES_NO:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        out.append({"messages": messages, "questions": [{"id": "yes", "question": question}]})
    return out


def digest(requests):
    """请求的指纹：参照文件里记着，题目改了、参照没跟着换的时候能看出来。"""
    return hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def ask(engine_cmd, requests, twice=False):
    """起一个引擎，各条请求交一遍（twice：每条连着交两遍）。返回（各条的答复，第二遍的答复）。"""
    harness.BIN = engine_cmd
    e = harness.Engine()
    got, again = [], []
    try:
        e.wait_ready()
        assert e.load()[0] == 200
        for r in requests:
            for into in (got, again) if twice else (got,):
                st, obj, _ = e.post("/v1/decisions", dict(r, model=harness.MODEL))
                assert st == 200, (st, obj)
                into.append(obj)
    finally:
        e.stop()
    return got, again


def probabilities(answer):
    return answer.get("probabilities") or {"是": answer["probability"]}


def probability_gap(a, b):
    """两份答复里同一道题：各选项概率和 mass 的最大差。"""
    pa, pb = probabilities(a), probabilities(b)
    if set(pa) != set(pb):
        return math.inf
    return max([abs(pa[k] - pb[k]) for k in pb] + [abs(a["mass"] - b["mass"])])


def compare_runs(name, first, second):
    """两遍答复逐题比，打印每条请求的最大差。返回（最大差，说明的列表）。"""
    worst, problems = 0.0, []
    for n, (x, y) in enumerate(zip(first, second)):
        if x["usage"]["prompt_tokens"] != y["usage"]["prompt_tokens"]:
            problems.append("%s：第 %d 条的提示词 token 数不一样（%s / %s）" % (name, n, x["usage"]["prompt_tokens"], y["usage"]["prompt_tokens"]))
        if [a["id"] for a in x["answers"]] != [a["id"] for a in y["answers"]]:
            problems.append("%s：第 %d 条答的题不一样" % (name, n))
            continue
        d = max(probability_gap(a, b) for a, b in zip(x["answers"], y["answers"]))
        cached = y["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
        print("%s  第 %2d 条  最大差 %.6f  接上的 token %s / %s" % (name, n, d, cached, y["usage"]["prompt_tokens"]))
        if d > TOLERANCE:
            problems.append("%s：第 %d 条概率差 %.6f，超过 %s" % (name, n, d, TOLERANCE))
        worst = max(worst, d)
    return worst, problems


def run_self(engine_cmd):
    requests = all_requests()
    first, again = ask(engine_cmd, requests, twice=True)
    fresh, _ = ask(engine_cmd, requests)
    worst_again, problems = compare_runs("接上  ", first, again)
    worst_fresh, more = compare_runs("再起  ", first, fresh)
    resumed = sum(1 for y in again if (y["usage"].get("prompt_tokens_details", {}).get("cached_tokens") or 0) > 0)
    for line in problems + more:
        print("不过：" + line)
    print("%d 条请求、%d 道题。连着交第二遍（%d 条从前缀缓存接上）最大差 %.6f；引擎再起一次最大差 %.6f；容差 %s：%s"
          % (len(requests), sum(len(r["questions"]) for r in requests), resumed, worst_again, worst_fresh, TOLERANCE,
             "不过" if problems or more else "过"))
    return 1 if problems or more else 0


def log_odds(p):
    """「是」的概率换成对数几率，截到 ±ODDS_CLIP。"""
    if p <= 0.0:
        return -ODDS_CLIP
    if p >= 1.0:
        return ODDS_CLIP
    return max(-ODDS_CLIP, min(ODDS_CLIP, math.log(p) - math.log1p(-p)))


def clip(x):
    return max(-ODDS_CLIP, min(ODDS_CLIP, x))


def margin(reference_answer):
    """参照自己领先多少：是否题是对数几率的绝对值，选择题是头两个选项 log 概率的差。"""
    if "log_odds" in reference_answer:
        return abs(reference_answer["log_odds"])
    top = sorted(reference_answer["probabilities"].values(), reverse=True)
    if len(top) < 2 or top[1] <= 0.0:
        return math.inf
    return math.log(top[0]) - math.log(top[1])


def first_choice(answer):
    """首选：选择题是概率最大的选项，是否题是「是」或「否」。"""
    if "probabilities" in answer:
        return max(answer["probabilities"], key=answer["probabilities"].get)
    if "log_odds" in answer:
        return "是" if answer["log_odds"] > 0 else "否"
    return "是" if answer["probability"] > 0.5 else "否"


def mean_sd(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return mean, sd


def judge_reference(got, reference, clear_margin=CLEAR_MARGIN):
    """引擎的答复（各条请求的）对参照（参照文件里的 requests）。返回 {"lines": 每道题一行, "problems": 不过的原因,
    "diffs": 是否题对数几率的差, "distinct": 按不同的题合并以后的差, "flips": 首选不一样的, "unclear": 只报不判的题数}。"""
    lines, problems, diffs, clusters, flips, unclear, worst_dp = [], [], [], {}, [], 0, 0.0
    if len(got) != len(reference):
        return {"lines": [], "problems": ["请求的条数和参照不一样（%d / %d）" % (len(got), len(reference))],
                "diffs": [], "distinct": [], "flips": [], "unclear": 0, "questions": 0, "worst_dp": 0.0}
    questions = 0
    for n, (g, want) in enumerate(zip(got, reference)):
        if g["usage"]["prompt_tokens"] != want["prompt_tokens"]:
            problems.append("第 %d 条的提示词 token 数 %s，参照 %s" % (n, g["usage"]["prompt_tokens"], want["prompt_tokens"]))
        if [a["id"] for a in g["answers"]] != [a["id"] for a in want["answers"]]:
            problems.append("第 %d 条答的题和参照不一样" % n)
            continue
        for a, b in zip(g["answers"], want["answers"]):
            questions += 1
            lead = margin(b)
            clear = lead >= clear_margin
            unclear += not clear
            mine, theirs = first_choice(a), first_choice(b)
            note = ""
            if mine != theirs:
                flips.append((n, a["id"], clear))
                note = "  首选不一样（%s / 参照 %s）%s" % (mine, theirs, "" if clear else "，参照领先不到 %s，只报不判" % clear_margin)
                if clear:
                    problems.append("第 %d 条 %s：首选 %s，参照 %s（参照领先 %.2f）" % (n, a["id"], mine, theirs, lead))
            if "log_odds" in b:
                d = log_odds(a["probability"]) - clip(b["log_odds"])
                diffs.append(d)
                clusters.setdefault(("mail", a["id"]) if n < MAILS else (n, a["id"]), []).append(d)
                worst_dp = max(worst_dp, abs(a["probability"] - b["probability"]))
                lines.append("第 %2d 条 %10s  是否题  对数几率 %+7.2f  参照 %+7.2f  差 %+6.2f%s"
                             % (n, a["id"], log_odds(a["probability"]), clip(b["log_odds"]), d, note))
            else:
                pa, pb = a["probabilities"], b["probabilities"]
                dp = max(abs(pa.get(k, 0.0) - pb[k]) for k in pb)
                worst_dp = max(worst_dp, dp)
                lines.append("第 %2d 条 %10s  选择题  首选 %s  参照领先 %5.2f  概率最大差 %.3f%s" % (n, a["id"], mine, lead, dp, note))
    distinct = [sum(v) / len(v) for v in clusters.values()]
    if len(distinct) < MIN_DISTINCT:
        problems.append("不同的是否题只有 %d 道，至少要 %d 道" % (len(distinct), MIN_DISTINCT))
    else:
        mean, sd = mean_sd(distinct)
        limit = MEAN_SEMS * NOISE_SD / math.sqrt(len(distinct))
        if abs(mean) > limit:
            problems.append("对数几率差的均值 %+.2f，超过 ±%.2f" % (mean, limit))
        if sd > SD_LIMIT:
            problems.append("对数几率差的标准差 %.2f，超过 %.1f" % (sd, SD_LIMIT))
    return {"lines": lines, "problems": problems, "diffs": diffs, "distinct": distinct, "flips": flips, "unclear": unclear,
            "questions": questions, "worst_dp": worst_dp}


def run_reference(engine_cmd, path, clear_margin):
    path = path or os.path.join(HERE, "decide_reference", harness.MODEL + ".json")
    if not os.path.exists(path):
        print("没有 %s：这个模型还没有 float32 的参照（怎么出见 bench/2026-12-22-rt-parity-modes/README.md）" % path)
        return 2
    with open(path, encoding="utf-8") as f:
        reference = json.load(f)
    requests = all_requests()
    if reference.get("requests_sha256") != digest(requests):
        print("参照 %s 不是照现在这组请求出的（requests_sha256 对不上）" % path)
        return 2
    got, _ = ask(engine_cmd, requests)
    r = judge_reference(got, reference["requests"], clear_margin)
    for line in r["lines"]:
        print(line)
    print("参照：%s（%s）" % (os.path.basename(path), reference.get("dtype", "")))
    clear_flips = sum(1 for f in r["flips"] if f[2])
    print("%d 道题，首选和参照一样的 %d 道；参照领先不到 %s、只报不判的 %d 道（其中首选不一样 %d 道）；判的 %d 道里不一样 %d 道（要 0）"
          % (r["questions"], r["questions"] - len(r["flips"]), clear_margin, r["unclear"], len(r["flips"]) - clear_flips,
             r["questions"] - r["unclear"], clear_flips))
    if r["diffs"]:
        mean, sd = mean_sd(r["diffs"])
        print("是否题 %d 道：对数几率差 均值 %+.2f 标准差 %.2f（每道都算；只看不判）；概率最大差 %.3f（只看不判）"
              % (len(r["diffs"]), mean, sd, r["worst_dp"]))
    if len(r["distinct"]) >= 2:
        mean, sd = mean_sd(r["distinct"])
        print("按不同的题 %d 道：对数几率差 均值 %+.2f（要在 ±%.2f 以内） 标准差 %.2f（要不超过 %.1f）"
              % (len(r["distinct"]), mean, MEAN_SEMS * NOISE_SD / math.sqrt(len(r["distinct"])), sd, SD_LIMIT))
    for line in r["problems"]:
        print("不过：" + line)
    print("和 float32 参照的统计比较：%s" % ("不过" if r["problems"] else "过"))
    return 1 if r["problems"] else 0


def run_exact(engine_cmd, python):
    model_dir = os.path.join(harness.MODELS, harness.MODEL)
    got, _ = ask(engine_cmd, REQUESTS)
    worst = 0.0
    for r, g in zip(REQUESTS, got):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False)
        try:
            out = subprocess.run([python, os.path.join(HERE, "..", "tools", "decide_reference.py"), "--model", model_dir, "--request", f.name],
                                 capture_output=True, text=True, check=True).stdout
        finally:
            os.unlink(f.name)
        want = json.loads(out)
        assert g["usage"]["prompt_tokens"] == want["prompt_tokens"], (g["usage"], want["prompt_tokens"])
        for a, b in zip(g["answers"], want["answers"]):
            assert a["id"] == b["id"]
            d = probability_gap(a, b)
            worst = max(worst, d)
            print(f"{a['id']:>10}  最大差 {d:.6f}  引擎 {json.dumps(probabilities(a), ensure_ascii=False)[:90]}")
    print(f"{sum(len(r['questions']) for r in REQUESTS)} 道题，概率最大差 {worst:.6f}")
    return 0 if worst <= TOLERANCE else 1


def main():
    argv = sys.argv[1:]
    if len(argv) == 2 and argv[0] not in ("self", "reference", "exact", "-h", "--help"):
        argv = ["exact"] + argv        # 原来的写法：<引擎的命令> <带 mlx-lm 的 python>
    ap = argparse.ArgumentParser(description="读概率的对拍，见文件开头的说明")
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("self", help="同一个实现和它自己比（0.001）")
    p.add_argument("engine")
    p = sub.add_parser("reference", help="和 float32 的参照做统计比较（两个实现之间用）")
    p.add_argument("engine")
    p.add_argument("--reference", help="参照文件，默认 contract/decide_reference/<模型>.json")
    p.add_argument("--clear-margin", type=float, default=CLEAR_MARGIN, help="参照自己领先不到这么多的题，首选只报不判（默认 %(default)s）")
    p = sub.add_parser("exact", help="和 tools/decide_reference.py（mlx-lm）逐题比（0.001）")
    p.add_argument("engine")
    p.add_argument("python")
    a = ap.parse_args(argv)
    if not (harness.MODELS and harness.MODEL):
        ap.error("要设 LUOKE_ENGINE_MODELS、LUOKE_ENGINE_MODEL")
    if a.mode == "self":
        sys.exit(run_self(a.engine))
    if a.mode == "reference":
        sys.exit(run_reference(a.engine, a.reference, a.clear_margin))
    sys.exit(run_exact(a.engine, a.python))


if __name__ == "__main__":
    main()
