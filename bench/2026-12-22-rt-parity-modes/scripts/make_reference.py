"""把 bench/2026-12-21-rt-decisions 里 float32 那一路的数写成 contract/decide_parity.py reference 读的参照文件。

    python3 make_reference.py <输出.json>

那份记录里，对照（mlx-vlm，浮点权重先转成 float32）读的是两个实现都读的那一批提示词 token，答案位置的整行分数取了
softmax；analysis.json 里每道题留着各选项 token 的 log 概率（logp_b）和是否题的对数几率（odds_b）。这里只是换个样子：
是否题记对数几率和 P(是)，选择题记各选项归一以后的概率和首选；每条请求的提示词 token 数取自引擎那次运行的答复
（两个实现一样，对照读的就是这一批）。题目要和 contract/decide_parity.py 的 all_requests() 是同一组，文件里记着它的指纹。
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "contract"))
import decide_parity  # noqa: E402

RECORD = os.path.join(HERE, "..", "..", "2026-12-21-rt-decisions", "results")


def load(*parts):
    with open(os.path.join(RECORD, *parts), encoding="utf-8") as f:
        return json.load(f)


analysis = load("analysis.json")
assert analysis["base"] == "ref-f32-whole", analysis["base"]
rows = next(iter(analysis["against_base"].values()))["per_question"]
tokens = [[g["usage"]["prompt_tokens"] for g in load("runs", name, "answers.json")["answers"]] for name in ("rt-default", "sw-default")]
assert tokens[0] == tokens[1]
requests = decide_parity.all_requests()
assert len(rows) == sum(len(r["questions"]) for r in requests)
out, at = [], 0
for n, request in enumerate(requests):
    answers = []
    for i, question in enumerate(request["questions"]):
        row = rows[at]
        at += 1
        qid = question.get("id", str(i))
        assert (row["request"], row["id"]) == (n, qid), (row["request"], row["id"], n, qid)
        options = question.get("options")
        if options is None:
            assert row["kind"] == "yesno"
            answers.append({"id": qid, "log_odds": row["odds_b"], "probability": row["yes_b"]})
        else:
            ids = [o["id"] if isinstance(o, dict) and "id" in o else chr(65 + k) for k, o in enumerate(options)]
            picked = [math.exp(x) for x in row["logp_b"]]
            assert len(ids) == len(picked)
            probabilities = {k: p / sum(picked) for k, p in zip(ids, picked)}
            answers.append({"id": qid, "choice": max(probabilities, key=probabilities.get), "probabilities": probabilities})
    out.append({"prompt_tokens": tokens[0][n], "answers": answers})
meta = load("ref", "ref-f32.json")
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump({"model": meta["model"], "dtype": "float32",
               "source": "bench/2026-12-21-rt-decisions（mlx-vlm %s、mlx %s，浮点权重转成 float32，整段提示词一次前向）；"
                         "由 bench/2026-12-22-rt-parity-modes/scripts/make_reference.py 写成" % (meta["mlx_vlm"], meta["mlx"]),
               "requests_sha256": decide_parity.digest(requests), "requests": out}, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("写了 %d 条请求、%d 道题" % (len(out), at))
