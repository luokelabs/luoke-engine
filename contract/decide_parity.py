"""读概率：引擎答的和对照实现（tools/decide_reference.py，用 mlx-lm 算）比。

    LUOKE_ENGINE_MODELS=<模型目录> LUOKE_ENGINE_MODEL=<模型> \\
        python3 contract/decide_parity.py "<引擎的命令>" "<带 mlx-lm 的 python>"

请求是合成的。打印每道题两边概率的最大差；差超过 0.001 就算不一致，退出码 1。
"""
import json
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


def main():
    engine_cmd, python = sys.argv[1], sys.argv[2]
    model_dir = os.path.join(harness.MODELS, harness.MODEL)
    harness.BIN = engine_cmd
    e = harness.Engine()
    got = []
    try:
        e.wait_ready()
        assert e.load()[0] == 200
        for r in REQUESTS:
            st, obj, _ = e.post("/v1/decisions", dict(r, model=harness.MODEL))
            assert st == 200, (st, obj)
            got.append(obj)
    finally:
        e.stop()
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
            pa = a.get("probabilities") or {"是": a["probability"]}
            pb = b.get("probabilities") or {"是": b["probability"]}
            d = max(abs(pa[k] - pb[k]) for k in pb)
            d = max(d, abs(a["mass"] - b["mass"]))
            worst = max(worst, d)
            print(f"{a['id']:>10}  最大差 {d:.6f}  引擎 {json.dumps(pa, ensure_ascii=False)[:90]}")
    print(f"{sum(len(r['questions']) for r in REQUESTS)} 道题，概率最大差 {worst:.6f}")
    sys.exit(0 if worst <= 1e-3 else 1)


if __name__ == "__main__":
    main()
