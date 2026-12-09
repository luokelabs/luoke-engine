#!/usr/bin/env python3
"""forks.py <port> <key> <mail-samples.jsonl> <workload> <label> [dump.jsonl]: how much of a request comes from the prefix
cache when two prompts part ways inside the user message (#309).

The document is built from the fictional emails of luoke-bench engine/payloads/mail-samples.jsonl, each with a running
number so repeats are not identical text. workload:
  docend8k / docend16k   the same ~8k / ~16k-token document, a different question at the end (4 requests)
  mid8k                  the ~8k document with one question; then the same request with one email replaced at about
                         25%, 50%, 75%, 95% of the document (5 requests; each variant differs from the base only there)
  qfirst8k               the question before the ~8k document, 3 different questions
With a dump file, the messages of each request are appended to it (synthetic text) so token positions can be computed offline."""
import json, sys
from common import SYSTEM, ask, mails

port, key, samples, workload, label = sys.argv[1:6]
dump = open(sys.argv[6], "a", encoding="utf-8") if len(sys.argv) > 6 else None
M = mails(samples)


def doc(n, replace=None):
    parts = []
    for i in range(n):
        body = M[i % len(M)]
        if replace is not None and i == replace:
            body = "发件人：替换的邮件 <swap@example.com>\n主题：这一封和原来的不一样\n正文：这里换了一封，内容和原来那封不同，用来让两条提示词从这里分开。"
        parts.append(f"【第 {i + 1} 封】\n{body}")
    return "\n\n".join(parts)


QS = ["这批邮件里哪些要我回复？", "哪些和钱有关？列出金额。", "有可疑的吗？", "按发件人归一下类。"]


def send(turn, user, extra=None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    r = ask(port, key, {"messages": msgs, "max_tokens": 8})
    r.update({"label": label, "workload": workload, "turn": turn}, **(extra or {}))
    print(json.dumps(r, ensure_ascii=False), flush=True)
    if dump:
        dump.write(json.dumps({"workload": workload, "turn": turn, "messages": msgs}, ensure_ascii=False) + "\n")


N8, N16 = int(sys.argv[7]) if len(sys.argv) > 7 else 44, int(sys.argv[8]) if len(sys.argv) > 8 else 88
if workload in ("docend8k", "docend16k"):
    d = doc(N8 if workload == "docend8k" else N16)
    for t, q in enumerate(QS):
        send(t + 1, d + "\n\n问题：" + q)
elif workload == "mid8k":
    send(0, doc(N8) + "\n\n问题：" + QS[0])
    for t, frac in enumerate((0.25, 0.5, 0.75, 0.95)):
        send(t + 1, doc(N8, replace=int(N8 * frac)) + "\n\n问题：" + QS[0], {"replaced_at": frac})
elif workload == "qfirst8k":
    d = doc(N8)
    for t, q in enumerate(QS[:3]):
        send(t + 1, "问题：" + q + "\n\n" + d)
else:
    sys.exit(f"unknown workload {workload}")
