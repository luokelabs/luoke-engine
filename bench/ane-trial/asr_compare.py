"""转写的几种跑法放在一起比：和参考答案的字错误率、和 GPU 版写出来的字是否相同、用时。

    python3 asr_compare.py --refs bench-refs.json --base gpu=<gpu.jsonl> [cpu=<cpu.jsonl> ane=<ane.jsonl> …] --out summary.json

每个结果文件一行一条答复，顺序和请求一样：引擎的 transcribe-worker 的输出（第一行是 ready，跳过；实验室包的答复带 timing），
或 tools/ane/qwen3_asr.py run 的输出（带 i，可能只跑了一部分）。第一个是基准（GPU）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import unicodedata


def norm(s: str) -> str:
    """比字的时候去掉标点、空白，英文小写"""
    return "".join(c.lower() for c in s if not unicodedata.category(c).startswith(("P", "Z", "S")) and not c.isspace())


def edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def load(path: str) -> dict:
    out = {}
    n = 0
    for line in open(path, encoding="utf-8"):
        if not line.strip().startswith("{"):
            continue
        r = json.loads(line)
        if r.get("ready") is not None:
            continue
        i = r.get("i", n)
        n += 1
        out[i] = r
    return out


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summarize(name: str, rows: dict, refs: list, base: dict) -> dict:
    ids = sorted(rows)
    cer_e = cer_n = 0
    same = same_chars = 0
    ms, rtf, enc, pre, dec, tok, per_tok = [], [], [], [], [], [], []
    for i in ids:
        r, ref = rows[i], refs[i]
        if ref.get("ref"):
            cer_e += edits(norm(r["text"]), norm(ref["ref"]))
            cer_n += len(norm(ref["ref"]))
        if i in base:
            same += r["text"] == base[i]["text"]
            same_chars += norm(r["text"]) == norm(base[i]["text"])
        ms.append(r["ms"])
        rtf.append(r["ms"] / 1000 / max(r["audio_secs"], 1e-6))
        t = r.get("timing") or {}
        if t:
            enc.append(t.get("encode_ms", 0))
            pre.append(t.get("prefill_ms", 0))
            dec.append(t.get("decode_ms", 0))
            tok.append(t.get("tokens", 0))
            if t.get("tokens", 0) > 1:
                per_tok.append(t["decode_ms"] / t["tokens"])
    out = {"name": name, "n": len(ids), "cer": round(cer_e / cer_n, 4) if cer_n else None,
           "same_text_as_base": f"{same}/{len(ids)}", "same_chars_as_base": f"{same_chars}/{len(ids)}",
           "ms_p50": round(statistics.median(ms), 1), "ms_p90": round(pct(ms, 90), 1), "ms_total_s": round(sum(ms) / 1000, 1),
           "rtf_p50": round(statistics.median(rtf), 4), "audio_s": round(sum(rows[i]["audio_secs"] for i in ids), 1)}
    if enc:
        out.update({"encode_ms_p50": round(statistics.median(enc), 1), "prefill_ms_p50": round(statistics.median(pre), 1),
                    "decode_ms_p50": round(statistics.median(dec), 1), "tokens_p50": statistics.median(tok),
                    "decode_ms_per_token_p50": round(statistics.median(per_tok), 2) if per_tok else None,
                    "share_encode": round(sum(enc) / sum(ms), 3), "share_prefill": round(sum(pre) / sum(ms), 3),
                    "share_decode": round(sum(dec) / sum(ms), 3)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--base", nargs="+", required=True, help="名字=文件，第一个是基准")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    refs = json.load(open(a.refs, encoding="utf-8"))
    runs = [(kv.split("=", 1)[0], load(kv.split("=", 1)[1])) for kv in a.base]
    base = runs[0][1]
    res = [summarize(n, rows, refs, base) for n, rows in runs]
    # 同一批请求上的对照：只算各跑法都有的那几条
    common = set.intersection(*(set(rows) for _, rows in runs))
    if len(common) < len(base):
        res += [summarize(n + "@common", {i: rows[i] for i in common}, refs, base) for n, rows in runs]
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
