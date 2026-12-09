#!/usr/bin/env python3
"""burst.py <port> <key> <model> <requests> <records> <max_tokens> <rounds> <tag> <out.jsonl> <text dir>

<requests> streaming chat requests sent at the same moment (temperature 0, no thinking), <rounds> times. Each prompt is a
synthetic inspection log of <records> lines whose first line is a batch number unique to (tag, round, request), so only the
short system prompt is shared and nothing else can come from the prefix cache. The prompts depend only on those three, so
two engines given the same tag get the same requests and their answers can be compared by key.
One JSON line per request (round, i, start, ttft, total, usage, sha256 of the answer); answers go to <text dir>."""
import hashlib, json, os, random, sys, threading, time, urllib.request

port, key, model = sys.argv[1], sys.argv[2], sys.argv[3]
n, records, max_tokens, rounds, tag, out, textdir = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[8], sys.argv[9], sys.argv[10]
gates = ["一号门", "二号门", "三号门", "四号门", "北仓", "南仓", "冷库", "装卸区"]
names = ["张伟", "李娜", "王强", "刘洋", "陈静", "杨帆", "赵磊", "周敏"]
states = ["正常", "正常", "正常", "待复查", "已处理"]


def messages(rnd, i):
    rng = random.Random(f"{tag}-{rnd}-{i}")
    lines = [f"第{k:05d}条 11月{rng.randint(1, 28):02d}日 {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} {rng.choice(gates)} "
             f"温度{rng.randint(-5, 30)}.{rng.randint(0, 9)}度 湿度{rng.randint(20, 90)}% 值班{rng.choice(names)} 状态{rng.choice(states)}"
             for k in range(1, records + 1)]
    user = f"记录批次 {tag}-{rnd}-{i}\n" + "\n".join(lines) + "\n\n上面一共有多少条记录？再从最后一条往前逐条抄十条，每条原样抄全。"
    return [{"role": "system", "content": "你是仓库巡检记录的助手，回答要简短。"}, {"role": "user", "content": user}]


def one(rnd, i, rows):
    body = {"model": model, "messages": messages(rnd, i), "stream": True, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    start = time.time(); first = None; text = []; usage = None; err = None
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if "error" in obj:
                    err = obj["error"]; break
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    piece = ch.get("delta", {}).get("content") or ""
                    if piece:
                        if first is None:
                            first = time.time() - start
                        text.append(piece)
    except Exception as e:  # noqa: BLE001
        err = str(e)[:200]
    answer = "".join(text)
    open(os.path.join(textdir, f"{rnd}-{i}.txt"), "w").write(answer)
    rows.append({"round": rnd, "i": i, "start": round(start, 2), "ttft": first, "total": time.time() - start, "usage": usage,
                 "error": err, "answer_sha256": hashlib.sha256(answer.encode()).hexdigest()[:16]})


os.makedirs(textdir, exist_ok=True)
with open(out, "w") as f:
    for rnd in range(rounds):
        rows = []
        ts = [threading.Thread(target=one, args=(rnd, i, rows)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for row in sorted(rows, key=lambda x: x["i"]):
            f.write(json.dumps(row) + "\n")
        f.flush()
        time.sleep(3)
