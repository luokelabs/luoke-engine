#!/usr/bin/env python3
"""Multi-turn tool-call conversations against one engine, for recording what the model answers (#265).

  toolchat.py --url http://127.0.0.1:PORT --key KEY --model ID --mail <mail-samples.jsonl> --out <dir> [--n 24]
  toolchat.py ... --replies 24      # also free-text replies (no response_format, one fixed system prompt)

A mail assistant with five tools works on the made-up mail in luoke-bench's recorded triage requests: the user asks
about one letter, the model searches, reads, and may set a reminder, draft a reply or archive; tool results are
made up from the same letters. Temperature 0, no thinking. Transcripts go to <dir>/conversations.jsonl."""
import argparse
import json
import re
import urllib.request

SYSTEM = ("你是螺壳的邮件助手，替用户处理收件箱。需要信里的内容时先用工具查，不要编。"
          "用户让你做的事用工具去做；做完用一两句话告诉用户结果。今天是 2026-10-12（星期一）。")
TOOLS = [
    {"type": "function", "function": {"name": "search_mail", "description": "按关键词（发件人、主题里的字）搜收件箱，返回匹配的邮件列表（id、发件人、主题、时间）。",
                                      "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "关键词"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "read_mail", "description": "读一封邮件的全文。",
                                      "parameters": {"type": "object", "properties": {"id": {"type": "string", "description": "邮件 id"}}, "required": ["id"]}}},
    {"type": "function", "function": {"name": "create_reminder", "description": "建一个提醒。",
                                      "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "due": {"type": "string", "description": "YYYY-MM-DD HH:MM"}},
                                                     "required": ["title", "due"]}}},
    {"type": "function", "function": {"name": "draft_reply", "description": "给一封邮件起草回复，存进草稿箱，不发出。",
                                      "parameters": {"type": "object", "properties": {"id": {"type": "string"}, "body": {"type": "string", "description": "回复正文"}},
                                                     "required": ["id", "body"]}}},
    {"type": "function", "function": {"name": "archive", "description": "把邮件归档。",
                                      "parameters": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "string"}}}, "required": ["ids"]}}},
]
ASKS = [
    "帮我看看{name}发来的那封「{subject}」，要我做什么？需要的话帮我建个提醒。",
    "「{subject}」这封信帮我起草一封回复，先别发。",
    "收件箱里{name}的那封信讲什么？没什么要处理的就归档。",
    "把{name}那封「{subject}」的要点告诉我，三句话以内。",
]
REPLY_SYSTEM = "你是用户的邮件助手。根据下面这封邮件，替用户写一封得体、简短的中文回复，只输出回复的正文，不要解释。"


def letters(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        user = [m for m in json.loads(line)["messages"] if m["role"] == "user"][0]["content"]
        m = re.search(r"=== 邮件开始 ===\n(.*?)=== 邮件结束 ===", user, re.S)
        if not m:
            continue
        text = m[1].strip()
        sender = re.search(r"^发件人：(.*)$", text, re.M)
        subject = re.search(r"^主题：(.*)$", text, re.M)
        when = re.search(r"^时间：(.*)$", text, re.M)
        if not (sender and subject):
            continue
        name = re.sub(r"\s*<.*>", "", sender[1]).strip() or sender[1]
        out.append({"text": text, "from": sender[1].strip(), "name": name, "subject": subject[1].strip(),
                    "date": when[1].strip() if when else "", "user": user})
    return out


def ask(a, body):
    body = dict(body, model=a.model, temperature=0, chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + a.key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def run_tool(name, args, mails, ids):
    if name == "search_mail":
        q = str(args.get("query", ""))
        hits = [i for i, m in enumerate(mails) if any(w and w in (m["from"] + m["subject"]) for w in re.split(r"\s+", q))] or [0]
        return [{"id": ids[i], "from": mails[i]["from"], "subject": mails[i]["subject"], "date": mails[i]["date"]} for i in hits[:3]]
    if name == "read_mail":
        i = ids.index(args.get("id")) if args.get("id") in ids else 0
        return {"id": ids[i], "text": mails[i]["text"]}
    if name == "create_reminder":
        return {"ok": True, "id": "r1", "title": args.get("title"), "due": args.get("due")}
    if name == "draft_reply":
        return {"ok": True, "draft_id": "d1"}
    if name == "archive":
        return {"ok": True, "archived": len(args.get("ids") or [])}
    return {"error": "没有这个工具"}


def main():
    ap = argparse.ArgumentParser()
    for k in ("url", "key", "model", "mail", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--replies", type=int, default=0)
    ap.add_argument("--turns", type=int, default=6)
    a = ap.parse_args()
    all_mail = letters(a.mail)
    log = open(a.out + "/conversations.jsonl", "a", encoding="utf-8")
    stats = {"conversations": 0, "requests": 0, "tool_calls": 0, "final": 0}
    for n in range(a.n):
        target = all_mail[n % len(all_mail)]
        # the inbox: this letter and the next two
        mails = [target] + [all_mail[(n + k) % len(all_mail)] for k in (7, 13)]
        ids = [f"m{100 + n * 3 + k}" for k in range(3)]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": ASKS[n % len(ASKS)].format(**target)}]
        for _ in range(a.turns):
            r = ask(a, {"messages": msgs, "tools": TOOLS, "max_tokens": 600})
            stats["requests"] += 1
            m = r["choices"][0]["message"]
            calls = m.get("tool_calls") or []
            msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})})
            if not calls:
                stats["final"] += 1
                break
            for c in calls:
                stats["tool_calls"] += 1
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except ValueError:
                    args = {}
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": json.dumps(run_tool(c["function"]["name"], args, mails, ids), ensure_ascii=False)})
        stats["conversations"] += 1
        log.write(json.dumps({"kind": "tools", "n": n, "messages": msgs}, ensure_ascii=False) + "\n")
    for n in range(a.replies):
        target = all_mail[(n + 30) % len(all_mail)]
        r = ask(a, {"messages": [{"role": "system", "content": REPLY_SYSTEM}, {"role": "user", "content": target["user"]}], "max_tokens": 300})
        log.write(json.dumps({"kind": "reply", "n": n, "answer": r["choices"][0]["message"].get("content")}, ensure_ascii=False) + "\n")
        stats["requests"] += 1
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
