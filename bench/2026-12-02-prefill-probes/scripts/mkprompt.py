#!/usr/bin/env python3
"""mkprompt.py <records> <out.json> [nonce]: synthetic numbered inspection log as chat messages (system + user)."""
import json, random, sys

n = int(sys.argv[1]); out = sys.argv[2]; nonce = sys.argv[3] if len(sys.argv) > 3 else "A0"
rng = random.Random(1234)
gates = ["一号门", "二号门", "三号门", "四号门", "北仓", "南仓", "冷库", "装卸区"]
names = ["张伟", "李娜", "王强", "刘洋", "陈静", "杨帆", "赵磊", "周敏"]
states = ["正常", "正常", "正常", "待复查", "已处理"]
lines = []
for i in range(1, n + 1):
    lines.append(f"第{i:05d}条 11月{rng.randint(1, 28):02d}日 {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d} {rng.choice(gates)} "
                 f"温度{rng.randint(-5, 30)}.{rng.randint(0, 9)}度 湿度{rng.randint(20, 90)}% 值班{rng.choice(names)} 状态{rng.choice(states)}")
user = f"记录批次 {nonce}\n" + "\n".join(lines) + "\n\n上面一共有多少条记录？再从最后一条往前抄五条。"
msgs = [{"role": "system", "content": "你是仓库巡检记录的助手，回答要简短。"}, {"role": "user", "content": user}]
json.dump(msgs, open(out, "w"), ensure_ascii=False)
