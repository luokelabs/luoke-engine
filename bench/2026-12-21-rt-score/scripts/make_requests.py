"""Write the request files of the score-worker speed runs.

    python3 make_requests.py <directory>

parity.jsonl: the 28 requests of contract/worker_parity.py (run from the repository root, or with
contract/ on PYTHONPATH). medium.jsonl: 9 contexts of about 95 Chinese characters or 250 English
ones. long.jsonl: 6 contexts of about 720 Chinese characters. multi.jsonl: 6 scoring requests of 8 candidates
of several tokens each (6 to 26 characters), 3 after contexts of about 45 Chinese characters and 3 after
contexts of about 720. All synthetic.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "contract"))
import worker_parity

ZH = [
    "仓库三号门今天的温度记录是十七度，值班的人写了正常。下午四点有一批货要进来，清单上写着二十箱，",
    "上周的例会改到了周四上午，会议室换成二楼靠窗的那一间。请各组把本月的进度提前一天发到群里，",
    "这台打印机换了新的墨盒以后还是有一条白线，报修单已经填了。维修的人说明天上午过来看一下，",
    "食堂从下个月起中午多开一个窗口，卖面条和饺子。刷卡的机器也换了新的，旧的饭卡还可以接着用，",
    "图书馆三楼的自习区周末照常开放，晚上九点关门。借的书可以在一楼的机器上自己还，不用排队，",
    "小区南门的快递柜坏了两天，物业贴了通知说周五以前修好。这几天的包裹先放在门卫室，凭短信领取，",
]
EN = [
    "The quarterly review has been moved to Thursday morning in the small room on the second floor. "
    "Please send your team's progress notes a day earlier than usual, and bring a printed copy of the budget so that we can",
    "The printer on the third floor still leaves a white stripe after the cartridge was replaced. A repair ticket is open, "
    "and the technician said he would come by tomorrow morning; until then please use the one next to the kitchen and",
    "Starting next month the canteen opens one more window at lunch for noodles and dumplings. The card readers were "
    "replaced as well, the old cards keep working, and anyone who has lost a card can ask at the front desk for",
]
CANDS_ZH = [["实际到了十九箱", "实际", "时机", "到时候再说吧"], ["发", "法", "罚"], ["谢谢", "谢写", "多谢大家的配合"]]
CANDS_EN = [[" finish", " finnish", " finish on time"], [" print", " prince"], [" a new one", " an new one", " help"]]


def score(ctx, cands):
    return {"ctx": ctx, "cands": cands}


def medium():
    out = [score(ZH[i] * 2, CANDS_ZH[i % 3]) for i in range(4)]
    out += [score(EN[i], CANDS_EN[i]) for i in range(2)]
    out.append({"op": "predict", "ctx": ZH[4] * 2, "k": 8, "n": 6})
    out.append({"op": "predict", "ctx": EN[2], "k": 8, "n": 6})
    out.append({"op": "continue", "ctx": ZH[5] * 2, "k": 4, "max_tokens": 8, "stop": ["。"]})
    return out


def long():
    out = [score("".join(ZH[(i + j) % 6] for j in range(16)), CANDS_ZH[i % 3]) for i in range(4)]
    out.append({"op": "predict", "ctx": "".join(ZH[(4 + j) % 6] for j in range(16)), "k": 8, "n": 6})
    out.append({"op": "continue", "ctx": "".join(ZH[(5 + j) % 6] for j in range(16)), "k": 4, "max_tokens": 8, "stop": ["。"]})
    return out


MANY = [
    "实际到了十九箱，少了一箱",
    "实际到了二十箱，和清单上写的一样",
    "到的时候已经是晚上七点多了",
    "送货的人说路上堵车，要晚一个小时",
    "请值班的同事先把门口的地方腾出来",
    "签收以前要一箱一箱打开看过，有破损的拍照记下来再签字",
    "没有问题",
    "下周一上午再安排人过来清点一遍，把数目报给财务",
]


def multi():
    out = [score(ZH[i], MANY) for i in range(3)]
    out += [score("".join(ZH[(i + j) % 6] for j in range(16)), MANY) for i in range(3, 6)]
    return out


def write(path, requests):
    with open(path, "w", encoding="utf-8") as f:
        for r in requests:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


where = sys.argv[1]
write(os.path.join(where, "parity.jsonl"), worker_parity.REQUESTS)
write(os.path.join(where, "medium.jsonl"), medium())
write(os.path.join(where, "long.jsonl"), long())
write(os.path.join(where, "multi.jsonl"), multi())
