"""量 #611 用的请求：contract/decide_parity.py 的 5 条（13 道题），加 16 条各带一道不同的是否题。

全部是合成的。是否题里，照字面该答「是」和该答「否」的各一半左右，长短、语言、有没有系统提示都有变化，
免得样本只是同一道题换了几个数字。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "contract"))
import decide_parity  # noqa: E402

SORTER = "你是一个文档整理助手。只按要求回答，不要多说。"

# (系统提示或 None, 用户消息, 是否题)
YES_NO = [
    (SORTER, "通知：本周五办公室停电检修，全天不能进入，请大家提前把电脑带回家。", "这条通知是不是要求大家周五到办公室上班？"),
    (SORTER, "通知：本周五办公室停电检修，全天不能进入，请大家提前把电脑带回家。", "周五办公室是不是会停电？"),
    (None, "订单 A-1042 已于 12 月 3 日签收，签收人是前台。", "这个订单是不是已经签收了？"),
    (None, "订单 A-1042 目前在分拣中心，预计后天送达。", "这个订单是不是已经签收了？"),
    (SORTER, "会议纪要：讨论了第三季度的预算，没有形成决定，下周二继续讨论。", "这次会议有没有就预算做出决定？"),
    (SORTER, "会议纪要：一致同意把发布日期定在 3 月 18 日，由测试组负责回归。", "这次会议有没有定下发布日期？"),
    (None, "The package was returned to the sender because the address was incomplete.", "Was the package delivered to the recipient?"),
    (None, "The invoice was paid in full on the first of March by bank transfer.", "Has the invoice been paid?"),
    ("You are a careful assistant. Answer only what is asked.",
     "Reminder: the library closes at 6 pm on weekdays and stays closed on Sundays.", "Is the library open on Sundays?"),
    ("You are a careful assistant. Answer only what is asked.",
     "Reminder: the library closes at 6 pm on weekdays and stays closed on Sundays.", "Does the library close at 6 pm on weekdays?"),
    (None, "下面是一段说明文字：" + "这台打印机支持双面打印，纸盒最多放 250 张纸，墨盒是分色的。" * 12, "这台打印机是不是支持双面打印？"),
    (None, "下面是一段说明文字：" + "这台打印机支持双面打印，纸盒最多放 250 张纸，墨盒是分色的。" * 12, "这台打印机的纸盒是不是能放 1000 张纸？"),
    (SORTER, "体检报告摘要：血压 118/76，空腹血糖 5.1，其余各项均在参考范围内。", "这份摘要里有没有提到不在参考范围内的指标？"),
    (SORTER, "行程单：12 月 9 日 08:15 从甲地出发，10:40 到乙地，当天 19:30 返回。", "这趟行程是不是当天往返？"),
    (None, "3 + 4 = 7，7 × 2 = 14。", "14 是不是一个奇数？"),
    (None, "水在标准大气压下 100 摄氏度沸腾。", "按这句话，水在标准大气压下是不是 100 摄氏度沸腾？"),
]


def requests():
    out = list(decide_parity.REQUESTS)
    for system, user, question in YES_NO:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        out.append({"messages": messages, "questions": [{"id": "yes", "question": question}]})
    return out


def labels():
    """每道题一个名字，和引擎答的先后一一对应。"""
    names = []
    for n, request in enumerate(requests()):
        for question in request["questions"]:
            kind = "yesno" if question.get("options") is None else "choice"
            names.append({"request": n, "id": question.get("id", "0"), "kind": kind,
                          "set": "parity" if n < len(decide_parity.REQUESTS) else "new"})
    return names
