# -*- coding: utf-8 -*-
"""
110_类型特征版跑Batch.py

109 的 B 组：原 RF + 组级概率特征（5 维），预测分布明显改善
  q39 南锣鼓巷 0.3%→12.9%（真实 9.1%）
      什刹海   0.5%→8.0%（真实 8.3%）
      西直门   0.8%→6.9%（真实 9.6%）
但 7 折准确率下降 2.19 pp。

本脚本在 Batch1 / Batch2 上出预测并提交，同时看 accuracy 与 F1。

训练：历史 2633 人；Batch 只做 transform。
组级模型与 RF 均在历史数据上拟合。
"""
import os
import sys
import io
import json
import uuid
import argparse
import warnings
from urllib import request as urlreq
from http.cookiejar import CookieJar

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"D:\研一 秋\城市模拟推演建模\力大砖飞\_env\pylibs")
warnings.filterwarnings("ignore")

from 公共 import paths as PA  # noqa: E402
from 公共 import core as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

BASE = "https://ergoresearch.cn/aum2026/api/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
BATCH_DIR = r"D:\研一 秋\城市模拟推演建模\测试batch"
BATCH_FILE = {1: "Batch1_Q_Out.xlsx", 2: "Batch2_Q_Out.xlsx"}
KEYVER = {1: 3, 2: 1}

# 提交用选项顺序（与线上一致）
SCHEMA = {
    "q38": ["北京大学", "清河万象汇", "融科资讯中心", "上地华联",
            "圣熙8号", "五道口", "圆明园", "中关村", "其他"],
    "q39": ["奥林匹克森林公园", "南锣鼓巷", "什刹海", "世纪金源",
            "苏州桥片区", "万柳片区", "西直门凯德Mall", "香山",
            "颐和园", "知春路片区", "其他"],
    "q40": ["故宫", "国贸", "三里屯", "王府井", "望京", "西单", "其他"],
}
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}

TYPE = {
    "q38": {
        "商业": ["五道口", "中关村", "清河万象汇", "圣熙8号",
                 "融科资讯中心", "上地华联"],
        "景区": ["圆明园", "北京大学"],
        "不出门": ["不出门"],
        "其他": ["其他"],
    },
    "q39": {
        "公园": ["奥林匹克森林公园", "颐和园", "香山"],
        "商业": ["西直门凯德Mall"],
        "街区": ["什刹海", "南锣鼓巷", "知春路片区", "苏州桥片区", "万柳片区"],
        "不出门": ["不出门"],
        "其他": ["其他"],
    },
    "q40": {
        "商业": ["西单", "王府井", "三里屯", "国贸", "望京"],
        "景区": ["故宫"],
        "不出门": ["不出门"],
        "其他": ["其他"],
    },
}


def type_of(q, p):
    for t, ps in TYPE[q].items():
        if p in ps:
            return t
    return "其他"


def load_batch(n):
    raw = pd.read_excel(os.path.join(BATCH_DIR, BATCH_FILE[n])).copy()
    raw.insert(0, "序号", np.arange(1, len(raw) + 1))
    return raw, C.build_human_features_from_df(raw)


def do_submit(answers, batch):
    cj = CookieJar()
    op = urlreq.build_opener(urlreq.HTTPCookieProcessor(cj))
    hdr = {"User-Agent": UA, "Origin": "https://ergoresearch.cn",
           "Referer": "https://ergoresearch.cn/aum2026/",
           "Content-Type": "application/json"}
    op.open(urlreq.Request(BASE + "team/login",
                           data=json.dumps({"name": "AAA",
                                            "password": "citysimu"}).encode(),
                           headers=hdr))
    payload = {"id": str(uuid.uuid4()), "answers": answers,
               "keyVersion": KEYVER.get(batch, 1)}
    r = op.open(urlreq.Request(
        f"{BASE}submissions?track=city&batch={batch}",
        data=json.dumps(payload).encode(), headers=hdr))
    return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", type=int)
    ap.add_argument("--submit", type=int)
    a = ap.parse_args()
    n = a.predict or a.submit
    if not n:
        ap.print_help()
        return

    H = C.build_human_features()
    DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
    raw, Hb = load_batch(n)
    print(f"训练：历史 {len(H)} 人 ｜ 预测：Batch{n} {len(raw)} 人\n")

    mu, sd = H.mean(), H.std().replace(0, 1)
    Xn = ((Hb - mu) / sd).fillna(0).values

    preds = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        y = sub["标签"].astype(str).values
        yt = np.array([type_of(q, p) for p in y])
        Xtr = ((H.reindex(sub["序号"].values) - mu) / sd).fillna(0).values
        ne, md, ml = PARAMS[q]

        def mk():
            return RandomForestClassifier(
                n_estimators=ne, max_depth=md, min_samples_leaf=ml,
                random_state=0, n_jobs=1)

        # 组级模型
        rfg = mk()
        rfg.fit(Xtr, yt)
        Pg_tr = rfg.predict_proba(Xtr)
        Pg_n = rfg.predict_proba(Xn)
        keep = [i for i in range(Pg_tr.shape[1]) if Pg_tr[:, i].std() > 1e-9]

        X2tr = np.column_stack([Xtr, Pg_tr[:, keep]])
        X2n = np.column_stack([Xn, Pg_n[:, keep]])

        rf = mk()
        rf.fit(X2tr, y)
        preds[q] = rf.predict(X2n)
        print(f"  {q}: {pd.Series(preds[q]).value_counts().to_dict()}")

    answers = []
    for i in range(len(raw)):
        row = []
        for q in BANDS:
            p = str(preds[q][i])
            lst = SCHEMA[q]
            row.append(lst.index(p) + 1 if p in lst else len(lst))
        answers.append(row)

    outp = os.path.join(PA.D_MODEL, f"pred_batch{n}_typefeat.csv")
    pd.DataFrame(answers, columns=BANDS).to_csv(outp, index=False,
                                                encoding="utf-8-sig")
    print(f"\n预测已存：{outp}")

    if a.submit:
        r = do_submit(answers, n)
        s = r.get("submission", {}).get("score", {})
        print("\n提交结果：")
        print(f"  accuracy = {s.get('accuracy', 0):.4f} "
              f"({s.get('correct')}/{s.get('total')})")
        print(f"  f1       = {s.get('f1', 0):.4f}")


if __name__ == "__main__":
    main()
