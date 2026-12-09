# -*- coding: utf-8 -*-
"""
111_类型特征_修正泄漏版.py

110 的问题
  rfg.fit(Xtr, yt); Pg_tr = rfg.predict_proba(Xtr)
  → 训练时的组级概率是**自预测**（近乎 one-hot）
  → 测试时是外推（平滑）
  → 分布不一致，第二级 RF 学到的规律在测试时失效
  → 表现：Batch1 +6.7pp，Batch2 −5.6pp，极不稳定

修正
  用 K 折 out-of-fold 得到训练集的组级概率，与测试时同分布：
    把训练集切 K 份，每次用 K-1 份拟合组级模型，预测留出的那份
  这样训练集的 Pg 就是"未见过该样本的模型"给出的，分布与 Batch 一致。

验收
  ① 7 折准确率不低于 79 维基线
  ② Batch1 / Batch2 都稳定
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
from sklearn.model_selection import StratifiedKFold  # noqa: E402

BASE = "https://ergoresearch.cn/aum2026/api/"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
BATCH_DIR = r"D:\研一 秋\城市模拟推演建模\测试batch"
BATCH_FILE = {1: "Batch1_Q_Out.xlsx", 2: "Batch2_Q_Out.xlsx"}
KEYVER = {1: 3, 2: 1}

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


def mk(q):
    ne, md, ml = PARAMS[q]
    return RandomForestClassifier(n_estimators=ne, max_depth=md,
                                  min_samples_leaf=ml, random_state=0, n_jobs=1)


def oof_type_proba(q, Xtr, yt, n_splits=5):
    """K 折 out-of-fold 类型概率：每行都来自没见过它的模型"""
    n = len(yt)
    out = None
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr_i, va_i in skf.split(Xtr, yt):
        m = mk(q)
        m.fit(Xtr[tr_i], yt[tr_i])
        P = m.predict_proba(Xtr[va_i])
        if out is None:
            out = np.zeros((n, P.shape[1]))
        out[va_i] = P
    return out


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
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--predict", type=int)
    ap.add_argument("--submit", type=int)
    a = ap.parse_args()

    H = C.build_human_features()
    DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
    mu, sd = H.mean(), H.std().replace(0, 1)
    FOLDS = C.load_folds()

    if a.cv:
        print("7 折验证（out-of-fold 类型概率）\n")
        for q in BANDS:
            sub = DF[DF["档"] == q].reset_index(drop=True)
            ids = sub["序号"].values
            y = sub["标签"].astype(str).values
            yt = np.array([type_of(q, p) for p in y])
            Xz = ((H.reindex(ids) - mu) / sd).fillna(0).values
            accA, accB = [], []
            for f in range(len(FOLDS)):
                te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                               for i in ids])
                if te.sum() < 40:
                    continue
                # A 基线
                m = mk(q)
                m.fit(Xz[~te], y[~te])
                accA.append(float((m.predict(Xz[te]) == y[te]).mean()))
                # B：训练折内部再做 out-of-fold，得到 Pg
                Pg_tr = oof_type_proba(q, Xz[~te], yt[~te])
                mg = mk(q)
                mg.fit(Xz[~te], yt[~te])
                Pg_te = mg.predict_proba(Xz[te])
                X2tr = np.column_stack([Xz[~te], Pg_tr])
                X2te = np.column_stack([Xz[te], Pg_te])
                m2 = mk(q)
                m2.fit(X2tr, y[~te])
                accB.append(float((m2.predict(X2te) == y[te]).mean()))
            print(f"{q}: A {np.mean(accA):.4f}  B {np.mean(accB):.4f}  "
                  f"变化 {np.mean(accB)-np.mean(accA):+.4f}")
        return

    n = a.predict or a.submit
    if not n:
        ap.print_help()
        return

    raw, Hb = load_batch(n)
    Xn = ((Hb - mu) / sd).fillna(0).values
    print(f"训练：历史 {len(H)} 人 ｜ 预测：Batch{n} {len(raw)} 人\n")

    preds = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        y = sub["标签"].astype(str).values
        yt = np.array([type_of(q, p) for p in y])
        Xtr = ((H.reindex(sub["序号"].values) - mu) / sd).fillna(0).values

        # out-of-fold 类型概率（与测试时同分布）
        Pg_tr = oof_type_proba(q, Xtr, yt)
        mg = mk(q)
        mg.fit(Xtr, yt)
        Pg_n = mg.predict_proba(Xn)

        X2tr = np.column_stack([Xtr, Pg_tr])
        X2n = np.column_stack([Xn, Pg_n])
        m = mk(q)
        m.fit(X2tr, y)
        preds[q] = m.predict(X2n)
        print(f"  {q}: {pd.Series(preds[q]).value_counts().to_dict()}")

    answers = []
    for i in range(len(raw)):
        row = []
        for q in BANDS:
            p = str(preds[q][i])
            lst = SCHEMA[q]
            row.append(lst.index(p) + 1 if p in lst else len(lst))
        answers.append(row)

    outp = os.path.join(PA.D_MODEL, f"pred_batch{n}_typefeat_oof.csv")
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
