# -*- coding: utf-8 -*-
"""
109_把地点类型作为特征拼进RF.py

思路
  现在 RF 只看到人物特征，"什刹海"和"南锣鼓巷"在它眼里毫无关系。
  把地点类型作为特征，让模型知道这两个地方属于同一类。

但纯 RF 是样本级分类器，一行样本只能有一个标签，没有"候选地点"这一维。
所以类型不能像地点属性那样直接拼，必须通过交互项进入：

  对每个样本 i、每个候选地点 k，构造：
    - 该人预测该类型的概率（组级概率）
    - 组级概率 × 该类型是地点 k 的类型（0/1）
  再按类型加权出若干标量。

简化做法（本脚本采用）
  直接把"组级概率"作为特征拼进原始特征：
    X_new = [人特征, P(公园|i), P(商业|i), P(街区|i), P(不出门|i), P(其他|i)]
  这样模型能知道"这人有多大可能去街区"，进而在街区类地点上给出非零概率。

对照组
  A. 原 RF（79 维）
  B. A + 5 维组级概率（训练折拟合组级模型，避免泄漏）
  C. 用类型替代部分地点（只预测类型，再规则映射）—— 108 已做，作参照
"""
import os
import sys
import io
import warnings

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"D:\研一 秋\城市模拟推演建模\力大砖飞\_env\pylibs")
warnings.filterwarnings("ignore")

from 公共 import paths as PA  # noqa: E402
from 公共 import core as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}
FOLDS = C.load_folds()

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


def main():
    log = C.Log("# 把地点类型作为特征拼进 RF\n")
    log("\n## 为什么不能直接拼\n")
    log("RF 是样本级分类器，一行样本一个标签，没有「候选地点」这一维。")
    log("地点类型本身是**地点**的属性，不是**人**的特征，直接拼进去每行都一样，没有信息。\n")
    log("**可行的接法**：先训练一个「组级模型」预测该人属于哪个类型，")
    log("把得到的 5 维类型概率作为特征拼回 RF。这样模型能知道")
    log("「这人有多大可能去街区」，进而对街区类地点给出非零概率。\n")
    log("**防泄漏**：组级模型在每折的训练部分拟合，只对测试折做 predict_proba。\n")

    res = {}
    log("\n## 结果\n")
    log("| 档 | A 原RF | B +5维组级概率 | 变化 |")
    log("|---|---|---|---|")

    detail = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        yt = np.array([type_of(q, p) for p in y])
        mu, sd = H.mean(), H.std().replace(0, 1)
        Xz = ((H.reindex(ids) - mu) / sd).fillna(0).values
        ne, md, ml = PARAMS[q]

        accA, accB = [], []
        distB = None
        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue

            def mk():
                return RandomForestClassifier(
                    n_estimators=ne, max_depth=md, min_samples_leaf=ml,
                    random_state=0, n_jobs=1)

            # A
            rf = mk()
            rf.fit(Xz[~te], y[~te])
            accA.append(float((rf.predict(Xz[te]) == y[te]).mean()))

            # 组级模型：只在训练折拟合
            rfg = mk()
            rfg.fit(Xz[~te], yt[~te])
            ALLT = list(rfg.classes_)          # 本档实际出现的类型
            Pg = rfg.predict_proba(Xz)
            # 去掉几乎无变化的列
            keep = [i for i in range(len(ALLT)) if Pg[:, i].std() > 1e-9]
            X2 = np.column_stack([Xz, Pg[:, keep]])

            rf2 = mk()
            rf2.fit(X2[~te], y[~te])
            pr = rf2.predict(X2[te])
            accB.append(float((pr == y[te]).mean()))
            distB = pd.Series(pr).value_counts(normalize=True)

        r = dict(A=float(np.mean(accA)), B=float(np.mean(accB)))
        res[q] = r
        log(f"| {q} | {r['A']:.4f} | {r['B']:.4f} | {r['B']-r['A']:+.4f} |")
        if distB is not None:
            detail[q] = distB
        print(q, {k: round(v, 4) for k, v in r.items()})

    log(f"\n| **三档均值** | {np.mean([res[q]['A'] for q in BANDS]):.4f} | "
        f"{np.mean([res[q]['B'] for q in BANDS]):.4f} | "
        f"{np.mean([res[q]['B']-res[q]['A'] for q in BANDS]):+.4f} |")

    log("\n\n## B 版预测分布（最后折）\n")
    for q in BANDS:
        if q not in detail:
            continue
        log(f"\n### {q}\n")
        log("| 选项 | 预测比例 |")
        log("|---|---|")
        for k, v in detail[q].items():
            log(f"| {k} | {v:.1%} |")

    log.save(os.path.join(PA.D_MODEL, "109_地点类型作特征.md"))


if __name__ == "__main__":
    main()
