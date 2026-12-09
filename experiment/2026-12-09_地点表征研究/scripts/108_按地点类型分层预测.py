# -*- coding: utf-8 -*-
"""
108_按地点类型分层预测.py

用户方向
  q39 现在全猜公园或不出门。若能识别"不是去公园的人"，
  即使不知道具体去哪，剩下随便猜也比现在准。

先验证三件事
  ① 地点能否按类型分组（公园/商场/街区/景观）
  ② 每组真实占比，以及"组内不确定时猜组内最大项"的期望准确率
  ③ 现有模型在"组别"层面的识别精度（组级混淆矩阵）

数学前提
  若给定组 g，猜组内最大项的准确率 = 组内正确人数 / 组内总人数
  随机猜组内任一项的准确率远低于此，所以"随便猜"不是好策略；
  真正有价值的是：**组别判断对了，组内猜最大项**。
  只有当组别判断准确率足够高、且组内最大项占比足够高时，才可能超过基线。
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

# 按功能类型分组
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


def type_of(q, place):
    for t, ps in TYPE[q].items():
        if place in ps:
            return t
    return "其他"


def main():
    log = C.Log("# 按地点类型分层预测\n")
    log("\n## 用户提出的方向\n")
    log("q39 现在全猜公园或不出门。若能识别「不是去公园的人」，")
    log("剩下哪怕随便猜，也比现在准。\n")
    log("先验证数学前提。\n")

    # ---------------- ① 类型分组与占比 ----------------
    log("\n## ① 地点类型分组与真实占比\n")
    for q in BANDS:
        sub = DF[DF["档"] == q]
        vc = sub["标签"].value_counts()
        log(f"\n### {q}（n={len(sub)}）\n")
        log("| 类型 | 真实人数 | 真实占比 | 含地点 |")
        log("|---|---|---|---|")
        for t, ps in TYPE[q].items():
            n = sum(vc.get(p, 0) for p in ps)
            inner = "、".join(f"{p}{vc.get(p,0)}" for p in ps if vc.get(p, 0) > 0)
            log(f"| {t} | {n} | {n/len(sub):.1%} | {inner} |")

    # ---------------- ② 组内猜最大项的期望准确率 ----------------
    log("\n\n## ② 若组别已知，组内猜最大项能得多少分\n")
    log("> 这是「完美分组」的上限\n")
    log("| 档 | 组 | 组内人数 | 组内最大项 | 最大项人数 | 组内准确率 |")
    log("|---|---|---|---|---|---|")
    for q in BANDS:
        sub = DF[DF["档"] == q]
        vc = sub["标签"].value_counts()
        for t, ps in TYPE[q].items():
            n = sum(vc.get(p, 0) for p in ps)
            if n == 0:
                continue
            top = max(ps, key=lambda p: vc.get(p, 0))
            log(f"| {q} | {t} | {n} | {top} | {vc.get(top,0)} | "
                f"{vc.get(top,0)/n:.1%} |")
    log("\n> 组内准确率就是「分组完全正确」时的整体准确率。")

    # ---------------- ③ 现有模型的组级识别精度 ----------------
    log("\n\n## ③ 现有模型在组别层面的识别精度\n")
    log("> 把地点映射成类型，看模型预测的组别与实际组别是否一致\n")
    log("| 档 | 地点级准确率 | 组级准确率 | 提升 |")
    log("|---|---|---|---|")

    # ---------------- ④ 两阶段模型实测 ----------------
    log("\n\n## ④ 两阶段模型实测（先分类型，再选地点）\n")
    log("> 第一阶段：RF 预测类型（公园/商业/街区/不出门/其他）")
    log("> 第二阶段：在每个类型的组内，按训练折求出最常去的地点，直接选它\n")
    log("> 若第一阶段对，第二阶段拿组内最大项的分；第一阶段错，全错\n")

    log("| 档 | 单阶段基线 | 两阶段 | 变化 | 组级识别率 |")
    log("|---|---|---|---|---|")

    res = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        yt = np.array([type_of(q, p) for p in y])
        mu, sd = H.mean(), H.std().replace(0, 1)
        Xz = ((H.reindex(ids) - mu) / sd).fillna(0).values
        ne, md, ml = PARAMS[q]

        acc1, acc2, accg = [], [], []
        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue
            # 单阶段
            rf = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                        min_samples_leaf=ml, random_state=0,
                                        n_jobs=1)
            rf.fit(Xz[~te], y[~te])
            p1 = rf.predict(Xz[te])
            acc1.append(float((p1 == y[te]).mean()))

            # 两阶段
            rf2 = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                         min_samples_leaf=ml, random_state=0,
                                         n_jobs=1)
            rf2.fit(Xz[~te], yt[~te])
            pt = rf2.predict(Xz[te])
            accg.append(float((pt == yt[te]).mean()))
            # 每个类型在训练折里最常去的地点
            best = {}
            for t in set(yt[~te]):
                m = yt[~te] == t
                if m.sum() > 0:
                    best[t] = pd.Series(y[~te][m]).value_counts().index[0]
            p2 = np.array([best.get(t, "其他") for t in pt])
            acc2.append(float((p2 == y[te]).mean()))

        r = dict(base=float(np.mean(acc1)), two=float(np.mean(acc2)),
                 grp=float(np.mean(accg)))
        res[q] = r
        log(f"| {q} | {r['base']:.4f} | {r['two']:.4f} | "
            f"{r['two']-r['base']:+.4f} | {r['grp']:.4f} |")
        print(q, {k: round(v, 4) for k, v in r.items()})

    log(f"\n| **均值** | {np.mean([res[q]['base'] for q in BANDS]):.4f} | "
        f"{np.mean([res[q]['two'] for q in BANDS]):.4f} | "
        f"{np.mean([res[q]['two']-res[q]['base'] for q in BANDS]):+.4f} | "
        f"{np.mean([res[q]['grp'] for q in BANDS]):.4f} |")

    log("\n\n## 关键判读\n")
    log("两阶段高于单阶段 = 类型先验比地点先验更稳，方向成立。")
    log("两阶段低于单阶段 = 类型识别本身不准，或组内方差太大。")

    log.save(os.path.join(PA.D_MODEL, "108_按地点类型分层预测.md"))


if __name__ == "__main__":
    main()
