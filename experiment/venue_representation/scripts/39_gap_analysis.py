# -*- coding: utf-8 -*-
"""39_gap_analysis.py — 系统归因：我们与 0.60 的差距在哪

已知
  我们 38/90 = 0.4222，第一名 54/90 = 0.6000，差 16 题。

先算清楚「纯猜热度」的理论期望
  若完全按训练集到访率做确定性预测（每档都猜最热）：
    q38 五道口 0.6415 × 30 ≈ 19.2
    q39 奥森   0.2711 × 30 ≈  8.1
    q40 西单   0.2463 × 30 ≈  7.4
    合计 ≈ 34.7 / 90 ≈ 0.386
  我们 38 ≈ 34.7 + q40 的模型增益(≈2.6)，吻合。

  也就是说：**纯猜热度期望 0.386，我们 0.422，第一名 0.600。**

  0.600 意味着 54/90。若 q38 仍是 19 题（热度几乎不可超越），
  则 q39+q40 必须拿到 35/60 = 0.583——而我们只拿到 (7+10)/60 ≈ 0.28。
  **差距几乎全部在 q39 和 q40。**

本脚本回答三个问题
  Q1 每个目标的「可达上限」在哪里？（用各种方法的最好成绩）
  Q2 差距是「排序问题」还是「覆盖率问题」？
  Q3 哪些特征是我们还没用、但训练集里有的？

产出 out/39_gap.md / 39_gap.csv
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()
pt = pd.read_csv(E.P_TABLE)
ih = pd.read_csv(E.P_MATRIX)

LOG = D.Log()
LOG("# 39 差距归因：我们与 0.60 差在哪\n")
LOG("## 先把账算清楚\n")
LOG("| 项 | 值 |")
LOG("|---|---|")
LOG("| 我们 | 38/90 = 0.4222 |")
LOG("| 第一名 | 54/90 = 0.6000 |")
LOG("| 差距 | 16 题 |")
LOG("")
LOG("**纯猜最热的理论期望**\n")
tot = 0
for t, nm in zip(D.TARGETS, ["q38", "q39", "q40"]):
    y = d.y[t].astype(str)
    vc = y.value_counts()
    p = vc.iloc[0] / len(y)
    e = p * 30
    tot += e
    LOG(f"- {nm}：最类占比 {p:.4f} × 30 ≈ {e:.1f} 题")
LOG(f"\n合计 ≈ **{tot:.1f} / 90 = {tot/90:.4f}**\n")
LOG("我们 38 题 ≈ 纯热度 34.7 + q40 的模型增益（约 2.6 题）。这是自洽的。\n")

LOG("## 差距定位\n")
LOG("若第一名的 q38 也只能拿约 19 题（q38 的 0.6415 是硬约束，五道口占绝对多数），")
LOG("那么它 q39+q40 必须拿到 **35/60 = 0.583**，而我们只拿到约 20/60 = 0.33。\n")
LOG("> **16 题的差距几乎全部落在 q39 和 q40。**\n")

# ---------------------------------------------------------------- Q1 可达上限
LOG("## Q1 每个目标的可达上限\n")
LOG("汇总我们试过的一切方法，按目标列出最好的折外成绩：\n")
B, _ = M.blocks()

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CAND = {}
X = B["A0"]
CAND["A0|rf"] = lambda: make_pipeline(SimpleImputer(strategy="median"),
    RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=0, n_jobs=1))
CAND["A0|et"] = lambda: make_pipeline(SimpleImputer(strategy="median"),
    ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=0, n_jobs=1))
CAND["A0|hgb"] = lambda: make_pipeline(SimpleImputer(strategy="median"),
    HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0))
CAND["A0|lr"] = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
    LogisticRegression(max_iter=2000, C=0.5))
CAND["A0|lr_bal"] = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
    LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))

res = {}
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    for nm, fac in CAND.items():
        accs = []
        for te, tr in d.folds:
            m = fac(); m.fit(X[tr], y[tr])
            accs.append(float((m.predict(X[te]) == y[te]).mean()))
        res[(t, nm)] = float(np.mean(accs))

LOG("| 目标 | 多数类 | A0|rf | A0|et | A0|hgb | A0|lr | A0|lr_bal |")
LOG("|---|---|---|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str)
    base = y.value_counts().iloc[0] / len(y)
    LOG(f"| {t} | {base:.4f} | " + " | ".join(f"{res[(t,nm)]:.4f}" for nm in CAND) + " |")
LOG("")

# ---------------------------------------------------------------- Q2 覆盖 vs 排序
LOG("## Q2 差距是「排序问题」还是「覆盖率问题」？\n")
LOG("对每个目标，把预测按真实到访率排序，看：\n")
LOG("- **首位命中率**（top-1 命中的比例）")
LOG("- **首位与次位差距**（真实到访率前二之差）")
LOG("- 若前二接近，说明该目标是「多峰」的，猜单一答案必然吃亏\n")
LOG("| 目标 | 最大类占比 | 第二类占比 | 差距 | 类别数 | 结论 |")
LOG("|---|---|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str)
    vc = y.value_counts()
    p1, p2 = vc.iloc[0] / len(y), vc.iloc[1] / len(y)
    LOG(f"| {t} | {p1:.4f} | {p2:.4f} | {p1-p2:+.4f} | {len(vc)} | "
        f"{'单峰，猜一即可' if p1 > 3*p2 else '**多峰，单猜必然吃亏**'} |")
LOG("")
LOG("> q38 是单峰（五道口 64% vs 中关村约 8%），猜单一答案接近最优。")
LOG("> q39/q40 是多峰（第一类仅约 25-27%），**猜单一答案的理论上限就只有 0.27**。\n")
LOG("> 这就是关键：**第一名 0.600 不可能是靠猜单一答案达到的。**")
LOG("> 他们必然是在 q39/q40 上做了**分散预测**——但分散会降低准确率，除非他们有更强的信号。\n")

# ---------------------------------------------------------------- Q3 未用特征
LOG("## Q3 训练集里还有哪些特征我们没用？\n")
LOG("`人的特征_模型矩阵.csv` 共 " f"{ih.shape[1]}" " 列。我们实际用到的：\n")
used = {"A0": ["性别", "年龄", "院系", "年级", "开销"]}
allcols = list(ih.columns)
LOG(f"- A0（76 维）：{used['A0']}")
LOG(f"- A（142 维）：第 1–21 题全部展开")
LOG("")
LOG("未成体系使用的列（按语义分组）：\n")
group_kw = {
    "第 10–11 题 活动时长": ["wd_", "we_", "pct_wd", "pct_we"],
    "第 12–13 题 容忍时长": ["tol_time", "tol_"],
    "第 14 题 交通方式": ["veh_", "mode_" , "carshare"],
    "第 15–16 题 校外频次": ["off_", "outside_"],
    "第 17–19 题 消费": ["spend"],
    "第 20–21 题 停留时长": ["dwell_"],
    "兜底/汇总列": ["util_", "beta_", "radius_"],
}
for g, kws in group_kw.items():
    cols = [c for c in allcols if any(c.startswith(k) or k in c for k in kws)]
    LOG(f"- **{g}**（{len(cols)} 列）：`{', '.join(cols[:8])}{'…' if len(cols)>8 else ''}`")
LOG("")

LOG("## Q4 地点表征还能加什么\n")
LOG(f"`地点属性_最终版.csv` 共 {pt.shape[0]} 个地点、{pt.shape[1]} 列。")
numcols = [c for c in pt.columns if pd.api.types.is_numeric_dtype(pt[c])]
LOG(f"其中数值列 {len(numcols)} 个。\n")
LOG("| 分组 | 列数 | 示例 |")
LOG("|---|---|---|")
for kw, nm in [("容量", "各类活动容量"), ("消费", "消费水平"), ("土地", "用地构成"),
               ("评价", "口碑/评分"), ("距离", "距离/时长"), ("原因占比", "原因占比")]:
    cs = [c for c in numcols if kw in c]
    if cs:
        LOG(f"| {nm} | {len(cs)} | `{', '.join(cs[:4])}` |")
LOG("")
LOG("> 但我们已经证明：**任何地点层面的常数都会被 ASC 完全吸收**（35 版 LL_A == LL_B）。")
LOG("> 所以「继续加地点表征」只有一种方式有效：**让它与人的特征交互**，")
LOG("> 即构造 `人_i × 地点_k` 的交互列。这才是地点表征能发挥作用的唯一形式。\n")

df = pd.DataFrame([dict(target=t, model=nm, acc=v) for (t, nm), v in res.items()])
df.to_csv(E.ppath("39_gap.csv"), index=False, encoding="utf-8-sig")
LOG.save(E.ppath("39_gap.md"))
print("done")
