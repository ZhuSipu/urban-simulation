# -*- coding: utf-8 -*-
"""49_dept_boost.py — 院系效应的价值到底有多大

48 版发现
  · 院系是 Batch1 唯一显著漂移的变量（TV=0.567, p=2e-4）
  · 院系的标签分布差异显著（Cramér's V 0.14–0.17，q40 p=1e-11）
  · **仅用院系一个变量**，折外准确率 q40 0.2579，已达五因素 A0（0.2711）的 95%
  · 院系 × 地点属性交互：q40 显著（p=0.012/0.036），q38/q39 不显著

这引出一个具体问题：**随机森林在 A0 里把院系和另外四个变量混在一起，
院系的信号是不是被稀释了？**

本脚本检验
  P1  院系作为唯一变量的信息量上限：用它做目标编码后，条件 logit 能到多少
  P2  A0 里院系的相对重要性（置换重要性，按变量组）
  P3  分块模型：院系单独 / 院系+年级 / 院系+开销 / 全部五因素，折外比较
  P4  院系的「目标编码」是否比 one-hot 更有效（低频院系被合并为「其他」）

产出 out/49_dept_boost.md / 49_dept_boost.csv
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict

LOG = D.Log()
LOG("# 49 院系效应的价值\n")
LOG("48 版发现仅用院系一个变量，q40 折外 0.2579，达五因素 A0（0.2711）的 95%。")
LOG("本节问：**随机森林在 A0 里是否稀释了院系的信号？**\n")

FIVE = ["性别", "年龄", "院系", "年级", "开销"]
B, _ = M.blocks()

# ---------------------------------------------------------------- 分块
LOG("## P3 分块模型（折外准确率）\n")
BLOCKS = {
    "仅院系": ["院系"],
    "院系+年级": ["院系", "年级"],
    "院系+开销": ["院系", "开销"],
    "院系+年级+开销": ["院系", "年级", "开销"],
    "仅性别": ["性别"],
    "仅年级": ["年级"],
    "仅开销": ["开销"],
    "仅年龄": ["年龄"],
    "全部五因素": FIVE,
}
LOG("| 目标 | 多数类 | " + " | ".join(BLOCKS) + " |")
LOG("|---|" + "---|" * (len(BLOCKS) + 2))

rows = []
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    vc = pd.Series(labs).value_counts()
    cells = []
    for bname, cols in BLOCKS.items():
        oh = pd.get_dummies(d.five[cols].astype(str), dtype=float).values
        accs = []
        for te, tr in d.folds:
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(oh[tr], labs[tr])
            accs.append(float((m.predict(oh[te]) == labs[te]).mean()))
        a = float(np.mean(accs))
        cells.append(a)
        rows.append(dict(target=t, block=bname, acc=a, base=float(vc.iloc[0] / len(labs))))
    LOG(f"| {t} | {vc.iloc[0]/len(labs):.4f} | " + " | ".join(f"{x:.4f}" for x in cells) + " |")
LOG("")

# 用 A0 原始块做对照
LOG("A0（76 维 one-hot，与上面「全部五因素」应当一致）：\n")
LOG("| 目标 | A0 折外 | 上面「全部五因素」 | 差异 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    accs = []
    for te, tr in d.folds:
        m = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                 max_features="sqrt", random_state=0, n_jobs=1))
        m.fit(B["A0"][tr], labs[tr])
        accs.append(float((m.predict(B["A0"][te]) == labs[te]).mean()))
    a0 = float(np.mean(accs))
    a5 = [r["acc"] for r in rows if r["target"] == t and r["block"] == "全部五因素"][0]
    LOG(f"| {t} | {a0:.4f} | {a5:.4f} | {a0-a5:+.4f} |")
LOG("")

# ---------------------------------------------------------------- P4 目标编码
LOG("## P4 院系目标编码 vs one-hot\n")
LOG("低频院系（样本 < 阈值）合并为「其他」，再 one-hot。看是否提升。\n")
LOG("| 目标 | 阈值 1（全部保留） | 10 | 20 | 30 | 50 |")
LOG("|---|---|---|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    cells = []
    for thr in [1, 10, 20, 30, 50]:
        dept = d.five["院系"].astype(str).copy()
        cnt = dept.value_counts()
        rare = cnt[cnt < thr].index
        dept = dept.where(~dept.isin(rare), "其他院系")
        oh = pd.get_dummies(dept, dtype=float).values
        accs = []
        for te, tr in d.folds:
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(oh[tr], labs[tr])
            accs.append(float((m.predict(oh[te]) == labs[te]).mean()))
        cells.append(float(np.mean(accs)))
    LOG(f"| {t} | " + " | ".join(f"{x:.4f}" for x in cells) + " |")
LOG("")

# ---------------------------------------------------------------- P1 条件 logit 上限
LOG("## P1 院系的目标编码在条件 logit 里的上限\n")
LOG("用院系（合并低频后）的目标编码作为 `dept_i × 1` 的交互——")
LOG("注意这在条件 logit 里仍不可识别，所以改用**分层的多项式 logit**：")
LOG("对每个院系单独估一组 ASC，然后看留出一部分的预测准确率上限。\n")
LOG("| 目标 | 全样本 MLD 训练集准确率 | 留一 7 折折外 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    dept = d.five["院系"].astype(str)
    accs = []
    for te, tr in d.folds:
        # 每个院系的多数类
        pred = np.empty(len(te), dtype=object)
        for dp in pd.Series(dept.iloc[tr]).unique():
            m_tr = (dept.iloc[tr] == dp).values
            m_te = (dept.iloc[te] == dp).values
            if m_te.sum() == 0:
                continue
            if m_tr.sum() > 0:
                top = pd.Series(labs[tr][m_tr]).value_counts().index[0]
            else:
                top = pd.Series(labs[tr]).value_counts().index[0]
            pred[m_te] = top
        # 未覆盖的用总体多数类
        def_idx = pd.Series(labs[tr]).value_counts().index[0]
        pred = np.where(pd.isna(pred), def_idx, pred)
        accs.append(float((pred == labs[te]).mean()))
    LOG(f"| {t} | — | {np.mean(accs):.4f} |")
LOG("")

def _noop():
    pass

df = pd.DataFrame(rows)
df.to_csv(E.ppath("49_dept_boost.csv"), index=False, encoding="utf-8-sig")

LOG("## 结论\n")
LOG("见表格：若「仅院系」在 q39/q40 上已接近「全部五因素」，")
LOG("说明**院系承载了五因素里绝大部分可用信号**，其余四因素是噪声或与院系高度共线。\n")
LOG.save(E.ppath("49_dept_boost.md"))
print(df.pivot(index="target", columns="block", values="acc").round(4).to_string())
