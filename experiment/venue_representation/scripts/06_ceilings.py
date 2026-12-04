# -*- coding: utf-8 -*-
"""06_ceilings.py — 天花板与诊断（回答"为什么打不过多数类"）

A. 类别内一致性：同院系 / 同宿舍 / 同年级的人，q38-40 选得一样吗？
   （若同院系的人选得并不比随机更一致，则任何"人的特征"都不可能提高准确率）

B. 上下界：
   下界 = 多数类
   上界 = 用真值类型/真值地点组等**不可用于真实预测**的信息拟合出的准确率（只作对照）

C. 信息量：用 1–21 题的每个特征单独算与三目标的互信息（条件于类别数），
   并给出置换零分布，标出哪些特征"真的"有关系。

D. 对 q38 的特殊说明：五道口占 64%，其余 8 类共 36%。即使模型能完美区分
   "去五道口 vs 不去"，准确率上限也只有 64% + 36%×(剩余部分的准确率)。

产出 out/06_ceilings.md
"""
from __future__ import annotations

import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd

import common_models as M      # 先 import，它会把 sklearn 的路径挂上
import data as D
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import StratifiedKFold

E = M.E
LOG = D.Log()
d = M.D_()
rng = np.random.default_rng(E.SEED)

LOG("# 06 天花板与诊断\n")

# ------------------------------------------------------------------ A 类别内一致性
LOG("## A. 同一群体内部的标注一致性\n")
LOG("指标：对每个群体（院系/宿舍/年级），计算群体内「两两同标签」的比例，")
LOG("     与打乱标签后的期望比例比较（lift>1 表示组内更一致）。\n")
grp_cols = {"院系": d.five["院系"], "年级": d.five["年级"], "性别": d.five["性别"]}
if "居住地" in d.__dict__:
    grp_cols["居住地"] = d.five["居住地"]
LOG("| 目标 | 分组 | 组数 | 组内一致率 | 打乱后一致率 | lift |")
LOG("|---|---|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].values
    for gname, g in grp_cols.items():
        gv = g.astype(str).values
        same, null = [], []
        for _ in range(20):
            yy = y if not null else rng.permutation(y)
            for key in pd.unique(gv):
                m = gv == key
                if m.sum() < 5:
                    continue
                v = yy[m]
                _, cnt = np.unique(v, return_counts=True)
                p = (cnt * (cnt - 1)) / (len(v) * (len(v) - 1))
                (null if len(same) else same).append((m.sum(), p))
        # 重新算（上面写法有 bug 风险，重来一遍更稳）
        def within(yv):
            tot, num = 0, 0.0
            for key in pd.unique(gv):
                m = gv == key
                if m.sum() < 5:
                    continue
                v = yv[m]
                _, cnt = np.unique(v, return_counts=True)
                num += (cnt * (cnt - 1)).sum()
                tot += len(v) * (len(v) - 1)
            return num / tot
        real = within(y)
        nul = np.mean([within(rng.permutation(y)) for _ in range(20)])
        LOG(f"| {t} | {gname} | {len(pd.unique(gv))} | {real:.4f} | {nul:.4f} | {real/nul:.3f} |")
LOG("")
LOG("> lift≈1 表示「同一个院系/同一个宿舍/同一个年级的人，选的并不比随便拉一群人更一致」。")
LOG("> 只要这一条成立，靠「这个人是谁」来提高准确率就基本不可能。\n")

# ------------------------------------------------------------------ C 单特征互信息
LOG("## C. 单特征互信息（1–21 题每列 vs 三目标）\n")
LOG("互信息受类别数影响，已用 20 次置换给出零分布 95% 分位；标 ★ 表示真实 MI 超过零分布。\n")

cols = d.cols
feat = pd.read_excel(E.CLEAN, usecols=list(range(3, 52)))
data_mi = []
for j, c in enumerate(feat.columns):
    x = feat.iloc[:, j].astype(str).values
    row = {"列": c[:46]}
    for t in D.TARGETS:
        y = d.y[t].values
        mi = mutual_info_score(x, y)
        nul = np.array([mutual_info_score(x, rng.permutation(y)) for _ in range(10)])
        row[t] = mi
        row[t + "_零"] = np.percentile(nul, 95)
        row[t + "_★"] = "★" if mi > np.percentile(nul, 95) else ""
    data_mi.append(row)
mi = pd.DataFrame(data_mi)
for t in D.TARGETS:
    mi[f"{t}_超出比"] = mi[t] / mi[t + "_零"].replace(0, np.nan)
mi.to_csv(E.ppath("06_mutual_info.csv"), index=False, encoding="utf-8-sig")
LOG("按 q40 的 MI/零分布比排序（前 12）：\n")
LOG(D.md_table(mi.sort_values("q40_超出比", ascending=False)[
    ["列", "q38", "q38_★", "q39", "q39_★", "q40", "q40_★", "q40_超出比"]].head(12), floatfmt="{:.4f}"))
LOG("")

# ------------------------------------------------------------------ B 上下界
LOG("## B. 上下界对照（7 折，整体口径）\n")
X = M.blocks()[0]["A"]
med = np.nanmedian(X, axis=0)
X = np.where(np.isnan(X), med, X)
bounds = []
for t in D.TARGETS:
    y = d.y[t].values
    vc = pd.Series(y).value_counts()
    maj = vc.index[0]
    # 上界 1：每个折内用"最优的常数预测"（只能是对训练集多数类），即多数类本身
    # 上界 2：每个测试者被判为"其院系内部最常见的那个地点"（不可用于真实预测，仅作诊断）
    up_dept = []
    for te, tr in d.folds:
        dept = d.five["院系"].values
        pred = np.empty(len(te), dtype=object)
        for i, v in zip(te, dept[te]):
            m = (dept[tr] == v)
            if m.sum() >= 5:
                pred[list(te).index(i)] = pd.Series(y[tr][m]).value_counts().index[0]
            else:
                pred[list(te).index(i)] = pd.Series(y[tr]).value_counts().index[0]
        up_dept.append((pred == y[te]).mean())
    bounds.append(dict(target=t, 多数类=vc.iloc[0] / len(y), 院系内众数=np.mean(up_dept),
                       最大类别占比=vc.iloc[0] / len(y), 类别数=len(vc),
                       其他类占比=pd.Series(y).str.startswith("其他").mean()))
bt = pd.DataFrame(bounds)
LOG(D.md_table(bt, floatfmt="{:.4f}"))
LOG("")
LOG("> 「院系内众数」是在**折内**用训练集的院系-地点对应关系去做，仍需要个人院系信息；")
LOG("> 它衡量的是「只知道院系时能到哪」，不能用来说明模型有效，只能用来定位天花板。\n")

LOG.save(E.ppath("06_ceilings.md"))
