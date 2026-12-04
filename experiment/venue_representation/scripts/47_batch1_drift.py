# -*- coding: utf-8 -*-
"""47_batch1_drift.py — 检验假设：Batch1 的 30 人是否是训练集的「特殊子集」

假设
  排行榜第一名 0.600 远超我们用训练集估计的天花板。
  一种可能是：**Batch1 的 30 份问卷本身不是从训练集总体里随机抽的**，
  而是某个特定子群（例如某个院系、某个年级集中）。
  若如此，用「这 30 人之间的相似性」做匹配会比「从 2505 人学规律」更准。

检验
  H1 分布漂移：Batch1 的五因素分布 vs 训练集，卡方 / 总变差距离
  H2 邻居检验：为 Batch1 每个样本找训练集里的 k 近邻，
     看这些邻居的标签分布是否显著偏离总体（这是核心）
  H3 最近邻集中度：Batch1 的邻居是否比随机抽样更集中
  H4 可预测性：如果 H2 成立，用「邻居标签分布」直接预测，看能拿到多少

产出 out/47_batch1.md / 47_batch1.csv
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

ALIAS = {"性别": "1、你的性别是?", "年龄": "2、你的年龄是?", "院系": "3、你的院系是?",
         "年级": "5、你的年级是?", "开销": "9、你每月的开销大约是?"}
five_cols = list(d.five.columns)

b1 = pd.read_excel(os.path.join(E.ROOT, "Batch1_Q_Out.xlsx"))
t1 = pd.DataFrame({c: b1[ALIAS[c]].astype(str) for c in five_cols})

LOG = D.Log()
LOG("# 47 假设检验：Batch1 的 30 人是否是训练集的特殊子集\n")
LOG("## 动机\n")
LOG("排行榜第一名 0.600，远高于我们用训练集估计的天花板（约 0.39–0.42）。")
LOG("一种解释：**Batch1 的 30 份问卷不是从总体随机抽取，而是某个特定子群**。")
LOG("若如此，用「这 30 人之间的相似性」做匹配可能比「从 2505 人学规律」更准。\n")

# ---------------------------------------------------------------- H1 分布漂移
LOG("## H1 分布漂移：Batch1 vs 训练集\n")
LOG("| 变量 | 训练集分布（前 5） | Batch1 分布（前 5） | 卡方 p | 总变差距离 |")
LOG("|---|---|---|---|---|")
for c in five_cols:
    tr = d.five[c].astype(str)
    te = t1[c]
    tr_vc = tr.value_counts()
    te_vc = te.value_counts()
    cats = sorted(set(tr_vc.index) | set(te_vc.index))
    tab = np.array([[tr_vc.get(k, 0) for k in cats], [te_vc.get(k, 0) for k in cats]])
    keep = tab.sum(0) > 0
    tab = tab[:, keep]
    try:
        chi2, p, _, _ = st.chi2_contingency(tab)
    except Exception:
        p = np.nan
    tv = 0.5 * np.abs(tr_vc / len(tr) - te_vc.reindex(cats).fillna(0) / len(te)).sum()
    s_tr = ", ".join(f"{k}:{v}" for k, v in tr_vc.head(5).items())
    s_te = ", ".join(f"{k}:{v}" for k, v in te_vc.head(5).items())
    LOG(f"| {c} | {s_tr} | {s_te} | {p:.4f} | {tv:.3f} |")
LOG("")
LOG("> 总变差距离 0 = 完全相同，1 = 完全不重叠。0.1–0.2 是抽样噪声范围；> 0.3 值得注意。\n")

# ---------------------------------------------------------------- 特征空间
B, _ = M.blocks()
X0 = B["A0"]
train_parts = [pd.get_dummies(d.five[c].astype(str), dtype=float) for c in five_cols]
train_cols = [list(p.columns) for p in train_parts]
train_oh = pd.concat(train_parts, axis=1)
test_oh = pd.DataFrame(0.0, index=range(len(t1)), columns=train_oh.columns)
off = 0
for c, cols_c in zip(five_cols, train_cols):
    col = pd.get_dummies(t1[c], dtype=float)
    for j in cols_c:
        if j in col.columns:
            test_oh.iloc[:, off] = col[j].values
        off += 1
X1 = test_oh.values
assert X1.sum() > 0

from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(np.vstack([X0, X1]))
Xs, Xq = sc.transform(X0), sc.transform(X1)

# ---------------------------------------------------------------- H2 邻居检验
LOG("## H2 邻居检验（核心）\n")
LOG("为 Batch1 每个样本找训练集里最近的 k 个邻居，")
LOG("看这些邻居的标签分布与**训练集总体分布**是否不同。")
LOG("若 Batch1 是特殊子群，其邻居的标签分布应显著偏离总体。\n")

from sklearn.neighbors import NearestNeighbors

labels_by_t = {t: d.y[t].astype(str).values for t in D.TARGETS}
for K_NB in [20, 50, 100]:
    nn = NearestNeighbors(n_neighbors=K_NB, n_jobs=1).fit(Xs)
    dist, idx = nn.kneighbors(Xq)
    LOG(f"### k = {K_NB}\n")
    LOG("| 目标 | 邻居标签分布 | 总体分布 | 总变差距离 | 卡方 p |")
    LOG("|---|---|---|---|---|")
    for t in D.TARGETS:
        y = labels_by_t[t]
        nb_labels = y[idx.ravel()]
        nb_vc = pd.Series(nb_labels).value_counts(normalize=True)
        tot_vc = pd.Series(y).value_counts(normalize=True)
        cats = sorted(set(nb_vc.index) | set(tot_vc.index))
        tv = 0.5 * np.abs(nb_vc.reindex(cats).fillna(0) - tot_vc.reindex(cats).fillna(0)).sum()
        tab = np.array([[nb_vc.reindex(cats).fillna(0).values * 1000],
                        [tot_vc.reindex(cats).fillna(0).values * 1000]])
        try:
            _, p, _, _ = st.chi2_contingency(tab)
        except Exception:
            p = np.nan
        top_nb = ", ".join(f"{k}:{v:.2f}" for k, v in nb_vc.head(3).items())
        top_tot = ", ".join(f"{k}:{v:.2f}" for k, v in tot_vc.head(3).items())
        LOG(f"| {t} | {top_nb} | {top_tot} | {tv:.4f} | {p:.4g} |")
    LOG("")

# ---------------------------------------------------------------- H3 集中度
LOG("## H3 最近邻集中度：Batch1 vs 随机抽样\n")
LOG("把 Batch1 换成 1000 组「随机抽 30 个训练集样本」，比较邻居距离分布。")
LOG("若 Batch1 的距离显著小于随机，说明它确实是训练集里的密集区域。\n")
rng = np.random.default_rng(0)
nn_all = NearestNeighbors(n_neighbors=10, n_jobs=1).fit(Xs)
d_real = nn_all.kneighbors(Xq, return_distance=True)[0].mean()
null = []
for _ in range(200):
    sel = rng.choice(len(Xs), size=len(Xq), replace=False)
    null.append(nn_all.kneighbors(Xs[sel], return_distance=True)[0].mean())
null = np.array(null)
p_conc = float((null <= d_real).mean())
LOG(f"- Batch1 的平均 10-近邻距离：**{d_real:.4f}**")
LOG(f"- 随机抽样 200 次的均值：{null.mean():.4f} ± {null.std():.4f}")
LOG(f"- Batch1 更集中？p = {p_conc:.3f}（越小越集中）")
LOG("")

# ---------------------------------------------------------------- H4 可预测性
LOG("## H4 用邻居标签分布直接预测\n")
LOG("对 Batch1 每个样本，取其 k 近邻的标签众数作为预测，做留一（对 Batch1 内部）评估。")
LOG("注意：Batch1 没有真实标签，所以这里评估的是「邻居一致性」，")
LOG("不是准确率。一致性越高，说明这 30 人在特征空间里越聚团、越可能同质。\n")
for K_NB in [10, 30, 50]:
    nbn = NearestNeighbors(n_neighbors=K_NB, n_jobs=1).fit(Xs)
    dist, idx = nbn.kneighbors(Xq)
    LOG(f"### k = {K_NB}\n")
    LOG("| 目标 | 邻居多数类占比 | 30 人之间的预测一致性 |")
    LOG("|---|---|---|")
    for t in D.TARGETS:
        y = labels_by_t[t]
        preds = []
        agrees = []
        for i in range(len(Xq)):
            vc = pd.Series(y[idx[i]]).value_counts()
            preds.append(vc.index[0])
            agrees.append(vc.iloc[0] / K_NB)
        LOG(f"| {t} | {np.mean(agrees):.4f} | {pd.Series(preds).value_counts(normalize=True).iloc[0]:.4f} |")
    LOG("")

LOG("## 判读\n")
LOG("- H2：邻居标签分布与总体的总变差距离若 < 0.05，说明 **Batch1 不是特殊子群**")
LOG("- H3：若 p_conc > 0.05，说明 Batch1 与随机抽样无差别")
LOG("- H4：若一致性很高，说明邻居预测几乎总指向同一类，无法提供区分度\n")
LOG.save(E.ppath("47_batch1.md"))
print("done")
