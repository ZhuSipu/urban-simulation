# -*- coding: utf-8 -*-
"""40_signal_probe.py — 决定性诊断：q39/q40 里到底有没有信号

背景
  A 块（142 维，第 1–21 题全部）在 q39 上 0.2702，几乎等于多数类 0.2711。
  这不正常——21 道题里应该有些东西。三种可能：
    (a) 数据里确实没有信号（真结论）
    (b) 编码方式抹掉了信号（one-hot + 中位数填补有问题）
    (c) 信号存在但很弱，被交叉验证的随机性淹没

  用三种互补的、不依赖模型假设的方法回答：

  P1. 互信息 I(X; Y)
      非参数，直接测每个特征与标签的统计依赖。若最大互信息接近 0，
      说明确实没有信号。

  P2. 置换检验的零分布
      把标签随机打乱 100 次，重新跑 A0|rf 的 7 折，
      得到「无信号时能碰巧拿到多高」。真实值与这个零分布比，
      才知道 0.2747 vs 0.2711 是不是噪声。

  P3. 上界检验：用一个**明显过强**的模型
      每个目标在训练折上做 1-最近邻（几乎记忆化），
      它的训练集准确率接近 1，测试集准确率就是「信号的可达上限」。

产出 out/40_probe.md / 40_probe.csv
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M   # 会注册 LIB1/LIB2 路径
import data as D

E = importlib.import_module("00_env")

from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import KNeighborsClassifier
d = M.D_()
B, _ = M.blocks()

LOG = D.Log()
LOG("# 40 决定性诊断：q39/q40 里到底有没有信号\n")
LOG("A 块（142 维，第 1–21 题全部）在 q39 上只比多数类高 0.0036，这很不正常。")
LOG("用三种不依赖模型假设的方法回答。\n")

# ---------------------------------------------------------------- P1 互信息
LOG("## P1 互信息（Mutual Information）\n")
LOG("互信息衡量特征与标签的统计依赖，不假设任何函数形式。")
LOG("单位是 nats，与标签熵之比可理解为「能被这个特征解释的不确定性比例」。\n")
LOG("| 目标 | 标签熵 H(Y) | 最大单特征 MI | MI/H | 特征名 |")
LOG("|---|---|---|---|---|")

EPS = 1e-4
rows = []
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    vc = pd.Series(y).value_counts(normalize=True).values
    H = float(-(vc * np.log(vc)).sum())
    X = B["A"].astype(float)
    # 互信息不接受 NaN：用中位数填补
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xi = np.where(np.isnan(X), med[None, :], X)
    mi = mutual_info_classif(Xi, y, discrete_features=False, random_state=0, n_neighbors=5)
    j = int(np.argmax(mi))
    fname = d.cols_A[j] if j < len(d.cols_A) else f"col{j}"
    LOG(f"| {t} | {H:.4f} | {mi.max():.4f} | {mi.max()/H:.4f} | `{fname}` |")
    rows.append(dict(target=t, H=H, max_mi=float(mi.max()), ratio=float(mi.max() / H),
                     top_feat=fname))
    print(f"{t}: H={H:.4f} maxMI={mi.max():.4f} ratio={mi.max()/H:.4f} feat={fname}")
LOG("")
LOG("> 判读：MI/H < 0.01 基本等于独立；0.01–0.05 是弱依赖；> 0.05 才值得建模。\n")

# ---------------------------------------------------------------- P2 置换零分布
LOG("\n## P2 置换检验：无信号时能碰巧拿到多高\n")
LOG("把标签随机打乱 100 次，重新跑 A0|rf 的 7 折。")
LOG("真实成绩若落在零分布内部，就是噪声。\n")
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

X0 = B["A0"]
rng = np.random.default_rng(0)
LOG("| 目标 | 真实成绩 | 置换均值 | 置换 95% 分位 | 经验 p |")
LOG("|---|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    real = []
    for te, tr in d.folds:
        m = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                 max_features="sqrt", random_state=0, n_jobs=1))
        m.fit(X0[tr], y[tr])
        real.append(float((m.predict(X0[te]) == y[te]).mean()))
    real_mean = float(np.mean(real))
    null = []
    for b in range(100):
        yp = y.copy()
        rng.shuffle(yp)
        accs, base = [], []
        for te, tr in d.folds:
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(X0[tr], yp[tr])
            accs.append(float((m.predict(X0[te]) == yp[te]).mean()))
            vc = pd.Series(yp[tr]).value_counts()
            base.append(float((np.full(len(te), vc.index[0]) == yp[te]).mean()))
        null.append(float(np.mean(accs) - np.mean(base)))   # 相对多数类的增益
    null = np.array(null)
    gain = real_mean - float(np.mean(base))
    p = float((null >= gain).mean())
    LOG(f"| {t} | {real_mean:.4f} (增益 {gain:+.4f}) | {null.mean():+.4f} | "
        f"{np.percentile(null,95):+.4f} | {p:.2f} |")
    print(f"{t}: real={real_mean:.4f} gain={gain:+.4f} null95={np.percentile(null,95):+.4f} p={p:.2f}")
LOG("")
LOG("> 注意：真实成绩本身包含「猜多数类也有一部分对」的成分，")
LOG("> 所以对比的是**相对多数类的增益**，不是绝对准确率。\n")

# ---------------------------------------------------------------- P3 过强模型
LOG("\n## P3 上界：用 1-最近邻（几乎记忆化）看可达极限\n")
LOG("| 目标 | 1-NN 训练集准确率 | 1-NN 折外准确率 | 多数类 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    tr_acc, te_acc = [], []
    for te, tr in d.folds:
        m = KNeighborsClassifier(n_neighbors=1, n_jobs=1)
        m.fit(X0[tr], y[tr])
        tr_acc.append(float((m.predict(X0[tr]) == y[tr]).mean()))
        te_acc.append(float((m.predict(X0[te]) == y[te]).mean()))
    vc = pd.Series(y).value_counts()
    LOG(f"| {t} | {np.mean(tr_acc):.4f} | {np.mean(te_acc):.4f} | {vc.iloc[0]/len(y):.4f} |")
    print(f"{t}: 1NN train={np.mean(tr_acc):.4f} test={np.mean(te_acc):.4f}")
LOG("")
LOG("> 1-NN 训练集接近 1、折外仍接近多数类 → 特征空间中同类样本**不聚集**，")
LOG("> 这是「没有可利用信号」的强证据。\n")

pd.DataFrame(rows).to_csv(E.ppath("40_probe.csv"), index=False, encoding="utf-8-sig")
LOG.save(E.ppath("40_probe.md"))
