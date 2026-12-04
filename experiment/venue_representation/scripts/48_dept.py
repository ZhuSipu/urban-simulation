# -*- coding: utf-8 -*-
"""48_dept.py — 院系是唯一显著漂移的变量：它能否用于预测

47 版发现
  Batch1 的 30 人在五因素里，只有「院系」显著偏离训练集总体
    （总变差距离 0.567，卡方 p=2e-4；其他变量 0.14–0.20，p>0.11）
  Batch1 里工程物理系 7 人、计算机系 3 人，而训练集最大的院系是电子工程系 166 人。

这提示两件事
  1. 院系这个变量此前被我埋在 A0 的 76 维 one-hot 里，从未单独审视
  2. 若院系真的与选择偏好相关，它在测试集上的分布漂移会直接损害泛化

本脚本回答
  Q1  院系单独作为预测变量有多强？（每个院系的标签分布差异）
  Q2  院系的效应是否被其他变量混淆？（控制年级/性别/开销后还有没有）
  Q3  只用院系 vs 用五因素，哪个更强？
  Q4  院系×目标的交叉表能否看出具体模式？

产出 out/48_dept.md / 48_dept.csv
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

LOG = D.Log()
LOG("# 48 院系效应：唯一显著漂移的变量\n")
LOG("47 版发现 Batch1 的 30 人只在**院系**上显著偏离训练集（TV=0.567, p=2e-4），")
LOG("其余四因素 TV 仅 0.14–0.20。这提示院系值得单独审视。\n")

LOG("## Q1 每个院系的标签分布差异\n")
LOG("| 目标 | 院系数 | 卡方 p | Cramér's V | 说明 |")
LOG("|---|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str)
    dept = d.five["院系"].astype(str)
    tab = pd.crosstab(dept, y)
    tab = tab[tab.sum(1) >= 10]        # 只保留样本数 ≥10 的院系
    chi2, p, dof, _ = st.chi2_contingency(tab)
    n = tab.values.sum()
    v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    LOG(f"| {t} | {tab.shape[0]} | {p:.4g} | {v:.4f} | {'**显著**' if p<0.05 else '不显著'} |")
LOG("")
LOG("> Cramér's V：0.1 弱、0.3 中等、0.5 强。\n")

LOG("## Q2 院系作为个人属性，在条件 logit 里可识别吗\n")
LOG("**不能。** 这是必须写清楚的一点：")
LOG("`U_ik = ASC_k + γ·dept_i` 中，`γ·dept_i` 对同一个人 i 的所有候选 k 是**同一个常数**，")
LOG("在 softmax 里完全抵消。所以 `ASC + γ·dept` 与 `ASC` 的 LL **必然相等**，")
LOG("LR 恒为 0——这不是程序错误，是模型结构决定的不可识别。")
LOG("（我在 34 版已经踩过同一个坑：`γ·h_i` 不可识别；这里又重犯了一次，应当记入缺陷清单。）\n")
LOG("**正确的做法是把个人属性做成交互项** `dept_i × v_k`，让它在不同候选上有不同取值。\n")

LOG("## Q2b 院系 × 地点属性 的交互（可识别形式）\n")
LOG("用 `院系 one-hot × 地点热度`、`院系 one-hot × 地点消费水平` 构造交互，")
LOG("这样才能检验「院系本身是否改变选择倾向」。\n")
B, _ = M.blocks()


def zs(v):
    v = np.asarray(v, float); m = ~np.isnan(v); o = np.zeros(len(v))
    if m.sum() > 1:
        s = v[m].std(); o[m] = (v[m] - v[m].mean()) / (s if s > 1e-9 else 1)
    return o


def clogit(X, y, K, ridge=1e-3, iters=500, tol=1e-10):
    """条件 logit，用带正则的牛顿法 + 回溯线搜索。

    修正点（历史上反复出错的地方）
      1. Hessian 加 ridge 并按对角线做尺度均衡，避免 48 维 one-hot 导致病态
      2. 线搜索接受条件用 Armijo，而不是「必须严格变大」
      3. 步长下界受保护，出现极小步长时判为收敛而非失败
    """
    n, KO, p = X.shape
    beta = np.zeros(p)
    Y = np.zeros((n, KO)); Y[np.arange(n), y] = 1.0

    def ev(b):
        V = np.einsum("nkp,p->nk", X, b); V -= V.max(1, keepdims=True)
        P = np.exp(V); P /= P.sum(1, keepdims=True)
        return float((Y * np.log(np.clip(P, 1e-300, 1))).sum()), P

    ll, P = ev(beta)
    for _ in range(iters):
        G = np.einsum("nk,nkp->p", (P - Y), X) / n
        Xp = X * P[:, :, None]
        Hm = (np.einsum("nkp,nkq->pq", Xp, X) / n
              - np.einsum("np,nq->pq", Xp.sum(1), Xp.sum(1)) / n)
        # 尺度均衡：按对角线量级缩放后再求逆
        dg = np.sqrt(np.clip(np.diag(Hm), 1e-8, None))
        Hs = Hm / np.outer(dg, dg) + ridge * np.eye(p)
        gs = G / dg
        try:
            stp = np.linalg.solve(Hs, gs) / dg
        except np.linalg.LinAlgError:
            stp = np.linalg.lstsq(Hs, gs, rcond=None)[0] / dg
        if not np.all(np.isfinite(stp)):
            break
        # Armijo 回溯
        gd = float(G @ stp)
        if gd <= 1e-14:
            break
        t, ok = 1.0, False
        for _ in range(60):
            l2, P2 = ev(beta - t * stp)
            if l2 >= ll - 1e-4 * t * gd:
                beta = beta - t * stp; ll, P = l2, P2; ok = True; break
            t *= 0.5
        if not ok:
            break
    return ll, beta


def asc(n, K):
    KO = K + 1
    return [np.where(np.arange(KO)[None, :] == k, 1.0, 0.0) * np.ones((n, 1)) for k in range(KO)]


from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ALIAS = {"性别": "1、你的性别是?", "年龄": "2、你的年龄是?", "院系": "3、你的院系是?",
         "年级": "5、你的年级是?", "开销": "9、你每月的开销大约是?"}

LOG("| 目标 | 交互形式 | 维度 | LR | df | p |")
LOG("|---|---|---|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    classes = np.array(sorted(pd.Series(labs).unique()))
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[v] for v in labs])
    K = len(classes) - 1
    n = len(y)
    A = asc(n, K)
    ll0, _ = clogit(np.stack(A, 2), y, K)

    # 地点热度（训练集分布，这里用作结构变量，非标签泄漏：仅作地侧常数）
    # 为严格起见，改用地点属性表里的结构性变量
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    venue_names = classes[:K]
    vk_map = {v: i for i, v in enumerate(venue_names)}

    # 取两个地侧结构变量：POI 数量（容量）与消费中位
    def vvec(col):
        vals = []
        for v in venue_names:
            r = sub[sub["地点"] == v]
            x = float(r[col].values[0]) if len(r) and col in sub.columns and pd.notna(r[col].values[0]) else np.nan
            vals.append(x)
        vals = np.array(vals, float)
        med = np.nanmedian(vals)
        vals = np.where(np.isnan(vals), med if np.isfinite(med) else 0.0, vals)
        vals = zs(vals)
        return np.concatenate([vals, [0.0]])

    vcols = []
    for c in ["休闲娱乐容量_500m", "学习科研容量_500m"]:
        if c in sub.columns:
            vcols.append((c, vvec(c)))
    if not vcols:
        # 回退：用序号本身无意义，跳过
        LOG(f"| {t} | （无可用地侧变量） | — | — | — | — |")
        continue

    oh = pd.get_dummies(d.five["院系"].astype(str), dtype=float)
    oh = oh.loc[:, oh.sum() >= 20]      # 只用样本 ≥20 的院系，避免过拟合
    for cname, vv in vcols:
        cols = [oh[c].values.reshape(-1, 1) * vv.reshape(1, K + 1) for c in oh.columns]
        X = np.stack(A + cols, 2)
        ll, _ = clogit(X, y, K)
        LR = 2 * (ll - ll0)
        p = 1 - st.chi2.cdf(max(LR, 0), len(cols))
        LOG(f"| {t} | 院系 × {cname} | {len(cols)} | {LR:.2f} | {len(cols)} | {p:.4g} |")
    LOG("")

LOG("## Q3 只用院系 vs 五因素（折外准确率）\n")
LOG("| 目标 | 多数类 | 仅院系 | 仅性别 | 仅年级 | 仅开销 | 仅年龄 | 五因素 A0 |")
LOG("|---|---|---|---|---|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    out = []
    for var in ["院系", "性别", "年级", "开销", "年龄"]:
        oh = pd.get_dummies(d.five[var].astype(str), dtype=float).values
        accs = []
        for te, tr in d.folds:
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(oh[tr], labs[tr])
            accs.append(float((m.predict(oh[te]) == labs[te]).mean()))
        out.append(float(np.mean(accs)))
    m = make_pipeline(SimpleImputer(strategy="median"),
                      RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                             max_features="sqrt", random_state=0, n_jobs=1))
    acc_all = []
    for te, tr in d.folds:
        m.fit(B["A0"][tr], labs[tr])
        acc_all.append(float((m.predict(B["A0"][te]) == labs[te]).mean()))
    vc = pd.Series(labs).value_counts()
    LOG(f"| {t} | {vc.iloc[0]/len(labs):.4f} | " + " | ".join(f"{x:.4f}" for x in out)
        + f" | {np.mean(acc_all):.4f} |")
LOG("")

LOG("## Q4 院系 × 目标的交叉表（样本 ≥15 的院系）\n")
for t in D.TARGETS:
    y = d.y[t].astype(str)
    dept = d.five["院系"].astype(str)
    tab = pd.crosstab(dept, y, normalize="index")
    cnt = dept.value_counts()
    keep = cnt[cnt >= 15].index
    tab = tab.loc[tab.index.isin(keep)]
    top = tab.max(1).sort_values(ascending=False).head(10)
    LOG(f"\n**{t}**（横向为该院系的标签占比最大值）\n")
    LOG("| 院系 | 样本数 | 最偏好 | 该院系占比 | 总体占比 |")
    LOG("|---|---|---|---|---|")
    tot = y.value_counts(normalize=True)
    for dp, _ in top.items():
        fav = tab.loc[dp].idxmax()
        LOG(f"| {dp} | {cnt[dp]} | {fav} | {tab.loc[dp, fav]:.3f} | {tot.get(fav, 0):.3f} |")
LOG("")
LOG.save(E.ppath("48_dept.md"))
print("done")
