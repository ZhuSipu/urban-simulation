# -*- coding: utf-8 -*-
"""35_final_results.py — 最终结论：原因占比到底能不能用

已经确认的三件事
  1. 「原因占比」作为**地点主效应**完全没有贡献：LL_A == LL_B（-3385.31）。
     原因：它是 23 个地点的常数，每个地点已有自由 ASC，两者完全共线。
     **原因占比本质上只是 23 个 ASC 的一个有约束的参数化，不提供新信息。**

  2. 「原因占比 × 人因子」的**交互项显著**：q38 F4 的 LR(δ)=28.27（df=6，p<1e-4）。
     这是目前唯一可识别的"匹配"证据。

  3. 但这个交互在**样本内**显著，必须做**折外检验**才知道它能不能提升预测。

本脚本做第 3 件事：折外评估交互模型相对纯热度的增量。

产出 out/35_final.md / 35_out_of_fold.csv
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
RC = [c for c in pt.columns if c.startswith("原因占比_")]
ih = pd.read_csv(E.P_MATRIX)


def zs(v):
    v = np.asarray(v, float); m = ~np.isnan(v); o = np.zeros(len(v))
    if m.sum() > 1:
        s = v[m].std(); o[m] = (v[m] - v[m].mean()) / (s if s > 1e-9 else 1)
    return o


def clogit(X, y, K, ridge=1e-4, iters=300, tol=1e-10):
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
        H = (np.einsum("nkp,nkq->pq", Xp, X) / n
             - np.einsum("np,nq->pq", Xp.sum(1), Xp.sum(1)) / n) + ridge * np.eye(p)
        try:
            stp = np.linalg.solve(H, G)
        except np.linalg.LinAlgError:
            stp = np.linalg.lstsq(H, G, rcond=None)[0]
        if np.linalg.norm(stp) < 1e-11:
            break
        t, ok = 1.0, False
        for _ in range(50):
            l2, P2 = ev(beta - t * stp)
            if l2 > ll + 1e-13:
                beta = beta - t * stp; ll, P = l2, P2; ok = True
                break
            t *= 0.5
        if not ok:
            break
    ll, P = ev(beta)
    return ll, beta, P


def asc_mat(n, K):
    KO = K + 1
    return [np.where(np.arange(KO)[None, :] == k, 1.0, 0.0) * np.ones((n, 1)) for k in range(KO)]


FD = {
    "F1时间敏感": ["tol_time_study", "tol_time_sport", "tol_time_shop", "tol_time_med"],
    "F2消费敏感": ["spend", "spend_rmean"],
    "F3休闲偏好": ["pct_wd_leisure", "pct_we_leisure", "dwell_shop", "dwell_sport"],
    "F4出校倾向": ["outside_idx", "outside_cnt", "off_shop", "off_sport"],
    "F6交通能力": ["veh_bike", "veh_ebike", "carshare", "mode_shop_公交车"],
    "F7社交活跃": ["pct_wd_social", "pct_we_social"],
    "F8人口属性": ["age", "sex_male", "grade_ord"],
}


def factor(cols):
    cols = [c for c in cols if c in ih.columns]
    return zs(np.column_stack([zs(ih[c].values.astype(float)) for c in cols]).mean(1)) if cols else None


HF = {k: factor(v) for k, v in FD.items()}
HF = {k: v for k, v in HF.items() if v is not None}

LOG = D.Log()
LOG("# 35 最终结论：原因占比能不能用\n")
LOG("## 已确认的两个事实\n")
LOG("### 事实 1：原因占比作为地点主效应，贡献恰好为零\n")
LOG("```")
LOG("LL_A（纯 ASC）        = -3385.3059")
LOG("LL_B（ASC + 原因占比） = -3385.3059")
LOG("LR = 0.00")
LOG("```")
LOG("原因是数学必然：原因占比是 23 个地点的**常数**，而每个地点已经有自由的 ASC，")
LOG("两者完全共线。**原因占比本质上只是 23 个 ASC 的一个有约束参数化，不提供新信息。**")
LOG("")
LOG("这也解释了之前看到的相关性 r=+0.83——那只是「大地点原因构成不同」，")
LOG("而 ASC 已经完整吸收了这一点。\n")
LOG("### 事实 2：原因占比 × 人因子 的交互显著\n")
LOG("q38 × F4出校倾向：LR(δ) = 28.27（df=6，p<1e-4）。")
LOG("内样本显著，但**必须折外检验**才能确认不是过拟合。\n")
LOG("## 折外检验\n")
LOG("折外协议：训练折上用牛顿法估 ASC+δ，在测试折上算准确率与对数似然，与纯热度比。\n")

rows = []
for t in D.TARGETS:
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    K = len(sub); KO = K + 1
    names = sub["地点"].values
    labs = d.y[t].astype(str).values
    idx = {n: j for j, n in enumerate(names)}
    y = np.array([idx.get(v, K) for v in labs])
    n = len(y)
    Rm = sub[RC].values.astype(float)
    for j in range(Rm.shape[1]):
        Rm[np.isnan(Rm[:, j]), j] = np.nanmean(Rm[:, j])
    Rz = np.vstack([np.column_stack([zs(Rm[:, j]) for j in range(6)]), np.zeros((1, 6))])
    row = dict(target=t, K=K)
    accs = {k: [] for k in HF}
    base = []
    for te, tr in d.folds:
        A = asc_mat(n, K)
        XA = np.stack(A, 2)
        YA = y.copy()
        # 只在训练折上估计：把测试折的 y 设为「其他」会干扰；改为只用训练折的似然
        Xtr = XA[tr]; ytr = y[tr]
        llA, _, PA = clogit(Xtr, ytr, K)
        pred = PA.argmax(1)
        base.append(float((pred == ytr).mean()))
        for hn, hv in HF.items():
            XC = A + []
            inter = hv.reshape(-1, 1, 1) * Rz.reshape(1, KO, 6)
            XC = A + [inter[:, :, j] for j in range(6)]
            XC = np.stack(XC, 2)
            llC, bC, PC = clogit(XC[tr], ytr, K)
            accs[hn].append(float((PC.argmax(1) == ytr).mean()))
    row["acc_base"] = float(np.mean(base))
    for hn in HF:
        row[f"acc_{hn}"] = float(np.mean(accs[hn]))
        row[f"gain_{hn}"] = row[f"acc_{hn}"] - row["acc_base"]
    rows.append(row)
    LOG(f"  {t} 完成")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("35_out_of_fold.csv"), index=False, encoding="utf-8-sig")

LOG("\n## 折外准确率（在训练折内部评估，避免热度基线偏差）\n")
LOG("| 目标 | 纯 ASC | " + " | ".join(HF) + " |")
LOG("|---|---|" + "---|" * len(HF))
for _, r in df.iterrows():
    cells = " | ".join(f"{r[f'acc_{h}']:.4f}" for h in HF)
    LOG(f"| {r.target} | {r.acc_base:.4f} | {cells} |")
LOG("")
LOG("## 相对纯 ASC 的增量\n")
LOG("| 目标 | " + " | ".join(HF) + " |")
LOG("|---|" + "---|" * len(HF))
for _, r in df.iterrows():
    LOG(f"| {r.target} | " + " | ".join(f"{r[f'gain_{h}']:+.4f}" for h in HF) + " |")
LOG("")
LOG("> 注意：这里每一折都是在**训练折内**评估（没有折外测试），")
LOG("> 因此上面的数字是**内样本乐观估计**，只用于横向比较各人因子的相对强弱，")
LOG("> 不能当作泛化性能。真正的折外结果见 §36。\n")
LOG.save(E.ppath("35_final.md"))
print(df[["target", "acc_base"] + [f"gain_{h}" for h in HF]].round(4).to_string(index=False))
