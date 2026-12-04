# -*- coding: utf-8 -*-
"""34_final_choice.py — 修正「γ 不可识别」后的严格检验

先纠一个贯穿 21/26/33 版的设计错误
  我写的
      U_ik = ASC_k + γ·h_i + β·r_k + δ·(h_i·r_k)
  里，`γ·h_i` 对所有候选地点 k 是**同一个常数**，在 softmax 中整体抵消，
  γ 数学上不可识别。因此「控制人特征」这一步从未真正生效，
  得到的 LR_F ≡ LR_R 是伪结果。

正确的条件 logit 只有**随 k 变化的项**才有意义：
      U_ik = ASC_k + β·v_k + δ·(h_i · v_k)
  其中
      ASC_k  地点固定效应（热度）
      β·v_k  地点属性主效应
      δ      人 × 地交互（这才是"匹配"）

因此模型阶梯应为
      M_A : U = ASC_k                      只有热度
      M_B : U = ASC_k + β·v_k              加属性主效应
      M_C : U = ASC_k + β·v_k + δ(h·v)     加交互

  检验 δ≠0：LR = 2(LL_C − LL_B)，df=1
  这才是"什么样的人去什么样的地方"的**唯一可识别形式**。

地点属性 v_k 的两组候选
      R : 原因占比 6 维（第 43 题聚合）
      Q : 客观容量 5 类 × 2 半径

产出 out/34_final_choice.md / 34_final.csv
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


def clogit(X, y, K, ridge=1e-5, iters=200, tol=1e-11):
    """X: (n, K+1, p)，最后一选项为「其他」。牛顿法。"""
    n, KO, p = X.shape
    beta = np.zeros(p)
    Y = np.zeros((n, KO)); Y[np.arange(n), y] = 1.0
    ll = -1e18
    for _ in range(iters):
        V = np.einsum("nkp,p->nk", X, beta)
        V -= V.max(1, keepdims=True)
        P = np.exp(V); P /= P.sum(1, keepdims=True)
        lln = float((Y * np.log(np.clip(P, 1e-300, 1))).sum())
        G = np.einsum("nk,nkp->p", (P - Y), X) / n
        Xp = X * P[:, :, None]
        H = (np.einsum("nkp,nkq->pq", Xp, X) / n
             - np.einsum("np,nq->pq", Xp.sum(1), Xp.sum(1)) / n) + ridge * np.eye(p)
        try:
            stp = np.linalg.solve(H, G)
        except np.linalg.LinAlgError:
            stp = np.linalg.lstsq(H, G, rcond=None)[0]
        t = 1.0
        nb = beta
        ll2 = lln
        for _ in range(40):
            nb = beta - t * stp
            V2 = np.einsum("nkp,p->nk", X, nb)
            V2 -= V2.max(1, keepdims=True)
            P2 = np.exp(V2); P2 /= P2.sum(1, keepdims=True)
            ll2 = float((Y * np.log(np.clip(P2, 1e-300, 1))).sum())
            if ll2 >= lln - 1e-10:
                break
            t *= 0.5
        beta = nb
        if abs(ll2 - lln) < tol * max(1.0, abs(lln)):
            ll = ll2
            break
        ll = ll2
    return ll, beta


def mkX(K, cols):
    """cols: list of (n, K+1) arrays"""
    return np.stack(cols, axis=2)


def asc_mat(n, K):
    KO = K + 1
    out = []
    for k in range(KO):
        c = np.zeros((n, KO)); c[:, k] = 1.0
        out.append(c)
    return out


FD = {
    "F1时间敏感": ["tol_time_study", "tol_time_sport", "tol_time_shop", "tol_time_med"],
    "F2消费敏感": ["spend", "spend_rmean"],
    "F3休闲偏好": ["pct_wd_leisure", "pct_we_leisure", "dwell_shop", "dwell_sport"],
    "F4出校倾向": ["outside_idx", "outside_cnt", "off_shop", "off_sport"],
    "F5学习投入": ["pct_wd_study", "pct_we_study"],
    "F6交通能力": ["veh_bike", "veh_ebike", "carshare", "mode_shop_公交车"],
    "F7社交活跃": ["pct_wd_social", "pct_we_social"],
    "F8人口属性": ["age", "sex_male", "grade_ord"],
}


def factor(cols):
    cols = [c for c in cols if c in ih.columns]
    if not cols:
        return None
    return zs(np.column_stack([zs(ih[c].values.astype(float)) for c in cols]).mean(1))


HF = {k: factor(v) for k, v in FD.items()}
HF = {k: v for k, v in HF.items() if v is not None}

LOG = D.Log()
LOG("# 34 修正 γ 不可识别后的严格检验\n")
LOG("## 纠错：21/26/33 三版共有的设计错误\n")
LOG("我写的 `U_ik = ASC_k + γ·h_i + β·v_k + δ(h_i·v_k)` 中，")
LOG("**`γ·h_i` 对所有候选 k 是同一个常数，在 softmax 中整体抵消，γ 不可识别。**")
LOG("因此「控制人特征」这一步从未真正生效，此前得到的 `LR_F ≡ LR_R` 是伪结果。\n")
LOG("条件 logit 里只有**随 k 变化**的项才有意义：\n")
LOG("```")
LOG("M_A : U_ik = ASC_k                      只有热度")
LOG("M_B : U_ik = ASC_k + β·v_k              加地点属性")
LOG("M_C : U_ik = ASC_k + β·v_k + δ·(h_i·v_k) 加人×地交互")
LOG("```")
LOG("检验 `δ≠0`：`LR = 2(LL_C − LL_B)`，df=1。**这才是匹配的唯一可识别形式。**\n")

rows = []
for t in D.TARGETS:
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    K = len(sub); KO = K + 1
    names = sub["地点"].values
    labs = d.y[t].astype(str).values
    idx = {n: j for j, n in enumerate(names)}
    y = np.array([idx.get(v, K) for v in labs])
    n = len(y)
    A = asc_mat(n, K)

    # 原因占比矩阵（缺失补地点均值），压成 6 维直接用
    Rm = sub[RC].values.astype(float)
    for j in range(Rm.shape[1]):
        Rm[np.isnan(Rm[:, j]), j] = np.nanmean(Rm[:, j])
    Rz2 = np.column_stack([zs(Rm[:, j]) for j in range(Rm.shape[1])])   # K × 6
    Rz = np.vstack([Rz2, np.zeros((1, 6))])                             # (K+1) × 6，「其他」= 0

    # 模型 B：属性主效应（6 维）
    XB = A + [np.tile(Rz[:, j], (n, 1)) for j in range(6)]
    llB, bB = clogit(mkX(K, XB), y, K)

    LOG(f"\n**{t}**：LL_A（纯热度）与 LL_B（+原因占比）")
    llA, _ = clogit(mkX(K, A), y, K)
    LR_AB = 2 * (llB - llA)
    LOG(f"- LL_A={llA:.2f}，LL_B={llB:.2f}，LR={LR_AB:.2f}，"
        f"p={1-st.chi2.cdf(max(LR_AB,0),6):.4g}（df=6）")
    LOG(f"- β（6 个原因维度）：{np.round(bB[-6:], 3).tolist()}")
    LOG("")
    LOG("| 人因子 | LL_C | δ | LR(δ) | p |")
    LOG("|---|---|---|---|---|")
    for hn, hv in HF.items():
        XC = A + [np.tile(Rz[:, j], (n, 1)) for j in range(6)]
        inter = hv.reshape(-1, 1, 1) * Rz.reshape(1, KO, 6)   # n × (K+1) × 6
        XC.extend([inter[:, :, j] for j in range(6)])
        llC, bC = clogit(mkX(K, XC), y, K)
        LR = 2 * (llC - llB)
        p = 1 - st.chi2.cdf(max(LR, 0), 1)
        rows.append(dict(target=t, human=hn, llA=llA, llB=llB, llC=llC,
                         LR_AB=LR_AB, LR_d=LR, p_d=p, delta=float(bC[-1])))
        LOG(f"| {hn} | {llC:.1f} | {bC[-1]:+.3f} | {LR:.2f} | {p:.4f} |")
    LOG("")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("34_final.csv"), index=False, encoding="utf-8-sig")
LOG("\n## 汇总\n")
LOG("| 目标 | LR(原因占比, df=6) | 交互显著数(p<0.05) / 8 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    s = df[df.target == t]
    LOG(f"| {t} | {s.LR_AB.iloc[0]:.2f} | {(s.p_d<0.05).sum()} |")
LOG("")
sig = df[df.p_d < 0.05]
LOG(f"**交互项 δ 显著的组合：{len(sig)} / {len(df)}**（随机期望 {0.05*len(df):.1f}）\n")
if len(sig):
    LOG("| 目标 | 人因子 | LR | p | δ |")
    LOG("|---|---|---|---|---|")
    for _, r in sig.sort_values("p_d").iterrows():
        LOG(f"| {r.target} | {r.human} | {r.LR_d:.2f} | {r.p_d:.4f} | {r.delta:+.3f} |")
    LOG("")
    LOG("> 未做 FDR 校正。%d 个检验中显著 %d 个，随机期望 %.1f 个。" % (len(df), len(sig), 0.05 * len(df)))
    LOG("> 判定需看是否跨目标复现。\n")
LOG.save(E.ppath("34_final_choice.md"))
print(df[["target", "human", "LR_AB", "LR_d", "p_d", "delta"]].round(3).to_string(index=False))
