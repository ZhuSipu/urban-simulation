# -*- coding: utf-8 -*-
"""77_choice_utility.py — 行为选择模型：潜效用维度上的 人×地 交互

核心结构（这才是行为选择模型）
    U_ik = ASC_k + Σ_d  ( Σ_m β_dm · s_i,m ) · v_k,d
  其中
    v_k,d  = 地点 k 在第 d 个「效用维度」上的得分（地点属性降维）
    s_i,m  = 人的第 m 个特征
    β_dm   = 交互系数，参数量 = D × M（远小于 99 × M）

  可识别性：v_k,d 对同一人所有候选不同 → 可识别。
  s_i,m 单独（不乘 v）对同一人所有候选相同 → 被 ASC 吸收，不可识别，所以不单放。

  P(i 选 k) = softmax_k(U_ik)

对比上一轮的错误做法
    上一轮：person_m × venue_col_j 逐列交互 → M×99 维，2153 人撑不住
    本轮  ：person_m × venue_dim_d   降维交互 → M×D 维，D=4~8

实现
  U1  地点降维：PCA / 因子分析，取 D 个成分
  U2  条件 logit 拟合，7 折，D 和 M 做网格
  U3  与「候选级 LGBM（地点属性作主效应）」对比
  U4  逐折稳定性与种子稳定性
产出 out/77_utility.md
"""
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()

from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

LOG = D.Log()
LOG("# 行为选择模型：潜效用维度上的 人×地 交互\n")
LOG("结构：`U_ik = ASC_k + Σ_d (Σ_m β_dm·s_im) · v_kd`")
LOG("参数量 = D×M，而非 99×M。这是能撑住 2153 人的交互形式。\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

# ------------------------------------------------ 人侧
ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend = d.five["开销"].astype(str).map(ORD).fillna(2.0).values
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POSC = {c: i for i, c in enumerate(cn)}
def slot(ci): return rh[cl[POSC[ci]]].astype(str).map(SLOT).fillna(0.0).values
h_wd = {a: slot(v) for a, v in WD.items()}
h_we = {a: slot(v) for a, v in WE.items()}
transport = pd.read_excel(E.CLEAN, usecols=[7, 8])
tc = transport.columns.tolist()

PERS = np.column_stack([
    spend,
    h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
    transport[tc[0]].astype(str).str.contains("电动").values.astype(float),
    transport[tc[0]].astype(str).str.contains("自行车").values.astype(float),
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
PN_NAMES = ["开销", "实习", "学习", "休闲", "社工", "电动车", "自行车"]
nP = Pn.shape[1]
LOG("人侧 M = " + str(nP) + "：" + "、".join(PN_NAMES) + "\n")

# ------------------------------------------------ 地点
NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass
LOG("地点原始列 = " + str(len(NUM)) + "\n")


def venue_dims(t, D_n):
    """折内做 PCA，返回 (KO, D_n) 的效用维度得分。"""
    sub = V[V["档位"] == t].reset_index(drop=True)
    Vm = np.array(sub[NUM].astype(float).values, dtype=float, copy=True)
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm))
    Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    Z = (Vm - mu) / sd
    p = PCA(n_components=min(D_n, Z.shape[0], Z.shape[1]))
    S = p.fit_transform(Z)
    S = S / (S.std(0) + 1e-9)
    return S, p.explained_variance_ratio_


def assemble(build_list, n, KO):
    """build_list[0] 是 (KO,KO) 的 ASC 单位阵，其余是 (n,KO) 交互块。"""
    parts = [np.broadcast_to(build_list[0], (n, KO, KO))]
    for b in build_list[1:]:
        parts.append(b[:, :, None])
    return np.concatenate(parts, -1)


def clogit(build_list, yidx, KO, ridge=1e-3, maxiter=200):
    n = len(yidx)
    X = assemble(build_list, n, KO)
    p = X.shape[2]
    beta = np.zeros(p); ll = -np.inf
    for _ in range(maxiter):
        U = np.einsum("nkp,p->nk", X, beta)
        mx = U.max(1, keepdims=True)
        Ex = np.exp(U - mx); Sm = Ex.sum(1, keepdims=True); Pr = Ex / Sm
        ll = float(np.sum(U[np.arange(n), yidx] - mx[:, 0] - np.log(Sm[:, 0])))
        G = Pr.copy(); G[np.arange(n), yidx] -= 1.0
        g = np.einsum("nkp,nk->p", X, G)
        H = np.zeros((p, p))
        for k in range(KO):
            for l in range(KO):
                w = Pr[:, k] * ((1.0 if k == l else 0.0) - Pr[:, l])
                H += (X[:, k, :] * w[:, None]).T @ X[:, l, :]
        H += ridge * np.eye(p)
        try:
            st = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        t_ = 1.0; ok = False; nb = beta; lln = ll
        for _ in range(40):
            nb = beta - t_ * st
            Un = np.einsum("nkp,p->nk", X, nb)
            mxn = Un.max(1, keepdims=True)
            En = np.exp(Un - mxn); Snn = En.sum(1, keepdims=True)
            lln = float(np.sum(Un[np.arange(n), yidx] - mxn[:, 0] - np.log(Snn[:, 0])))
            if np.isfinite(lln) and lln >= ll - 1e-12:
                ok = True; break
            t_ *= 0.5
        if not ok:
            break
        beta = nb
        if abs(lln - ll) < 1e-11:
            break
    return beta


def run_utility(t, D_n, person_idx=None, ret_folds=False):
    """在 D_n 个效用维度上做 M×D 交互。person_idx 可只用部分人变量。"""
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist()
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    y = pos[idx]

    S_all, evr = venue_dims(t, D_n)
    pis = list(range(nP)) if person_idx is None else list(person_idx)
    IKO = np.eye(KO)

    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rows_tr = idx[trm]; rows_te = idx[tem]
        ytr = y[trm]; yte = y[tem]
        S = S_all                                   # (KO, D_n)
        btr = [IKO]; bte = [IKO]
        for j in pis:
            for d_ in range(S.shape[1]):
                btr.append(Pn[rows_tr][:, [j]] * S[None, :, d_])
                bte.append(Pn[rows_te][:, [j]] * S[None, :, d_])
        beta = clogit(btr, ytr, KO)
        Xte = assemble(bte, len(rows_te), KO)
        pr = np.einsum("nkp,p->nk", Xte, beta).argmax(1)
        accs.append(float((pr == yte).mean()))
    return (accs, evr) if ret_folds else float(np.mean(accs))


# 基线
base_rf = {}
LOG("## 基线\n")
LOG("| 档 | 多数类 | RF(A0) |")
LOG("|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    maj = float(pd.Series(y).value_counts(normalize=True).iloc[0])
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr]); b.append(float((clf.predict(A0[te]) == y[te]).mean()))
    base_rf[t] = float(np.mean(b))
    LOG(f"| {t} | {maj:.4f} | {base_rf[t]:.4f} |")
LOG("")

# U1 降维解释力
LOG("## U1 地点属性降维\n")
LOG("| 档 | D=4 | D=6 | D=8 | D=12 |")
LOG("|---|---|---|---|---|")
evrs = {}
for t in D.TARGETS:
    row = []
    for Dn in [4, 6, 8, 12]:
        _, evr = venue_dims(t, Dn)
        evrs[(t, Dn)] = evr
        row.append(f"{evr.sum():.3f}")
    LOG(f"| {t}（累计解释方差） | " + " | ".join(row) + " |")
LOG("")

# U2 网格
LOG("## U2 潜效用交互：D × 人变量子集\n")
LOG("| D | 人变量 | 参数数 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|---|---|")
best = None
grid = []
for Dn in [2, 3, 4, 6, 8]:
    for plabel, pidx in [("全部7个", None), ("开销+实习+学习+休闲", [0, 1, 2, 3]),
                         ("仅开销", [0]), ("开销+休闲", [0, 3]), ("开销+实习", [0, 1])]:
        if Dn * (nP if pidx is None else len(pidx)) > 40:
            continue
        cells = [run_utility(t, Dn, pidx) for t in D.TARGETS]
        g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
        mv = float(np.mean(g))
        npar = Dn * (nP if pidx is None else len(pidx))
        grid.append((mv, Dn, plabel, pidx, cells))
        LOG(f"| {Dn} | {plabel} | {npar} | " + " | ".join(f"{c:.4f}" for c in cells)
            + f" | {mv:+.4f} |")
        if best is None or mv > best[0]:
            best = grid[-1]
LOG("")
LOG(f"**最优：D={best[1]}, 人变量={best[2]}, 均值增益 {best[0]:+.4f}**\n")
LOG("| 档 | 本配置 | RF(A0) | 增益 |")
LOG("|---|---|---|---|")
for i, t in enumerate(D.TARGETS):
    LOG(f"| {t} | {best[4][i]:.4f} | {base_rf[t]:.4f} | {best[4][i]-base_rf[t]:+.4f} |")
LOG("")

# U4 逐折
LOG("## U4 最优配置的逐折稳定性\n")
LOG("| 档 | 各折增益 | 为正 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    rf_f = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr]); rf_f.append(float((clf.predict(A0[te]) == y[te]).mean()))
    a, _ = run_utility(t, best[1], best[3], ret_folds=True)
    g = [a[i] - rf_f[i] for i in range(7)]
    LOG(f"| {t} | " + " ".join(f"{x:+.4f}" for x in g) + f" | {sum(1 for x in g if x>0)}/7 |")
LOG("")

LOG.save(E.ppath("77_utility.md"))
print("best utility:", best[1], best[2], round(best[0], 4), [round(c, 4) for c in best[4]])
print("grid top5:")
for mv, Dn, pl, pi, cells in sorted(grid, key=lambda x: -x[0])[:5]:
    print(f"  D={Dn} {pl}: {mv:+.4f} cells={[round(c,4) for c in cells]}")
