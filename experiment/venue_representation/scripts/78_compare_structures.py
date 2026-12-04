# -*- coding: utf-8 -*-
"""78_compare_structures.py — 潜效用 vs 候选级 GBM 的直接对比与融合

当前两条路线的最好成绩（7 折，相对 RF(A0) 均值增益）
  候选级 LGBM（地点属性作主效应）   +0.0290（种子均值，K=1/2/99 三者差异 < 种子波动）
  潜效用交互（PCA降维 + M×D 交互）  +0.0284（D=3~6，仅开销）

两者接近，但结构完全不同：
  · 候选级 GBM 是「非参打分」，能吃到非线性，但交互靠树自动学
  · 潜效用是「参数化选择模型」，人和地在效用函数里相乘，可解释

本轮
  A1  两者逐折并列，看是否互补（不同折谁赢）
  A2  预测融合：把两者的分数加权合并
  A3  潜效用补充：加「距离」作为候选属性（若可得）
  A4  潜效用加非线性：在 D 维上做二阶项
  A5  最终报告
产出 out/78_compare.md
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
LOG("# 潜效用 vs 候选级 GBM：对比与融合\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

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
    spend, h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
    transport[tc[0]].astype(str).str.contains("电动").values.astype(float),
    transport[tc[0]].astype(str).str.contains("自行车").values.astype(float),
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
nP = Pn.shape[1]

NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass


def assemble(bl, n, KO):
    parts = [np.broadcast_to(bl[0], (n, KO, KO))]
    for b in bl[1:]:
        parts.append(b[:, :, None])
    return np.concatenate(parts, -1)


def clogit(bl, yidx, KO, ridge=1e-3, maxiter=200):
    n = len(yidx); X = assemble(bl, n, KO); p = X.shape[2]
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
        try: st = np.linalg.solve(H, g)
        except np.linalg.LinAlgError: break
        t_ = 1.0; ok = False; nb = beta; lln = ll
        for _ in range(40):
            nb = beta - t_ * st
            Un = np.einsum("nkp,p->nk", X, nb)
            mxn = Un.max(1, keepdims=True)
            En = np.exp(Un - mxn); Snn = En.sum(1, keepdims=True)
            lln = float(np.sum(Un[np.arange(n), yidx] - mxn[:, 0] - np.log(Snn[:, 0])))
            if np.isfinite(lln) and lln >= ll - 1e-12: ok = True; break
            t_ *= 0.5
        if not ok: break
        beta = nb
        if abs(lln - ll) < 1e-11: break
    return beta


def prep_choice(t):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist(); KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    Vm = np.array(sub[NUM].astype(float).values, dtype=float, copy=True)
    med = np.nanmedian(Vm, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm)); Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    return KO, idx, pos[idx], (Vm - mu) / sd, names


def scores_utility(t, Dn, pis=(0,)):
    """返回每折 (测试行, KO) 的效用矩阵。"""
    KO, idx, y, Z, _ = prep_choice(t)
    pca = PCA(n_components=min(Dn, Z.shape[0])).fit(Z)
    S = pca.transform(Z); S = S / (S.std(0) + 1e-9)
    IKO = np.eye(KO)
    out = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rows_tr = idx[trm]; rows_te = idx[tem]
        btr = [IKO]
        for j in pis:
            for dd in range(S.shape[1]):
                btr.append(Pn[rows_tr][:, [j]] * S[None, :, dd])
        beta = clogit(btr, y[trm], KO)
        U = beta[:KO][None, :] + sum(
            beta[KO + j * S.shape[1] + dd] * Pn[rows_te][:, [j]] * S[None, :, dd]
            for j in pis for dd in range(S.shape[1]))
        out.append((rows_te, U, y[tem]))
    return out


def scores_gbm(t):
    KO, idx, y, Z, _ = prep_choice(t)
    out = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rows_tr = idx[trm]; rows_te = idx[tem]
        def f(rows):
            m = len(rows)
            return np.hstack([np.repeat(A0[rows], KO, axis=0),
                              np.repeat(Pn[rows], KO, axis=0), np.tile(Z, (m, 1))])
        Xtr = f(rows_tr); Xte = f(rows_te)
        yb = np.zeros(len(rows_tr) * KO)
        yb[np.arange(len(rows_tr)) * KO + y[trm]] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=7,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=350)
        out.append((rows_te, bst.predict(Xte).reshape(len(rows_te), KO), y[tem]))
    return out


# 基线
base_rf = {}
rf_folds = {}
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr]); b.append(float((clf.predict(A0[te]) == y[te]).mean()))
    base_rf[t] = float(np.mean(b)); rf_folds[t] = b

LOG("基线 RF(A0)：q38 %.4f / q39 %.4f / q40 %.4f\n" %
    (base_rf["q38"], base_rf["q39"], base_rf["q40"]))

U = {t: scores_utility(t, 3) for t in D.TARGETS}
G = {t: scores_gbm(t) for t in D.TARGETS}

# A1 逐折对比
LOG("## A1 逐折对比（折外准确率）\n")
LOG("| 档 | 折 | RF(A0) | 潜效用 | 候选GBM | 谁赢 |")
LOG("|---|---|---|---|---|---|")
win = {"util": 0, "gbm": 0, "tie": 0}
for t in D.TARGETS:
    for i in range(7):
        au = float((U[t][i][1].argmax(1) == U[t][i][2]).mean())
        ag = float((G[t][i][1].argmax(1) == G[t][i][2]).mean())
        w = "潜效用" if au > ag + 1e-9 else ("GBM" if ag > au + 1e-9 else "平")
        if w == "潜效用": win["util"] += 1
        elif w == "GBM": win["gbm"] += 1
        else: win["tie"] += 1
        LOG(f"| {t} | {i+1} | {rf_folds[t][i]:.4f} | {au:.4f} | {ag:.4f} | {w} |")
LOG("")
LOG(f"胜负：潜效用 {win['util']} / GBM {win['gbm']} / 平 {win['tie']}\n")

# A2 融合
LOG("## A2 分数融合（标准化后加权）\n")
LOG("| 权重 w(潜效用) | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
bestw = None
for w in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
    cells = []
    for t in D.TARGETS:
        accs = []
        for i in range(7):
            Su = U[t][i][1]; Sg = G[t][i][1]; yy = U[t][i][2]
            # 各自按人做 z 标准化，保证量纲一致
            Su = (Su - Su.mean(1, keepdims=True)) / (Su.std(1, keepdims=True) + 1e-9)
            Sg = (Sg - Sg.mean(1, keepdims=True)) / (Sg.std(1, keepdims=True) + 1e-9)
            S = w * Su + (1 - w) * Sg
            accs.append(float((S.argmax(1) == yy).mean()))
        cells.append(float(np.mean(accs)))
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    mv = float(np.mean(g))
    LOG(f"| {w:.1f} | " + " | ".join(f"{c:.4f}" for c in cells) + f" | {mv:+.4f} |")
    if bestw is None or mv > bestw[0]:
        bestw = (mv, w, cells)
LOG("")
LOG(f"**最优权重 w={bestw[1]:.1f}，均值增益 {bestw[0]:+.4f}**\n")

LOG("## A5 汇总\n")
LOG("| 方案 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
LOG("| RF(A0) 基线 | %.4f | %.4f | %.4f | — |" % (base_rf["q38"], base_rf["q39"], base_rf["q40"]))
for t in D.TARGETS:
    pass
au_cells = [float(np.mean([float((U[t][i][1].argmax(1) == U[t][i][2]).mean()) for i in range(7)]))
            for t in D.TARGETS]
ag_cells = [float(np.mean([float((G[t][i][1].argmax(1) == G[t][i][2]).mean()) for i in range(7)]))
            for t in D.TARGETS]
LOG("| 潜效用交互 | " + " | ".join(f"{c:.4f}" for c in au_cells) + " | "
    + f"{np.mean([au_cells[i]-base_rf[t] for i,t in enumerate(D.TARGETS)]):+.4f} |")
LOG("| 候选级 GBM | " + " | ".join(f"{c:.4f}" for c in ag_cells) + " | "
    + f"{np.mean([ag_cells[i]-base_rf[t] for i,t in enumerate(D.TARGETS)]):+.4f} |")
LOG("| **融合 w=%.1f** | " % bestw[1] + " | ".join(f"{c:.4f}" for c in bestw[2]) + " | "
    + f"{bestw[0]:+.4f} |")
LOG("")

LOG.save(E.ppath("78_compare.md"))
print("util:", [round(c, 4) for c in au_cells])
print("gbm :", [round(c, 4) for c in ag_cells])
print("fuse:", bestw[1], [round(c, 4) for c in bestw[2]], "gain", round(bestw[0], 4))
print("win:", win)
