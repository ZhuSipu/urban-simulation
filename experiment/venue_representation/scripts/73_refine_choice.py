# -*- coding: utf-8 -*-
"""73_refine_choice.py — 确认增益并深挖

72 的结果（相对 RF on A0）
  人+A0 特征（无地点）        +0.0148  +0.0341  +0.0285
  + 地点属性                  +0.0148  +0.0276  +0.0431   ← q40 最好
  + 地点 + 人×地交互          +0.0144  +0.0213  +0.0292
  仅交互，无地点主效应        +0.0135  +0.0177  +0.0130

要点
  1. 保持选择集显式后，增益从 0 变成 +0.02~0.04
  2. 地点主效应有效，加交互反而降 —— 交互参数太多，2153 人撑不住

本脚本
  R1  换基线口径：与「纯 ASC」比，而不是与 RF(A0) 比
  R2  逐折稳定性：看增益有几个折为正
  R3  分块贡献：8 个块各自单独加到「人+地点」框架
  R4  正则化：减少交互参数（按块聚合而非逐列）
  R5  与已有最优模型比较
产出 out/73_refine.md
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

from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

LOG = D.Log()
LOG("# 候选级选择模型：确认与深挖\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend = d.five["开销"].astype(str).map(ORD)
spend = spend.fillna(spend.median()).values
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
PERS = np.column_stack([
    spend, h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
nP = Pn.shape[1]

BLK = {}
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    cols = []
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); cols.append(c)
            except (ValueError, TypeError):
                pass
    BLK[pre] = cols
NUM = [c for v in BLK.values() for c in v]


def build(t, cols=None):
    cols = cols or NUM
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist()
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    Vm = sub[cols].astype(float).values
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm))
    Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    return dict(KO=KO, idx=idx, y=pos[idx], Z=(Vm - mu) / sd)


def run(t, cols=None, use_inter=False, n_round=200, leaves=15, ret_folds=False):
    B = build(t, cols)
    KO, Z, idx, y = B["KO"], B["Z"], B["idx"], B["y"]
    def feats(rows):
        m = len(rows)
        blocks = [np.repeat(A0[rows], KO, axis=0), np.repeat(Pn[rows], KO, axis=0),
                  np.tile(Z, (m, 1))]
        if use_inter:
            for j in range(nP):
                blocks.append(np.repeat(Pn[rows][:, [j]], KO, axis=0) * np.tile(Z, (m, 1)))
        return np.hstack(blocks)
    accs = []
    for te, tr in d.folds:
        tr2 = idx[np.isin(idx, tr)]; te2 = idx[np.isin(idx, te)]
        ytr = y[np.isin(idx, tr)]; yte = y[np.isin(idx, te)]
        Xtr = feats(tr2); Xte = feats(te2)
        yb = np.zeros(len(tr2) * KO); yb[np.arange(len(tr2)) * KO + ytr] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=leaves,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=n_round)
        pr = bst.predict(Xte).reshape(len(te2), KO).argmax(1)
        accs.append(float((pr == yte).mean()))
    return accs if ret_folds else float(np.mean(accs))


# 基线
base_rf, maj = {}, {}
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    maj[t] = float(pd.Series(y).value_counts(normalize=True).iloc[0])
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr])
        b.append(float((clf.predict(A0[te]) == y[te]).mean()))
    base_rf[t] = float(np.mean(b))

LOG("## 基线\n")
LOG("| 档 | 多数类 | RF(A0) |")
LOG("|---|---|---|")
for t in D.TARGETS:
    LOG(f"| {t} | {maj[t]:.4f} | {base_rf[t]:.4f} |")
LOG("")

# R1/R2 逐折稳定性
LOG("## R1/R2 地点主效应的逐折稳定性\n")
LOG("| 档 | 均值 | 各折增益（相对 RF） | 为正折数 |")
LOG("|---|---|---|---|")
full = {}
for t in D.TARGETS:
    a = run(t, ret_folds=True)
    full[t] = a
    y = d.y[t].astype(str).values
    rf_f = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr])
        rf_f.append(float((clf.predict(A0[te]) == y[te]).mean()))
    g = [a[i] - rf_f[i] for i in range(len(a))]
    LOG(f"| {t} | {np.mean(a):.4f} | " + " ".join(f"{x:+.4f}" for x in g)
        + f" | {sum(1 for x in g if x > 0)}/{len(g)} |")
LOG("")

# R3 分块
LOG("## R3 各块单独贡献（框架：人+A0 + 该块地点属性）\n")
LOG("| 块 | 列数 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|---|")
blkres = {}
for pre, cols in BLK.items():
    if len(cols) < 2:
        continue
    cells = [run(t, cols) for t in D.TARGETS]
    blkres[pre] = cells
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    LOG(f"| {pre} | {len(cols)} | " + " | ".join(f"{x:+.4f}" for x in g)
        + f" | {np.mean(g):+.4f} |")
g = [np.mean(full[t]) - base_rf[t] for t in D.TARGETS]
LOG("| **全部** | " + str(len(NUM)) + " | " + " | ".join(f"{x:+.4f}" for x in g)
    + f" | {np.mean(g):+.4f} |")
LOG("")

# R4 调参：叶数 / 轮数
LOG("## R4 正则化敏感性\n")
LOG("| leaves | rounds | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|---|")
best = None
for leaves in [7, 15, 31]:
    for nr in [100, 200, 350]:
        cells = [run(t, leaves=leaves, n_round=nr) for t in D.TARGETS]
        g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
        mv = float(np.mean(g))
        LOG(f"| {leaves} | {nr} | " + " | ".join(f"{x:+.4f}" for x in g) + f" | {mv:+.4f} |")
        if best is None or mv > best[0]:
            best = (mv, leaves, nr, cells)
LOG("")
LOG(f"**最优：leaves={best[1]}, rounds={best[2]}, 均值增益 {best[0]:+.4f}**\n")

LOG("## R5 与历史最优对比\n")
LOG("| 配置 | q38 | q39 | q40 |")
LOG("|---|---|---|---|")
LOG("| 多数类 | 0.6415 | 0.2711 | 0.2463 |")
LOG("| RF(A0) | 0.6415 | 0.2747 | 0.2711 |")
LOG("| A0+5 结构化 | 0.6415 | 0.2703 | 0.2759 |")
LOG(f"| **本方案（leaves={best[1]}）** | " + " | ".join(f"{c:.4f}" for c in best[3]) + " |")
LOG("")

LOG.save(E.ppath("73_refine.md"))
print("best:", best[1], best[2], round(best[0], 4), [round(x, 4) for x in best[3]])
