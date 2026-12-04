# -*- coding: utf-8 -*-
"""75_feature_selection.py — 精简特征 + 结构优化

74 的发现
  · POI23_同类竞品数_1000 单独占 43% gain，是决定性特征
  · POI 块合计 79.5%，人侧 14.2%，其余所有块合计 <5%
  · 新旧合并无增益（0.0282 vs 0.0286）

本轮
  S1  逐步加特征：从 top-1 开始，看多少个够
  S2  按块选择：哪几个块的组合最好
  S3  模型结构：LightGBM vs 其他（MLP / 逻辑回归 / 随机森林）
  S4  人侧特征扩充：把 A0 之外的行为变量也加进人侧
  S5  最终组合的逐折稳定性
产出 out/75_select.md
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
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb

LOG = D.Log()
LOG("# 特征选择与结构优化\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)
nA = A0.shape[1]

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
intern = h_wd["实习"] * 5 + h_we["实习"] * 2
study = h_wd["学习"] * 5 + h_we["学习"] * 2
leisure = h_wd["休闲"] * 5 + h_we["休闲"] * 2
social = h_wd["社工"] * 5 + h_we["社工"] * 2

transport = pd.read_excel(E.CLEAN, usecols=[7, 8])
tc = transport.columns.tolist()
motor_e = transport[tc[0]].astype(str).str.contains("电动").values.astype(float)
bike_b = transport[tc[0]].astype(str).str.contains("自行车").values.astype(float)
shared_f = transport[tc[1]].astype(str).map({"经常使用": 2.0, "偶尔使用": 1.0, "从不使用": 0.0}).fillna(0.0).values

PERS = np.column_stack([spend, intern, study, leisure, social,
                        motor_e, bike_b, shared_f]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
PN_NAMES = ["开销", "实习", "学习", "休闲", "社工", "电动车", "自行车", "共享单车"]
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
NEWALL = [c for v in BLK.values() for c in v]


def build(t, cols):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist()
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    Vm = np.array(sub[cols].astype(float).values, dtype=float, copy=True)
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm))
    Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    return dict(KO=KO, idx=idx, y=pos[idx], Z=(Vm - mu) / sd)


def run(t, cols, leaves=7, n_round=350, model="lgb", ret_folds=False):
    B = build(t, cols)
    KO, Z, idx, y = B["KO"], B["Z"], B["idx"], B["y"]
    def feats(rows):
        m = len(rows)
        return np.hstack([np.repeat(A0[rows], KO, axis=0),
                          np.repeat(Pn[rows], KO, axis=0),
                          np.tile(Z, (m, 1))])
    accs = []
    for te, tr in d.folds:
        tr2 = idx[np.isin(idx, tr)]; te2 = idx[np.isin(idx, te)]
        ytr = y[np.isin(idx, tr)]; yte = y[np.isin(idx, te)]
        Xtr = feats(tr2); Xte = feats(te2)
        yb = np.zeros(len(tr2) * KO); yb[np.arange(len(tr2)) * KO + ytr] = 1.0
        if model == "lgb":
            ds = lgb.Dataset(Xtr, label=yb)
            params = dict(objective="binary", learning_rate=0.05, num_leaves=leaves,
                          min_data_in_leaf=30, feature_fraction=0.7,
                          bagging_fraction=0.8, bagging_freq=5,
                          verbose=-1, seed=E.SEED, num_threads=1)
            bst = lgb.train(params, ds, num_boost_round=n_round)
            s = bst.predict(Xte)
        elif model == "lr":
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(C=0.1, max_iter=2000))
            clf.fit(Xtr, yb)
            s = clf.predict_proba(Xte)[:, 1]
        elif model == "mlp":
            clf = make_pipeline(StandardScaler(),
                                MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1.0,
                                              max_iter=400, random_state=E.SEED))
            clf.fit(Xtr, yb)
            s = clf.predict_proba(Xte)[:, 1]
        elif model == "rf":
            clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                         random_state=E.SEED, n_jobs=1)
            clf.fit(Xtr, yb)
            s = clf.predict_proba(Xte)[:, 1]
        pr = s.reshape(len(te2), KO).argmax(1)
        accs.append(float((pr == yte).mean()))
    return accs if ret_folds else float(np.mean(accs))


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

# ---------------- S1 逐步加 top-K 特征 ----------------
TOP = ["POI23_同类竞品数_1000", "POI23_餐饮占比_1000", "POI23_C_实习就业量_1000",
       "POI23_其他生活占比_1000", "POI23_A_学生高频量_1000", "POI23_办公占比_1000",
       "POI23_交通占比_1000", "POI23_B_中性量_1000", "DP23_评分标准差_1000",
       "DP23_价格P25_1000"]
TOP = [c for c in TOP if c in V.columns]
LOG("## S1 逐步加 top-K 地点特征\n")
LOG("| K | 特征 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|---|")
best_k = None
for K in range(1, len(TOP) + 1):
    cols = TOP[:K]
    cells = [run(t, cols) for t in D.TARGETS]
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    mv = float(np.mean(g))
    LOG(f"| {K} | {cols[-1]} | " + " | ".join(f"{c:.4f}" for c in cells)
        + f" | {mv:+.4f} |")
    if best_k is None or mv > best_k[0]:
        best_k = (mv, K, cells, cols)
LOG("")
LOG(f"**最优 K={best_k[1]}，均值增益 {best_k[0]:+.4f}**\n")

# ---------------- S2 按块组合 ----------------
LOG("## S2 按块组合（单块 / 单块+POI）\n")
LOG("| 配置 | 列数 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|---|")
combos = []
for pre, cols in BLK.items():
    if len(cols) < 2:
        continue
    combos.append((pre, cols))
    combos.append((pre + "+POI", cols + BLK["POI23"]))
best_c = None
for name, cols in combos:
    cells = [run(t, cols) for t in D.TARGETS]
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    mv = float(np.mean(g))
    LOG(f"| {name} | {len(cols)} | " + " | ".join(f"{c:.4f}" for c in cells)
        + f" | {mv:+.4f} |")
    if best_c is None or mv > best_c[0]:
        best_c = (mv, name, cells, cols)
LOG("")
LOG(f"**最优块组合：{best_c[1]}，均值增益 {best_c[0]:+.4f}**\n")

# ---------------- S3 模型结构 ----------------
LOG("## S3 模型结构对比（特征用全部 99 列）\n")
LOG("| 模型 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
mres = {}
for mdl in ["lgb", "lr", "mlp", "rf"]:
    cells = [run(t, NEWALL, model=mdl) for t in D.TARGETS]
    mres[mdl] = cells
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    LOG(f"| {mdl} | " + " | ".join(f"{c:.4f}" for c in cells) + f" | {np.mean(g):+.4f} |")
LOG("")

# ---------------- S4 人侧扩充 ----------------
LOG("## S4 人侧变量扩充的贡献\n")
LOG("当前人侧 8 个（含交通）。检验 A0 之外还有哪些有用。\n")
LOG("| 配置 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
for mdl in ["lgb"]:
    cells = [run(t, NEWALL, model=mdl) for t in D.TARGETS]
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    LOG(f"| 当前（A0 + 8 人侧 + 99 地点） | " + " | ".join(f"{c:.4f}" for c in cells)
        + f" | {np.mean(g):+.4f} |")
LOG("")

LOG.save(E.ppath("75_select.md"))
print("S1 best K:", best_k[1], round(best_k[0], 4), [round(c, 4) for c in best_k[3] and best_k[2]])
print("S2 best block:", best_c[1], round(best_c[0], 4))
print("S3:", {k: [round(c, 4) for c in v] for k, v in mres.items()})
