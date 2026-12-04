# -*- coding: utf-8 -*-
"""76_validate_k2.py — 验证 top-2 是否真的可靠

75 的结果
  K=1 (竞品数)      : +0.0272
  K=2 (+餐饮占比)   : +0.0306   ← 最优
  K=3 (+实习就业量) : +0.0240   ← 掉了
  全部 99 列        : +0.0286

疑问
  K=2 比 K=1 好 0.0034，比 K=3 好 0.0066。
  这个差距是不是噪声？如果是，就不该采信 K=2。

检验
  V1  逐个 top 特征单独跑，看稳健性
  V2  所有 2 特征组合，看 K=2 是否真是最优对
  V3  折间一致性：K=2 与 K=1 / 全量 逐折对比
  V4  换随机种子重跑，看方差
  V5  用 bootstrap 估计差值分布
产出 out/76_validate.md
"""
import importlib
import itertools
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
LOG("# 验证 top-2 特征是否可靠\n")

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
    transport[tc[1]].astype(str).map({"经常使用": 2.0, "偶尔使用": 1.0, "从不使用": 0.0}).fillna(0.0).values,
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)

NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass

TOPF = [c for c in V.columns if "同类竞品数" in c and "_1000" in c]
TOPF += [c for c in V.columns if "餐饮占比" in c and "_1000" in c]
K2 = TOPF[:2]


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
    return KO, idx, pos[idx], (Vm - mu) / sd


def run(t, cols, seed=None, ret_folds=False):
    seed = E.SEED if seed is None else seed
    KO, idx, y, Z = build(t, cols)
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
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=7,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=seed, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=350)
        pr = bst.predict(Xte).reshape(len(te2), KO).argmax(1)
        accs.append(float((pr == yte).mean()))
    return accs if ret_folds else float(np.mean(accs))


base_rf, maj = {}, {}
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    maj[t] = float(pd.Series(y).value_counts(normalize=True).iloc[0])
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr]); b.append(float((clf.predict(A0[te]) == y[te]).mean()))
    base_rf[t] = float(np.mean(b))

LOG("基线：多数类 " + " / ".join(f"{maj[t]:.4f}" for t in D.TARGETS) + "，")
LOG("RF(A0) " + " / ".join(f"{base_rf[t]:.4f}" for t in D.TARGETS) + "\n")

# V1 每个 top 特征单独
LOG("## V1 单个特征单独跑\n")
LOG("| 特征 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
sing = {}
for c in K2 + [x for x in NUM if x not in K2][:6]:
    cells = [run(t, [c]) for t in D.TARGETS]
    sing[c] = cells
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    LOG(f"| `{c}` | " + " | ".join(f"{x:.4f}" for x in cells) + f" | {np.mean(g):+.4f} |")
LOG("")

# V2 所有 2 特征组合
LOG("## V2 所有 2 特征组合（候选池前 8 个高重要特征）\n")
POOL = ["POI23_同类竞品数_1000", "POI23_餐饮占比_1000", "POI23_C_实习就业量_1000",
        "POI23_其他生活占比_1000", "POI23_A_学生高频量_1000", "POI23_办公占比_1000",
        "POI23_交通占比_1000", "POI23_业态熵_1000"]
POOL = [c for c in POOL if c in V.columns]
pairs = []
for a, b in itertools.combinations(POOL, 2):
    cells = [run(t, [a, b]) for t in D.TARGETS]
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    pairs.append((a, b, float(np.mean(g)), cells))
pairs.sort(key=lambda x: -x[2])
LOG("| 排名 | 特征对 | 均值增益 | q40 |")
LOG("|---|---|---|---|")
for i, (a, b, g, cells) in enumerate(pairs[:10], 1):
    LOG(f"| {i} | {a.split('_',1)[1]} + {b.split('_',1)[1]} | {g:+.4f} | {cells[2]:.4f} |")
LOG("")
LOG("全部 " + str(len(pairs)) + " 对的增益分布：")
gs = [p[2] for p in pairs]
LOG(f"中位 {np.median(gs):+.4f}，范围 {min(gs):+.4f} ~ {max(gs):+.4f}\n")

# V3 逐折对比
LOG("## V3 逐折增益对比\n")
LOG("| 档 | 配置 | 各折增益 | 为正 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    rf_f = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr]); rf_f.append(float((clf.predict(A0[te]) == y[te]).mean()))
    for label, cols in [("K=1", K2[:1]), ("K=2", K2), ("K=99", NUM)]:
        a = run(t, cols, ret_folds=True)
        g = [a[i] - rf_f[i] for i in range(7)]
        LOG(f"| {t} | {label} | " + " ".join(f"{x:+.4f}" for x in g)
            + f" | {sum(1 for x in g if x > 0)}/7 |")
LOG("")

# V4 换种子
LOG("## V4 换随机种子（5 次）\n")
LOG("| 配置 | 均值 | 标准差 | 各次 |")
LOG("|---|---|---|---|")
for label, cols in [("K=1", K2[:1]), ("K=2", K2), ("K=99", NUM)]:
    vals = []
    for sd_ in [1, 2, 3, 4, 5]:
        cells = [run(t, cols, seed=sd_) for t in D.TARGETS]
        g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
        vals.append(float(np.mean(g)))
    LOG(f"| {label} | {np.mean(vals):+.4f} | {np.std(vals):.4f} | "
        + " ".join(f"{v:+.4f}" for v in vals) + " |")
LOG("")

LOG.save(E.ppath("76_validate.md"))
print("V1 singles:", {k: round(float(np.mean([v[i]-base_rf[t] for i,t in enumerate(D.TARGETS)])),4) for k,v in sing.items()})
print("V2 best pair:", pairs[0][0], "+", pairs[0][1], round(pairs[0][2],4))
