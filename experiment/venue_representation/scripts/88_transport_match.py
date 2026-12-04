# -*- coding: utf-8 -*-
"""88_transport_match.py — 阶段C+D：交通 × 开销 匹配（q39/q40 集中突破）

已知
  q38 已判定为可达性主导，停在份额基线 0.6563，不再投入。
  q39 份额 0.3052，当前最好 0.3033
  q40 份额 0.2911，当前最好 0.3080（仅公交）
  87 显示 q40 上 开销×交通 = +0.0048

本轮聚焦两档
  Y1  交通变量的最优子集（逐个 + 前向选择）
  Y2  开销 × 交通：正确的交互形式
      不是 person × 每个交通列，而是 person × 「该候选的交通成本」
      更省参数的形式：person × (公交时长, 公交费用, 出租车费用) 三列
  Y3  分段：把开销离散成 低/中/高，分别看交通敏感度
  Y4  含「其他」类别的影响 —— q39/q40 都有「其他」选项
  Y5  逐折 + 种子稳定性验证
产出 out/88_transport.md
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

import lightgbm as lgb

LOG = D.Log()
LOG("# 交通 × 开销 匹配\n")

OLD = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\数据表征\数据\地点属性_最终版.csv")
V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

BASE_FARE, BASE_KM, PER_KM, FAR_KM, FAR_MULT, SUR = 13.0, 3.0, 2.3, 15.0, 1.5, 1.0
def taxi_cost(d_m):
    km = d_m / 1000.0
    if km <= BASE_KM:
        return BASE_FARE + SUR
    c = BASE_FARE + SUR + PER_KM * (min(km, FAR_KM) - BASE_KM)
    if km > FAR_KM:
        c += PER_KM * FAR_MULT * (km - FAR_KM)
    return c

OLD["出租车费用_元"] = [taxi_cost(x) for x in OLD["驾车距离_米"]]
OLD["出租车时长_分"] = OLD["驾车时长_分"] * 1.15

TR = OLD.set_index("地点")[["步行时长_分", "步行距离_米", "骑行时长_分", "骑行距离_米",
                            "公交时长_分", "公交费用_元", "出租车时长_分", "出租车费用_元"]].copy()
TR["最快到达_分"] = TR[["步行时长_分", "骑行时长_分", "公交时长_分", "出租车时长_分"]].min(axis=1)
TR["最低花费_元"] = TR[["公交费用_元", "出租车费用_元"]].min(axis=1)
TR["打车溢价_元"] = TR["出租车费用_元"] - TR["公交费用_元"]
TR["省时_分"] = TR["公交时长_分"] - TR["出租车时长_分"]
TR = TR.replace([np.inf, -np.inf], np.nan)
ALLTR = list(TR.columns)

ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend_raw = d.five["开销"].astype(str).map(ORD).fillna(2.0).values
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
    spend_raw, h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
PN = ["开销", "实习", "学习", "休闲", "社工"]


def prep(t):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = list(sub["地点"]); KO = len(names)
    ylab = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in ylab])
    idx = np.where(pos >= 0)[0]
    return names, KO, idx, pos[idx]


def run(t, trcols, inter=None, seed=None, leaves=7, n_round=350, ret_folds=False):
    seed = E.SEED if seed is None else seed
    names, KO, idx, y = prep(t)
    T = TR.reindex(names)[trcols].values.astype(float)
    med = np.nanmedian(T, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(T)); T[na] = np.take(med, na[1])
    mu = T.mean(0); sd = T.std(0); sd[sd < 1e-9] = 1.0
    Zm = (T - mu) / sd
    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        btr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0),
               np.tile(Zm, (len(rt), 1))]
        bte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0),
               np.tile(Zm, (len(re_), 1))]
        for j in (inter or []):
            btr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(Zm, (len(rt), 1)))
            bte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(Zm, (len(re_), 1)))
        Xtr = np.hstack(btr); Xte = np.hstack(bte)
        yb = np.zeros(len(rt) * KO); yb[np.arange(len(rt)) * KO + y[trm]] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=leaves,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=seed, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=n_round)
        pr = bst.predict(Xte).reshape(len(re_), KO).argmax(1)
        accs.append(float((pr == y[tem]).mean()))
    return (accs, float(np.mean(accs))) if ret_folds else float(np.mean(accs))


SHARE = {}
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    names, KO, idx, y = prep(t)
    sh = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        s = np.bincount(y[trm], minlength=KO) / trm.sum()
        sh.append(float((np.full(tem.sum(), s.argmax()) == y[tem]).mean()))
    SHARE[t] = float(np.mean(sh))

LOG("## 参照\n")
LOG("| 档 | 份额基线 |")
LOG("|---|---|")
for t in D.TARGETS:
    LOG(f"| {t} | {SHARE[t]:.4f} |")
LOG("")

# Y1 单列 + 前向
TGT = ["q39", "q40"]
LOG("## Y1 交通列的有效性（单列，q39/q40）\n")
LOG("| 列 | q39 | q40 | 均值相对份额 |")
LOG("|---|---|---|---|")
single = {}
for c in ALLTR:
    cells = {t: run(t, [c]) for t in TGT}
    g = np.mean([cells[t] - SHARE[t] for t in TGT])
    single[c] = g
    LOG(f"| `{c}` | {cells['q39']:.4f} | {cells['q40']:.4f} | {g:+.4f} |")
LOG("")

LOG("## Y2 前向选择（贪心，q39+q40 均值）\n")
LOG("| 步 | 加入列 | 当前集合 | q39 | q40 | 均值相对份额 |")
LOG("|---|---|---|---|---|---|")
cur = []
besthist = []
remaining = ALLTR[:]
while remaining:
    bestc, bestg, bestcells = None, -9, None
    for c in remaining:
        cells = {t: run(t, cur + [c]) for t in TGT}
        g = np.mean([cells[t] - SHARE[t] for t in TGT])
        if g > bestg:
            bestg, bestc, bestcells = g, c, cells
    cur.append(bestc); remaining.remove(bestc)
    besthist.append((list(cur), bestg, bestcells))
    LOG(f"| {len(cur)} | `{bestc}` | {', '.join(x[:6] for x in cur)} | "
        f"{bestcells['q39']:.4f} | {bestcells['q40']:.4f} | {bestg:+.4f} |")
LOG("")

top = max(besthist, key=lambda x: x[1])
LOG(f"**前向最优集合（{len(top[0])} 列）：** " + "、".join(f"`{x}`" for x in top[0]) + "\n")

# Y3 开销×交通
LOG("## Y3 开销 × 交通 交互\n")
LOG("| 交互形式 | q39 | q40 | 均值相对份额 |")
LOG("|---|---|---|---|")
best_int = None
for lb, cols in [("全部交通", ALLTR),
                 ("公交+出租车", ["公交时长_分", "公交费用_元", "出租车费用_元"]),
                 ("仅公交", ["公交时长_分", "公交费用_元"]),
                 ("仅出租车", ["出租车时长_分", "出租车费用_元"]),
                 ("打车溢价+省时", ["打车溢价_元", "省时_分"])]:
    a0 = {t: run(t, cols) for t in TGT}
    a1 = {t: run(t, cols, inter=[0]) for t in TGT}
    g0 = np.mean([a0[t] - SHARE[t] for t in TGT])
    g1 = np.mean([a1[t] - SHARE[t] for t in TGT])
    LOG(f"| {lb} 无交互 | {a0['q39']:.4f} | {a0['q40']:.4f} | {g0:+.4f} |")
    LOG(f"| {lb} **含开销交互** | {a1['q39']:.4f} | {a1['q40']:.4f} | {g1:+.4f} |")
    if best_int is None or g1 > best_int[0]:
        best_int = (g1, lb, cols)
LOG("")

# Y5 稳定性
LOG("## Y5 最优配置的种子稳定性\n")
LOG("| 配置 | 均值 | 标准差 | 各次 |")
LOG("|---|---|---|---|")
for lb, cols, useint in [("最优集合", top[0], False),
                         ("最优集合+开销交互", top[0], True)]:
    vals = []
    for sd_ in [1, 2, 3, 4, 5]:
        cells = {t: run(t, cols, inter=[0] if useint else None, seed=sd_) for t in TGT}
        vals.append(float(np.mean([cells[t] - SHARE[t] for t in TGT])))
    LOG(f"| {lb} | {np.mean(vals):+.4f} | {np.std(vals):.4f} | "
        + " ".join(f"{v:+.4f}" for v in vals) + " |")
LOG("")

LOG.save(E.ppath("88_transport.md"))
print("top set:", top[0], round(top[1], 4), top[2])
print("best int:", best_int[1], round(best_int[0], 4))
