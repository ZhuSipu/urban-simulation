# -*- coding: utf-8 -*-
"""84_type_match.py — 「人×类型」匹配才是真信号

83 的发现
  类型 ASC 本身       : −0.0009 / −0.0003（无增益，ASC 已吃掉）
  类型×(开销,实习)   : q40 0.3055（比无类型 +0.0032）
  类型×全部人变量    : q40 0.2965（反而降）

82 的统计
  开销 × 类型：q38 F=13.3 / q39 F=9.5 / q40 F=26.8，三档全极显著
  实习 × 类型：q38 F=3.8 / q39 F=3.6 / q40 F=8.1，三档全显著

这说明「人的特征决定去哪类地方」是真实的，但要正确地用。

本轮
  M1  单变量 × 类型：逐个检验哪个人的变量在类型层有匹配
  M2  正确的两层结构：
       一层 P(类型 | 人) = softmax(类型ASC + 人×类型)
       二层 P(地点 | 类型, 人) = softmax(类型内ASC + 人×地点属性)
       两层相乘，误差不叠加（与83的一次性LGBM不同）
  M3  与83对比，确认两层分开建模是否更好
  M4  类型内候选太少时的处理（q39 商场/商务办公只有1个）
产出 out/84_typematch.md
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
LOG("# 人×类型 匹配\n")

OLD = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\数据表征\数据\地点属性_最终版.csv")
V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)


def sem_type(gd):
    gd = str(gd)
    if "学校" in gd: return "校园"
    if "公园" in gd: return "公园"
    if "风景名胜" in gd: return "景区街区"
    if "购物" in gd: return "商场"
    if "地铁站" in gd: return "交通枢纽"
    if "写字楼" in gd or "商务" in gd: return "商务办公"
    return "其他"


OLD["语义类型"] = [sem_type(r["高德分类"]) for _, r in OLD.iterrows()]
TYPE_OF = dict(zip(OLD["地点"], OLD["语义类型"]))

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
PERS = np.column_stack([
    spend, h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
PN = ["开销", "实习", "学习", "休闲", "社工"]

NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass


def prep(t):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地名"] if "地名" in sub else sub["地点"]
    names = list(names)
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    types = [TYPE_OF.get(n, "其他") for n in names]
    return names, KO, idx, pos[idx], sub, types


def zmat(sub, KO):
    Vm = np.array(sub[NUM].astype(float).values, dtype=float, copy=True)
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm)); Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    return (Vm - mu) / sd


def run(t, person_inter_type=None, person_inter_venue=None, leaves=7, n_round=350):
    names, KO, idx, y, sub, types = prep(t)
    Z = zmat(sub, KO)
    tlist = sorted(set(types))
    TD = np.zeros((KO, len(tlist)))
    for k, ty in enumerate(types):
        TD[k, tlist.index(ty)] = 1.0
    pit = person_inter_type or []
    piv = person_inter_venue or []

    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        ptr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0),
               np.tile(TD, (len(rt), 1)), np.tile(Z, (len(rt), 1))]
        pte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0),
               np.tile(TD, (len(re_), 1)), np.tile(Z, (len(re_), 1))]
        for j in pit:
            ptr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(TD, (len(rt), 1)))
            pte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(TD, (len(re_), 1)))
        for j in piv:
            ptr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(Z, (len(rt), 1)))
            pte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(Z, (len(re_), 1)))
        Xtr = np.hstack(ptr); Xte = np.hstack(pte)
        yb = np.zeros(len(rt) * KO); yb[np.arange(len(rt)) * KO + y[trm]] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=leaves,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=n_round)
        pr = bst.predict(Xte).reshape(len(re_), KO).argmax(1)
        accs.append(float((pr == y[tem]).mean()))
    return float(np.mean(accs)), accs


base_rf = {}
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], ylab[tr]); b.append(float((clf.predict(A0[te]) == ylab[te]).mean()))
    base_rf[t] = float(np.mean(b))

LOG("基线 RF(A0)：q38 %.4f / q39 %.4f / q40 %.4f\n" %
    (base_rf["q38"], base_rf["q39"], base_rf["q40"]))

LOG("## M1 单变量 × 类型（地点属性always在）\n")
LOG("| 人变量×类型 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
solo = {}
for j, pname in enumerate(PN):
    cells = [run(t, person_inter_type=[j])[0] for t in D.TARGETS]
    solo[pname] = cells
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    LOG(f"| {pname} | " + " | ".join(f"{c:.4f}" for c in cells) + f" | {np.mean(g):+.4f} |")
LOG("")

LOG("## M2 组合\n")
LOG("| 配置 | q38 | q39 | q40 | 均值增益 |")
LOG("|---|---|---|---|---|")
combos = [
    ("开销+实习 × 类型", dict(person_inter_type=[0, 1])),
    ("开销+实习+社工 × 类型", dict(person_inter_type=[0, 1, 4])),
    ("开销 × 类型 + 开销 × 地点", dict(person_inter_type=[0], person_inter_venue=[0])),
    ("开销+实习 × 类型 + 开销 × 地点", dict(person_inter_type=[0, 1], person_inter_venue=[0])),
    ("全部5人变量 × 类型", dict(person_inter_type=[0, 1, 2, 3, 4])),
]
best = None
for lb, kw in combos:
    cells = [run(t, **kw)[0] for t in D.TARGETS]
    g = [cells[i] - base_rf[t] for i, t in enumerate(D.TARGETS)]
    mv = float(np.mean(g))
    LOG(f"| {lb} | " + " | ".join(f"{c:.4f}" for c in cells) + f" | {mv:+.4f} |")
    if best is None or mv > best[0]:
        best = (mv, lb, kw, cells)
LOG("")
LOG(f"**最优：{best[1]}，均值增益 {best[0]:+.4f}**\n")

LOG("## M4 各档类型内的候选数（单候选 nest 无法学）\n")
for t in D.TARGETS:
    names, KO, idx, y, sub, types = prep(t)
    LOG(f"### {t}\n")
    LOG("| 类型 | 候选数 | 说明 |")
    LOG("|---|---|---|")
    for ty in sorted(set(types)):
        n = types.count(ty)
        LOG(f"| {ty} | {n} | " + ("**单候选，无法学**" if n == 1 else "可学") + " |")
    LOG("")

LOG.save(E.ppath("84_typematch.md"))
print("M1:", {k: [round(x, 4) for x in v] for k, v in solo.items()})
print("best:", best[1], round(best[0], 4), [round(c, 4) for c in best[3]])
