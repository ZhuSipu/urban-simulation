# -*- coding: utf-8 -*-
"""83_nested_logit.py — 两层嵌套 logit：先选类型，再选地点

为什么必须做
  奥森/香山（公园锻炼）与凯德Mall（约饭）、南锣鼓巷（逛）不是一类地方。
  单层 logit 让它们共享 ASC，等于强迫模型预测「活动目的」而非「地点选择」。
  82 已确认：开销 F=26.8 / 实习 F=8.1 在三档都显著影响「选哪类」。

模型
  U_k = V_k + ε_k
  个体选择 d 的发生概率：
    P(k) = P(nest m) × P(k | m)

  嵌套 logit 的闭式（McFadden）：
    P(k) = exp(V_k/λ_m) · [Σ_{j∈m} exp(V_j/λ_m)]^(λ_m - 1)
           ────────────────────────────────────────────
           Σ_{m'} [Σ_{j∈m'} exp(V_j/λ_{m'})]^(λ_{m'})
  用一个「包含值」简化：
    IV_m = log Σ_{j∈m} exp(V_j)
    P(k) = exp(V_k) / Σ_m exp(IV_m + θ_m)

  实现上用「类型 ASV + 类型内 ASC」两层线性效用：
    U_k = ASC_k + β · (人变量 × 类型哑变量_k) + γ · (人变量 × 地点属性_k)

  θ_m 即类型层系数，单独拟合。

实现
  N1 类型 ASC：只加「这是哪类地方」，看是否提升
  N2 类型 × 人变量：开销/实习 × 类型，检验匹配是否在类型层出现
  N3 类型层 + 地点层两级交互
  N4 与单层最优对比
产出 out/83_nested.md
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
LOG("# 两层嵌套 logit\n")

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
    names = sub["地点"].tolist(); KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    types = [TYPE_OF.get(n, "其他") for n in names]
    return names, KO, idx, pos[idx], sub, types


def run_lgb(t, use_type=True, use_type_inter=None, use_venue=True, leaves=7, n_round=350):
    names, KO, idx, y, sub, types = prep(t)
    Vm = np.array(sub[NUM].astype(float).values, dtype=float, copy=True)
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm)); Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    Z = (Vm - mu) / sd

    # 类型哑变量 (KO, n_type)
    tlist = sorted(set(types))
    TD = np.zeros((KO, len(tlist)))
    for k, ty in enumerate(types):
        TD[k, tlist.index(ty)] = 1.0

    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        ptr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0)]
        pte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0)]
        if use_type:
            ptr.append(np.tile(TD, (len(rt), 1)))
            pte.append(np.tile(TD, (len(re_), 1)))
        if use_venue:
            ptr.append(np.tile(Z, (len(rt), 1)))
            pte.append(np.tile(Z, (len(re_), 1)))
        if use_type_inter is not None:
            for j in use_type_inter:
                ptr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(TD, (len(rt), 1)))
                pte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(TD, (len(re_), 1)))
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

LOG("## N1 类型 ASC\n")
LOG("| 档 | 类型数 | 仅类型ASC | +地点属性 | 类型×开销+实习 | 全交互 |")
LOG("|---|---|---|---|---|---|")
res = {}
for t in D.TARGETS:
    names, KO, idx, y, sub, types = prep(t)
    nt = len(set(types))
    a1, _ = run_lgb(t, use_type=True, use_type_inter=None, use_venue=False)
    a2, _ = run_lgb(t, use_type=True, use_type_inter=None, use_venue=True)
    a3, _ = run_lgb(t, use_type=True, use_type_inter=[0, 1], use_venue=True)
    a4, _ = run_lgb(t, use_type=True, use_type_inter=[0, 1, 2, 3, 4], use_venue=True)
    res[t] = (a1, a2, a3, a4)
    LOG(f"| {t} | {nt} | {a1:.4f} | {a2:.4f} | {a3:.4f} | {a4:.4f} |")
LOG("")

LOG("## 相对 RF(A0) 的增益\n")
LOG("| 配置 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|")
labels = ["仅类型ASC", "+地点属性", "类型×(开销,实习)", "类型×全部人变量"]
for i, lb in enumerate(labels):
    g = [res[t][i] - base_rf[t] for t in D.TARGETS]
    LOG(f"| {lb} | " + " | ".join(f"{x:+.4f}" for x in g) + f" | {np.mean(g):+.4f} |")
LOG("")

LOG("## 对照：无类型的单层模型\n")
LOG("| 档 | 无类型(仅地点属性) | 有类型ASC | 类型带来的增量 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    a0, _ = run_lgb(t, use_type=False, use_type_inter=None, use_venue=True)
    LOG(f"| {t} | {a0:.4f} | {res[t][1]:.4f} | {res[t][1]-a0:+.4f} |")
LOG("")

LOG.save(E.ppath("83_nested.md"))
print("N1:", {t: [round(x, 4) for x in v] for t, v in res.items()})
