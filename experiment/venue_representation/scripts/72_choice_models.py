# -*- coding: utf-8 -*-
"""72_choice_models.py — 行为选择建模：保持选择集显式

核心原则
  这是「行为选择建模」。被解释的是「人在候选集里挑一个」这个行为。
  所以：
    · 选择集必须显式存在，每个决策单元 = (人 i, 候选集 K_t)
    · 模型输出必须是该候选集上的概率分布
    · 地点属性是「候选的属性」，不是「人的属性」
    · 人×地交互是唯一可识别的个体差异来源

  前一轮的错误：把候选展开成长表后，用「人」的掩码去索引，
  丢失了选择集结构。本脚本用 (n_人, KO, n_feat) 三维张量表达。

实现五个模型（都保持选择集显式）
  C0  纯 ASC                       —— 基线，等价多数类
  C1  ASC + 单项交互（条件 logit） —— 已验证翻不动预测
  C2  ASC + 地点属性做 ASC 线性组合（地点属性决定基准效用）
  C3  多分类 MLP on 人特征, 但候选属性通过「打分函数」进入
      即：score(i,k) = f(person_i, venue_k)，用 softmax 归一
  C4  LightGBM 逐候选二分类 + softmax 归一
      每个 (i,k) 一个样本，特征 = [人, 地, 交互]，输出经 softmax 归一到候选集

口径：7 折结构化，缺失折内中位数，不碰 Batch。
产出 out/72_choice.md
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
LOG("# 行为选择建模：保持选择集显式\n")
LOG("原则：每个决策单元 = (人 i, 候选集 K_t)，模型输出必须是该候选集上的分布。")
LOG("地点属性是候选的属性，人×地交互是个体差异的唯一来源。\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)
nA = A0.shape[1]

# ---------------------------------------------------------------- 人侧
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
    spend,
    h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
]).astype(float)
PERS = np.where(np.isfinite(PERS), PERS, np.nanmedian(PERS, axis=0))
Pn = (PERS - PERS.mean(0)) / (PERS.std(0) + 1e-9)
nP = Pn.shape[1]

# ---------------------------------------------------------------- 地点
NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass
LOG("地点数值列：" + str(len(NUM)) + "（_1000 档）\n")


def build(t):
    """返回选择集张量。"""
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist()
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    keep = pos >= 0
    idx = np.where(keep)[0]
    y = pos[idx]

    Vm = sub[NUM].astype(float).values          # (KO, n_attr)
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm))
    Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    Z = (Vm - mu) / sd                           # (KO, n_attr)
    return dict(sub=sub, names=names, KO=KO, idx=idx, y=y, Z=Z, n_attr=Z.shape[1])


# ================================================================
# C4：逐候选二分类 + softmax 归一（最能表达选择集）
# ================================================================
def run_c4(t, use_venue=True, use_inter=True, n_round=200):
    B = build(t)
    KO, Z, idx, y = B["KO"], B["Z"], B["idx"], B["y"]
    n_attr = Z.shape[1]

    def feats(rows):
        """rows: 样本索引数组 → (len*KO, d)"""
        A = A0[rows]; P = Pn[rows]
        m = len(rows)
        blocks = [np.repeat(A, KO, axis=0), np.repeat(P, KO, axis=0)]
        if use_venue:
            blocks.append(np.tile(Z, (m, 1)))
        if use_inter:
            for j in range(nP):
                blocks.append(np.repeat(P[:, [j]], KO, axis=0) * np.tile(Z, (m, 1)))
        return np.hstack(blocks)

    accs = []
    for te, tr in d.folds:
        tr2 = idx[np.isin(idx, tr)]
        te2 = idx[np.isin(idx, te)]
        ytr = y[np.isin(idx, tr)]; yte = y[np.isin(idx, te)]
        Xtr = feats(tr2); Xte = feats(te2)
        yb_tr = np.zeros(len(tr2) * KO); yb_tr[np.arange(len(tr2)) * KO + ytr] = 1.0
        ds = lgb.Dataset(Xtr, label=yb_tr)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=15,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=n_round)
        s = bst.predict(Xte).reshape(len(te2), KO)
        # softmax 归一后取 argmax（等价于逐行 argmax，但归一后可算概率）
        pr = s.argmax(1)
        accs.append(float((pr == yte).mean()))
    return float(np.mean(accs)), accs


# ================================================================
# 基线
# ================================================================
LOG("## 基线\n")
base = {}
LOG("| 档 | 多数类 | RF on A0 |")
LOG("|---|---|---|")
LOG("| 档 | 多数类 | RF(A0) |")
LOG("|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    maj = float(pd.Series(y).value_counts(normalize=True).iloc[0])
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], y[tr])
        b.append(float((clf.predict(A0[te]) == y[te]).mean()))
    base[t] = dict(maj=maj, rf=float(np.mean(b)))
    LOG(f"| {t} | {maj:.4f} | {base[t]['rf']:.4f} |")
LOG("")

# ================================================================
# C4 消融
# ================================================================
LOG("## C4 逐候选分类 + 按选择集归一\n")
LOG("特征三件套的消融，检验地点属性和交互各自贡献多少。\n")
LOG("| 配置 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|")
cfgs = [
    ("人+A0 特征（无地点）", dict(use_venue=False, use_inter=False)),
    ("+ 地点属性", dict(use_venue=True, use_inter=False)),
    ("+ 地点 + 人×地交互", dict(use_venue=True, use_inter=True)),
    ("  （仅交互，无地点主效应）", dict(use_venue=False, use_inter=True)),
]
c4res = {}
for name, kw in cfgs:
    cells = []
    for t in D.TARGETS:
        a, _ = run_c4(t, **kw)
        cells.append(a)
    c4res[name] = cells
    LOG("| " + name + " | " + " | ".join(f"{c:.4f}" for c in cells) + f" | {np.mean(cells):.4f} |")
LOG("")
LOG("**相对 RF(A0) 的增益：**\n")
LOG("| 配置 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|")
for name, kw in cfgs:
    cells = c4res[name]
    g = [cells[i] - base[t]["rf"] for i, t in enumerate(D.TARGETS)]
    LOG("| " + name + " | " + " | ".join(f"{x:+.4f}" for x in g) + f" | {np.mean(g):+.4f} |")
LOG("")

LOG.save(E.ppath("72_choice.md"))
print("C4 done")
for k, v in c4res.items():
    g = [v[i] - base[t]["rf"] for i, t in enumerate(D.TARGETS)]
    print(k, [round(x, 4) for x in g], "avg", round(float(np.mean(g)), 4))
