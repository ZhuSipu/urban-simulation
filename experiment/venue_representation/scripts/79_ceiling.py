# -*- coding: utf-8 -*-
"""79_ceiling.py — 信息上限：地点表征到底还能榨出多少

78 的结论
  潜效用 +0.0284 / 候选GBM +0.0286 / 融合 +0.0292
  两者 5:5 打平、11 次平局 → 没有互补性，学的是同一个信号

这提示瓶颈不在结构，在信息。本轮直接量化上限。

上限检验
  L1  换基线：不用 RF(A0)，而用「同档内按训练折份额随机猜」
      这是真正的参照系：如果地点特征学不到「谁去谁家」，就该等于它
  L2  Oracle：用真实标签训练、真实标签测试（Upper bound，仅参考）
  L3  人侧信息上限：只用 A0 的贝叶斯最优（按 A0 组合分组的后验）
      如果这个值接近我们的成绩，说明人的信息已被榨干
  L4  地点侧信息上限：只用地点属性 + ASC 的贝叶斯最优
      如果地点侧单独很弱，说明地点属性能提供的「基准偏好」有限
  L5  「谁知道去哪」：把标签本身作为特征的可预测性
      用 bootstrap 估计当前成绩的置信区间，判断 +0.029 是否稳定超过噪声
产出 out/79_ceiling.md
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
LOG("# 信息上限分析\n")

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


def prep(t):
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
    return names, KO, idx, pos[idx], (Vm - mu) / sd


def gbm_scores(t):
    KO, idx, y, Z = None, None, None, None
    names, KO, idx, y, Z = prep(t)
    out = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        def f(rows):
            m = len(rows)
            return np.hstack([np.repeat(A0[rows], KO, axis=0),
                              np.repeat(Pn[rows], KO, axis=0), np.tile(Z, (m, 1))])
        Xtr = f(rt); Xte = f(re_)
        yb = np.zeros(len(rt) * KO); yb[np.arange(len(rt)) * KO + y[trm]] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=7,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=350)
        out.append((re_, bst.predict(Xte).reshape(len(re_), KO), y[tem]))
    return out


# L1 参照系：训练折份额
LOG("## L1 参照系：按训练折的地点份额猜\n")
LOG("| 档 | 多数类 | 训练折份额 argmax | 候选GBM |")
LOG("|---|---|---|---|")


def cond_numeric(c):
    try:
        v = pd.to_numeric(c, errors="coerce")
        return v
    except Exception:
        return None


l1 = {}
for t in D.TARGETS:
    names, KO, idx, y, Z = prep(t)
    ylab = d.y[t].astype(str).values
    maj = float(pd.Series(ylab).value_counts(normalize=True).iloc[0])
    # 训练折份额
    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        share = np.bincount(y[trm], minlength=KO) / trm.sum()
        pred = share.argmax()
        accs.append(float((np.full(tem.sum(), pred) == y[tem]).mean()))
    g = gbm_scores(t)
    ag = float(np.mean([float((s.argmax(1) == yy).mean()) for _, s, yy in g]))
    l1[t] = (maj, float(np.mean(accs)), ag, names, share)
    LOG(f"| {t} | {maj:.4f} | {np.mean(accs):.4f} | {ag:.4f} |")
LOG("")

# L2 Oracle
LOG("## L2 Oracle（训练=测试，仅作上限参考）\n")
LOG("| 档 | 特征 | Oracle 准确率 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    names, KO, idx, y, Z = prep(t)
    def f(rows):
        m = len(rows)
        return np.hstack([np.repeat(A0[rows], KO, axis=0),
                          np.repeat(Pn[rows], KO, axis=0), np.tile(Z, (m, 1))])
    X = f(idx)
    yb = np.zeros(len(idx) * KO); yb[np.arange(len(idx)) * KO + y] = 1.0
    ds = lgb.Dataset(X, label=yb)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=15,
                  min_data_in_leaf=10, verbose=-1, seed=E.SEED, num_threads=1)
    bst = lgb.train(params, ds, num_boost_round=400)
    acc = float((bst.predict(X).reshape(len(idx), KO).argmax(1) == y).mean())
    LOG(f"| {t} | A0+人+地 | {acc:.4f} |")
LOG("")

# L3 人侧贝叶斯最优：按 A0 完全相同的组合取后验
LOG("## L3 人侧信息上限（A0 相同者的后验众数）\n")
LOG("做法：训练折里，对每个 A0 向量完全相同的组，取该组最常选的地点。")
LOG("这近似「只用人的信息能达到的最优」。\n")
LOG("| 档 | 本方案(GBM) | 人侧后验上限 | 差距 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    accs = []
    for te, tr in d.folds:
        key_tr = {}
        for i in tr:
            k = A0[i].tobytes()
            key_tr.setdefault(k, []).append(ylab[i])
        best = {k: pd.Series(v).value_counts().index[0] for k, v in key_tr.items()}
        glob = pd.Series(ylab[tr]).value_counts().index[0]
        p = [best.get(A0[i].tobytes(), glob) for i in te]
        accs.append(float((np.array(p) == ylab[te]).mean()))
    LOG(f"| {t} | {l1[t][2]:.4f} | {np.mean(accs):.4f} | {l1[t][2]-np.mean(accs):+.4f} |")
LOG("")

# L5 bootstrap
LOG("## L5 当前成绩的置信区间（bootstrap 1000 次，折间重采样）\n")
LOG("| 档 | 增益均值 | 95% CI 下界 | 95% CI 上界 | 显著为正? |")
LOG("|---|---|---|---|---|")
rng = np.random.default_rng(2024)
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    rf_f = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], ylab[tr])
        rf_f.append(float((clf.predict(A0[te]) == ylab[te]).mean()))
    g = gbm_scores(t)
    gb_f = [float((s.argmax(1) == yy).mean()) for _, s, yy in g]
    d_folds = np.array(gb_f) - np.array(rf_f)
    bs = np.array([d_folds[rng.integers(0, 7, 7)].mean() for _ in range(1000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    LOG(f"| {t} | {d_folds.mean():+.4f} | {lo:+.4f} | {hi:+.4f} | "
        + ("是" if lo > 0 else "**否**") + " |")
LOG("")

LOG.save(E.ppath("79_ceiling.md"))
print("L1:", {t: (round(v[0], 4), round(v[1], 4), round(v[2], 4)) for t, v in l1.items()})
