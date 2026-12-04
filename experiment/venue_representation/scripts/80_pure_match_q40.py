# -*- coding: utf-8 -*-
"""80_pure_match_q40.py — 在 q40 上把「热度」剥离，看还剩多少「匹配」

问题
  79 的 L1 显示：训练折份额（=知道哪个地点热门）在 q38/q39 已经等于
  我们模型的成绩，q40 只有 +0.011 的净匹配信号。
  所以必须把「热度」从地点属性里剥掉，看地点属性能否提供额外信息。

做法
  P1  先用「规模/流量」类列做热度代理，检验它有多强的解释力
  P2  把地点属性对热度回归，取残差 —— 残差代表「业态结构」而非「规模」
  P3  在模型里显式放入 [热度, 残差] 两组，看残差是否还有独立贡献
  P4  人 × 业态结构：检验「不同人的偏好差异」是否只在残差维度上出现
  P5  分人群看：谁对业态结构敏感

为什么这样做
  如果地点属性只是热度的替代品，那么去掉热度后，q40 的增益应该消失。
  如果 q40 的 +0.011 是真实的匹配信号，去掉热度后应该仍然存在。
产出 out/80_pure_match.md
"""
import importlib
import os
import re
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
LOG("# q40：剥离热度后的纯匹配信号\n")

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
PERS = np.column_stack([
    spend, h_wd["实习"] * 5 + h_we["实习"] * 2,
    h_wd["学习"] * 5 + h_we["学习"] * 2,
    h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    h_wd["社工"] * 5 + h_we["社工"] * 2,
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

# ----------------------------------------------------------------
# 热度代理列：含「规模/数量/流量」语义的列
# ----------------------------------------------------------------
HEAT_PAT = re.compile(
    r"(商户数|POI总数|POI总量|总数|总数量|有效数|有效像元|"
    r"学生高频量|中性量|实习就业量|剔除量|竞品数|双覆盖点数|"
    r"建筑数|站数|交叉口数|类别数|办公面积|商业面积|住宅面积)")
HEAT = [c for c in NUM if HEAT_PAT.search(c)]
NEUT = [c for c in NUM if c not in HEAT]
LOG("## 热度代理列（" + str(len(HEAT)) + " 个）\n")
for c in HEAT:
    LOG("- `" + c + "`")
LOG("")
LOG("**结构类列（" + str(len(NEUT)) + " 个）：** 占比、熵、价格、距离、高度等\n")


def prep(t):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist(); KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    return names, KO, idx, pos[idx], sub


def zmat(sub, cols, KO):
    Vm = np.array(sub[cols].astype(float).values, dtype=float, copy=True)
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm))
    Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    return (Vm - mu) / sd


def run(t, groups, use_person=True, leaves=7, n_round=350):
    """groups: dict{name: cols}，全部作为候选属性进模型。"""
    names, KO, idx, y, sub = prep(t)
    Zs = {g: zmat(sub, cols, KO) for g, cols in groups.items() if len(cols) > 0}
    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        blocks_tr = [np.repeat(A0[rt], KO, axis=0)]
        blocks_te = [np.repeat(A0[re_], KO, axis=0)]
        if use_person:
            blocks_tr.append(np.repeat(Pn[rt], KO, axis=0))
            blocks_te.append(np.repeat(Pn[re_], KO, axis=0))
        for g, Z in Zs.items():
            blocks_tr.append(np.tile(Z, (len(rt), 1)))
            blocks_te.append(np.tile(Z, (len(re_), 1)))
        Xtr = np.hstack(blocks_tr); Xte = np.hstack(blocks_te)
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


# 基线：只用 A0 + 人侧，无任何地点属性
LOG("## P0 基线（无地点属性，也无法感知候选差异）\n")
LOG("当模型没有任何候选属性时，它只能对所有人输出同一个地点。\n")
LOG("| 档 | RF(A0) | 训练折份额 argmax | 无地点属性的候选模型 |")
LOG("|---|---|---|---|")
baseline = {}
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], ylab[tr])
        b.append(float((clf.predict(A0[te]) == ylab[te]).mean()))
    names, KO, idx, y, sub = prep(t)
    sh = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        share = np.bincount(y[trm], minlength=KO) / trm.sum()
        sh.append(float((np.full(tem.sum(), share.argmax()) == y[tem]).mean()))
    a_nofeat, _ = run(t, {}, use_person=True)
    baseline[t] = dict(rf=float(np.mean(b)), share=float(np.mean(sh)), nofeat=a_nofeat)
    LOG(f"| {t} | {np.mean(b):.4f} | {np.mean(sh):.4f} | {a_nofeat:.4f} |")
LOG("")

# P1/P2/P3
LOG("## P1-P3 热度 vs 结构 vs 全部\n")
LOG("| 档 | 配置 | 准确率 | 相对份额 | 相对无属性 |")
LOG("|---|---|---|---|---|")
res = {}
for t in D.TARGETS:
    cfgs = [
        ("仅热度代理(" + str(len(HEAT)) + ")", {"heat": HEAT}),
        ("仅结构(" + str(len(NEUT)) + ")", {"struct": NEUT}),
        ("热度+结构", {"heat": HEAT, "struct": NEUT}),
    ]
    for label, g in cfgs:
        a, _ = run(t, g)
        res[(t, label)] = a
        LOG(f"| {t} | {label} | {a:.4f} | {a-baseline[t]['share']:+.4f} | "
            f"{a-baseline[t]['nofeat']:+.4f} |")
LOG("")

# P4 人 x 结构：只在结构维度上做交互
LOG("## P4 人×结构交互（只在结构列上做，不用热度）\n")
LOG("| 档 | 人变量 | 结构主效应 | 结构主效应+交互 | 交互净贡献 |")
LOG("|---|---|---|---|---|")
PN = ["开销", "实习", "学习", "休闲", "社工"]
for t in D.TARGETS:
    names, KO, idx, y, sub = prep(t)
    Zs = zmat(sub, NEUT, KO)
    a_struct, _ = run(t, {"struct": NEUT})
    for j, pname in enumerate(PN):
        accs = []
        for te, tr in d.folds:
            trm = np.isin(idx, tr); tem = np.isin(idx, te)
            rt = idx[trm]; re_ = idx[tem]
            btr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0),
                   np.tile(Zs, (len(rt), 1))]
            bte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0),
                   np.tile(Zs, (len(re_), 1))]
            # 交互：该人变量 × 结构列
            btr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(Zs, (len(rt), 1)))
            bte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(Zs, (len(re_), 1)))
            Xtr = np.hstack(btr); Xte = np.hstack(bte)
            yb = np.zeros(len(rt) * KO); yb[np.arange(len(rt)) * KO + y[trm]] = 1.0
            ds = lgb.Dataset(Xtr, label=yb)
            params = dict(objective="binary", learning_rate=0.05, num_leaves=7,
                          min_data_in_leaf=30, feature_fraction=0.7,
                          bagging_fraction=0.8, bagging_freq=5,
                          verbose=-1, seed=E.SEED, num_threads=1)
            bst = lgb.train(params, ds, num_boost_round=350)
            pr = bst.predict(Xte).reshape(len(re_), KO).argmax(1)
            accs.append(float((pr == y[tem]).mean()))
        a_int = float(np.mean(accs))
        LOG(f"| {t} | {pname} | {a_struct:.4f} | {a_int:.4f} | {a_int-a_struct:+.4f} |")
LOG("")

LOG.save(E.ppath("80_pure_match.md"))
print("P0:", {t: {k: round(v, 4) for k, v in b.items()} for t, b in baseline.items()})
print("P1-3 q40:", {k[1]: round(v, 4) for k, v in res.items() if k[0] == "q40"})
