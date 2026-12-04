# -*- coding: utf-8 -*-
"""05_mnl.py — 离散选择模型：人的特征 × 地点属性（交替 logit / 随机系数 logit）

    U_ik = a_k + β_i · Z_k ,  β_i = B · x_i ,  P(y_i = k) = softmax(U_ik)

本脚本用**全部**「数据表征」里可用的表征值：

  人的一侧 x_i（清单第 1–23、24–29 项）
    `人的特征_模型矩阵.csv` 的 80 列：性别/年龄/院系组/年级/宿舍/工具/共享单车/开销/
    工作日与休息日六类活动时长/时间构成占比/问卷用时/提交顺序/时间容忍度β/
    消费/出行半径/方式/出校倾向/停留时长

  地点一侧 Z_k（清单第 30–71 项，共 33 维有效数值列）
    交通可达  骑行/步行/驾车/公交 时长 + 公交费用
    活动容量  500m 与 1000m 各五类（对数 + "占休闲娱乐比"两种变换）
    消费水平  休闲中位 / P75 / 样本量、餐饮中位、体育休闲中位
    土地属性  占地面积、景区等级、门票、高德评分
    问卷聚合  停留时长、单次消费、实际出行时长与费用、可靠性、六个原因占比
              （**折内**版本，来自 问卷聚合_7折折内.json；融科资讯中心 <30 人用同档中位数补）

诚实说明两处"源头就空"的列：
  `景区消费中位_元`（23 个地点全无 sample）、`吸引力评分`（q42 在 Clean_Final 里整列为空）。
它们没有可用表征值，不参与建模，并写进报告的坑位一节——不是"用了没用"，是源头就没有。

对比的模型
  a_only         ：只估地点固定效应 a_k（= 地点热度先验）
  Z_main         ：a_k + 全部 Z_k 主效应（所有人同一套偏好）
  S_MNL          ：只有个人主效应（"每个人一套常数偏好"，作为对照）
  Z_xfor_<group> ：a_k + 指定属性组 × 个人权重（交互）
  Z_xfor_all     ：a_k + 全部 Z_k × 个人权重

用法：python 05_mnl.py [--targets q38 q39 q40]
产出 out/05_mnl_raw.csv / 05_mnl_summary.csv / 05_mnl_znames.csv / 05_mnl.md
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd

import common_models as M
import data as D

E = importlib.import_module("00_env")
LOG = D.Log()

args = sys.argv[1:]
TARGETS = D.TARGETS
if "--targets" in args:
    i = args.index("--targets")
    TARGETS = [a for a in args[i + 1:] if a.startswith("q")] or D.TARGETS

d = M.D_()
place = pd.read_csv(E.P_TABLE)
agg = json.load(open(E.P_AGG_FOLD, encoding="utf-8"))
FOLD_KEYS = sorted(agg.keys())        # f00..f06

# ------------------------------------------------------------------ Z_k：全部表征值
TIME = ["骑行时长_分", "步行时长_分", "驾车时长_分", "公交时长_分", "公交费用_元"]
CAP500 = ["学习科研容量_500m", "社工社团容量_500m", "休闲娱乐容量_500m", "实习工作容量_500m", "家庭生活容量_500m"]
CAP1000 = [c.replace("500m", "1000m") for c in CAP500]
CONSUME = ["休闲消费中位_元", "休闲消费P75_元", "休闲消费样本数", "餐饮消费中位_元", "体育休闲消费中位_元"]
LAND = ["占地面积_公顷", "景区等级", "门票_元", "高德评分"]
SURVEY_NUM = ["dwell", "spend", "travel", "fee", "rel"]
REASONS = ["距离近", "商品多", "环境好", "规模大", "级别高", "价格便宜"]
GRADE = {"3A": 1, "4A": 2, "5A": 3}       # 商圈/商场/片区/高校/办公园区 记 0


def zc(v, name):
    """标准化；缺失填 0（即均值）并另加 0/1 指示列。"""
    v = np.asarray(v, dtype=float)
    m = ~np.isnan(v)
    out = np.zeros(len(v))
    if m.sum() > 1:
        sd = v[m].std()
        out[m] = (v[m] - v[m].mean()) / (sd if sd > 1e-9 else 1.0)
    res = [(out, name)]
    if not m.all():
        res.append((m.astype(float), name + "_缺失"))
    return res


def build_Z(fold_i: int):
    """返回 {档位: (地点名 ndarray, Z K×P, 列名 list)}。问卷部分用 fold_i 的折内聚合。"""
    fk = FOLD_KEYS[fold_i]
    out = {}
    for t in D.TARGETS:
        pt = place[place["档位"] == t].reset_index(drop=True)
        parts, names = [], []

        def add(pairs):
            for v, nm in pairs:
                parts.append(v)
                names.append(nm)

        for c in TIME:                                  # 交通可达
            v = pt[c].values.astype(float)
            add(zc(np.log1p(v) if "费用" not in c else v, "log_" + c))
        for c in CAP500 + CAP1000:                      # 活动容量（对数）
            add(zc(np.log1p(pt[c].values.astype(float)), "log_" + c))
        for tag, lst in (("500", CAP500), ("1000", CAP1000)):   # 容量结构（占休闲比）
            tot = np.log1p(pt["休闲娱乐容量_%sm" % tag].values.astype(float))
            for c in [x for x in lst if "休闲娱乐" not in x]:
                short = c.split("容量")[0]
                add(zc(np.log1p(pt[c].values.astype(float)) / (tot + 1), "share%s_%s" % (tag, short)))
        for c in CONSUME:                               # 消费水平
            v = pd.to_numeric(pt[c], errors="coerce").values.astype(float)
            add(zc(np.log1p(v), "log_" + c))
        for c in LAND:                                  # 土地属性
            if c == "景区等级":
                v = np.array([GRADE.get(str(x), 0.0) for x in pt[c]], dtype=float)
                add(zc(v, c))
            elif c == "占地面积_公顷":
                add(zc(np.log1p(pd.to_numeric(pt[c], errors="coerce").values.astype(float)), "log_" + c))
            else:
                add(zc(pd.to_numeric(pt[c], errors="coerce").values.astype(float), c))
        for m in SURVEY_NUM:                            # 问卷聚合（折内）
            vals = np.array([(agg[fk].get(nm) or {}).get(m, np.nan) for nm in pt["地点"]], dtype=float)
            if np.isnan(vals).all():
                continue
            vals = np.where(np.isnan(vals), np.nanmedian(vals), vals)
            add(zc(vals, "调查_" + m))
        for r in REASONS:
            vals = np.array([(agg[fk].get(nm) or {}).get("reason_" + r, np.nan) for nm in pt["地点"]], dtype=float)
            if np.isnan(vals).all():
                continue
            vals = np.where(np.isnan(vals), np.nanmedian(vals), vals)
            add(zc(vals, "调查_原因_" + r))
        out[t] = (pt["地点"].values, np.column_stack(parts), names)
    return out


def group_idx(names):
    g = {"time": [], "cap": [], "consume": [], "land": [], "survey": []}
    for i, n in enumerate(names):
        if n.startswith(("log_骑", "log_步", "log_驾", "log_公交")):
            g["time"].append(i)
        elif "容量" in n or n.startswith("share"):
            g["cap"].append(i)
        elif "消费" in n:
            g["consume"].append(i)
        elif n.startswith(("log_占地", "景区等级", "门票", "高德评分")):
            g["land"].append(i)
        elif n.startswith("调查_"):
            g["survey"].append(i)
    return g


# ------------------------------------------------------------------ 人的特征 x_i
X0 = M.blocks()[0]["A"]                       # 80 维 + 院系/年级 one-hot
X = np.column_stack([np.ones(len(X0)), X0])   # 常数项给出 β 的基线
med = np.nanmedian(X, axis=0)
X = np.where(np.isnan(X), med, X)
sd = X.std(0)
X = (X - X.mean(0)) / np.where(sd < 1e-9, 1.0, sd)


def smax(U):
    U = U - U.max(1, keepdims=True)
    e = np.exp(U)
    return e / e.sum(1, keepdims=True)


def train(X, Z, y, idx, use_x, iters=400, lr=0.03, l2_a=1e-4, l2_B=1e-3, seed=0):
    """U_i = a + (X A) Z^T；y 为 0..K-1 的地名下标（只在具名地点上训练）。"""
    K = Z.shape[0]
    Xt, yt = X[idx], y[idx]
    Yoh = np.eye(K)[yt]
    n = len(idx)
    vc = np.bincount(yt, minlength=K) / n
    a = np.log(vc + 1e-6)
    A = np.zeros((X.shape[1], Z.shape[1]))
    ma, va = np.zeros_like(a), np.zeros_like(a)
    mA, vA = np.zeros_like(A), np.zeros_like(A)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(iters):
        P = smax(a[None, :] + (Xt @ A) @ Z.T)
        G = P - Yoh
        ga = G.mean(0) + l2_a * a
        ma, va = b1 * ma + (1 - b1) * ga, b2 * va + (1 - b2) * ga ** 2
        a -= lr * (ma / (1 - b1 ** (it + 1))) / (np.sqrt(va / (1 - b2 ** (it + 1))) + eps)
        if use_x:
            gA = (Xt.T @ G) @ Z / n + l2_B * A
            mA, vA = b1 * mA + (1 - b1) * gA, b2 * vA + (1 - b2) * gA ** 2
            A -= lr * (mA / (1 - b1 ** (it + 1))) / (np.sqrt(vA / (1 - b2 ** (it + 1))) + eps)
    return a, A


def predict(X, Z, a, A):
    return smax(a[None, :] + (X @ A) @ Z.T)


LOG("# 05 人的特征 × 地点属性（交替 logit，用全部表征值）\n")
z0 = build_Z(0)
for t in TARGETS:
    _, Z, nm = z0[t]
    g = group_idx(nm)
    LOG(f"- {t}：Z_k 共 **{len(nm)} 维**（交通 {len(g['time'])}、容量 {len(g['cap'])}、"
        f"消费 {len(g['consume'])}、土地 {len(g['land'])}、问卷聚合 {len(g['survey'])}）")
LOG("")
LOG("> 两处源头全空、无法使用：`景区消费中位_元`（23 个地点均无样本）、"
    "`吸引力评分`（q42 在 Clean_Final 里整列为空）。")
LOG(f"> x_i 用 `人的特征_模型矩阵.csv` 全部 80 列 + 院系/年级 one-hot = {X.shape[1]-1} 维（+常数项）。\n")

rows = []
t0 = time.time()
znames_all = None
for fi in range(7):
    te_idx, tr_idx = d.folds[fi]
    Ztabs = build_Z(fi)
    for t in TARGETS:
        places, Z, znames = Ztabs[t]
        znames_all = znames
        yv = d.y[t].values
        cmap = {c: i for i, c in enumerate(places)}
        y = np.array([cmap.get(v, -1) for v in yv])
        named_tr = tr_idx[y[tr_idx] >= 0]
        named_te = te_idx[y[te_idx] >= 0]
        g = group_idx(znames)
        K = Z.shape[0]
        configs = [("a_only", None, False), ("Z_main", "all", False), ("S_MNL", "xonly", True)]
        for gname in ["time", "cap", "consume", "land", "survey", "all"]:
            configs.append(("Z_xfor_" + gname, gname, True))
        for tname, gsel, use_x in configs:
            if gsel == "xonly":
                Zs = np.ones((K, 1))
                a, A = train(X, Zs, y, named_tr, use_x=True, iters=300, lr=0.02)
                Pte = predict(X[named_te], Zs, a, A)
                nZ = 1
            elif gsel is None:
                a, A = train(X, Z, y, named_tr, use_x=False, iters=300, lr=0.05)
                Pte = predict(X[named_te], Z, a, A)
                nZ = Z.shape[1]
            else:
                idx = list(range(len(znames))) if gsel == "all" else g[gsel]
                if not idx:
                    continue
                Zs = Z[:, idx]
                a, A = train(X, Zs, y, named_tr, use_x=use_x, iters=300,
                             lr=0.03 if use_x else 0.05)
                Pte = predict(X[named_te], Zs, a, A)
                nZ = len(idx)
            pred = Pte.argmax(1)
            acc_cond = float((pred == y[named_te]).mean())
            ll = float(-np.log(np.clip(Pte[np.arange(len(named_te)), y[named_te]], 1e-9, 1)).mean())
            pos = {k: j for j, k in enumerate(named_te)}
            pf = np.array([pred[pos[k]] if k in pos else -1 for k in range(len(te_idx))])
            acc_full = float((pf == y[te_idx]).mean())
            rows.append(dict(model=tname, target=t, fold=fi, acc_cond=acc_cond, acc_full=acc_full,
                             logloss_cond=ll, n_Z=nZ,
                             n_named_train=len(named_tr), n_named_test=len(named_te)))
        LOG(f"  fold{fi:02d} {t} 完成  ({time.time()-t0:.0f}s)")

raw = pd.DataFrame(rows)
raw.to_csv(E.ppath("05_mnl_raw.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame({"Z列名": znames_all}).to_csv(E.ppath("05_mnl_znames.csv"), index=False, encoding="utf-8-sig")
summ = raw.groupby(["target", "model"]).agg(
    acc_full=("acc_full", "mean"), acc_full_sd=("acc_full", "std"),
    acc_cond=("acc_cond", "mean"), acc_cond_sd=("acc_cond", "std"),
    logloss_cond=("logloss_cond", "mean"), n_Z=("n_Z", "first")).reset_index()
summ.to_csv(E.ppath("05_mnl_summary.csv"), index=False, encoding="utf-8-sig")

base = {}
for t in TARGETS:
    yy = d.y[t].astype(str).values
    named = np.where(~pd.Series(yy).str.startswith("其他").values)[0]
    vc = pd.Series(yy).value_counts()
    top = vc[~vc.index.str.startswith("其他")].index[0]
    base[t] = (yy[named] == top).mean()

LOG("\n## 汇总（条件准确率 = 只在具名地点里比；整体 = 把「其他」也算进去）\n")
for t in TARGETS:
    sub = summ[summ.target == t].sort_values("acc_cond", ascending=False)
    b = float(sub[sub.model == "a_only"]["acc_cond"].iloc[0])
    sub = sub.assign(vs_热度=(sub.acc_cond - b).round(4))
    LOG(f"\n### {t} {E.TARGET_CN[t]}（条件多数类 {base[t]:.4f}；地点热度 a_only = {b:.4f}）\n")
    LOG(D.md_table(sub[["model", "n_Z", "acc_cond", "acc_cond_sd", "acc_full", "logloss_cond", "vs_热度"]],
                   floatfmt="{:.4f}"))
    LOG("")
LOG(f"\n用时 {time.time()-t0:.0f}s")
LOG.save(E.ppath("05_mnl.md"))
