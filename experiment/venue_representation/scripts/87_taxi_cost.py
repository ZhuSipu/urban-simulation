# -*- coding: utf-8 -*-
"""87_taxi_cost.py — 出租车成本：把驾车时长/距离转成学生真实可用的交通方式

用户指出
  驾车时间可转化为出租车时间来用，出租车成本要算（学生默认不开车）。

这解决了什么
  旧表有 驾车时长_分 / 驾车距离_米 / 公交费用_元，但缺出租车费用。
  学生出行方式实际是：步行、骑车、公交/地铁、打车（打车替掉自驾）。
  所以「驾驶」这一列的语义应改为「出租车」，并补上费用。

北京出租车计价（2013 年起，现行标准）
  起步价 13 元 / 3 公里
  超过 3 公里：2.3 元/公里
  超过 15 公里：加收 50% 空驶费（即 3.45 元/公里）
  燃油附加费：1 元/次
  低速等候：不计（无拥堵数据）
  夜间 23:00-05:00 加价 20%（按白天基准，不夜间加）

  因此
    cost(d) = 13 + 1 + 2.3*(min(d,15)-3) + 3.45*max(d-15,0)     d>3
            = 13 + 1                                            d<=3

本脚本
  X1 计算 23 地点的出租车费用与时长
  X2 用「时间成本」与「金钱成本」两种口径进入模型
      时间成本：各方式耗时的加权最小
      金钱成本：各方式费用
  X3 检验：加入出租车维度后 q38/q39/q40 是否改善
产出 out/87_taxi.md + 出租车成本表.csv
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
LOG("# 出租车成本\n")

OLD = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\数据表征\数据\地点属性_最终版.csv")
V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

# ================================================================
# X1 北京出租车计价
# ================================================================
BASE_FARE = 13.0      # 起步价
BASE_KM = 3.0         # 起步公里
PER_KM = 2.3          # 3 公里以上单价
FAR_KM = 15.0         # 空驶费起算公里
FAR_MULT = 1.5        # 空驶费倍数
SURCHARGE = 1.0       # 燃油附加费


def taxi_cost(d_m):
    """d_m: 驾车距离（米）。返回出租车费用（元）。"""
    km = d_m / 1000.0
    if km <= BASE_KM:
        return BASE_FARE + SURCHARGE
    c = BASE_FARE + SURCHARGE + PER_KM * (min(km, FAR_KM) - BASE_KM)
    if km > FAR_KM:
        c += PER_KM * FAR_MULT * (km - FAR_KM)
    return c


OLD["出租车费用_元"] = [taxi_cost(x) for x in OLD["驾车距离_米"]]
OLD["出租车时长_分"] = OLD["驾车时长_分"] * 1.15   # 含上下客与等待，估 +15%

LOG("## X1 出租车成本表\n")
LOG("计价：起步 %.0f 元/%.0f km，每 km %.1f 元，超 %.0f km 加收 %.0f%%，燃油附加 %.0f 元\n"
    % (BASE_FARE, BASE_KM, PER_KM, FAR_KM, (FAR_MULT - 1) * 100, SURCHARGE))
LOG("| 地点 | 驾车距离_m | 出租车时长_分 | 出租车费用_元 | 公交费用_元 | 骑行时长_分 |")
LOG("|---|---|---|---|---|---|")
for _, r in OLD.iterrows():
    LOG(f"| {r['地点']} | {r['驾车距离_米']:.0f} | {r['出租车时长_分']:.1f} | "
        f"{r['出租车费用_元']:.1f} | {r['公交费用_元']:.1f} | {r['骑行时长_分']:.1f} |")
LOG("")

OLD[["地点", "出租车费用_元", "出租车时长_分"]].to_csv(
    E.ppath("出租车成本.csv"), index=False, encoding="utf-8-sig")

# ================================================================
# 交通维度特征
# ================================================================
TRANS = OLD.set_index("地点")[[
    "步行时长_分", "骑行时长_分", "公交时长_分", "公交费用_元",
    "出租车时长_分", "出租车费用_元", "驾车时长_分", "驾车距离_米",
]]
# 派生：最省时的出行方式耗时、最省钱的费用
TRANS["最快到达_分"] = TRANS[["步行时长_分", "骑行时长_分", "公交时长_分", "出租车时长_分"]].min(axis=1)
TRANS["最低花费_元"] = TRANS[["公交费用_元", "出租车费用_元"]].min(axis=1)
# 时间金钱权衡：单位时间节省的额外花费
TRANS["省钱换时间"] = (TRANS["出租车费用_元"] - TRANS["公交费用_元"]) / \
                     np.maximum(TRANS["公交时长_分"] - TRANS["出租车时长_分"], 0.1)
TRANS = TRANS.replace([np.inf, -np.inf], np.nan)

TRANS_COLS = ["步行时长_分", "骑行时长_分", "公交时长_分", "公交费用_元",
              "出租车时长_分", "出租车费用_元", "最快到达_分", "最低花费_元", "省钱换时间"]

# 其他准备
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

NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass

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


def run(t, use_struct=True, use_trans="all", inter_trans=None, leaves=7, n_round=350):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = list(sub["地点"]); KO = len(names)
    ylab = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in ylab])
    idx = np.where(pos >= 0)[0]; y = pos[idx]

    parts = []
    if use_struct:
        Mx = np.array(sub[NUM].astype(float).values, dtype=float, copy=True)
        med = np.nanmedian(Mx, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        na = np.where(~np.isfinite(Mx)); Mx[na] = np.take(med, na[1])
        parts.append(Mx)
    if use_trans:
        cols_t = TRANS_COLS if use_trans == "all" else use_trans
        T = TRANS.reindex(names)[cols_t].values.astype(float)
        med = np.nanmedian(T, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        na = np.where(~np.isfinite(T)); T[na] = np.take(med, na[1])
        parts.append(T)
    if not parts:
        return np.nan
    Mx = np.hstack(parts)
    mu = Mx.mean(0); sd = Mx.std(0); sd[sd < 1e-9] = 1.0
    Zm = (Mx - mu) / sd

    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        btr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0),
               np.tile(Zm, (len(rt), 1))]
        bte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0),
               np.tile(Zm, (len(re_), 1))]
        for j in (inter_trans or []):
            btr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(Zm, (len(rt), 1)))
            bte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(Zm, (len(re_), 1)))
        Xtr = np.hstack(btr); Xte = np.hstack(bte)
        yb = np.zeros(len(rt) * KO); yb[np.arange(len(rt)) * KO + y[trm]] = 1.0
        ds = lgb.Dataset(Xtr, label=yb)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=leaves,
                      min_data_in_leaf=30, feature_fraction=0.7,
                      bagging_fraction=0.8, bagging_freq=5,
                      verbose=-1, seed=E.SEED, num_threads=1)
        bst = lgb.train(params, ds, num_boost_round=n_round)
        pr = bst.predict(Xte).reshape(len(re_), KO).argmax(1)
        accs.append(float((pr == y[tem]).mean()))
    return float(np.mean(accs))


SHARE = {}
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    names = list(V[V["档位"] == t]["地点"]); KO = len(names)
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in ylab])
    idx = np.where(pos >= 0)[0]; y = pos[idx]
    sh = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        s = np.bincount(y[trm], minlength=KO) / trm.sum()
        sh.append(float((np.full(tem.sum(), s.argmax()) == y[tem]).mean()))
    SHARE[t] = float(np.mean(sh))

LOG("## X3 交通维度对模型的影响\n")
LOG("份额基线：q38 %.4f / q39 %.4f / q40 %.4f\n" % (SHARE["q38"], SHARE["q39"], SHARE["q40"]))
LOG("| 配置 | q38 | q39 | q40 | 均值相对份额 |")
LOG("|---|---|---|---|---|")
cfgs = [
    ("仅地点结构", dict(use_struct=True, use_trans=None)),
    ("仅交通（含出租车）", dict(use_struct=False, use_trans="all")),
    ("仅步行+骑行", dict(use_struct=False, use_trans=["步行时长_分", "骑行时长_分"])),
    ("仅公交", dict(use_struct=False, use_trans=["公交时长_分", "公交费用_元"])),
    ("仅出租车", dict(use_struct=False, use_trans=["出租车时长_分", "出租车费用_元"])),
    ("结构+交通", dict(use_struct=True, use_trans="all")),
]
best = None
for lb, kw in cfgs:
    cells = [run(t, **kw) for t in D.TARGETS]
    g = [cells[i] - SHARE[t] for i, t in enumerate(D.TARGETS)]
    LOG(f"| {lb} | " + " | ".join(f"{c:.4f}" for c in cells) + f" | {np.mean(g):+.4f} |")
    if best is None or np.mean(g) > best[0]:
        best = (np.mean(g), lb, cells)
LOG("")

LOG("## X3b 人×交通 交互（开销决定能否打车）\n")
LOG("| 档 | 开销×全部交通 | 相对无交互 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    a0 = run(t, use_struct=False, use_trans="all")
    a1 = run(t, use_struct=False, use_trans="all", inter_trans=[0])
    LOG(f"| {t} | {a1:.4f} | {a1-a0:+.4f} |")
LOG("")

LOG.save(E.ppath("87_taxi.md"))
print("share:", {t: round(v, 4) for t, v in SHARE.items()})
for lb, kw in cfgs:
    print(lb, [round(run(t, **kw), 4) for t in D.TARGETS])
