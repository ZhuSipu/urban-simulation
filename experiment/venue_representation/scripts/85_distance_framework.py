# -*- coding: utf-8 -*-
"""85_distance_framework.py — 阶段A：评测框架 + 距离接入

计划位置
  A1 统一评测框架（本脚本建立）
  A2 距离/时长/费用进入模型（用户确认：出发点取清华主楼，合理）

为什么之前漏了
  旧表 地点属性_最终版.csv 第 5-13 列已有完整交通数据：
    骑行时长_分 / 骑行距离_米 / 步行时长_分 / 步行距离_米 /
    驾车时长_分 / 驾车距离_米 / 公交时长_分 / 公交距离_米 / 公交费用_元
  而且全部 23 个地点非空。我一直没用，这是疏漏。

  距离在选择模型里是核心变量：
    · 对同一人的不同候选不同 → 可识别
    · 且它承载「成本」维度，是匹配之外的另一条机制

统一框架
  所有后续实验必须调用 run_model()，口径一致：
    · 7 折结构化折
    · 候选级展开（保持选择集显式）
    · 折内中位数填补 + 标准化
    · LightGBM 逐候选二分类，按人 argmax
产出 out/85_distance.md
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
LOG("# 阶段A：评测框架 + 距离接入\n")

# ================================================================
# 数据准备（后续实验共用）
# ================================================================
V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
OLD = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\数据表征\数据\地点属性_最终版.csv")
A0 = np.asarray(M.blocks()[0]["A0"], dtype=float)

# 距离列
DIST_COLS = ["骑行时长_分", "骑行距离_米", "步行时长_分", "步行距离_米",
             "驾车时长_分", "驾车距离_米", "公交时长_分", "公交距离_米", "公交费用_元"]
DIST_COLS = [c for c in DIST_COLS if c in OLD.columns]
LOG("## A2 距离/交通列（全部非空）\n")
LOG("| 列 | 非空 | 范围 |")
LOG("|---|---|---|")
for c in DIST_COLS:
    LOG(f"| `{c}` | {OLD[c].notna().sum()}/23 | {OLD[c].min():.1f} ~ {OLD[c].max():.1f} |")
LOG("")

# 语义类型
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
DIST_OF = OLD.set_index("地点")[DIST_COLS]

# 新表数值列
NUM = []
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    for c in V.columns:
        if str(c).startswith(pre + "_") and "_1000" in c:
            try:
                pd.to_numeric(V[c], errors="raise"); NUM.append(c)
            except (ValueError, TypeError):
                pass

# 人侧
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


# ================================================================
# A1 统一框架
# ================================================================
def get_venue_matrix(t, use_struct=None, use_dist=True, use_type=False):
    """返回 (KO, n_feat) 的候选特征矩阵，以及辅助信息。"""
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = list(sub["地点"])
    cols_struct = NUM if use_struct is None else use_struct
    parts = []
    if cols_struct:
        Mx = np.array(sub[cols_struct].astype(float).values, dtype=float, copy=True)
        med = np.nanmedian(Mx, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        na = np.where(~np.isfinite(Mx))
        Mx[na] = np.take(med, na[1])
        parts.append(Mx)
    if use_dist:
        parts.append(DIST_OF.reindex(names)[DIST_COLS].values.astype(float))
    if use_type:
        ty = [TYPE_OF.get(n, "其他") for n in names]
        tl = sorted(set(ty))
        TD = np.zeros((len(names), len(tl)))
        for k, x in enumerate(ty):
            TD[k, tl.index(x)] = 1.0
        parts.append(TD)
    if not parts:
        return np.zeros((len(names), 0)), names, sub
    Mx = np.hstack(parts)
    # 折外统一标准化（这里用全体，只影响量纲不影响折外性）
    mu = Mx.mean(0); sd = Mx.std(0); sd[sd < 1e-9] = 1.0
    return (Mx - mu) / sd, names, sub


def run_model(t, use_struct=None, use_dist=True, use_type=False,
             inter_type=None, inter_venue=None, leaves=7, n_round=350,
             ret_folds=False):
    """统一评测入口。"""
    Zm, names, sub = get_venue_matrix(t, use_struct, use_dist, use_type)
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    idx = np.where(pos >= 0)[0]
    y = pos[idx]
    ty = [TYPE_OF.get(n, "其他") for n in names]
    tl = sorted(set(ty))
    TD = np.zeros((KO, len(tl)))
    for k, x in enumerate(ty):
        TD[k, tl.index(x)] = 1.0

    accs = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        rt = idx[trm]; re_ = idx[tem]
        btr = [np.repeat(A0[rt], KO, axis=0), np.repeat(Pn[rt], KO, axis=0)]
        bte = [np.repeat(A0[re_], KO, axis=0), np.repeat(Pn[re_], KO, axis=0)]
        if Zm.shape[1]:
            btr.append(np.tile(Zm, (len(rt), 1)))
            bte.append(np.tile(Zm, (len(re_), 1)))
        for j in (inter_type or []):
            btr.append(np.repeat(Pn[rt][:, [j]], KO, axis=0) * np.tile(TD, (len(rt), 1)))
            bte.append(np.repeat(Pn[re_][:, [j]], KO, axis=0) * np.tile(TD, (len(re_), 1)))
        for j in (inter_venue or []):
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
    return (accs, float(np.mean(accs))) if ret_folds else float(np.mean(accs))


# 基线
base_rf = {}
share_acc = {}
LOG("## A3 参照系\n")
LOG("| 档 | 多数类 | 训练折份额 | RF(A0) |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    ylab = d.y[t].astype(str).values
    maj = float(pd.Series(ylab).value_counts(normalize=True).iloc[0])
    names = list(V[V["档位"] == t]["地点"])
    KO = len(names)
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in ylab])
    idx = np.where(pos >= 0)[0]; y = pos[idx]
    sh = []
    for te, tr in d.folds:
        trm = np.isin(idx, tr); tem = np.isin(idx, te)
        s = np.bincount(y[trm], minlength=KO) / trm.sum()
        sh.append(float((np.full(tem.sum(), s.argmax()) == y[tem]).mean()))
    share_acc[t] = float(np.mean(sh))
    b = []
    for te, tr in d.folds:
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                     random_state=E.SEED, n_jobs=1)
        clf.fit(A0[tr], ylab[tr]); b.append(float((clf.predict(A0[te]) == ylab[te]).mean()))
    base_rf[t] = float(np.mean(b))
    LOG(f"| {t} | {maj:.4f} | {share_acc[t]:.4f} | {base_rf[t]:.4f} |")
LOG("")

# ================================================================
# A2 距离的贡献
# ================================================================
LOG("## A2 距离/交通的贡献\n")
LOG("| 档 | 仅距离 | 仅地点结构 | 距离+结构 | 相对份额 |")
LOG("|---|---|---|---|---|")
dres = {}
for t in D.TARGETS:
    a_d = run_model(t, use_struct=[], use_dist=True)
    a_s = run_model(t, use_struct=None, use_dist=False)
    a_ds = run_model(t, use_struct=None, use_dist=True)
    dres[t] = (a_d, a_s, a_ds)
    LOG(f"| {t} | {a_d:.4f} | {a_s:.4f} | {a_ds:.4f} | {a_ds-share_acc[t]:+.4f} |")
LOG("")

LOG("**各距离变量单独贡献：**\n")
LOG("| 档 | 骑行时长 | 步行距离 | 驾车时长 | 公交费用 |")
LOG("|---|---|---|---|---|")
for t in D.TARGETS:
    row = []
    for c in ["骑行时长_分", "步行距离_米", "驾车时长_分", "公交费用_元"]:
        if c not in DIST_COLS:
            row.append("—"); continue
        # 只留这一列距离
        keep = [c]
        colsd = DIST_COLS[:]
        try:
            DIST_COLS[:] = keep
            a = run_model(t, use_struct=[], use_dist=True)
            row.append(f"{a:.4f}")
        finally:
            DIST_COLS[:] = colsd
    LOG(f"| {t} | " + " | ".join(row) + " |")
LOG("")

LOG.save(E.ppath("85_distance.md"))
print("A2 dist:", {t: [round(x, 4) for x in v] for t, v in dres.items()})
print("share:", {t: round(v, 4) for t, v in share_acc.items()})
