# -*- coding: utf-8 -*-
"""54_structured.py — 阶段 B：结构化选择模型（核心）

设计原则
  条件 logit：U_ik = ASC_k + Σ_m β_m · (人变量_i,m × 地点属性_k,m)
  每个 β_m 是一条机制，参数少、可解释、不需要大样本。

四条机制（对应「消费、时间、专业、交通都需非黑盒表达」）
  M_cons   消费：月开销 × 地点消费水平
  M_time   时间：空余小时 × 单程时长
  M_major  专业：实习/学习时长 × 实习/学习容量
  M_trans  交通：交通能力 × 可达距离

逐步加入
  S0  ASC 基线
  S1  + 消费
  S2  + 时间
  S3  + 专业
  S4  + 交通
  S5  四条全上
  S6  四条全上 + 院系距离（阶段 C 预留）

对照
  M0  多数类
  M1  随机森林 A0

口径：7 折结构化折，折内拟合，不碰 Batch，排除 去过人数。
产出 out/54_structured.md / 54_structured.csv
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()
pt = pd.read_csv(E.P_TABLE)
raw = pd.read_excel(E.CLEAN)

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOG = D.Log()
LOG("# 54 阶段 B：结构化选择模型\n")
LOG("## 模型形式\n")
LOG("条件 logit：`U_ik = ASC_k + Σ_m β_m · (人变量_i,m × 地点属性_k,m)`")
LOG("")
LOG("每个 β 是一条机制。参数总数 = 类别数 + 机制数，远少于随机森林。\n")

# ================================================================ 构造人侧变量
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}


def slot(col_idx):
    return rh[cl[POS[col_idx]]].astype(str).map(SLOT).fillna(0.0).values


# 时间（小时/周）
h_wd = {a: slot(v) for a, v in WD.items()}
h_we = {a: slot(v) for a, v in WE.items()}
hours_wd = sum(h_wd.values())
hours_we = sum(h_we.values())
# 空余 = 24*5 - 睡眠 - 学习 - 工作，近似
free_wd = np.clip(24 * 5 - (h_wd["学习"] + h_wd["实习"]), 0, None)
free_we = np.clip(24 * 2 - (h_we["学习"] + h_we["实习"]), 0, None)
free_total = free_wd + free_we

# 实习强度
intern_h = h_wd["实习"] * 5 + h_we["实习"] * 2
study_h = h_wd["学习"] * 5 + h_we["学习"] * 2

# 消费（序）
spend_lv = d.five["开销"].astype(str)
spend_order = {k: i for i, k in enumerate(
    ["500元以下", "500-1000元", "1000-2000元", "2000-3000元", "3000-5000元", "5000元以上"])}
spend_seq = spend_lv.map(spend_order).fillna(2.0).values

# 交通能力
bike = d.five["性别"].astype(str).values  # 占位，下面取真实列
TRANSPORT_COL = 7
SHARED_COL = 8
transport = pd.read_excel(E.CLEAN, usecols=[TRANSPORT_COL, SHARED_COL])
tcol = transport.columns.tolist()
motor = transport[tcol[0]].astype(str).str.contains("电动").values.astype(float)
bicycle = transport[tcol[0]].astype(str).str.contains("自行车").values.astype(float)
shared = transport[tcol[1]].astype(str).map(
    {"经常使用": 2.0, "偶尔使用": 1.0, "从不使用": 0.0}).fillna(0.0).values
trans_cap = motor + bicycle + 0.5 * shared

LOG("## 人侧变量构造\n")
LOG("| 变量 | 定义 | 均值 | 标准差 |")
LOG("|---|---|---|---|")
for nm, v in [("空余时间", free_total), ("实习强度", intern_h), ("学习强度", study_h),
              ("开销序", spend_seq), ("交通能力", trans_cap)]:
    LOG(f"| {nm} | — | {np.mean(v):.2f} | {np.std(v):.2f} |")
LOG("")

# ================================================================ 构造地点侧
dead = ["景区消费中位_元", "吸引力评分", "去过人数"]
usable = [c for c in pt.select_dtypes(include=[np.number]).columns if c not in dead]


def venue_matrix(t):
    """返回该档的 (KO, n_attr) 标准化属性矩阵与地点名列表。"""
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    V = sub[usable].astype(float).values
    # 缺失用列中位数
    med = np.nanmedian(V, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    idx = np.where(~np.isfinite(V))
    V[idx] = np.take(med, idx[1])
    # 标准化（该档内）
    mu = V.mean(0)
    sd = V.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (V - mu) / sd
    return sub["地点"].tolist(), Z, sub, usable


# 属性索引
def col_idx(name):
    return usable.index(name)


# ================================================================ 机制定义
def build_mechanisms(t):
    """返回 [(机制名, M矩阵(n_i, KO))] 的构造函数列表。"""
    names, Z, sub, cols = venue_matrix(t)
    KI = {n: i for i, n in enumerate(names)}

    # 地点侧量（标准化后）
    d_cost = Z[:, col_idx("餐饮消费中位_元")]
    d_cost2 = Z[:, col_idx("休闲消费P75_元")]
    # 单程时长：步行/骑行/公交取平均
    d_dur = (Z[:, col_idx("步行时长_分")] + Z[:, col_idx("骑行时长_分")]
             + Z[:, col_idx("公交时长_分")]) / 3.0
    d_dist = (Z[:, col_idx("步行距离_米")] + Z[:, col_idx("骑行距离_米")]
              + Z[:, col_idx("公交距离_米")]) / 3.0
    d_intern = Z[:, col_idx("实习工作容量_500m")]
    d_study = Z[:, col_idx("学习科研容量_500m")]
    d_leisure = Z[:, col_idx("休闲娱乐容量_500m")]
    d_social = Z[:, col_idx("社工社团容量_500m")]

    mech = {}
    # 消费：开销序（中心化）× 地点消费
    s = (spend_seq - spend_seq.mean()) / (spend_seq.std() + 1e-9)
    mech["消费"] = np.outer(s, d_cost)
    mech["消费P75"] = np.outer(s, d_cost2)
    # 时间：空余时间 × （负）时长
    ft = (free_total - free_total.mean()) / (free_total.std() + 1e-9)
    mech["时间"] = np.outer(ft, -d_dur) / 3.0
    # 专业：实习强度 × 实习容量
    ih = (intern_h - intern_h.mean()) / (intern_h.std() + 1e-9)
    sh = (study_h - study_h.mean()) / (study_h.std() + 1e-9)
    mech["实习"] = np.outer(ih, d_intern) / 1.0
    mech["学习"] = np.outer(sh, d_study) / 1.0
    # 交通：交通能力 × 距离（正=有车可达更远）
    tc = (trans_cap - trans_cap.mean()) / (trans_cap.std() + 1e-9)
    mech["交通"] = np.outer(tc, d_dist)
    return mech, names


# ================================================================ Newton 求解
def fit_clogit(ASC_list, y_idx, KO, ridge=1e-4, maxiter=200):
    """条件 logit 的 Newton 法。

    ASC_list: 形状 (n, KO) 的矩阵列表。
      第 0 块 **必须是单位矩阵 I_KO**（广播到 n），表示 KO 个自由 ASC 参数。
      后续每块是一个机制，各对应 1 个系数。
    设计矩阵 X 形状 (n, KO, p)，p = len(ASC_list)，U = einsum('nkp,p->nk', X, beta)。
    """
    n = len(y_idx)
    # 第 0 块若是单位矩阵则广播为 (n, KO, KO)
    blocks = []
    first = ASC_list[0]
    if first.shape == (KO, KO):
        blocks.append(np.broadcast_to(first, (n, KO, KO)))
    else:
        raise ValueError("第 0 块必须是 (KO, KO) 的 ASC 单位矩阵")
    for b in ASC_list[1:]:
        blocks.append(b[:, :, None])
    X = np.concatenate(blocks, axis=-1)  # (n, KO, p)
    p = X.shape[2]
    beta = np.zeros(p)
    ll = -np.inf
    for it in range(maxiter):
        U = np.einsum("nkp,p->nk", X, beta)
        mx = U.max(1, keepdims=True)
        E = np.exp(U - mx)
        S = E.sum(1, keepdims=True)
        P = E / S
        ll = float(np.sum(U[np.arange(n), y_idx] - mx[:, 0] - np.log(S[:, 0])))
        G = P.copy()
        G[np.arange(n), y_idx] -= 1.0
        g = np.einsum("nkp,nk->p", X, G)
        H = np.zeros((p, p))
        for k in range(KO):
            for l in range(KO):
                w = P[:, k] * ((1.0 if k == l else 0.0) - P[:, l])
                H += (X[:, k, :] * w[:, None]).T @ X[:, l, :]
        H += ridge * np.eye(p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        t = 1.0
        ok = False
        nb = beta
        lln = ll
        for _ in range(40):
            nb = beta - t * step
            Un = np.einsum("nkp,p->nk", X, nb)
            mxn = Un.max(1, keepdims=True)
            En = np.exp(Un - mxn)
            Sn = En.sum(1, keepdims=True)
            lln = float(np.sum(Un[np.arange(n), y_idx] - mxn[:, 0] - np.log(Sn[:, 0])))
            if np.isfinite(lln) and lln >= ll - 1e-12:
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        beta = nb
        if abs(lln - ll) < 1e-10:
            break
    return beta, ll


def predict_clogit(beta, ASC_list, KO, n):
    blocks = [np.broadcast_to(ASC_list[0], (n, KO, KO))]
    for b in ASC_list[1:]:
        blocks.append(b[:, :, None])
    X = np.concatenate(blocks, axis=-1)
    U = np.einsum("nkp,p->nk", X, beta)
    return U.argmax(1), U


# ================================================================ 评估
def onehot(y_idx, K):
    Y = np.zeros((len(y_idx), K))
    Y[np.arange(len(y_idx)), y_idx] = 1
    return Y


LOG("## 7 折折外结果\n")
LOG("| 目标 | M0 多数类 | M1 随机森林 | " +
    " | ".join(f"S{i}" for i in range(6)) + " |")
LOG("|---|" + "---|" * 8)

MECHSETS = {
    "S0": [],
    "S1": ["消费"],
    "S2": ["消费", "时间"],
    "S3": ["消费", "时间", "实习", "学习"],
    "S4": ["消费", "时间", "实习", "学习", "交通"],
    "S5": ["消费", "消费P75", "时间", "实习", "学习", "交通"],
}

rows = []
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    classes = sorted(pd.Series(labs).unique())
    cls_i = {c: i for i, c in enumerate(classes)}
    yi = np.array([cls_i[v] for v in labs])
    K = len(classes)
    mech_all, vnames = build_mechanisms(t)

    # 「其他」是合法候选，属性取该档内已具名地点的均值
    if "其他" in classes and "其他" not in vnames:
        vnames = vnames + ["其他"]
        for mk in mech_all:
            mech_all[mk] = np.hstack([mech_all[mk], mech_all[mk].mean(1, keepdims=True)])
    KO = len(vnames)

    # 每个样本的标签必须是候选之一
    keep_i = np.array([labs[i] in vnames for i in range(len(labs))])
    pos_in_v = np.array([vnames.index(labs[i]) if labs[i] in vnames else -1
                         for i in range(len(labs))])
    assert keep_i.all(), f"{t}: 有标签不在候选集中"

    vc = pd.Series(labs).value_counts()
    base = float(vc.iloc[0] / len(labs))

    # M1 随机森林
    A0 = M.blocks()[0]["A0"]
    rf_acc = []
    for te, tr in d.folds:
        m = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                 max_features="sqrt", random_state=0, n_jobs=1))
        m.fit(A0[tr], labs[tr])
        rf_acc.append(float((m.predict(A0[te]) == labs[te]).mean()))
    rf = float(np.mean(rf_acc))

    cells = []
    IKO = np.eye(KO)
    for sname, mlist in MECHSETS.items():
        accs = []
        for te, tr in d.folds:
            ytr = pos_in_v[tr]
            if len(tr) < 50:
                accs.append(np.nan)
                continue
            blocks = [IKO]
            for mk in mlist:
                blocks.append(mech_all[mk][tr, :])
            beta, ll = fit_clogit(blocks, ytr, KO)
            blk_te = [IKO] + [mech_all[mk][te, :] for mk in mlist]
            pred, _ = predict_clogit(beta, blk_te, KO, len(te))
            accs.append(float((pred == pos_in_v[te]).mean()))
        cells.append(float(np.nanmean(accs)))
    rows.append(dict(target=t, base=base, rf=rf,
                     **{k: v for k, v in zip(MECHSETS, cells)}))
    LOG(f"| {t} | {base:.4f} | {rf:.4f} | " + " | ".join(f"{x:.4f}" for x in cells) + " |")

LOG("")
df = pd.DataFrame(rows)
df.to_csv(E.ppath("54_structured.csv"), index=False, encoding="utf-8-sig")

LOG("## 相对基线的增益\n")
LOG("| 目标 | 随机森林 | S0 ASC | S5 四条全上 | 最佳 |")
LOG("|---|---|---|---|---|")
for r in rows:
    sc = {k: r[k] for k in MECHSETS}
    bestk = max(sc, key=sc.get)
    LOG(f"| {r['target']} | {r['rf']-r['base']:+.4f} | {sc['S0']-r['base']:+.4f} | "
        f"{sc['S5']-r['base']:+.4f} | **{bestk}** {sc[bestk]-r['base']:+.4f} |")
LOG("")

LOG("## 判读\n")
LOG("- **「其他」是合法候选**，不是「猜不中」。它在 q40 占 15.3%，占比接近西单（24.6%）的三分之二，")
LOG("  完全可以被预测，也必须被预测。此前把它当「结构性失分」是错的。")
LOG("  本版把它作为候选类加入，属性取该档内已具名地点的均值（先验），ASC 让它自由估计热度。")
LOG("- **S0（纯 ASC）** 应接近多数类。若显著高于，说明档内热度分布本身就是好预测。")
LOG("- **S1–S5 逐步加入机制**，看哪条机制真的带来增益。")
LOG("- 若没有任何机制超过 S0，说明四条结构化链条在本数据上无预测力。")
LOG("")

LOG.save(E.ppath("54_structured.md"))
print(df.round(4).to_string())
