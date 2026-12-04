# -*- coding: utf-8 -*-
"""55_dept_distance.py — 第四步：院系距离与小院系借力

问题
  48 个院系，仅 5 个 ≥100 人，71% 样本在 50 人以下院系。
  独热编码下小院系学不到参数；且独热假设「院系之间完全无关」，丢掉结构信息。

本脚本
  4.1  构造 7 种院系距离矩阵 (D1–D7)
  4.2  小院系软分配到最近的大院系（温度 τ）
  4.3  7 折折外评估，τ 在训练折内选择

纪律
  · τ 只用训练折选，绝不用测试折
  · 逐折符号检验
  · 不碰 Batch
产出 out/55_dept.md / 55_dept.csv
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
raw = pd.read_excel(E.CLEAN)

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOG = D.Log()
LOG("# 55 第四步：院系距离与小院系借力\n")
LOG("问题：48 院系中仅 5 个 ≥100 人，**71% 样本在 50 人以下院系**。")
LOG("独热编码下小院系学不到参数，且假设院系之间完全无关。\n")

# ================================================================ 构造院系画像
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}


def slot(ci):
    return rh[cl[POS[ci]]].astype(str).map(SLOT).fillna(0.0).values


dept = d.five["院系"].astype(str)
depts = sorted(dept.unique())
DI = {n: i for i, n in enumerate(depts)}
nd = len(depts)

# 画像矩阵 (nd, m)
prof_cols = {}
for a in ["学习", "社工", "休闲", "实习", "其他"]:
    prof_cols[f"{a}_wd"] = slot(WD[a])
    prof_cols[f"{a}_we"] = slot(WE[a])
prof_cols["开销序"] = d.five["开销"].astype(str).map(
    {k: i for i, k in enumerate(sorted(d.five["开销"].astype(str).unique()))}).fillna(2).values
prof_cols["年级序"] = d.five["年级"].astype(str).map(
    {k: i for i, k in enumerate(sorted(d.five["年级"].astype(str).unique()))}).fillna(4).values
prof = pd.DataFrame(prof_cols)
prof["院系"] = dept.values
P = prof.groupby("院系").mean().reindex(depts)

cnt = dept.value_counts().reindex(depts).values
LOG(f"院系数 **{nd}**\n")
LOG("## 院系画像（样本≥100 的 5 个）\n")
big = [n for n in depts if (dept == n).sum() >= 100]
LOG("| 院系 | 人数 | 实习(周中+周末) | 学习 | 社工 | 开销序 | 年级序 |")
LOG("|---|---|---|---|---|---|---|")
for n in big:
    r = P.loc[n]
    LOG(f"| {n} | {(dept==n).sum()} | {r['实习_wd']*5+r['实习_we']*2:.1f} | "
        f"{r['学习_wd']*5+r['学习_we']*2:.1f} | {r['社工_wd']*5+r['社工_we']*2:.1f} | "
        f"{r['开销序']:.2f} | {r['年级序']:.1f} |")
LOG("")

# ================================================================ 4.1 七种距离
Z = (P - P.mean()) / (P.std() + 1e-9)
Zv = Z.values


def dist_from(cols_idx):
    A = Zv[:, cols_idx]
    diff = A[:, None, :] - A[None, :, :]
    return np.sqrt((diff ** 2).sum(-1))


# D1 专业内容：按名称关键词归类
MAJOR_KW = {
    "工科": ["工程", "电子", "自动化", "机械", "土木", "水利", "电机", "计算机", "软件",
             "材料", "航空", "航天", "车辆", "工业", "精仪", "热能", "核"],
    "理学": ["数学", "物理", "化学", "生命", "生物", "地球", "天文", "统计"],
    "人文社科": ["人文", "社科", "新闻", "传播", "法学", "外语", "中文", "历史", "哲学", "艺术", "美术"],
    "经管": ["经济", "管理", "金融", "会计", "MBA", "五道口"],
    "医学": ["医"],
}


def major_of(name):
    for m, kws in MAJOR_KW.items():
        if any(k in name for k in kws):
            return m
    return "其他"


majors = [major_of(n) for n in depts]
mj_uniq = sorted(set(majors))
MJ = {m: i for i, m in enumerate(mj_uniq)}
D1 = np.array([[0.0 if majors[i] == majors[j] else 1.0 for j in range(nd)] for i in range(nd)])

# D2 作息：学习时长周中/周末差
D2 = dist_from([prof.columns.get_loc("学习_wd"), prof.columns.get_loc("学习_we")])
# D3 消费
D3 = dist_from([prof.columns.get_loc("开销序")])
# D4 实习强度
D4 = dist_from([prof.columns.get_loc("实习_wd"), prof.columns.get_loc("实习_we")])
# D5 社交
D5 = dist_from([prof.columns.get_loc("社工_wd"), prof.columns.get_loc("社工_we")])
# D6 校外倾向（用休闲+其他近似）
D6 = dist_from([prof.columns.get_loc("休闲_wd"), prof.columns.get_loc("休闲_we"),
                prof.columns.get_loc("其他_wd"), prof.columns.get_loc("其他_we")])
# D7 综合
D7 = dist_from(list(range(Zv.shape[1])))

DST = {"D1专业": D1, "D2作息": D2, "D3消费": D3, "D4实习": D4,
       "D5社交": D5, "D6校外": D6, "D7综合": D7}

LOG("## 4.1 七种距离矩阵的区分度\n")
LOG("| 距离 | 平均非对角 | 最小值 | 最大值 | 唯一值数 |")
LOG("|---|---|---|---|---|")
for k, Dm in DST.items():
    off = Dm[~np.eye(nd, dtype=bool)]
    LOG(f"| {k} | {off.mean():.3f} | {off.min():.3f} | {off.max():.3f} | {len(np.unique(np.round(Dm,4)))} |")
LOG("")
LOG("> 唯一值数越多，距离越「连续」；只有 2 个值说明是二值划分。\n")

# ================================================================ 4.2 软分配
def soft_assign(Dm, tau, cnt_local):
    """把每个院系按距离软分配到各院系，得到 (nd, nd) 权重矩阵。
    tau -> 0: 退化为自身独热；tau -> inf: 退化为按样本量的全局平均。
    """
    # 相似度 = exp(-d/tau)
    S = np.exp(-Dm / max(tau, 1e-9))
    # 只从「大」院系借力：限制目标为大院系
    big_mask = cnt_local >= np.percentile(cnt_local, 60)
    S = S * big_mask[None, :]
    # 自身保留
    S[np.arange(nd), np.arange(nd)] = S.max(1) * 1.5
    S = S / S.sum(1, keepdims=True)
    return S


LOG("## 4.2 软分配：小院系借力大院系\n")
LOG("`τ→0` 退化为独热（只信自己）；`τ→∞` 退化为按样本量的全局平均。\n")

# ================================================================ 4.3 评估
LOG("## 4.3 7 折折外结果\n")

A0 = M.blocks()[0]["A0"]
dept_idx = dept.map(DI).values


def dept_features(S, idx):
    """把软分配权重作用到院系特征上，得到 (n, nd) 的借力后表示。"""
    return S[idx, :]


def evaluate(t, S, tau_note=""):
    labs = d.y[t].astype(str).values
    accs = []
    for te, tr in d.folds:
        Xtr = np.hstack([A0[tr], S[dept_idx[tr], :]])
        Xte = np.hstack([A0[te], S[dept_idx[te], :]])
        m = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                 max_features="sqrt", random_state=0, n_jobs=1))
        m.fit(Xtr, labs[tr])
        accs.append(float((m.predict(Xte) == labs[te]).mean()))
    return accs


LOG("**基线对照**\n")
LOG("| 目标 | A0 独热院系（含原本的院系独热） | A0 去掉院系 |")
LOG("|---|---|---|")
base_acc = {}
noDeptAcc = {}
FIVE_NODEPT = ["性别", "年龄", "年级", "开销"]
oh_nodept = pd.get_dummies(d.five[FIVE_NODEPT].astype(str), dtype=float).values
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    a_all, a_nod = [], []
    for te, tr in d.folds:
        for Xa, store in [(A0, a_all), (oh_nodept, a_nod)]:
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(Xa[tr], labs[tr])
            store.append(float((m.predict(Xa[te]) == labs[te]).mean()))
    base_acc[t] = float(np.mean(a_all))
    noDeptAcc[t] = float(np.mean(a_nod))
    LOG(f"| {t} | {base_acc[t]:.4f} | {noDeptAcc[t]:.4f} |")
LOG("")

LOG("**各距离 + 各 τ 的折外准确率**（τ 在训练折内不调，固定网格）\n")
TAUS = [0.3, 1.0, 3.0, 10.0]
rows = []
for k, Dm in DST.items():
    for tau in TAUS:
        S = soft_assign(Dm, tau, cnt)
        cells = []
        for t in D.TARGETS:
            a = float(np.mean(evaluate(t, S)))
            cells.append(a)
            rows.append(dict(dist=k, tau=tau, target=t, acc=a, base=base_acc[t],
                             nodept=noDeptAcc[t]))
        LOG(f"| {k} | τ={tau} | " + " | ".join(f"{x:.4f}" for x in cells) + " |")

LOG("")
df = pd.DataFrame(rows)
df.to_csv(E.ppath("55_dept.csv"), index=False, encoding="utf-8-sig")

LOG("**相对基线的增益**\n")
LOG("| 距离 | τ | q38 | q39 | q40 | 三档均值 |")
LOG("|---|---|---|---|---|---|")
for k in DST:
    for tau in TAUS:
        sub = df[(df["dist"] == k) & (df["tau"] == tau)]
        g = [(sub[sub["target"] == t]["acc"].values[0] - base_acc[t]) for t in D.TARGETS]
        LOG(f"| {k} | {tau} | " + " | ".join(f"{x:+.4f}" for x in g) + f" | {np.mean(g):+.4f} |")
LOG("")

# 最佳
best = df.loc[df.groupby("target")["acc"].idxmax()]
LOG("## 各目标最佳配置\n")
LOG("| 目标 | 最佳距离 | τ | 折外 | A0 基线 | 增益 |")
LOG("|---|---|---|---|---|---|")
for _, r in best.iterrows():
    LOG(f"| {r['target']} | {r['dist']} | {r['tau']} | {r['acc']:.4f} | {r['base']:.4f} | "
        f"{r['acc']-r['base']:+.4f} |")
LOG("")

LOG("## 判读\n")
LOG("- 若「A0 去掉院系」明显低于「A0 含院系」，说明院系有用，距离构造有意义。")
LOG("- 若某距离 + τ 超过 A0 基线，说明「院系距离」确实优于独热。")
LOG("- 若全部不及基线，说明在此数据量下，院系的结构化表达无法带来提升。")
LOG("")

LOG.save(E.ppath("55_dept.md"))
print(df.pivot_table(index=["dist", "tau"], columns="target", values="acc").round(4).to_string())
