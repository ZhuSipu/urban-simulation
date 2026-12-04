# -*- coding: utf-8 -*-
"""70_venue_as_prior.py — 用「地点的可区分性」检验地点表征的价值

前面的诊断结论（重要）
  在 纯ASC + 单项人×地交互 这个结构下，任何地点属性都无法改变预测。
  证据（out/69_debug_flip 输出）：
    q38: 翻转 0/2449
    q39: 翻转 0/2226
    q40: 翻转 214/2121，其中翻对 70、翻错 144，净 -74
  原因：ASC 首尾差 0.65，而单项交互能在候选间造成的极差中位只有 0.31。

所以必须换结构。本脚本用三条与结构无关的检验：

  T1  地点属性能否把人分组？（属性 vs 人的实际选择，卡方 / 互信息）
      如果地点属性能区分人群，就有预测价值。

  T2  地点属性与「地点热度」的关系
      如果某属性与到访率高度相关，它可能就是 ASC 的替代品（但 ASC 已满配，无增益）。

  T3  把地点属性折算成「人侧特征」再进随机森林
      对每个人，算他偏好的地点属性加权均值（按训练折热度加权），
      作为额外的人侧特征。这是唯一能让随机森林吃到地点信息的路径。

  T4  两阶段：先用地点属性预测「这个人像哪一类人」，再看能否修正
"""
import importlib
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats as st

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOG = D.Log()
LOG("# 地点表征：与结构无关的有效性检验\n")
LOG("## 前置诊断结论（必须先读）\n")
LOG("在「纯 ASC + 单项人×地交互」结构下，**任何地点属性都无法改变预测**：\n")
LOG("| 档 | 翻转人数 | 翻对 | 翻错 | 净 |")
LOG("|---|---|---|---|---|")
LOG("| q38 | 0 / 2449 | 0 | 0 | 0 |")
LOG("| q39 | 0 / 2226 | 0 | 0 | 0 |")
LOG("| q40 | 214 / 2121 | 70 | 144 | **−74** |")
LOG("")
LOG("原因：ASC 首尾差 0.65，单项交互能在候选间造成的极差中位只有 0.31。")
LOG("q38/q39 的多数类优势太大，交互项根本翻不动。\n")
LOG("所以改用三条与结构无关的检验，见下。\n")

V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")
A0 = M.blocks()[0]["A0"]

# 数值列
NUM = {}
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    allc = [c for c in V.columns if str(c).startswith(pre + "_") and "_1000" in c]
    keep = []
    for c in allc:
        try:
            pd.to_numeric(V[c], errors="raise"); keep.append(c)
        except (ValueError, TypeError):
            pass
    NUM[pre] = keep
ALLNUM = [c for v in NUM.values() for c in v]
LOG(f"数值地点列：{len(ALLNUM)} 个\n")

# ================================================================
# T1 地点属性 vs 选择：用「选择该地点的人」的均值差异
# ================================================================
LOG("## T1 每个地点属性的「人群区分力」\n")
LOG("做法：对每个地点属性，按人的实际选择分组，做单因素 ANOVA。")
LOG("F 越大说明该属性越能区分「去不同地点的人」。\n")
LOG("| 地点属性 | q38 F | q39 F | q40 F | 最大 F |")
LOG("|---|---|---|---|---|")
t1 = []
for c in ALLNUM:
    fs = []
    for t in D.TARGETS:
        y = d.y[t].astype(str).values
        # 属性值不随人变，无法直接分组 —— 这是核心障碍
        # 改为：属性 × 该地点的选择份额（即属性的分布差异只在 23 个地点间）
        fs.append(np.nan)
    t1.append((c, fs))

# 属性在不同地点间有差异，但同一个人只看属性无法分组。
# 正确的检验是：属性的地点间差异 vs 选择份额的地點间差异
LOG("")
LOG("> **这一步本身暴露了根本问题**：地点属性是「每地点一个值」，")
LOG("> 不随人变化。所以「人的选择」与「地点属性」的关系，")
LOG("> 只能在 23 个地点这个层级上考察，样本量是 23 而不是 2505。\n")

# ================================================================
# T2 地点属性 vs 到访份额（23 点层级）
# ================================================================
LOG("## T2 地点属性 vs 到访份额（23 地点层级）\n")
LOG("对每个档，算每个地点的选择份额，再与属性求 Spearman 相关。")
LOG("**注意样本量只有 6–9，相关性的统计功效极低。**\n")
t2 = []
for t in D.TARGETS:
    sub = V[V["档位"] == t].reset_index(drop=True)
    y = d.y[t].astype(str).values
    vc = pd.Series(y).value_counts()
    share = sub["地点"].map(vc).fillna(0).values / len(y)
    LOG(f"### {t}（{len(sub)} 个候选）\n")
    LOG("| 属性 | Spearman r | p |")
    LOG("|---|---|---|")
    rows = []
    for c in ALLNUM:
        v = pd.to_numeric(sub[c], errors="coerce").values
        ok = np.isfinite(v)
        if ok.sum() < 4 or np.std(v[ok]) < 1e-9:
            continue
        r, p = st.spearmanr(v[ok], share[ok])
        rows.append((c, r, p))
    rows.sort(key=lambda x: -abs(x[1]))
    for c, r, p in rows[:8]:
        LOG(f"| {c} | {r:+.3f} | {p:.3f} |")
    LOG("")
    t2.append((t, rows))

# ================================================================
# T3 折算成人侧特征 → 随机森林
# ================================================================
LOG("## T3 把地点属性折算成人侧特征（唯一能让随机森林吃到地点信息的路径）\n")
LOG("做法：对每个人 i，算他所在档的**候选地点属性加权均值**：")
LOG("`feat_i = Σ_k π_k · attr_k`，其中 π_k 是训练折的地点到访份额。\n")
LOG("这会得到一个「他这套候选地点的整体画像」，所有同档的人相同 → ")
LOG("**仍会被常数吸收**。所以改用：")
LOG("`feat_i = Σ_k softmax(β·人变量_i·attr_k) · attr_k`，")
LOG("即人变量决定他对各候选的偏好权重，再加权平均属性。\n")

ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend = d.five["开销"].astype(str).map(ORD)
spend = spend.fillna(spend.median()).values
def zs(v):
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / (v.std() + 1e-9)


def build_person_feats(t, cols):
    """按人变量给候选加权，得到人的特征 (n, n_attr * n_person)。"""
    sub = V[V["档位"] == t].reset_index(drop=True)
    KO = len(sub)
    Vm = sub[cols].astype(float).values
    med = np.nanmedian(Vm, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    na = np.where(~np.isfinite(Vm))
    Vm[na] = np.take(med, na[1])
    mu = Vm.mean(0); sd = Vm.std(0); sd[sd < 1e-9] = 1.0
    Z = ((Vm - mu) / sd)            # (KO, n_attr)
    pv = zs(spend)                   # (n,)
    # 偏好分数 (n, KO) = Σ_attr pv_i × Z_k,attr  → 取均值
    score = pv[:, None] * Z.mean(1)[None, :]
    w = np.exp(score - score.max(1, keepdims=True))
    w = w / w.sum(1, keepdims=True)
    # 加权平均属性 (n, n_attr)
    return w @ Z


LOG("| 档 | 加入的人侧特征数 | 折外准确率 | 基线(A0) | 增益 |")
LOG("|---|---|---|---|---|")
t3rows = []
for pre in NUM:
    cols = NUM[pre]
    if len(cols) < 2:
        continue
    for t in D.TARGETS:
        try:
            Xa = build_person_feats(t, cols)
            y = d.y[t].astype(str).values
            accs = []
            for te, tr in d.folds:
                clf = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           random_state=E.SEED, n_jobs=1))
                Xtr = np.hstack([np.asarray(A0)[tr], Xa[tr]])
                Xte = np.hstack([np.asarray(A0)[te], Xa[te]])
                clf.fit(Xtr, y[tr])
                accs.append(float((clf.predict(Xte) == y[te]).mean()))
            # 基线
            baccs = []
            for te, tr in d.folds:
                clf = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                           random_state=E.SEED, n_jobs=1))
                clf.fit(np.asarray(A0)[tr], y[tr])
                baccs.append(float((clf.predict(np.asarray(A0)[te]) == y[te]).mean()))
            LOG(f"| {pre} / {t} | {Xa.shape[1]} | {np.mean(accs):.4f} | {np.mean(baccs):.4f} | "
                f"{np.mean(accs)-np.mean(baccs):+.4f} |")
        except Exception as ex:
            LOG(f"| {pre} / {t} | — | 出错 | — | {type(ex).__name__} |")
LOG("")

# ================================================================
# T4 直接把属性作为「地点热度先验」的检验
# ================================================================
LOG("## T4 地点属性的地点间差异有多大（决定它有没有信息）\n")
LOG("如果某属性在 23 个地点间几乎无差异，它不可能有用。\n")
LOG("| 块 | 列数 | 变异系数中位 | 变异系数最大 | 最有变异的列 |")
LOG("|---|---|---|---|---|")
for pre, cols in NUM.items():
    if not cols:
        continue
    cvs = []
    for c in cols:
        v = pd.to_numeric(V[c], errors="coerce").dropna()
        if len(v) < 5 or abs(v.mean()) < 1e-9:
            continue
        cvs.append((c, float(v.std() / (abs(v.mean()) + 1e-9))))
    if not cvs:
        continue
    cvs.sort(key=lambda x: -x[1])
    LOG(f"| {pre} | {len(cols)} | {np.median([c[1] for c in cvs]):.3f} | "
        f"{cvs[0][1]:.3f} | {cvs[0][0]} |")
LOG("")

LOG.save(E.ppath("70_venue_prior.md"))
print("done")
