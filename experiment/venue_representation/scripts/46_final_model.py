# -*- coding: utf-8 -*-
"""46_final_model.py — 最终模型：逐类匹配的折外表现

45 版确认：人的同类活动时长 ÷ 地点同类容量，在 q39/q40 上
  - 3 种容量构造 × 2 个半径 全部显著（q40 p≈1e-6，q39 p≈6e-4）
  - 结果不依赖容量列的构造方式

现在回答唯一重要的问题：**它能不能提升折外预测？**

对比
  M0  纯 ASC（猜热度）
  M1  逐类匹配（5 维交互）
  M2  A0|rf（五因素随机森林，当前提交用的）
  M3  M1 + A0|rf 的融合

评估
  - 折外准确率（真正的折外：训练折拟合，测试折预测）
  - 逐折明细与符号检验
  - macro-F1（平台指标）

产出 out/46_final.md / 46_final.csv
"""
import importlib
import json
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
RAW = json.load(open(os.path.join(E.ROOT, "数据表征", "过程文件", "中间产物",
                                  "周边业态_统一标准.json"), encoding="utf-8"))
ACTS = ["study", "social", "leisure", "intern", "family"]
FMAP = {"study": "学习", "social": "社工", "leisure": "休闲", "intern": "实习", "family": "其他"}

SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}
HA = {}
for a in WD:
    wd = rh[cl[POS[WD[a]]]].astype(str).map(SLOT).fillna(0.0).values
    we = rh[cl[POS[WE[a]]]].astype(str).map(SLOT).fillna(0.0).values
    HA[a] = wd * 5 + we * 2


def zs(v):
    v = np.asarray(v, float); m = ~np.isnan(v); o = np.zeros(len(v))
    if m.sum() > 1:
        s = v[m].std(); o[m] = (v[m] - v[m].mean()) / (s if s > 1e-9 else 1)
    return o


def clogit(X, y, K, ridge=1e-4, iters=300, tol=1e-10):
    n, KO, p = X.shape
    beta = np.zeros(p)
    Y = np.zeros((n, KO)); Y[np.arange(n), y] = 1.0

    def ev(b):
        V = np.einsum("nkp,p->nk", X, b); V -= V.max(1, keepdims=True)
        P = np.exp(V); P /= P.sum(1, keepdims=True)
        return float((Y * np.log(np.clip(P, 1e-300, 1))).sum()), P

    ll, P = ev(beta)
    for _ in range(iters):
        G = np.einsum("nk,nkp->p", (P - Y), X) / n
        Xp = X * P[:, :, None]
        Hm = (np.einsum("nkp,nkq->pq", Xp, X) / n
              - np.einsum("np,nq->pq", Xp.sum(1), Xp.sum(1)) / n) + ridge * np.eye(p)
        try:
            stp = np.linalg.solve(Hm, G)
        except np.linalg.LinAlgError:
            stp = np.linalg.lstsq(Hm, G, rcond=None)[0]
        if np.linalg.norm(stp) < 1e-11:
            break
        t, ok = 1.0, False
        for _ in range(50):
            l2, P2 = ev(beta - t * stp)
            if l2 > ll + 1e-13:
                beta = beta - t * stp; ll, P = l2, P2; ok = True; break
            t *= 0.5
        if not ok:
            break
    return ll, beta, P


def asc(n, K):
    KO = K + 1
    return [np.where(np.arange(KO)[None, :] == k, 1.0, 0.0) * np.ones((n, 1)) for k in range(KO)]


def build_inter(names, rad):
    """返回 KO 长度的地侧向量列表（按 5 类活动）。"""
    out = []
    for a in ACTS:
        v = np.array([(RAW.get(nm, {}).get(f"act_{a}_{rad}") or {}).get("count") or 0.0
                      for nm in names], float)
        out.append(np.concatenate([zs(v), [0.0]]))
    return out


from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

B, _ = M.blocks()
X0 = B["A0"]

LOG = D.Log()
LOG("# 46 最终模型：逐类匹配的折外表现\n")
LOG("45 版确认逐类匹配在 q39/q40 上稳健显著（3 种容量构造 × 2 半径全部通过）。")
LOG("本节回答唯一重要的问题：**能否提升折外预测？**\n")
LOG("## 模型\n")
LOG("| 模型 | 内容 |")
LOG("|---|---|")
LOG("| M0 | 纯 ASC（猜热度） |")
LOG("| M1 | 逐类匹配：`人的活动时长 ÷ 地点同类容量`，5 维 |")
LOG("| M2 | A0\\|rf（五因素随机森林，当前提交所用） |")
LOG("| M3 | M1 的概率 × M2 的概率（几何平均融合） |")
LOG("")

rows = []
for t in D.TARGETS:
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    K = len(sub); KO = K + 1
    names = sub["地点"].values
    labs = d.y[t].astype(str).values
    idx = {n: j for j, n in enumerate(names)}
    y = np.array([idx.get(v, K) for v in labs])
    n = len(y)
    classes = np.array([f"c{i}" for i in range(KO)])

    acc = {k: [] for k in ["M0", "M1", "M2", "M3"]}
    f1 = {k: [] for k in ["M0", "M1", "M2", "M3"]}
    for te, tr in d.folds:
        # ---- M0：纯 ASC（训练折拟合，测试折预测）
        A = asc(n, K)
        X0all = np.stack(A, 2)
        ll0, b0, _ = clogit(X0all[tr], y[tr], K)
        V0 = np.einsum("nkp,p->nk", X0all[te], b0)
        V0 -= V0.max(1, keepdims=True)
        p0 = np.exp(V0); p0 /= p0.sum(1, keepdims=True)
        # ---- M1：逐类匹配（训练折拟合，测试折预测）
        ebs = []
        for a in ACTS:
            v = np.array([(RAW.get(nm, {}).get(f"act_{a}_500") or {}).get("count") or 0.0
                          for nm in names], float)
            v = np.concatenate([zs(v), [0.0]])
            hv = HA[FMAP[a]].astype(float)
            ebs.append((hv.reshape(-1, 1) + 1e-3) / (v.reshape(1, KO) + 1e-3))
        X1_all = np.stack(A + ebs, 2)
        ll1, b1, _ = clogit(X1_all[tr], y[tr], K)
        # 测试折概率
        Vt = np.einsum("nkp,p->nk", X1_all[te], b1)
        Vt -= Vt.max(1, keepdims=True)
        p1 = np.exp(Vt); p1 /= p1.sum(1, keepdims=True)
        # ---- M2：A0|rf
        m2 = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                  max_features="sqrt", random_state=0, n_jobs=1))
        m2.fit(X0[tr], y[tr])
        P2 = m2.predict_proba(X0[te])
        cls2 = list(m2.classes_)
        # 对齐到 KO 维
        p2 = np.zeros((len(te), KO))
        for j, c in enumerate(cls2):
            jj = int(c)
            p2[:, jj] = P2[:, j]
        # ---- M3：融合（几何平均）
        p3 = np.sqrt(np.clip(p1, 1e-12, None) * np.clip(p2, 1e-12, None))
        p3 /= p3.sum(1, keepdims=True)

        for nm, P in [("M0", p0), ("M1", p1), ("M2", p2), ("M3", p3)]:
            pred = P.argmax(1)
            acc[nm].append(float((pred == y[te]).mean()))
            # macro-F1
            f1s = []
            for c in range(KO):
                tp = np.sum((pred == c) & (y[te] == c))
                fp = np.sum((pred == c) & (y[te] != c))
                fn = np.sum((pred != c) & (y[te] == c))
                if tp + fp + fn == 0 and tp == 0:
                    f1s.append(0.0); continue
                pr = tp / (tp + fp) if tp + fp else 0.0
                rc = tp / (tp + fn) if tp + fn else 0.0
                f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
            f1[nm].append(float(np.mean(f1s)))

    vc = pd.Series(y).value_counts()
    base = vc.iloc[0] / len(y)
    LOG(f"\n### {t}（多数类 {base:.4f}）\n")
    LOG("| 模型 | 折外准确率 | 相对多数类 | macro-F1 |")
    LOG("|---|---|---|---|")
    for nm in ["M0", "M1", "M2", "M3"]:
        LOG(f"| {nm} | {np.mean(acc[nm]):.4f} | {np.mean(acc[nm])-base:+.4f} | {np.mean(f1[nm]):.4f} |")
    LOG("")
    LOG(f"逐折：M1 {[round(x,4) for x in acc['M1']]}")
    LOG(f"      M2 {[round(x,4) for x in acc['M2']]}")
    LOG(f"      M3 {[round(x,4) for x in acc['M3']]}")
    LOG("")
    # 符号检验 M1 vs M2
    dlt = np.array(acc["M3"]) - np.array(acc["M2"])
    wins = int((dlt > 1e-9).sum()); losses = int((dlt < -1e-9).sum())
    p_sign = st.binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    LOG(f"- **M3 vs M2**：胜 {wins} 负 {losses}，符号检验 p={p_sign:.4f}，"
        f"均值差 {dlt.mean():+.4f}")
    LOG("")
    for nm in ["M0", "M1", "M2", "M3"]:
        rows.append(dict(target=t, model=nm, acc=float(np.mean(acc[nm])),
                         base=base, f1=float(np.mean(f1[nm])),
                         folds=str([round(x, 4) for x in acc[nm]])))

df = pd.DataFrame(rows)
df.to_csv(E.ppath("46_final.csv"), index=False, encoding="utf-8-sig")
LOG("\n## 汇总\n")
LOG("| 目标 | M0 | M1 匹配 | M2 随机森林 | M3 融合 | 多数类 |")
LOG("|---|---|---|---|---|---|")
for t in D.TARGETS:
    s = df[df.target == t].set_index("model")
    LOG(f"| {t} | {s.loc['M0','acc']:.4f} | {s.loc['M1','acc']:.4f} | "
        f"{s.loc['M2','acc']:.4f} | {s.loc['M3','acc']:.4f} | {s.loc['M0','base']:.4f} |")
LOG("")
LOG("| 目标 | M1 F1 | M2 F1 | M3 F1 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    s = df[df.target == t].set_index("model")
    LOG(f"| {t} | {s.loc['M1','f1']:.4f} | {s.loc['M2','f1']:.4f} | {s.loc['M3','f1']:.4f} |")
LOG("")
LOG.save(E.ppath("46_final.md"))
print(df.pivot(index="target", columns="model", values="acc").round(4).to_string())
print()
print(df.pivot(index="target", columns="model", values="f1").round(4).to_string())
