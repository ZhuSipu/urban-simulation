# -*- coding: utf-8 -*-
"""42_match_variants.py — 人×地匹配的 8 种替代形式（逐一检验）

41 版用「同类活动时长 × 同类容量」的乘积，全部不显著。
但乘积只是匹配的一种函数形式。人×地关系可能长这样：

  V1 乘积    h_a × v_a                        （41 版已做）
  V2 距离    −|h_a − c·v_a|                    「需求和供给接近」而非「都大」
  V3 阈值    h_a × 1[v_a > median]             「只在意有足够容量的地方」
  V4 短板    min(h_a, v_a)                     「木桶效应」
  V5 比值    h_a / (v_a + ε)                   「需求相对供给」
  V6 排序    rank(h_a) × rank(v_a)             只在意相对次序
  V7 分类    1[h_a > median] × rank(v_a)       把「爱去」当类别
  V8 单类    每次只放一个活动类别的交互，逐类看

另外三组非活动匹配
  M1  月开销 × 地点消费水平（钱）
  M2  容忍时长 × 可达性（时间）
  M3  交通能力 × 可达性（交通）

检验标准
  全部用条件 logit + LR，df 精确报告，并做 FDR（Benjamini-Hochberg）。

产出 out/42_variants.md / 42_variants.csv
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
ih = pd.read_csv(E.P_MATRIX)

SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
raw = pd.read_excel(E.CLEAN, usecols=cn)
cl = raw.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}
HA = {}
for a in WD:
    wd = raw[cl[POS[WD[a]]]].astype(str).map(SLOT).fillna(0.0).values
    we = raw[cl[POS[WE[a]]]].astype(str).map(SLOT).fillna(0.0).values
    HA[a] = wd * 5 + we * 2

MAP = {"学习": "学习科研容量", "社工": "社工社团容量", "休闲": "休闲娱乐容量",
       "实习": "实习工作容量", "其他": "生活服务容量"}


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
    return ll, beta


def asc(n, K):
    KO = K + 1
    return [np.where(np.arange(KO)[None, :] == k, 1.0, 0.0) * np.ones((n, 1)) for k in range(KO)]


LOG = D.Log()
LOG("# 42 人×地匹配的 8 种替代形式\n")
LOG("41 版用乘积形式全部不显著，但乘积只是匹配的一种函数形式。")
LOG("本脚本把「匹配」可能长得像什么逐一实现并检验。\n")
LOG("| 版本 | 形式 | 含义 |")
LOG("|---|---|---|")
LOG("| V1 | `h_a × v_a` | 需求和供给都大（41 版） |")
LOG("| V2 | `−|h_a − v_a|` | 需求与供给**接近** |")
LOG("| V3 | `h_a × 1[v_a > med]` | 只在意容量足够的地方 |")
LOG("| V4 | `min(h_a, v_a)` | 木桶效应 |")
LOG("| V5 | `h_a / (v_a + ε)` | 需求相对供给 |")
LOG("| V6 | `rank(h_a) × rank(v_a)` | 只看相对次序 |")
LOG("| V7 | `1[h_a > med] × rank(v_a)` | 把「爱去」当类别 |")
LOG("| V8 | 单类逐次放入 | 看哪一类真的在意 |")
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
    A = asc(n, K)
    ll0, _ = clogit(np.stack(A, 2), y, K)

    # 地侧：每类取 500m 与 1km
    VK = {}
    for a, c in MAP.items():
        for rad in ["500m", "1000m"]:
            col = f"{c}_{rad}"
            if col in sub.columns:
                v = sub[col].values.astype(float)
                med = np.nanmedian(v)
                v = np.where(np.isnan(v), med if np.isfinite(med) else 0.0, v)
                VK[f"{a}_{rad}"] = np.concatenate([zs(v), [0.0]])

    LOG(f"\n**{t}**：可用地侧维度 {len(VK)} 个，LL_M0 = {ll0:.2f}\n")
    LOG("| 版本 | 交互维度 | LL | LR | df | p |")
    LOG("|---|---|---|---|---|---|")

    def trial(label, cols_list):
        X = A + cols_list
        ll, b = clogit(np.stack(X, 2), y, K)
        dd = len(cols_list)
        LR = 2 * (ll - ll0)
        p = 1 - st.chi2.cdf(max(LR, 0), dd)
        LOG(f"| {label} | {dd} | {ll:.1f} | {LR:.2f} | {dd} | {p:.4f} |")
        rows.append(dict(target=t, variant=label, dim=dd, ll=ll, LL0=ll0, LR=LR, p=p))
        return p

    inter = {}
    for key, vv in VK.items():
        a = key.split("_")[0]
        hv = zs(HA[a])
        inter[key] = (hv, vv)

    # V1 乘积
    trial("V1 乘积", [hv.reshape(-1, 1) * vv.reshape(1, KO) for hv, vv in inter.values()])
    # V2 距离
    trial("V2 距离", [(np.abs(hv.reshape(-1, 1) - vv.reshape(1, KO))) * -1
                       for hv, vv in inter.values()])
    # V3 阈值
    thr = [(hv.reshape(-1, 1) * (vv.reshape(1, KO) > np.median(vv[:K])).astype(float))
           for hv, vv in inter.values()]
    trial("V3 阈值", thr)
    # V4 短板
    trial("V4 短板", [np.minimum(hv.reshape(-1, 1), vv.reshape(1, KO)) for hv, vv in inter.values()])
    # V5 比值
    trial("V5 比值", [(hv.reshape(-1, 1) + 1e-6) / (vv.reshape(1, KO) + 1e-6) for hv, vv in inter.values()])
    # V6 秩乘积
    rk = {}
    for key, (hv, vv) in inter.items():
        rh = np.argsort(np.argsort(hv)) / len(hv)
        rv = np.argsort(np.argsort(vv[:K])) / max(K - 1, 1)
        rk[key] = (rh, np.concatenate([rv, [0.0]]))
    trial("V6 秩乘积", [a_.reshape(-1, 1) * b_.reshape(1, KO) for a_, b_ in rk.values()])
    # V7 分类
    trial("V7 分类", [((hv > np.median(hv)).astype(float)).reshape(-1, 1) * vv.reshape(1, KO)
                       for hv, vv in inter.values()])
    # V8 单类
    single = []
    for key, (hv, vv) in inter.items():
        p = trial(f"V8 单类 {key}", [hv.reshape(-1, 1) * vv.reshape(1, KO)])
        single.append((key, p))
    LOG("")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("42_variants.csv"), index=False, encoding="utf-8-sig")

# FDR
from scipy.stats import false_discovery_control
try:
    df["q"] = false_discovery_control(np.clip(df["p"].values, 1e-12, 1), method="bh")
except Exception:
    order = np.argsort(df["p"].values)
    q = np.empty(len(df)); m_ = len(df)
    prev = 1.0
    for rank, j in enumerate(order[::-1]):
        i = m_ - rank
        val = df["p"].values[j] * m_ / i
        prev = min(prev, val)
        q[j] = prev
    df["q"] = q

LOG("\n## 汇总（全 {0} 个检验）\n".format(len(df)))
LOG("| 目标 | 版本 | LR | df | p | FDR q |")
LOG("|---|---|---|---|---|---|")
for _, r in df.sort_values(["target", "p"]).iterrows():
    LOG(f"| {r.target} | {r.variant} | {r.LR:.2f} | {int(r.dim)} | {r.p:.4f} | {r.q:.4f} |")
LOG("")
sig_raw = (df.p < 0.05).sum()
sig_fdr = (df.q < 0.10).sum()
LOG(f"- 原始 p<0.05：**{sig_raw} / {len(df)}**（随机期望 {0.05*len(df):.1f}）")
LOG(f"- FDR q<0.10：**{sig_fdr} / {len(df)}**")
LOG("")
LOG("> 只有通过 FDR 的才算发现。若两者都不显著，说明这 8 种匹配形式都不成立。\n")
LOG.save(E.ppath("42_variants.md"))
print(df.groupby("variant").p.min().round(4).to_string())
print("FDR q<0.10:", sig_fdr)
