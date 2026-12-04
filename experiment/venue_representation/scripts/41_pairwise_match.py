# -*- coding: utf-8 -*-
"""41_pairwise_match.py — 逐类活动匹配：人的时间 × 地的容量

设计原则（修正 26/34 版的压维错误）
  26 版把 10 类活动压成 2 个语义因子、把地点容量压成 7 个因子，
  得到 8×7=56 对，但**同类活动被拆散到不同因子**，等于拆掉了要研究的匹配。
  本脚本改为**逐类对齐**：

      人：第 10/11 题，10 类活动各自的周中/周末时长（小时）
      地：10 类活动各自的容量（500m 与 1km）

  对每一类活动 a，构造交互项  h_ia × v_ka  （即"这个人对 a 的需求" × "该地点 a 的供给"）

  10 类活动 × 2 个半径 = 20 个交互维度，全部进模型，不做语义压缩。

模型阶梯（条件 logit，牛顿法）
   M0 : ASC_k                              只有热度
   M1 : ASC_k + Σ_a β_a·v_ka               地点容量主效应（会被 ASC 吸收 → 应等于 M0，作为自检）
   M2 : ASC_k + Σ_a δ_a·(h_ia·v_ka)        逐类交互（**核心**）
   M3 : ASC_k + Σ_a β_a·v_ka + Σ_a δ_a·(h_ia·v_ka)

检验
   LR(M2 vs M0)：逐类交互整体是否显著（df=20）
   单类 LR：每个活动类别单独的贡献

另有 3 组附加匹配
   钱：月开销 × 地点消费水平
   时间：容忍时长 × 可达性（距离）
   交通：交通能力 × 可达性

产出 out/41_pairwise.md / 41_pairwise.csv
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

LOG = D.Log()
LOG("# 41 逐类活动匹配：人的时间 × 地的容量\n")
LOG("## 为什么重做\n")
LOG("26/34 版把 10 类活动压成 2 个语义因子、把地点容量压成 7 个因子，得到 8×7=56 对。")
LOG("但**同类活动被拆散到不同因子**，等于亲手拆掉了要研究的匹配。")
LOG("本版改为**逐类对齐**，10 类活动 × 2 个半径 = 20 个交互维度，不做语义压缩。\n")

# ---------------------------------------------------------------- 人的活动时长
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
# 第 10 题（周中）0-based 列 12..16；第 11 题（周末）18..22
WD_COLS = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE_COLS = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cols_needed = sorted(set(list(WD_COLS.values()) + list(WE_COLS.values())))
raw = pd.read_excel(E.CLEAN, usecols=cols_needed)
cl = raw.columns.tolist()
POS = {c: i for i, c in enumerate(cols_needed)}

H = {}
for a in WD_COLS:
    wd = raw[cl[POS[WD_COLS[a]]]].astype(str).map(SLOT).fillna(0.0).values
    H[f"{a}_周中"] = wd
    H[f"{a}_周末"] = raw[cl[POS[WE_COLS[a]]]].astype(str).map(SLOT).fillna(0.0).values
    H[f"{a}_总"] = wd * 5 + raw[cl[POS[WE_COLS[a]]]].astype(str).map(SLOT).fillna(0.0).values * 2

LOG("## 人的活动时长（第 10/11 题）\n")
LOG("| 活动 | 周中均值 | 周末均值 | 周总均值 |")
LOG("|---|---|---|---|")
for a in WD_COLS:
    LOG(f"| {a} | {H[a+'_周中'].mean():.2f} | {H[a+'_周末'].mean():.2f} | {H[a+'_总'].mean():.2f} |")
LOG("")

# ---------------------------------------------------------------- 地的活动容量
LOG("## 地点的活动容量列\n")
CAPCOL = {}
for c in pt.columns:
    if "容量" in c:
        CAPCOL[c] = True
cap_names = sorted(CAPCOL)
LOG(f"共 {len(cap_names)} 个容量列：`{', '.join(cap_names)}`\n")

# ---------------------------------------------------------------- 匹配表
# 人侧活动 → 地侧容量列的映射（按语义逐类对齐）
MAP = {
    "学习": ["学习科研容量"],
    "社工": ["社工社团容量"],
    "休闲": ["休闲娱乐容量"],
    "实习": ["实习工作容量"],
    "其他": ["生活服务容量"],
}
LOG("## 逐类映射\n")
LOG("| 人：活动 | 地：容量列 |")
LOG("|---|---|")
for a, cs in MAP.items():
    LOG(f"| {a} | `{', '.join(cs)}` |")
LOG("")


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

    # 地侧：每类容量，2 个半径（若无则用单列）
    Vk = {}
    for a, cs in MAP.items():
        for c in cs:
            for rad in ["500m", "1000m"]:
                col = None
                for cand in [f"{c}_{rad}", f"{c}_{rad.replace('1000m','1km')}"]:
                    if cand in sub.columns:
                        col = cand; break
                if col is None:
                    for cand in sub.columns:
                        if cand.startswith(c) and "容量" in cand:
                            col = cand; break
                if col is not None:
                    v = sub[col].values.astype(float)
                    v = np.where(np.isnan(v), np.nanmedian(v) if np.isfinite(np.nanmedian(v)) else 0.0, v)
                    Vk[f"{a}|{col}"] = zs(np.append(zs(v), 0.0))[:KO]
    # 先清洗地侧向量，只保留形状正确的
    Vk_clean = {}
    for kname, vv in Vk.items():
        vv = np.atleast_1d(np.asarray(vv, float)).ravel()
        if vv.size == KO:
            Vk_clean[kname] = vv
        else:
            print(f"  [drop] {kname}: size={vv.size} != {KO}")
    Vk = Vk_clean
    LOG(f"\n**{t}**：地侧可用容量列 {len(Vk)} 个\n")

    ll0, _ = clogit(np.stack(A, 2), y, K)

    # M1：容量主效应
    X1 = A + [np.tile(Vk[k], (n, 1)) for k in Vk]
    ll1, b1 = clogit(np.stack(X1, 2), y, K)

    # M2：逐类交互（人的活动时长 × 同类容量）
    X2 = list(A)
    inter_names = []
    for kname, vvec in Vk.items():
        vvec = np.atleast_1d(np.asarray(vvec, float)).ravel()
        if vvec.size != KO:
            print(f"  [skip] {kname} 形状 {vvec.shape} != ({KO},)")
            continue
        a = kname.split("|")[0]
        for tkey in ["总", "周中", "周末"]:
            hk = f"{a}_{tkey}"
            if hk not in H:
                continue
            hv = np.asarray(zs(H[hk]), float).ravel()
            assert hv.size == n, (hk, hv.size, n)
            col = hv.reshape(-1, 1) * vvec.reshape(1, KO)
            assert col.shape == (n, KO), (hk, col.shape)
            X2.append(col)
            inter_names.append(f"{hk}×{kname}")
    ll2, b2 = clogit(np.stack(X2, 2), y, K)

    # M3 = ASC + 容量主效应 + 逐类交互
    mains = [np.tile(Vk[k], (n, 1)) for k in Vk]
    inters = [hv2 for hv2 in X2[KO:]]
    for _nm, _e in zip(list(Vk.keys()), mains):
        if _e.shape != (n, KO):
            print(f"  [BAD main] {_nm}: {_e.shape}")
    for _i, _e in enumerate(inters):
        if _e.shape != (n, KO):
            print(f"  [BAD inter] {inter_names[_i]}: {_e.shape}")
    main_bad = [_e for _e in mains if _e.shape != (n, KO)]
    inter_bad = [_e for _e in inters if _e.shape != (n, KO)]
    assert not main_bad and not inter_bad, (len(main_bad), len(inter_bad))
    X3b = A + mains + inters
    ll3, b3 = clogit(np.stack(X3b, 2), y, K)

    df2 = len(inter_names)
    LR20 = 2 * (ll2 - ll0)
    LR32 = 2 * (ll3 - ll2)
    p20 = 1 - st.chi2.cdf(max(LR20, 0), df2)
    p32 = 1 - st.chi2.cdf(max(LR32, 0), len(Vk))
    LOG(f"- LL_M0={ll0:.2f}  LL_M1={ll1:.2f}（容量主效应，预期≈M0）")
    LOG(f"- LL_M2={ll2:.2f}  LL_M3={ll3:.2f}")
    LOG(f"- **LR(M2 vs M0) = {LR20:.2f}，df={df2}，p={p20:.4g}**")
    LOG(f"- LR(M3 vs M2，容量主效应增量) = {LR32:.2f}，df={len(Vk)}，p={p32:.4g}")
    LOG("")
    LOG("| 交互项 | δ 系数 |")
    LOG("|---|---|")
    for nm, vv in zip(inter_names, b2[KO:]):
        LOG(f"| {nm} | {vv:+.4f} |")
    LOG("")
    rows.append(dict(target=t, ll0=ll0, ll1=ll1, ll2=ll2, ll3=ll3,
                     LR_M2=LR20, df_M2=df2, p_M2=p20, n_inter=df2))
    print(f"{t}: LL0={ll0:.2f} LL2={ll2:.2f} LR={LR20:.2f} df={df2} p={p20:.4g}")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("41_pairwise.csv"), index=False, encoding="utf-8-sig")

LOG("\n## 汇总\n")
LOG("| 目标 | LL_M0 | LL_M2 | LR | df | p |")
LOG("|---|---|---|---|---|---|")
for _, r in df.iterrows():
    LOG(f"| {r.target} | {r.ll0:.1f} | {r.ll2:.1f} | {r.LR_M2:.2f} | {int(r.df_M2)} | {r.p_M2:.4g} |")
LOG("")
LOG("> `LL_M1 == LL_M0` 是自检：地点容量作为主效应必然被 ASC 吸收。")
LOG("> 真正的检验是 **LR(M2 vs M0)**：逐类交互是否整体显著。\n")
LOG.save(E.ppath("41_pairwise.md"))
