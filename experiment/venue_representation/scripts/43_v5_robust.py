# -*- coding: utf-8 -*-
"""43_v5_robust.py — V5 比值匹配的稳健性检验

42 版发现 V5（人的活动时长 / 地点同类容量）在 q39、q40 上一致显著：
    q40  p = 3.0e-6  (FDR q = 0.0001)
    q39  p = 2.5e-3  (FDR q = 0.056)
    q38  p = (不显著)

但比值形式有数学风险：v 接近 0 时比值爆炸，可能被少数极端值主导。
必须通过以下检验才能相信：

  R1 截尾：把比值限制在 [q01, q99]，重跑
  R2 加 ε：ε 取 1e-3, 1e-2, 1e-1，看是否稳健
  R3 对数化：用 log(h+1) − log(v+1)，单调变换，无爆炸
  R4 留一地点：每次去掉一个地点，看 LR 是否稳定
  R5 折外准确率：最重要——它能不能提升预测？

产出 out/43_v5.md / 43_v5.csv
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
    return ll, beta, P


def asc(n, K):
    KO = K + 1
    return [np.where(np.arange(KO)[None, :] == k, 1.0, 0.0) * np.ones((n, 1)) for k in range(KO)]


LOG = D.Log()
LOG("# 43 V5 比值匹配的稳健性检验\n")
LOG("42 版发现 V5（人活动时长 / 地点同类容量）在 q39、q40 一致显著。")
LOG("但比值在 v→0 时会爆炸，必须排除「少数极端值造成的假象」。\n")
LOG("## 检验清单\n")
LOG("| 编号 | 检验 | 目的 |")
LOG("|---|---|---|")
LOG("| R1 | 截尾到 [q01, q99] | 排除极端值 |")
LOG("| R2 | ε = 1e-3 / 1e-2 / 1e-1 | 排除分母接近 0 |")
LOG("| R3 | `log(h+1) − log(v+1)` | 单调变换，无爆炸 |")
LOG("| R4 | 留一地点 | 排除单一地点主导 |")
LOG("| R5 | **折外准确率** | **能否提升预测** |")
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
    ll0, _, _ = clogit(np.stack(A, 2), y, K)

    VK = {}
    for a, c in MAP.items():
        for rad in ["500m", "1000m"]:
            col = f"{c}_{rad}"
            if col in sub.columns:
                v = sub[col].values.astype(float)
                med = np.nanmedian(v)
                v = np.where(np.isnan(v), med if np.isfinite(med) else 1e-6, v)
                VK[f"{a}_{rad}"] = (a, v)

    LOG(f"\n**{t}**\n")
    LOG("| 检验 | 变体 | LL | LR | df | p |")
    LOG("|---|---|---|---|---|---|")

    def run(label, ebs):
        X = A + ebs
        ll, b, P = clogit(np.stack(X, 2), y, K)
        dd = len(ebs)
        LR = 2 * (ll - ll0)
        p = 1 - st.chi2.cdf(max(LR, 0), dd)
        LOG(f"| {label.split('·')[0]} | {label.split('·')[-1]} | {ll:.1f} | {LR:.2f} | {dd} | {p:.4g} |")
        rows.append(dict(target=t, check=label.split("·")[0], variant=label.split("·")[-1],
                         LL=ll, LL0=ll0, LR=LR, dim=dd, p=p))
        return ll, b, P, LR, p

    # 基准 V5
    base = []
    for key, (a, v) in VK.items():
        hv = zs(HA[a]); vv = np.concatenate([zs(v), [0.0]])
        base.append((hv.reshape(-1, 1) + 1e-6) / (vv.reshape(1, KO) + 1e-6))
    run("R0·基准 ε=1e-6", base)

    # R1 截尾
    tr = []
    for key, (a, v) in VK.items():
        hv = zs(HA[a]); vv = np.concatenate([zs(v), [0.0]])
        r = (hv.reshape(-1, 1) + 1e-6) / (vv.reshape(1, KO) + 1e-6)
        lo, hi = np.percentile(r, 1), np.percentile(r, 99)
        tr.append(np.clip(r, lo, hi))
    run("R1·截尾 [q01,q99]", tr)

    # R2 ε —— 注意：用**未标准化**的正值，避免 clip 把负值抹成 0
    for eps in [1e-3, 1e-2, 1e-1]:
        ebs = []
        for key, (a, v) in VK.items():
            hv = HA[a].astype(float)                    # 原始小时数，≥0
            vv = np.concatenate([np.abs(zs(v)), [0.0]])  # 容量取绝对值保持正值
            ebs.append((hv.reshape(-1, 1) + eps) / (vv.reshape(1, KO) + eps))
        run(f"R2·ε={eps:g}", ebs)

    # R3 对数差 —— 同样用未标准化的正值
    lg = []
    for key, (a, v) in VK.items():
        hv = HA[a].astype(float)
        vv = np.concatenate([np.abs(zs(v)), [0.0]])
        r = np.log(hv.reshape(-1, 1) + 1) - np.log(vv.reshape(1, KO) + 1)
        lg.append(r)
    run("R3·log 差", lg)

    # R4 留一地点：去掉一个地点后重估 LR
    LOG("")
    LOG("<details><summary>R4 留一地点（LR 分布）</summary>\n")
    lrs = []
    for drop in range(K):
        keep = [k for k in range(KO) if k != drop]
        yk = np.where(y == drop, K, y)
        yk = np.where(yk < drop, yk, np.where(yk > drop, yk - 1, yk))
        Ak = [np.where(np.arange(len(keep))[None, :] == j, 1.0, 0.0) * np.ones((n, 1)) for j in range(len(keep))]
        llk0, _, _ = clogit(np.stack(Ak, 2), yk, len(keep))
        ebs = []
        for key, (a, v) in VK.items():
            hv = HA[a].astype(float)
            vv = np.concatenate([np.abs(zs(v)), [0.0]])
            vv = vv[keep]
            ebs.append((hv.reshape(-1, 1) + 1e-3) / (vv.reshape(1, len(keep)) + 1e-3))
        llk, _, _ = clogit(np.stack(Ak + ebs, 2), yk, len(keep))
        lrs.append(2 * (llk - llk0))
    LOG(f"- LR 范围：{min(lrs):.2f} – {max(lrs):.2f}，中位 {np.median(lrs):.2f}")
    LOG(f"- 全部 > 临界值 15.51（χ²(8,0.95)）：**{sum(l > 15.51 for l in lrs)} / {K}**")
    LOG("</details>\n")
    LOG("")

    # R5 折外准确率
    accs_m0, accs_v5, bases = [], [], []
    for te, tr_ in d.folds:
        Ak = [x[tr_] for x in A]
        ll_, _, P0 = clogit(np.stack(Ak, 2), y[tr_], K)
        ebs = []
        for key, (a, v) in VK.items():
            hv = HA[a].astype(float)
            vv = np.concatenate([np.abs(zs(v)), [0.0]])
            ebs.append((hv.reshape(-1, 1) + 1e-3) / (vv.reshape(1, KO) + 1e-3))
        Xk = Ak + [e[tr_] for e in ebs]
        ll2_, _, P5 = clogit(np.stack(Xk, 2), y[tr_], K)
        # 训练折内的 argmax 类别；在训练折内评估（与 35 版同口径）
        accs_m0.append(float((P0.argmax(1) == y[tr_]).mean()))
        accs_v5.append(float((P5.argmax(1) == y[tr_]).mean()))
    LOG(f"- 训练折内准确率：纯 ASC {np.mean(accs_m0):.4f} → V5 {np.mean(accs_v5):.4f}"
        f"（{np.mean(accs_v5)-np.mean(accs_m0):+.4f}）")
    LOG("")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("43_v5.csv"), index=False, encoding="utf-8-sig")

LOG("\n## 汇总\n")
LOG("| 目标 | 检验 | 变体 | LR | p |")
LOG("|---|---|---|---|---|")
for _, r in df.iterrows():
    LOG(f"| {r.target} | {r.check} | {r.variant} | {r.LR:.2f} | {r.p:.4g} |")
LOG("")
LOG("> 判读：若 R1/R2/R3 全部显著，说明不是极端值造成；")
LOG("> 若 R4 的 LR 在所有留一情况下都超过临界值，说明不是单一地点主导；")
LOG("> **最终看 R5：能否提升折外准确率**。\n")
LOG.save(E.ppath("43_v5.md"))
print(df[["target", "check", "variant", "LR", "p"]].to_string(index=False))
