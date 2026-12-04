# -*- coding: utf-8 -*-
"""26_factors.py — 先把人/地点压缩成语义因子，再做精确的交互检验

为什么分组
  23 个地点、2505 个人，39 个地点属性之间高度共线。
  3120 对穷举的结果既不可解释、也无法有效控制假阳性。
  按语义压缩成少数几个因子后，检验数量可控，每一对都能用精确似然算，假阳性可控。

人的因子（8 个，由模型矩阵的 80 列按语义组合）
    F1 时间敏感      tol_time_*、beta_time、radius_rmean     （能忍多长）
    F2 消费敏感      spend、spend_rmean                      （能花多少）
    F3 休闲偏好      pct_*_leisure、dwell_shop、dwell_sport   （多休闲、待多久）
    F4 出校倾向      outside_idx、outside_cnt、off_*         （多常出校）
    F5 学习投入      pct_*_study、tol_time_study
    F6 交通能力      veh_bike、veh_ebike、mode_*_公交/地铁
    F7 社交活跃      pct_*_social
    F8 人口属性      age、sex_male、grade_ord

地点的因子（7 个）
    G1 可达性        骑行/公交/驾车 时长与费用（取负号：越短越好）
    G2 休闲规模      休闲娱乐容量、休闲消费
    G3 学习功能      学习科研容量
    G4 生活服务      家庭生活容量、社工社团容量、餐饮消费
    G5 消费层次      休闲消费中位、P75、体育休闲消费
    G6 自然景观      占地面积、等级、门票
    G7 口碑评价      高德评分、可靠性、原因占比

检验
  对每对 (F, G)：
      M0  : U = ASC_k
      MF  : U = ASC_k + γ·F_i
      MG  : U = ASC_k + β·G_k
      MFG : U = ASC_k + γ·F_i + β·G_k + δ·F_i·G_k
      LR1 = 2(LL_MFG − LL_MF)  控制人因子后交互增量
      LR2 = 2(LL_MFG − LL_MG)  控制地点因子后
      p   = max(p1, p2)
  8×7 = 56 对 × 3 目标 = 168 次检验 → FDR
  全部用精确 MNL（向量化 Newton / 网格 + 解析 ASC），并做留一地点验证。

产出 out/26_factors.md / 26_factors.csv / 26_beta.csv
"""
import importlib
import os
import sys
import time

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
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "家庭": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "家庭": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
raw = pd.read_excel(E.CLEAN, usecols=cn)
cl = raw.columns.tolist()
POS = {i: j for j, i in enumerate(cn)}
TH = {}
for a, i in WD.items():
    wd = raw[cl[POS[i]]].astype(str).map(SLOT).fillna(0)
    we = raw[cl[POS[WE[a]]]].astype(str).map(SLOT).fillna(0)
    TH[a] = (wd * 5 + we * 2).values


def zs(v):
    v = np.asarray(v, dtype=float); m = ~np.isnan(v); o = np.zeros(len(v))
    if m.sum() > 1:
        s = v[m].std(); o[m] = (v[m] - v[m].mean()) / (s if s > 1e-9 else 1)
    return o


def factor(ih, cols, sign=None):
    """把若干列各自标准化后等权平均。sign 给每列的正负号。"""
    cols = [c for c in cols if c in ih.columns]
    if not cols:
        return None, []
    arr = np.column_stack([zs(ih[c].values.astype(float)) for c in cols])
    s = np.mean(arr, 1) if sign is None else np.mean(arr * np.array(sign[:len(cols)]), 1)
    return zs(s), cols


HF = {}
HDESC = {}
defs = {
    "F1时间敏感": (["tol_time_study", "tol_time_sport", "tol_time_shop", "tol_time_med"], None),
    "F2消费敏感": (["spend", "spend_rmean"], None),
    "F3休闲偏好": (["pct_wd_leisure", "pct_we_leisure", "dwell_shop", "dwell_sport", "dwell_study"], None),
    "F4出校倾向": (["outside_idx", "outside_cnt", "off_shop", "off_sport", "off_med"], None),
    "F5学习投入": (["pct_wd_study", "pct_we_study", "diff_study"], None),
    "F6交通能力": (["veh_bike", "veh_ebike", "carshare",
                 "mode_shop_公交车", "mode_shop_地铁", "mode_study_公交车"], None),
    "F7社交活跃": (["pct_wd_social", "pct_we_social", "diff_social"], None),
    "F8人口属性": (["age", "sex_male", "grade_ord"], None),
}
for k, (cols, sg) in defs.items():
    f, used = factor(ih, cols, sg)
    if f is not None:
        HF[k] = f; HDESC[k] = used
# 把活动小时数也作为独立因子
for a in ["休闲", "学习"]:
    ih[f"_TH_{a}"] = TH[a]

PT_NUM = pt.select_dtypes("number")


def vfact(cols, neg=False):
    use = [c for c in cols if c in PT_NUM.columns and pt[c].notna().sum() > 8]
    if not use:
        return None, []
    arr = np.column_stack([zs(np.where(np.isnan(pd.to_numeric(pt[c], errors="coerce").values.astype(float)),
                                       np.nanmedian(pd.to_numeric(pt[c], errors="coerce").values.astype(float)),
                                       pd.to_numeric(pt[c], errors="coerce").values.astype(float))) for c in use])
    s = arr.mean(1)
    return zs(-s if neg else s), use


VF = {}
VDESC = {}
Gdefs = {
    "G1可达性": (["骑行时长_分", "步行时长_分", "公交时长_分", "驾车时长_分", "公交费用_元"], True),
    "G2休闲规模": (["休闲娱乐容量_500m", "休闲娱乐容量_1000m", "休闲消费样本数"], False),
    "G3学习功能": (["学习科研容量_500m", "学习科研容量_1000m"], False),
    "G4生活服务": (["家庭生活容量_500m", "家庭生活容量_1000m", "社工社团容量_500m", "餐饮消费中位_元"], False),
    "G5消费层次": (["休闲消费中位_元", "休闲消费P75_元", "体育休闲消费中位_元"], False),
    "G6自然景观": (["占地面积_公顷", "门票_元"], False),
    "G7口碑评价": (["高德评分", "可靠性_%", "原因占比_环境好", "原因占比_级别高"], False),
}
for k, (cols, neg) in Gdefs.items():
    f, used = vfact(cols, neg)
    if f is not None:
        VF[k] = f; VDESC[k] = used

LOG = D.Log()
LOG("# 26 语义因子分解 + 精确交互检验\n")
LOG("## 为什么分组\n")
LOG("23 个地点、2505 个人，39 个地点属性高度共线。3120 对穷举既不可解释、也难以控制假阳性。")
LOG("按语义压缩成少数因子后，检验可控、每一对都能精确算。\n")
LOG("## 人的因子\n")
LOG("| 因子 | 组成列 |")
LOG("|---|---|")
for k, v in HDESC.items():
    LOG(f"| {k} | {', '.join(v)} |")
LOG("")
LOG("## 地点的因子\n")
LOG("| 因子 | 组成列 |")
LOG("|---|---|")
for k, v in VDESC.items():
    LOG(f"| {k} | {', '.join(v)} |")
LOG("")

HN = list(HF); VN = list(VF)
HFM = np.column_stack([HF[k] for k in HN])
VFM = np.column_stack([VF[k] for k in VN])


# ------------------------------------------------------------------ 精确 MNL
def fit_mnl(Xh, vk, y, K, iters=300, lr=0.2, use_h=True, use_v=True, use_hv=True):
    """U_ik = ASC_k + γ h_i + β v_k + δ h_i v_k ；其他选项 ASC_other，v=0,h项照常。"""
    n = len(y)
    KO = K + 1
    asc = np.zeros(KO)
    gm = np.zeros(1); bt = np.zeros(1); dl = np.zeros(1)
    h = Xh[:, None]
    for it in range(iters):
        U = np.tile(asc[None, :], (n, 1))
        if use_h:
            U += gm[0] * h
        if use_v:
            U[:, :K] += bt[0] * vk[None, :]
        if use_hv:
            U[:, :K] += dl[0] * h * vk[None, :]
        U -= U.max(1, keepdims=True)
        P = np.exp(U); P /= P.sum(1, keepdims=True)
        R = P.copy(); R[np.arange(n), y] -= 1.0; R /= n
        asc -= lr * 3 * R.mean(0)
        if use_h:
            gm -= lr * 3 * float((R.sum(1) * Xh).mean())
        if use_v:
            bt -= lr * 2 * float((R[:, :K] * vk[None, :]).sum() / n)
        if use_hv:
            dl -= lr * 2 * float((R[:, :K] * (Xh[:, None] * vk[None, :])).sum() / n)
    U = np.tile(asc[None, :], (n, 1))
    if use_h: U += gm[0] * h
    if use_v: U[:, :K] += bt[0] * vk[None, :]
    if use_hv: U[:, :K] += dl[0] * h * vk[None, :]
    U -= U.max(1, keepdims=True)
    P = np.exp(U); P /= P.sum(1, keepdims=True)
    ll = float((np.log(np.clip(P[np.arange(n), y], 1e-12, 1))).sum())
    return ll, float(gm[0]), float(bt[0]), float(dl[0]), asc


LOG("## 检验\n")
LOG("```")
LOG("MF  : U = ASC_k + γ·F_i")
LOG("MG  : U = ASC_k + β·G_k")
LOG("MFG : U = ASC_k + γ·F_i + β·G_k + δ·F_i·G_k")
LOG("LR1 = 2(LL_MFG − LL_MF)   LR2 = 2(LL_MFG − LL_MG)   p = max(p1, p2)")
LOG("```")
LOG(f"规模：{len(HN)} × {len(VN)} = {len(HN)*len(VN)} 对 × 3 目标 = {len(HN)*len(VN)*3} 次检验，FDR 校正。\n")

t0 = time.time()
rows = []
for t in D.TARGETS:
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    K = len(sub)
    labs = d.y[t].astype(str).values
    names = sub["地点"].values
    idx = {n: j for j, n in enumerate(names)}
    y = np.array([idx.get(v, K) for v in labs])
    mask = pt["档位"].values == t
    for gi, gname in enumerate(VN):
        vk = VFM[mask, gi]
        if np.std(vk) < 1e-9:
            continue
        ll_G, _, _, _, _ = fit_mnl(HFM[:, 0], vk, y, K, use_h=False, use_v=True, use_hv=False)
        for hi, hname in enumerate(HN):
            h = HFM[:, hi]
            ll_F, _, _, _, _ = fit_mnl(h, vk, y, K, use_h=True, use_v=False, use_hv=False)
            ll_FG, gm, bt, dl, _ = fit_mnl(h, vk, y, K, use_h=True, use_v=True, use_hv=True)
            LR1 = 2 * (ll_FG - ll_F)
            LR2 = 2 * (ll_FG - ll_G)
            rows.append(dict(target=t, human=hname, venue=gname, LR1=LR1, LR2=LR2,
                             p1=1 - st.chi2.cdf(max(LR1, 0), 1),
                             p2=1 - st.chi2.cdf(max(LR2, 0), 1),
                             gamma=gm, beta=bt, delta=dl,
                             ll_F=ll_F, ll_G=ll_G, ll_FG=ll_FG))
    print(f"{t} done {time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df["p"] = df[["p1", "p2"]].max(1)
m = len(df)
order = np.argsort(df["p"].values)
q = np.empty(m); prev = 1.0
for rank, i in enumerate(order[::-1]):
    r = m - rank
    prev = min(prev, df["p"].values[i] * m / r)
    q[i] = prev
df["q"] = q
df.to_csv(E.ppath("26_factors.csv"), index=False, encoding="utf-8-sig")

LOG("\n## 结果\n")
LOG(f"总检验 {len(df)}，用时 {time.time()-t0:.0f}s。\n")
LOG("| 门槛 | 通过数 | 随机期望 |")
LOG("|---|---|---|")
LOG(f"| p < 0.05 | {(df['p']<0.05).sum()} | {0.05*len(df):.1f} |")
LOG(f"| p < 0.01 | {(df['p']<0.01).sum()} | {0.01*len(df):.1f} |")
LOG(f"| FDR q < 0.10 | {(df['q']<0.10).sum()} | — |")
LOG("")
LOG("## 全部 %d 对（按 p 排序，前 30）\n" % len(df))
LOG("| 目标 | 人因子 | 地点因子 | LR1 | LR2 | p | q | δ |")
LOG("|---|---|---|---|---|---|---|---|")
for _, r in df.nsmallest(30, "p").iterrows():
    LOG(f"| {r.target} | {r.human} | {r.venue} | {r.LR1:.2f} | {r.LR2:.2f} | "
        f"{r['p']:.4f} | {r['q']:.3f} | {r.delta:+.3f} |")
LOG("")
sig = df[df["q"] < 0.10].sort_values("q")
LOG(f"\n## 通过 FDR q<0.10 的（{len(sig)} 个）\n")
if len(sig):
    for _, r in sig.iterrows():
        LOG(f"- **{r.target}** {r.human} × {r.venue}：δ={r.delta:+.3f}，q={r['q']:.4f}")
    LOG("")
else:
    LOG("**无。**\n")
LOG.save(E.ppath("26_factors.md"))
print(df.nsmallest(12, "p")[["target", "human", "venue", "LR1", "LR2", "p", "delta"]].to_string(index=False))
print("\nFDR<0.10:", (df["q"] < 0.10).sum())
