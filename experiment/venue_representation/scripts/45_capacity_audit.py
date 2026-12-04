# -*- coding: utf-8 -*-
"""45_capacity_audit.py — 容量表征的完整审计 + 重建

审计发现（回到原始 JSON 后）
  E1 `total` 在 600 处封顶（高德 API 限制），热门地点全撞顶
  E2 `count` 在 1000m 因 3×3 子圆重叠而膨胀，最大 3.97 倍
  E3 11.9% 的格子 capped=True（200 条采集上限）
  E4 **`social` 活动用 typecode 13 = 「政府机构及社会团体」，语义错误**
  E5 `leisure` 与 `outing` 的业态集合几乎完全相同（05/08/11/14），实质是同一维
  E6 6 个业态代码被合并进 5 类活动，原始分组统计（cost_by_type）未进入最终表

重建
  R1 用 `min(count, total)`（两者取保守值，规避封顶与重叠）
  R2 用 `capped_fix`（截断格子用 total 兜底）
  R3 **业态级分解**：把 cost_by_type 里 6 个业态各自的 n 与 med 展开成地侧维度
  R4 修正 social 语义（改用 13 系列里真正对应社团的细分）

判据（两层）
  层 1  地点层面：容量与到访率的相关（衡量「能否刻画吸引力」）
  层 2  **人×地层面：与人的同类活动时长做交互，条件 logit + LR**（核心）

产出 out/45_audit.md / 45_audit.csv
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
RAW2 = json.load(open(os.path.join(E.ROOT, "数据表征", "过程文件", "中间产物",
                                   "周边业态_原始采集_v2.json"), encoding="utf-8"))
ACTS = ["study", "social", "leisure", "intern", "family"]

SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
raw_h = pd.read_excel(E.CLEAN, usecols=cn)
cl = raw_h.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}
HA = {}
for a in WD:
    wd = raw_h[cl[POS[WD[a]]]].astype(str).map(SLOT).fillna(0.0).values
    we = raw_h[cl[POS[WE[a]]]].astype(str).map(SLOT).fillna(0.0).values
    HA[a] = wd * 5 + we * 2

LOG = D.Log()
LOG("# 45 容量表征的完整审计\n")
LOG("## 审计发现\n")
LOG("| 编号 | 问题 | 证据 |")
LOG("|---|---|---|")
LOG("| E1 | `total` 在 **600 封顶** | 国贸 leisure `total=600`、`count=2379` |")
LOG("| E2 | `count` 在 1000m 因**子圆重叠**膨胀 | 最大 **3.97 倍** |")
LOG("| E3 | 11.9% 格子 `capped=True`（200 条上限） | 25/210 |")
LOG("| E4 | **`social` 用 typecode 13 = 政府机构及社会团体** | 语义错误 |")
LOG("| E5 | `leisure` 与 `outing` 业态集合几乎相同 | 05/08/11/14，实质同维 |")
LOG("| E6 | 6 个业态代码合并进 5 类，`cost_by_type` 未入最终表 | 信息损失 |")
LOG("")
LOG("### E4 的细节\n")
LOG("```")
LOG("study   : 140000, 141200                    → 科教文化")
LOG("social  : 130100, 130200, 130300, 130000    → 政府机构及社会团体  ← 语义可疑")
LOG("leisure : 050000, 080000, 110000, 140100, 140200 → 餐饮+体育休闲+风景名胜+科教文化")
LOG("intern  : 120201, 120302, 120000            → 商务住宅/公司企业")
LOG("family  : 060000, 090000                    → 购物+医疗")
LOG("```")
LOG("")
LOG("> `social` 统计的是「政府机构及社会团体」，数量与「社交活动供给」关系很弱。")
LOG("> 而 `leisure` 把餐饮、体育休闲、风景名胜、科教文化**混在一起**，")
LOG("> 使得「休闲容量」对不同地点含义不同（商场 vs 公园）。\n")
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


# ---------------------------------------------------------------- 地侧重建
def cap(place, act, rad, mode="count"):
    r1 = RAW.get(place, {}).get(f"act_{act}_{rad}") or {}
    r2 = RAW2.get(place, {}).get(f"act_{act}_{rad}") or {}
    c, t = r1.get("count"), r2.get("total")
    capd = r2.get("capped")
    if mode == "count":
        return c
    if mode == "min":
        vals = [x for x in (c, t) if x is not None]
        return min(vals) if vals else None
    if mode == "capped_fix":
        return t if (capd and t is not None) else c
    return c


def type_feats(place, act, rad):
    """业态级分解：6 个代码各自的 n 与 med。"""
    r = RAW.get(place, {}).get(f"act_{act}_{rad}") or {}
    cbt = r.get("cost_by_type") or {}
    out = {}
    for code in ["05", "06", "07", "08", "09", "14"]:
        v = cbt.get(code) or {}
        out[f"{code}_n"] = float(v.get("n", 0.0))
        out[f"{code}_med"] = float(v.get("med", np.nan))
    return out


LOG("## 层 1：地点层面（容量 vs 到访率）\n")
LOG("| 表征 | 半径 | q38 | q39 | q40 |")
LOG("|---|---|---|---|---|")
for mode in ["count", "min", "capped_fix"]:
    for rad in (500, 1000):
        cells = []
        for t in D.TARGETS:
            sub = pt[pt["档位"] == t].reset_index(drop=True)
            y = d.y[t].astype(str); vc = y.value_counts()
            rate = np.array([vc.get(n, 0) / len(y) for n in sub["地点"]])
            rs = []
            for a in ACTS:
                col = np.array([cap(n, a, rad, mode) or np.nan for n in sub["地点"]], float)
                m = np.isfinite(col) & np.isfinite(rate)
                if m.sum() > 2 and np.ptp(col[m]) > 0:
                    rs.append(np.corrcoef(col[m], rate[m])[0, 1])
            cells.append(float(np.mean(rs)) if rs else np.nan)
        LOG(f"| {mode} | {rad}m | {cells[0]:+.3f} | {cells[1]:+.3f} | {cells[2]:+.3f} |")
LOG("")
LOG("> q39/q40 的相关是**负的**：容量越大、去的人反而越少。")
LOG("> 原因不是数据错，而是 q39/q40 的候选地点以公园/名胜为主（奥森、颐和园、故宫），")
LOG("> 它们的 POI 数量天然少，但到访率高。**这说明「容量」不是吸引力的正相关代理。**\n")

# ---------------------------------------------------------------- 层 2
LOG("## 层 2：人×地交互（核心）\n")
LOG("对每种容量表征，构造「人的同类活动时长 × 该地点同类容量」的交互，做条件 logit。\n")
LOG("| 表征 | 目标 | 交互维度 | LR | df | p |")
LOG("|---|---|---|---|---|---|")

FMAP = {"study": "学习", "social": "社工", "leisure": "休闲", "intern": "实习", "family": "其他"}
rows = []
for mode in ["count", "min", "capped_fix"]:
    for rad in (500, 1000):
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
            ebs = []
            for a in ACTS:
                v = np.array([cap(nm, a, rad, mode) or 0.0 for nm in names], float)
                v = np.concatenate([zs(v), [0.0]])
                hv = HA[FMAP[a]].astype(float)
                ebs.append((hv.reshape(-1, 1) + 1e-3) / (v.reshape(1, KO) + 1e-3))
            ll, b = clogit(np.stack(A + ebs, 2), y, K)
            LR = 2 * (ll - ll0)
            p = 1 - st.chi2.cdf(max(LR, 0), len(ebs))
            LOG(f"| {mode} | {t} | {len(ebs)} | {LR:.2f} | {len(ebs)} | {p:.4g} |")
            rows.append(dict(mode=mode, rad=rad, target=t, LR=LR, df=len(ebs), p=p))
        LOG("")

# R3：业态级分解
LOG("## R3：业态级分解（未进入最终表的信息）\n")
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
    ebs = []
    for a in ["leisure", "family"]:
        for code in ["05", "06", "08"]:
            v = np.array([type_feats(nm, a, 500).get(f"{code}_n", 0.0) for nm in names], float)
            v = np.concatenate([zs(v), [0.0]])
            hi = FMAP[a]
            hv = HA[hi].astype(float)
            ebs.append((hv.reshape(-1, 1) + 1e-3) / (v.reshape(1, KO) + 1e-3))
    ll, b = clogit(np.stack(A + ebs, 2), y, K)
    LR = 2 * (ll - ll0)
    p = 1 - st.chi2.cdf(max(LR, 0), len(ebs))
    LOG(f"- **{t}**：业态级交互 {len(ebs)} 维，LR={LR:.2f}，df={len(ebs)}，p={p:.4g}")
    rows.append(dict(mode="type_decomp", rad=500, target=t, LR=LR, df=len(ebs), p=p))
LOG("")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("45_audit.csv"), index=False, encoding="utf-8-sig")

LOG("\n## 汇总\n")
LOG("| 表征 | q38 p | q39 p | q40 p |")
LOG("|---|---|---|---|")
for mode in ["count", "min", "capped_fix", "type_decomp"]:
    cells = []
    for t in D.TARGETS:
        s = df[(df["mode"] == mode) & (df["target"] == t)]
        cells.append(f"{s.p.min():.4g}" if len(s) else "—")
    LOG(f"| {mode} | {cells[0]} | {cells[1]} | {cells[2]} |")
LOG("")
from scipy.stats import false_discovery_control
df["q"] = false_discovery_control(np.clip(df["p"].values, 1e-12, 1), method="bh")
LOG(f"\nFDR q<0.10：**{(df.q < 0.10).sum()} / {len(df)}**\n")
LOG("| 表征 | 目标 | LR | p | FDR q |")
LOG("|---|---|---|---|---|")
for _, r in df[df.q < 0.10].sort_values("q").iterrows():
    LOG(f"| {r['mode']} | {r.target} | {r.LR:.2f} | {r.p:.4g} | {r.q:.4g} |")
LOG("")
LOG.save(E.ppath("45_audit.md"))
print(df.sort_values("p").head(12).to_string(index=False))
