# -*- coding: utf-8 -*-
"""63_screen_venue_features.py — 逐项验证地点表征补充是否有用

交付物：北京五环数据/03_输出结果/地点属性_地点表征补充_最终版.csv
  23 地点 x 203 列

关键口径修正（前两版都错了）
  v1: 地点矩阵用样本索引取 → IndexError
  v2: 修了索引但算了 8 块却得到完全相同的数 → 因为异常被静默吞掉
      SUB 块含文本列「最近站名」→ astype(float) 抛错 → 该块全 NaN
  v3: 本版。只用数值列；异常显式记录；每人可配多个交互项

验证方式
  随机森林无法表达「候选不同」，地点属性必须在条件 logit 里作为 人x地 交互。
  单项交互（如 开销 x 业态熵）信息量很薄，因为开销只有 5 档。
  所以本版同时测：
    - 单变量交互
    - 全变量交互（同一个人变量 x 该块全部地点列）
    - 多变量联合（多个不同人变量各配一块地点列）

口径
  · 7 折结构化折，不碰 Batch
  · 缺失用折内中位数补（不填 0）
  · 优先 _1000 后缀列
产出 out/63_screen.md / 63_screen.csv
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

LOG = D.Log()
LOG("# 地点表征补充：逐项验证\n")
LOG("数据：`北京五环数据/03_输出结果/地点属性_地点表征补充_最终版.csv`（23 地点 x 203 列）\n")

VENUE = r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv"
V = pd.read_csv(VENUE)

# ================================================================
# 人侧变量（修正开销映射：实际取值是 '500以下' 不是 '500元以下'）
# ================================================================
ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend = d.five["开销"].astype(str).map(ORD)
spend = spend.fillna(spend.median()).values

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
intern = h_wd["实习"] * 5 + h_we["实习"] * 2
study = h_wd["学习"] * 5 + h_we["学习"] * 2
leisure = h_wd["休闲"] * 5 + h_we["休闲"] * 2
social = h_wd["社工"] * 5 + h_we["社工"] * 2
free = (np.clip(24 * 5 - (h_wd["学习"] + h_wd["实习"]), 0, None)
        + np.clip(24 * 2 - (h_we["学习"] + h_we["实习"]), 0, None))

transport = pd.read_excel(E.CLEAN, usecols=[7, 8])
tc = transport.columns.tolist()
motor = transport[tc[0]].astype(str).str.contains("电动").values.astype(float)
bike = transport[tc[0]].astype(str).str.contains("自行车").values.astype(float)
shared = transport[tc[1]].astype(str).map({"经常使用": 2.0, "偶尔使用": 1.0, "从不使用": 0.0}).fillna(0.0).values
trans_cap = motor + bike + 0.5 * shared

def zs(v):
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / (v.std() + 1e-9)

PERSON = {
    "开销": zs(spend), "实习": zs(intern), "学习": zs(study),
    "休闲": zs(leisure), "社工": zs(social), "空余": zs(free),
    "交通": zs(trans_cap),
}

# 院系连续化（62 已验证学科门类优于细分行业）
TAX = pd.read_csv(E.ppath("dept_taxonomy.csv"))
dept = d.five["院系"].astype(str).values
MEN = pd.Series(dept).map(dict(zip(TAX["院系"], TAX["学科门类"]))).fillna("其他").values
_md = pd.DataFrame({"men": MEN, "intern": intern, "study": study, "leisure": leisure})
_mm = _md.groupby("men").mean()
PERSON["门类实习"] = zs(_md["men"].map(_mm["intern"]).values)
PERSON["门类学习"] = zs(_md["men"].map(_mm["study"]).values)

LOG("人侧变量：" + "、".join(PERSON.keys()) + "\n")

# ================================================================
# 分块：只保留数值列
# ================================================================
BLOCKS = {}
DROPPED = {}
for pre in ["POI23", "DP23", "WORK", "AOI", "BD", "NL", "SUB", "RD"]:
    allc = [c for c in V.columns if str(c).startswith(pre + "_")]
    c1000 = [c for c in allc if "_1000" in c]
    use = c1000 if c1000 else allc
    num, drop = [], []
    for c in use:
        try:
            pd.to_numeric(V[c], errors="raise")
            num.append(c)
        except (ValueError, TypeError):
            drop.append(c)
    BLOCKS[pre] = num
    DROPPED[pre] = drop

LOG("## 分块（优先 _1000，仅数值列）\n")
LOG("| 块 | 全部列 | 使用列 | 剔除非数值列 |")
LOG("|---|---|---|---|")
for pre in BLOCKS:
    total = len([c for c in V.columns if str(c).startswith(pre + "_")])
    LOG("| " + pre + " | " + str(total) + " | " + str(len(BLOCKS[pre])) + " | "
        + (", ".join(DROPPED[pre]) if DROPPED[pre] else "无") + " |")
LOG("")

LOG("## 各档候选与缺测\n")
LOG("| 档 | 候选数 | 缺属性（超出数据范围） |")
LOG("|---|---|---|")
_nc = "POI23_A_学生高频量_1000"
for t in D.TARGETS:
    s = V[V["档位"] == t]
    miss = s[s[_nc].isna()]["地点"].tolist()
    LOG("| " + t + " | " + str(len(s)) + " | " + (", ".join(miss) if miss else "无") + " |")
LOG("")


# ================================================================
# 条件 logit
# ================================================================
def clogit_fit(X_list, yidx, KO, ridge=1e-2, maxiter=100):
    n = len(yidx)
    parts = [np.broadcast_to(X_list[0], (n, KO, KO))]
    for b in X_list[1:]:
        parts.append(b[:, :, None])
    X = np.concatenate(parts, -1)
    p = X.shape[2]
    beta = np.zeros(p)
    ll = -np.inf
    for _ in range(maxiter):
        U = np.einsum("nkp,p->nk", X, beta)
        mx = U.max(1, keepdims=True)
        E_ = np.exp(U - mx); S = E_.sum(1, keepdims=True); P = E_ / S
        ll = float(np.sum(U[np.arange(n), yidx] - mx[:, 0] - np.log(S[:, 0])))
        G = P.copy(); G[np.arange(n), yidx] -= 1.0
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
        t_ = 1.0; ok = False; nb = beta; lln = ll
        for _ in range(40):
            nb = beta - t_ * step
            Un = np.einsum("nkp,p->nk", X, nb)
            mxn = Un.max(1, keepdims=True)
            En = np.exp(Un - mxn); Sn = En.sum(1, keepdims=True)
            lln = float(np.sum(Un[np.arange(n), yidx] - mxn[:, 0] - np.log(Sn[:, 0])))
            if np.isfinite(lln) and lln >= ll - 1e-12:
                ok = True; break
            t_ *= 0.5
        if not ok:
            break
        beta = nb
        if abs(lln - ll) < 1e-10:
            break
    return beta


def prep(t):
    sub = V[V["档位"] == t].reset_index(drop=True)
    names = sub["地点"].tolist()
    KO = len(names)
    labs = d.y[t].astype(str).values
    pos_of = {n: i for i, n in enumerate(names)}
    pos = np.array([pos_of.get(v, -1) for v in labs])
    keep = pos >= 0
    return sub, names, KO, pos, keep


def zmat(sub, cols):
    """返回 (n_attr, KO)，折外先不切，由调用方用训练折统计量标准化。"""
    return sub[cols].astype(float).values


def run_pair(t, spec):
    """spec: [(person_key, venue_cols), ...]，可多组交互叠在同一模型里。"""
    sub, names, KO, pos, keep = prep(t)
    IKO = np.eye(KO)
    mats = [(pk, PERSON[pk], zmat(sub, cols), cols) for pk, cols in spec]
    accs = []
    for te, tr in d.folds:
        tr2 = tr[keep[tr]]; te2 = te[keep[te]]
        btr = [IKO]; bte = [IKO]
        for pk, pv, Vm, cols in mats:
            Vt = Vm.copy()
            med = np.nanmedian(Vt, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            na = np.where(~np.isfinite(Vt))
            Vt[na] = np.take(med, na[1])
            mu = Vt.mean(0); sd = Vt.std(0); sd[sd < 1e-9] = 1.0
            Z = ((Vt - mu) / sd).T
            for i in range(Z.shape[0]):
                btr.append(pv[tr2][:, None] * Z[i][None, :])
                bte.append(pv[te2][:, None] * Z[i][None, :])
        beta = clogit_fit(btr, pos[tr2], KO)
        parts = [np.broadcast_to(bte[0], (len(te2), KO, KO))] + [b[:, :, None] for b in bte[1:]]
        X = np.concatenate(parts, -1)
        pr = np.einsum("nkp,p->nk", X, beta).argmax(1)
        accs.append(float((pr == pos[te2]).mean()))
    return accs


# ================================================================
# L0 基线
# ================================================================
LOG("## L0 基线（纯 ASC）\n")
base = {}
LOG("| 档 | 纯 ASC | 折内范围 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    a = run_pair(t, [])
    base[t] = float(np.mean(a))
    LOG("| " + t + " | " + f"{base[t]:.4f}" + " | " + f"{min(a):.4f} - {max(a):.4f}" + " |")
LOG("")

# ================================================================
# L1 分块 x 人变量
# ================================================================
LOG("## L1 分块扫描（每块全变量 x 每个人侧变量）\n")
LOG("每格是相对纯 ASC 的折外增益。**正数才算有用。**\n")

results = []
ERRLOG = []
for pre, cols in BLOCKS.items():
    if not cols:
        continue
    LOG("### " + pre + "（" + str(len(cols)) + " 列）\n")
    LOG("| 人变量 | q38 | q39 | q40 | 均值 |")
    LOG("|---|---|---|---|---|")
    for pk in PERSON:
        cells = []
        for t in D.TARGETS:
            try:
                a = run_pair(t, [(pk, cols)])
                cells.append(float(np.mean(a)) - base[t])
            except Exception as ex:
                ERRLOG.append(pre + "/" + pk + "/" + t + ": " + type(ex).__name__ + ": " + str(ex))
                cells.append(np.nan)
        LOG("| " + pk + " | " + " | ".join(f"{c:+.4f}" for c in cells)
            + f" | {np.nanmean(cells):+.4f} |")
        results.append(dict(block=pre, person=pk,
                            q38=cells[0], q39=cells[1], q40=cells[2],
                            avg=float(np.nanmean(cells))))
    LOG("")

if ERRLOG:
    LOG("> 异常 " + str(len(ERRLOG)) + " 条，前 10：\n")
    for e in ERRLOG[:10]:
        LOG("- `" + e + "`")
    LOG("")

rdf = pd.DataFrame(results)
rdf.to_csv(E.ppath("63_screen.csv"), index=False, encoding="utf-8-sig")

LOG("## 全部组合排名（前 20）\n")
rdf2 = rdf.dropna(subset=["avg"]).sort_values("avg", ascending=False)
LOG("| # | 块 | 人变量 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|---|---|")
for i, (_, r) in enumerate(rdf2.head(20).iterrows(), 1):
    LOG("| " + str(i) + " | " + r["block"] + " | " + r["person"] + " | "
        + " | ".join(f"{r[t]:+.4f}" for t in D.TARGETS) + f" | **{r['avg']:+.4f}** |")
LOG("")
LOG("## 末 5（最差）\n")
LOG("| 块 | 人变量 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|---|")
for _, r in rdf2.tail(5).iterrows():
    LOG("| " + r["block"] + " | " + r["person"] + " | "
        + " | ".join(f"{r[t]:+.4f}" for t in D.TARGETS) + f" | {r['avg']:+.4f} |")
LOG("")

# ================================================================
# L2 多变量联合：把所有块的所有人变量一起上
# ================================================================
LOG("## L2 联合模型\n")
LOG("把所有 8 块配给最合适的人变量，一次性全上。\n")
FULL = [
    ("开销", BLOCKS["DP23"]),
    ("休闲", BLOCKS["POI23"]),
    ("实习", BLOCKS["WORK"]),
    ("开销", BLOCKS["POI23"]),
    ("交通", BLOCKS["SUB"]),
    ("学习", BLOCKS["AOI"]),
    ("开销", BLOCKS["NL"]),
    ("空余", BLOCKS["BD"]),
    ("社工", BLOCKS["RD"]),
]
LOG("| 配置 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|")
a_all = [run_pair(t, FULL) for t in D.TARGETS]
cells = [float(np.mean(a)) - base[t] for a, t in zip(a_all, D.TARGETS)]
LOG("| 全部块联合 | " + " | ".join(f"{c:+.4f}" for c in cells) + f" | {np.mean(cells):+.4f} |")
LOG("")

LOG.save(E.ppath("63_screen.md"))
print(rdf2.head(15).to_string(index=False))
print("\n联合模型:", [round(float(np.mean(a)) - base[t], 4) for a, t in zip(a_all, D.TARGETS)])
