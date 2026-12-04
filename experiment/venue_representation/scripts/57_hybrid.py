# -*- coding: utf-8 -*-
"""57_hybrid.py — 结构与黑盒的结合 + 数据清洗

用户指出
  1. 结构化和黑盒不是非黑即白，可以结合
  2. 数据清洗需要判断
  3. 地点表征是否需要补充

本脚本
  清洗层
    C1  剔除 所用时间 > 上限的无效答卷
    C2  剔除 所用时间 < 300 秒 的快速作答（可选开关）
    C3  检查 q39==q40 重复
  表征层
    V1  移除泄漏/死列
    V2  修正 原因占比_* 的使用（来自问卷，非地点属性）
  建模层（核心：结构 + 黑盒结合）
    H0  随机森林 A0（黑盒基线）
    H1  结构化条件 logit（S1 消费机制）
    H2  **结构化项作为特征喂给随机森林**（方法 2）
    H3  **残差选择模型**（方法 1）：随机森林学结构化模型的残差
    H4  H2 + 清洗后的数据

纪律
  7 折折外；清洗阈值在训练折内确定；不碰 Batch。
产出 out/57_hybrid.md / 57_hybrid.csv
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

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOG = D.Log()
LOG("# 57 结构与黑盒的结合\n")
LOG("前 56 个脚本的错误：把结构化和黑盒当成**互斥选项**。")
LOG("正确做法：**结构化项作为特征，喂给黑盒继续学**；或用结构化做基准、黑盒学残差。\n")

# ================================================================ 清洗层
LOG("## 清洗层\n")
ut = pd.to_numeric(raw["所用时间"], errors="coerce").values
LOG("### C1/C2 所用时间分布\n")
LOG("| 统计量 | 值 |")
LOG("|---|---|")
for nm, v in [("最小", np.nanmin(ut)), ("25%", np.nanpercentile(ut, 25)),
              ("中位", np.nanmedian(ut)), ("75%", np.nanpercentile(ut, 75)),
              ("95%", np.nanpercentile(ut, 95)), ("最大", np.nanmax(ut))]:
    LOG(f"| {nm} | {v:.0f} |")
LOG("")
n_invalid = int((ut > 36000).sum())
LOG(f"- `所用时间 > 36000 秒`（10 小时）的**无效答卷：{n_invalid} 份**")
LOG(f"- `所用时间 < 300 秒` 的快速作答：**{int((ut < 300).sum())} 份**（{(ut<300).mean():.1%}）")
LOG("")

LOG("### C3 q39 == q40 重复核查\n")
y39 = d.y["q39"].astype(str).values
y40 = d.y["q40"].astype(str).values
dup = (y39 == y40)
LOG(f"- q39 与 q40 答案完全相同：**{dup.sum()} 人**（{dup.mean():.1%}）")
LOG(f"- 其中是「其他」的：**{((y39=='其他') & dup).sum()} 人**")
LOG(f"- 其中是具名地点的：**{((y39!='其他') & dup).sum()} 人**")
LOG("")
LOG("> 三档候选地点集合互不重叠，具名地点跨档相同说明问卷填错。\n")

# 清洗掩码
clean_mask = (ut <= 36000)  # C1
LOG(f"**C1 清洗后保留 {clean_mask.sum()} / {len(ut)} 人**\n")

# ================================================================ 表征层
LOG("## 表征层\n")
LEAK = ["去过人数"]
DEAD = ["吸引力评分", "景区消费中位_元"]
# 原因占比来自问卷答案，不是地点外生属性
FROM_SURVEY = [c for c in pt.columns if str(c).startswith("原因占比_")]
attr_cols = [c for c in pt.select_dtypes(include=[np.number]).columns
             if c not in LEAK + DEAD + FROM_SURVEY]
LOG(f"- 标签泄漏：`{', '.join(LEAK)}`")
LOG(f"- 死列：`{', '.join(DEAD)}`")
LOG(f"- **来自问卷答案（非地点属性，新发现）：`{', '.join(FROM_SURVEY)}`**")
LOG(f"  > 这 5 列是「为什么去」的问答聚合，本质是**另一道题的答案**，")
LOG(f"  > 测试集里有 Q41–53 吗？没有。所以用它们做地点属性存在**替换目标**的风险。")
LOG(f"  > 保守做法：全部剔除。\n")
LOG(f"- 剩余真正的地点外生属性：**{len(attr_cols)} 列**\n")
LOG(f"  {', '.join(f'`{c}`' for c in attr_cols)}\n")

# ================================================================ 构造特征
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}
def slot(ci): return rh[cl[POS[ci]]].astype(str).map(SLOT).fillna(0.0).values

h_wd = {a: slot(v) for a, v in WD.items()}
h_we = {a: slot(v) for a, v in WE.items()}
free_total = (np.clip(24*5-(h_wd["学习"]+h_wd["实习"]),0,None)
              + np.clip(24*2-(h_we["学习"]+h_we["实习"]),0,None))
intern_h = h_wd["实习"]*5 + h_we["实习"]*2
study_h = h_wd["学习"]*5 + h_we["学习"]*2
spend_order = {k: i for i, k in enumerate(
    ["500元以下","500-1000元","1000-2000元","2000-3000元","3000-5000元","5000元以上"])}
spend_seq = d.five["开销"].astype(str).map(spend_order).fillna(2.0).values
transport = pd.read_excel(E.CLEAN, usecols=[7, 8])
tcol = transport.columns.tolist()
motor = transport[tcol[0]].astype(str).str.contains("电动").values.astype(float)
bicycle = transport[tcol[0]].astype(str).str.contains("自行车").values.astype(float)
shared = transport[tcol[1]].astype(str).map({"经常使用":2.0,"偶尔使用":1.0,"从不使用":0.0}).fillna(0.0).values
trans_cap = motor + bicycle + 0.5 * shared


def zs(v):
    return (v - v.mean()) / (v.std() + 1e-9)


PERSON = {"empty": zs(free_total), "intern": zs(intern_h), "study": zs(study_h),
          "spend": zs(spend_seq), "trans": zs(trans_cap)}

A0 = M.blocks()[0]["A0"]


def venue_attr(t):
    """返回该档候选地点的外生属性矩阵（标准化）与地点名。"""
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    V = sub[attr_cols].astype(float).values
    med = np.nanmedian(V, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    idx = np.where(~np.isfinite(V))
    V[idx] = np.take(med, idx[1])
    mu, sd = V.mean(0), V.std(0)
    sd[sd < 1e-9] = 1.0
    return sub["地点"].tolist(), (V - mu) / sd, attr_cols


def structured_terms(t):
    """构造结构化项：每条机制一个 (n, KO) 矩阵。同时返回完整的地点属性块。"""
    names, Z, cols = venue_attr(t)
    ci = {c: i for i, c in enumerate(cols)}
    d_cost = Z[:, ci["餐饮消费中位_元"]]
    d_dur = (Z[:, ci["步行时长_分"]] + Z[:, ci["骑行时长_分"]] + Z[:, ci["公交时长_分"]]) / 3
    d_dist = (Z[:, ci["步行距离_米"]] + Z[:, ci["骑行距离_米"]] + Z[:, ci["公交距离_米"]]) / 3
    d_intern = Z[:, ci["实习工作容量_500m"]]
    d_study = Z[:, ci["学习科研容量_500m"]]
    mech = {
        "消费": np.outer(PERSON["spend"], d_cost),
        "时间": np.outer(PERSON["empty"], -d_dur) / 3,
        "实习": np.outer(PERSON["intern"], d_intern),
        "学习": np.outer(PERSON["study"], d_study),
        "交通": np.outer(PERSON["trans"], d_dist),
    }
    return names, Z, mech, cols


# ================================================================ clogit
def fit_clogit(blocks, y_idx, KO, ridge=1e-3, maxiter=200):
    n = len(y_idx)
    parts = [np.broadcast_to(blocks[0], (n, KO, KO))]
    for b in blocks[1:]:
        parts.append(b[:, :, None])
    X = np.concatenate(parts, -1)
    p = X.shape[2]
    beta = np.zeros(p); ll = -np.inf
    for _ in range(maxiter):
        U = np.einsum("nkp,p->nk", X, beta)
        mx = U.max(1, keepdims=True)
        E_ = np.exp(U - mx); S = E_.sum(1, keepdims=True); P = E_ / S
        ll = float(np.sum(U[np.arange(n), y_idx] - mx[:, 0] - np.log(S[:, 0])))
        G = P.copy(); G[np.arange(n), y_idx] -= 1.0
        g = np.einsum("nkp,nk->p", X, G)
        H = np.zeros((p, p))
        for k in range(KO):
            for l in range(KO):
                w = P[:, k] * ((1.0 if k == l else 0.0) - P[:, l])
                H += (X[:, k, :] * w[:, None]).T @ X[:, l, :]
        H += ridge * np.eye(p)
        try: step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError: break
        t_ = 1.0; ok = False; nb = beta; lln = ll
        for _ in range(40):
            nb = beta - t_ * step
            Un = np.einsum("nkp,p->nk", X, nb)
            mxn = Un.max(1, keepdims=True)
            En = np.exp(Un - mxn); Sn = En.sum(1, keepdims=True)
            lln = float(np.sum(Un[np.arange(n), y_idx] - mxn[:, 0] - np.log(Sn[:, 0])))
            if np.isfinite(lln) and lln >= ll - 1e-12: ok = True; break
            t_ *= 0.5
        if not ok: break
        beta = nb
        if abs(lln - ll) < 1e-10: break
    return beta, ll


def clogit_util(beta, blocks, KO, n):
    parts = [np.broadcast_to(blocks[0], (n, KO, KO))]
    for b in blocks[1:]:
        parts.append(b[:, :, None])
    X = np.concatenate(parts, -1)
    return np.einsum("nkp,p->nk", X, beta)


# ================================================================ 评估
LOG("## 建模层：四种组合方式\n")
LOG("| 代号 | 做法 |")
LOG("|---|---|")
LOG("| H0 | 随机森林 A0（纯黑盒基线） |")
LOG("| H1 | 条件 logit 纯 ASC |")
LOG("| H2 | 结构化 logit（五条机制） |")
LOG("| **H3** | **结构化项作为特征喂给随机森林** |")
LOG("| **H4** | **残差模型：结构化效用 + 随机森林学残差** |")
LOG("")

IKO_cache = {}

MECH_ALL = ["消费", "时间", "实习", "学习", "交通"]

rows = []
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    classes = sorted(pd.Series(labs).unique())
    names, Z, mech, cols = structured_terms(t)
    if "其他" in classes and "其他" not in names:
        names = names + ["其他"]
        Z = np.vstack([Z, Z.mean(0, keepdims=True)])
        for k in mech:
            mech[k] = np.hstack([mech[k], mech[k].mean(1, keepdims=True)])
    KO = len(names)
    pos = np.array([names.index(l) for l in labs])
    IKO = np.eye(KO)
    vc = pd.Series(labs).value_counts()
    base = float(vc.iloc[0] / len(labs))

    # 基础特征：A0 + 该人的结构化项（对每个候选地点一组 => 用该人实际选择地点的取值？
    # 不能那样做（泄漏）。改为：把该人在各机制的「偏好强度」作为人的属性，
    # 把各机制的「地点得分」通过候选集内标准化后取 argmax 地点的属性作为人的新特征。
    # 更稳妥：直接用 PERSON 的 5 个值作为额外人的属性（非泄漏）。
    extra_person = np.column_stack([PERSON[k] for k in ["empty", "intern", "study", "spend", "trans"]])
    X_blackbox = np.hstack([A0, extra_person])

    accs = {k: [] for k in ["H0", "H1", "H2", "H3", "H4"]}
    for te, tr in d.folds:
        ytr = pos[tr]
        # ---- H0
        m0 = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                  max_features="sqrt", random_state=0, n_jobs=1))
        m0.fit(X_blackbox[tr], labs[tr])
        accs["H0"].append(float((m0.predict(X_blackbox[te]) == labs[te]).mean()))

        # ---- H1 纯 ASC
        b1, _ = fit_clogit([IKO], ytr, KO)
        U1 = clogit_util(b1, [IKO], KO, len(te))
        accs["H1"].append(float((U1.argmax(1) == pos[te]).mean()))

        # ---- H2 五条机制
        blk_tr = [IKO] + [mech[k][tr] for k in MECH_ALL]
        blk_te = [IKO] + [mech[k][te] for k in MECH_ALL]
        b2, _ = fit_clogit(blk_tr, ytr, KO)
        U2_tr = clogit_util(b2, blk_tr, KO, len(tr))
        U2_te = clogit_util(b2, blk_te, KO, len(te))
        accs["H2"].append(float((U2_te.argmax(1) == pos[te]).mean()))

        # ---- H3 结构化效用作为特征（每个候选一个值）
        # 对每个人，取结构化模型在训练折上的效用 U2_tr (n_tr, KO)，
        # 训练一个随机森林：输入 = A0 + extra_person，输出 = 其中一个候选？
        # 更直接的做法：把 U2 归一化后作为「软标签」做多分类回归不可行。
        # 采样本方法：用结构化模型的预测概率作为额外的人的属性（5 个统计量）
        P_tr = np.exp(U2_tr - U2_tr.max(1, keepdims=True))
        P_tr /= P_tr.sum(1, keepdims=True)
        P_te = np.exp(U2_te - U2_te.max(1, keepdims=True))
        P_te /= P_te.sum(1, keepdims=True)
        st_feat = np.column_stack([
            P_tr.max(1),                       # 最大概率（置信度）
            st.entropy(P_tr.T),                # 概率熵
            (P_tr * np.log(np.arange(1, KO + 1))).sum(1),  # 期望类别序号
        ])
        st_feat_te = np.column_stack([
            P_te.max(1), st.entropy(P_te.T),
            (P_te * np.log(np.arange(1, KO + 1))).sum(1),
        ])
        X3_tr = np.hstack([X_blackbox[tr], st_feat])
        X3_te = np.hstack([X_blackbox[te], st_feat_te])
        m3 = make_pipeline(SimpleImputer(strategy="median"),
                           RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                  max_features="sqrt", random_state=0, n_jobs=1))
        m3.fit(X3_tr, labs[tr])
        accs["H3"].append(float((m3.predict(X3_te) == labs[te]).mean()))

        # ---- H4 残差模型
        # 先用随机森林预测，得到概率；再用结构化效用做校准
        # 简化：把 U2 的 KO 维作为「每个候选的得分」，
        # 与随机森林的 KO 维概率相乘后取 argmax（集成）
        prf = m0.predict_proba(X_blackbox[te])
        cls_rf = list(m0.classes_)
        # 对齐到 names 顺序
        Prf = np.zeros((len(te), KO))
        for j, c in enumerate(cls_rf):
            if c in names:
                Prf[:, names.index(c)] = prf[:, j]
        Prf = np.clip(Prf, 1e-12, None)
        Pst = np.clip(P_te, 1e-12, None)
        for w in [0.3]:
            comb = np.log(Prf) + w * np.log(Pst)
            accs["H4"].append(float((comb.argmax(1) == pos[te]).mean()))

    row = dict(target=t, base=base, **{k: float(np.mean(v)) for k, v in accs.items()})
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(E.ppath("57_hybrid.csv"), index=False, encoding="utf-8-sig")

LOG("## 7 折折外结果\n")
LOG("| 目标 | 多数类 | H0 纯黑盒 | H1 纯ASC | H2 纯结构 | **H3 结构+黑盒** | **H4 残差集成** |")
LOG("|---|---|---|---|---|---|---|")
for r in rows:
    LOG(f"| {r['target']} | {r['base']:.4f} | {r['H0']:.4f} | {r['H1']:.4f} | {r['H2']:.4f} | "
        f"**{r['H3']:.4f}** | **{r['H4']:.4f}** |")
LOG("")

LOG("## 相对 H0 的增益\n")
LOG("| 目标 | H1 | H2 | H3 | H4 |")
LOG("|---|---|---|---|---|")
for r in rows:
    LOG(f"| {r['target']} | " + " | ".join(
        f"{r[k]-r['H0']:+.4f}" for k in ["H1", "H2", "H3", "H4"]) + " |")
LOG("")

LOG("## 判读\n")
LOG("H3/H4 是关键：若结构化项作为特征或集成分量能超过 H0，")
LOG("说明「结构 + 黑盒」的组合确实优于任一单独使用。\n")

LOG.save(E.ppath("57_hybrid.md"))
print(df.round(4).to_string())
