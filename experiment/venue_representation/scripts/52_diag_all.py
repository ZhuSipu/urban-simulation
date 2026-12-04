# -*- coding: utf-8 -*-
"""52_diag_all.py — 五个问题的统一诊断（不建模，只查数据）

问题 1  地点表征缺维度吗？现有 41 个数值列都用上了吗？
问题 2  维度过多吗？能整合出中介变量吗？
问题 3  数据清洗到位吗？有脏数据吗？
问题 4  逻辑关系（生活消费 ↔ 地点消费）有表达吗？
问题 5  院系该怎么表达？距离度量怎么构造？

本脚本只做诊断与统计，不跑预测模型。产出 out/52_diag.md
"""
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()
pt = pd.read_csv(E.P_TABLE)
raw = pd.read_excel(E.CLEAN)

LOG = D.Log()
LOG("# 52 五个问题的统一诊断\n")
LOG("只查数据，不建模。所有结论都要经得起 7 折折外检验才进入下一步。\n")

# ================================================================ 问题 1
LOG("## 问题 1：地点表征缺维度吗？现有列充分利用了吗？\n")
num_cols = pt.select_dtypes(include=[np.number]).columns.tolist()
LOG(f"地点属性表：{pt.shape[0]} 行 × {pt.shape[1]} 列，其中数值列 **{len(num_cols)} 个**。\n")

# 每档的地点集合
TARGET_VENUES = {}
for t in D.TARGETS:
    TARGET_VENUES[t] = pt[pt["档位"] == t]["地点"].tolist()

LOG("### 1a 每个数值列在每档内的变异程度\n")
LOG("变异为 0 的列在该档内是常数，对条件 logit 完全无贡献（会被 ASC 吸收）。\n")
LOG("| 列名 | q38 唯一值数 | q39 | q40 | 判读 |")
LOG("|---|---|---|---|---|")
dead_cols = []
for c in num_cols:
    cnts = []
    for t in D.TARGETS:
        sub = pt[(pt["档位"] == t)]
        v = sub[c].dropna()
        cnts.append(v.nunique())
    if max(cnts) <= 1:
        verdict = "**全档常数 → 完全无用**"
        dead_cols.append(c)
    elif min(cnts) == 0:
        verdict = "有一档全缺失"
    else:
        verdict = ""
    if verdict:
        LOG(f"| `{c}` | {cnts[0]} | {cnts[1]} | {cnts[2]} | {verdict} |")
LOG("")
LOG(f"**全档常数的列：{len(dead_cols)} 个** → `{', '.join(dead_cols) if dead_cols else '无'}`\n")

LOG("### 1b 每列与到访率的相关（逐档逐列）\n")
LOG("到访率 = 该地点在训练集里被选中的比例。相关只作粗筛，真信号要看交互。\n")
corr_tab = []
for t in D.TARGETS:
    sub = pt[pt["档位"] == t].reset_index(drop=True)
    y = d.y[t].astype(str)
    vc = y.value_counts()
    rate = np.array([vc.get(n, 0) / len(y) for n in sub["地点"]])
    for c in num_cols:
        v = sub[c].values.astype(float)
        m = np.isfinite(v) & np.isfinite(rate)
        r = np.nan
        if m.sum() > 3 and np.ptp(v[m]) > 1e-9:
            r = float(np.corrcoef(v[m], rate[m])[0, 1])
        corr_tab.append(dict(target=t, col=c, r=r, n=int(m.sum())))
cd = pd.DataFrame(corr_tab)
LOG("按 |r| 排序的前 15 个（跨三档取绝对值最大者）：\n")
piv = cd.pivot(index="col", columns="target", values="r")
piv["maxabs"] = piv.abs().max(1)
top = piv.sort_values("maxabs", ascending=False).head(15)
LOG("| 列名 | q38 | q39 | q40 |")
LOG("|---|---|---|---|")
for c, r in top.iterrows():
    LOG(f"| `{c}` | {r.get('q38', np.nan):+.3f} | {r.get('q39', np.nan):+.3f} | {r.get('q40', np.nan):+.3f} |")
LOG("")

LOG("### 1c 现有列的可解释性分组\n")
groups = {
    "规模/容量": [c for c in num_cols if "容量" in c or "数量" in c or "店铺" in c],
    "消费": [c for c in num_cols if "消费" in c or "价" in c or "元" in c],
    "可达性": [c for c in num_cols if "距离" in c or "时间" in c or "可达" in c or "交通" in c],
    "品质": [c for c in num_cols if "评分" in c or "等级" in c or "面积" in c or "门票" in c],
    "业态": [c for c in num_cols if "业态" in c or "占比" in c or "类" in c],
}
LOG("| 语义组 | 列数 | 列名 |")
LOG("|---|---|---|")
for g, cs in groups.items():
    LOG(f"| {g} | {len(cs)} | {', '.join(f'`{c}`' for c in cs) if cs else '—'} |")
LOG("")
assigned = set(sum(groups.values(), []))
unassigned = [c for c in num_cols if c not in assigned]
LOG(f"**未能归入语义组的列（{len(unassigned)} 个）**：{', '.join(f'`{c}`' for c in unassigned) if unassigned else '无'}\n")

LOG("### 1d 关键发现：现有表征在条件 logit 里是否真的可用\n")
LOG("回顾 35 版结论：**任何地点层面的常数都会被 ASC 完全吸收**。")
LOG("所以「增加地点维度」只有两种形式有意义：\n")
LOG("1. **与人交互**：`地点属性 × 个人特征`")
LOG("2. **改变候选集结构**：让两个地点的相对吸引力随人变化\n")
LOG("单纯加地点列，在条件 logit 里 LL 不会变。\n")

# ================================================================ 问题 2
LOG("## 问题 2：维度过多吗？能整合出中介变量吗？\n")
sub_all = pt[num_cols].astype(float)
# 只保留在至少一档内有变异的列
keep = [c for c in num_cols if c not in dead_cols]
Xm = sub_all[keep].copy()
Xm = Xm.fillna(Xm.median())
# 去常数
Xm = Xm.loc[:, Xm.std() > 1e-9]
Z = (Xm - Xm.mean()) / Xm.std()
C = np.corrcoef(Z.values.T)
LOG(f"可用于分析的列：**{Xm.shape[1]} 个**（去掉常数和全缺失后）\n")
LOG("### 2a 相关矩阵：有多少对高度相关？\n")
pairs = []
for i in range(len(keep)):
    pass
cols_used = list(Xm.columns)
for i in range(len(cols_used)):
    for j in range(i + 1, len(cols_used)):
        r = C[i, j]
        if abs(r) > 0.85:
            pairs.append((cols_used[i], cols_used[j], r))
LOG(f"|r| > 0.85 的对：**{len(pairs)} 对**\n")
if pairs:
    LOG("| 列 A | 列 B | r |")
    LOG("|---|---|---|")
    for a, b, r in sorted(pairs, key=lambda x: -abs(x[2]))[:20]:
        LOG(f"| `{a}` | `{b}` | {r:+.3f} |")
    LOG("")
LOG("> 高度相关的列是冗余，可以压缩或只留其一。\n")

LOG("### 2b 主成分：需要几个成分解释 80% 方差\n")
U, S, Vt = np.linalg.svd(Z.values, full_matrices=False)
ev = S ** 2 / (S ** 2).sum()
cum = np.cumsum(ev)
n80 = int(np.searchsorted(cum, 0.80) + 1)
n90 = int(np.searchsorted(cum, 0.90) + 1)
LOG(f"- 总维度 {len(ev)}")
LOG(f"- 解释 80% 方差需要 **{n80}** 个成分")
LOG(f"- 解释 90% 方差需要 **{n90}** 个成分")
LOG("")
LOG("| 成分 | 特征值占比 | 累计 |")
LOG("|---|---|---|")
for i in range(min(8, len(ev))):
    LOG(f"| PC{i+1} | {ev[i]:.3f} | {cum[i]:.3f} |")
LOG("")

LOG("### 2c 中介变量的候选\n")
LOG("你提到「生活消费 → 地点消费」这类逻辑链条。可检验的中介结构：\n")
LOG("| 中介变量 | 构成 | 逻辑 |")
LOG("|---|---|---|")
LOG("| 消费能力 | 月开销档 | 直接约束可选地点 |")
LOG("| 时间预算 | 周中/周末空余小时 | 约束可达范围 |")
LOG("| 交通能力 | 有无车 + 共享单车频次 + 容忍时长 | 决定实际可达 |")
LOG("| 实习需求 | 实习时长 + 年级 | 指向办公区 |")
LOG("| 社交活跃 | 社工时长 | 指向社交型地点 |")
LOG("")
LOG("这些中介变量都是从原始列**重新构造**的，不是现有派生列的直接复制。\n")

# ================================================================ 问题 3
LOG("## 问题 3：数据清洗到位吗？有脏数据吗？\n")
LOG("### 3a 所用时间异常\n")
if "所用时间" in raw.columns:
    ut = pd.to_numeric(raw["所用时间"], errors="coerce")
    LOG(f"- 中位 {ut.median():.0f}，均值 {ut.mean():.0f}，最小 {ut.min():.0f}，最大 {ut.max():.0f}")
    for thr in [120, 180, 300]:
        LOG(f"- 少于 {thr} 秒：**{int((ut < thr).sum())} 份**（{(ut < thr).mean():.1%}）")
    LOG("")
    LOG("> 注意：`所用时间` 在测试集里也有，但按纪律**不作为特征**（可能泄漏答题质量）。")
    LOG("")

LOG("### 3b 分档与数值矛盾\n")
raw_cols = [str(c) for c in raw.columns]
LOG("检查思路：如果某列的取值不在合法档位内，说明有脏数据。\n")
LOG("| 列 | 样例异常值 | 数量 |")
LOG("|---|---|---|")
n_anom = 0
for j in range(9, 23):  # 第 9–22 列：时间分配类
    s = raw.iloc[:, j].astype(str)
    bad = s[~s.isin(["nan", "无", "<1h", "1-3h", "3-5h", "5-7h", "7-9h", "≥9h"])]
    if len(bad) > 0:
        LOG(f"| `{raw_cols[j][:30]}` | {', '.join(bad.unique()[:3])} | {len(bad)} |")
        n_anom += len(bad)
LOG("")
LOG(f"时间分配列共 **{n_anom}** 个异常取值。\n")

LOG("### 3c 三档答案自相矛盾\n")
LOG("同一人的近/中/远三档如果选了同一个地点，说明问卷可能填错（地点有距离约束）。\n")
y38, y39, y40 = (d.y[t].astype(str) for t in D.TARGETS)
same_38_39 = (y38.values == y39.values).sum()
same_39_40 = (y39.values == y40.values).sum()
same_38_40 = (y38.values == y40.values).sum()
LOG(f"- q38 == q39：**{same_38_39}** 人（{same_38_39/len(y38):.1%}）")
LOG(f"- q39 == q40：**{same_39_40}** 人（{same_39_40/len(y39):.1%}）")
LOG(f"- q38 == q40：**{same_38_40}** 人（{same_38_40/len(y38):.1%}）")
LOG("")
LOG("> 三档候选地点集合互不重叠（档位由距离划定），所以任何跨档相同都是**同一字符串**，")
LOG("> 只可能来自「其他」类或自由填写。要确认前多少条是真正的重复。\n")

LOG("### 3d 关键：标签里的「其他」类占比\n")
LOG("| 目标 | 类别数 | 「其他」占比 | 说明 |")
LOG("|---|---|---|---|")
for t in D.TARGETS:
    y = d.y[t].astype(str)
    vc = y.value_counts()
    oth = [k for k in vc.index if "其他" in str(k)]
    o = vc[oth].sum() / len(y) if oth else 0.0
    LOG(f"| {t} | {len(vc)} | {o:.3f} | {'合并了多个真实地点' if o > 0.05 else '—'} |")
LOG("")
LOG("> 「其他」是把多个真实地点合并成一个类。如果它占比高，")
LOG("> 模型永远猜不到它（因为具体是哪个地点未知），成为**结构性失分**。\n")

# ================================================================ 问题 4
LOG("## 问题 4：逻辑关系表达充分吗？\n")
LOG("### 4a 生活消费 vs 地点消费：现在是怎样的关系\n")
if "月开销" in "".join(d.five.columns) or True:
    spend = d.five["开销"].astype(str)
    LOG("| 月开销档 | 人数 | q38 最常选 | q39 最常选 | q40 最常选 |")
    LOG("|---|---|---|---|---|")
    for lvl in spend.value_counts().index[:5]:
        mask = (spend == lvl).values
        if mask.sum() < 20:
            continue
        s = [f"{lvl}({mask.sum()})"]
        for t in D.TARGETS:
            vc = pd.Series(d.y[t].astype(str).values[mask]).value_counts()
            s.append(f"{vc.index[0]}({vc.iloc[0]/mask.sum():.2f})")
        LOG("| " + " | ".join(s) + " |")
    LOG("")
LOG("> 若各开销档的「最常选」完全相同，说明消费**没有**改变首位选择，")
LOG("> 只在比例上微调 —— 这与队友 REPORT 的结论一致（D2 单变量对照）。\n")

LOG("### 4b 地点消费水平与人有对应关系吗\n")
spend_cols = [c for c in num_cols if "消费" in c]
LOG(f"地点侧消费列 {len(spend_cols)} 个：{', '.join(f'`{c}`' for c in spend_cols)}\n")
if spend_cols:
    LOG("| 地点 | 档位 | " + " | ".join(spend_cols[:4]) + " |")
    LOG("|---|---|" + "---|" * min(4, len(spend_cols)))
    for t in D.TARGETS:
        for _, r in pt[pt["档位"] == t].iterrows():
            vals = " | ".join(f"{r[c]:.0f}" if pd.notna(r[c]) else "—" for c in spend_cols[:4])
            LOG(f"| {r['地点']} | {t} | {vals} |")
    LOG("")

# ================================================================ 问题 5
LOG("## 问题 5：院系该怎么表达？\n")
LOG("### 5a 现状：48 个院系，独热编码\n")
dept = d.five["院系"].astype(str)
vc = dept.value_counts()
LOG(f"- 院系数：**{len(vc)}**")
LOG(f"- 样本数 ≥ 100 的院系：{(vc >= 100).sum()} 个，占总样本 {vc[vc>=100].sum()/len(dept):.1%}")
LOG(f"- 样本数 < 20 的院系：**{(vc < 20).sum()} 个**，占总样本 {vc[vc < 20].sum()/len(dept):.1%}")
LOG("")
LOG("**小院系问题**：这些院系在独热编码下只有极少量样本，模型无法学到有效参数，")
LOG("而它们合并起来占比不小。\n")
LOG("| 样本数区间 | 院系数 | 覆盖人数 | 占比 |")
LOG("|---|---|---|---|")
for lo, hi in [(1000, 10**6), (100, 1000), (50, 100), (20, 50), (0, 20)]:
    m = (vc >= lo) & (vc < hi)
    LOG(f"| {lo}–{hi if hi < 10**6 else '∞'} | {m.sum()} | {vc[m].sum()} | {vc[m].sum()/len(dept):.1%} |")
LOG("")

LOG("### 5b 院系画像：可用于构造「院系距离」的维度\n")
LOG("| 维度 | 构造 | 逻辑 |")
LOG("|---|---|---|")
LOG("| 实习强度 | 实习时长均值 | 专业内容距就业市场的远近 |")
LOG("| 作息 | 学习时长的周中/周末差 | 专业的工作节奏 |")
LOG("| 消费 | 月开销均值 | 专业的收入预期 |")
LOG("| 社交 | 社工时长均值 | 专业的组织性 |")
LOG("| 校外倾向 | 校外自习/锻炼比例 | 专业的空间行为 |")
LOG("")
LOG("每个维度都算出院系间的**距离矩阵**，再用于：① 院系相似度正则 ② 院系嵌入 ③ 小院系向大院系借力\n")

LOG("### 5c 院系在这些维度上的实际差异\n")
SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0, "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}
WD = {"学习": 12, "社工": 13, "休闲": 14, "实习": 15, "其他": 16}
WE = {"学习": 18, "社工": 19, "休闲": 20, "实习": 21, "其他": 22}
cn = sorted(set(list(WD.values()) + list(WE.values())))
rh = pd.read_excel(E.CLEAN, usecols=cn)
cl = rh.columns.tolist()
POS = {c: i for i, c in enumerate(cn)}
prof = pd.DataFrame(index=dept.values)
for a in WD:
    wd = rh[cl[POS[WD[a]]]].astype(str).map(SLOT).fillna(0.0).values
    we = rh[cl[POS[WE[a]]]].astype(str).map(SLOT).fillna(0.0).values
    prof[f"{a}_总"] = wd * 5 + we * 2
    prof[f"{a}_差"] = we - wd
prof["开销_序"] = d.five["开销"].astype(str).map(
    {k: i for i, k in enumerate(sorted(d.five["开销"].astype(str).unique()))}).values
prof["年级_序"] = d.five["年级"].astype(str).map(
    {k: i for i, k in enumerate(sorted(d.five["年级"].astype(str).unique()))}).values

big = vc[vc >= 100].index
g = prof.loc[prof.index.isin(big)].groupby(level=0).mean()
LOG("样本≥100 的院系，在关键维度上的均值：\n")
LOG("| 院系 | 人数 | 实习总(h) | 学习总(h) | 社工总(h) | 休闲总(h) | 开销序 | 年级序 |")
LOG("|---|---|---|---|---|---|---|---|")
for dp in g.index:
    r = g.loc[dp]
    LOG(f"| {dp} | {vc[dp]} | {r['实习_总']:.1f} | {r['学习_总']:.1f} | "
        f"{r['社工_总']:.1f} | {r['休闲_总']:.1f} | {r['开销_序']:.1f} | {r['年级_序']:.1f} |")
LOG("")

LOG("### 5d 院系与目标的交叉：验证「专业内容 → 地点」是否成立\n")
LOG("若成立，不同院系的远档（q40，含望京/国贸等办公区）选择应显著不同。\n")
LOG("| 院系 | 人数 | q40 最偏好 | 占比 | q40 全档总体 |")
LOG("|---|---|---|---|---|")
tot40 = d.y["q40"].astype(str).value_counts(normalize=True)
for dp in big:
    mask = (dept.values == dp)
    if mask.sum() < 50:
        continue
    vc40 = pd.Series(d.y["q40"].astype(str).values[mask]).value_counts(normalize=True)
    LOG(f"| {dp} | {mask.sum()} | {vc40.index[0]} | {vc40.iloc[0]:.3f} | {tot40.get(vc40.index[0], 0):.3f} |")
LOG("")

LOG.save(E.ppath("52_diag.md"))
print("done")
