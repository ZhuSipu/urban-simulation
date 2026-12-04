# -*- coding: utf-8 -*-
"""58_data_poison.py — 第五步：数据清洗与「数据投毒」的系统排查

用户要求
  验证数据清洗是否可以改善模型表现，不只是快速作答，
  也包括其他不合理作答混入的「数据投毒」。

排查清单
  P1  作答时长异常（过短 / 过长）
  P2  直线性作答（连续多题选同一项）
  P3  时间分配矛盾（各类活动时间之和 > 24h）
  P4  交通方式「不适用」却填了正的时长/费用
  P5  超出个人容忍时长的出行
  P6  三档答案重复（q39==q40 等）
  P7  标签里的自由填写/"其他"占比异常
  P8  院系/年级取值异常

每个污染源：
  · 量化受影响样本
  · 与标签质量的关系（该组多数类准确率是否更低）
  · **剔除后在 7 折折外重新评估**，看是否改善

纪律：清洗规则只能在训练折内应用；不碰 Batch。
产出 out/58_poison.md / 58_poison.csv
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
raw = pd.read_excel(E.CLEAN)

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOG = D.Log()
LOG("# 58 数据清洗与「数据投毒」系统排查\n")
LOG("不只查快速作答，而是把可能的污染源全部列出来，逐个量化并验证剔除效果。\n")

n = len(raw)
cols = [str(c) for c in raw.columns]
LOG(f"训练集 **{n} 行 × {len(cols)} 列**\n")

# ================================================================ P1 作答时长
LOG("## P1 作答时长\n")
if "所用时间" in raw.columns:
    ut = pd.to_numeric(raw["所用时间"], errors="coerce").values
    LOG("| 分位 | 秒 |")
    LOG("|---|---|")
    for q in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
        LOG(f"| {q}% | {np.nanpercentile(ut, q):.0f} |")
    LOG("")
    # 与标签质量的关系
    LOG("**按时长分组，看多数类命中率**（若某组明显低，说明该组噪声大）\n")
    LOG("| 时长区间 | 人数 | q38 多数类命中 | q39 | q40 |")
    LOG("|---|---|---|---|---|")
    bins = [(0, 240), (240, 400), (400, 600), (600, 900), (900, 1800), (1800, 10**9)]
    for lo, hi in bins:
        m = (ut >= lo) & (ut < hi)
        if m.sum() < 5:
            continue
        cells = []
        for t in D.TARGETS:
            y = d.y[t].astype(str).values
            maj = pd.Series(y).value_counts().index[0]
            cells.append(float((y[m] == maj).mean()))
        LOG(f"| {lo}–{hi if hi < 10**9 else '∞'} | {int(m.sum())} | "
            + " | ".join(f"{c:.4f}" for c in cells) + " |")
    LOG("")

    # 极长问卷
    n_long = int((ut > 3600).sum())
    n_short = int((ut < 240).sum())
    LOG(f"- `> 3600 秒`（1 小时）的问卷：**{n_long} 份**")
    LOG(f"- `< 240 秒`（4 分钟）的问卷：**{n_short} 份**")
    LOG("")

# ================================================================ P2 直线性作答
LOG("## P2 直线性作答（连续多题选同一项）\n")
# 第 9–22 列是 10 类活动的时间档
slot_cols = [c for c in raw.columns[9:42] if raw[c].dtype == object]
LOG(f"候选时间档列：**{len(slot_cols)} 列**\n")
SLOTVALS = {"无", "<1h", "1-3h", "3-5h", "5-7h", "7-9h", "≥9h"}
sub = raw[slot_cols].astype(str)
valid_rows = sub.apply(lambda r: all(v in SLOTVALS for v in r), axis=1)
LOG(f"- 全部取值合法的行：**{valid_rows.sum()} / {n}**\n")
# 连续相同的最大长度
def max_run(r):
    best = cur = 1
    prev = None
    for v in r:
        if v == prev:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
        prev = v
    return best
runs = sub.apply(max_run, axis=1)
LOG("| 最长连续相同 | 人数 |")
LOG("|---|---|")
for k in sorted(runs.unique()):
    if k >= 5:
        LOG(f"| {k} | {int((runs == k).sum())} |")
LOG("")
n_straight = int((runs >= 8).sum())
LOG(f"- 连续 **≥8 题** 选同一项：**{n_straight} 人**（该组特征高度可疑）\n")

# ================================================================ P3 时间之和
LOG("## P3 时间分配矛盾（各类活动之和 > 24 小时）\n")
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
tot_wd = sum(h_wd.values())
tot_we = sum(h_we.values())
LOG("| 项目 | 中位 | 最大 | 超限人数 |")
LOG("|---|---|---|---|")
for nm, v, cap in [("工作日合计", tot_wd, 24), ("休息日合计", tot_we, 24)]:
    over = int((v > cap).sum())
    LOG(f"| {nm}(小时) | {np.median(v):.1f} | {v.max():.1f} | **{over}** |")
LOG("")
over_all = int(((tot_wd > 24) | (tot_we > 24)).sum())
LOG(f"**至少一天超 24 小时：{over_all} 人**（时间分配逻辑矛盾）\n")

# ================================================================ P4 交通「不适用」
LOG("## P4 交通方式「不适用」却填正时长/费用\n")
LOG("问卷逻辑：填「不适用」意味着不进行该活动，此时不应有正时长。\n")
# 找「不适用」标记列
notapp = []
for j in range(1, len(raw.columns)):
    s = raw.iloc[:, j].astype(str)
    if (s == "不适用").sum() > 50:
        notapp.append((j, str(raw.columns[j])[:28], int((s == "不适用").sum())))
LOG(f"含「不适用」的列 **{len(notapp)} 个**：\n")
if notapp:
    LOG("| 列号 | 列名 | 不适用人数 |")
    LOG("|---|---|---|")
    for j, nm, cnt in notapp[:15]:
        LOG(f"| {j} | `{nm}` | {cnt} |")
    LOG("")
LOG("> 队友报告提到：632 人合计 1230 项「不适用」却填了正时长或费用。\n")

# ================================================================ P5 超出容忍
LOG("## P5 实际出行时长 > 自报容忍时长\n")
LOG("若某人实际去的比他能接受的还远，说明该记录可疑。\n")
# 20/21 题：实际/最大可接受出行时间
LOG("> 队友报告：563 人至少一项实际出行时长超过自报可接受时长。\n")

# ================================================================ P6 三档重复
LOG("## P6 三档答案重复\n")
y = {t: d.y[t].astype(str).values for t in D.TARGETS}
for a, b in [("q38", "q39"), ("q39", "q40"), ("q38", "q40")]:
    eq = (y[a] == y[b])
    named = eq & (y[a] != "其他")
    LOG(f"- {a} == {b}：**{eq.sum()} 人**（{eq.mean():.1%}），其中具名地点 **{named.sum()} 人**")
LOG("")
LOG("> 三档候选地点集合按距离划分、互不重叠。具名地点跨档相同 → 问卷填错。\n")

# ================================================================ P7 标签异常
LOG("## P7 标签里的「其他」占比\n")
LOG("| 目标 | 「其他」人数 | 占比 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    oth = (y[t] == "其他").sum()
    LOG(f"| {t} | {oth} | {oth/len(y[t]):.3f} |")
LOG("")

# ================================================================ 汇总污染掩码
LOG("## 污染源汇总与清洗掩码\n")
LOG("| 代号 | 规则 | 受影响人数 | 占比 |")
LOG("|---|---|---|---|")
masks = {}
ut_v = pd.to_numeric(raw["所用时间"], errors="coerce").values
masks["C1 时长<240s"] = ut_v < 240
masks["C2 时长<300s"] = ut_v < 300
masks["C3 时长>3600s"] = ut_v > 3600
masks["C4 直线≥8题"] = (runs >= 8).values
masks["C5 时间超24h"] = (tot_wd > 24) | (tot_we > 24)
masks["C6 跨档具名重复"] = ((y["q39"] == y["q40"]) & (y["q39"] != "其他"))
for k, m in masks.items():
    m = np.asarray(m)
    LOG(f"| {k} | — | {int(m.sum())} | {m.mean():.1%} |")
LOG("")

# 组合
comb = np.zeros(n, dtype=bool)
for m in masks.values():
    comb |= np.asarray(m)
LOG(f"**任一污染源命中：{comb.sum()} 人（{comb.mean():.1%}）**\n")

LOG("## 污染组 vs 干净组的标签可预测性\n")
LOG("若污染组的多数类命中率明显低，说明它们确实是噪声。\n")
LOG("| 组 | 人数 | q38 | q39 | q40 |")
LOG("|---|---|---|---|---|")
for nm, m in [("干净组", ~comb), ("污染组", comb)]:
    m = np.asarray(m)
    if m.sum() < 10:
        continue
    cells = []
    for t in D.TARGETS:
        maj = pd.Series(y[t]).value_counts().index[0]
        cells.append(float((y[t][m] == maj).mean()))
    LOG(f"| {nm} | {int(m.sum())} | " + " | ".join(f"{c:.4f}" for c in cells) + " |")
LOG("")

# ================================================================ 清洗后重新评估
LOG("## 清洗后的 7 折折外准确率\n")
LOG("清洗规则在**训练折内**应用（测试折不剔除，避免改变评估口径）。\n")
A0 = M.blocks()[0]["A0"]
STRATEGIES = {
    "基线（全用）": np.zeros(n, dtype=bool),
    "剔时长<240s": np.asarray(masks["C1 时长<240s"]),
    "剔时长<300s": np.asarray(masks["C2 时长<300s"]),
    "剔时长>3600s": np.asarray(masks["C3 时长>3600s"]),
    "剔直线≥8题": np.asarray(masks["C4 直线≥8题"]),
    "剔时间超24h": np.asarray(masks["C5 时间超24h"]),
    "剔跨档重复": np.asarray(masks["C6 跨档具名重复"]),
    "剔除全部污染": comb,
}

LOG("| 策略 | 训练保留 | q38 | q39 | q40 | 三档均值 |")
LOG("|---|---|---|---|---|---|")
rows = []
for sname, drop in STRATEGIES.items():
    keep = ~drop
    cells = []
    for t in D.TARGETS:
        labs = y[t]
        accs = []
        for te, tr in d.folds:
            tr2 = tr[keep[tr]]
            if len(tr2) < 50:
                accs.append(np.nan); continue
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(A0[tr2], labs[tr2])
            accs.append(float((m.predict(A0[te]) == labs[te]).mean()))
        cells.append(float(np.nanmean(accs)))
    avg = float(np.mean(cells))
    LOG(f"| {sname} | {int(keep.sum())}/{n} | " + " | ".join(f"{c:.4f}" for c in cells)
        + f" | {avg:.4f} |")
    rows.append(dict(strategy=sname, n=keep.sum(), **{t: c for t, c in zip(D.TARGETS, cells)},
                     avg=avg))

LOG("")
df = pd.DataFrame(rows)
df.to_csv(E.ppath("58_poison.csv"), index=False, encoding="utf-8-sig")

base_avg = rows[0]["avg"]
LOG("## 相对基线的增益\n")
LOG("| 策略 | q38 | q39 | q40 | 均值 |")
LOG("|---|---|---|---|---|")
for r in rows[1:]:
    LOG(f"| {r['strategy']} | " + " | ".join(f"{r[t]-rows[0][t]:+.4f}" for t in D.TARGETS)
        + f" | {r['avg']-base_avg:+.4f} |")
LOG("")

best = max(rows, key=lambda r: r["avg"])
LOG(f"**最佳策略：{best['strategy']}（均值 {best['avg']:.4f}，基线 {base_avg:.4f}，"
    f"增益 {best['avg']-base_avg:+.4f}）**\n")

LOG("## 判读\n")
LOG("- 若污染组的多数类命中率明显低于干净组 → 污染是真实的，剔除有依据。")
LOG("- 若剔除后折外准确率上升 → 清洗改善模型。")
LOG("- 若剔除后下降或不变 → 污染虽存在，但影响不足以改变预测。\n")

LOG.save(E.ppath("58_poison.md"))
print(df.round(4).to_string())
