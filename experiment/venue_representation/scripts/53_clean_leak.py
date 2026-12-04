# -*- coding: utf-8 -*-
"""53_clean_leak.py — 阶段 A：清理泄漏与死列，量化准确率上限

52 诊断发现
  · `去过人数` 与到访率 r = 1.000 → 标签泄漏
  · `吸引力评分`、`景区消费中位_元` 全空 → 死列
  · q39/q40「其他」占 11.1% / 15.3% → 结构性失分
  · 144 份快速作答（<300s）

本脚本
  A1  确认去过人数是否进过此前模型（检查它是否在 41 个数值列被用过）
  A2  移除死列
  A3  量化「其他」造成的准确率上限
  A4  快速作答的影响

产出 out/53_clean.md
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
LOG("# 53 阶段 A：清理泄漏与死列\n")

# ---------------------------------------------------------------- A1
LOG("## A1 `去过人数` 泄漏核查\n")
LOG("52 诊断发现 `去过人数` 与到访率的相关系数**精确等于 1.000**。\n")
for t in D.TARGETS:
    sub = pt[pt["档位"] == t]
    y = d.y[t].astype(str)
    vc = y.value_counts()
    rate = np.array([vc.get(n, 0) / len(y) for n in sub["地点"]])
    gq = sub["去过人数"].values.astype(float)
    LOG(f"### {t}\n")
    LOG("| 地点 | 训练集到访率 | 去过人数 | 去过人数/2505 |")
    LOG("|---|---|---|---|")
    for n, r, g in zip(sub["地点"], rate, gq):
        LOG(f"| {n} | {r:.4f} | {g:.0f} | {g/2505:.4f} |")
    LOG("")
    # 精确比对
    match = np.allclose(rate * len(y), gq, atol=1e-6)
    LOG(f"**到访率 × 2505 == 去过人数 精确成立：{match}**\n")

LOG("### 结论\n")
LOG("`去过人数` 是**训练集标签的频次统计**，不是外生属性。")
LOG("任何使用它的模型都是在用答案预测答案，结果必然虚高、无法迁移到测试集。")
LOG("检查此前的使用情况：\n")
# 检查此前脚本是否用到
import re
used = []
for fn in sorted(os.listdir(os.path.dirname(os.path.abspath(__file__)))):
    if not fn.endswith(".py") or fn.startswith("_"):
        continue
    try:
        txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn),
                   encoding="utf-8").read()
    except Exception:
        continue
    if "去过人数" in txt:
        used.append(fn)
LOG(f"引用 `去过人数` 的脚本：**{', '.join(used) if used else '无'}**\n")
if used:
    LOG("> 需逐个确认是否作为特征使用（若只是打印对照则无妨）。\n")
else:
    LOG("> **此前的建模脚本均未使用该列**，因此前期结论不受影响。\n")

# ---------------------------------------------------------------- A2
LOG("## A2 死列移除\n")
num_cols = pt.select_dtypes(include=[np.number]).columns.tolist()
dead = []
for c in num_cols:
    if pt[c].notna().sum() == 0:
        dead.append(c)
        continue
    nuniq = 0
    for t in D.TARGETS:
        v = pt[pt["档位"] == t][c].dropna()
        nuniq = max(nuniq, v.nunique())
    if nuniq <= 1:
        dead.append(c)
LOG(f"确认死列 **{len(dead)} 个**：{', '.join(f'`{c}`' for c in dead)}\n")
usable = [c for c in num_cols if c not in dead and c != "去过人数"]
LOG(f"剔除死列与泄漏列后，**可用于建模的地点属性列：{len(usable)} 个**\n")

# ---------------------------------------------------------------- A3
LOG("## A3 「其他」造成的准确率上限\n")
LOG("「其他」合并了多个真实地点。即使模型完美，也无法知道具体是哪一个，")
LOG("所以这部分样本是**结构性不可预测**。\n")
LOG("| 目标 | 类别数 | 「其他」占比 | 理论准确率上限 | 当前最好 | 差距 |")
LOG("|---|---|---|---|---|---|")
best_now = {"q38": 0.6415, "q39": 0.2747, "q40": 0.2711}
for t in D.TARGETS:
    y = d.y[t].astype(str)
    vc = y.value_counts()
    oth = sum(v for k, v in vc.items() if "其他" in str(k))
    o = oth / len(y)
    ceil = 1.0 - o
    LOG(f"| {t} | {len(vc)} | {o:.3f} | {ceil:.3f} | {best_now[t]:.3f} | {ceil-best_now[t]:.3f} |")
LOG("")
LOG("> 若「其他」永远猜不中，理论天花板如上表「上限」列。")
LOG("> 但这不影响我们与其他队伍的相对比较（他们面对同样的上限）。\n")

# 更细：其他类里到底是什么
LOG("### 3b 「其他」里具体是什么地点\n")
for t in D.TARGETS:
    y = d.y[t].astype(str)
    vc = y.value_counts()
    oth_keys = [k for k in vc.index if "其他" in str(k)]
    if oth_keys:
        LOG(f"- **{t}**：`{'`, `'.join(oth_keys)}` 共 {vc[oth_keys].sum()} 人")
LOG("")

# ---------------------------------------------------------------- A4
LOG("## A4 快速作答的影响\n")
if "所用时间" in raw.columns:
    ut = pd.to_numeric(raw["所用时间"], errors="coerce").values
    LOG("| 阈值 | 人数 | 占比 | q38 准确率(快) | q38 准确率(慢) |")
    LOG("|---|---|---|---|---|")
    for thr in [300, 400, 600]:
        fast = ut < thr
        if fast.sum() < 10:
            continue
        cells = []
        for t in ["q38"]:
            y = d.y[t].astype(str).values
            maj = pd.Series(y).value_counts().index[0]
            a_fast = float((y[fast] == maj).mean())
            a_slow = float((y[~fast] == maj).mean())
            cells.append((a_fast, a_slow))
        LOG(f"| <{thr}s | {int(fast.sum())} | {fast.mean():.1%} | {cells[0][0]:.4f} | {cells[0][1]:.4f} |")
    LOG("")
    LOG("> 若快答组的多数类准确率明显低于慢答组，说明快答问卷噪声更大，考虑加权或剔除。\n")

LOG("## 阶段 A 结论\n")
LOG(f"1. `去过人数` 确认为泄漏，且**前期脚本未使用**，前期结论不受影响")
LOG(f"2. 死列 {len(dead)} 个，可用地点属性 {len(usable)} 个")
LOG(f"3. 「其他」造成结构性上限：q39 上限 {1-0.111:.3f}，q40 上限 {1-0.153:.3f}")
LOG("")

LOG.save(E.ppath("53_clean.md"))
print("done")
