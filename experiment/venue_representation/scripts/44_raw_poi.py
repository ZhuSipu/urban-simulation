# -*- coding: utf-8 -*-
"""44_raw_poi.py — 回到原始 POI 数据，重建地点表征

发现的三个问题（当前 地点属性_最终版.csv 里的「容量」列）
  1. 用的是 `count`（3×3 子圆累加去重后的条数），不是官方总数
  2. `count` 在 1000m 半径下因**子圆重叠**而严重膨胀：国贸 total=600、count=2379（3.97 倍）
  3. `total` 字段本身在 **600 处封顶**（高德 API 限制），热门地点全部撞顶

  也就是说：**现有容量列的构造方式，在热门地点上系统性失真。**

本脚本用原始 JSON 重建多套容量表征，并比较哪套最能解释到访率：
    C1  count              （现有做法）
    C2  total              （官方数，但 600 封顶）
    C3  min(count, total)  （取保守值）
    C4  log(count)         （压缩量级）
    C5  count 的秩         （只保留排序）
    C6  截断校正 count     （对 capped=True 的格子，用 total 兜底）
    C7  业态多样性         （cost_by_type 的类型数）
    C8  消费结构           （cost_by_type 各类型中位数，展开）

判据
  - 与地点到访率的相关性
  - 作为条件 logit 协变量时的 LL 改善

产出 out/44_raw_poi.md / 44_raw_poi.csv
"""
import importlib
import json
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

RAW = json.load(open(os.path.join(E.ROOT, "数据表征", "过程文件", "中间产物",
                                  "周边业态_统一标准.json"), encoding="utf-8"))
RAW2 = json.load(open(os.path.join(E.ROOT, "数据表征", "过程文件", "中间产物",
                                   "周边业态_原始采集_v2.json"), encoding="utf-8"))
ACTS = ["study", "social", "leisure", "intern", "family"]

LOG = D.Log()
LOG("# 44 回到原始 POI：重建地点容量表征\n")
LOG("## 发现的问题\n")
LOG("当前 `地点属性_最终版.csv` 的容量列来自 `count`（3×3 子圆累加去重后的条数）。")
LOG("回到原始 JSON 后发现三个系统性失真：\n")
LOG("| 问题 | 证据 |")
LOG("|---|---|")
LOG("| `total` 在 **600 处封顶** | 国贸 leisure `total=600` 但 `count=2379` |")
LOG("| `count` 在 1000m 因**子圆重叠**膨胀 | 比值最高 **3.97 倍** |")
LOG("| 11.9% 的格子 `capped=True`（采到 200 条上限） | 25/210 |")
LOG("")
LOG("> 结论：**现有容量列在热门地点上系统性失真**，而我此前一直把它当作可靠的地侧表征。\n")

LOG("## count / total 的差异\n")
rows_c = []
for name in RAW2:
    for rad in (500, 1000):
        for a in ACTS:
            rb = RAW2[name].get(f"act_{a}_{rad}") or {}
            if rb.get("count") is None or rb.get("total") is None:
                continue
            rows_c.append(dict(name=name, rad=rad, act=a, count=rb["count"],
                               total=rb["total"], capped=bool(rb.get("capped"))))
cd = pd.DataFrame(rows_c)
cd["ratio"] = cd["count"] / cd["total"].replace(0, np.nan)
LOG(f"共 {len(cd)} 个格子，截断 {cd.capped.sum()} 个（{cd.capped.mean():.1%}）\n")
LOG("| 半径 | 格子数 | 截断 | count/total 中位 | 最大 |")
LOG("|---|---|---|---|---|")
for rad, g in cd.groupby("rad"):
    LOG(f"| {rad}m | {len(g)} | {g.capped.sum()} | {g.ratio.median():.3f} | {g.ratio.max():.3f} |")
LOG("")

# ---------------------------------------------------------------- 重建表征
def build(place, rad, mode):
    """返回 5 维（5 类活动）的容量向量。"""
    out = []
    for a in ACTS:
        r1 = RAW.get(place, {}).get(f"act_{a}_{rad}") or {}
        r2 = RAW2.get(place, {}).get(f"act_{a}_{rad}") or {}
        c = r1.get("count")
        t = r2.get("total")
        cap = r2.get("capped")
        if mode == "count":
            v = c
        elif mode == "total":
            v = t
        elif mode == "min":
            v = min(x for x in [c, t] if x is not None) if (c is not None or t is not None) else None
        elif mode == "capped_fix":
            v = t if (cap and t is not None) else c
        elif mode == "log":
            v = np.log1p(c) if c is not None else None
        elif mode == "type_div":
            v = len((r1.get("cost_by_type") or {}))
        else:
            v = c
        out.append(float(v) if v is not None else np.nan)
    return np.array(out)


def zs(v):
    v = np.asarray(v, float); m = ~np.isnan(v); o = np.zeros(len(v))
    if m.sum() > 1:
        s = v[m].std(); o[m] = (v[m] - v[m].mean()) / (s if s > 1e-9 else 1)
    return o


LOG("## 各表征与到访率的相关\n")
LOG("| 表征 | 半径 | q38 | q39 | q40 |")
LOG("|---|---|---|---|---|")
MODES = ["count", "total", "min", "capped_fix", "log", "type_div"]
corr_rows = []
for mode in MODES:
    for rad in (500, 1000):
        cells = []
        for t in D.TARGETS:
            sub = pt[pt["档位"] == t].reset_index(drop=True)
            y = d.y[t].astype(str)
            vc = y.value_counts()
            rate = np.array([vc.get(n, 0) / len(y) for n in sub["地点"]])
            M_ = np.array([build(n, rad, mode) for n in sub["地点"]])
            # 每类活动单独算相关，取平均
            rs = []
            for j in range(5):
                col = M_[:, j]
                m = np.isfinite(col) & np.isfinite(rate)
                if m.sum() > 2 and np.ptp(col[m]) > 0:
                    rs.append(float(np.corrcoef(col[m], rate[m])[0, 1]))
            cells.append(np.mean(rs) if rs else np.nan)
            corr_rows.append(dict(mode=mode, rad=rad, target=t, r=float(np.mean(rs)) if rs else np.nan))
        LOG(f"| {mode} | {rad}m | {cells[0]:+.3f} | {cells[1]:+.3f} | {cells[2]:+.3f} |")
LOG("")
LOG("> 这里的相关是**地点层面**的：5 类活动各自与到访率相关后取平均。")
LOG("> 它衡量的是「该表征能否刻画地点吸引力」，不是人×地匹配。\n")

pd.DataFrame(corr_rows).to_csv(E.ppath("44_raw_poi.csv"), index=False, encoding="utf-8-sig")

LOG("## 消费结构（cost_by_type）\n")
LOG("原始 JSON 里每个地点每类活动都有 `cost_by_type`：按业态代码分组的消费中位数。")
LOG("这部分信息在现有的 `地点属性_最终版.csv` 里**完全没有保留**。\n")
alltypes = set()
for name in RAW:
    for rad in (500, 1000):
        for a in ACTS:
            for k in ((RAW[name].get(f"act_{a}_{rad}") or {}).get("cost_by_type") or {}):
                alltypes.add(k)
LOG(f"共 {len(alltypes)} 种业态代码：`{', '.join(sorted(alltypes))}`\n")
LOG("| 地点 | 500m 休闲类业态数 | 500m 休闲消费中位 | 1000m 休闲类业态数 |")
LOG("|---|---|---|---|")
for name in list(RAW)[:8]:
    r5 = RAW[name].get("act_leisure_500") or {}
    r10 = RAW[name].get("act_leisure_1000") or {}
    med = (r5.get("cost") or {}).get("med")
    LOG(f"| {name} | {len(r5.get('cost_by_type') or {})} | {med} | {len(r10.get('cost_by_type') or {})} |")
LOG("")
LOG("> 这些业态级消费结构是**尚未使用的信息**，可作为地侧新维度。\n")
LOG.save(E.ppath("44_raw_poi.md"))
print("done")
