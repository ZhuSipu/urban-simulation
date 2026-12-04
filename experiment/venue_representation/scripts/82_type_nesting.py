# -*- coding: utf-8 -*-
"""82_type_nesting.py — 类型分层：先看结构，再建嵌套 logit

核心问题（用户指出）
  奥森/香山（公园锻炼）与凯德Mall（约饭）、南锣鼓巷什刹海（逛）
  根本不是一类地方。想锻炼的人不会去凯德Mall，想约饭的不会去奥森。
  现有模型让它们共享同一组 ASC，等于强迫模型预测「活动目的」而非「地点选择」。

本脚本
  T1  按高德分类给 23 个地点分语义类型
  T2  各档的类型分布 —— 关键：nest 里只有一个候选就无法学
  T3  选择行为检验：不同人的选择是否在类型上显著不同
      如果不是，说明类型维度上没有个体差异，嵌套也救不了
  T4  单层 vs 两层（类型 ASC）对比
产出 out/82_type.md
"""
import importlib
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats as st

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_models as M
import data as D

E = importlib.import_module("00_env")
d = M.D_()

LOG = D.Log()
LOG("# 类型分层\n")

OLD = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\数据表征\数据\地点属性_最终版.csv")
V = pd.read_csv(r"D:\研一 秋\城市模拟推演建模\北京五环数据\03_输出结果\地点属性_地点表征补充_最终版.csv")

# ----------------------------------------------------------------
# T1 语义类型（按高德分类 + 人工校正）
# ----------------------------------------------------------------
def sem_type(name, gd):
    gd = str(gd)
    if "学校" in gd or "高等院校" in gd:
        return "校园"
    if "公园" in gd:
        return "公园"          # 奥森/香山/什刹海 —— 户外、锻炼
    if "风景名胜" in gd:
        return "景区街区"      # 圆明园/南锣鼓巷/故宫 —— 观光、逛
    if "购物" in gd:
        return "商场"          # 吃饭购物
    if "地铁站" in gd:
        return "交通枢纽"
    if "写字楼" in gd or "商务" in gd:
        return "商务办公"
    return "其他"

OLD["语义类型"] = [sem_type(r["地点"], r["高德分类"]) for _, r in OLD.iterrows()]
TYPE_OF = dict(zip(OLD["地点"], OLD["语义类型"]))

LOG("## T1 语义类型\n")
LOG("| 地点 | 高德分类 | 语义类型 |")
LOG("|---|---|---|")
for _, r in OLD.iterrows():
    LOG(f"| {r['地点']} | {r['高德分类']} | **{r['语义类型']}** |")
LOG("")

# ----------------------------------------------------------------
# T2 各档类型分布
# ----------------------------------------------------------------
LOG("## T2 各档的候选类型分布\n")
for t in D.TARGETS:
    LOG(f"### {t}\n")
    sub = V[V["档位"] == t][["地点"]].copy()
    sub["语义类型"] = sub["地点"].map(TYPE_OF)
    labs = d.y[t].astype(str).values
    sub["选择人数"] = sub["地点"].map(pd.Series(labs).value_counts()).fillna(0).astype(int)
    LOG("| 地点 | 类型 | 选择人数 |")
    LOG("|---|---|---|")
    for _, r in sub.iterrows():
        LOG(f"| {r['地点']} | {r['语义类型']} | {r['选择人数']} |")
    LOG("")
    LOG("按类型汇总：\n")
    LOG("| 类型 | 候选数 | 选择人数 | 份额 |")
    LOG("|---|---|---|---|")
    g = sub.groupby("语义类型").agg(n=("地点", "size"), cnt=("选择人数", "sum"))
    g["share"] = g["cnt"] / g["cnt"].sum()
    for k, r in g.sort_values("cnt", ascending=False).iterrows():
        LOG(f"| {k} | {r['n']} | {r['cnt']} | {r['share']:.3f} |")
    LOG("")

# ----------------------------------------------------------------
# T3 类型维度上有没有个体差异
# ----------------------------------------------------------------
LOG("## T3 类型维度上有没有个体差异\n")
LOG("如果不同人选的类型是不同的，类型就是有信息的分层维度。")
LOG("如果所有人都按同一个比例选类型，类型只是常数，嵌套无效。\n")

ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
       "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
spend = d.five["开销"].astype(str).map(ORD).fillna(2.0).values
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
PERS = pd.DataFrame({
    "开销": spend,
    "实习": h_wd["实习"] * 5 + h_we["实习"] * 2,
    "学习": h_wd["学习"] * 5 + h_we["学习"] * 2,
    "休闲": h_wd["休闲"] * 5 + h_we["休闲"] * 2,
    "社工": h_wd["社工"] * 5 + h_we["社工"] * 2,
})

LOG("| 档 | 类型数 | 卡方 | p | Cramér's V | 判定 |")
LOG("|---|---|---|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    ty = np.array([TYPE_OF.get(v, "未知") for v in labs])
    ok = ty != "未知"
    LOG(f"| {t} | {len(np.unique(ty[ok]))} | — | — | — | 见下 |")
LOG("")

LOG("### 各人变量与「选择类型」的关系\n")
LOG("| 档 | 人变量 | 统计量 | p | 说明 |")
LOG("|---|---|---|---|---|")
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    ty = np.array([TYPE_OF.get(v, "未知") for v in labs])
    for pn in PERS.columns:
        v = PERS[pn].values
        cats = sorted(set(ty))
        if len(cats) < 2:
            continue
        groups = [v[ty == c] for c in cats]
        if any(len(g) < 3 for g in groups):
            continue
        F, p = st.f_oneway(*groups)
        LOG(f"| {t} | {pn} | F={F:.3f} | {p:.4f} | "
            + ("**显著**" if p < 0.05 else "不显著") + " |")
LOG("")

LOG.save(E.ppath("82_type.md"))
print("done")
