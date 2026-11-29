# -*- coding: utf-8 -*-
"""
年级-年龄 合并可行性分析
------------------------
问题: 背景 pivot 分析前, 判断[年级]与[年龄]是否高度相关、能否合并为一个因素。
方法:
  1) 年级×年龄 列联表; 卡方检验 + Cramér's V;
  2) Theil's U (不确定度系数): U(年级|年龄) / U(年龄|年级) —— 谁能在多大程度上"锁定"谁;
  3) 行/列百分比表: 看映射结构 (哪些格子互相对应, 哪些年龄段横跨多个年级);
  4) 候选合并方案(学段)的效果评估: 合并后还能解释多少年龄信息。
输出: 年级年龄合并分析.md (本目录) + 控制台简报
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

SRC = Path(r"D:\研一 秋\城市模拟推演建模\Data_Out\Raw_Out.xlsx")
OUT = Path(r"D:\研一 秋\城市模拟推演建模\读数据")

GRADE_ORDER = ["大一", "大二", "大三", "大四", "大五",
               "硕士一年级", "硕士二年级", "硕士三年级或以上",
               "博士一年级（含直博）", "博士二年级（含直博）",
               "博士三年级（含直博）", "博士四年级或以上（含直博）", "工程博士"]
AGE_ORDER = ["16岁或以下", "17-18", "19-20", "21-22", "23-24", "24岁以上"]
DuanXUE = {"大一": "本科", "大二": "本科", "大三": "本科", "大四": "本科", "大五": "本科",
           "硕士一年级": "硕士", "硕士二年级": "硕士", "硕士三年级或以上": "硕士",
           "博士一年级（含直博）": "博士", "博士二年级（含直博）": "博士",
           "博士三年级（含直博）": "博士", "博士四年级或以上（含直博）": "博士",
           "工程博士": "博士"}


def H(series: pd.Series) -> float:
    """香农熵"""
    n = series.value_counts().sum()
    return -sum((c / n) * math.log(c / n) for c in series.value_counts() if c > 0)


def theil_u(y: pd.Series, x: pd.Series) -> float:
    """U(y|x): 知道 x 后, y 的不确定度被消除的比例。1=完全锁定, 0=无关"""
    joint = pd.Series(list(zip(x, y)))
    hy, hxy = H(y), H(joint)
    return (H(x) + hy - hxy) / hy


def cramers_v(tab: pd.DataFrame) -> tuple[float, float, int]:
    """Cramér's V 与卡方 p 值"""
    n = tab.values.sum()
    exp = np.outer(tab.sum(1), tab.sum(0)) / n
    chi2 = ((tab.values - exp) ** 2 / exp).sum()
    dof = (tab.shape[0] - 1) * (tab.shape[1] - 1)
    return math.sqrt(chi2 / (n * (min(tab.shape) - 1))), chi2_dist.sf(chi2, dof), dof


def main() -> None:
    df = pd.read_excel(SRC)
    c_age = [c for c in df.columns if c.startswith("2、")][0]
    c_grd = [c for c in df.columns if c.startswith("5、")][0]

    d = df[[c_age, c_grd]].rename(columns={c_age: "年龄", c_grd: "年级"}).copy()
    n_all = len(d)
    d["年级"] = d["年级"].astype(str).str.strip()
    n_skip = int((d["年级"] == "(跳过)").sum())
    d = d[d["年级"] != "(跳过)"].reset_index(drop=True)   # 12 行跳答不参与
    n = len(d)

    # ---- 1. 列联表 ----
    ct = pd.crosstab(d["年级"], d["年龄"]).reindex(index=GRADE_ORDER, columns=AGE_ORDER, fill_value=0)
    rowpct = (ct.div(ct.sum(1), axis=0) * 100).round(1)
    colpct = (ct.div(ct.sum(0), axis=1) * 100).round(1)

    v, p, dof = cramers_v(ct)
    u_grade_given_age = theil_u(d["年级"], d["年龄"])
    u_age_given_grade = theil_u(d["年龄"], d["年级"])

    # ---- 2. 映射纯度: 每个年级取众数年龄, 能覆盖多少 ----
    purity_grade = rowpct.max(axis=1)
    purity_overall = (ct.max(axis=1).sum() / n * 100)

    # ---- 3. 候选合并: 学段 ----
    d["学段"] = d["年级"].map(DuanXUE)
    ct2 = pd.crosstab(d["学段"], d["年龄"]).reindex(columns=AGE_ORDER, fill_value=0)
    v2, p2, dof2 = cramers_v(ct2)
    u_age_given_duan = theil_u(d["年龄"], d["学段"])

    # 年级内部对年龄的分辨力保留率: U(年龄|年级) vs U(年龄|学段)
    retain = u_age_given_duan / u_age_given_grade if u_age_given_grade else float("nan")

    lines = [
        "# 年级-年龄 合并可行性分析",
        f"- 样本: {n_all} 行, 剔除年级(跳过) {n_skip} 行后 n={n}",
        "",
        "## 1. 依赖强度",
        f"| 指标 | 数值 | 含义 |",
        f"|---|---|---|",
        f"| 卡方 p 值 | {p:.2e} (dof={dof}) | 显著相关 |",
        f"| Cramér's V | {v:.3f} | 相关强度 (0~1) |",
        f"| U(年级\\|年龄) | {u_grade_given_age:.3f} | 知道年龄后, 年级不确定度消除比例 |",
        f"| U(年龄\\|年级) | {u_age_given_grade:.3f} | 知道年级后, 年龄不确定度消除比例 |",
        "",
        "## 2. 行百分比表 (每个年级内的年龄构成 %)",
        ct.assign(合计=ct.sum(1)).to_markdown(),
        "",
        rowpct.to_markdown(),
        "",
        f"- 年级→年龄 众数映射的整体覆盖率: **{purity_overall:.1f}%** (若每个年级只用其众数年龄段代表, {100-purity_overall:.1f}% 的人会被归错)",
        purity_grade.rename("众数年龄占比%").to_markdown().replace("|年龄|", "|该年级的众数年龄|"),
        "",
        "## 3. 列百分比表 (每个年龄段内的年级构成 %)",
        colpct.to_markdown(),
        "",
        "## 4. 候选合并方案: 学段(本科/硕士/博士)",
        f"- 学段×年龄 Cramér's V = {v2:.3f} (p={p2:.1e}, dof={dof2})",
        f"- U(年龄\\|学段) = {u_age_given_duan:.3f}  vs  U(年龄\\|年级) = {u_age_given_grade:.3f}  → 合并保留率 {retain:.1%}",
        ct2.assign(合计=ct2.sum(1)).to_markdown(),
    ]
    (OUT / "年级年龄合并分析.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] n={n} (剔除跳答{n_skip}); V={v:.3f}, p={p:.1e}")
    print(f"U(年级|年龄)={u_grade_given_age:.3f}  U(年龄|年级)={u_age_given_grade:.3f}")
    print(f"学段合并: V={v2:.3f}, U(年龄|学段)={u_age_given_duan:.3f}, 保留率={retain:.1%}")
    print(f"众数映射覆盖率={purity_overall:.1f}%")


if __name__ == "__main__":
    main()
