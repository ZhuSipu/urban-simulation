# -*- coding: utf-8 -*-
"""
初探性分布分析：Data_Out/Raw_Out.xlsx（问卷数据，103 列 × ~2633 行）
====================================================
只做“了解分布”，不改数据。全部结果写入文件，控制台只打印摘要。

输出（均在 读数据/ 下）：
  out/numeric_summary.csv     数值列分布摘要（缺失/均值/分位数/偏度/零值占比）
  out/categorical_freq.csv    分类列频数长表（列×取值×频数×占比）
  out/multiselect_freq.csv    多选列（┋分隔）拆分后的选项频数
  out/distribution_report.md  人读报告（逐列一行 + 数据质量检查）
  figs/*.png                  数值列直方图 + 分类列Top条形图（装了 matplotlib 才画）

用法：
  python 读数据/analyze_distribution.py
"""

import html
import os
import re
import sys

import numpy as np
import pandas as pd

# ---------------- 路径 ----------------
BASE = os.path.dirname(os.path.abspath(__file__))          # 读数据/
ROOT = os.path.dirname(BASE)                               # 项目根目录
XLSX = os.path.join(ROOT, "Data_Out", "Raw_Out.xlsx")
OUT = os.path.join(BASE, "out")
FIGS = os.path.join(BASE, "figs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

MULTI_SEP = "┋"                                            # 问卷星多选分隔符
META_COLS = ["序号", "提交答卷时间", "所用时间"]

# ---------------- 读取 ----------------
print("reading xlsx ...")
df = pd.read_excel(XLSX)
n_rows, n_cols = df.shape

# 列名统一为 “Cxxx|原名”，避免重名（数据里有3个重名的“13、在校外线下购买(%)”等）
orig_cols = list(df.columns)
short = [f"C{i+1:03d}" for i in range(n_cols)]
df.columns = [f"{s}|{html.unescape(str(c))}" for s, c in zip(short, orig_cols)]

# 全表清理 HTML 转义
df = df.map(lambda v: html.unescape(v) if isinstance(v, str) else v)

# ---------------- 列类型识别 ----------------
def is_numeric_col(series: pd.Series) -> bool:
    s = series.dropna()
    if len(s) == 0:
        return False
    conv = pd.to_numeric(s.astype(str).str.strip(), errors="coerce")
    return conv.notna().mean() >= 0.95

def is_multiselect_col(series: pd.Series) -> bool:
    s = series.dropna().astype(str)
    if len(s) == 0:
        return False
    return s.str.contains(MULTI_SEP, regex=False).mean() > 0.02

num_cols, cat_cols, multi_cols = [], [], []
for c in df.columns:
    name = c.split("|", 1)[1]
    if name in META_COLS:
        continue
    if is_multiselect_col(df[c]):
        multi_cols.append(c)
    elif is_numeric_col(df[c]):
        num_cols.append(c)
    else:
        cat_cols.append(c)

# ---------------- 数值列摘要 ----------------
rows = []
for c in num_cols:
    s = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce")
    v = s.dropna()
    if len(v) == 0:
        continue
    q1, q2, q3 = v.quantile([0.25, 0.5, 0.75])
    rows.append({
        "col": c, "n": len(v), "missing": int(s.isna().sum()),
        "mean": round(v.mean(), 2), "std": round(v.std(), 2),
        "min": v.min(), "q25": q1, "median": q2, "q75": q3, "max": v.max(),
        "skew": round(float(v.skew()), 2),
        "zero_pct": round(float((v == 0).mean() * 100), 1),
        "n_unique": int(v.nunique()),
    })
num_sum = pd.DataFrame(rows)
num_sum.to_csv(os.path.join(OUT, "numeric_summary.csv"), index=False, encoding="utf-8-sig")

# ---------------- 分类列频数 ----------------
freq_rows = []
for c in cat_cols:
    s = df[c].astype("object")
    n_valid = s.notna().sum()
    vc = s.value_counts(dropna=True)
    for val, cnt in vc.items():
        freq_rows.append({"col": c, "value": str(val), "count": int(cnt),
                          "pct": round(cnt / n_valid * 100, 1)})
cat_freq = pd.DataFrame(freq_rows)
cat_freq.to_csv(os.path.join(OUT, "categorical_freq.csv"), index=False, encoding="utf-8-sig")

# ---------------- 多选列拆分频数 ----------------
ms_rows = []
for c in multi_cols:
    s = df[c].dropna().astype(str)
    exploded = s.str.split(MULTI_SEP).explode().str.strip()
    exploded = exploded[exploded != ""]
    vc = exploded.value_counts()
    for val, cnt in vc.items():
        ms_rows.append({"col": c, "option": val, "count": int(cnt),
                        "pct_of_resp": round(cnt / len(s) * 100, 1)})
ms_freq = pd.DataFrame(ms_rows)
ms_freq.to_csv(os.path.join(OUT, "multiselect_freq.csv"), index=False, encoding="utf-8-sig")

# ---------------- 数据质量检查 ----------------
dq = []
t = pd.to_datetime(df[[c for c in df.columns if c.endswith("|提交答卷时间")][0]], errors="coerce")
dq.append(f"- 提交时间范围：{t.min()} ~ {t.max()}；按日答卷数中位数 {int(t.dt.date.value_counts().median())}，峰值日 {t.dt.date.value_counts().idxmax()}（{t.dt.date.value_counts().max()} 份）")

dur = pd.to_numeric(df[[c for c in df.columns if c.endswith("|所用时间")][0]], errors="coerce")
dq.append(f"- 答题用时（秒）：min={dur.min():.0f}，median={dur.median():.0f}，max={dur.max():.0f}；"
          f"<60s 的 {int((dur<60).sum())} 份，>3600s 的 {int((dur>3600).sum())} 份（过快/过慢需留意）")

dup_full = int(df.duplicated().sum())
dq.append(f"- 完全重复行：{dup_full} 行")

seq = pd.to_numeric(df[[c for c in df.columns if c.endswith("|序号")][0]], errors="coerce")
dq.append(f"- 序号：{int(seq.min())} ~ {int(seq.max())}，重复 {int(seq.duplicated().sum())} 个，缺失 {int(seq.isna().sum())} 个")

# 百分比构成列：13/14/15/16 题各组之和应为 100（固定为 C026~C034）
pct_groups = [
    ("13购日用品 线上/校内/校外", [26, 27, 28]),
    ("14就医 校内/校外", [29, 30]),
    ("15自习 校内/校外", [31, 32]),
    ("16锻炼 校内/校外", [33, 34]),
]
for label, idxs in pct_groups:
    s = df.iloc[:, [i - 1 for i in idxs]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    bad = int(((s - 100).abs() > 1).sum())
    dq.append(f"- 构成和校验[{label}]：偏离100超过±1 的 {bad} 行（{bad / n_rows * 100:.1f}%）")

# 缺失情况
miss = df.isna().mean().sort_values(ascending=False)
miss_cols = miss[miss > 0.05]
msg = f"- 缺失>5%的列：{len(miss_cols)} 个"
if len(miss_cols) > 0:
    msg += "：" + "、".join(c.split("|")[0] for c in miss_cols.index[:20])
dq.append(msg)

# ---------------- 逐列一行（人读报告） ----------------
def one_line_num(r):
    return (f"| {r['col'].split('|')[0]} | 数值 | 缺{r['missing']} | 均值{r['mean']}±{r['std']} "
            f"| 中位{r['median']} [{r['min']}~{r['max']}] | 偏度{r['skew']} | 0值{r['zero_pct']}% |")

def one_line_cat(c):
    s = df[c]
    n_valid = s.notna().sum()
    vc = s.value_counts().head(3)
    tops = "，".join(f"{v}({cnt/n_valid*100:.0f}%)" for v, cnt in vc.items())
    return f"| {c.split('|')[0]} | 分类 | 缺{n_rows-n_valid} | {s.nunique()}类 | top3: {tops} |"

report = []
report.append(f"# Raw_Out.xlsx 分布初探报告\n")
report.append(f"- 数据量：{n_rows} 行 × {n_cols} 列")
report.append(f"- 列类型：数值 {len(num_cols)}，分类 {len(cat_cols)}，多选 {len(multi_cols)}，元信息 3")
report.append(f"- 列编号 C001~C{len(orig_cols):03d} 对应原始列顺序（详见 out/*.csv）\n")
report.append("## 一、数据质量\n")
report.extend(dq)
report.append("\n## 二、数值列分布\n")
report.append("| 列 | 类型 | 缺失 | 均值±sd | 中位[范围] | 偏度 | 0值 |")
report.append("|---|---|---|---|---|---|---|")
for _, r in num_sum.iterrows():
    report.append(one_line_num(r))
report.append("\n## 三、分类列分布（仅 top3）\n")
report.append("| 列 | 类型 | 缺失 | 类数 | top3(占比) |")
report.append("|---|---|---|---|---|")
for c in cat_cols:
    report.append(one_line_cat(c))
report.append("\n## 四、多选题（┋拆分后选项频次 top8/题）\n")
for c in multi_cols:
    sub = ms_freq[ms_freq["col"] == c].head(8)
    items = "，".join(f"{r['option']}({r['pct_of_resp']}%)" for _, r in sub.iterrows())
    report.append(f"- {c.split('|')[0]}|{c.split('|')[1][:30]}：{items}")

with open(os.path.join(OUT, "distribution_report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(report))

# ---------------- 画图（可选） ----------------
n_figs = 0
try:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt

    def safe_name(c):
        return c.split("|")[0] + "_" + re.sub(r'[\\/:*?"<>|\s]+', "_", c.split("|", 1)[1])[:40]

    # 数值列直方图
    for c in num_cols:
        if c.split("|")[1] in META_COLS:
            continue
        s = pd.to_numeric(df[c].astype(str).str.strip(), errors="coerce").dropna()
        if s.nunique() < 3:
            continue
        fig, ax = plt.subplots(figsize=(5, 3))
        bins = min(40, max(10, s.nunique()))
        ax.hist(s, bins=bins, color="#4c72b0", edgecolor="white")
        ax.set_title(c.split("|")[1][:45], fontsize=9)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"num_{safe_name(c)}.png"), dpi=110)
        plt.close(fig)
        n_figs += 1

    # 分类列 top10 条形图（类数<=40 的列才画，防止爆炸）
    for c in cat_cols:
        vc = df[c].value_counts()
        if not (2 <= len(vc) <= 40):
            continue
        fig, ax = plt.subplots(figsize=(5, 3))
        vc.head(10)[::-1].plot.barh(ax=ax, color="#55a868")
        ax.set_title(c.split("|")[1][:45], fontsize=9)
        ax.tick_params(labelsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"cat_{safe_name(c)}.png"), dpi=110)
        plt.close(fig)
        n_figs += 1
    print(f"figures saved: {n_figs} -> {FIGS}")
except ImportError:
    print("matplotlib 不可用，跳过画图（CSV/MD 报告已生成）")

print(f"done. rows={n_rows}, cols={n_cols}, numeric={len(num_cols)}, "
      f"categorical={len(cat_cols)}, multiselect={len(multi_cols)}")
print("report ->", os.path.join(OUT, "distribution_report.md"))
