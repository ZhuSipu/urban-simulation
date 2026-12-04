# -*- coding: utf-8 -*-
"""51_unused_features.py — 补齐逻辑漏洞：我们从未用过的特征在 7 折上有没有用

问题
  前面所有「个体特征无效」的结论，全部只在 A0（五因素 76 维）上成立。
  但我们最开始就丢弃了问卷的前 37 列（居住地、交通、作息、校外比例…）。
  队友的 REPORT 里居住地单变量 √V = 0.275，是五因素里最强的院系（0.156）的 1.8 倍。
  **我们从未验证过。**

  这是逻辑漏洞：结论「无效」只对 A0 成立，不对「全部合法个体特征」成立。

口径
  严格 7 折结构化折。所有特征只用训练折拟合，测试折预测。
  不使用任何 Batch 数据（Batch1/Batch2 一律不碰），避免过拟合测试集。

特征块
  A0     五因素 one-hot（76 维）—— 我们一直用的
  A1     A0 + 居住地 one-hot
  A2     A0 + 居住地 + 交通工具 + 共享单车
  A3     A2 + 工作日/休息日 10 类活动时长（小时）
  A4     A3 + 校外/校内比例（日用品/就医/自习/锻炼，共 8 列）
  A5     A4 + 17 题活动时长 + 18 题消费 + 19 题交通方式 + 20/21 题出行时间
  AFULL  前 37 列全展开（对应队友 A5_full）

判据
  折外准确率 vs 多数类。逐折报告，符号检验。

产出 out/51_unused.md / 51_unused.csv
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

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

LOG = D.Log()
LOG("# 51 补齐逻辑漏洞：我们从未用过的特征\n")
LOG("## 问题\n")
LOG("前面所有「个体特征无效」的结论，**全部只在 A0（五因素 76 维）上成立**。")
LOG("但我们从最开始就丢弃了问卷前 37 列（居住地、交通、作息、校外比例…）。")
LOG("队友 REPORT 里居住地单变量 √V = 0.275，是五因素最强院系（0.156）的 1.8 倍，")
LOG("**我们从未验证过**。")
LOG("")
LOG("这是逻辑漏洞：「无效」只对 A0 成立，不对「全部合法个体特征」成立。\n")
LOG("## 口径\n")
LOG("- 严格 7 折结构化折，训练折拟合、测试折预测")
LOG("- **不使用任何 Batch 数据**（避免对测试集过拟合）")
LOG("- 所有特征只用训练折拟合的统计量（缺失填补）\n")

# ---------------------------------------------------------------- 读全量个体特征
raw = pd.read_excel(E.CLEAN)
LOG(f"训练集列数：{len(raw.columns)}，行数：{len(raw)}")

# 前 37 列 = 0..36（不含标签），对应问卷第 1–21 题
FEAT_COLS = list(range(0, 37))
LOG(f"可用个体特征列：{len(FEAT_COLS)} 列（第 0–36 列）\n")

LOG("## 列清单\n")
LOG("| 列号 | 原列名 |")
LOG("|---|---|")
for j in FEAT_COLS:
    nm = str(raw.columns[j])
    LOG(f"| {j} | {nm[:50]} |")
LOG("")

names = [str(raw.columns[j]) for j in FEAT_COLS]


def is_continuous(nm):
    """判断是否数值列（时段/比例/时长类）。"""
    keys = ["—", "(%", "比例", "时间", "消费", "额度", "年级", "年龄", "开销"]
    return any(k in nm for k in ["(%)", "时长", "时间是", "消费额度", "活动时间"])


# 构建分块
def block(cols_idx, onehot=True):
    """把指定列展开成矩阵。名义变量 one-hot，数值列原值。"""
    parts = []
    subs = [[]]
    cnt = [0]
    for j in cols_idx:
        nm = names[FEAT_COLS.index(j)] if j in FEAT_COLS else str(raw.columns[j])
        s = raw.iloc[:, j]
        # 数值列：能全部转成数字且不是 0/1 类别
        num = pd.to_numeric(s, errors="coerce")
        frac_num = num.notna().mean()
        if frac_num > 0.9 and s.nunique() > 10:
            parts.append(num.values.reshape(-1, 1))
            subs[0].append(nm); cnt[0] += 1
        else:
            oh = pd.get_dummies(s.astype(str), dtype=float, prefix=f"c{j}")
            parts.append(oh.values)
            subs[0].append(nm); cnt[0] += oh.shape[1]
    return np.hstack(parts)


A0, _ = M.blocks()
X_A0 = A0["A0"]

BLOCKS = {}
# 居住地 = 第 6 列（0-based），交通工具第 7、共享单车第 8
BLOCKS["A0 五因素"] = X_A0
BLOCKS["A1 +居住地"] = np.hstack([X_A0, block([6])])
BLOCKS["A2 +交通"] = np.hstack([X_A0, block([6, 7, 8])])
BLOCKS["A3 +作息时长"] = np.hstack([X_A0, block(list(range(6, 25)))])
BLOCKS["A4 +校外比例"] = np.hstack([X_A0, block(list(range(6, 33)))])
BLOCKS["A5 +出行条件"] = np.hstack([X_A0, block(list(range(6, 37)))])
LOG("## 特征块维度\n")
LOG("| 块 | 维度 |")
LOG("|---|---|")
for k, v in BLOCKS.items():
    LOG(f"| {k} | {v.shape[1]} |")
LOG("")

# ---------------------------------------------------------------- 7 折评估
LOG("## 7 折折外准确率\n")
LOG("| 目标 | 多数类 | " + " | ".join(BLOCKS) + " |")
LOG("|---|" + "---|" * (len(BLOCKS) + 1))

rows = []
fold_store = {}
for t in D.TARGETS:
    labs = d.y[t].astype(str).values
    vc = pd.Series(labs).value_counts()
    base = float(vc.iloc[0] / len(labs))
    cells = []
    for bname, Xb in BLOCKS.items():
        accs = []
        for te, tr in d.folds:
            m = make_pipeline(SimpleImputer(strategy="median"),
                              RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                     max_features="sqrt", random_state=0, n_jobs=1))
            m.fit(Xb[tr], labs[tr])
            accs.append(float((m.predict(Xb[te]) == labs[te]).mean()))
        a = float(np.mean(accs))
        cells.append(a)
        rows.append(dict(target=t, block=bname, dim=Xb.shape[1], acc=a, base=base,
                         folds=str([round(x, 4) for x in accs])))
        fold_store[(t, bname)] = accs
    LOG(f"| {t} | {base:.4f} | " + " | ".join(f"{x:.4f}" for x in cells) + " |")
LOG("")

df = pd.DataFrame(rows)
df.to_csv(E.ppath("51_unused.csv"), index=False, encoding="utf-8-sig")

# 逐折符号检验
LOG("## 逐折符号检验（相对 A0）\n")
LOG("| 目标 | 块 | 折外均值 | 相对 A0 | 相对多数类 | 胜/负 | p |")
LOG("|---|---|---|---|---|---|---|")
for t in D.TARGETS:
    base = [r for r in rows if r["target"] == t][0]["base"]
    a0 = np.array(fold_store[(t, "A0 五因素")])
    for bname in BLOCKS:
        if bname == "A0 五因素":
            continue
        ab = np.array(fold_store[(t, bname)])
        dlt = ab - a0
        w = int((dlt > 1e-9).sum()); l = int((dlt < -1e-9).sum())
        p = st.binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
        LOG(f"| {t} | {bname} | {ab.mean():.4f} | {dlt.mean():+.4f} | "
            f"{ab.mean()-base:+.4f} | {w}/{l} | {p:.4f} |")
    LOG("")

LOG("## 判读\n")
LOG("- 若任意块**超过多数类**，说明我们此前「个体特征无效」的结论有漏洞，")
LOG("  真正的信号在被丢弃的列里。")
LOG("- 若全部仍低于或等于多数类，则「无效」这一结论对**全部合法个体特征**成立，")
LOG("  逻辑漏洞被补上，可以放心接受天花板。\n")

# 最佳块的最佳目标
best = df.loc[df["acc"].idxmax()] if len(df) else None
LOG("## 汇总\n")
piv = df.pivot(index="target", columns="block", values="acc")
LOG("```")
LOG(piv.round(4).to_string())
LOG("```")
LOG("")
LOG.save(E.ppath("51_unused.md"))
print(piv.round(4).to_string())
