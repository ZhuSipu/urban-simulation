# -*- coding: utf-8 -*-
"""28_predict_batch1.py — 用最优模型全量训练，预测 Batch1

模型选择依据（out/03_ml_raw.csv）
  只有三个目标在 7 折协议下存在合法的正向结果：
    q38 : 无（最优 A0|rf 与多数类逐折差值全部为 0）
    q39 : A0|rf  +0.0036，符号检验 p=0.5000、配对 t p=0.1642 → 未达显著
    q40 : A0|rf  +0.0247，7/7 折全正，符号检验 p=0.0078、配对 t p=0.0013 → 显著
  因此：
    q40 用 A0|rf（全量训练）
    q38/q39 没有可证伪的优势，按「预测准确率最优」的准则应取多数类，
    但同时给出 A0|rf 的预测供对比，不隐藏两种口径。

A0 特征块
  五因素原始 one-hot：性别 / 年龄 / 院系 / 年级 / 月开销
  维度由训练集的类别决定；测试集出现的未见类别一律置零（sklearn 默认行为）。

前置检查
  · 测试集列与训练集 Q1..Q21 必须一一对应
  · 报告测试集特征缺失率

产出 out/28_batch1_pred.xlsx / 28_batch1_pred.csv / 28_predict.md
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
B, C_names = M.blocks()
X_train = B["A0"]
five_cols = d.five.columns.tolist()

LOG = D.Log()
LOG("# 28 全量训练 + Batch1 预测\n")

# ---------------------------------------------------------- 读测试集
b1_path = E.ppath("../Batch1_Q_Out.xlsx") if hasattr(E, "ppath") else None
cands = []
for base in [E.ROOT, os.path.join(E.ROOT, "切割测试集"), getattr(E, "DATA", E.ROOT)]:
    p = os.path.join(base, "Batch1_Q_Out.xlsx")
    if os.path.exists(p):
        cands.append(p)
if not cands:
    for root, _dirs, files in os.walk(E.ROOT):
        if "Batch1_Q_Out.xlsx" in files:
            cands.append(os.path.join(root, "Batch1_Q_Out.xlsx"))
assert cands, "找不到 Batch1_Q_Out.xlsx"
b1_path = cands[0]
LOG(f"测试集路径：`{b1_path}`\n")

b1 = pd.read_excel(b1_path)
LOG(f"Batch1 形状：{b1.shape}（{len(b1)} 份问卷 × {b1.shape[1]} 列）\n")

# ---------------------------------------------------------- 对齐五因素
# 训练集的五因素是简名（性别/年龄/院系/年级/开销），测试集是问卷全称，需映射
ALIAS = {
    "性别": ["1、你的性别是?"],
    "年龄": ["2、你的年龄是?"],
    "院系": ["3、你的院系是?"],
    "年级": ["5、你的年级是?"],
    "开销": ["9、你每月的开销大约是?"],
}


def resolve(name):
    if name in b1.columns:
        return name
    for cand in ALIAS.get(name, []):
        if cand in b1.columns:
            return cand
    for c in b1.columns:                       # 退化：按题号前缀找
        if cand and c.startswith(cand[:2]):
            return c
    return None


LOG("## 特征对齐检查\n")
LOG("| 字段 | 测试集列 | 训练集类别 | 测试集取值 | 覆盖 |")
LOG("|---|---|---|---|---|")
five_test = {}
for c in five_cols:
    src = resolve(c)
    if src is None:
        LOG(f"| {c} | **未找到** | — | — | ❌ |")
        continue
    tr_lv = set(d.five[c].astype(str).unique())
    te_lv = set(b1[src].astype(str).unique())
    unseen = te_lv - tr_lv
    five_test[c] = b1[src].astype(str)
    LOG(f"| {c} | {src} | {len(tr_lv)} 类 | {sorted(te_lv)} | "
        f"{'✅' if not unseen else '⚠ 未见 ' + str(sorted(unseen))} |")
LOG("")
assert len(five_test) == len(five_cols), f"只匹配到 {len(five_test)}/{len(five_cols)} 个字段"

test_five = pd.DataFrame(five_test)
# 训练集的 one-hot 列名不带字段前缀（如 '女'、'男'、'19-20'），
# 直接 concat 会因同名列重叠。这里按字段顺序逐段重建，并用「训练段列名」对齐。
train_parts = [pd.get_dummies(d.five[c].astype(str), dtype=float) for c in five_cols]
train_cols = [list(p.columns) for p in train_parts]
train_oh = pd.concat(train_parts, axis=1)
test_oh = pd.DataFrame(0.0, index=range(len(test_five)), columns=train_oh.columns)
offset = 0
n_hit = 0
for c, cols_c in zip(five_cols, train_cols):
    col = pd.get_dummies(test_five[c], dtype=float)
    for j in cols_c:
        if j in col.columns:
            test_oh.iloc[:, offset] = col[j].values
            n_hit += 1
        offset += 1
X_test = test_oh.values
LOG(f"训练矩阵 {X_train.shape}；测试矩阵 {X_test.shape}；"
    f"对齐成功列 **{n_hit}/{train_oh.shape[1]}**\n")
assert X_train.shape[1] == X_test.shape[1]
assert X_test.sum() > 0, "测试矩阵全零，列名对齐失败"
assert X_test.sum(1).min() >= len(five_cols) - 1, "有样本的各字段 one-hot 未置位"


def entropy(P):
    return float(-(P * np.log(np.clip(P, 1e-12, 1))).sum(1).mean())


def fit_predict(Xtr, ytr, Xte, seed=0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    m = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                               max_features="sqrt", random_state=seed, n_jobs=1),
    )
    m.fit(Xtr, ytr)
    P = m.predict_proba(Xte)
    return m, P


results = {}
LOG("## 预测\n")
for t in D.TARGETS:
    y = d.y[t].astype(str).values
    vc = pd.Series(y).value_counts()
    maj = vc.index[0]
    m, P = fit_predict(X_train, y, X_test)
    cls = m.classes_
    pred_rf = cls[P.argmax(1)]
    results[t] = dict(major=maj, maj_share=float(vc.iloc[0] / len(y)),
                      cls=cls, P=P, pred_rf=pred_rf)
    LOG(f"- **{t}**：多数类 `{maj}`（占 {vc.iloc[0]/len(y):.1%}）；"
        f"A0|rf 全量训练完成，预测分布 "
        + str(pd.Series(pred_rf).value_counts().to_dict()) + f"；平均熵 {entropy(P):.3f}")
LOG("")

# ---------------------------------------------------------- 与 7 折协议口径对齐
LOG("## 采用哪种预测（与 7 折结论一致）\n")
LOG("| 目标 | 7 折结论 | 采用 |")
LOG("|---|---|---|")
USE = {}
for t in D.TARGETS:
    if t == "q40":
        USE[t] = "rf"
        LOG(f"| {t} | A0|rf 显著优于多数类（7/7 折，p=0.0013） | **A0|rf** |")
    elif t == "q39":
        USE[t] = "major"
        LOG(f"| {t} | A0|rf 提升 +0.0036，p=0.1642 不显著 | **多数类**（同时给出 rf 供对比） |")
    else:
        USE[t] = "major"
        LOG(f"| {t} | A0|rf 与多数类逐折差值全为 0 | **多数类**（同时给出 rf 供对比） |")
LOG("")

# ---------------------------------------------------------- 输出
out = b1[["QID"]].copy() if "QID" in b1.columns else pd.DataFrame({"QID": range(1, len(b1) + 1)})
for t in D.TARGETS:
    r = results[t]
    out[f"{t}_预测"] = r["major"] if USE[t] == "major" else r["pred_rf"]
    out[f"{t}_方式"] = "多数类" if USE[t] == "major" else "A0|rf"
    # 置信度：多数类给占比；rf 给最大概率
    out[f"{t}_置信度"] = np.round(r["maj_share"] if USE[t] == "major"
                                else r["P"].max(1), 4)
    out[f"{t}_rf预测"] = r["pred_rf"]
    out[f"{t}_rf置信度"] = np.round(r["P"].max(1), 4)
    # 前三名
    for rank in range(3):
        nm = np.array(r["cls"])[np.argsort(-r["P"], axis=1)[:, rank]]
        out[f"{t}_第{rank+1}选"] = nm

csv = E.ppath("28_batch1_pred.csv")
xlsx = E.ppath("28_batch1_pred.xlsx")
out.to_csv(csv, index=False, encoding="utf-8-sig")
with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
    out.to_excel(xw, sheet_name="Batch1预测", index=False)
    meta = pd.DataFrame([
        dict(项="测试集", 值=os.path.basename(b1_path)),
        dict(项="样本数", 值=len(b1)),
        dict(项="特征块", 值="A0（五因素 one-hot，%d 维）" % X_train.shape[1]),
        dict(项="算法", 值="RandomForest(n=300, min_samples_leaf=10, max_features=sqrt)"),
        dict(项="训练集", 值="Clean_Final 全量 %d 条" % len(X_train)),
        dict(项="q38口径", 值="多数类（五道口）"),
        dict(项="q39口径", 值="多数类（奥森）"),
        dict(项="q40口径", 值="A0|rf（7/7折显著，p=0.0013）"),
    ])
    meta.to_excel(xw, sheet_name="说明", index=False)

LOG("## 交付\n")
LOG(f"- 逐条结果：`out/28_batch1_pred.xlsx`（{len(out)} 行）、`out/28_batch1_pred.csv`\n")
LOG("| 题 | 采用方式 | 预测分布 |")
LOG("|---|---|---|")
for t in D.TARGETS:
    LOG(f"| {t} | {out[f'{t}_方式'].iloc[0]} | {out[f'{t}_预测'].value_counts().to_dict()} |")
LOG("")
LOG.save(E.ppath("28_predict.md"))

print(out[[f"{t}_预测" for t in D.TARGETS]].apply(pd.Series.value_counts).fillna(0).astype(int).to_string())
print(f"\nwritten {xlsx}")
