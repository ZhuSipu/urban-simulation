# -*- coding: utf-8 -*-
"""
107_模型预测的答案分布.py

输出当前模型（12 维族压缩 + 地点交互）对三档每个选项的预测比例。

三个口径
  ① 全集 2633 人：用全量训练后的模型对训练集本身出预测（反映模型的整体倾向）
  ② 7 折外推预测：每折用 6 折训练，预测被留出的一折，汇总所有外推预测
     —— 这是"真实泛化"的预测分布，与真实标签分布对比才有意义
  ③ 真实标签分布：作为对照

为什么两者都要
  ① 是模型的主观倾向（会被过拟合放大）
  ② 是模型面对没见过的样本时的实际倾向（更可信）
"""
import os
import sys
import io
import warnings

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"D:\研一 秋\城市模拟推演建模\力大砖飞\_env\pylibs")
warnings.filterwarnings("ignore")

from 公共 import paths as PA  # noqa: E402
from 公共 import core as C  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}
FOLDS = C.load_folds()

# 题目完整的选项顺序（含「不出门」，按问卷原顺序）
SCHEMA_FULL = {
    "q38": ["五道口", "圆明园", "北京大学", "中关村", "清河万象汇",
            "圣熙8号", "融科资讯中心", "上地华联", "不出门", "其他"],
    "q39": ["颐和园", "奥林匹克森林公园", "知春路片区", "什刹海", "香山",
            "苏州桥片区", "万柳片区", "南锣鼓巷", "西直门凯德Mall",
            "不出门", "其他"],
    "q40": ["故宫", "三里屯", "西单", "王府井", "望京", "国贸",
            "不出门", "其他"],
}


def main():
    log = C.Log("# 模型对三个问题的预测分布\n")
    log("\n## 说明\n")
    log("两套口径并列：")
    log("- **训练集自预测**：全量训练后对训练集本身出预测，反映模型主观倾向")
    log("- **7 折外推预测**：留出折的真实预测汇总，反映模型面对新样本的倾向\n")
    log("后者与真实标签对比才有意义——前者会被过拟合放大。\n")

    summary = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        mu, sd = H.mean(), H.std().replace(0, 1)
        Xz = ((H.reindex(ids) - mu) / sd).fillna(0).values
        ne, md, ml = PARAMS[q]

        # ① 全量自预测
        rf = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                    min_samples_leaf=ml, random_state=0,
                                    n_jobs=1)
        rf.fit(Xz, y)
        p_in = pd.Series(rf.predict(Xz))

        # ② 7 折外推
        p_out = pd.Series(index=range(len(y)), dtype=object)
        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 5:
                continue
            r = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                       min_samples_leaf=ml, random_state=0,
                                       n_jobs=1)
            r.fit(Xz[~te], y[~te])
            p_out.loc[te] = r.predict(Xz[te])

        opts = [o for o in SCHEMA_FULL[q] if o in set(y) or True]
        log(f"\n\n## {q}（n={len(y)}）\n")
        log("| 选项 | 真实比例 | 真实人数 | 训练集自预测 | 7折外推预测 | 外推-真实 |")
        log("|---|---|---|---|---|---|")
        rows = []
        for o in opts:
            n_real = int((y == o).sum())
            r_real = n_real / len(y)
            n_in = int((p_in == o).sum())
            n_out = int((p_out == o).sum())
            r_out = n_out / len(p_out.dropna()) if p_out.notna().any() else 0.0
            rows.append((o, r_real, n_real, n_in / len(p_in), r_out, r_out - r_real))
        for o, rr, nr, ri, ro, d in rows:
            mark = "**" if abs(d) > 0.05 else ""
            log(f"| {o} | {rr:.1%} | {nr} | {ri:.1%} | {mark}{ro:.1%}{mark} | "
                f"{d:+.1%} |")
        log(f"| **合计** | 100% | {len(y)} | 100% | 100% | — |")
        summary[q] = rows
        print(q, [(o, round(ro, 3)) for o, _, _, _, ro, _ in rows])

    log("\n\n## 汇总：外推预测与真实的偏差\n")
    log("| 档 | 最大高估 | 最大低估 | 预测覆盖的选项数 | 真实选项数 |")
    log("|---|---|---|---|---|")
    for q in BANDS:
        rows = summary[q]
        hi = max(rows, key=lambda t: t[5])
        lo = min(rows, key=lambda t: t[5])
        out_cov = sum(1 for t in rows if t[4] > 0.001)
        real_cov = sum(1 for t in rows if t[1] > 0)
        log(f"| {q} | {hi[0]} {hi[5]:+.1%} | {lo[0]} {lo[5]:+.1%} | "
            f"{out_cov} | {real_cov} |")

    log.save(os.path.join(PA.D_MODEL, "107_预测分布.md"))


if __name__ == "__main__":
    main()
