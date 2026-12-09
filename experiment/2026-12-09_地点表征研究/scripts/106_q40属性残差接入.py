# -*- coding: utf-8 -*-
"""
106_q40属性残差接入选择模型.py

105 的发现
  q38 残差 R² −0.383 ｜ q39 −0.013 ｜ q40 **+0.468**
  档位归属 69.6%（基线 39.1%）
  → 地点属性只在高档（多个地点平分）时有解释力

本脚本
  把 q40 的「属性 → 份额残差」模型接入 RF 输出：
    P'(k|i) ∝ P(k|i) · exp(λ · r̂_k)
  r̂_k 是地点 k 的属性预测残差（用训练折拟合，测试折只用参数）

  三档都试，α 从 0 到 1 扫，看是否在 q40 上有正增益。
  严格留一地点：估计 r̂_k 时，地点 k 自己的份额不参与拟合。
"""
import os
import sys
import io
import re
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
from sklearn.linear_model import RidgeCV  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
NEW = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}
FOLDS = C.load_folds()

RULES = [
    ("可达性", ["骑行时长", "骑行距离", "步行时长", "步行距离", "公交时长",
                "公交距离", "公交费用", "驾车时长", "驾车距离", "行程",
                "SUB_最近站距离"]),
    ("交通接驳", ["SUB_"]),
    ("容量供给", ["容量", "占地面积", "面积_公顷", "商户数", "同类竞品",
                  "双覆盖", "POI23_总数", "POI23_学生可用量", "POI23_A_",
                  "POI23_B_", "POI23_C_", "POI23_D_", "面数", "站数", "线路数",
                  "有效数", "有效像元", "栅格覆盖", "面积"]),
    ("价格消费", ["价格", "消费", "门票", "平价", "费用"]),
    ("口碑质量", ["评分", "评论", "星级", "天际线"]),
    ("业态结构", ["POI23_", "DP23_文娱", "DP23_零售", "DP23_餐饮"]),
    ("用地功能", ["AOI_"]),
    ("就业强度", ["WORK_"]),
    ("建成环境", ["BD_", "RD_", "NL_"]),
]


def family_of(col):
    for fam, kws in RULES:
        for kw in kws:
            if kw in col:
                return fam
    return "其他"


def attrs_z():
    o, n = OLD.copy(), NEW.copy()
    for d in (o, n):
        d.drop(columns=[c for c in ("档位", "类型", "落位方式") if c in d.columns],
               inplace=True, errors="ignore")
    o.columns = [c if c not in n.columns else f"OLD_{c}" for c in o.columns]
    idx = [p for p in n.index if p in o.index]
    wide = pd.concat([o.reindex(idx), n.reindex(idx)], axis=1)
    wide = wide.apply(pd.to_numeric, errors="coerce")
    keep = [c for c in wide.columns
            if wide[c].notna().sum() >= 20 and wide[c].nunique() >= 3
            and wide[c].std() > 1e-9]
    wide = wide[keep].fillna(wide[keep].median())
    fam = {}
    for c in wide.columns:
        fam.setdefault(family_of(c), []).append(c)
    out = {}
    for k in sorted(fam):
        cs = fam[k]
        X = wide[cs].values.astype(float)
        Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(Xz, full_matrices=False)
        for j in range(min(2, len(S))):
            out[f"{k}_PC{j+1}"] = U[:, j] * S[j]
    Z = pd.DataFrame(out, index=wide.index)
    return (Z - Z.mean()) / Z.std().replace(0, 1)


def rival_residual(places, share, Z):
    """留一地点估计每个地点的残差：拟合时排除该地点自己"""
    y = np.log(np.maximum(share, 1e-6)) - np.log(np.maximum(share, 1e-6)).mean()
    X = Z.loc[places].values
    r = np.zeros(len(places))
    for i in range(len(places)):
        tr = [j for j in range(len(places)) if j != i]
        if len(tr) < 3:
            r[i] = 0.0
            continue
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], y[tr])
        r[i] = float(m.predict(X[[i]])[0])
    return r


def main():
    log = C.Log("# q40 属性残差接入选择模型\n")
    Z = attrs_z()
    names = list(Z.index)

    log("\n## 做法\n")
    log("`P'(k|i) ∝ P(k|i) · exp(λ · r̂_k)`")
    log("- `r̂_k` 由属性预测的份额残差，估计时**排除地点 k 自己**（留一地点）")
    log("- `λ` 从 0 到 1.5 扫描，λ=0 即原模型\n")

    results = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        mu, sd = H.mean(), H.std().replace(0, 1)
        Xz = ((H.reindex(ids) - mu) / sd).fillna(0).values
        places = [p for p in dict.fromkeys(y) if p in names]

        ne, md, ml = PARAMS[q]
        lams = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
        acc = {l: [] for l in lams}

        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue
            rf = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                        min_samples_leaf=ml, random_state=0,
                                        n_jobs=1)
            rf.fit(Xz[~te], y[~te])
            cl = list(rf.classes_)
            P = np.clip(rf.predict_proba(Xz[te]), 1e-9, 1)

            # 训练折上的份额 → 残差
            vc = pd.Series(y[~te]).value_counts()
            n_tr = len(y[~te])
            sh = np.array([vc.get(p, 0) / n_tr for p in places])
            r = rival_residual(places, sh, Z)
            boost = np.array([r[places.index(c)] if c in places else 0.0
                              for c in cl])

            for lam in lams:
                Q = P * np.exp(lam * boost)[None, :]
                Q = Q / Q.sum(1, keepdims=True)
                acc[lam].append(float((np.array(cl)[Q.argmax(1)] == y[te]).mean()))

        row = {l: float(np.mean(v)) for l, v in acc.items() if v}
        results[q] = row
        best = max(row, key=lambda k: row[k])
        log(f"\n### {q}\n")
        log("| λ | " + " | ".join(str(l) for l in lams if l in row) + " |")
        log("|---|" + "---|" * len([l for l in lams if l in row]))
        log("| 准确率 | " + " | ".join(f"{row[l]:.4f}" for l in lams if l in row) + " |")
        log(f"\n最优 λ = **{best}**，准确率 **{row[best]:.4f}**"
            f"（λ=0 时 {row[0.0]:.4f}，变化 {row[best]-row[0.0]:+.4f}）")
        print(q, {l: round(v, 4) for l, v in row.items()})

    log("\n\n## 总结\n")
    log("| 档 | λ=0 原模型 | 最优 λ | 最优准确率 | 增益 |")
    log("|---|---|---|---|---|")
    for q in BANDS:
        row = results[q]
        best = max(row, key=lambda k: row[k])
        log(f"| {q} | {row[0.0]:.4f} | {best} | {row[best]:.4f} | "
            f"{row[best]-row[0.0]:+.4f} |")

    log.save(os.path.join(PA.D_MODEL, "106_q40属性残差接入.md"))


if __name__ == "__main__":
    main()
