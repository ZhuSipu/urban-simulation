# -*- coding: utf-8 -*-
"""
101_地点特征替换对照.py

事实澄清
  提交模型（79 维）**完全不含地点属性**，全是人物特征。
  旧地点属性只在推演模块里用过：相似度计算、弹性分析。

因此"把地点特征换成新的" = 在 79 维人特征之外，接入地点属性，
且对比"旧 15 列"与"新 225 列全要素"两种接入。

四组
  A. 人特征 79 维（当前提交模型，基线）
  B. A + 旧表 15 列地点属性    ← 旧的地点表征
  C. A + 新表 225 列全要素     ← 新的地点表征
  D. C 再降维或调参（若 C 有增益）

接入方式：人×地交互
  每个样本对全部 K 个候选地点各算一次交互，按 RF 概率加权汇总。
  这是条件 logit 的 RF 版：V(i,k) 允许随人 i 变化。
  地点属性表是外部的、与标签无关，所以对测试折同样可用。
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
from sklearn.decomposition import PCA  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
NEW = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}

OLD_COLS = ["骑行时长_分", "步行时长_分", "公交时长_分", "公交费用_元",
            "休闲娱乐容量_500m", "占地面积_公顷", "学习科研容量_500m",
            "实习工作容量_500m", "休闲消费中位_元", "餐饮消费中位_元",
            "体育休闲消费中位_元", "门票_元", "高德评分"]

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


def attrs_old():
    A = pd.DataFrame(index=OLD.index)
    for c in OLD_COLS:
        if c in OLD.columns:
            A[c] = pd.to_numeric(OLD[c], errors="coerce")
    return A.fillna(A.median())


def attrs_full(n_pc=2):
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
        r = min(n_pc, len(S))
        for j in range(r):
            out[f"{k}_PC{j+1}"] = U[:, j] * S[j]
    Z = pd.DataFrame(out, index=wide.index)
    return (Z - Z.mean()) / Z.std().replace(0, 1), list(fam.items())


def main():
    log = C.Log("# 地点特征替换对照\n")
    log("\n## 先澄清一个事实\n")
    log("提交模型的 79 维**完全不含地点属性**，全是人物特征。")
    log("旧的地点属性只用在推演模块（相似度、弹性），从未进入分类器。\n")
    log("所以「把地点特征换成新的」= 在 79 维之外接入地点属性，")
    log("并对比「旧 15 列」与「新 225 列全要素」两种接入。\n")

    A_old = attrs_old()
    A_full, fams = attrs_full(2)
    log(f"\n- 旧地点表征：**{A_old.shape[1]} 维**")
    log(f"- 新全要素表征：**{A_full.shape[1]} 维**（{len(fams)} 族 × 2）")

    folds = C.load_folds()
    log("\n\n## 结果（7 折，6 折训练 1 折验证）\n")
    log("| 档 | A 当前模型 | B +旧15列 | C +新全要素 |")
    log("|---|---|---|---|")

    res = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        Xh = ((H.reindex(ids) - H.mean()) / H.std().replace(0, 1)).fillna(0).values
        plist = list(dict.fromkeys(y))
        # 只有具名地点有属性；「不出门」「其他」没有 → 交互项补 0
        has_attr = [p for p in plist if p in NEW.index]

        pop_all = attrs_old().reindex(plist).fillna(0).values
        pfu_all = attrs_full(2)[0].reindex(plist).fillna(0).values
        npop_all = (pop_all - pop_all.mean(0)) / (pop_all.std(0) + 1e-9)
        mask_k = np.array([p in NEW.index for p in plist], dtype=float)

        ne, md, ml = PARAMS[q]
        acc = {k: [] for k in "ABC"}

        for f in range(len(folds)):
            te = np.array([int(i) in set(int(j) for j in folds[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue

            def mk():
                return RandomForestClassifier(
                    n_estimators=ne, max_depth=md, min_samples_leaf=ml,
                    random_state=0, n_jobs=1)

            # A
            rf = mk()
            rf.fit(Xh[~te], y[~te])
            acc["A"].append(float((rf.predict(Xh[te]) == y[te]).mean()))

            # 用训练折拟合的 RF 给出软归属，再与地点属性做交互
            rf0 = mk()
            rf0.fit(Xh[~te], y[~te])
            cl = list(rf0.classes_)
            Pr = rf0.predict_proba(Xh)
            W = np.zeros((len(y), len(plist)))
            for j, c in enumerate(cl):
                if c in plist:
                    W[:, plist.index(c)] = Pr[:, j]

            pca = PCA(n_components=4, random_state=0).fit(Xh[~te])
            Xc = pca.transform(Xh)

            for tag, P in (("B", npop_all), ("C", pfu_all)):
                # 交互项：人特征前 4 主成分与地点属性前 4 主成分的点积（各自降维后对齐）
                D_ = P.shape[1]
                # 地点属性降维
                Pc = PCA(n_components=min(4, D_), random_state=0).fit_transform(P)
                # 每样本、每地点的适配度（标量）
                fit_k = np.einsum("ni,ki->nk", Xc, (Pc - Pc.mean(0)) /
                                   (Pc.std(0) + 1e-9)) * 10.0   # (n, K)
                inter = (fit_k * W * mask_k[None, :]).sum(1, keepdims=True)
                # 该人最可能去的地点，其属性水平
                dirv = (W * mask_k[None, :]) @ P          # (n, D)
                X2 = np.column_stack([Xh, inter, dirv])
                rf = mk()
                rf.fit(X2[~te], y[~te])
                acc[tag].append(float((rf.predict(X2[te]) == y[te]).mean()))

        r = {k: float(np.mean(v)) for k, v in acc.items() if v}
        res[q] = r
        log(f"| {q} | {r['A']:.4f} | {r['B']:.4f} | {r['C']:.4f} |")
        print(q, {k: round(r[k], 4) for k in r})

    log(f"\n| **三档均值** | " +
        " | ".join(f"{np.mean([res[q][k] for q in BANDS]):.4f}"
                   for k in "ABC") + " |")

    log.save(os.path.join(PA.D_MODEL, "101_地点特征替换对照.md"))


if __name__ == "__main__":
    main()
