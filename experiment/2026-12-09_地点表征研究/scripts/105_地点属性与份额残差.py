# -*- coding: utf-8 -*-
"""
105_地点属性能否解释份额残差.py

前三次检验都失败，但形式都是"用属性直接预测地点/份额"。
这一次换形式：份额的**绝对水平**由地点身份决定（93 已证：两半相关 0.987+），
真正可能残留信息的是**偏离档位平均的那部分**。

三个层次
  L1 档内份额残差能否被属性解释
     因变量 = log(份额) − 该档 log 份额的均值
     自变量 = 225 列压缩后的 20 维
     用留一地点交叉验证，避免 23 个点过拟合

  L2 若残差可解释，把它加进个体选择模型，看准确率是否提升

  L3 地点属性还能解释"档位归属"吗
     即：五地点在近档、奥森在中档、西单在远档 —— 这个分类属性能不能解释？
     这是最基础的问题，若连档位都解释不了，说明属性表与"位置"无关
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
from sklearn.linear_model import RidgeCV  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
NEW = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]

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


def attrs_full():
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
    return wide


def compress(wide, npc=2):
    fam = {}
    for c in wide.columns:
        fam.setdefault(family_of(c), []).append(c)
    out = {}
    for k in sorted(fam):
        cs = fam[k]
        X = wide[cs].values.astype(float)
        Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(Xz, full_matrices=False)
        for j in range(min(npc, len(S))):
            out[f"{k}_PC{j+1}"] = U[:, j] * S[j]
    Z = pd.DataFrame(out, index=wide.index)
    return (Z - Z.mean()) / Z.std().replace(0, 1)


def main():
    log = C.Log("# 地点属性能否解释份额残差\n")
    log("\n## 为什么换成残差形式\n")
    log("前三轮都用属性直接预测地点，全部失败。")
    log("但份额的**绝对水平**由地点身份决定（93 已证两半相关 0.99），")
    log("真正可能残留信息的，是**偏离档位平均**的那部分。\n")

    wide = attrs_full()
    Z = compress(wide, 2)
    names = list(Z.index)

    # ---------------- L1 档内残差 ----------------
    log("\n## L1 档内份额残差能否被属性解释\n")
    log("> 因变量 = log(份额) − 本档 log 份额均值")
    log("> 留一地点交叉验证：轮流抽走一个地点，用其余地点的属性拟合，预测被抽走者\n")
    log("| 档 | 地点数 | 残差标准差 | 留一地点 R² | 说明 |")
    log("|---|---|---|---|---|")

    all_r2 = []
    for q in BANDS:
        sub = DF[DF["档"] == q]
        places = [p for p in dict.fromkeys(sub["标签"]) if p in names]
        vc = sub["标签"].value_counts()
        sh = np.array([vc.get(p, 0) / len(sub) for p in places])
        y = np.log(sh) - np.log(sh).mean()
        X = Z.loc[places].values

        preds = []
        for i in range(len(places)):
            tr = [j for j in range(len(places)) if j != i]
            m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], y[tr])
            preds.append(float(m.predict(X[[i]])[0]))
        preds = np.array(preds)
        r2 = 1 - ((y - preds) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        all_r2.append(r2)
        log(f"| {q} | {len(places)} | {y.std():.3f} | **{r2:+.3f}** | "
            f"{'有信息' if r2 > 0.2 else '无' if r2 > -0.2 else '**负（比猜均值还差）**'} |")
        print(f"{q} L1 残差 R² = {r2:+.3f}")

    # 显著性：打乱属性标签后重跑，看 R² 分布
    log("\n### 置换检验（打乱地点属性的对应关系 200 次）\n")
    rng = np.random.RandomState(0)
    null = []
    for _ in range(200):
        perm = rng.permutation(len(names))
        Zp = Z.copy()
        Zp.iloc[:] = Z.values[perm]
        rs = []
        for q in BANDS:
            sub = DF[DF["档"] == q]
            places = [p for p in dict.fromkeys(sub["标签"]) if p in names]
            vc = sub["标签"].value_counts()
            sh = np.array([vc.get(p, 0) / len(sub) for p in places])
            y = np.log(sh) - np.log(sh).mean()
            X = Zp.loc[places].values
            pr = []
            for i in range(len(places)):
                tr = [j for j in range(len(places)) if j != i]
                m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], y[tr])
                pr.append(float(m.predict(X[[i]])[0]))
            pr = np.array(pr)
            rs.append(1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        null.append(float(np.mean(rs)))
    null = np.array(null)
    obs = float(np.mean(all_r2))
    pval = float((null >= obs).mean())
    log(f"\n观测平均 R² = **{obs:+.3f}**")
    log(f"打乱后平均 R² = {null.mean():+.3f}（5%–95% 区间 {np.percentile(null,5):+.3f} ~ "
        f"{np.percentile(null,95):+.3f}）")
    log(f"**p = {pval:.3f}** —— {'显著' if pval < 0.05 else '不显著，属性与残差无关'}")
    print(f"置换检验 p = {pval:.3f}, obs={obs:+.3f}, null mean={null.mean():+.3f}")

    # ---------------- L2 档位归属 ----------------
    log("\n\n## L2 属性能否解释档位归属\n")
    log("> 五地点在近档、奥森在中档、西单在远档 —— 这是最基本的结构。")
    log("> 若连档位都预测不了，说明属性表与「位置」无关。\n")
    lab = {}
    for q in BANDS:
        for p in dict.fromkeys(DF[DF["档"] == q]["标签"]):
            if p in names:
                lab.setdefault(p, BANDS.index(q))
    ps = [p for p in lab]
    X = Z.loc[ps].values
    yy = np.array([lab[p] for p in ps])
    correct = 0
    for i in range(len(ps)):
        tr = [j for j in range(len(ps)) if j != i]
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[tr], yy[tr])
        pr = int(round(float(m.predict(X[[i]])[0])))
        pr = min(max(pr, 0), 2)
        correct += int(pr == yy[i])
    log(f"\n留一地点三分类准确率：**{correct}/{len(ps)} = {correct/len(ps):.1%}**")
    log(f"（基线：全猜同一档 = {max(np.bincount(yy))/len(yy):.1%}）")
    print(f"L2 档位准确率 = {correct/len(ps):.1%}")

    log("\n\n## 结论\n")
    log("若 L1 的 p ≥ 0.05 且 L2 接近基线 → **地点属性对人气与位置都无解释力**")
    log("若 L1 显著 → 残差里还有信息，值得接入选择模型")

    log.save(os.path.join(PA.D_MODEL, "105_地点属性与份额残差.md"))


if __name__ == "__main__":
    main()
