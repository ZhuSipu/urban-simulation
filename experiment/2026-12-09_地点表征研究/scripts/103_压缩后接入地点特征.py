# -*- coding: utf-8 -*-
"""
103_压缩后接入地点特征.py

假设：79 维里有大量冗余（102 已验证：整族删除不掉分，院系 15→1 无损失）。
      冗余特征会稀释 RF 分裂时选中"人×地交互项"的机会。
      压缩后交互项占比提高，地点特征才有机会起作用。

四组对照
  A. 79 维人特征                        （当前提交模型）
  B. 12 维压缩人特征                    （族主成分）
  C. 12 维 + 旧 13 列地点属性交互
  D. 12 维 + 新 20 维全要素交互

交互项构造（无循环依赖版）
  对每个样本 i、每个候选地点 k，算 fit(i,k) = 人特征 pc · 地点属性 pc
  再按「训练折上的地点份额」加权汇总成每样本 2 维
  —— 不用 RF 自己的预测概率，避免自己喂自己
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
from sklearn.decomposition import PCA  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
NEW = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}
FOLDS = C.load_folds()

GROUPS = {
    "性别年龄": ["女", "年龄", "年级", "本科生"],
    "交通工具": ["有自行车", "有电动车", "无交具", "地铁0", "地铁1", "地铁2",
                 "地铁3", "自行车0", "自行车1", "自行车2", "自行车3",
                 "步行0", "步行1", "步行2", "步行3", "不适用0", "不适用1",
                 "不适用2", "不适用3"],
    "共享单车": ["集享经常", "集享从不"],
    "开销": ["开销"],
    "时间分配": ["W期0", "W期1", "W期2", "W期3", "W期4", "W期5",
                 "E期0", "E期1", "E期2", "E期3", "E期4", "E期5",
                 "工作日总时长", "休息日总时长", "自由时间差"],
    "校外比例": ["校外购物", "校外就医", "校外自习", "校外锻炼"],
    "活动时长": ["活动时长0", "活动时长1", "活动时长2", "活动时长3"],
    "单次消费": ["单次消费0", "单次消费1", "单次消费2"],
    "单程时长": ["单程时长0", "单程时长1", "单程时长2", "单程时长3"],
    "可接受时长": ["可接受时长0", "可接受时长1", "可接受时长2", "可接受时长3"],
    "住宿地点": ["住紫荆", "住双清", "住南区", "住校外"],
    "院系": [f"院{i}" for i in range(15)],
}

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


def compress_human():
    """12 族各 1 个主成分"""
    cols, names = [], []
    for g, cs in GROUPS.items():
        cs = [c for c in cs if c in H.columns]
        Z = ((H[cs] - H[cs].mean()) / H[cs].std().replace(0, 1)).fillna(0)
        pc = PCA(n_components=1, random_state=0).fit_transform(Z.values)
        cols.append(pc[:, 0])
        names.append(g)
    X = pd.DataFrame(np.column_stack(cols), index=H.index, columns=names)
    return (X - X.mean()) / X.std().replace(0, 1)


def main():
    log = C.Log("# 压缩后接入地点特征\n")
    log("\n## 假设\n")
    log("79 维里大量冗余（102 已验证），冗余会稀释交互项在 RF 分裂中的权重。")
    log("先把人特征压成 12 族主成分，再接入地点特征，看能否翻身。\n")

    A_old = attrs_old()
    A_full = attrs_full()
    Hc = compress_human()
    log(f"\n- 人特征压缩：79 → **{Hc.shape[1]}** 维")
    log(f"- 旧地点表征：{A_old.shape[1]} 维 ｜ 新全要素：{A_full.shape[1]} 维")

    res = {}
    log("\n\n## 结果\n")
    log("| 档 | A 79维 | B 12维压缩 | C 12+旧地点 | D 12+新地点 |")
    log("|---|---|---|---|---|")

    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        Xraw = ((H.reindex(ids) - H.mean()) / H.std().replace(0, 1)).fillna(0).values
        Xc = Hc.reindex(ids).values
        plist = list(dict.fromkeys(y))
        mask_k = np.array([p in NEW.index for p in plist], dtype=float)

        Pold = A_old.reindex(plist).fillna(0).values
        Pold = (Pold - Pold.mean(0)) / (Pold.std(0) + 1e-9)
        Pnew = A_full.reindex(plist).fillna(0).values

        ne, md, ml = PARAMS[q]
        acc = {k: [] for k in "ABCD"}

        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue

            def mk():
                return RandomForestClassifier(
                    n_estimators=ne, max_depth=md, min_samples_leaf=ml,
                    random_state=0, n_jobs=1)

            # A
            rf = mk()
            rf.fit(Xraw[~te], y[~te])
            acc["A"].append(float((rf.predict(Xraw[te]) == y[te]).mean()))

            # B
            rf = mk()
            rf.fit(Xc[~te], y[~te])
            acc["B"].append(float((rf.predict(Xc[te]) == y[te]).mean()))

            # 交互项：用训练折的地点份额加权（不用 RF 预测，避免泄漏）
            tr_y = y[~te]
            vc = pd.Series(tr_y).value_counts(normalize=True)
            w_tr = np.array([vc.get(p, 0.0) for p in plist])
            w_tr = w_tr / (w_tr.sum() + 1e-9)

            for tag, P in (("C", Pold), ("D", Pnew)):
                D_ = P.shape[1]
                Pc = PCA(n_components=min(4, D_), random_state=0
                         ).fit_transform(P)                    # (K, 4)
                Pc = (Pc - Pc.mean(0)) / (Pc.std(0) + 1e-9)
                # 人特征前 4 主成分
                hp = PCA(n_components=4, random_state=0).fit_transform(Xc)
                hp = (hp - hp.mean(0)) / (hp.std(0) + 1e-9)
                fit_k = np.einsum("ni,ki->nk", hp, Pc)         # (n, K)
                # 三个标量：最高适配 / 份额加权适配 / 与份额的协方差
                best = fit_k.max(1, keepdims=True)
                avg = (fit_k * (w_tr * mask_k)[None, :]).sum(1, keepdims=True)
                cov = ((fit_k - fit_k.mean(1, keepdims=True))
                       * (w_tr * mask_k)[None, :]).sum(1, keepdims=True)
                X2 = np.column_stack([Xc, best, avg, cov])
                rf = mk()
                rf.fit(X2[~te], y[~te])
                acc[tag].append(float((rf.predict(X2[te]) == y[te]).mean()))

        r = {k: float(np.mean(v)) for k, v in acc.items() if v}
        res[q] = r
        log(f"| {q} | {r['A']:.4f} | {r['B']:.4f} | {r['C']:.4f} | {r['D']:.4f} |")
        print(q, {k: round(r[k], 4) for k in r})

    log(f"\n| **三档均值** | " +
        " | ".join(f"{np.mean([res[q][k] for q in BANDS]):.4f}"
                   for k in "ABCD") + " |")

    log.save(os.path.join(PA.D_MODEL, "103_压缩后接入地点特征.md"))


if __name__ == "__main__":
    main()
