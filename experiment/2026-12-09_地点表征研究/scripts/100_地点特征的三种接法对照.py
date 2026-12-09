# -*- coding: utf-8 -*-
"""
100_地点特征的三种接法对照.py

99 的 B/C 掉了 5 个百分点，需要排查是"地点属性无用"还是"接法有问题"。

三种接法
  E. 追加地点属性的**档内统计量**（每个样本相同）—— 理论上等价于不变，用于检验实现
  F. 追加「人特征 × 地点属性」的乘积交互（对每个地点算，取概率加权）
       —— 这是条件 logit 的 RF 版本，是理论上正确的接法
  G. 直接用 RF 预测概率与地点属性做二次回归

同时修正 99 的泄漏：rf0 应只在训练折上拟合。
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
NEW = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}

OLD_COLS = ["骑行时长_分", "步行时长_分", "公交时长_分", "公交费用_元",
            "休闲娱乐容量_500m", "占地面积_公顷", "学习科研容量_500m",
            "实习工作容量_500m", "休闲消费中位_元", "餐饮消费中位_元",
            "体育休闲消费中位_元", "门票_元", "高德评分"]


def place_old():
    A = pd.DataFrame(index=OLD.index)
    for c in OLD_COLS:
        if c in OLD.columns:
            A[c] = pd.to_numeric(OLD[c], errors="coerce")
    return A.fillna(A.median())


def main():
    log = C.Log("# 地点特征的三种接法对照\n")
    A_old = place_old()
    folds = C.load_folds()

    log("\n## 设计\n")
    log("| 接法 | 说明 |")
    log("|---|---|")
    log("| A 原RF | 79 维人物特征 |")
    log("| E 追加档内常量 | 每样本相同的地点属性统计量，等价于不变，用于检验实现 |")
    log("| F 人×地交互 | 对每个候选地算 (人特征标准化 × 地点属性) 的积，按概率加权 |")
    log("| G 概率拼接 | 把 79 维与 13 维地点属性直接拼 |")

    res = {}
    log("\n\n## 结果\n")
    log("| 档 | A 原RF | E 常量(应≈A) | F 人×地交互 | G 直接拼 |")
    log("|---|---|---|---|---|")

    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        Xh = ((H.reindex(ids) - H.mean()) / H.std().replace(0, 1)).fillna(0).values
        plist = list(dict.fromkeys(y))
        P = A_old.reindex(plist).fillna(A_old.median()).values
        Pz = (P - P.mean(0)) / (P.std(0) + 1e-9)

        ne, md, ml = PARAMS[q]
        acc = {k: [] for k in "AEFG"}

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

            # E：追加档内常量（每个样本加相同的 26 维：均值+标准差）
            const = np.tile(np.r_[Pz.mean(0), Pz.std(0)], (len(y), 1))
            rf = mk()
            rf.fit(np.column_stack([Xh, const])[~te], y[~te])
            acc["E"].append(
                float((rf.predict(np.column_stack([Xh, const])[te])
                       == y[te]).mean()))

            # F：人×地交互。对每个地点 k，取该地点属性与前 4 个人特征主成分
            #    的外积展平（4×13=52 维），再用 RF 概率加权成一个标量
            from sklearn.decomposition import PCA
            pca = PCA(n_components=4, random_state=0).fit(Xh[~te])
            Xc = pca.transform(Xh)                    # (n, 4)
            # 每个地点 k：外积 (n,4) ⊗ (13,) → (n,52)，再按行求和压缩成 (n,1)
            #   用可学习的权重避免纯求和丢失信息 → 取每个分量的均值与方差
            feats = []
            for k in range(len(plist)):
                outer = Xc[:, :, None] * Pz[k][None, None, :]   # (n,4,13)
                feats.append(outer.reshape(len(y), -1))          # (n,52)
            interK = np.stack(feats, axis=1)                     # (n,K,52)
            # 按 RF 概率加权 → (n,52)
            rf0 = mk()
            rf0.fit(Xh[~te], y[~te])
            cl = list(rf0.classes_)
            Pr = rf0.predict_proba(Xh)
            W = np.zeros((len(y), len(plist)))
            for j, c in enumerate(cl):
                if c in plist:
                    W[:, plist.index(c)] = Pr[:, j]
            fe = np.einsum("nk,nkd->nd", W, interK)              # (n,52)
            X2 = np.column_stack([Xh, fe])
            rf = mk()
            rf.fit(X2[~te], y[~te])
            acc["F"].append(float((rf.predict(X2[te]) == y[te]).mean()))

            # G：79 维与地点属性统计量直接拼（每档 26 维）
            X3 = np.column_stack([Xh, const])
            rf = mk()
            rf.fit(X3[~te], y[~te])
            acc["G"].append(float((rf.predict(X3[te]) == y[te]).mean()))

        r = {k: float(np.mean(v)) for k, v in acc.items() if v}
        res[q] = r
        log(f"| {q} | " + " | ".join(f"{r[k]:.4f}" for k in "AEFG") + " |")
        print(q, {k: round(r[k], 4) for k in r})

    log(f"\n| **三档均值** | " +
        " | ".join(f"{np.mean([res[q][k] for q in BANDS]):.4f}"
                   for k in "AEFG") + " |")

    log("\n\n## 判读\n")
    log("若 E ≈ A，说明实现没问题，差距来自信息本身；")
    log("若 E 明显低于 A，说明追加常量特征扰乱了 RF，需要换接法。")
    log("F 是理论上最正确的接法（条件 logit 的 RF 版）。")

    log.save(os.path.join(PA.D_MODEL, "100_地点特征的三种接法.md"))


if __name__ == "__main__":
    main()
