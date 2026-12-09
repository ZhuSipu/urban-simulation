# -*- coding: utf-8 -*-
"""
75_两套评估口径校准.py   —— 建立一把可信的尺子

事实：
  7 折是按"类型"切分的（反事实推演用），**有意偏难**
  线上 Batch1 用全局多数类评分，样本 30 人
  我的同一套模型：本地 7 折 0.3821，线上 0.4667

本脚本建立两套评估：
  A. 反事实切分（现有 7 折）—— 难，测泛化/推演能力
  B. 随机 iid 折（和线上最接近）—— 测真实得分
  C. 排序折（按序号分块）—— 测时间漂移

每套都同时报：
  - 折内多数类基线（我之前用的，偏乐观/悲观取决于分布）
  - **全局多数类基线**（线上口径）
  - 模型准确率

关键：用全局多数类作基线，如果模型准确率 ≈ 全局基线，
说明模型退化成"全猜众数"。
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
from sklearn.model_selection import KFold, StratifiedKFold  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
FOLDS = C.load_folds()
BANDS = ["q38", "q39", "q40"]


def get(q):
    d = DF[DF["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    return Xz, y, ids


def evaluate(X, y, ids, splits, depth=8):
    """返回 (模型acc, 折内基线, 全局基线)"""
    accs, lbase, gbase = [], [], []
    for te, tr in splits:
        mt, me = np.isin(ids, tr), np.isin(ids, te)
        if mt.sum() == 0 or me.sum() == 0:
            continue
        vc_local = pd.Series(y[mt]).value_counts()
        vc_global = pd.Series(y).value_counts()
        # 折内基线：用训练集多数类
        lbase.append(float((y[me] == vc_local.index[0]).mean()))
        # 全局基线：用全体多数类（线上口径）
        gbase.append(float((y[me] == vc_global.index[0]).mean()))

        rf = RandomForestClassifier(n_estimators=400, max_depth=depth,
                                    min_samples_leaf=5, random_state=0,
                                    n_jobs=1)
        rf.fit(X[mt], y[mt])
        accs.append(float((rf.predict(X[me]) == y[me]).mean()))
    return (float(np.mean(accs)), float(np.mean(lbase)),
            float(np.mean(gbase)))


def main():
    log = C.Log("# 两套评估口径校准\n")
    log("> 7 折按类型切分（反事实推演，故意偏难）；随机折最接近线上\n")

    log("\n## 说明\n")
    log("- **折内基线**：用训练集的多数类猜测试集（我之前一直在用）")
    log("- **全局基线**：用全体数据的多数类（线上评分口径）")
    log("- 如果模型acc ≈ 全局基线，说明模型只是'全猜众数'\n")

    rows = []
    for q in BANDS:
        X, y, ids = get(q)
        depth = 10 if q == "q40" else 8

        # A. 反事实切分（现有 7 折）
        a = evaluate(X, y, ids, FOLDS, depth)

        # B. 随机 7 折（重复 5 次取平均）
        rb = []
        for seed in range(5):
            skf = StratifiedKFold(n_splits=7, shuffle=True, random_state=seed)
            sp = [(te, tr) for tr, te in skf.split(X, y)]
            rb.append(evaluate(X, y, ids, sp, depth))
        b = tuple(np.mean(rb, axis=0))

        # C. 排序折（按序号分块，模拟时间漂移）
        order = np.argsort(ids)
        chunks = np.array_split(order, 7)
        sp = []
        for i in range(7):
            te = chunks[i]
            tr = np.concatenate([chunks[j] for j in range(7) if j != i])
            sp.append((te, tr))
        c = evaluate(X, y, ids, sp, depth)

        # D. 留出 20% 重复 5 次（最接近线上"小样本"情形）
        rng = np.random.RandomState(0)
        rd = []
        for seed in range(5):
            perm = rng.permutation(len(y))
            ncut = max(1, int(0.2 * len(y)))
            te = perm[:ncut]
            tr = perm[ncut:]
            # 直接调
            vc_g = pd.Series(y).value_counts()
            vc_l = pd.Series(y[tr]).value_counts()
            gb = float((y[te] == vc_g.index[0]).mean())
            lb = float((y[te] == vc_l.index[0]).mean())
            rf = RandomForestClassifier(n_estimators=400, max_depth=depth,
                                        min_samples_leaf=5, random_state=0,
                                        n_jobs=1)
            rf.fit(X[tr], y[tr])
            rd.append(float((rf.predict(X[te]) == y[te]).mean()),
                      )
        d = (float(np.mean(rd)), None, None)

        rows.append((q, a, b, c, d))
        print(f"\n{q}:")
        print(f"  A 反事实折   acc={a[0]:.4f} 折内基={a[1]:.4f} 全局基={a[2]:.4f}")
        print(f"  B 随机7折    acc={b[0]:.4f} 折内基={b[1]:.4f} 全局基={b[2]:.4f}")
        print(f"  C 排序折     acc={c[0]:.4f} 折内基={c[1]:.4f} 全局基={c[2]:.4f}")
        print(f"  D 留出20%    acc={d[0]:.4f}")

    log("\n## 各档结果\n")
    log("| 档 | 切分 | 模型acc | 折内基线 | **全局基线(线上口径)** |")
    log("|---|---|---|---|---|")
    for q, a, b, c, dd in rows:
        for nm, r in [("**反事实7折**", a), ("随机7折", b),
                      ("排序折", c)]:
            log(f"| {q} | {nm} | {r[0]:.4f} | {r[1]:.4f} | "
                f"**{r[2]:.4f}** |")
        log(f"| {q} | 留出20%×5 | {dd[0]:.4f} | — | — |")

    log("\n## 三档均值（这是判断尺子的核心）\n")
    log("| 切分 | 模型acc | 折内基线 | **全局基线** | 模型−全局 |")
    log("|---|---|---|---|---|")
    for idx, nm in [(1, "**反事实7折**"), (2, "随机7折"), (3, "排序折")]:
        ma = np.mean([r[idx][0] for r in rows])
        ml = np.mean([r[idx][1] for r in rows])
        mg = np.mean([r[idx][2] for r in rows])
        log(f"| {nm} | {ma:.4f} | {ml:.4f} | **{mg:.4f}** | "
            f"{ma-mg:+.4f} |")
    md = np.mean([r[4][0] for r in rows])
    log(f"| 留出20%×5 | {md:.4f} | — | — | — |")

    log("\n## 关键对照\n")
    log("| 场景 | 本地算出 | 线上真实 |")
    log("|---|---|---|")
    log("| 全猜众数 | 见上表'全局基线' | 历史提交 0.3889–0.4222 |")
    log("| 我的模型(depth 8/8/10) | 见上表'模型acc' | **0.4667** |")

    log.save(os.path.join(PA.D_DIAG, "75_两套评估口径校准.md"))


if __name__ == "__main__":
    main()
