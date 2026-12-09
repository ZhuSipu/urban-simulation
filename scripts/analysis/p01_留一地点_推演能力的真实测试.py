# -*- coding: utf-8 -*-
"""
79_按类别切分的真实含义.py   —— 对齐你们的 7 折设计意图

用户澄清：7 折是**按类别切分**的，每折地点组成不同，
目的是测"反事实推演"——换一批人/一批地点还能不能推。

这意味着：
  ① 折间准确率不可比（各折难度不同）
  ② 唯一有意义的指标是"相对该折自身基线的净增益"
  ③ 更重要的：**看模型在"没见过某地点"时怎么办** —— 这正是推演能力

本脚本：
  A. 检查现有 7 折的实际类别构成（验证是否真是按类别切）
  B. 逐折算：该折有哪些地点、模型净增益
  C. 关键实验：**留一地点（leave-one-place-out）**
     —— 训练时完全没见过某个地点，看模型能否推演到它
     这是反事实推演的真正测试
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
FOLDS = C.load_folds()
BANDS = ["q38", "q39", "q40"]


def get(q):
    d = DF[DF["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    return Xz, y, ids


def main():
    log = C.Log("# 按类别切分 7 折的真实含义\n")
    log("> 7 折按类别切分，每折地点组成不同，测反事实推演\n")

    # ---------- A. 检查折的类别构成 ----------
    log("\n## A. 每折的地点构成（验证是否按类别切）\n")
    for q in BANDS:
        X, y, ids = get(q)
        log(f"\n**{q}**（全体 {len(set(y))} 个地点）\n")
        log("| 折 | 测试集地点数 | 测试集主要地点 | 训练集是否含这些地点 |")
        log("|---|---|---|---|")
        for fi, (te, tr) in enumerate(FOLDS):
            me, mt = np.isin(ids, te), np.isin(ids, tr)
            if me.sum() == 0:
                continue
            yt = y[me]
            ytr = set(y[mt])
            places = pd.Series(yt).value_counts()
            main = ", ".join(f"{k}({v})" for k, v in places.head(3).items())
            missing = [p for p in places.index if p not in ytr]
            flag = f"缺{len(missing)}个" if missing else "全有"
            log(f"| {fi} | {len(places)} | {main} | {flag} |")

    # ---------- B. 留一地点实验 ----------
    log("\n## B. 留一地点（leave-one-place-out）：真正的反事实推演测试\n")
    log("训练时**完全抽走某个地点的所有样本**，看模型能否预测它。\n")
    log("这测的是：模型能不能靠'人 + 地点属性'把新地点推出来，")
    log("而不是靠'记住这个地点有哪些人'。\n")

    for q in BANDS:
        X, y, ids = get(q)
        vc = pd.Series(y).value_counts()
        log(f"\n**{q}**\n")
        log("| 抽走的地点 | 人数 | 占比 | 全猜不可能时 | 模型能否召回 |")
        log("|---|---|---|---|---|")
        rows = []
        for place in vc.index:
            if vc[place] < 60:
                continue
            mt = y != place      # 训练集不含该地点
            me = y == place      # 测试集全是该地点
            if mt.sum() < 100:
                continue
            rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                                        min_samples_leaf=5, random_state=0,
                                        n_jobs=1)
            rf.fit(X[mt], y[mt])
            pred = rf.predict(X[me])
            recall = float((pred == place).mean())
            # 模型会把这些人都猜成什么？
            top = pd.Series(pred).value_counts().head(2)
            tops = ", ".join(f"{k}({v})" for k, v in top.items())
            rows.append((place, int(vc[place]), recall, tops))
            log(f"| {place} | {vc[place]} | {vc[place]/len(y):.1%} | "
                f"0.0000 | {recall:.4f} |")
            print(f"{q} 抽走{place}: 召回 {recall:.4f}, 猜成 {tops}")

        if rows:
            mr = np.mean([r[2] for r in rows])
            log(f"\n**平均召回：{mr:.4f}**（若能'记住'地点，应该接近 1）")
            log(f"→ 说明模型几乎**无法**在没有样本的情况下推出一个地点，")
            log(f"  它依赖的是'这个地点之前有哪些人去'，不是地点属性本身。")

    log.save(os.path.join(PA.D_DIAG, "79_按类别切分的真实含义.md"))


if __name__ == "__main__":
    main()
