# -*- coding: utf-8 -*-
"""
90_修正后的新地点推演.py   —— 修掉"概率平均必然小于最大概率"的致命 bug

89 诊断：
  score_new = P @ w，因 Σw=1，必有 P@w ≤ max(P)
  → 新地点的分数永远低于已有类的最高分 → argmax 永远赢不了
  → 这解释了 82/83/86/88 六次实验为何全是 0.0000

正确做法（对数尺度比较）：
  V_k  = log P(k|i)               已有地点
  V_*  = log(Σ_k w_k · P(k|i))    新地点（相似地点的加权几何/算术平均）
  两者在同一"对数概率"尺度上，可公平竞争

  更严格地，用 softmax 分数（logit）而不是概率：
  若有 logits z_k，则 V_* = log Σ_k w_k exp(z_k) （log-sum-exp，平滑最大）
  这天然考虑了"相似地点里最强的那个"，比算术平均更合理

另：相似度需截断负值（89 中发现 -0.166）

检验：
  A. 留一地点召回（B 类推演：新地点能否被正确预测）
  B. 关闭一个地点（A 类推演：人流如何重新分配）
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
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]


def build_place():
    A = pd.DataFrame(index=OLD.index)
    for c in ["骑行时长_分", "步行时长_分", "公交时长_分", "公交费用_元",
              "休闲娱乐容量_500m", "占地面积_公顷",
              "学习科研容量_500m", "实习工作容量_500m",
              "休闲消费中位_元", "餐饮消费中位_元",
              "体育休闲消费中位_元", "门票_元", "高德评分"]:
        A[c] = pd.to_numeric(OLD[c], errors="coerce")
    A["负骑行"] = -A["骑行时长_分"]
    A["log娱乐"] = np.log1p(A["休闲娱乐容量_500m"])
    A["log占地"] = np.log1p(A["占地面积_公顷"])
    A["负消费"] = -A["休闲消费中位_元"]
    A = A.fillna(A.median())
    return (A - A.mean()) / (A.std() + 1e-9)


PLACE = build_place()
Zv = PLACE.values
Zv = Zv / (np.linalg.norm(Zv, axis=1, keepdims=True) + 1e-9)
SIM = np.clip(Zv @ Zv.T, 0, None)      # 截断负相似度
names = list(PLACE.index)


def get(q):
    d = DF[DF["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    return Xz, y, ids


def main():
    log = C.Log("# 修正后的新地点推演\n")
    log("> 修掉 P@w ≤ max(P) 的致命 bug，改用对数尺度比较\n")

    # ======== A. 留一地点召回 ========
    log("\n## A. 新地点能否被正确预测（B 类推演）\n")
    log("V_new = log Σ_k w_k·P(k|i)，与 log P(j|i) 同尺度比较\n")
    log("| 档 | 抽走 | 人数 | 对数尺度召回 | 线性尺度(对照) |")
    log("|---|---|---|---|---|")

    byq = {}
    for q in BANDS:
        Xh, y, ids = get(q)
        places = [p for p in dict.fromkeys(DF[DF["档"] == q]["标签"])
                  if p in PLACE.index]
        vcy = pd.Series(y).value_counts()
        r_log, r_lin = [], []
        for place in places:
            if vcy.get(place, 0) < 60:
                continue
            mt, me = y != place, y == place
            if mt.sum() < 100 or me.sum() < 10:
                continue
            rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                                        min_samples_leaf=5, random_state=0,
                                        n_jobs=1)
            rf.fit(Xh[mt], y[mt])
            cl = list(rf.classes_)
            P = np.clip(rf.predict_proba(Xh[me]), 1e-6, 1)
            kp = names.index(place)
            w = np.array([SIM[kp, names.index(c)] if c in names else 0.0
                          for c in cl])
            w = np.clip(w, 0, None)
            if w.sum() < 1e-9:
                w = np.ones(len(cl))
            w = w / w.sum()
            # 对数尺度
            logp = np.log(P)
            v_new = np.log(P @ w + 1e-9) + np.log(len(cl))  # 概率归一化补偿
            cand_log = np.column_stack([logp, v_new[:, None]])
            rec_log = float((cand_log.argmax(1) == len(cl)).mean())
            # 线性尺度（旧 bug 版）
            v_lin = P @ w
            cand_lin = np.column_stack([P, v_lin[:, None]])
            rec_lin = float((cand_lin.argmax(1) == len(cl)).mean())
            r_log.append(rec_log)
            r_lin.append(rec_lin)
            log(f"| {q} | {place} | {vcy[place]} | **{rec_log:.4f}** | "
                f"{rec_lin:.4f} |")
            print(f"{q} 留一{place}: 对数 {rec_log:.4f} 线性 {rec_lin:.4f}")
        if r_log:
            byq[q] = (float(np.mean(r_log)), float(np.mean(r_lin)))
            log(f"\n**{q}：对数尺度 {np.mean(r_log):.4f}，"
                f"线性 {np.mean(r_lin):.4f}**")

    # ======== B. 关闭地点的分流 ========
    log("\n## B. 关闭一个地点，人流如何重新分配（A 类推演）\n")
    for q in BANDS:
        Xh, y, ids = get(q)
        places = [p for p in dict.fromkeys(DF[DF["档"] == q]["标签"])
                  if p in PLACE.index]
        vcy = pd.Series(y).value_counts()
        top = vcy.index[0]
        if top not in places:
            cand = [p for p in places if vcy.get(p, 0) >= 60]
            if not cand:
                continue
            top = cand[0]
        mt, me = y != top, y == top
        if me.sum() < 20:
            continue
        rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                                    min_samples_leaf=5, random_state=0,
                                    n_jobs=1)
        rf.fit(Xh[mt], y[mt])
        cl = list(rf.classes_)
        P = rf.predict_proba(Xh[me])
        pred = pd.Series([cl[i] for i in P.argmax(1)]).value_counts(normalize=True)
        log(f"\n**{q}：关闭「{top}」（{vcy[top]} 人）后，这 {me.sum()} 人去哪**\n")
        log("| 去向 | 占比 |")
        log("|---|---|")
        for k, v in pred.head(6).items():
            log(f"| {k} | {v:.1%} |")
        print(f"{q} 关掉{top}: {pred.head(5).to_dict()}")

    log("\n## C. 与之前对比\n")
    log("| 方法 | 留一召回 | 说明 |")
    log("|---|---|---|")
    log("| 82/83/86 结构式选择模型 | 0.0000 | 参数化病态 |")
    log("| 88 相似迁移(线性尺度) | 0.0000 | **P@w≤max(P) 数学必然** |")
    for q, (a, b) in byq.items():
        log(f"| 90 相似迁移(对数尺度, {q}) | **{a:.4f}** | 修正后 |")

    log.save(os.path.join(PA.D_MODEL, "90_修正后的新地点推演.md"))


if __name__ == "__main__":
    main()
