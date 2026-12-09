# -*- coding: utf-8 -*-
"""
57_q40深度优化.py   —— 把唯一有信号的这一档推到底

56 结果：q40 净增益 +0.0251（全部79维 RF，100% 折为正）

本轮尝试四种针对性改进：

1. **剔除「不出门/其他」的干扰**
   q40 的「其他」占 16.1%，它是独立的候选，但它的选择机制
   和其他地点完全不同（不是"去哪"，而是"不去"）。
   拆成两阶段：先判去不去，再判去哪。

2. **开销是最强的轴**
   47 显示 q40 里 3 个地点（三里屯+0.367、国贸+0.337、故宫−0.269）
   都由「开销」驱动。用开销做显式分段，每段独立建模。

3. **非对称损失**
   准确率评分下，猜大类永远安全。但 q40 的众数只有 24.4%，
   意味着 75.6% 的人不是西单。风险比 q38 小得多。
   试更大胆的改判。

4. **类别权重**
   给稀有类更高权重，让模型不总是退化为猜西单。
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from 公共 import paths as PA  # noqa: E402
from 公共 import core as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

warnings.filterwarnings("ignore")

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
FOLDS = C.load_folds()


def get_q40():
    d = DF[DF["档"] == "q40"]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids].copy()
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0)
    return X, Xz, y, ids, list(dict.fromkeys(d["标签"]))


def evaluate(predict_fn, y, ids):
    accs, bases = [], []
    for te, tr in FOLDS:
        m_tr, m_te = np.isin(ids, tr), np.isin(ids, te)
        if m_tr.sum() == 0 or m_te.sum() == 0:
            continue
        vc = pd.Series(y[m_tr]).value_counts()
        bases.append(float((y[m_te] == vc.index[0]).mean()))
        accs.append(float((predict_fn(m_tr, m_te) == y[m_te]).mean()))
    a, b = float(np.mean(accs)), float(np.mean(bases))
    pos = float(np.mean([x > z for x, z in zip(accs, bases)]))
    return a, b, a - b, pos


def main():
    log = C.Log("# q40 深度优化\n")
    log("> 56 的最好配置：全部79维 RF-d6，净增益 +0.0251（100% 折为正）\n")

    X, Xz, y, ids, names = get_q40()
    NOTHING = ["不出门", "其他"]
    is_away = ~np.isin(y, NOTHING)
    log(f"- 出门者 {is_away.sum()} / {len(y)} = {is_away.mean():.1%}\n")

    Xv = Xz.values
    results = {}

    # ---------- 基线：56 最好 ----------
    def pA(m_tr, m_te):
        m = RandomForestClassifier(n_estimators=500, max_depth=6,
                                   min_samples_leaf=10, random_state=0,
                                   n_jobs=1).fit(Xv[m_tr], y[m_tr])
        return m.predict(Xv[m_te])
    results["基准(全部79维RF-d6)"] = evaluate(pA, y, ids)

    # ---------- 1. 两阶段：先出门再选地 ----------
    def pB(m_tr, m_te):
        # 阶段1：出门 or 不出门
        st = np.where(is_away, "出门", "不出门")
        m1 = RandomForestClassifier(n_estimators=400, max_depth=5,
                                    min_samples_leaf=15, random_state=0,
                                    n_jobs=1).fit(Xv[m_tr], st[m_tr])
        s1 = m1.predict(Xv[m_te])
        # 阶段2：只在出门者里选地点
        tr2 = m_tr & is_away
        out = np.array(["不出门"] * m_te.sum(), dtype=object)
        away_idx = np.where(s1 == "出门")[0]
        if len(away_idx) > 0 and tr2.sum() > 10:
            m2 = RandomForestClassifier(n_estimators=400, max_depth=6,
                                        min_samples_leaf=10, random_state=0,
                                        n_jobs=1)
            m2.fit(Xv[tr2], y[tr2])
            out[away_idx] = m2.predict(Xv[m_te][away_idx])
        return out
    results["两阶段(出门→地点)"] = evaluate(pB, y, ids)

    # ---------- 2. 剔除不出门后单独评估地点 ----------
    def pC(m_tr, m_te):
        tr2 = m_tr & is_away
        m = RandomForestClassifier(n_estimators=500, max_depth=6,
                                   min_samples_leaf=10, random_state=0,
                                   n_jobs=1)
        m.fit(Xv[tr2], y[tr2])
        return m.predict(Xv[m_te])
    results["只在出门者上训练"] = evaluate(pC, y, ids)

    # ---------- 3. 类别权重 ----------
    for wname, wv in [("balanced", "balanced"),
                      ("sqrt", {c: 1 / np.sqrt(max(n, 1))
                                for c, n in pd.Series(y).value_counts().items()})]:
        def pD(m_tr, m_te, wv=wv):
            m = RandomForestClassifier(n_estimators=500, max_depth=6,
                                       min_samples_leaf=10,
                                       class_weight=wv, random_state=0,
                                       n_jobs=1).fit(Xv[m_tr], y[m_tr])
            return m.predict(Xv[m_te])
        results[f"类别权重-{wname}"] = evaluate(pD, y, ids)

    # ---------- 4. 全深度 ----------
    for d, lf in [(10, 3), (12, 3), (8, 3), (7, 5)]:
        def pE(m_tr, m_te, d=d, lf=lf):
            m = RandomForestClassifier(n_estimators=500, max_depth=d,
                                       min_samples_leaf=lf, random_state=0,
                                       n_jobs=1).fit(Xv[m_tr], y[m_tr])
            return m.predict(Xv[m_te])
        results[f"RF-d{d}-leaf{lf}"] = evaluate(pE, y, ids)

    # ---------- 5. 按开销分段 ----------
    if "开销" in X.columns:
        ov = X["开销"].values
        q1, q2 = np.percentile(ov, [33, 67])
        seg = np.digitize(ov, [q1, q2])

        def pF(m_tr, m_te):
            # 用局部索引：m_tr / m_te 是全长布尔，需转成子数组位置
            te_pos = np.where(m_te)[0]
            out = np.array(["西单"] * len(te_pos), dtype=object)
            seg_te = seg[te_pos]
            for sv in np.unique(seg):
                a = m_tr & (seg == sv)
                loc = np.where(seg_te == sv)[0]
                if loc.size == 0:
                    continue
                if a.sum() < 60 or len(set(y[a])) < 2:
                    out[loc] = "西单"
                    continue
                m = RandomForestClassifier(n_estimators=300, max_depth=5,
                                           min_samples_leaf=8,
                                           random_state=0, n_jobs=1)
                m.fit(Xv[a], y[a])
                out[loc] = m.predict(Xv[te_pos[loc]])
            return out
        results["按开销分段建模"] = evaluate(pF, y, ids)

    log("\n## 结果\n")
    log("| 配置 | 准确率 | 基线 | **净增益** | 正增益折比例 |")
    log("|---|---|---|---|---|")
    for nm, (a, b, net, pos) in sorted(results.items(), key=lambda x: -x[1][2]):
        log(f"| {nm} | {a:.4f} | {b:.4f} | **{net:+.4f}** | {pos:.0%} |")
        print(f"{nm}: acc={a:.4f} 净增益={net:+.4f} 正折={pos:.0%}")

    best = max(results.items(), key=lambda x: x[1][2])
    log(f"\n**最好：{best[0]}，准确率 {best[1][0]:.4f}，"
        f"净增益 {best[1][2]:+.4f}，正增益折 {best[1][3]:.0%}**")

    q40best = best[1][0]
    log(f"\n**三档均值（q40={q40best:.4f}）= "
        f"{(0.6316 + 0.2708 + q40best)/3:.4f}**")

    log.save(os.path.join(PA.D_MODEL, "57_q40深度优化.md"))


if __name__ == "__main__":
    main()
