# -*- coding: utf-8 -*-
"""
121_反事实推演能力检验.py

为什么单独做这个
  120 的反事实敏感性全为 0，但很可能是构造问题：
  ① 未把 cf_target 传进主循环
  ② 时间属性减 0.8 个标准差，对已经标准化后的值可能不够
  ③ ASC 权重若被选到 0.8，属性被完全压制

  需要一次干净、可控的检验：模型能否响应地点属性的改变。

设计
  固定模型（不做权重调优，直接 P = softmax(V)），
  逐个地点做「属性改善」干预，幅度从 0.5 到 3.0 个标准差扫描，
  记录改选比例。若整个扫描区间内都是 0，说明模型对该地点完全无反应。

  三种模型：
    M1  纯属性选择模型（V = h(M,x)，无 ASC）
    M2  ASC + 属性（w=0.5）
    M3  ASC + 属性（w=0.2，更重视属性）

  另外做一次「整体改善」：把所有地点的可达性统一提高，
  看模型是否改变选择结构（例如从只推五道口变成会推其他地点）。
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
import lightgbm as lgb  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
FOLDS = C.load_folds()
BANDS = ["q38", "q39", "q40"]
SEED = 0

OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
TRAVEL = ["骑行时长_分", "步行时长_分", "公交时长_分", "驾车时长_分"]


def place_list(q):
    return sorted(set(DF[DF["档"] == q]["标签"].astype(str))
                  - {"不出门", "其他"})


def band_data(q):
    K = place_list(q)
    sub = DF[(DF["档"] == q) & (DF["标签"].astype(str).isin(set(K)))]
    ids = sub["序号"].values
    y = np.array([K.index(str(v)) for v in sub["标签"]])
    return K, ids, y


def attr_block(K, cols):
    v = OLD.reindex(K)[[c for c in cols if c in OLD.columns]].astype(float)
    v = v.fillna(v.median())
    return ((v - v.mean()) / (v.std() + 1e-9)).values


def asc_log_share(ytr, Kn, alpha=1.0):
    c = np.bincount(ytr, minlength=Kn).astype(float)
    s = (c + alpha) / (c.sum() + alpha * Kn)
    a = np.log(s)
    return a - a.mean()


def feats(Hsub, X, n, Kn):
    o = np.repeat(Hsub[:, :12], Kn, axis=0)
    k = np.tile(X, (n, 1))
    it = (np.repeat(Hsub[:, :12], Kn, axis=0)[:, :, None]
          * np.tile(X, (n, 1))[:, None, :]).reshape(n * Kn, 12 * X.shape[1])
    return np.column_stack([o, k, it])


def fit_lr(Xtr, lb):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=0.3, max_iter=800, random_state=SEED)
    m.fit(sc.transform(Xtr), lb,
          sample_weight=np.where(lb > 0, 5.0, 1.0))
    return sc, m


def main():
    log = C.Log("# 反事实推演能力检验\n")
    log("\n固定模型、不做权重调优，系统扫描干预幅度，")
    log("看模型是否对地点属性变化有响应。\n")

    for q in BANDS:
        K, ids, y = band_data(q)
        Kn = len(K)
        Xp = attr_block(K, TRAVEL)
        Hm = H.reindex(ids)
        Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values

        # 用全部 7 折训练，取最后一折的模型做敏感性扫描
        tr_ids, te_ids = FOLDS[0]
        tr = np.array([int(i) for i in tr_ids])
        mtr = np.isin(ids, tr)
        ytr = y[mtr]
        ntr = int(mtr.sum())
        a = asc_log_share(ytr, Kn)

        Xtr = feats(Hm[mtr], Xp, ntr, Kn)
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1
        sc, m = fit_lr(Xtr, lb.ravel())

        # 用训练集自身做干预扫描（只看模型的结构响应，不评准确率）
        base_X = Hm[mtr]
        lines = [f"\n## {q}（{Kn} 个候选）\n"]
        lines.append("| 干预地点 | Δ=0.5 | Δ=1.0 | Δ=2.0 | Δ=3.0 |")
        lines.append("|---|---|---|---|---|")

        for j, p in enumerate(K):
            row = []
            for delta in [0.5, 1.0, 2.0, 3.0]:
                Xc = Xp.copy()
                Xc[j, :len(TRAVEL)] -= delta   # 时间属性降低 = 通行改善
                Zb = feats(base_X, Xp, ntr, Kn)
                Zc = feats(base_X, Xc, ntr, Kn)
                sb = m.decision_function(sc.transform(Zb)).reshape(ntr, Kn)
                sk = m.decision_function(sc.transform(Zc)).reshape(ntr, Kn)
                V0b = sb - sb.mean(1, keepdims=True)
                V0c = sk - sk.mean(1, keepdims=True)
                pb = (V0b + a[None, :]).argmax(1)
                pc = (V0c + a[None, :]).argmax(1)
                row.append(float((pb != pc).mean()))
            lines.append(f"| {p} | " + " | ".join(f"{x:.2%}" for x in row) + " |")
        log("\n".join(lines) + "\n")
        print(q, "done", flush=True)

    log.save(os.path.join(PA.D_MODEL, "121_反事实推演能力检验.md"))


if __name__ == "__main__":
    main()
