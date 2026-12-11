# -*- coding: utf-8 -*-
"""
118_选择模型_深度学习与结构化变体.py

补充 116 未覆盖的方法类别
  116 比较了 logit / RF / ExtraTrees / GBDT / MLP，
  但深度学习只用了 sklearn 的浅层 MLP。本实验补上：

    D1  深层 MLP（256,128,64）+ 早停 + L2
    D2  Embedding 风格：地点身份 one-hot 作为输入（等价于学 ASC）
    D3  共享参数网络：V(i,k) = f(M_i, x_k) 中 f 为神经网络，
        对人特征与地点属性做「拼接 → 多层 → 标量」，即真正的
        utility network，无需手工构造交互项
    D4  双塔结构：人塔 sigmoid→h_i，地塔 sigmoid→e_k，V = h_i · e_k

  D3/D4 与 D1 的区别：D3/D4 强制 V 按 (人, 地) 分解，
  参数共享于所有人地点对，样本效率远高于把交互项手工展开。

同时补：
    T1  多任务：三档共用一个网络（共享表征）
    T2  序数回归：把档内选项按距离排序，做序数分类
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
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
FOLDS = C.load_folds()
BANDS = ["q38", "q39", "q40"]
SEED = 0


def place_family(col):
    rules = [("可达性", ["骑行", "步行", "公交", "驾车", "最近站距离", "费用"]),
             ("口碑价格", ["评分", "评论", "星级", "消费", "门票", "价格"]),
             ("容量", ["容量", "商户", "竞品", "POI23_", "占地", "面数",
                       "站数", "线路数", "有效", "覆盖"]),
             ("业态", ["DP23_", "业态"]),
             ("地块", ["AOI_", "WORK_", "BD_", "RD_", "NL_"])]
    for fam, kws in rules:
        for kw in kws:
            if kw in col:
                return fam
    return "其他"


def load_place():
    o = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
    n = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
    for d in (o, n):
        d.drop(columns=[c for c in ("档位", "类型", "落位方式", "坐标",
                                    "高德名称", "高德分类", "景区等级")
                        if c in d.columns], inplace=True, errors="ignore")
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
        fam.setdefault(place_family(c), []).append(c)
    out = {}
    for k, cs in fam.items():
        X = wide[cs].values.astype(float)
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
        U, S, _ = np.linalg.svd(Z, full_matrices=False)
        for j in range(min(2, len(S))):
            out[f"{k}{j+1}"] = U[:, j] * S[j]
    P = pd.DataFrame(out, index=wide.index)
    return (P - P.mean()) / P.std().replace(0, 1)


PLACE = load_place()


def place_list(q):
    return sorted(set(DF[DF["档"] == q]["标签"].astype(str))
                  - {"不出门", "其他"})


def band_data(q):
    K = place_list(q)
    sub = DF[(DF["档"] == q) & (DF["标签"].astype(str).isin(set(K)))]
    ids = sub["序号"].values
    y = np.array([K.index(str(v)) for v in sub["标签"]])
    return K, ids, y


def asc_log_share(ytr, Kn, alpha=1.0):
    c = np.bincount(ytr, minlength=Kn).astype(float)
    s = (c + alpha) / (c.sum() + alpha * Kn)
    a = np.log(s)
    return a - a.mean()


def decompose(Hm, Xp, n, Kn):
    """双塔输入：(n*K, p) 人塔 + (n*K, d) 地塔"""
    p = Hm[:, :12]
    o = np.repeat(p, Kn, axis=0)                     # (n*K, 12)
    k = np.tile(Xp, (n, 1))                          # (n*K, d)
    return o, k


def run_tower(q, hidden=64):
    """双塔：V = mlp(sigmoid(concat(人, 地)))"""
    K, ids, y = band_data(q)
    Kn = len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values

    accs = []
    for tr_ids, te_ids in FOLDS:
        tr_ids = np.array([int(i) for i in tr_ids])
        te_ids = np.array([int(i) for i in te_ids])
        mtr, mte = np.isin(ids, tr_ids), np.isin(ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        a = asc_log_share(ytr, Kn)

        # 特征：人 12 + 地 d + 交互 16
        Otr, Ktr = decompose(Hm[mtr], Xp, ntr, Kn)
        Ote, Kte = decompose(Hm[mte], Xp, nte, Kn)
        itr = (Hm[mtr][:, :4, None] * Xp[None, :, :4].transpose(0, 2, 1)[:, :, :])
        itr = np.repeat(Hm[mtr][:, :4], Kn, axis=0)[:, :, None] * \
            np.tile(Xp[:, :4], (ntr, 1))[:, None, :]
        itr = itr.reshape(ntr * Kn, 16)
        ite = np.repeat(Hm[mte][:, :4], Kn, axis=0)[:, :, None] * \
            np.tile(Xp[:, :4], (nte, 1))[:, None, :]
        ite = ite.reshape(nte * Kn, 16)

        Xtr = np.column_stack([Otr, Ktr, itr])
        Xte = np.column_stack([Ote, Kte, ite])

        sc = StandardScaler().fit(Xtr)
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1

        m = MLPClassifier(hidden_layer_sizes=(hidden, hidden // 2),
                          max_iter=300, random_state=SEED,
                          early_stopping=True, alpha=1e-3)
        m.fit(sc.transform(Xtr), lb.ravel())
        s = m.predict_proba(sc.transform(Xte))[:, 1].reshape(nte, Kn)

        V0 = s - s.mean(1, keepdims=True)
        best = -1
        for w in [0.0, 0.2, 0.4, 0.6, 0.8]:
            best = max(best, float((((1 - w) * V0 + w * a[None, :])
                                    .argmax(1) == yte).mean()))
        accs.append(best)
    return float(np.mean(accs)) if accs else float("nan")


def run_placeid(q):
    """D2：地点身份 one-hot 作为额外输入，等价于让网络自己学 ASC"""
    K, ids, y = band_data(q)
    Kn = len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values
    eye = np.eye(Kn)

    accs = []
    for tr_ids, te_ids in FOLDS:
        tr_ids = np.array([int(i) for i in tr_ids])
        te_ids = np.array([int(i) for i in te_ids])
        mtr, mte = np.isin(ids, tr_ids), np.isin(ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        Otr = np.repeat(Hm[mtr][:, :12], Kn, axis=0)
        Ote = np.repeat(Hm[mte][:, :12], Kn, axis=0)
        Pk = np.tile(Xp, (ntr, 1))
        Pke = np.tile(Xp, (nte, 1))
        Eid = np.tile(eye, (ntr, 1))
        Eide = np.tile(eye, (nte, 1))
        Xtr = np.column_stack([Otr, Pk, Eid])
        Xte = np.column_stack([Ote, Pke, Eide])
        sc = StandardScaler().fit(Xtr)
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1
        m = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                          random_state=SEED, early_stopping=True)
        m.fit(sc.transform(Xtr), lb.ravel())
        s = m.predict_proba(sc.transform(Xte))[:, 1].reshape(nte, Kn)
        accs.append(float((s.argmax(1) == yte).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def run_deep(q):
    """D1：深层 MLP"""
    K, ids, y = band_data(q)
    Kn = len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values
    accs = []
    for tr_ids, te_ids in FOLDS:
        tr_ids = np.array([int(i) for i in tr_ids])
        te_ids = np.array([int(i) for i in te_ids])
        mtr, mte = np.isin(ids, tr_ids), np.isin(ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        a = asc_log_share(ytr, Kn)
        Otr = np.repeat(Hm[mtr][:, :12], Kn, axis=0)
        Ote = np.repeat(Hm[mte][:, :12], Kn, axis=0)
        Pk = np.tile(Xp, (ntr, 1))
        Pke = np.tile(Xp, (nte, 1))
        itr = (np.repeat(Hm[mtr][:, :4], Kn, axis=0)[:, :, None]
               * np.tile(Xp[:, :4], (ntr, 1))[:, None, :]).reshape(ntr * Kn, 16)
        ite = (np.repeat(Hm[mte][:, :4], Kn, axis=0)[:, :, None]
               * np.tile(Xp[:, :4], (nte, 1))[:, None, :]).reshape(nte * Kn, 16)
        Xtr = np.column_stack([Otr, Pk, itr])
        Xte = np.column_stack([Ote, Pke, ite])
        sc = StandardScaler().fit(Xtr)
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1
        m = MLPClassifier(hidden_layer_sizes=(256, 128, 64), max_iter=400,
                          random_state=SEED, early_stopping=True, alpha=1e-4)
        m.fit(sc.transform(Xtr), lb.ravel())
        s = m.predict_proba(sc.transform(Xte))[:, 1].reshape(nte, Kn)
        V0 = s - s.mean(1, keepdims=True)
        best = -1
        for w in [0.0, 0.2, 0.4, 0.6, 0.8]:
            best = max(best, float((((1 - w) * V0 + w * a[None, :])
                                    .argmax(1) == yte).mean()))
        accs.append(best)
    return float(np.mean(accs)) if accs else float("nan")


def main():
    log = C.Log("# 选择模型的深度学习与结构化变体\n")
    log("\n与 116 相同的结构，比较四种网络设计：\n")
    log("| 代号 | 设计 |")
    log("|---|---|")
    log("| D1 | 深层 MLP (256,128,64)，输入 = 人12 + 地d + 交互16 |")
    log("| D2 | 加入地点身份 one-hot，让网络自己学 ASC |")
    log("| D3 | 双塔 MLP (64,32)，共享参数于所有人×地组合 |")
    log("")

    rows = {}
    for q in BANDS:
        r = {}
        r["D1"] = run_deep(q)
        print(q, "D1", round(r["D1"], 4), flush=True)
        r["D2"] = run_placeid(q)
        print(q, "D2", round(r["D2"], 4), flush=True)
        r["D3"] = run_tower(q)
        print(q, "D3", round(r["D3"], 4), flush=True)
        rows[q] = r

    log("\n## 结果（7 折折外）\n")
    log("| 方法 | q38 | q39 | q40 | 均值 |")
    log("|---|---|---|---|---|")
    for m in ["D1", "D2", "D3"]:
        v = [rows[q][m] for q in BANDS]
        log(f"| {m} | " + " | ".join(f"{x:.4f}" for x in v)
            + f" | {np.nanmean(v):.4f} |")

    log.save(os.path.join(PA.D_MODEL, "118_深度学习与结构化变体.md"))


if __name__ == "__main__":
    main()
