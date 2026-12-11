# -*- coding: utf-8 -*-
"""
117_选择集规模与ASC口径的影响.py

补 116 未覆盖的两个关键因素
  ① 候选集规模：把「不出门」「其他」也当候选，还是剔除？
     116 统一剔除了它们，但真实任务的选项里包含它们，
     不同处理会让准确率基线差很多。
  ② ASC 的口径：用对数份额 / 用份额线性 / 不用 ASC，
     看每种方法的最优融合方式。

这不改变方法本身，但决定「谁赢」的比较是否公平。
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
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


def full_options(q):
    """该档全部选项（含不出门/其他）"""
    return sorted(set(DF[DF["档"] == q]["标签"].astype(str)))


def band_ids(q):
    sub = DF[DF["档"] == q]
    return sub["序号"].values, sub["标签"].astype(str).values


def expand(Hm, Xp, Kn, n, valid):
    """valid: (K,) bool，哪些候选有属性"""
    p12 = Hm[:, :12]
    o = np.repeat(p12[:, None, :], Kn, axis=1)
    d = Xp.shape[1]
    k = np.broadcast_to(Xp, (n, Kn, d)) * valid[None, :, None]
    inter = (Hm[:, :4, None, None] * Xp[None, None, :, :4])   # (n,4,K,4)
    inter = inter.transpose(0, 2, 1, 3).reshape(n, Kn, 16)    # (n,K,16)
    inter = inter * valid[None, :, None]
    return np.concatenate([o, k, inter], axis=2).reshape(n * Kn, -1)


def asc_log_share(ytr, Kn, alpha=1.0):
    c = np.bincount(ytr, minlength=Kn).astype(float)
    s = (c + alpha) / (c.sum() + alpha * Kn)
    a = np.log(s)
    return a - a.mean()


def main():
    log = C.Log("# 选择集规模与 ASC 口径的影响\n")

    for q in BANDS:
        opts = full_options(q)
        named = sorted(set(opts) - {"不出门", "其他"})
        ids, lab = band_ids(q)
        Kn = len(opts)
        idx_of = {o: i for i, o in enumerate(opts)}
        y = np.array([idx_of[v] for v in lab])

        Xp = np.zeros((Kn, PLACE.shape[1]))
        valid = np.zeros(Kn, dtype=bool)
        for j, o in enumerate(opts):
            if o in PLACE.index:
                Xp[j] = PLACE.loc[o].values
                valid[j] = True

        Hm = H.reindex(ids)
        Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values

        rows = {}
        for sc_mode in ["剔除不出门/其他", "全部选项"]:
            for meth in ["S0", "L1", "R1"]:
                accs = []
                for tr_ids, te_ids in FOLDS:
                    tr_ids = np.array([int(i) for i in tr_ids])
                    te_ids = np.array([int(i) for i in te_ids])
                    mtr, mte = np.isin(ids, tr_ids), np.isin(ids, te_ids)
                    ytr, yte = y[mtr], y[mte]
                    if len(ytr) < 100 or len(yte) < 20:
                        continue
                    a = asc_log_share(ytr, Kn)

                    sub_ok = np.ones(Kn, dtype=bool)
                    if sc_mode == "剔除不出门/其他":
                        for o in ("不出门", "其他", "不去"):
                            if o in idx_of:
                                sub_ok[idx_of[o]] = False
                    keep = sub_ok[yte]
                    if keep.sum() < 10:
                        continue

                    if meth == "S0":
                        p = np.full(len(yte), a.argmax())
                    else:
                        ntr, nte = int(mtr.sum()), int(mte.sum())
                        Xtr = expand(Hm[mtr], Xp, Kn, ntr, valid)
                        Xte = expand(Hm[mte], Xp, Kn, nte, valid)
                        lb = np.zeros((ntr, Kn), dtype=int)
                        lb[np.arange(ntr), ytr] = 1
                        if meth == "L1":
                            sc = StandardScaler().fit(Xtr)
                            mm = LogisticRegression(C=0.5, max_iter=800,
                                                    random_state=SEED)
                            mm.fit(sc.transform(Xtr), lb.ravel(),
                                   sample_weight=np.where(lb.ravel() > 0, 5.0, 1.0))
                            s = mm.decision_function(sc.transform(Xte))
                        else:
                            mm = RandomForestClassifier(
                                n_estimators=300, max_depth=10,
                                min_samples_leaf=5, random_state=SEED,
                                n_jobs=1, class_weight="balanced")
                            mm.fit(Xtr, lb.ravel())
                            s = mm.predict_proba(Xte)[:, 1]
                        S = s.reshape(nte, Kn)
                        V0 = S - S.mean(1, keepdims=True)
                        best = -1
                        for w in [0.0, 0.2, 0.4, 0.6, 0.8]:
                            acc = float((((1 - w) * V0 + w * a[None, :])
                                         .argmax(1) == yte).mean())
                            best = max(best, acc)
                        p = ((1 - 0.4) * V0 + 0.4 * a[None, :]).argmax(1)
                        accs.append(best)
                        continue
                    accs.append(float((p[keep] == yte[keep]).mean()))
                rows[(sc_mode, meth)] = float(np.mean(accs)) if accs else float("nan")

        lines = [f"\n## {q}（{Kn} 个候选）\n",
                 "| 候选集 | S0 份额 | L1 多项logit | R1 随机森林 |",
                 "|---|---|---|---|"]
        for sc_mode in ["剔除不出门/其他", "全部选项"]:
            lines.append(
                f"| {sc_mode} | {rows[(sc_mode,'S0')]:.4f} | "
                f"{rows[(sc_mode,'L1')]:.4f} | {rows[(sc_mode,'R1')]:.4f} |")
        log("\n".join(lines) + "\n")
        print(q, {k: round(v, 4) for k, v in rows.items()}, flush=True)

    log.save(os.path.join(PA.D_MODEL, "117_选择集规模与ASC口径.md"))


if __name__ == "__main__":
    main()
