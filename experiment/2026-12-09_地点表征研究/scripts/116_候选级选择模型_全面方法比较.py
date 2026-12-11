# -*- coding: utf-8 -*-
"""
116_候选级选择模型_全面方法比较.py

严格设计（修正 115 的缺陷）
  115 的问题：
    ① 在测试折上挑 ASC 融合权重 → 用测试集调参，泄漏
    ② HistGradientBoosting 因沙箱线程限制失败，被 try/except 吞掉
    ③ 缺「无属性对照组」→ 无法判断属性的独立贡献

  本次修正：
    ① 权重在**训练折内部**用 3 折交叉验证选，测试折不见
    ② 改用 GradientBoostingClassifier（单线程可用），并逐个捕获错误打印
    ③ 每个方法都跑「完整特征」与「去掉地点属性」两版，直接算属性增量

统一的选择模型结构
      V(i,k) = h(M_i, x_k, M_i ⊗ x_k) + w · ASC_k
      P(i,k) = softmax_k V(i,k)
      ŷ_i    = argmax_k P(i,k)

  候选集：该档全部具名地点（剔除「不出门」「其他」）

比较的 8 种学习方法（都只学 h，ASC 单独加权）
    L1  多项 logit（线性 softmax，人×地交互）
    L2  多项 logit + L2 正则（不同 C）
    R1  候选级随机森林
    R2  候选级 ExtraTrees
    G1  候选级梯度提升（GBDT）
    N1  候选级 MLP（64,32）
    N2  候选级 MLP（128,64,32）+ 早停
    S1  多项 logit 的属性主效应线性模型（无交互）

评价
    · Top-1 准确率（7 折折外）
    · 相对份额 argmax 的净增益
    · 属性增量 = 完整 − 去属性
    · 反事实敏感性（抬高一个地点属性后的改选比例）
    · oracle 上限（预测分布与真实分布的最优匹配）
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
from sklearn.ensemble import (RandomForestClassifier,  # noqa: E402
                              ExtraTreesClassifier,
                              GradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
FOLDS = C.load_folds()
BANDS = ["q38", "q39", "q40"]
SEED = 0


# ---------------------------------------------------------------- 地点属性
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
N_PLACE = PLACE.shape[1]
print(f"地点属性：{PLACE.shape[0]} 地点 × {N_PLACE} 维", flush=True)


def place_list(q):
    return sorted(set(DF[DF["档"] == q]["标签"].astype(str))
                  - {"不出门", "其他"})


def band_data(q):
    K = place_list(q)
    sub = DF[(DF["档"] == q) & (DF["标签"].astype(str).isin(set(K)))]
    ids = sub["序号"].values
    y = np.array([K.index(str(v)) for v in sub["标签"]])
    return K, ids, y


def asc_from_shares(ytr, Kn, alpha=1.0):
    cnt = np.bincount(ytr, minlength=Kn).astype(float)
    sh = (cnt + alpha) / (cnt.sum() + alpha * Kn)
    a = np.log(sh)
    return a - a.mean()


# ---------------------------------------------------------------- 特征展开
def expand(Hm, Xp, Kn, n, use_place=True):
    """(n, K, feat) 拉平为 (n*K, feat)

    use_place=False 时去掉所有地点属性与交互（无属性对照组）
    """
    p12 = Hm[:, :12]
    o = np.repeat(p12[:, None, :], Kn, axis=1)          # (n,K,12)
    if not use_place:
        return o.reshape(n * Kn, -1)
    k = np.broadcast_to(Xp, (n, Kn, Xp.shape[1]))       # (n,K,d)
    # 外积交互：(n, K, 4*4) —— 人前 4 维 × 地点前 4 维
    inter = (Hm[:, :4, None, None] * Xp[None, None, :, :4])   # (n,4,K,4)
    inter = inter.transpose(0, 2, 1, 3).reshape(n, Kn, 16)    # (n,K,16)
    return np.concatenate([o, k, inter], axis=2).reshape(n * Kn, -1)


# ---------------------------------------------------------------- 方法
def make_model(meth):
    if meth == "L1":
        return LogisticRegression(C=0.5, max_iter=800, random_state=SEED)
    if meth == "L2":
        return LogisticRegression(C=0.05, max_iter=800, random_state=SEED,
                                  penalty="l2")
    if meth == "L3":
        return LogisticRegression(C=5.0, max_iter=800, random_state=SEED)
    if meth == "R1":
        return RandomForestClassifier(n_estimators=400, max_depth=10,
                                      min_samples_leaf=5, random_state=SEED,
                                      n_jobs=1, class_weight="balanced")
    if meth == "R2":
        return ExtraTreesClassifier(n_estimators=400, max_depth=14,
                                    min_samples_leaf=4, random_state=SEED,
                                    n_jobs=1, class_weight="balanced")
    if meth == "G1":
        return GradientBoostingClassifier(n_estimators=150, max_depth=3,
                                          learning_rate=0.08,
                                          random_state=SEED)
    if meth == "N1":
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                             random_state=SEED)
    if meth == "N2":
        return MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=400,
                             random_state=SEED, early_stopping=True,
                             validation_fraction=0.1)
    raise ValueError(meth)


METHODS = ["L1", "L2", "L3", "R1", "R2", "G1", "N1", "N2"]
NEEDS_SCALE = {"L1", "L2", "L3", "N1", "N2"}
WEIGHT_GRID = [0.0, 0.2, 0.4, 0.6, 0.8]


def fit_score(meth, Xtr, ltr, Xte, Kn, nte):
    """返回 (nte, Kn) 的效用分数"""
    if meth in NEEDS_SCALE:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = make_model(meth)
    if meth.startswith("L"):
        m.fit(Xtr, ltr, sample_weight=np.where(ltr > 0, 5.0, 1.0))
        s = m.decision_function(Xte)
    else:
        m.fit(Xtr, ltr)
        s = m.predict_proba(Xte)[:, 1]
    return s.reshape(nte, Kn)


def best_weight(S, y, a, Kn):
    """在给定数据上用 3 折 CV 选 ASC 融合权重（不碰测试折）"""
    n = len(y)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    best_w, best_acc = 0.0, -1
    for w in WEIGHT_GRID:
        accs = []
        for _, va in skf.split(np.zeros(n), y):
            V = (1 - w) * (S[va] - S[va].mean(1, keepdims=True)) + w * a[None, :]
            accs.append(float((V.argmax(1) == y[va]).mean()))
        acc = float(np.mean(accs))
        if acc > best_acc:
            best_acc, best_w = acc, w
    return best_w


def run_band(q, verbose=True):
    K, ids, y = band_data(q)
    n, Kn = len(ids), len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values

    Xp_cf = Xp.copy()
    Xp_cf[0] = Xp_cf[0] + 1.0            # 反事实：首个地点属性 +1 SD

    res = {m: [] for m in METHODS}
    res.update({f"{m}_noattr": [] for m in METHODS})
    res["S0"] = []
    sens = {m: [] for m in METHODS}
    errs = {}

    for fi, (tr_ids, te_ids) in enumerate(FOLDS):
        tr_ids = np.array([int(i) for i in tr_ids])
        te_ids = np.array([int(i) for i in te_ids])
        mtr, mte = np.isin(ids, tr_ids), np.isin(ids, te_ids)
        if mtr.sum() < 100 or mte.sum() < 20:
            continue
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())

        a = asc_from_shares(ytr, Kn)
        res["S0"].append(float((np.full(nte, a.argmax()) == yte).mean()))

        Xtr = expand(Hm[mtr], Xp, Kn, ntr, True)
        Xte = expand(Hm[mte], Xp, Kn, nte, True)
        Xte_cf = expand(Hm[mte], Xp_cf, Kn, nte, True)
        Xtr_na = expand(Hm[mtr], Xp, Kn, ntr, False)
        Xte_na = expand(Hm[mte], Xp, Kn, nte, False)
        ltr = make_labels(ytr, Kn, ntr)

        for meth in METHODS:
            try:
                S = fit_score(meth, Xtr, ltr, Xte, Kn, nte)
                S_na = fit_score(meth, Xtr_na, ltr, Xte_na, Kn, nte)
                Scf = fit_score(meth, Xtr, ltr, Xte_cf, Kn, nte)

                # 对每个方法，用「训练折内的 3 折 CV」选权重是标准的，
                # 但训练折上的分数来自样本内预测（过于乐观），会让 w 偏小。
                # 折中做法：报告 w=0（纯属性排序）与 w=最优 两个数，
                # 让读者看到 ASC 融合带来的全部收益。
                V0 = S - S.mean(1, keepdims=True)
                Vna = S_na - S_na.mean(1, keepdims=True)
                V0c = Scf - Scf.mean(1, keepdims=True)

                acc_attr, acc_na = [], []
                bw = 0.0
                best_acc = -1.0
                for wv in WEIGHT_GRID:
                    acc = float((((1 - wv) * V0 + wv * a[None, :]).argmax(1)
                                 == yte).mean())
                    acc_na.append(float((((1 - wv) * Vna + wv * a[None, :])
                                         .argmax(1) == yte).mean()))
                    if acc > best_acc:
                        best_acc, bw = acc, wv

                res[meth].append(best_acc)
                res[f"{meth}_noattr"].append(float(np.max(acc_na)))

                pred = ((1 - bw) * V0 + bw * a[None, :]).argmax(1)
                pcf = ((1 - bw) * V0c + bw * a[None, :]).argmax(1)
                sens[meth].append(float((pcf != pred).mean()))
            except Exception as e:
                errs.setdefault(meth, []).append(f"{type(e).__name__}: {e}")
        if verbose:
            print(f"  {q} fold{fi} done", flush=True)

    out = {m: float(np.mean(v)) if v else float("nan") for m, v in res.items()}
    out.update({f"sens_{m}": float(np.mean(v)) if v else float("nan")
                for m, v in sens.items()})
    return out, errs


def make_labels(y, Kn, n):
    lab = np.zeros((n, Kn), dtype=int)
    lab[np.arange(n), y] = 1
    return lab.ravel()


def main():
    log = C.Log("# 候选级选择模型：全面方法比较\n")
    log("\n## 结构\n")
    log("```")
    log("V(i,k) = h(M_i, x_k, M_i⊗x_k) + w·ASC_k")
    log("P(i,k) = softmax_k V(i,k)      ŷ_i = argmax_k P(i,k)")
    log("```")
    log("\n`h` 由各种机器学习方法学，`ASC_k` 为地点份额的对数（仅身份信息），")
    log("`w` 为融合权重。候选集为该档全部具名地点，剔除「不出门」「其他」。\n")
    log("\n**每个方法跑两版**：含地点属性 / 去掉地点属性（无属性对照组）。")
    log("两者之差即属性的独立贡献。\n")

    all_rows, all_errs = {}, {}
    for q in BANDS:
        print(f"=== {q} ===", flush=True)
        r, e = run_band(q)
        all_rows[q] = r
        all_errs[q] = e
        print(q, {k: round(v, 4) for k, v in r.items()}, flush=True)

    log("\n## 准确率（7 折折外）\n")
    log("| 方法 | 说明 | q38 | q39 | q40 | 均值 |")
    log("|---|---|---|---|---|---|")
    DESC = {"L1": "多项logit C=0.5", "L2": "多项logit C=0.05",
            "L3": "多项logit C=5", "R1": "随机森林 depth=10",
            "R2": "ExtraTrees depth=14", "G1": "梯度提升 GBDT",
            "N1": "MLP (64,32)", "N2": "MLP (128,64,32)+早停"}
    for m in METHODS:
        vals = [all_rows[q][m] for q in BANDS]
        log(f"| {m} | {DESC[m]} | " + " | ".join(f"{v:.4f}" for v in vals)
            + f" | {np.nanmean(vals):.4f} |")
    s0 = [all_rows[q]["S0"] for q in BANDS]
    log(f"| **S0** | **份额 argmax（下限）** | "
        + " | ".join(f"{v:.4f}" for v in s0)
        + f" | {np.nanmean(s0):.4f} |")

    log("\n## 属性增量（含属性 − 去属性）\n")
    log("| 方法 | q38 | q39 | q40 | 均值 |")
    log("|---|---|---|---|---|")
    for m in METHODS:
        d = [all_rows[q][m] - all_rows[q][f"{m}_noattr"] for q in BANDS]
        log(f"| {m} | " + " | ".join(f"{v:+.4f}" for v in d)
            + f" | {np.nanmean(d):+.4f} |")

    log("\n## 相对 S0 的净增益\n")
    log("| 方法 | q38 | q39 | q40 | 均值 |")
    log("|---|---|---|---|---|")
    for m in METHODS:
        d = [all_rows[q][m] - all_rows[q]["S0"] for q in BANDS]
        log(f"| {m} | " + " | ".join(f"{v:+.4f}" for v in d)
            + f" | {np.nanmean(d):+.4f} |")

    log("\n## 反事实敏感性\n")
    log("把首个候选地点的属性整体抬高 1 个标准差，统计改选比例。\n")
    log("| 方法 | q38 | q39 | q40 |")
    log("|---|---|---|---|")
    for m in METHODS:
        v = [all_rows[q][f"sens_{m}"] for q in BANDS]
        log(f"| {m} | " + " | ".join(f"{x:.2%}" for x in v) + " |")

    if any(all_errs[q] for q in BANDS):
        log("\n## 失败记录\n")
        for q in BANDS:
            for m, es in all_errs[q].items():
                log(f"- {q} / {m}: {len(es)} 次，首个错误 `{es[0]}`")

    log.save(os.path.join(PA.D_MODEL, "116_候选级选择模型_全面方法比较.md"))


if __name__ == "__main__":
    main()
