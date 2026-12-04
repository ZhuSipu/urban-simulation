# -*- coding: utf-8 -*-
"""common_models.py — 特征块、模型配置、折循环（03/04/05 共用）

特征块（全部来自测试集 Batch1_Q_Out 真实存在的列；38/39/40 是标签，41-53 在测试集里**没有**，
所以 C 块是 Clean_Final 里 43-53 题，用来检验"地方体验"能带来多少上界）

  A    ：人的特征 80 列 + 院系(48) one-hot + 年级(14) one-hot        ≈ 142 维
  A_ns ：人的特征 80 列（不展开院系/年级）
  A0   ：五因素原始 one-hot（性别/年龄/院系/年级/开销）               ≈ 76+ 维
  A5   ：D2 口径 —— 五因素 + 出行工具 + 作息/时间占比/校外倾向/容忍度  ≈ 50 维
  C    ：条件块 42 维（A/B/C 三槽 × 12 个数字题 + 43 写回本档的 6 原因）
  AC   ：A + C
  Cself ：C 里本档自己那 14 维
  Cothe r：C 里另外两档的 28 维（"本档自己的条件"是否比"别档"更有用）

  说明：attr（42 吸引力）原值全空，这里改为把 43 的 6 个原因二值化后放进 C，
  所以 C 不再有全空列。
"""
from __future__ import annotations

import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

# 本机沙箱禁止子进程与命名管道：joblib 一律走同步后端（HGB 分箱会想开 ThreadPool）
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
try:
    import joblib as _jl
    _jl.parallel_config(backend="sequential", inner_max_num_threads=1)
except Exception:
    pass

import data as D
import numpy as np
import pandas as pd
from scipy import stats

from importlib import import_module
E = import_module("00_env")

_d = None


def D_():
    global _d
    if _d is None:
        _d = D.load()
    return _d


def blocks():
    d = D_()
    dept = pd.get_dummies(d.five["院系"].astype(str), dtype=float).values
    grade = pd.get_dummies(d.five["年级"].astype(str), dtype=float).values
    X_A = np.column_stack([d.A, dept, grade])
    X_C, C_names, _ = d.C_block()
    keep = [i for i, n in enumerate(C_names) if np.isnan(X_C[:, i]).mean() < 0.5]
    X_C = X_C[:, keep]; C_names = [C_names[i] for i in keep]
    five_oh = pd.concat([pd.get_dummies(d.five[c].astype(str), dtype=float) for c in d.five.columns], axis=1).values
    # A5：五因素 + 出行/作息/校外倾向/容忍度
    cols5 = [c for c in d.cols_A if c.startswith(("veh_", "carshare", "off_", "online_", "in_", "outside_",
                                                  "pct_wd_", "pct_we_", "diff_", "tol_", "beta_time",
                                                  "stage_"))]
    idx5 = [d.cols_A.index(c) for c in cols5]
    X_A5 = np.column_stack([five_oh, d.A[:, idx5]])
    j_map = {"q38": 0, "q39": 1, "q40": 2}
    B = {"A": X_A, "A_ns": d.A, "A0": five_oh, "A5": X_A5, "C": X_C,
         "AC": np.column_stack([X_A, X_C])}
    for t in D.TARGETS:
        j = j_map[t]
        js = [a for a in range(3) if a != j]
        cs = [i for i, n in enumerate(C_names) if n.endswith("_" + "ABC"[j])]
        co = [i for i, n in enumerate(C_names) if not n.endswith("_" + "ABC"[j])]
        B[f"Cself|{t}"] = ("slice", cs)
        B[f"Cother|{t}"] = ("slice", co)
    return B, C_names


# ------------------------------------------------------------------ 模型表
def model_zoo(include_heavy=True, seed=0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                                  HistGradientBoostingClassifier, RandomForestClassifier)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    imps = lambda: SimpleImputer(strategy="median")
    Z = {
        "mnl_l2_C0.01": lambda: make_pipeline(imps(), StandardScaler(), LogisticRegression(C=0.01, max_iter=4000)),
        "mnl_l2_C0.1": lambda: make_pipeline(imps(), StandardScaler(), LogisticRegression(C=0.1, max_iter=4000)),
        "mnl_l2_C1": lambda: make_pipeline(imps(), StandardScaler(), LogisticRegression(C=1.0, max_iter=4000)),
        "mnl_l1_C0.1": lambda: make_pipeline(imps(), StandardScaler(),
                                             LogisticRegression(C=0.1, penalty="l1", solver="saga", max_iter=4000)),
        "mnl_l1_C0.5": lambda: make_pipeline(imps(), StandardScaler(),
                                             LogisticRegression(C=0.5, penalty="l1", solver="saga", max_iter=4000)),
        "lda_shrink": lambda: make_pipeline(imps(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "nb_gauss": lambda: make_pipeline(imps(), StandardScaler(), GaussianNB()),
        "knn50": lambda: make_pipeline(imps(), StandardScaler(), KNeighborsClassifier(n_neighbors=50, weights="distance")),
        "knn150": lambda: make_pipeline(imps(), StandardScaler(), KNeighborsClassifier(n_neighbors=150, weights="distance")),
        "svm_rbf": lambda: make_pipeline(imps(), StandardScaler(),
                                         SVC(C=1.0, gamma="scale", probability=True, random_state=seed)),
        "rf": lambda: make_pipeline(imps(), RandomForestClassifier(n_estimators=300, min_samples_leaf=10,
                                                                   max_features="sqrt", random_state=seed, n_jobs=1)),
        "extratrees": lambda: make_pipeline(imps(), ExtraTreesClassifier(n_estimators=300, min_samples_leaf=10,
                                                                        max_features="sqrt", random_state=seed, n_jobs=1)),
        "gbdt": lambda: make_pipeline(imps(), GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                                                        max_depth=3, subsample=0.8, random_state=seed)),
        "hgb": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                                      l2_regularization=1.0, random_state=seed, early_stopping=False),
    }
    return Z


def model_lgbm(seed=0):
    import lightgbm as lgbm
    return lgbm.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                               random_state=seed, verbose=-1, n_jobs=1)


# ------------------------------------------------------------------ 折循环
def run_cv(name, X, targets=None, fit_predict=None, n_seeds=1, log=None):
    """fit_predict(Xtr, ytr, Xte, yv_te, seed) -> (P, classes)
       返回逐折记录 list[dict]，以及每折的预测概率（给 07 的集成/校准用）。"""
    d = D_()
    targets = targets or D.TARGETS
    rows, preds = [], {}
    t0 = time.time()
    for t in targets:
        yv = d.y[t].values
        for fi, (te, tr) in enumerate(d.folds):
            Ps = []
            for sd in range(n_seeds):
                P, cls = fit_predict(X[tr], yv[tr], X[te], yv[te], sd)
                Ps.append(P)
            Pm = np.mean(Ps, axis=0)
            s = D.scores(Pm, cls, yv[te])
            rows.append(dict(model=name, target=t, fold=fi, acc=s["acc"], top3=s["top3"],
                             top5=s["top5"], logloss=s["logloss"],
                             base=D.majority_rate(Pm, cls, yv[te])))
            preds[(name, t, fi)] = (Pm, np.asarray(cls), yv[te])
        if log:
            a = [r["acc"] for r in rows if r["target"] == t]
            log(f"    {name:22s} {t} acc={np.mean(a):.4f}  ({time.time()-t0:.0f}s)")
    return rows, preds


def prior_fit_predict(Xtr, ytr, Xte, yv_te, seed=0):
    vc = pd.Series(ytr).value_counts()
    return np.tile((vc / len(ytr)).values, (len(Xte), 1)), vc.index.values


def summarize(raw: pd.DataFrame, base_model="prior", by=("target",)):
    """逐折配对比较：delta vs base_model。"""
    out = []
    base = raw[raw.model == base_model]
    for keys, g in raw.groupby(list(by) + ["model"]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        kv = dict(zip(list(by) + ["model"], keys))
        g = g.sort_values("fold")
        b = base
        for k, v in zip(by, keys[:-1]):
            b = b[b[k] == v]
        b = b.set_index("fold")["acc"]
        diff = g["acc"].values - b.reindex(g["fold"]).values
        pw = stats.ttest_1samp(diff, 0).pvalue if kv["model"] != base_model and len(diff) > 1 else np.nan
        w = stats.wilcoxon(diff).pvalue if kv["model"] != base_model and len(diff) > 1 and np.any(diff) else np.nan
        out.append(dict(**kv, acc=g["acc"].mean(), sd=g["acc"].std(), top3=g["top3"].mean(),
                        logloss=g["logloss"].mean(), delta=diff.mean(), wins=int((diff > 0).sum()),
                        p_t=pw, p_wilcox=w))
    return pd.DataFrame(out).sort_values(list(by) + ["acc"], ascending=[True] * len(by) + [False])
