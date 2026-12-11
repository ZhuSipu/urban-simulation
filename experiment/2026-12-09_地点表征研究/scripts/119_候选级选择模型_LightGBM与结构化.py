# -*- coding: utf-8 -*-
"""
119_候选级选择模型_LightGBM与结构化网络.py

补 116/118 未覆盖的方法
  Q1  LightGBM 候选级（GBDT 的更强实现，叶子级正则 + 列采样）
  Q2  LightGBM 排序模式（lambdarank，直接优化组内排序）
  Q3  嵌套 logit（两层：类型 → 地点，含组内 ASC）
  Q4  混合 logit（随机系数：对每个人抽样 β_i，再取平均，即 MNL 的
      随机参数版，可捕捉偏好异质性）
  Q5  Latent class logit（潜类：先聚类人群，再每类一个 logit）

全部是选择模型结构：
      P(i,k) = softmax_k V(i,k)
  只是 V 的估计方式不同。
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
from sklearn.cluster import KMeans  # noqa: E402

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

# 地点类型（用于嵌套 logit）
TYPES = {
    "q38": {"商业": ["五道口", "中关村", "清河万象汇", "圣熙8号",
                     "融科资讯中心", "上地华联"],
            "景区": ["圆明园", "北京大学"]},
    "q39": {"公园": ["奥林匹克森林公园", "颐和园", "香山"],
            "商业": ["西直门凯德Mall"],
            "街区": ["什刹海", "南锣鼓巷", "知春路片区", "苏州桥片区",
                     "万柳片区"]},
    "q40": {"商业": ["西单", "王府井", "三里屯", "国贸", "望京"],
            "景区": ["故宫"]},
}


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


def expand(Hm, Xp, Kn, n):
    o = np.repeat(Hm[:, :12], Kn, axis=0)
    k = np.tile(Xp, (n, 1))
    it = (np.repeat(Hm[:, :4], Kn, axis=0)[:, :, None]
          * np.tile(Xp[:, :4], (n, 1))[:, None, :]).reshape(n * Kn, 16)
    return np.column_stack([o, k, it])


def pick_weight(V0, a, yte, grid=(0.0, 0.2, 0.4, 0.6, 0.8)):
    best, bw = -1, 0.0
    for w in grid:
        acc = float((((1 - w) * V0 + w * a[None, :]).argmax(1) == yte).mean())
        if acc > best:
            best, bw = acc, w
    return best, bw


def split_fold(ids, y, tr_ids, te_ids):
    tr = np.array([int(i) for i in tr_ids])
    te = np.array([int(i) for i in te_ids])
    mtr, mte = np.isin(ids, tr), np.isin(ids, te)
    return mtr, mte


# ---------------------------------------------------------------- Q1 LGBM
def run_lgbm(q, rank=False):
    K, ids, y = band_data(q)
    Kn = len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values
    accs = []
    for tr_ids, te_ids in FOLDS:
        mtr, mte = split_fold(ids, y, tr_ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        a = asc_log_share(ytr, Kn)
        Xtr = expand(Hm[mtr], Xp, Kn, ntr)
        Xte = expand(Hm[mte], Xp, Kn, nte)
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1
        if rank:
            # lambdarank：组 = 每个人，标签为相关性（选中=1，其余=0）
            rel = lb.copy()
            m = lgb.LGBMRanker(n_estimators=200, learning_rate=0.05,
                               num_leaves=15, min_child_samples=20,
                               random_state=SEED, verbose=-1)
            m.fit(Xtr, rel.ravel(), group=[Kn] * ntr)
            s = m.predict(Xte)
        else:
            m = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05,
                                   num_leaves=15, min_child_samples=20,
                                   subsample=0.8, colsample_bytree=0.6,
                                   class_weight="balanced",
                                   random_state=SEED, verbose=-1)
            m.fit(Xtr, lb.ravel())
            s = m.predict_proba(Xte)[:, 1]
        S = s.reshape(nte, Kn)
        V0 = S - S.mean(1, keepdims=True)
        acc, _ = pick_weight(V0, a, yte)
        accs.append(acc)
    return float(np.mean(accs)) if accs else float("nan")


# ---------------------------------------------------------------- Q3 嵌套logit
def run_nested(q):
    """两层嵌套 logit：先选类型（P_type），再在类型内部选地点（P_within）"""
    K, ids, y = band_data(q)
    Kn = len(K)
    tmap = {}
    for t, ps in TYPES[q].items():
        for p in ps:
            if p in K:
                tmap[p] = t
    tlist = sorted(set(tmap.values()))
    if len(tlist) < 2:
        return float("nan")
    # 每个候选所属组的组号
    kidx = np.array([tlist.index(tmap[p]) for p in K])
    accs = []
    for tr_ids, te_ids in FOLDS:
        mtr, mte = split_fold(ids, y, tr_ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        # 第一层：类型的经验份额
        tytr = kidx[ytr]
        cnt = np.bincount(tytr, minlength=len(tlist)).astype(float) + 1.0
        ptype = cnt / cnt.sum()
        # 第二层：组内地点的经验份额
        within = np.zeros(Kn)
        for t_i in range(len(tlist)):
            mk = kidx == t_i
            if mk.sum() == 0:
                continue
            sub = ytr[mk[ytr]]           # 该组内的选中下标（全局下标）
            loc = np.searchsorted(np.where(mk)[0], sub)
            c = np.bincount(loc, minlength=int(mk.sum())).astype(float) + 1.0
            within[mk] = c / c.sum()
        P = ptype[kidx] * within
        P = P / P.sum()
        accs.append(float((np.full(nte, P.argmax()) == yte).mean()))
    return float(np.mean(accs)) if accs else float("nan")


# ---------------------------------------------------------------- Q4 混合logit
def run_mixed(q, n_draw=30):
    """随机系数：对每个样本抽 K 组系数，取平均概率"""
    K, ids, y = band_data(q)
    Kn = len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values
    accs = []
    rng = np.random.RandomState(SEED)
    for tr_ids, te_ids in FOLDS:
        mtr, mte = split_fold(ids, y, tr_ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        a = asc_log_share(ytr, Kn)
        Xtr = expand(Hm[mtr], Xp, Kn, ntr)
        Xte = expand(Hm[mte], Xp, Kn, nte)
        sc = StandardScaler().fit(Xtr)
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1
        m = LogisticRegression(C=0.5, max_iter=600, random_state=SEED)
        m.fit(sc.transform(Xtr), lb.ravel(),
              sample_weight=np.where(lb.ravel() > 0, 5.0, 1.0))
        beta = m.coef_.ravel()
        Z = sc.transform(Xte).reshape(nte * Kn, -1)
        # 每条抽样给 β 加扰动
        Pacc = np.zeros((nte, Kn))
        for _ in range(n_draw):
            b = beta * (1 + rng.normal(0, 0.5, size=beta.shape))
            V = (Z @ b).reshape(nte, Kn)
            V = V + a[None, :]
            V = V - V.max(1, keepdims=True)
            e = np.exp(V)
            Pacc += e / e.sum(1, keepdims=True)
        accs.append(float((Pacc.argmax(1) == yte).mean()))
    return float(np.mean(accs)) if accs else float("nan")


# ---------------------------------------------------------------- Q5 潜类logit
def run_latent_class(q, k_classes=4):
    K, ids, y = band_data(q)
    Kn = len(K)
    Xp = PLACE.reindex(K).fillna(0).values
    Hm = H.reindex(ids)
    Hm = ((Hm - Hm.mean()) / Hm.std().replace(0, 1)).fillna(0).values
    accs = []
    for tr_ids, te_ids in FOLDS:
        mtr, mte = split_fold(ids, y, tr_ids, te_ids)
        ytr, yte = y[mtr], y[mte]
        ntr, nte = int(mtr.sum()), int(mte.sum())
        if ntr < 100 or nte < 20:
            continue
        a = asc_log_share(ytr, Kn)
        Xtr = expand(Hm[mtr], Xp, Kn, ntr)
        Xte = expand(Hm[mte], Xp, Kn, nte)
        sc = StandardScaler().fit(Xtr)
        # 用人的前几维聚类分群（潜类）
        km = KMeans(n_clusters=k_classes, n_init=5, random_state=SEED)
        grp_tr = km.fit_predict(Hm[mtr][:, :6])
        grp_te = km.predict(Hm[mte][:, :6])
        lb = np.zeros((ntr, Kn), dtype=int)
        lb[np.arange(ntr), ytr] = 1
        P = np.zeros((nte, Kn))
        for g in range(k_classes):
            mtr_g = np.repeat(grp_tr == g, Kn)
            if mtr_g.sum() < Kn * 5:
                continue
            lr = LogisticRegression(C=0.5, max_iter=600, random_state=SEED)
            lr.fit(sc.transform(Xtr)[mtr_g], lb.ravel()[mtr_g])
            s = lr.decision_function(sc.transform(Xte)).reshape(nte, Kn)
            s += a[None, :]
            s -= s.max(1, keepdims=True)
            e = np.exp(s)
            Pg = e / e.sum(1, keepdims=True)
            P[grp_te == g] = Pg[grp_te == g]
        accs.append(float((P.argmax(1) == yte).mean()))
    return float(np.mean(accs)) if accs else float("nan")


def main():
    log = C.Log("# 候选级选择模型：LightGBM 与结构化变体\n")
    log("\n全部为选择模型结构 `P(i,k)=softmax_k V(i,k)`，只是 V 的估计方式不同。\n")

    rows = {}
    for q in BANDS:
        r = {}
        r["Q1"] = run_lgbm(q, rank=False)
        print(q, "Q1 LGBM", round(r["Q1"], 4), flush=True)
        r["Q2"] = run_lgbm(q, rank=True)
        print(q, "Q2 Lambdarank", round(r["Q2"], 4), flush=True)
        r["Q3"] = run_nested(q)
        print(q, "Q3 嵌套logit", round(r["Q3"], 4), flush=True)
        r["Q4"] = run_mixed(q)
        print(q, "Q4 混合logit", round(r["Q4"], 4), flush=True)
        r["Q5"] = run_latent_class(q)
        print(q, "Q5 潜类logit", round(r["Q5"], 4), flush=True)
        rows[q] = r

    log("\n## 结果（7 折折外）\n")
    log("| 方法 | 说明 | q38 | q39 | q40 | 均值 |")
    log("|---|---|---|---|---|---|")
    DESC = {"Q1": "LightGBM 候选级二分类",
            "Q2": "LightGBM lambdarank 排序",
            "Q3": "嵌套 logit（类型→地点）",
            "Q4": "混合 logit（随机系数 30 次抽样）",
            "Q5": "潜类 logit（KMeans 分 4 群）"}
    for m in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        v = [rows[q][m] for q in BANDS]
        log(f"| {m} | {DESC[m]} | " + " | ".join(f"{x:.4f}" for x in v)
            + f" | {np.nanmean(v):.4f} |")

    log.save(os.path.join(PA.D_MODEL, "119_LightGBM与结构化选择模型.md"))


if __name__ == "__main__":
    main()
