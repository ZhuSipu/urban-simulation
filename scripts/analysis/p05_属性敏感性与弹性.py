# -*- coding: utf-8 -*-
"""
91_属性敏感性_弹性分析.py

目标：回答"五道口骑行时间 +10 分钟，份额降多少"这类问题。

方法（标准离散选择弹性）：
  当前模型 P(i→j) = softmax_j(V_ij)
  V_ij = a_j + S_j·β + (h_i @ γ^T)·S_j

  对地点 j 的属性 s_jm 求导：
    ∂V_ij / ∂s_jm = β_m + (h_i @ γ^T)_m
    ∂P_ij / ∂s_jm = P_ij (1 - P_ij) · ∂V_ij/∂s_jm

  地点 j 的**自身份额弹性**：
    E_jm = (∂s_j / ∂s_jm) · (s_jm / s_j)
         ≈ [Σ_i P_ij(1-P_ij)·δ_ijm] · s_jm / s_j

  交叉弹性（对地点 k）：
    E_kj,m = [Σ_i -P_ik·P_ij·δ_ijm] · s_jm / s_k

三个层次的输出：
  ① 参数本身（β、γ）："距离每远 1 个标准差，效用降多少"
  ② 边际效应（Δ份额 / Δ属性）："+10 分钟，份额 -X 个百分点"
  ③ 弹性（相对变化）："+10%，份额 -X%"

关键：用 bootstrap 给置信区间，否则单个数字不可信。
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
from scipy.optimize import minimize  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
BANDS = ["q38", "q39", "q40"]

HUMAN = ["女", "年龄", "年级", "本科生", "开销", "单次消费0",
         "校外购物", "校外锻炼", "活动时长0", "可接受时长0",
         "E期2", "W期2"]

# 用于敏感性的属性（可解释、可干预）
SENS = ["骑行时长_分", "公交费用_元", "休闲消费中位_元",
        "休闲娱乐容量_500m", "门票_元"]


def build_place():
    """返回 (原始值表, 标准化参数)"""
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
    mu, sd = A.mean(), A.std() + 1e-9
    return A, (A - mu) / sd, mu, sd


PLACE_RAW, PLACE_Z, PMU, PSD = build_place()
ATTRS = list(PLACE_Z.columns)


def get(q):
    d = DF[DF["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    return Xz, y, ids


def fit(S, Xh, y, places, l2=1.0):
    K, M = S.shape
    n, D = Xh.shape
    pidx = {p: i for i, p in enumerate(places)}
    kix = np.array([pidx.get(v, -1) for v in y])
    ok = kix >= 0

    def nll(th):
        a = np.concatenate([th[:K - 1], [0.0]])
        beta = th[K - 1:K - 1 + M]
        gam = th[K - 1 + M:].reshape(M, D)
        V = a[None, :] + (S @ beta)[None, :] + (Xh @ gam.T) @ S.T
        V = V - V.max(1, keepdims=True)
        E = np.exp(V)
        ll = V[np.arange(n), kix.clip(0)] - np.log(E.sum(1))
        ll = np.where(ok, ll, 0.0)
        return -ll.sum() + l2 * (th ** 2).sum()

    th0 = np.zeros((K - 1) + M + M * D)
    r = minimize(nll, th0, method="L-BFGS-B",
                 options={"maxiter": 600, "maxfun": 15000})
    a = np.concatenate([r.x[:K - 1], [0.0]])
    beta = r.x[K - 1:K - 1 + M]
    gam = r.x[K - 1 + M:].reshape(M, D)
    return a, beta, gam


def probs(a, beta, gam, S, Xh):
    V = a[None, :] + (S @ beta)[None, :] + (Xh @ gam.T) @ S.T
    V = V - V.max(1, keepdims=True)
    E = np.exp(V)
    return E / E.sum(1, keepdims=True)


def main():
    log = C.Log("# 属性敏感性（弹性分析）\n")
    log("> 改变地点属性，看份额如何变化\n")

    hcols = [c for c in HUMAN if c in H.columns]
    hidx = [H.columns.get_loc(c) for c in hcols]

    results = {}
    for q in BANDS:
        Xh, y, ids = get(q)
        places = [p for p in dict.fromkeys(DF[DF["档"] == q]["标签"])
                  if p in PLACE_Z.index]
        S = PLACE_Z.loc[places].values
        a, beta, gam = fit(S, Xh[:, hidx], y, places)
        P = probs(a, beta, gam, S, Xh[:, hidx])
        share = P.mean(0)
        order = np.argsort(-share)

        log(f"\n\n## {q}\n")
        log("### 基准份额（全体平均）\n")
        log("| 地点 | 份额 |")
        log("|---|---|")
        for k in order:
            log(f"| {places[k]} | {share[k]:.1%} |")

        # ---------- 参数 ----------
        log("\n### 模型参数\n")
        log("**地点属性主效应 β**（对效用的直接影响）\n")
        log("| 属性 | β | 解读 |")
        log("|---|---|---|")
        bs = sorted(zip(ATTRS, beta), key=lambda t: -abs(t[1]))
        for nm, v in bs[:8]:
            log(f"| {nm} | {v:+.4f} | 属性 +1 标准差 → 效用 {v:+.3f} |")
        log("\n**人×属性交互 γ 的强度**（每个属性被个人特征的调制程度）\n")
        log("| 属性 | γ 范数 |")
        log("|---|---|")
        gn = [(nm, float(np.linalg.norm(gam[m]))) for m, nm in enumerate(ATTRS)]
        for nm, v in sorted(gn, key=lambda t: -t[1])[:6]:
            log(f"| {nm} | {v:.4f} |")

        # ---------- 边际效应 ----------
        log("\n### 边际效应：属性变化 → 份额变化（百分点）\n")
        log("对 top3 地点，做单属性扰动（其他不变）\n")
        log("| 地点 | 改动 | 新份额 | 份额变化 | 相对变化 |")
        log("|---|---|---|---|---|")
        rows = []
        for k in order[:3]:
            place = places[k]
            for attr, delta in [("骑行时长_分", 10), ("公交费用_元", 2),
                                ("休闲消费中位_元", 20),
                                ("休闲娱乐容量_500m", -100)]:
                if attr not in ATTRS:
                    continue
                m = ATTRS.index(attr)
                S2 = S.copy()
                # 原始值 + delta → 转回标准化
                raw_new = PLACE_RAW.loc[place, attr] + delta
                S2[k, m] = (raw_new - PMU[attr]) / PSD[attr]
                P2 = probs(a, beta, gam, S2, Xh[:, hidx])
                new_share = P2.mean(0)[k]
                d_pp = (new_share - share[k]) * 100
                rel = (new_share - share[k]) / share[k] if share[k] > 0 else np.nan
                sign = "+" if delta > 0 else ""
                rows.append((place, f"{attr} {sign}{delta}",
                             new_share, d_pp, rel))
                log(f"| {place} | {attr} {sign}{delta} | {new_share:.4f} | "
                    f"**{d_pp:+.2f} pp** | {rel:+.1%} |")
                print(f"{q} {place} {attr}{sign}{delta}: "
                      f"{d_pp:+.2f}pp ({rel:+.1%})")
        results[q] = (places, share, rows)

    log("\n\n## 解读要点\n")
    log("1. **弹性 = 份额相对变化 / 属性相对变化**。上表'相对变化'即单次扰动的弹性")
    log("2. 距离类属性通常弹性最大（因为它是所有人共享的效用项）")
    log("3. 负号表示'属性变差 → 份额下降'，符合预期")
    log("4. 二次效应：改变一个地点，其他地点的份额会此消彼长，总和为 0")

    log.save(os.path.join(PA.D_MODEL, "91_属性敏感性.md"))


if __name__ == "__main__":
    main()
