# -*- coding: utf-8 -*-
"""05_logit_utils.py — 离散选择模型（MNL）的工具

模型形式（与交接文档一致）
    U_ik = a_k + β_i · Z_k ,  β_i = B · x_i ,  P(y_i=k) = softmax(U_ik)

本文件提供
  1) 建成设计矩阵：交替 logit（条件 logit，参数 = B: M×P），显式构造 n×(K·(M·P)) 太宽，
     所以这里返回"每样本的 X 与 Z 张量"，由调用方用向量化 softmax 求梯度。
  2) 坐标下降式训练（对每个 (m,p) 一块，用一次 Newton / IRLS），可加 L2 与稀疏组筛选。
  3) 地点属性表的构造与"其他"类别的结构处理。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIME = ["骑行时长_分", "步行时长_分", "驾车时长_分", "公交时长_分", "公交费用_元"]
CAP500 = ["学习科研容量_500m", "社工社团容量_500m", "休闲娱乐容量_500m", "实习工作容量_500m", "家庭生活容量_500m"]
CAP1000 = ["学习科研容量_1000m", "社工社团容量_1000m", "休闲娱乐容量_1000m", "实习工作容量_1000m", "家庭生活容量_1000m"]
CONSUME = ["休闲消费中位_元", "休闲消费P75_元", "餐饮消费中位_元", "体育休闲消费中位_元", "景区消费中位_元"]
LAND = ["占地面积_公顷", "景区等级", "门票_元", "高德评分"]
SURVEY_NUM = ["停留时长_分", "单次消费_元", "实际出行时长_分", "实际出行费用_元", "可靠性_%"]
REASONS = ["距离近", "商品多", "环境好", "规模大", "级别高", "价格便宜"]


def _zscore(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(len(v))
    if mask.any():
        mu, sd = v[mask].mean(), v[mask].std()
        sd = sd if sd > 1e-9 else 1.0
        out[mask] = (v[mask] - mu) / sd
    return out


def build_Z(df: pd.DataFrame, groups=("time", "cap", "land"), survey_cols: dict | None = None):
    """df: 本档的具名地点（顺序即类别顺序，不含"其他"）。
    survey_cols: {'停留时长_分': array(K) ...} 问卷聚合（折内）。"""
    K = len(df)
    parts, names = [], []
    if "time" in groups:
        for c in TIME:
            v = pd.to_numeric(df[c], errors="coerce").values.astype(float)
            m = ~np.isnan(v)
            parts.append(_zscore(np.log1p(np.nan_to_num(v)), m)); names.append("log_" + c)
    if "cap" in groups:
        for c in CAP500:
            v = pd.to_numeric(df[c], errors="coerce").values.astype(float)
            m = ~np.isnan(v)
            parts.append(_zscore(np.log1p(np.nan_to_num(v)), m)); names.append("log_" + c)
        tot = np.log1p(pd.to_numeric(df["休闲娱乐容量_500m"], errors="coerce").fillna(0).values.astype(float))
        for c in ["学习科研容量_500m", "社工社团容量_500m", "实习工作容量_500m", "家庭生活容量_500m"]:
            v = np.log1p(pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(float))
            parts.append(_zscore(v / (tot + 1), np.ones(K, bool))); names.append("share_" + c)
    if "consume" in groups:
        for c in CONSUME:
            v = pd.to_numeric(df[c], errors="coerce").values.astype(float)
            m = ~np.isnan(v)
            parts.append(_zscore(np.log1p(np.nan_to_num(v)), m)); names.append("log_" + c)
            parts.append(m.astype(float)); names.append(c + "_缺失")
    if "land" in groups:
        for c in LAND:
            v = pd.to_numeric(df[c], errors="coerce").values.astype(float)
            m = ~np.isnan(v)
            parts.append(_zscore(v, m)); names.append(c)
            parts.append(m.astype(float)); names.append(c + "_缺失")
    if survey_cols:
        for c in SURVEY_NUM:
            if c in survey_cols:
                v = np.asarray(survey_cols[c], dtype=float)
                m = ~np.isnan(v)
                parts.append(_zscore(v, m)); names.append("调查_" + c)
                parts.append(m.astype(float)); names.append("调查_" + c + "_缺失")
        for r in REASONS:
            k = "原因_" + r
            if k in survey_cols:
                v = np.nan_to_num(np.asarray(survey_cols[k], dtype=float))
                parts.append((v - v.mean()) / (v.std() + 1e-9)); names.append("调查_" + k)
    return np.column_stack(parts), names


# ------------------------------------------------------------------ 交替 logit
def softmax(U):
    U = U - U.max(1, keepdims=True)
    E = np.exp(U)
    return E / E.sum(1, keepdims=True)


def fit_alt_logit(Xn, Z, y, l2=1.0, n_iter=300, A0=None, verbose=False):
    """U = Xn @ A @ Z.T ，A 为 (M,P)。y: 0..K-1 的整数标签（K 为空时视为"其他"以外的 K）。

    用全批量梯度上升 + Adam。Xn 已标准化；Z 已标准化。
    返回 A (M,P)。
    """
    n, M = Xn.shape
    K, P = Z.shape
    A = np.zeros((M, P) if A0 is None else A0.shape)
    m_, v_ = np.zeros_like(A), np.zeros_like(A)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, 0.05
    Yoh = np.eye(K + 1)[y]          # 最后一列是"其他"
    for it in range(n_iter):
        U = np.zeros((n, K))
        XA = Xn @ A                 # n×P
        U = XA @ Z.T                # n×K
        Ufull = np.column_stack([U, np.zeros(n)])   # "其他"的效用固定为 0
        Pp = softmax(Ufull)
        G = (Yoh[:, :K] - Pp[:, :K])            # n×K
        # dL/dA = Xn^T G Z / n
        dA = -(Xn.T @ G) @ Z / n + l2 * A / n
        m_ = b1 * m_ + (1 - b1) * dA
        v_ = b2 * v_ + (1 - b2) * dA ** 2
        A = A - lr * (m_ / (1 - b1 ** (it + 1))) / (np.sqrt(v_ / (1 - b2 ** (it + 1))) + eps)
        if verbose and it % 50 == 0:
            print(it, -np.log(np.clip(Pp[np.arange(n), y], 1e-9, 1)).mean())
    return A


def predict_alt_logit(Xn, Z, A):
    U = (Xn @ A) @ Z.T
    return softmax(np.column_stack([U, np.zeros(len(Xn))]))
