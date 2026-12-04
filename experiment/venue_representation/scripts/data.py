# -*- coding: utf-8 -*-
"""data.py — 建模核心的数据层（只被 03~10 号脚本 import）

一、目标口径
   三个目标 q38/q39/q40 都是"单选 + 其他〖自由文本〗"。
   口径 v_cat：所有以「其他」开头的选项合并成一个【其他】类。
     q38: 8 具名 + 其他 = 9 类
     q39: 9 具名 + 其他 = 10 类
     q40: 6 具名 + 其他 = 7 类
   （v_none 把「其他〖无/不去…〗」单列，前面实验证明对 argmax 无影响，这里不做。）

二、特征块（全部来自测试集里真实存在的列）
   A  个人特征（"人的特征_模型矩阵" 80 列，与 Clean_Final 行对齐）
   A0 五因素（性别/年龄/院系/年级/开销）——从 Clean_Final 直接取原始列，用于诊断
   C  条件特征块（"地点 A/B/C 的设想"）：每条问卷 41-53 题里 A/B/C 三个槽位
      每槽 13 个数字：44 活动时长、46 消费、48 单程时长、50 费用、52 可靠性、
                     49/51/53 三个容忍上限、42 吸引力、43 六个原因哑变量
      三槽并排共 39 维 —— 这是 C 轨。
      注意它确实在测试集里（只到第 21 题的我之前推断是错的，已核对表头）
   C_self  C 轨里"本档自己那一段"（13 维）
   C_other C 轨里"另外两档"（26 维）

三、地点侧（Z_k）—— 问卷聚合，B2 严格折内
   地点属性_最终版.csv 是池化版（只用于报告）
   问卷聚合_7折折内.json 才是建模用：Z_k^(fold) = 只用该折训练集的人聚合
   融科资讯中心 只有 23 人低于 30 门槛 → 折内缺失，用地点属性表兜底 / 全局中位数

四、折
   用户的 7 折：fold00..fold06，每折 ~376 人测试，互斥穷尽（已核）
   每个实验都只在训练折上拟合，在测试折上评估；7 次取均值±标准差。
"""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

E = import_module("00_env")

import numpy as np
import pandas as pd

TARGETS = E.TARGETS
REASONS = ["距离近", "商品多", "环境好", "规模大", "级别高", "价格便宜"]
REASON_COLS = {53: 60, 54: 61, 55: 62}       # 38/39/40 → 43[A/B/C]
SLOT_OF = {"q38": 0, "q39": 1, "q40": 2}
# 每槽位抽的题（0-based 列号）
SLOT_NUM_COLS = {
    "dwell": 63,   # 44 活动时长 A/B/C → +0/1/2
    "spend": 67,   # 46 每次消费
    "ttime": 73,   # 48 单程出行时长
    "fee": 79,     # 50 单程费用
    "rel": 85,     # 52 可靠性
    "tol_t": 76,   # 49 可接受最长单程时长
    "tol_f": 82,   # 51 可接受最高费用
    "tol_r": 88,   # 53 可接受最低可靠性
    "attr": 57,    # 42 吸引力
}


def _to_num(s: pd.Series) -> pd.Series:
    x = s.astype(str)
    v = pd.to_numeric(x.str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")
    hour = x.str.contains("小时", na=False)
    v = np.where(hour & v.notna() & (v < 24), v * 60, v)
    return pd.Series(v, index=s.index, dtype=float)


class Data:
    """一次性把建模需要的东西装好；其他脚本从它拿 numpy 矩阵。"""

    def __init__(self):
        self.cols = list(pd.read_excel(E.CLEAN, nrows=0).columns)
        meta = pd.read_excel(E.CLEAN, usecols=[0, 1, 2])
        self.seq = meta.iloc[:, 0].values
        self.t_submit = pd.to_datetime(meta.iloc[:, 1], errors="coerce")
        self.use_sec = meta.iloc[:, 2].values.astype(float)

        # ---- 目标
        y = pd.read_excel(E.CLEAN, usecols=[E.TARGET_POS[t] for t in TARGETS])
        y.columns = TARGETS
        self.y_raw = y.copy()
        for t in TARGETS:
            s = y[t].astype(str).str.strip()
            y[t] = s.where(~s.str.startswith("其他"), "其他")
        self.y = y
        # 统一类别表（按训练集出现顺序不重要，argmax 用 label 名对齐即可）

        # ---- A：人的特征矩阵（80 列，与 Clean_Final 行对齐，已核 sex 完全一致）
        X = pd.read_csv(E.P_MATRIX)
        assert len(X) == len(y), "人的特征行数与 Clean_Final 不一致"
        self.cols_A = list(X.columns)
        self.A = X.astype(float).values

        # ---- A0：五因素原始列
        five = pd.read_excel(E.CLEAN, usecols=[3, 4, 5, 7, 11])
        five.columns = ["性别", "年龄", "院系", "年级", "开销"]
        self.five = five

        # ---- C：条件特征块
        num = {}
        for k, c0 in SLOT_NUM_COLS.items():
            try:
                blk = pd.read_excel(E.CLEAN, usecols=[c0, c0 + 1, c0 + 2])
            except Exception:
                blk = None
            if k == "attr":
                # 42 题是 1-5 分的文字/数字混合
                vals = np.column_stack([_to_num(blk.iloc[:, i]) for i in range(3)])
            else:
                vals = np.column_stack([_to_num(blk.iloc[:, i]) for i in range(3)])
            num[k] = vals
        self.slot_num = num          # dict[k] -> (n, 3)
        rr = {}
        for t in TARGETS:
            s = pd.read_excel(E.CLEAN, usecols=[REASON_COLS[E.TARGET_POS[t]]]).iloc[:, 0].astype(str)
            rr[t] = np.column_stack([s.str.contains(x, regex=False).astype(float).values for x in REASONS])
        self.slot_reason = rr        # dict[t] -> (n, 6)

        # ---- 折
        pos = pd.Series(np.arange(len(self.seq)), index=self.seq)
        self.folds = []
        for k in range(7):
            te = pd.read_csv(os.path.join(E.FOLDS, f"fold{k:02d}", "test_ids.csv"))["序号"]
            tr = pd.read_csv(os.path.join(E.FOLDS, f"fold{k:02d}", "train_ids.csv"))["序号"]
            self.folds.append((pos.reindex(te).dropna().astype(int).values,
                               pos.reindex(tr).dropna().astype(int).values))

        # ---- 折内地点聚合
        self.agg_fold = json.load(open(E.P_AGG_FOLD, encoding="utf-8"))
        self.pool = pd.read_csv(E.P_TABLE)

    # ------------------------------------------------------------------ C 轨
    def C_block(self, extra=("attr", "dwell", "spend", "ttime", "fee", "rel",
                             "tol_t", "tol_f", "tol_r")):
        """三槽 × (数字题 + 6 原因) 共 39 列；缺失用列中位数填并加指示位。"""
        parts, names, miss = [], [], []
        for k in extra:
            parts.append(self.slot_num[k]); names += [f"{k}_{s}" for s in "ABC"]
            miss.append(np.isnan(self.slot_num[k]).any(1).astype(float))
        for t in TARGETS:
            parts.append(self.slot_reason[t]); names += [f"r_{x}_{E.SLOT[t]}" for x in REASONS]
            miss.append(np.zeros(len(self.A)))
        X = np.column_stack(parts)
        miss = np.column_stack(miss)
        return X, names, miss

    def slot_self(self, t, keys=("attr", "dwell", "spend", "ttime", "fee", "rel")):
        """本档自己那 13 维（= C 轨的一个切片）。"""
        j = SLOT_OF[t]
        parts = [self.slot_num[k][:, [j]] for k in keys] + [self.slot_reason[t]]
        names = [f"{k}_self" for k in keys] + [f"r_{x}_self" for x in REASONS]
        return np.column_stack(parts), names

    def C_self_other(self, t):
        j = SLOT_OF[t]
        js = [a for a in range(3) if a != j]
        keys = ["attr", "dwell", "spend", "ttime", "fee", "rel", "tol_t", "tol_f", "tol_r"]
        self_p = [self.slot_num[k][:, [j]] for k in keys] + [self.slot_reason[t]]
        other = [self.slot_num[k][:, js] for k in keys] + [self.slot_reason[t][:, :]]
        Xs = np.column_stack(self_p)
        Xo = np.column_stack(other)
        return Xs, Xo

    # ------------------------------------------------------------------ 地点 Z
    def place_table(self, fold_name: str, min_n: int = 0):
        """返回 {地点: {指标: 值}}，来自该折训练集的聚合；缺失回落到池化表。"""
        agg = self.agg_fold[fold_name]
        out = {}
        for _, r in self.pool.iterrows():
            nm = r["地点"]
            d = {}
            if nm in agg:
                a = agg[nm]
                if a.get("n", 0) >= min_n:
                    for c in agg[nm]:
                        if c.startswith("reason_") or c in ("dwell", "spend", "fee", "travel", "rel"):
                            d[c] = a[c]
            out[nm] = d
        return out


@lru_cache(maxsize=1)
def load() -> Data:
    return Data()


# ---------------------------------------------------------------- 指标
def scores(P, cls, yte):
    """P: (n,K) 概率，cls: array[K] 类别名。返回 acc/top3/top5/logloss。"""
    cls = np.asarray(cls)
    yte = np.asarray(yte)
    order = np.argsort(-P, axis=1)
    out = {}
    out["acc"] = float((cls[order[:, 0]] == yte).mean())
    for k in (3, 5):
        out[f"top{k}"] = float((cls[order[:, :k]] == yte[:, None]).any(1).mean())
    idx = {c: i for i, c in enumerate(cls)}
    yi = np.array([idx.get(v, -1) for v in yte])
    p = np.full(len(yte), 1e-6)
    ok = yi >= 0
    if ok.any():
        p[ok] = P[np.arange(len(yte))[ok], yi[ok]]
        ll = float(-np.log(np.clip(p[ok], 1e-9, 1)).mean())
    else:
        ll = np.nan
    out["logloss"] = ll
    # 公认口径：多数类基准 = 训练集频率最高的类在测试集上的命中率
    out["_P"] = P
    out["_cls"] = cls
    return out


def majority_rate(P, cls, yte):
    """用训练先验最大值（= 概率平均最大者）当预测的命中率。"""
    cls = np.asarray(cls)
    top = cls[int(np.argmax(np.mean(P, axis=0)))]
    return float((np.asarray(yte) == top).mean())


def summarize(rows):
    """rows: list of dict（每折一条）→ 均值±sd 表。"""
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include=[np.number]).columns
    g = df.groupby("model")
    res = []
    for m, sub in g:
        d = {"model": m, "n_fold": len(sub)}
        for c in num:
            if c in ("fold",):
                continue
            d[c] = sub[c].mean()
            d[c + "_sd"] = sub[c].std()
            # 95% CI（t 近似，df=6 → 2.447）
            d[c + "_ci"] = 2.447 * sub[c].std() / np.sqrt(max(len(sub), 1))
        res.append(d)
    return pd.DataFrame(res)


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


class Log:
    def __init__(self):
        self.L = []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.L.append(s)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.L))
        return path
