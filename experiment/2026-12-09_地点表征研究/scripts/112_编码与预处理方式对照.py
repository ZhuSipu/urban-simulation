# -*- coding: utf-8 -*-
"""
112_编码与预处理方式对照.py

背景
  12-11 版与 104 脚本只差标准化口径，线上 Batch1 从 0.4444 变 0.4667、
  Batch2 从 0.4778 变 0.5000，差 2-3 题。说明预处理方式有实质影响，
  需要系统比较，而不是随手选一种。

对照维度
  A 编码方式（针对类别型特征）
    A1 现状：Q7 交通工具拆成 3 个二值 + Q19 拆成 4 类 × 4 题 = 19 维
    A2 精简：Q7 用单列序数编码，Q19 只保留"是否地铁"1 维
    A3 独热：Q7 完整 one-hot

  B 连续型特征的预处理
    B0 不处理
    B1 档内标准化（均值/标准差，基于全量）
    B2 档内标准化（基于训练折，无泄漏）
    B3 分位数变换到均匀分布
    B4 秩变换（排名归一化）

  C 时间分配（Q10/Q11 各 6 类）
    C0 序数编码（现状，按区间中值 0/0.5/2/4/6/8/10）
    C1 归一化比例（各占一天的比例）
    C2 二值化（各 > 2 小时）

评价：7 折，三档均值。基线为 A1+B1+C0（即 model_2026-12-08 的口径）。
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
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.preprocessing import QuantileTransformer  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H79 = C.build_human_features()
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}
FOLDS = C.load_folds()

RAW = pd.read_excel(os.path.join(PA._ROOT, "Data_Out", "Raw_Out.xlsx"))
RAW = RAW.copy()
if "序号" not in RAW.columns:
    RAW.insert(0, "序号", np.arange(1, len(RAW) + 1))

SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0,
        "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}

# Q7 交通工具的原始选项
Q7_OPTS = ["自行车", "电动车", "都没有"]
# Q19 交通方式
Q19_OPTS = ["地铁", "自行车", "步行", "公交", "出租", "电动车"]


def col_pref(df, pref):
    return [c for c in df.columns if str(c).startswith(pref)]


# ---------------- A：编码方式 ----------------
def encode_q7_q19(df, mode):
    """Q7 与 Q19 的编码，维数不同"""
    out = {}
    c7 = col_pref(df, "7、")[0]
    s7 = df[c7].astype(str)
    q19 = col_pref(df, "19、")

    if mode == "A1":                       # 现状：3 + 4×4 = 19 维
        out["有自行车"] = s7.str.contains("自行车").astype(float)
        out["有电动车"] = s7.str.contains("电动").astype(float)
        out["无交具"] = s7.str.contains("都没有").astype(float)
        for i, c in enumerate(q19):
            s = df[c].astype(str)
            for k in ["地铁", "自行车", "步行", "不适用"]:
                out[f"{k}{i}"] = s.str.contains(k).astype(float)

    elif mode == "A2":                     # 精简：1 + 4 = 5 维
        # Q7 序数：0=都没有, 1=仅共享, 2=有自行车, 3=有电动车(含自行车)
        v = np.zeros(len(df))
        v += s7.str.contains("自行车").astype(float)
        v += 2 * s7.str.contains("电动").astype(float)
        out["交具水平"] = v
        for i, c in enumerate(q19):
            out[f"地铁{i}"] = df[c].astype(str).str.contains("地铁").astype(float)

    elif mode == "A3":                     # 独热：3 + 4×6 = 27 维
        for k in Q7_OPTS:
            out[f"Q7_{k}"] = s7.str.contains(k).astype(float)
        for i, c in enumerate(q19):
            s = df[c].astype(str)
            for k in Q19_OPTS:
                out[f"{k}{i}"] = s.str.contains(k).astype(float)
    return out


# ---------------- C：时间分配编码 ----------------
def encode_time(df, mode):
    out = {}
    for pref, tag in [("10、", "W"), ("11、", "E")]:
        cs = col_pref(df, pref)
        vals = []
        for i, c in enumerate(cs):
            v = np.asarray(df[c].astype(str).map(SLOT).fillna(0.0), dtype=float)
            vals.append(v)
        M = np.column_stack(vals) if vals else np.zeros((len(df), 0))
        if mode == "C0":                   # 序数（现状）
            for i in range(M.shape[1]):
                out[f"{tag}期{i}"] = M[:, i]
            out[f"{tag}总"] = M.sum(1)
        elif mode == "C1":                 # 归一化比例
            tot = M.sum(1, keepdims=True)
            tot[tot == 0] = 24.0
            for i in range(M.shape[1]):
                out[f"{tag}期{i}"] = M[:, i] / tot[:, 0]
        elif mode == "C2":                 # 二值化 >2h
            for i in range(M.shape[1]):
                out[f"{tag}期{i}"] = (M[:, i] > 2.0).astype(float)
    return out


def build_matrix(enc, time_mode):
    """按指定编码方式重建特征矩阵"""
    want = ["女", "年龄", "年级", "本科生", "集享经常", "集享从不",
            "开销", "校外购物", "校外就医", "校外自习", "校外锻炼"]
    parts = [H79[[c for c in want if c in H79.columns]].copy()]
    # 活动/消费/时长/可接受
    fixed = [c for c in H79.columns if c.startswith(("活动时长", "单次消费",
                                                     "单程时长", "可接受时长",
                                                     "住", "院"))]
    parts.append(H79[fixed])
    # 时间分配
    t = encode_time(RAW, time_mode)
    parts.append(pd.DataFrame(t, index=RAW["序号"].values))
    # Q7/Q19
    e = encode_q7_q19(RAW, enc)
    parts.append(pd.DataFrame(e, index=RAW["序号"].values))
    X = pd.concat(parts, axis=1)
    # 统一到历史 2633 人的序号
    X = X.reindex(H79.index)
    return X


# ---------------- B：标准化 ----------------
def prep(Xtr, Xte, mode, i_tr=None, i_all=None):
    if mode == "B0":
        return Xtr.values, Xte.values
    if mode == "B1":                       # 全量标准化（含测试折信息）
        mu, sd = i_all.mean(), i_all.std().replace(0, 1)
        return (((Xtr - mu) / sd).fillna(0).values,
                ((Xte - mu) / sd).fillna(0).values)
    if mode == "B2":                       # 训练折标准化
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
        return (((Xtr - mu) / sd).fillna(0).values,
                ((Xte - mu) / sd).fillna(0).values)
    if mode in ("B3", "B4"):
        qt = QuantileTransformer(output_distribution="uniform",
                                 n_quantiles=min(500, len(Xtr)),
                                 random_state=0)
        qt.fit(Xtr)
        return qt.transform(Xtr), qt.transform(Xte)
    raise ValueError(mode)


def run(enc, prep_mode, time_mode):
    X = build_matrix(enc, time_mode)
    accs = {q: [] for q in BANDS}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values if False else \
            pd.Series(sub["标签"].astype(str).values)
        Xi = X.loc[ids]
        ne, md, ml = PARAMS[q]
        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue
            A, B = prep(Xi[~te], Xi[te], prep_mode, Xi[~te], Xi)
            rf = RandomForestClassifier(n_estimators=ne, max_depth=md,
                                        min_samples_leaf=ml, random_state=0,
                                        n_jobs=1)
            rf.fit(A, y[~te].values)
            accs[q].append(float((rf.predict(B) == y[te].values).mean()))
    return {q: float(np.mean(v)) for q, v in accs.items() if v}


def main():
    log = C.Log("# 编码与预处理方式对照\n")
    log("\n## 为什么要做这个\n")
    log("12-11 版与 104 脚本只差标准化口径，线上 Batch1 从 0.4444 变 0.4667、")
    log("Batch2 从 0.4778 变 0.5000，差 2–3 题。")
    log("说明预处理有实质影响，需要系统比较而非随手选一种。\n")

    base = run("A1", "B1", "C0")
    bm = float(np.mean(list(base.values())))
    log(f"\n**基线（A1+B1+C0，即 model_2026-12-08 口径）：{bm:.4f}**\n")

    # ---------------- A 编码 ----------------
    log("\n## A 类别型特征的编码方式\n")
    log("| 编码 | 说明 | 维数 | q38 | q39 | q40 | 均值 | 变化 |")
    log("|---|---|---|---|---|---|---|---|")
    for enc, desc in [("A1", "现状：Q7 拆 3 二值 + Q19 拆 4×4"),
                      ("A2", "精简：Q7 序数 + Q19 仅地铁"),
                      ("A3", "独热：Q7 全 one-hot + Q19 全 one-hot")]:
        r = run(enc, "B1", "C0")
        n = build_matrix(enc, "C0").shape[1]
        m = float(np.mean(list(r.values())))
        log(f"| {enc} | {desc} | {n} | {r['q38']:.4f} | {r['q39']:.4f} | "
            f"{r['q40']:.4f} | {m:.4f} | {m-bm:+.4f} |")
        print(enc, n, round(m, 4))

    # ---------------- B 预处理 ----------------
    log("\n## B 连续型特征的预处理\n")
    log("| 预处理 | 说明 | q38 | q39 | q40 | 均值 | 变化 |")
    log("|---|---|---|---|---|---|---|")
    for pm, desc in [("B0", "不处理"),
                     ("B1", "全量标准化（含测试折，**有泄漏**）"),
                     ("B2", "训练折标准化（无泄漏）"),
                     ("B3", "分位数变换到均匀"),
                     ("B4", "秩变换")]:
        r = run("A1", pm, "C0")
        m = float(np.mean(list(r.values())))
        log(f"| {pm} | {desc} | {r['q38']:.4f} | {r['q39']:.4f} | "
            f"{r['q40']:.4f} | {m:.4f} | {m-bm:+.4f} |")
        print(pm, round(m, 4))

    # ---------------- C 时间分配 ----------------
    log("\n## C 时间分配的编码方式\n")
    log("| 编码 | 说明 | q38 | q39 | q40 | 均值 | 变化 |")
    log("|---|---|---|---|---|---|---|")
    for cm, desc in [("C0", "序数（区间中值）"),
                     ("C1", "归一化比例"),
                     ("C2", "二值化 >2 小时")]:
        r = run("A1", "B1", cm)
        m = float(np.mean(list(r.values())))
        log(f"| {cm} | {desc} | {r['q38']:.4f} | {r['q39']:.4f} | "
            f"{r['q40']:.4f} | {m:.4f} | {m-bm:+.4f} |")
        print(cm, round(m, 4))

    log.save(os.path.join(PA.D_MODEL, "112_编码与预处理对照.md"))


if __name__ == "__main__":
    main()
