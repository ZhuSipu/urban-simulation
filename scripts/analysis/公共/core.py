# -*- coding: utf-8 -*-
"""
core.py  —— 公共：特征构建 + 7 折评估 + 候选级模型

设计要点（吸取旧项目教训）：
  1. 所有评估严格用 7 折外，绝不碰测试折
  2. 特征只用 Q1–Q21（预测时可得）
  3. 默认同时报告三个参照系：多数类 / 份额基线 / 当前模型
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from 公共 import paths as P  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402,F401

warnings.filterwarnings("ignore")

# ---------------- 标签口径 ----------------
MODE_NEW_MOD = "new_mod"     # 23 地点 + 不出门（剔除散落）
MODE_NEW_FULL = "new_full"   # 23 地点 + 不出门 + 其他散落
MODE_OLD = "old"             # 旧口径：其他整体一类


def load_choice_sets():
    return pd.read_csv(os.path.join(P.D_CHOICE, "choice_sets.csv"))


def get_xy(cs, q, mode=MODE_NEW_MOD):
    """返回 (DataFrame[序号, lab], 候选名列表)"""
    sub = cs[cs["档"] == q].copy()
    places = P.PLACES[q]
    if mode == MODE_OLD:
        names = places + ["其他"]
        sub["lab"] = sub["原始值"].astype(str).apply(
            lambda s: s if not s.startswith("其他") else "其他")
        sub = sub[sub["lab"].isin(names)]
    elif mode == MODE_NEW_FULL:
        names = places + ["不出门", "其他散落"]
        lab = sub["标签"].astype(str)
        lab = np.where(sub["标签类型"] == "other", "其他散落", lab)
        sub["lab"] = pd.Series(lab, index=sub.index).where(lambda s: s.isin(names), "其他散落")
    elif mode == MODE_NEW_MOD:
        names = places + ["不出门"]
        sub = sub[sub["标签类型"] != "other"]
        sub["lab"] = sub["标签"].where(sub["标签"].isin(names), "不出门")
    else:
        raise ValueError(mode)
    return sub[["序号", "lab"]].reset_index(drop=True), names


# ---------------- 人的特征 ----------------
P_RAW = os.path.join(os.path.dirname(P.P_CLEAN), "Raw_Out.xlsx")


def _load_people():
    """优先用原始数据（2633 人）；原始文件缺失时退回清洗后数据"""
    if os.path.exists(P_RAW):
        return pd.read_excel(P_RAW, sheet_name="Sheet1"), "raw"
    return pd.read_excel(P.P_CLEAN, sheet_name="清洗后数据"), "clean"


def build_human_features(source="raw"):
    """Q1–Q21 → 数值特征矩阵（序号为索引）

    source: "raw"   → Raw_Out.xlsx 全部 2633 人（默认，与原始选择集对齐）
            "clean" → Clean_Final.xlsx 2505 人（旧口径）
    """
    if source == "clean":
        df = pd.read_excel(P.P_CLEAN, sheet_name="清洗后数据")
    else:
        df = _load_people()[0]
    out = pd.DataFrame({"序号": df["序号"]})
    SLOT = {"无": 0.0, "<1h": 0.5, "1-3h": 2.0, "3-5h": 4.0,
            "5-7h": 6.0, "7-9h": 8.0, "≥9h": 10.0}

    def col(pref):
        cs_ = [c for c in df.columns if str(c).startswith(pref)]
        return cs_

    # Q1 性别
    c = col("1、")[0]
    out["女"] = (df[c].astype(str) == "女").astype(float)
    # Q2 年龄
    AGE = {"17-18": 0, "19-20": 1, "21-22": 2, "23-24": 3, "24岁以上": 4}
    c = col("2、")[0]
    out["年龄"] = df[c].astype(str).map(AGE).fillna(1.0)
    # Q5 年级（研究生统一为 4）
    G = {"大一": 0, "大二": 1, "大三": 2, "大四": 3}
    c = col("5、")[0]
    out["年级"] = df[c].astype(str).map(G).fillna(4.0)
    out["本科生"] = (out["年级"] < 4).astype(float)
    # Q7 交通工具
    c = col("7、")[0]
    s = df[c].astype(str)
    out["有自行车"] = s.str.contains("自行车").astype(float)
    out["有电动车"] = s.str.contains("电动").astype(float)
    out["无交具"] = s.str.contains("都没有").astype(float)
    # Q8 共享单车
    c = col("8、")[0]
    ss = df[c].astype(str)
    out["集享经常"] = (ss == "经常使用").astype(float)
    out["集享从不"] = (ss == "从不使用").astype(float)
    # Q9 开销
    ORD = {"500以下": 0, "500-1000元": 1, "1000-2000元": 2,
           "2000-3000元": 3, "3000-5000元": 4, "5000元以上": 5}
    c = col("9、")[0]
    out["开销"] = df[c].astype(str).map(ORD).fillna(2.0)
    # Q10/Q11 时间分配
    for prefix, tag in [("10、", "W"), ("11、", "E")]:
        for i, c in enumerate(col(prefix)):
            out[f"{tag}期{i}"] = np.asarray(
                df[c].astype(str).map(SLOT).fillna(0.0), dtype=float)
    wc = [c for c in out.columns if c.startswith("W期")]
    ec = [c for c in out.columns if c.startswith("E期")]
    out["工作日总时长"] = out[wc].sum(axis=1)
    out["休息日总时长"] = out[ec].sum(axis=1)
    out["自由时间差"] = out["休息日总时长"] - out["工作日总时长"]
    # Q13–Q16 校内外比例（保留校外那条）
    for q, name in [("13、", "校外购物"), ("14、", "校外就医"),
                    ("15、", "校外自习"), ("16、", "校外锻炼")]:
        cs_ = col(q)
        if len(cs_) >= 2:
            out[name] = pd.to_numeric(df[cs_[-1]], errors="coerce").fillna(0.0).astype(float)
        elif len(cs_) == 1:
            out[name] = 100.0 - pd.to_numeric(df[cs_[0]], errors="coerce").fillna(50.0).astype(float)
    # Q17–Q21
    for q, name in [("17、", "活动时长"), ("18、", "单次消费"),
                    ("20、", "单程时长"), ("21、", "可接受时长")]:
        for i, c in enumerate(col(q)):
            out[f"{name}{i}"] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float)
    # Q19 交通方式
    for i, c in enumerate(col("19、")):
        s = df[c].astype(str)
        out[f"地铁{i}"] = s.str.contains("地铁").astype(float)
        out[f"自行车{i}"] = s.str.contains("自行车").astype(float)
        out[f"步行{i}"] = s.str.contains("步行").astype(float)
        out[f"不适用{i}"] = s.str.contains("不适用").astype(float)
    # Q6 居住地分组（紫荆/南区/校内/校外）
    c = col("6、")[0]
    s = df[c].astype(str)
    out["住紫荆"] = s.str.contains("紫荆").astype(float)
    out["住双清"] = s.str.contains("双清").astype(float)
    out["住南区"] = s.str.contains("南区").astype(float)
    out["住校外"] = (~s.str.contains("紫荆|双清|南区|公寓|号楼|宿舍")).astype(float)
    # 院系 one-hot（top 15，其余归"其他"）
    c = col("3、")[0]
    dept = df[c].astype(str)
    top = dept.value_counts().head(15).index
    for i, d in enumerate(top):
        out[f"院{i}"] = (dept == d).astype(float)

    return out.set_index("序号")


# ---------------- 7 折 ----------------
FOLD_DIRS = sorted(
    f for f in os.listdir(P.P_FOLDS)
    if f.startswith("fold") and os.path.isdir(os.path.join(P.P_FOLDS, f))
)


def load_folds():
    """返回 [(test_ids_array, train_ids_array), ...]"""
    out = []
    for fd in FOLD_DIRS:
        te = pd.read_csv(os.path.join(P.P_FOLDS, fd, "test_ids.csv"))["序号"].values
        tr = pd.read_csv(os.path.join(P.P_FOLDS, fd, "train_ids.csv"))["序号"].values
        out.append((te, tr))
    return out


# ---------------- 评估 ----------------
def eval_multiclass(X_by_id, y_by_id, folds, fit_predict):
    """通用多分类评估

    X_by_id : DataFrame(index=序号, columns=特征)
    y_by_id : Series(index=序号) 类别字符串
    fit_predict : (X_tr, y_tr, X_te) -> pred
    返回 dict(acc, major, lift, accs)
    """
    accs, majors = [], []
    for te, tr in folds:
        tr = tr[np.isin(tr, X_by_id.index)]
        te = te[np.isin(te, X_by_id.index)]
        if len(te) == 0:
            continue
        Xtr, ytr = X_by_id.loc[tr].values, y_by_id.loc[tr].values
        Xte, yte = X_by_id.loc[te].values, y_by_id.loc[te].values
        pred = fit_predict(Xtr, ytr, Xte)
        accs.append(float((pred == yte).mean()))
        # 训练折份额 argmax 基线
        vc = pd.Series(ytr).value_counts()
        majors.append(float((yte == vc.index[0]).mean()))
    return {
        "acc": float(np.mean(accs)),
        "acc_sd": float(np.std(accs)),
        "major": float(np.mean(majors)),
        "lift": float(np.mean(accs) - np.mean(majors)),
        "accs": accs,
    }


class Log:
    def __init__(self, title=None):
        self.buf = []
        if title:
            self.buf.append(title + "\n")

    def __call__(self, s=""):
        self.buf.append(s)
        print(s)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.buf))
        print(f"\n→ {path}")
