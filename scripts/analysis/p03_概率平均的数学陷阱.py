# -*- coding: utf-8 -*-
"""89_留一测试的健全性检查

连续多个模型留一召回都是 0.0000，可疑。先验证测试本身。

检查：
  1. 如果没有"新地点"，RF 对西单的召回是多少？（应该 > 0）
  2. 加了"新地点"候选后，它的分数与最高分差多少？
  3. 相似度加权是否为 0（导致 score_new=0，永远输）？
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

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)


def build_place():
    A = pd.DataFrame(index=OLD.index)
    for c in ["骑行时长_分", "步行时长_分", "公交费用_元",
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
    return (A - A.mean()) / (A.std() + 1e-9)


PLACE = build_place()
Zv = PLACE.values
Zv = Zv / (np.linalg.norm(Zv, axis=1, keepdims=True) + 1e-9)
SIM = Zv @ Zv.T
names = list(PLACE.index)


def get(q):
    d = DF[DF["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    return Xz, y, ids


q = "q40"
Xh, y, ids = get(q)
places = [p for p in dict.fromkeys(DF[DF["档"] == q]["标签"])
          if p in PLACE.index]
print("地点:", places)
vcy = pd.Series(y).value_counts()
print(vcy.to_dict())

place = "西单"
mt, me = y != place, y == place
print(f"\n抽走 {place}: 训练 {mt.sum()} 测试 {me.sum()}")
rf = RandomForestClassifier(n_estimators=300, max_depth=8,
                            min_samples_leaf=5, random_state=0, n_jobs=1)
rf.fit(Xh[mt], y[mt])
cl = list(rf.classes_)
print("RF 学到的类:", cl)
P = rf.predict_proba(Xh[me])
print("P 形状:", P.shape)
print("RF 对西单样本的 argmax 分布:",
      pd.Series([cl[i] for i in P.argmax(1)]).value_counts().to_dict())

# 关键检查：如果不加"新地点"，西单样本被预测成什么
# 现在加"新地点"候选
kp = names.index(place)
w = np.array([SIM[kp, names.index(c)] if c in names else 0.0 for c in cl])
print(f"\n相似度权重 w ({len(w)} 维):", np.round(w, 3))
w = np.clip(w, 0, None)
print("w.sum() =", w.sum())
if w.sum() < 1e-9:
    print("*** w 全为 0！这就是 bug ***")
    w = np.ones(len(cl))
w = w / w.sum()
score_new = P @ w
print("score_new: 均值 {:.4f} 范围 {:.4f}-{:.4f}".format(
    score_new.mean(), score_new.min(), score_new.max()))
print("已有类分数 max: 均值 {:.4f}".format(P.max(1).mean()))
print("score_new - 已有max: 均值 {:.4f}".format(
    (score_new - P.max(1)).mean()))
print("\n→ 若 score_new 永远低于 P.max(1)，新地点永远赢不了")

# 修正思路：新地点应作为"额外候选"参与，分数需可比较
# P 是概率(0-1)，而新地点分数是加权平均概率，天然低于单类最大值
print("\n*** 关键 bug：概率的加权平均必然小于其中最大值 ***")
print("    所以 P@w <= max(P)，新地点永远输 —— 这是数学必然")
