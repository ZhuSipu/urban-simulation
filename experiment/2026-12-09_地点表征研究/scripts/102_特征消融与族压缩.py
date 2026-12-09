# -*- coding: utf-8 -*-
"""
102_特征消融与族压缩.py

三个问题
  ① 79 维里哪些特征删掉不影响准确率？（住宿地点有没有用？）
  ② 有没有哪些特征可以成族压缩？
  ③ 压缩后会不会掉分？

方法
  - 单族消融：把某一族整族删掉，看三档均值变化
  - 单特征消融：逐个删掉 79 维里的每一个，记录变化
  - 族压缩：把同族多列换成该族第一个主成分，看掉多少分换多少维
  - 全部用同一套按类别切分的 7 折，6 折训练 1 折验证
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
from sklearn.decomposition import PCA  # noqa: E402

DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))
H = C.build_human_features()
BANDS = ["q38", "q39", "q40"]
PARAMS = {"q38": (500, 8, 5), "q39": (500, 8, 5), "q40": (500, 10, 5)}
FOLDS = C.load_folds()

# ---- 语义分组 ----
GROUPS = {
    "性别年龄": ["女", "年龄", "年级", "本科生"],
    "交通工具": ["有自行车", "有电动车", "无交具", "地铁0", "地铁1", "地铁2",
                 "地铁3", "自行车0", "自行车1", "自行车2", "自行车3",
                 "步行0", "步行1", "步行2", "步行3", "不适用0", "不适用1",
                 "不适用2", "不适用3"],
    "共享单车": ["集享经常", "集享从不"],
    "开销": ["开销"],
    "时间分配": ["W期0", "W期1", "W期2", "W期3", "W期4", "W期5",
                 "E期0", "E期1", "E期2", "E期3", "E期4", "E期5",
                 "工作日总时长", "休息日总时长", "自由时间差"],
    "校外比例": ["校外购物", "校外就医", "校外自习", "校外锻炼"],
    "活动时长": ["活动时长0", "活动时长1", "活动时长2", "活动时长3"],
    "单次消费": ["单次消费0", "单次消费1", "单次消费2"],
    "单程时长": ["单程时长0", "单程时长1", "单程时长2", "单程时长3"],
    "可接受时长": ["可接受时长0", "可接受时长1", "可接受时长2", "可接受时长3"],
    "住宿地点": ["住紫荆", "住双清", "住南区", "住校外"],
    "院系": [f"院{i}" for i in range(15)],
}


def eval_cols(cols, tag=""):
    """给定特征列名，返回三档均值与各档"""
    res = {}
    for q in BANDS:
        sub = DF[DF["档"] == q].reset_index(drop=True)
        ids = sub["序号"].values
        y = sub["标签"].astype(str).values
        X = H.reindex(ids)[cols]
        mu, sd = H[cols].mean(), H[cols].std().replace(0, 1)
        Xz = ((X - mu) / sd).fillna(0).values
        ne, md, ml = PARAMS[q]
        a = []
        for f in range(len(FOLDS)):
            te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                           for i in ids])
            if te.sum() < 40:
                continue
            rf = RandomForestClassifier(
                n_estimators=ne, max_depth=md, min_samples_leaf=ml,
                random_state=0, n_jobs=1)
            rf.fit(Xz[~te], y[~te])
            a.append(float((rf.predict(Xz[te]) == y[te]).mean()))
        res[q] = float(np.mean(a))
    res["均值"] = float(np.mean([res[q] for q in BANDS]))
    return res


def main():
    log = C.Log("# 特征消融与族压缩\n")
    ALL = list(H.columns)
    base = eval_cols(ALL)
    log(f"\n## 基线（全部 {len(ALL)} 维）\n")
    log(f"q38 {base['q38']:.4f} ｜ q39 {base['q39']:.4f} ｜ "
        f"q40 {base['q40']:.4f} ｜ **均值 {base['均值']:.4f}**\n")
    print("base", base)

    # ---------------- ① 整族消融 ----------------
    log("\n## ① 整族删除\n")
    log("> 删掉整族后若不掉分，说明该族无用\n")
    log("| 族 | 维数 | q38 | q39 | q40 | 均值 | 变化 |")
    log("|---|---|---|---|---|---|---|")
    rows = []
    for g, cols in GROUPS.items():
        cols = [c for c in cols if c in ALL]
        if not cols:
            continue
        keep = [c for c in ALL if c not in cols]
        r = eval_cols(keep)
        rows.append((g, len(cols), r))
        log(f"| {g} | {len(cols)} | {r['q38']:.4f} | {r['q39']:.4f} | "
            f"{r['q40']:.4f} | {r['均值']:.4f} | "
            f"{r['均值']-base['均值']:+.4f} |")
        print(g, round(r["均值"], 4), round(r["均值"] - base["均值"], 4))

    log("\n### 按损失排序（损失越小越可删）\n")
    log("| 族 | 变化 |")
    log("|---|---|")
    for g, n, r in sorted(rows, key=lambda t: -(t[2]["均值"] - base["均值"])):
        log(f"| {g} | {r['均值']-base['均值']:+.4f} |")

    # ---------------- ② 单特征消融 ----------------
    log("\n\n## ② 单个特征删除\n")
    log("> 只删一列，看三档均值变化\n")
    log("| 特征 | 变化 |")
    log("|---|---|")
    single = []
    for c in ALL:
        keep = [x for x in ALL if x != c]
        r = eval_cols(keep)
        single.append((c, r["均值"] - base["均值"]))
    for c, d in sorted(single, key=lambda t: -t[1]):
        log(f"| {c} | {d:+.4f} |")
    print("worst single:", sorted(single, key=lambda t: -t[1])[:5])

    # ---------------- ③ 族压缩 ----------------
    log("\n\n## ③ 族压缩：同族多列换成主成分\n")
    log("| 族 | 原维数 | 压缩后 | 均值 | 变化 |")
    log("|---|---|---|---|---|")
    for g, cols in GROUPS.items():
        cols = [c for c in cols if c in ALL]
        if len(cols) < 2:
            continue
        Z = ((H[cols] - H[cols].mean()) / H[cols].std().replace(0, 1)).fillna(0)
        pc = PCA(n_components=1, random_state=0).fit_transform(Z.values)
        H2 = H.copy()
        for c in cols:
            H2[c] = 0.0
        H2["__pc"] = pc[:, 0]
        keep = [c for c in ALL if c not in cols] + ["__pc"]
        # 直接用 H2 评估
        res = {}
        for q in BANDS:
            sub = DF[DF["档"] == q].reset_index(drop=True)
            ids = sub["序号"].values
            y = sub["标签"].astype(str).values
            X = H2.reindex(ids)[keep]
            mu, sd = H2[keep].mean(), H2[keep].std().replace(0, 1)
            Xz = ((X - mu) / sd).fillna(0).values
            ne, md, ml = PARAMS[q]
            a = []
            for f in range(len(FOLDS)):
                te = np.array([int(i) in set(int(j) for j in FOLDS[f][1])
                               for i in ids])
                if te.sum() < 40:
                    continue
                rf = RandomForestClassifier(
                    n_estimators=ne, max_depth=md, min_samples_leaf=ml,
                    random_state=0, n_jobs=1)
                rf.fit(Xz[~te], y[~te])
                a.append(float((rf.predict(Xz[te]) == y[te]).mean()))
            res[q] = float(np.mean(a))
        res["均值"] = float(np.mean([res[q] for q in BANDS]))
        log(f"| {g} | {len(cols)} | 1 | {res['均值']:.4f} | "
            f"{res['均值']-base['均值']:+.4f} |")
        print("compress", g, round(res["均值"], 4))

    log.save(os.path.join(PA.D_MODEL, "102_特征消融与族压缩.md"))


if __name__ == "__main__":
    main()
