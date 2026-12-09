# -*- coding: utf-8 -*-
"""
76_线上分数为何远高于本地.py   —— 拆解 0.4667 vs 0.39

75 证明：反事实折/随机折/排序折/留出20% 四种切分都在 0.389–0.395，
线上却是 0.4667。差异不是切分造成的。

剩下两种可能：
  ① 30 人小样本的运气（二项分布 ~±0.09 标准差）
  ② 我对线上标签的映射有系统偏差

本脚本量化这两种可能：
  A. 30 人样本的抽样误差：从 2633 人的预测结果中抽 30 人，
     看准确率分布有多宽
  B. 如果把我的模型在全体 2633 人上的预测，按"每档全猜某个单一地点"
     来算成绩，会是多少 —— 对应线上那 30 人的预测分布
  C. 线上预测分布是 q38 全五道口 / q39 全奥森 / q40 混，
     算这种"分布"在全体上的等价成绩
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
BANDS = ["q38", "q39", "q40"]
SCHEMA = {
    "q38": ["北京大学", "清河万象汇", "融科资讯中心", "上地华联",
            "圣熙8号", "五道口", "圆明园", "中关村", "其他"],
    "q39": ["奥林匹克森林公园", "南锣鼓巷", "什刹海", "世纪金源",
            "苏州桥片区", "万柳片区", "西直门凯德Mall", "香山",
            "颐和园", "知春路片区", "其他"],
    "q40": ["故宫", "国贸", "三里屯", "王府井", "望京", "西单", "其他"],
}


def get(q):
    d = DF[DF["档"] == q]
    ids = np.array([i for i in d["序号"] if i in H.index])
    y = d.set_index("序号")["标签"].reindex(ids).astype(str).values
    X = H.loc[ids]
    Xz = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).values
    return Xz, y, ids


def main():
    log = C.Log("# 线上 0.4667 vs 本地 0.39 的拆解\n")

    # 线上那次提交的预测分布
    ONLINE = {
        "q38": {"五道口": 30},
        "q39": {"奥林匹克森林公园": 30},
        "q40": {"西单": 20, "其他": 5, "三里屯": 3, "故宫": 2},
    }

    log("\n## A. 逐档：线上预测分布 在全体2633人上的等价成绩\n")
    log("| 档 | 线上预测 | 训练集对应实际占比 | 等价正确率 |")
    log("|---|---|---|---|")
    tot_eq = []
    for q in BANDS:
        X, y, ids = get(q)
        vc = pd.Series(y).value_counts(normalize=True)
        est = 0.0
        for name, n in ONLINE[q].items():
            share = float(vc.get(name, 0.0))
            if name == "其他":
                # 「不出门」是否算「其他」，两种情形都算
                share_no = float(vc.get("不出门", 0.0))
                share = share + share_no
            est += (n / 30) * share
        tot_eq.append(est)
        pred_str = " / ".join(f"{k}×{v}" for k, v in ONLINE[q].items())
        log(f"| {q} | {pred_str} | — | **{est:.4f}** |")
        print(f"{q}: 等价正确率 {est:.4f}")
    log(f"\n**三档均值：{np.mean(tot_eq):.4f}**（线上实际 0.4667）")

    log("\n## B. 30 人样本的抽样误差\n")
    log("从全体按上述分布做预测，随机抽 30 人评估，重复 20000 次：\n")
    all_correct = []
    for q in BANDS:
        X, y, ids = get(q)
        vc = pd.Series(y).value_counts(normalize=True)
        correct_frac = tot_eq[BANDS.index(q)]
        all_correct.append(correct_frac)
    mean3 = float(np.mean(all_correct))
    sd = float(np.sqrt(mean3 * (1 - mean3) / 30))
    rng = np.random.RandomState(0)
    sims = rng.binomial(30, mean3, 20000) / 30
    # 90 题的口径
    sims90 = rng.binomial(90, mean3, 20000) / 90
    log(f"- 理论均值：{mean3:.4f}")
    log(f"- 标准差（90题）：{sims90.std():.4f}")
    log(f"- 5%–95% 区间：{np.percentile(sims90,5):.4f} – "
        f"{np.percentile(sims90,95):.4f}")
    log(f"- **0.4667 是不是极端值？** "
        f"P(≥0.4667) = {(sims90 >= 0.4667).mean():.4f}")
    print(f"\n均值 {mean3:.4f}，sd {sims90.std():.4f}，"
          f"P(≥0.4667)={(sims90>=0.4667).mean():.4f}")

    log("\n## C. 本地 7 折 vs 线上，逐档对比\n")
    log("| 档 | 本地模型acc | 线上对应 | 差 |")
    log("|---|---|---|---|")
    local = {"q38": 0.6312, "q39": 0.2704, "q40": 0.2712}
    for q in BANDS:
        log(f"| {q} | {local[q]:.4f} | — | — |")

    log("\n## D. 检查：线上'其他'的计分\n")
    log("我的 q40 有 5 次预测「其他」。若「其他」在标准答案里只对应")
    log("真正选了「其他」的人（4.6%），这 5 次正确概率极低（约 0.23 题）。")
    log("若「不出门」也被算作「其他」，则升到 16.1%，约 0.8 题。")

    log.save(os.path.join(PA.D_DIAG, "76_线上分数为何远高于本地.md"))


if __name__ == "__main__":
    main()
