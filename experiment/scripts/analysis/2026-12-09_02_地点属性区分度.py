# -*- coding: utf-8 -*-
"""
81_地点属性的区分度.py

79：留一地点召回 0.0000 —— 模型毫无推演能力
70：条件 logit 0.3827 —— 因为地点属性没区分度

本脚本找出真正能区分地点的属性，为重建选择模型做准备。

关键：条件 logit 需要的是"地点的客观属性"，
不能是"从这个地点的人身上统计出来的东西"（如 吸引力评分、原因占比、
去过人数、停留时长）—— 那些是答案回填，做了也没推演能力。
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

OLD = pd.read_csv(PA.P_PLACE_OLD, index_col=0)
NEW = pd.read_csv(PA.P_PLACE_NEW, index_col=0)
DF = pd.read_csv(os.path.join(PA.D_CHOICE, "选择集_原始重建.csv"))

# 答案回填类列（不能用）
LEAKY = ["去过人数", "停留时长_分", "单次消费_元", "实际出行时长_分",
         "实际出行费用_元", "可靠性_%", "吸引力评分",
         "原因占比_距离近", "原因占比_商品多", "原因占比_环境好",
         "原因占比_规模大", "原因占比_级别高", "原因占比_价格便宜"]

log = C.Log("# 地点属性的区分度\n")


def report(df, name, exclude_leaky=True):
    rows = []
    for c in df.columns:
        if c in ("档位", "坐标", "高德名称", "高德分类", "类型", "落位方式"):
            continue
        if exclude_leaky and c in LEAKY:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().sum() < 5:
            continue
        cv = v.std() / (abs(v.mean()) + 1e-9)
        rows.append((c, v.nunique(), float(v.std()), float(cv),
                     float(v.min()), float(v.max())))
    rows.sort(key=lambda r: -r[3])
    log(f"\n## {name}：按变异系数排序（前 25）\n")
    log("| 属性 | 唯一值 | 标准差 | 变异系数 | 范围 |")
    log("|---|---|---|---|---|")
    for c, nu, sd, cv, mn, mx in rows[:25]:
        mark = " ⚠️" if nu <= 1 else ""
        log(f"| {c} | {nu}{mark} | {sd:.3f} | {cv:.3f} | "
            f"{mn:.2f}–{mx:.2f} |")
    const = [r for r in rows if r[1] <= 1]
    log(f"\n**常数属性（无区分度）：{len(const)} / {len(rows)}**")
    return rows


def main():
    r_old = report(OLD, "旧版地点属性（46列）")
    r_new = report(NEW, "新版地点属性（202列）")

    # 展示答案回填类有多大区分度（说明它们"有用但不能用"）
    log("\n## 对照：答案回填类属性的区分度\n")
    log("| 属性 | 唯一值 | 变异系数 | 备注 |")
    log("|---|---|---|---|")
    for c in LEAKY:
        for df, nm in [(OLD, "旧")]:
            if c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce")
                cv = v.std() / (abs(v.mean()) + 1e-9)
                log(f"| {c} | {v.nunique()} | {cv:.3f} | 答案回填 |")

    log("\n## 结论\n")
    log("- 条件 logit 必须用**客观属性**（距离、容量、业态、消费水平）")
    log("- 答案回填属性虽然区分度高，但抽走地点就失效，无法推演")
    log("- 下一步：用客观属性重建选择模型，并用留一地点实验检验")

    log.save(os.path.join(PA.D_DIAG, "81_地点属性的区分度.md"))


if __name__ == "__main__":
    main()
