# -*- coding: utf-8 -*-
"""
二元组合缺失扫描 (因素对)
--------------------------
与三元组扫描(组合缺失扫描.py)的分工:
  三元组扫描扣除两两结构, 报"三因素交互缺口";
  二元扫描以独立性为零假设, 报"两因素格子缺口" —— 其中既含真实两两结构
  (如院系×性别比例), 也含真缺失, 结合各因素对的 Cramér's V 与常识解读。

方法: C(5,2)=10 个因素对, 二维列联表,
  期望 E = 行合计×列合计/n,
  调整标准化残差 z = (O-E)/sqrt(E(1-p_i+)(1-p_j+))   (独立性模型的精确校正)。

口径: E≥3、缺口≥2 人才判定; 弱信号 z<-2, 强信号 z<-3;
  含"(跳过)"的格子不报警(已知跳答结构)。
另附: 每条信号是否被三元组扫描的信号包含(共证)。

输出(本目录): 二元组合统计.xlsx (信号清单/成对汇总/主题-取值), 二元组合报告.md
"""
import itertools
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

from 组合缺失扫描 import (FACTORS, SKIP, MIN_E, MIN_GAP, Z_WEAK, Z_STRONG,
                          load, ordered_levels)

SRC = Path(r"D:\研一 秋\城市模拟推演建模\Data_Out\Raw_Out.xlsx")
OUT = Path(r"D:\研一 秋\城市模拟推演建模\读数据")
TRIPLE_XLSX = OUT / "组合缺失统计.xlsx"          # 用于三元组共证对照


# 核心结论(人工判读, 数字经原始计数核实): 区分"孤立凹陷=候选真缺失"、
# "邻档补偿超编=档位画像位移"、"高V对=已知真实结构" 三类, 置于报告开头。
CORE_FINDINGS = [
    "## 〇、核心结论: 真正值得关注的缺口(先读这里)",
    "",
    "**判别规则**: 孤立凹陷(无补偿超编)→候选真缺失; 某档为零但邻档超编→档位画像位移(真实习惯);",
    "  高V因素对的信号→已知真实结构。组合层无随机大洞, 训练集空白集中在下列 A/B 两表。",
    "",
    "### A. 院系×开销 —— 档位画像异常(测试集若含这些组合将无支持)",
    "| 院系(总人数) | 空白档位 | 实际/期望 | z | 完整画像 |",
    "|---|---|---|---|---|",
    "| 工程物理系(59) | 1000-2000元 | 0 / 25.9 | -6.87 | 全系无人落此档; 500-1000(+5.9)与2000-3000(+3.2)两侧超编, 呈双峰 |",
    "| 材料学院(40) | 2000-3000元 | 0 / 11.5 | -4.06 | 500-1000超编(+4.5), 画像整体下移 |",
    "| 电机工程与应用电子技术系 | 500-1000元 | 0 / 10.5 | -3.49 | 1000-2000超编(+5.5), 画像整体上移, 更像真实档位习惯 |",
    "",
    "### B. 院系×年级 —— 本科层空白",
    "| 组合 | 实际/期望 | z | 判断 |",
    "|---|---|---|---|",
    "| 生命科学学院 × 大二 | 6 / 24.7 | -4.27 | 明显偏少(该系×大四也仅 1/10.1) |",
    "| 医学院 × 大二 / 大三 | 0/12.7, 0/9.8 | -3.99/-3.41 | 医学院本科只有大一(8人), 高年级本科整段缺失 |",
    "| 教育研究院 × 大一 | 0 / 9.6 | -3.61 | 可解释真实结构: 研究生院, 不招本科 |",
    "| 五道口金融学院 × 大一/19-20岁 | 0/3.5, 0/4.9 | -2.18/-2.76 | 同上(无本科低年级) |",
    "",
    "### C. 已识别的真实结构(高V对, 不作缺失处理)",
    "- 年龄×年级(V=0.563, 31强): 年级-年龄阶梯本身(24岁以上×大一 4/133 等) —— 即\"不可合并\"分析里的结构;",
    "- 性别×院系(V=0.502, 20强): 院系性别比(男×美院 18/63, 女×工物 0/22, 女×人文 0/10);",
    "- 年龄/年级/性别×开销: 学段-消费梯度与性别消费差(24岁以上×1000-2000 146/231, 大一×3000-5000 38/84,",
    "  男×3000-5000 150/208 vs 女×1000-2000 350/430) —— 整体位移非孤立凹陷, 建模时作交互特征而非插补对象。",
    "",
    "**对建模的含义**: A/B 类空白格若出现在测试集, 背景特征模型将无支持, 需学部粗粒度+开销池化兜底(见建模策略.md);",
    "  C 类作为交互项进入模型。",
    "",
]


def triple_flags() -> list[dict]:
    """读取三元组扫描的信号清单, 解析成约束字典列表"""
    if not TRIPLE_XLSX.exists():
        return []
    t = pd.read_excel(TRIPLE_XLSX, sheet_name="信号清单")
    out = []
    for s in t["缺失组合"].astype(str):
        cons = {}
        for part in s.split(" × "):
            if "=" in part:
                f, v = part.split("=", 1)
                cons[f.strip()] = v.strip()
        if cons:
            out.append(cons)
    return out


def cramers_v(tab: np.ndarray) -> tuple[float, float]:
    n = tab.sum()
    exp = np.outer(tab.sum(1), tab.sum(0)) / n
    chi2 = ((tab - exp) ** 2 / exp).sum()
    dof = (tab.shape[0] - 1) * (tab.shape[1] - 1)
    v = math.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    return v, float(chi2_dist.sf(chi2, dof))


def main() -> None:
    d = load()
    n_all = len(d)
    levels = {f: ordered_levels(d[f], f) for f in FACTORS}
    triples = triple_flags()

    flags, constraints, scan_rows, suppressed = [], [], [], 0
    for pair in itertools.combinations(FACTORS, 2):
        idx = pd.MultiIndex.from_product([levels[f] for f in pair], names=pair)
        obs = d.groupby(list(pair)).size().reindex(idx, fill_value=0).values \
               .reshape([len(levels[f]) for f in pair])
        rowtot, coltot = obs.sum(1), obs.sum(0)
        E = np.outer(rowtot, coltot) / obs.sum()
        denom = np.sqrt(E * (1 - rowtot / obs.sum())[:, None]
                          * (1 - coltot / obs.sum())[None, :])
        Z = np.zeros_like(E)
        np.divide(obs - E, denom, out=Z, where=denom > 0)

        stable = E >= MIN_E
        pos_arr = np.argwhere(stable & ((E - obs) >= MIN_GAP) & (Z < Z_WEAK))
        n_strong = int((stable & ((E - obs) >= MIN_GAP) & (Z < Z_STRONG)).sum())
        for pos in pos_arr:
            vals = {f: levels[f][p] for f, p in zip(pair, pos)}
            if any(SKIP in v for v in vals.values()):
                suppressed += 1
                continue
            o, e, z = int(obs[tuple(pos)]), float(E[tuple(pos)]), float(Z[tuple(pos)])
            constraints.append(vals)
            flags.append({
                "因素对": " × ".join(pair),
                "缺失组合": " × ".join(f"{f}={vals[f]}" for f in pair),
                "实际人数": o, "期望人数": round(e, 1),
                "缺口人数": round(e - o, 1),
                "缺口率": f"{(e - o) / e * 100:.0f}%",
                "残差z": round(z, 2),
                "信号级别": "强" if z < Z_STRONG else "弱",
                "三元组共证数": sum(1 for t in triples
                                     if all(t.get(f) == v for f, v in vals.items())),
            })
        v, p = cramers_v(obs)
        scan_rows.append({
            "因素对": " × ".join(pair),
            "Cramér's V": round(v, 3), "卡方p": f"{p:.1e}",
            "格子总数": obs.size, "可判定格子": int(stable.sum()),
            "强信号": n_strong, "弱信号": len(pos_arr) - n_strong,
        })

    flags = pd.DataFrame(flags).sort_values("残差z").reset_index(drop=True)
    scan_df = pd.DataFrame(scan_rows)

    val_cnt = Counter()
    for vals in constraints:
        for f, v in vals.items():
            val_cnt[(f, v)] += 1
    theme_val = pd.DataFrame(
        [{"因素": f, "取值": v, "出现次数": c} for (f, v), c in val_cnt.most_common(20)])

    OUT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT / "二元组合统计.xlsx", engine="openpyxl") as w:
        flags.to_excel(w, sheet_name="信号清单", index=False)
        scan_df.to_excel(w, sheet_name="成对汇总", index=False)
        theme_val.to_excel(w, sheet_name="主题-取值", index=False)

    n_strong_all = int((flags["信号级别"] == "强").sum())
    disp_cols = ["缺失组合", "实际人数", "期望人数", "缺口人数", "缺口率", "残差z", "三元组共证数"]
    lines = [
        "# 二元组合缺失扫描报告",
        f"- 数据: {n_all} 行; 五因素: " + "、".join(FACTORS),
        "- 方法: 10 个因素对的二维列联表, 独立性期望 E=行合计×列合计/n,",
        "  调整标准化残差 z=(O-E)/sqrt(E(1-p_i)(1-p_j))。",
        "- 解读: 二元信号 = 偏离独立性的缺口, **含真实两两结构**(如院系×性别比)与真缺失两类;",
        "  真实结构已被三元组扫描扣除, 因此两表对照读: 二元强+三元组无共证+高V对 → 多为真实结构;",
        "  二元强+低V对 → 更可能是真缺失。",
        f"- 口径: 期望人数≥{MIN_E:.0f}、缺口≥{MIN_GAP:.0f} 人才判定; 弱 z<{Z_WEAK}, 强 z<{Z_STRONG};",
        f"  含\"{SKIP}\"的格子不报警(压制 {suppressed} 个)。信号分级与三元组扫描一致。",
        "",
        *CORE_FINDINGS,
        "## 一、结论概览",
        f"- 共判定 {len(flags)} 个二元缺口组合, 其中**强信号 {n_strong_all} 个**。",
        "",
        "**各因素对情况** (V 大的对, 其信号多为真实结构):",
        scan_df.to_markdown(index=False),
        "",
        "## 二、强信号清单(按残差 z 从重到轻)",
        flags[flags["信号级别"] == "强"][disp_cols].to_markdown(index=False),
        "",
        "## 三、弱信号 Top 20(完整清单见 Excel)",
        flags[flags["信号级别"] == "弱"].head(20)[disp_cols].to_markdown(index=False),
        "",
        "## 四、主题聚合(反复出现的取值)",
        theme_val.to_markdown(index=False),
        "",
        "## 五、注意事项",
        "- 高V因素对(院系×性别、年龄×年级等)的信号请先按真实结构理解;",
        "- E<3 的小格子无法判定; 极薄类别见边际报告(缺失分析报告.md)。",
    ]
    (OUT / "二元组合报告.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"[ok] n={n_all}; pairs={len(scan_df)}; flags={len(flags)} (strong={n_strong_all}, suppressed={suppressed})")
    print(scan_df.to_string(index=False))


if __name__ == "__main__":
    main()
