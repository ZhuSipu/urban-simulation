# venue_representation：地点表征与选择模型

城市尺度商圈选择（q38/q39/q40）的**地点侧**工作线。
个体特征与地点表征是两条互补的实验线。[个体特征报告](../archive/2026-11-30/experiment/only_personal_info/REPORT.md) · [项目实验时间线](../../实验批次记录.md)

本目录保留各轮地点表征实验的历史样本和结果。当前城市赛道的新训练使用 2,536 人的最终训练表。[最终训练表](../data/city/train_final.csv) · [训练集核查](../results/城市赛道训练集核查.json)

## 读什么

| 文件 | 内容 |
|---|---|
| **`EXPERIMENTS.md`** | 30 轮实验、准确率与待验证方向 |
| `out/*.md` | 专题报告与本轮总结 |
| `scripts/` | 实验脚本 |
| `data/` | 地点属性表、人的特征表、折内问卷聚合 |
| `poi_raw/` | 高德 POI 原始采集 + 交通可达 + 面积门票 |

## 第 1–15 轮的主要观察

1. **个体特征对去向无预测力** —— 任何模型都打不过「永远猜最多那类」。
   与 `only_personal_info` 的 138 组实验独立复现。
2. **补充个体特征无效** —— 51 字段全集加进去反而降（q39 −0.0020，q40 −0.0084）。
3. **地点表征不能救 accuracy** —— 逐类匹配在 q40 上显著（p=3.2e-6），但折外零增益。
4. **结构化 + 黑盒的 4 种结合方式都不如纯黑盒** —— 特征拼接、概率加权、残差集成全试过。
5. **数据清洗不改善** —— 7.3% 污染样本存在，但剔除后准确率下降；污染组在 q39/q40 反而更集中。
6. **院系是五因素里最重要的**（去掉后 q40 −0.0287），但用「距离」表达反而比独热差。

## 最重要的一条方法论教训

条件 logit 里，个人属性的主效应**永远不可识别**：
`U_ik = ASC_k + γ·x_i` 中的 `γ·x_i` 对同一人的所有候选是常数，在 softmax 里抵消。
必须写成交互项 `γ·(x_i · v_k)`。在 `34` 和 `48` 两轮实验里踩了同一个坑。

## 原实验运行环境

下列命令来自成员的 Windows 环境。脚本沿用当时的绝对路径，完整复跑还需与原实验对应的输入和依赖。[路径配置](scripts/00_env.py)

```powershell
$py = "C:\Users\Boyan\AppData\Local\Python\pythoncore-3.14-64\python.exe"
& $py -X utf8 scripts\52_diag_all.py       # 数据与表征诊断
& $py -X utf8 scripts\54_structured.py     # 结构化条件 logit
& $py -X utf8 scripts\55_dept_distance.py  # 院系距离 7 种 × 4 个 τ
& $py -X utf8 scripts\57_hybrid.py         # 结构 + 黑盒 4 种结合
& $py -X utf8 scripts\58_data_poison.py    # 数据清洗 / 投毒排查
```

必须先 `import common_models` 再 `import sklearn`（前者注册 `_env/pylibs` 路径）。
`n_jobs=1` 恒定（本机多进程被沙箱阻断）。
