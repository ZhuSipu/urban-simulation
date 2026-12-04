# venue_representation：地点表征与选择模型

城市尺度商圈选择（q38/q39/q40）的**地点侧**工作线。
与 `../only_personal_info/`（个体特征线）互补，结论一致。

## 读什么

| 文件 | 内容 |
|---|---|
| **`EXPERIMENTS.md`** | **实验记录总文档：全部实验、准确率、结论、缺陷清单** |
| `out/*.md` | 11 份专题实验报告 |
| `scripts/` | 22 个建模脚本（可复现） |
| `data/` | 地点属性表、人的特征表、折内问卷聚合 |
| `poi_raw/` | 高德 POI 原始采集 + 交通可达 + 面积门票 |

## 核心结论

1. **个体特征对去向无预测力** —— 任何模型都打不过「永远猜最多那类」。
   与 `only_personal_info` 的 138 组实验独立复现。
2. **地点表征不能救 accuracy** —— 逐类匹配（人某活动时长 ÷ 地点同类容量）
   在 q39/q40 上稳健显著（p≈6e-4 / 1e-6，FDR 通过），但折外准确率反而略低于纯热度。
3. **现有「容量」列有三重失真** —— `total` 在 600 封顶、`count` 因子圆重叠膨胀最多 3.97 倍、
   11.9% 格子被截断；`social` 活动用的是「政府机构及社会团体」。
4. **我们此前追错了指标** —— accuracy 最优是多数类，但 F1 最优是 logit
   （q39 的 F1：0.0426 → 0.1243）。这是排行榜差距的主因。

## 最重要的一条方法论教训

条件 logit 里，个人属性的主效应**永远不可识别**：
`U_ik = ASC_k + γ·x_i` 中的 `γ·x_i` 对同一人的所有候选是常数，在 softmax 里抵消。
必须写成交互项 `γ·(x_i · v_k)`。我在 `34` 和 `48` 两轮实验里踩了同一个坑。

## 复现

```powershell
$py = "C:\Users\Boyan\AppData\Local\Python\pythoncore-3.14-64\python.exe"
& $py -X utf8 scripts\42_match_variants.py
& $py -X utf8 scripts\45_capacity_audit.py
& $py -X utf8 scripts\46_final_model.py
```

必须先 `import common_models` 再 `import sklearn`（前者注册 `_env/pylibs` 路径）。
`n_jobs=1` 恒定（本机多进程被沙箱阻断）。
