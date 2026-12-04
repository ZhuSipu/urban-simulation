# 应用城市模型课程项目

项目目标是提高模型在最终评测中的逐题正确率。我们选择 AUM Hackathon 的「城市尺度选商圈」赛道，根据学生已填写的问卷预测其在近、中、远三个距离档各自最常去的休闲地点。老师分批发放测试数据（Batch），每批 30 人。团队用各批反馈检验模型，再用后续批次验证改动。 [赛事总览](https://ergoresearch.cn/aum2026/#home)

## 从这里开始

| 要找什么 | 入口 |
| --- | --- |
| 课程目标、作业题意、Batch 提交和评分规则 | [作业分析](作业分析.md) |
| 当前进度、近期实验、批次测试和最终选模 | [项目推进计划](plan.md) |
| 教师发放的批次原表 | [Batch 01](data/Batch1_Q_Out.xlsx) · [Batch 02](data/Batch2_Q_Out.xlsx) |
| 课程数据说明与历史原始问卷 | [数据说明](课程资料/课程数据说明.md) · [原始问卷](data/Raw_Out.xlsx) |
| 建模用的整理表和字段映射 | [问卷整理表](data/问卷整理.csv) · [字段字典](data/字段字典.csv) · [清洗脚本](scripts/prepare_data.py) |
| 类别频次和三档地点分布 | [类别取值字典](data/类别取值字典.csv) · [休闲目的地分布](data/休闲目的地分布.csv) |
| 本轮训练表与批次测试表 | [训练表](outputs/model_inputs/train.csv) · [Batch 01](outputs/model_inputs/Batch1_Q_Out.csv) · [Batch 02](outputs/model_inputs/Batch2_Q_Out.csv) · [生成脚本](scripts/prepare_model_inputs.py) |
| 全部 2,633 份问卷的初始基准 | [结果](outputs/batch_baseline_20261128.json) · [复现脚本](scripts/batch_baseline.py) |
| **实验记录 A：个体特征线（138 组配置）** | [报告](experiment/only_personal_info/REPORT.md) · [易读版](experiment/only_personal_info/REPORT_EASY.md) |
| **实验记录 B：地点表征与选择模型线** | [实验记录](experiment/venue_representation/EXPERIMENTS.md) · [目录](experiment/venue_representation/README.md) |

## 当前进度

已按历史问卷和两份 Batch 共同的 51 个输入字段清洗数据，保留跳题和日常活动回答不一致的标记。两批共有 26 条输入与历史问卷完全相同，已隔离对应历史记录。用剩余 2,607 份历史问卷按院系做五折验证，多数类基准答对 2,990/7,821 题，正确率为 **38.23%**。下一轮比较跳题和“不适用”的处理方式，检查它们能否提高新学生的逐题正确率。[项目推进计划](plan.md) · [核查汇总](outputs/model_inputs/audit.json) · [本轮基准](outputs/model_inputs/baseline.json)

## 项目目录

~~~
data/       历史问卷、各批次原表、整理后的数据和字典
课程资料/   课程课件、数据说明、配图和研究备忘录
scripts/    问卷清洗和基准复现脚本
outputs/    基准实验和后续建模结果
experiment/ 两条建模支线的实验记录
  only_personal_info/    个体特征能解释多少（138 组配置）
  venue_representation/  地点表征与人×地匹配（11 个专题）
~~~
