# AUM Hackathon 城市赛道 · 学生休闲目的地预测

团队的目标是在「城市尺度选商圈」赛道正式评分时，提高 Q38–Q40 的逐题正确率。每名学生对应三个答案，分别是近距离（5 km 以内）、中距离（5–10 km）和远距离（10 km 以上）最常去的休闲地点。

**Batch 01–05 均为测试批次，五个测试批次结束后才正式评分。** 每批 30 人，共 90 道子题。目前处于资料整理与批次接收阶段。已收到 Batch 01、02，Batch 03–05 待接收。[测试批次清单](data/city/测试批次清单.csv)

## 找到一份测试答卷

| 测试批次 | 老师发放的原件 | 团队整理表 |
| --- | --- | --- |
| Batch 01 | [Excel 原件](archive/2026-11-30/data/Batch1_Q_Out.xlsx) | [按 QID 查 30 名学生](data/city/Batch1_Q_Out.csv) |
| Batch 02 | [Excel 原件](archive/2026-11-30/data/Batch2_Q_Out.xlsx) | [按 QID 查 30 名学生](data/city/Batch2_Q_Out.csv) |

用 **批次编号 + QID** 定位一名学生。例如，要查 Batch 02 的 QID 7，就在这一批的原件和整理表中各找 QID 为 7 的行。每批重新编号。合并多批时，先按清单里的整理表路径补上批次编号。历史问卷另用原始序号 `respondent_id`。

查字段时，从整理表的英文列名查字典中的「字段名」，再按「原始表头」回到 Excel。例如，`department` 对应「3、你的院系是?」。字段版本 v1 以 Batch 01 的 54 个有效表头为准。其中 QID 用于定位，另有答卷用时和班级，其余 51 项是共同输入。两批整理表各有 63 列，包括 QID、51 项输入和 11 个质量标记。字典列出题意、类型和单位，核查文件的 `features` 列出输入字段。[字段字典](data/survey/字段字典.csv) · [质量标记说明](docs/数据使用.md#城市赛道) · [输入核查](data/city/audit.json)

## 三份历史样本怎样对应

| 样本 | 哪些答卷在里面 | 到哪里查 |
| --- | --- | --- |
| 原始问卷 **2,633 份** | 每人一行，覆盖全部历史答卷。整理表的 `source_excel_row` 指向原件行号。 | [原始问卷](archive/2026-11-30/data/Raw_Out.xlsx) · [问卷整理表](data/survey/问卷整理.csv) |
| 城市赛道 **2,607 份** | 从 2,633 份中隔离与已收两批的 51 项输入完全一致的 26 份，Batch 01 对应 14 份，Batch 02 对应 12 份。每人保留 Q38、Q39、Q40 三个地点答案。 | [城市训练表](data/city/train.csv) · [输入核查](data/city/audit.json) |
| 成员质量筛选 **2,505 份** | 成员从同一份原表按答卷质量独立剔除 128 份。按原始序号连接，与城市赛道的 2,607 份共有 **2,481 份**。 | [清洗日志](archive/2026-11-30/clean_data/Clean_Out_v2.xlsx) · [Clean_Final 工作簿](archive/2026-11-30/clean_data/Clean_Final.xlsx) · [逐人保留标记与折号](data/validation/样本与七折.csv) |

## 目录与资料分工

| 目录 | 放什么、怎样查 |
| --- | --- |
| [archive/](archive/) | 按收件日期保存原件，保留文件名和相对位置。按归档路径查字节数与 SHA-256。[归档清单](archive/清单.csv) |
| [data/](data/) | 团队维护的工作表。`city/` 放城市赛道数据，`survey/` 放问卷与字典，`places/` 放地点和设施，`validation/` 放成员筛选与分折资料，`research/` 放研究记录，`neighborhood/` 放街区赛道资料。每张核心表的行粒度、键、来源与整理方法见[核心表索引](data/核心表索引.csv)。 |
| [scripts/](scripts/) | 原件核对、问卷整理、批次接收及成员表导入脚本。按需重建的本地明细放在 `local/`。[重建说明](docs/团队协作.md) |
| [docs/](docs/) | 字段与样本用法、成员资料导读、团队协作说明。研究问题和导图关系直接查对应记录。[数据使用说明](docs/数据使用.md) · [成员笔记导读](docs/研究资料.md) · [研究假设](data/research/研究假设.csv) · [导图节点与连线](data/research/XMind节点与连线.csv) |
| [results/](results/) | 保存历史实验结果和样本摘要。按登记表查每项结果的任务、样本、输入、验证方式和来源。[实验登记](results/实验登记.csv) |

## 接收下一批文件

以下命令在仓库根目录执行。首次使用先运行 `python3 -m pip install -r requirements.txt`。[依赖清单](requirements.txt)

1. **归档原件。** 将教师发来的工作簿按原名放入 `archive/YYYY-MM-DD/data/`，日期用实际收件日。同名修订件放到新日期目录或版本子目录。运行 `python3 scripts/archive_catalog.py --add`，核对文件已登记。[归档清单](archive/清单.csv)
2. **登记收件。** 在对应批次的现有行填入相对仓库根目录的「原件」路径，把「接收状态」改为「待核查」。收到修订件时更新这一行的原件路径，清空该行旧的整理结果。其余批次保留各自状态。[测试批次清单](data/city/测试批次清单.csv)
3. **核对字段和记录。** 运行 `python3 scripts/prepare_model_inputs.py --output local/city_review`。程序按清单读取所有已到原件，检查归档校验值、有效表头与 v1 的对应关系、QID 是否恰好覆盖 1–30，并按相同的 51 项输入核对批内、批间及历史问卷重叠。核对失败时保留「待核查」，根据报错查原件。表头确有变化时，先确认新版本的字段映射。[字段字典](data/survey/字段字典.csv)
4. **更新工作表和清单。** 查看 `local/city_review/测试批次清单.csv` 的人数、字段版本、QID 和重叠数，并核对同目录 `audit.json` 的缺失、标记和历史隔离人数。确认后运行 `python3 scripts/prepare_model_inputs.py`，程序在 `data/city/` 写入整理表、训练表、核查文件和更新后的清单，将核查通过的批次标为「已接收」。按新清单更新本页的收件状态与样本人数。[批次整理脚本](scripts/prepare_model_inputs.py)
