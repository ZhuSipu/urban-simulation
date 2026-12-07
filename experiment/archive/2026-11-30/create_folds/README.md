# 切割测试集 · 用法

真实测试集拿不到（384 条，只缺 `38/39/40/55/60` 五列）。这里用现有 2633 条训练集
造出多套"形态相同"的训练/测试切分，供模型评估。

## 一、七条命令

```powershell
cd "D:\研一 秋\城市模拟推演建模\切割测试集"

# 1) 估计真实测试集的背景结构（产出 test_structure_estimate.md/.xlsx/.json）
python estimate_test_structure.py

# 2) 生成 100 套切分（8 族 × 12 套 + 4 套规模扫描）
python make_splits.py

# 3) 自检：每套切分是否真的做到了它宣称的事（该造洞的造了、不该造洞的没造）
python check_splits.py

# 4) 压力族体检：thin/gap/mix/combo 每套训练集少了什么、测试集强调了什么
python analyze_stress.py

# 5) 跑一遍基线，确认管线和族间难度差（五因素多项 logit）
python example_eval.py

# 6) K 折划分：全部 2633 条切成 K 份，每份都像测试集（互斥且穷尽）
python make_folds.py                # 默认 K=7，每份 376 人 ≈ 真实的 384

# 7) K 折交叉验证：每份轮流当测试集，遍历取平均
python cv_eval.py
```

依赖只有 `numpy` + `pandas` + `openpyxl`（后两者已有）。第 1、2、6 步各约 10 秒，
第 5、7 步约 40 秒。

**脚本只读 `Data_Out\Raw_Out.xlsx`，不写回原始数据**，全部产物落在 `outputs/`。

## 二、目录

```
切割测试集/
├── common.py                  # 公共模块：读数据/编码/缺号刻画/缺口画像/诊断/切割生成器
├── estimate_test_structure.py # 任务一：估计测试集结构
├── make_splits.py             # 任务二：生成多种切分
├── check_splits.py            # 自检：验收每套切分的设计意图
├── analyze_stress.py          # 压力族体检：少了什么 / 强调了什么
├── make_folds.py              # K 折划分：每份都像测试集，且互斥穷尽
├── cv_eval.py                 # K 折交叉验证：遍历取平均
├── example_eval.py            # 示例：拿切分跑基线评估
├── README.md                  # 本文件
├── 设计说明.md                # 为什么这样切、口径与限制
└── outputs/
    ├── test_structure_estimate.md/.xlsx/.json
    ├── split_index.csv/.xlsx  # 所有切分的诊断量（一张表）
    ├── split_diagnostics.md   # 按族汇总 + 怎么读 + 建议口径
    ├── split_check.csv        # 自检结果（通过/不通过）
    ├── stress_summary.md      # 四族压力体检汇总
    ├── stress_reports/<split>.md   # 逐套：训练集少什么、测试集强调什么
    ├── baseline_by_split.md/.xlsx
    ├── folds/                 # ← K 折（可直接用于交叉验证）
    │   ├── fold00/{train_ids.csv, test_ids.csv, meta.json}
    │   ├── fold_index.csv/.xlsx   # 各折诊断
    │   ├── folds.md               # 各折诊断 + 怎么读
    │   └── cv_results.md/.xlsx    # 交叉验证结果
    └── splits/
        └── <家族>_<人数>_<序号>/
            ├── train_ids.csv  # 训练集序号（2249 条）
            ├── test_ids.csv   # 测试集序号（384 条）
            └── meta.json      # 参数 + 全套诊断量
```

切分只存**序号**，不存整表（否则 100 套要占 100+ MB）。要用整表就调 `load_split()`，
或加 `--write-csv` 生成 `train.csv` / `test.csv`。

## 三、在建模脚本里怎么复用

```python
import sys
sys.path.insert(0, r"D:\研一 秋\城市模拟推演建模\切割测试集")
import common as C

df = C.load_raw()                     # 2633 行，已按序号排序，含 性别/年龄/院系/年级/开销 五个短名列

for split_dir in C.list_splits():
    train, test = C.load_split(split_dir)      # 默认已剔除 38/39/40/55/60，与真实测试集一致
    y_tr = df.loc[train.index.map(...), ...]   # 训练标签自己去 df 里取
    ...
```

`load_split()` 的完整签名：

```python
load_split(split_dir, df=None, seq_col="序号", drop_targets=True)
#   df=None         → 自动读 Raw_Out.xlsx；传自己的 DataFrame 可复用同一套切分
#   drop_targets    → True 时去掉 38/39/40/55/60 五列（模拟真实测试集的可用列）
#   返回 (train_df, test_df)，index 已重置
```

只要标签、不要 DataFrame 时，直接读序号：

```python
import pandas as pd
ids = pd.read_csv("outputs/splits/pattern_384_00/test_ids.csv")["序号"]
te = df[df["序号"].isin(ids)]
```

## 四、怎么挑切分

看 `outputs/split_index.csv`（或 `split_diagnostics.md`）：

| 列 | 含义 | 用法 |
|---|---|---|
| `family` | 切分族 | 见下表 |
| `d_est` | 测试集背景构成与估计值的距离 | 只看同族内的相对大小 |
| `match_z` | 与"真实形态模拟 150 套"的偏离（标准差） | **越小越像真实测试**，选主评估集 |
| `n_absent_cat` | 测试集里一个人都没有的类别数 | 真实估计 5~15 |
| `unsup_5` | 五因素组合在训练集没出现过的人占比 | 真实估计约 0.40 |
| `n_new_thin_cat` | 训练集里被削成薄类别的个数 | `thin` 族应 ≥1 |
| `new_pair_holes` | 训练集**新多出**的二元洞（O=0 且期望≥5） | `gap` 族应 ≥3；其他族应≈0 |
| `recommended` | 每族里最像真实测试的一套 | 快速评估时直接用它 |

族一览：

| 族 | 怎么造 | 用途 |
|---|---|---|
| `random` | i.i.d. 抽 384 | 对照：说明"随机抽会把难度低估多少" |
| `pattern` | 复刻真实缺号的成簇形态 | **主口径**（最像真实测试） |
| `block` | 连续大段留出 | 主口径的最坏情形 |
| `strat` | 每类至少 1 人 | 只检查"每个类别都能被评到"，不能当总体性能 |
| `thin` | 把 4 个**健康类别**（院系≥45 人等）削到只剩 2 人 | 压力：新薄类别（类别还在，但等于没见过） |
| `gap` | 把 10 个**健康二元格**（8~20 人）整格搬走 | 压力：新组合缺口（训练集凭空多出深洞） |
| `mix` | thin + gap + 成簇搬运三合一，剂量调轻（1 个类别 / 4 个格子） | **最接近真实测试集**：三种结构同时存在，又不至于滑到 combo 那种极端 |
| `combo` | 优先抽五阶只出现 1~2 次的组合 | 压力：无支持上限 |

`thin`、`gap`、`mix` 的区别：
- `thin` 只动**类别**（整类人搬走，留 2 个）
- `gap` 只动**组合**（类别不动，一个二元格的十几个人整格搬走）
- `mix` 两者都动，再用真实的成簇掩膜补齐剩下的名额 —— 真实测试集被抽走的是成批的人，
  他们本来就同时造成了"类别变薄"和"组合消失"两件事，所以 `mix` 最像它

`analyze_stress.py` 会把这三族（加 combo）逐套的"少了什么、强调了什么"写出来。

## 五、常用参数

```powershell
python make_splits.py --per-family 12                    # 每族 12 套
python make_splits.py --families pattern block random    # 只生成这几族
python make_splits.py --size 300                         # 改测试集规模（真实=384）
python make_splits.py --size-sweep 300 350 450 500       # 只做 random 的规模扫描
python make_splits.py --seed 12345                       # 换一套随机种子
python make_splits.py --write-csv                        # 额外落 train.csv / test.csv
```

`--size-sweep` 传空即关闭：`python make_splits.py --size-sweep`。

## 六、K 折：把全部数据切成 K 份，每份都像测试集

上面那套 `splits/` 是"从同一批人里反复抽 384 人"，**同一行会出现在多套的测试集里**，
所以各套结果不独立，不能当交叉验证用。`folds/` 解决这个问题：

```powershell
python make_folds.py            # K=7，每折 376 人（真实 384）
python cv_eval.py               # 7 折遍历，给均值 ± 标准差
```

它的性质：

| 性质 | 说明 |
|---|---|
| 互斥 | 每行只属于一折 |
| 穷尽 | K 折并集 = 全部 2633 条 |
| 每折都像测试集 | 每折"囤"1 个刚过线的类别（别处只留 4 人）+ 2 个健康二元格，其余成簇填充 |

关键点：**薄类和缺口只对这一折自己成立**。折 k 认领的类别，其 46 人都在折 k 里，
所以①折 k 当测试集时，训练集里该类别只剩别处的 4 人（薄类）；②其他折当测试集时，
训练集里含折 k，该类别反而是完整的。于是每折恰好带 1 个薄类 + 1~2 个洞，
剂量均匀，不会随折号漂移。

```python
# 用自己的模型跑：只改一处
from example_eval import fit_predict      # 或换成你的 fit_predict
```
`cv_eval.py` 里把 `fit_predict` 换掉即可，循环和汇总不用动。签名保持
`fit_predict(tr_df, te_df, target_col, **kw) -> (pred, truth)`。

常用参数：

```powershell
python make_folds.py --k 10                  # 10 折（每折 263 人）
python make_folds.py --n-cat 2 --n-cell 3    # 加大每折剂量（每折 2 个薄类 + 3 个洞）
python make_folds.py --keep 8                # 薄类留 8 人（没那么狠）
python cv_eval.py --targets 38 40 --l2 2.0
```

## 七、加一个新族（三步）

1. 在 `common.py` 写一个 `rows_xxx(...) -> np.ndarray`，返回测试集的行号（0-based，长度=size）。
   签名照抄 `rows_strat` 那批，`rng` 由外部传入以便复现。
2. 在 `make_splits.py` 的 `FAMILIES` 字典里登记名字和一句说明。
3. 在 `build_rows()` 里加一行 `if family == "xxx": return C.rows_xxx(...)`。

诊断、落盘、汇总表都是自动的，不用改。

## 八、注意事项

1. **每套切分都要重训模型**，不能一套训练多套测试 —— 各套训练集不是同一批人。
2. `--size` 不同的切分不要混在一起算均值。
3. 真实测试集保留 `41–53`、`54–65` 等列（只有 5 列被抹掉），所以切分也保留了它们。
   如果你要用 `47/48`（出行方式、单程时长）这类"目的地决定的下游列"，请注意
   它们在真实数据里是可用的，但含义是"针对 A/B/C 的回答"。
4. 这些切分都是**同一份 2633 人内部**的重排，天然不可能造出"训练集里完全没有的人"。
   所以 `unsup_5` 只能到 0.4~0.5（随机切分已经是这个量级），`combo` 族可以推到 0.8，
   但那是人为加压，不代表真实。
