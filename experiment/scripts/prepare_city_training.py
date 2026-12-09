"""Build the training table for the three city-track destinations."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from batch_baseline import DICTIONARY, SEED, TARGETS, without_free_text
from prepare_model_inputs import BATCH_TABLES, REGISTER, keys, read_register
from project_paths import CITY_DIR, CITY_TRAINING, ROOT, SURVEY_DIR
from reclean_survey import FOLDS, daily_cell_decisions

SOURCE = SURVEY_DIR / "清洗后问卷.xlsx"
FINAL = CITY_TRAINING
AUDIT = ROOT / "results" / "城市赛道训练集核查.json"
TRAINING_POLICY = "整行清洗后保留待复核"
FEATURE_POLICY = "按题间证据留空"


def sheet_ids(book, title):
    rows = book[title].values
    column = next(rows).index("序号")
    ids = pd.Index([int(row[column]) for row in rows])
    if not ids.is_unique:
        raise ValueError(f"{title}的问卷序号重复。")
    return ids


def load_population(stage):
    subprocess.run([
        sys.executable, str(Path(__file__).with_name("prepare_model_inputs.py")), "--output", str(stage),
    ], check=True)
    batch_audit = json.loads((stage / "audit.json").read_text(encoding="utf-8"))
    features = batch_audit["features"]
    history = pd.read_csv(stage / "train.csv", keep_default_na=False, na_values=[""]).set_index("respondent_id")
    source = load_workbook(SOURCE, read_only=True, data_only=True)
    try:
        quality = sheet_ids(source, "清洗后问卷")
        rejected = sheet_ids(source, "整行排除清单")
        pending = sheet_ids(source, "保留待复核")
    finally:
        source.close()
    all_ids = quality.union(rejected)
    if len(all_ids) != batch_audit["history_rows"] or len(quality.intersection(rejected)) or not pending.isin(quality).all():
        raise ValueError("问卷清洗工作簿的保留及排除记录不完整。")
    if len(features) != 51 or not history.index.is_unique or not history.index.isin(all_ids).all():
        raise ValueError("城市赛道输入字段或问卷序号有误。")
    if set(features).intersection(TARGETS.values()) or history[list(TARGETS.values())].isna().any().any():
        raise ValueError("预测字段和三档比赛标签须分列，标签须完整。")
    dictionary = pd.read_csv(DICTIONARY)
    numeric = set(dictionary.loc[dictionary["数据类型"].eq("数值"), "字段名"])
    membership = pd.DataFrame(index=history.index)
    membership[TRAINING_POLICY] = history.index.isin(quality)
    membership["整行清洗后只留明确样本"] = membership[TRAINING_POLICY] & ~history.index.isin(pending)
    membership["仅隔离测试重叠"] = True
    folds = pd.read_csv(FOLDS).set_index("respondent_id").reindex(history.index)
    if folds["测试折"].isna().any() or folds["测试折"].nunique() != 7:
        raise ValueError("结构化七折须覆盖全部验证对象。")
    membership["旧版问卷清洗"] = folds["Clean_Final保留"].eq(1)
    batch_proximity = {}
    batch_inputs = {}
    registry = read_register()
    historical_keys = np.array(keys(history[features]), dtype=object)
    for batch, stem in BATCH_TABLES.items():
        if stem + ".xlsx" not in batch_audit["batches"]:
            continue
        test = pd.read_csv(stage / (stem + ".csv"), keep_default_na=False, na_values=[""])
        batch_inputs[batch] = test[features]
        distances = [int((historical_keys != np.array(key, dtype=object)).sum(axis=1).min()) for key in keys(test[features])]
        if min(distances) == 0:
            raise ValueError(f"{batch} 与历史训练表仍有完全相同的输入。")
        batch_proximity[batch] = {"评测资料": registry[batch]["评测资料"],
                                 "历史输入完全匹配隔离数": batch_audit["batches"][stem + ".xlsx"]["history_matches"],
                                 "隔离后最近输入相差字段数": min(distances)}
    audits = {
        "全量历史问卷": batch_audit["history_rows"],
        "历史清洗工作簿保留": len(quality),
        "历史清洗工作簿剔除": len(rejected),
        "隔离测试重叠": batch_audit["history_rows_isolated"],
        "各批重叠核查": batch_proximity,
        "清洗保留样本与测试批次重叠": len(quality.difference(history.index)),
        "训练池中待复核": int(history.index.isin(pending).sum()),
        "各口径份数": membership.sum().astype(int).to_dict(),
        "输入SHA256": {
            **batch_audit["input_sha256"],
            **{p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE, FOLDS, CITY_DIR / REGISTER)},
        },
    }
    return history, features, numeric, membership, folds["测试折"], batch_inputs, audits


def directional_inputs(inputs):
    """Use the same numeric and mode rules for training and Batch inputs."""
    revised = inputs.copy()
    for rid, field, _, _ in daily_cell_decisions(inputs):
        revised.at[rid, field] = np.nan
    return revised


def evaluation_inputs(inputs, categorical):
    prepared = inputs.copy()
    for field in categorical:
        values = prepared[field] if field == "residence" else without_free_text(prepared[field])
        prepared[field] = values.fillna("缺失").astype(str)
    return prepared


def compare(history, features, numeric, membership, seven):
    plain = history[features]
    categorical = [f for f in features if f not in numeric]
    numeric_features = [f for f in features if f in numeric]
    inputs = {
        "保留规范后的原值": evaluation_inputs(plain, categorical),
        "按题间证据留空": evaluation_inputs(directional_inputs(plain), categorical),
    }
    strategies = [
        (policy, field_policy)
        for policy in membership
        for field_policy in inputs
        if field_policy == "保留规范后的原值" or policy.startswith("整行清洗后")
    ]
    y = history[list(TARGETS.values())].to_numpy(dtype=object)
    departments = history["department"]
    groups = {
        "随机五折": list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(history)),
        "院系五折": list(GroupKFold(n_splits=5).split(history, groups=departments)),
        "结构化七折": [(np.flatnonzero(seven.ne(f)), np.flatnonzero(seven.eq(f))) for f in sorted(seven.unique())],
    }
    audited = {}
    with threadpool_limits(limits=1):
        for split, folds in groups.items():
            audited[split] = []
            for policy, field_policy in strategies:
                train_eligible = membership[policy].to_numpy(dtype=bool)
                observed = np.empty(y.shape, dtype=object)
                votes = np.empty(y.shape, dtype=object)
                for train, test in folds:
                    eligible = train[train_eligible[train]]
                    source = inputs[field_policy]
                    preprocessor = ColumnTransformer([
                        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), categorical),
                        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_features),
                    ])
                    x_train = preprocessor.fit_transform(source.iloc[eligible])
                    x_test = preprocessor.transform(source.iloc[test])
                    for j in range(y.shape[1]):
                        labels = y[eligible, j]
                        model = LogisticRegression(C=0.3, max_iter=1200, solver="lbfgs")
                        observed[test, j] = model.fit(x_train, labels).predict(x_test)
                        votes[test, j] = pd.Series(labels).value_counts().idxmax()
                correct = observed == y
                clean = membership[TRAINING_POLICY].to_numpy(dtype=bool)
                audited[split].append({
                    "样本口径": policy, "字段口径": field_policy, "入选训练候选数": int(train_eligible.sum()),
                    "同组验证人数": len(y), "全部子题数": int(y.size), "全部答对数": int(correct.sum()),
                    "全部正确率": float(correct.mean()), "清洗人群正确率": float(correct[clean].mean()),
                    "三档正确率": {k: float(correct[:, j].mean()) for j, k in enumerate(TARGETS)},
                    "折内多数类正确率": float((votes == y).mean()),
                })
            print(split, "完成", flush=True)
    return audited


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--compare-only", type=Path, help="在固定分折比较候选口径，写入中间核查")
    phase.add_argument("--comparison", type=Path, help="发布训练表时附同来源的候选口径对照")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        history, features, numeric, membership, seven, batches, audit = load_population(Path(directory))
    if args.compare_only:
        audit["分折对照"] = compare(history, features, numeric, membership, seven)
        write_json(args.compare_only, audit)
        return
    if args.comparison:
        previous = json.loads(args.comparison.read_text(encoding="utf-8"))
        if previous["输入SHA256"] != audit["输入SHA256"]:
            raise ValueError("对照结果的数据来源已变化，请重新比较口径。")
        audit["分折对照"] = previous["分折对照"]
    selected = history.loc[membership[TRAINING_POLICY]]
    final_inputs = selected[features]
    if FEATURE_POLICY == "按题间证据留空":
        final_inputs = directional_inputs(final_inputs)
        batches = {name: directional_inputs(frame) for name, frame in batches.items()}
    categorical = [f for f in features if f not in numeric]
    model_rows = set(keys(evaluation_inputs(final_inputs, categorical)))
    if any(model_rows.intersection(keys(evaluation_inputs(frame, categorical))) for frame in batches.values()):
        raise ValueError("最终训练表和测试批次在模型输入口径下仍有重复，请回查原件。")
    final = pd.concat((final_inputs, selected[list(TARGETS.values())]), axis=1)
    cell_changes = final_inputs.isna() & selected[features].notna()
    audit.update({
        "最终训练份数": len(final), "样本口径": TRAINING_POLICY, "字段口径": FEATURE_POLICY,
        "主键": "respondent_id", "输入字段": features, "标签字段": TARGETS,
        "院系覆盖": int(final["department"].nunique()),
        "标签分布": {name: final[field].value_counts().to_dict() for name, field in TARGETS.items()},
        "输入缺失格数": int(final[features].isna().sum().sum()),
        "经题间证据审定留空格数": int(cell_changes.sum().sum()),
        "经题间证据审定留空人数": int(cell_changes.any(axis=1).sum()),
        "模型输入向量与已收测试批次重叠": 0,
        "用途": "以 Batch 可见字段预测 Q38、Q39、Q40。训练时按输入字段名单选列，问卷序号用于关联。",
        "字段处理": "问卷分支缺失及有题间证据的冲突输入留空。数字零照实保留，预测阶段同样调用 directional_inputs。",
        "定稿依据": "采用现行整卷质检名单。固定验证对照中，保留待复核答卷与进一步整行剔除的排序会随分组改变。保留可用回答，并处理证据明确的单格冲突。",
    })
    with TemporaryDirectory(dir=FINAL.parent) as directory:
        stage = Path(directory) / FINAL.name
        final.to_csv(stage, encoding="utf-8-sig", lineterminator="\n")
        audit["训练表SHA256"] = hashlib.sha256(stage.read_bytes()).hexdigest()
        stage.replace(FINAL)
    write_json(AUDIT, audit)
    print(f"最终训练表 {len(final):,} 人、{len(features)} 项输入、{len(TARGETS)} 项标签。")
    print(FINAL)


if __name__ == "__main__":
    main()
