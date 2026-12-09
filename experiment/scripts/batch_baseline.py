"""Reproduce the course baseline using only fields available in a Batch."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


from project_paths import CITY_TRAINING, FIRST_IMPORT, SURVEY_DIR

DEFAULT_BATCH = FIRST_IMPORT / "data" / "Batch1_Q_Out.xlsx"
HISTORY = CITY_TRAINING
DICTIONARY = SURVEY_DIR / "字段字典.csv"
TARGETS = {
    "near": "leisure_a_destination",
    "middle": "leisure_b_destination",
    "far": "leisure_c_destination",
}
EXCLUDED_HEADERS = ("QID", "所用时间", "4、你的班级是？")
SEED = 20261106


def read_batch(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows(values_only=True)
        headers = list(next(rows, ()))
        while headers and headers[-1] is None:
            headers.pop()
        if "QID" not in headers or None in headers or len(set(headers)) != len(headers):
            raise ValueError("Batch 首行须包含 QID，且表头须唯一、非空。")
        qid_column = headers.index("QID")
        ids = []
        for row in rows:
            if any(value is not None for value in row[len(headers):]):
                raise ValueError("Batch 存在有数据但缺少表头的列。")
            if any(value is not None for value in row):
                ids.append(row[qid_column])
        if len(ids) != 30 or set(ids) != set(range(1, 31)):
            raise ValueError("Batch 须包含 30 条记录，QID 须覆盖 1 至 30。")
        return headers, len(ids)
    finally:
        book.close()


def without_free_text(series):
    return series.astype("string").str.replace(r"〖.*?〗", "", regex=True).str.strip()


def evaluate(history, features):
    inputs = history[features].copy()
    categorical = inputs.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric = [field for field in features if field not in categorical]
    for field in categorical:
        values = inputs[field]
        if field != "residence":
            values = without_free_text(values)
        inputs[field] = values.fillna("缺失").astype(str)

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), categorical),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ])
    models = {
        "logit": make_pipeline(
            preprocessor, LogisticRegression(C=0.3, max_iter=1200, solver="lbfgs")
        ),
        "extra_trees": make_pipeline(
            preprocessor,
            ExtraTreesClassifier(
                n_estimators=160, min_samples_leaf=3, max_features=0.7,
                n_jobs=4, random_state=SEED,
            ),
        ),
    }
    splits = list(GroupKFold(n_splits=5).split(inputs, groups=history["department"]))
    scores = {}
    for distance, target in TARGETS.items():
        truth = without_free_text(history[target]).astype(str)
        predictions = {
            model: np.empty(len(history), dtype=object) for model in ("majority", *models)
        }
        for train, test in splits:
            train_labels = truth.iloc[train]
            predictions["majority"][test] = train_labels.value_counts().idxmax()
            for name, model in models.items():
                fitted = clone(model).fit(inputs.iloc[train], train_labels)
                predictions[name][test] = fitted.predict(inputs.iloc[test])

        scores[distance] = {
            name: {
                "accuracy": accuracy_score(truth, predicted),
                "macro_f1": f1_score(truth, predicted, average="macro", zero_division=0),
            }
            for name, predicted in predictions.items()
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description="按正式 Batch 字段复现历史问卷基准。")
    parser.add_argument("batch", type=Path, nargs="?", default=DEFAULT_BATCH)
    parser.add_argument("--history", type=Path, default=HISTORY, help="训练表，默认使用最终训练表 train_final.csv")
    args = parser.parse_args()

    headers, batch_count = read_batch(args.batch)
    history = pd.read_csv(args.history)
    dictionary = pd.read_csv(DICTIONARY)
    input_headers = set(headers).difference(EXCLUDED_HEADERS)
    matches = dictionary.loc[dictionary["原始表头"].isin(input_headers)]
    if len(matches) != len(input_headers) or set(matches["原始表头"]) != input_headers:
        unmapped = "、".join(sorted(input_headers.difference(matches["原始表头"])))
        raise ValueError(f"Batch 建模字段须与字典一一对应。未匹配表头：{unmapped or '无'}")
    features = matches["字段名"].tolist()
    if set(features).intersection(TARGETS.values()):
        raise ValueError("Batch 建模输入包含要预测的目的地字段。")

    scores = evaluate(history, features)
    result = {
        "method": "GroupKFold(5) by department; pooled out-of-fold scores",
        "seed": SEED,
        "history_size": len(history),
        "department_count": history["department"].nunique(),
        "batch": {"file": args.batch.name, "rows": batch_count, "columns": len(headers)},
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.batch, args.history, DICTIONARY)
        },
        "versions": {
            package: version(package)
            for package in ("numpy", "pandas", "scikit-learn", "scipy", "openpyxl")
        },
        "feature_count": len(features),
        "features": features,
        "excluded_headers_present": [header for header in EXCLUDED_HEADERS if header in headers],
        "scores_by_distance": scores,
        "overall_accuracy": {
            name: float(np.mean([scores[distance][name]["accuracy"] for distance in TARGETS]))
            for name in scores["near"]
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
