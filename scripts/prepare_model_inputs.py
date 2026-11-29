"""Prepare comparable model inputs and isolate historical rows shared with evaluation batches."""

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from batch_baseline import DICTIONARY, EXCLUDED_HEADERS, TARGETS, read_batch, without_free_text
from project_paths import ARCHIVE, CITY_DIR, RAW_SURVEY


ACTIVITIES = ("shopping", "medical", "study", "exercise")
MISSING_TOKENS = {"", "(跳过)", "没有相关信息"}


def clean_inputs(frame, features, numeric):
    cleaned = pd.DataFrame(index=frame.index)
    notes = pd.DataFrame(index=frame.index)
    missing = {}
    for field in features:
        values = frame[field].map(lambda value: html.unescape(str(value)).strip())
        skipped = values.eq("(跳过)")
        missing[field] = {
            "skipped": int(skipped.sum()),
            "unspecified": int(values.isin({"", "没有相关信息"}).sum()),
        }
        # Keep questionnaire skips distinguishable from other missing values.
        if skipped.any():
            notes[field + "__skipped"] = skipped
        values = values.mask(values.isin(MISSING_TOKENS))
        if field in numeric:
            values = pd.to_numeric(values, errors="raise")
            invalid = values.notna() & (~np.isfinite(values) | values.lt(0))
            if field.endswith("_pct"):
                invalid |= values.gt(100)
            if invalid.any():
                raise ValueError(f"{field} 有 {int(invalid.sum())} 个越界值，请核对原表。")
        cleaned[field] = values

    for activity in ACTIVITIES:
        prefix = f"daily_{activity}_"
        related = [prefix + s for s in ("activity_time", "spend", "travel_time", "max_travel_time")
                   if prefix + s in cleaned]
        if prefix + "mode" in cleaned and related:
            notes[prefix + "na_positive"] = (
                cleaned[prefix + "mode"].eq("不适用") & cleaned[related].gt(0).any(axis=1)
            )
        if {prefix + "travel_time", prefix + "max_travel_time"} <= set(cleaned):
            notes[prefix + "above_tolerance"] = cleaned[prefix + "travel_time"].gt(
                cleaned[prefix + "max_travel_time"]
            )
    return cleaned, notes, {k: v for k, v in missing.items() if any(v.values())}


def keys(inputs):
    # Give missing values the same representation in every source. Preserve free text for matching.
    comparable = inputs.astype(object).where(inputs.notna(), None)
    return list(comparable.itertuples(index=False, name=None))


def flag_summary(notes):
    result = {}
    for suffix in ("__skipped", "_na_positive", "_above_tolerance"):
        flags = notes.filter(regex=suffix + "$")
        result[suffix] = {"cells_or_activities": int(flags.sum().sum()), "respondents": int(flags.any(axis=1).sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=CITY_DIR)
    args = parser.parse_args()
    batches = args.batches or sorted(ARCHIVE.glob("*/data/Batch*_Q_Out.xlsx"))
    if not batches or len({p.stem for p in batches}) != len(batches):
        parser.error("需要至少一个批次文件，且批次文件名不能重复。")
    dictionary = pd.read_csv(DICTIONARY).set_index("原始表头")
    batch_headers = [read_batch(p)[0] for p in batches]
    headers = set(batch_headers[0]).difference(EXCLUDED_HEADERS)
    if any(set(h).difference(EXCLUDED_HEADERS) != headers for h in batch_headers):
        raise ValueError("各批建模字段不同，请核对可用字段后再构建统一输入表。")
    mapping = dictionary.loc[dictionary.index.isin(headers), "字段名"]
    if set(mapping.index) != headers or not mapping.index.is_unique or not mapping.is_unique:
        raise ValueError("批次输入列与建模字段须一一对应。")
    features = mapping.tolist()
    if set(features).intersection(TARGETS.values()):
        raise ValueError("输入含目的地标签。")
    numeric = set(dictionary.loc[dictionary["数据类型"].eq("数值"), "字段名"])
    raw_path = RAW_SURVEY
    raw = pd.read_excel(raw_path, keep_default_na=False, dtype=object).rename(columns=dictionary["字段名"])
    ids = raw["respondent_id"]
    if ids.eq("").any() or not ids.is_unique:
        raise ValueError("历史问卷序号缺失或重复。")
    history, history_notes, missing = clean_inputs(raw, features, numeric)
    labels = pd.DataFrame(index=raw.index)
    for target in TARGETS.values():
        labels[target] = without_free_text(raw[target].map(lambda v: html.unescape(str(v)).strip()))
        if labels[target].isna().any() or labels[target].isin(MISSING_TOKENS).any():
            raise ValueError(f"{target} 存在缺失答案，请核对原表。")
    history_keys = keys(history)
    unique_history = set(history_keys)
    audit = {
        "feature_count": len(features), "features": features,
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [raw_path, DICTIONARY, *batches]},
        "history_rows": len(history), "history_repeated_feature_vectors": len(history) - len(unique_history),
        "history_missing": missing, "history_flags": flag_summary(history_notes),
        "target_counts": {k: labels[k].value_counts().to_dict() for k in labels},
        "batches": {},
    }
    seen = set()
    batch_tables = {}
    for path, hdr in zip(batches, batch_headers):
        data = pd.read_excel(path, usecols=hdr, keep_default_na=False, dtype=object)
        inputs, notes, missing = clean_inputs(data.rename(columns=mapping), features, numeric)
        batch_keys = keys(inputs)
        audit["batches"][path.name] = {
            "rows": len(data), "history_matches": sum(k in unique_history for k in batch_keys),
            "within_batch_repeats": len(batch_keys) - len(set(batch_keys)),
            "rows_matching_earlier_batches": sum(k in seen for k in batch_keys),
            "missing": missing, "flags": flag_summary(notes),
        }
        seen.update(batch_keys)
        batch_tables[path.stem] = (pd.concat([data["QID"], inputs], axis=1), notes)

    keep = pd.Series([k not in seen for k in history_keys], index=history.index)
    audit["history_rows_isolated"] = int((~keep).sum())
    audit["training_rows"] = int(keep.sum())
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    note_names = sorted(set(history_notes).union(*(set(notes) for _, notes in batch_tables.values())))

    def write_table(name, main_columns, notes):
        aligned = notes.reindex(columns=note_names, fill_value=False).astype(int)
        pd.concat([main_columns, aligned], axis=1).to_csv(output / name, index=False, encoding="utf-8-sig")

    write_table("train.csv", pd.concat([ids, history, labels], axis=1).loc[keep], history_notes.loc[keep])
    for name, (table, notes) in batch_tables.items():
        write_table(name + ".csv", table, notes)
    (output / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"历史 {len(history)} 行，隔离 {audit['history_rows_isolated']} 行，训练表 {int(keep.sum())} 行。")


if __name__ == "__main__":
    main()
