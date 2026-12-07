"""按清单整理城市测试批次，核对共同字段并隔离与历史问卷重叠的输入。"""

import argparse
import csv
import hashlib
import html
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from batch_baseline import DICTIONARY, EXCLUDED_HEADERS, TARGETS, read_batch, without_free_text
from project_paths import ARCHIVE, CITY_DIR, FIRST_IMPORT, RAW_SURVEY, ROOT


ACTIVITIES = ("shopping", "medical", "study", "exercise")
MISSING_TOKENS = {"", "(跳过)", "没有相关信息"}
REGISTER = "测试批次清单.csv"
BATCH_TABLES = {f"Batch {number:02d}": f"Batch{number}_Q_Out" for number in range(1, 6)}
REGISTER_FIELDS = ["批次编号", "接收状态", "原件", "整理表", "人数", "字段版本", "QID核查",
                   "历史输入匹配数", "批内输入重复数", "匹配较早批次的行数", "评测资料"]


def read_register():
    with (CITY_DIR / REGISTER).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if reader.fieldnames not in (REGISTER_FIELDS, REGISTER_FIELDS[:-1]) or sorted(r["批次编号"] for r in rows) != list(BATCH_TABLES):
            raise ValueError("请在批次清单中为 Batch 01–05 各保留一行，并保留列名。")
    return {row["批次编号"]: {**row, "评测资料": row.get("评测资料", "")} for row in rows}


def registered_sources():
    rows = read_register()
    with (ARCHIVE / "清单.csv").open(encoding="utf-8-sig", newline="") as f:
        hashes = {r["归档路径"]: r["SHA256"] for r in csv.DictReader(f)}
    sources = {}
    for batch, row in sorted(rows.items()):
        if row["接收状态"] == "待接收" and not any(row[field] for field in REGISTER_FIELDS[2:-1]):
            continue
        if row["接收状态"] not in ("待核查", "已接收") or not row["原件"]:
            raise ValueError(f"{batch} 的接收状态与原件记录不一致。")
        path = (ROOT / row["原件"]).resolve()
        number = re.fullmatch(r"Batch(\d+)_Q_Out", path.stem, re.IGNORECASE)
        if number and f"Batch {int(number[1]):02d}" != batch:
            raise ValueError(f"{batch} 与原件文件名 {path.name} 的批次编号不一致。")
        key = path.relative_to(ARCHIVE).as_posix()
        if key not in hashes or hashlib.sha256(path.read_bytes()).hexdigest() != hashes[key]:
            raise ValueError(f"{batch} 原件与归档清单不符，请核对 {path}。")
        sources[batch] = path
    return sources


def write_register(output, sources, audit):
    current = read_register()
    with (output / REGISTER).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTER_FIELDS, lineterminator="\n")
        writer.writeheader()
        for batch, stem in BATCH_TABLES.items():
            row = {"批次编号": batch, "接收状态": "待接收", "评测资料": current[batch]["评测资料"]}
            if batch in sources:
                path = sources[batch]
                info = audit["batches"][stem + ".xlsx"]
                row.update({"接收状态": "已接收", "原件": path.relative_to(ROOT).as_posix(),
                            "整理表": (CITY_DIR / (stem + ".csv")).relative_to(ROOT).as_posix(),
                            "人数": info["rows"], "字段版本": "v1", "QID核查": "1–30 各一次",
                            "历史输入匹配数": info["history_matches"],
                            "批内输入重复数": info["within_batch_repeats"],
                            "匹配较早批次的行数": info["rows_matching_earlier_batches"]})
            writer.writerow(row)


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
    parser.add_argument("batches", type=Path, nargs="*", help="可选的原件路径，默认读取测试批次清单")
    parser.add_argument("--output", type=Path, default=CITY_DIR, help="输出目录，默认写入 data/city")
    args = parser.parse_args()
    sources = None
    shared = args.output.resolve() == CITY_DIR
    if not args.batches or shared:
        sources = registered_sources()
        batches = list(sources.values())
        names = [BATCH_TABLES[batch] for batch in sources]
        if args.batches and sorted(p.resolve() for p in args.batches) != sorted(batches):
            parser.error("工作目录按批次清单整理。单独核对选定的文件请用 --output 另存。")
    else:
        batches = args.batches
        names = [p.stem for p in batches]
    if not batches or len(set(batches)) != len(batches) or len(set(names)) != len(names):
        parser.error("至少需要一个原件，每个批次的原件路径和输出表名须唯一。")
    dictionary = pd.read_csv(DICTIONARY).set_index("原始表头")
    batch_headers = [read_batch(p)[0] for p in batches]
    if sources is not None:
        reference, _ = read_batch(FIRST_IMPORT / "data" / "Batch1_Q_Out.xlsx")
        for path, hdr in zip(batches, batch_headers):
            if set(hdr) != set(reference):
                raise ValueError(f"{path.name} 与原始表头 v1 不一致。新增 {sorted(set(hdr) - set(reference))}，"
                                 f"缺少 {sorted(set(reference) - set(hdr))}。请核对字段版本。")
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
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [raw_path, DICTIONARY]},
        "history_rows": len(history), "history_repeated_feature_vectors": len(history) - len(unique_history),
        "history_missing": missing, "history_flags": flag_summary(history_notes),
        "target_counts": {k: labels[k].value_counts().to_dict() for k in labels},
        "batches": {},
    }
    seen = set()
    batch_tables = {}
    for name, path, hdr in zip(names, batches, batch_headers):
        audit_key = name + ".xlsx" if sources is not None else path.name
        audit["input_sha256"][audit_key] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pd.ExcelFile(path, engine="openpyxl") as book:
            data = book.parse(book.book.active.title, usecols=hdr, keep_default_na=False, dtype=object)
        data = data.loc[~data.eq("").all(axis=1)].reset_index(drop=True)
        if sorted(data["QID"]) != list(range(1, 31)):
            raise ValueError(f"{path.name} 整理后的 QID 须覆盖 1 至 30。")
        inputs, notes, missing = clean_inputs(data.rename(columns=mapping), features, numeric)
        batch_keys = keys(inputs)
        audit["batches"][audit_key] = {
            "rows": len(data), "history_matches": sum(k in unique_history for k in batch_keys),
            "within_batch_repeats": len(batch_keys) - len(set(batch_keys)),
            "rows_matching_earlier_batches": sum(k in seen for k in batch_keys),
            "missing": missing, "flags": flag_summary(notes),
        }
        seen.update(batch_keys)
        batch_tables[name] = (pd.concat([data["QID"], inputs], axis=1), notes)

    keep = pd.Series([k not in seen for k in history_keys], index=history.index)
    audit["history_rows_isolated"] = int((~keep).sum())
    audit["history_isolated_respondent_ids"] = ids.loc[~keep].astype(int).tolist()
    audit["history_rows_after_isolation"] = int(keep.sum())
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    note_names = sorted(set(history_notes).union(*(set(notes) for _, notes in batch_tables.values())))

    def write_table(directory, name, main_columns, notes):
        aligned = notes.reindex(columns=note_names, fill_value=False).astype(int)
        pd.concat([main_columns, aligned], axis=1).to_csv(
            directory / name, index=False, encoding="utf-8-sig", lineterminator="\n",
        )

    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        if not shared:
            audit["training_rows"] = int(keep.sum())
            write_table(stage, "train.csv", pd.concat([ids, history, labels], axis=1).loc[keep], history_notes.loc[keep])
        for name, (table, notes) in batch_tables.items():
            write_table(stage, name + ".csv", table, notes)
        (stage / "audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n",
        )
        if sources is not None:
            write_register(stage, sources, audit)
        for file in sorted(stage.iterdir()):
            file.replace(output / file.name)
    print(f"历史 {len(history)} 行，隔离 {audit['history_rows_isolated']} 行，隔离后候选池 {int(keep.sum())} 行。")


if __name__ == "__main__":
    main()
