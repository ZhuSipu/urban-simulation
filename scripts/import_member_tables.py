"""从首次归档重建成员资料表，默认输出到 local/import，供团队与工作表核对。"""
import argparse
from pathlib import Path

import pandas as pd

from project_paths import FIRST_IMPORT, RAW_SURVEY, ROOT


def destination_tables():
    folder = FIRST_IMPORT / "文档"
    places = pd.read_csv(folder / "目的地特征表_23个地点.csv", dtype=str, keep_default_na=False)
    places = places.rename(columns={"目的地（问卷原名）": "调查地点"}).set_index("调查地点", verify_integrity=True)
    poi = pd.read_csv(FIRST_IMPORT / "contributions/campus-leisure-survey/目的地_POI初筛.csv",
                      dtype=str, keep_default_na=False)
    count = "原表选择人次（同一地点勿重复加总）"
    linked = poi["调查地点"].isin(places.index)
    references = poi.loc[~linked, "调查地点"]
    if set(references) != {"校园基准", "独立医疗候选"} or set(poi.loc[linked, "调查地点"]) != set(places.index):
        raise ValueError("候选设施与问卷地点未对齐，请核对地点原名。")
    expected = poi.loc[linked, "调查地点"].map(places["原表选择人数"])
    if not expected.equals(poi.loc[linked, count]):
        raise ValueError("地点选择人数与来源不一致。")
    poi.insert(0, "适用范围", poi["调查地点"].where(~linked, "问卷地点"))
    poi.loc[~linked, "调查地点"] = ""
    poi = poi.drop(columns=["问卷列", count])
    return {"places/目的地": places.reset_index(), "places/候选设施": poi}


def sample_folds():
    all_ids = set(pd.read_excel(RAW_SURVEY, usecols=["序号"])["序号"])
    book = FIRST_IMPORT / "clean_data/Clean_Final.xlsx"
    kept = pd.read_excel(book, sheet_name="清洗后数据", usecols=["序号"])
    dropped = pd.read_excel(book, sheet_name="被删样本", usecols=["序号", "删除原因"])
    samples = pd.concat([kept.assign(Clean_Final保留=1, 删除原因=""), dropped.assign(Clean_Final保留=0)])
    if samples["序号"].duplicated().any() or set(samples["序号"]) != all_ids:
        raise ValueError("清洗版本与原表的序号不一致。")
    folds_dir = FIRST_IMPORT / "create_folds/outputs/folds"
    folds = []
    for path in sorted(folds_dir.glob("fold[0-9][0-9]")):
        test = pd.read_csv(path / "test_ids.csv")
        train = pd.read_csv(path / "train_ids.csv")
        if train["序号"].duplicated().any() or set(train["序号"]) != all_ids - set(test["序号"]):
            raise ValueError(f"{path.name} 的训练序号与测试序号不互补。")
        folds.append(test.assign(测试折=path.name))
    assignment = pd.concat(folds)
    if len(folds) != 7 or set(assignment["序号"]) != all_ids:
        raise ValueError("七个测试折未覆盖原表。")
    result = assignment.merge(samples, on="序号", validate="one_to_one").sort_values("序号")
    return result.rename(columns={"序号": "respondent_id"})


def neighborhood_answers():
    book = FIRST_IMPORT / "街区赛道_Batch01_答案.xlsx"
    with pd.ExcelFile(book) as xls:
        options = xls.parse("核对", header=3, usecols="B:C", nrows=6).set_index("序号")["选项"]
        answers = xls.parse("答案", header=3, usecols="B:F", nrows=30).rename(columns={"题号": "QID"})
    if answers["QID"].tolist() != list(range(1, 31)):
        raise ValueError("街区答案的题号不完整。")
    for column in ("第一处", "第二处"):
        if not answers[column + "序号"].map(options).equals(answers[column]):
            raise ValueError(f"{column}的文字和选项序号不对应。")
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local/import")
    args = parser.parse_args()
    tables = destination_tables()
    tables["validation/样本与七折"] = sample_folds()
    tables["neighborhood/Batch01_v3"] = neighborhood_answers()
    with pd.ExcelFile(FIRST_IMPORT / "read_data/二元组合统计.xlsx") as xls:
        tables["validation/二元组合信号"] = xls.parse("信号清单")
    for name, table in tables.items():
        path = args.output / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"{path.name}：{len(table)} 行")


if __name__ == "__main__":
    main()
