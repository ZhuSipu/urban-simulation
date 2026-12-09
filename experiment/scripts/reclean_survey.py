"""从原始问卷生成逐项可追溯的清洗工作簿，比较三种处理策略。"""

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from batch_baseline import DEFAULT_BATCH, DICTIONARY, EXCLUDED_HEADERS, SEED, TARGETS, read_batch, without_free_text
from prepare_model_inputs import ACTIVITIES, BATCH_TABLES, registered_sources
from project_paths import FIRST_IMPORT, RAW_SURVEY, ROOT
from survey_answer_paths import PATH_RULES, review_answer_paths

OUTPUT = ROOT / "local" / "问卷重清洗" / "问卷重清洗.xlsx"
ROW_OUTPUT = ROOT / "data" / "survey" / "清洗后问卷.xlsx"
PRIOR = FIRST_IMPORT / "clean_data" / "Clean_Out_v2.xlsx"
FOLDS = ROOT / "data" / "validation" / "样本与七折.csv"
PLACES = ROOT / "data" / "places" / "目的地.csv"
MISSING = {"": "原始空白", "(跳过)": "问卷跳过", "没有相关信息": "没有相关信息"}
LOWER_HOURS = {"无": 0, "<1h": 0, "1-3h": 1, "3-5h": 3, "5-7h": 5, "7-9h": 7, "≥9h": 9}
DAILY = tuple("daily_" + activity + "_" for activity in ACTIVITIES)
LEISURE = tuple(f"leisure_{letter}_" for letter in "abc")
PERIODS = ("weekday_", "restday_")
TIME_GROUPS = {
    "Q17活动": [p + "activity_time" for p in DAILY],
    "Q20+21单程": [p + s for s in ("travel_time", "max_travel_time") for p in DAILY],
    "Q44时长": [p + "activity_time" for p in LEISURE],
    "Q48+49单程": [p + s for s in ("travel_time", "max_travel_time") for p in LEISURE],
}
TIME_FIELDS = [field for group in TIME_GROUPS.values() for field in group]
SLIDER_UPPER = {**{p + "travel_time": 240 for p in LEISURE}, "delivery_max_eta": 120, "delivery_1_cost": 200}
PLACE_ALIASES = {
    "万柳": "万柳片区", "北师大": "北京师范大学", "人大": "中国人民大学",
    "人民大学": "中国人民大学", "北京市动物园": "北京动物园",
    "国家博物馆": "中国国家博物馆", "国博": "中国国家博物馆", "天坛公园": "天坛",
}
PLACE_RELATED = {
    "五道口购物中心": "五道口（商场属于片区，保留商场粒度）",
    "北大校医院": "北京大学（具体设施）", "上地": "上地华联（区域与具体设施不同）",
    "香山公园": "香山（公园与问卷地点用语范围可能不同）",
    "新中关": "中关村（具体商业设施）", "中关村公园": "中关村（具体公园）",
    "四季民福烤鸭望京店": "望京（具体餐馆）", "北海": "北海公园（原文未指明公园）",
}
NO_VISIT = set((
    "不出去 不出校 不出校门 哪里都不去 哪里也不去 无中等距离出行 无远距离出行 "
    "未前往中等距离地点 未前往远距离地点 没有出校 没出去 没出去过捏 未离开5km以上 "
    "本学期没去过这么远 没去那么远的地方 不去这么远的地方 不去那么远 太远也不去 "
    "没去过远距离 没去过啊，基本不出校咋填 未出远行"
).split())
NO_USUAL = set((
    "无 冇 没有 都没有 没了 不去 未去过 没去 没去过 没去过哈哈 更没去过 压根没去 "
    "没有近距离的 还没去过 不想去 也没咋去过哈哈 不常出去 不常去 均不常去 一般不去 "
    "不太去 都不咋去 都不怎么去 基本不出门 不定点玩 看想去玩的地方在哪里 "
    "几乎不出校 很少出校 很少出去 没怎么出去过 不经常远距离出去 暂无常去，很少出校 "
    "很少出门 基本没有 鲜少去这一圈周围的地点 都只去过一次 都是只去过一次 "
    "好几个都只去过一次 没有常去，基本都去过一次 不常出校，几个地点都只去过一次"
).split())
NONE_LISTED = set((
    "不去周边 不去这些 不去学校附近 那也不去 都不去 均未去过 都没去 都没去过 "
    "均未前往 还是都没去过 这学期都没去过 一个都没去过"
).split())
UNKNOWN = {"", "-", "/", "n/a", "、", "五", "什么意思?", "唔"}
UNSPECIFIED = {
    "肯德基", "奥体", "动物园", "植物园", "山", "长城", "宜家", "工体",
    "家", "我家", "回家", "在京家附近", "学校附近", "学校", "在家",
}
STRATEGIES = ("保留原值", "加标记", "存疑留空")
ROW_RULES = {
    "极短作答": "全卷少于120秒。",
    "跨题组重复且伴随独立异常": "日常至少2组、休闲至少3组各项同值。合计至少7组且至少2组类别同项，并伴随广泛的实际正值重复、具名首选在至少两处时长成套为零的情形中也为零，或至少2类出校矛盾。合计6组须同时有至少3组类别同项和至少2类出校矛盾。",
    "具名首选与三处实际时长全部为零": "Q41首选指向一个具名地点，A/B/C实际活动和单程时长全为0；同时三处准时率全为0或作答少于300秒，且有多组同项。",
    "工作日与休息日均整组同项且时间异常": "两组各6项分别全相同，同时至少一天的时间档下限合计超过24小时，或两天睡眠都填无或少于1小时。",
    "较短作答叠加其他质量异常": "用时120至179秒，同时两组日程均整组相同、至少2类出校矛盾、至少6个数值组同项且存在明确活动证据，或低睡眠伴随整日活动都填无或少于1小时。",
    "多类活动反复矛盾并有其他证据": "4类出校活动出现矛盾，同时作答少于240秒、日程下限至少27小时或其他题大量重复。3类矛盾时要求额外的日程、睡眠或休闲异常，并伴随较短作答或大量重复。",
    "双日极短睡眠叠加日程大面积同向": "工作日、休息日睡眠都填无或少于1小时，且这两个矩阵至少8格填少于1小时。",
    "多组时长费用同时触顶且日常出校矛盾": "实际与可接受的单程时长、实际与可接受的费用共四组，至少三组的A/B/C全部等于该组端点，同时至少一类日常出校矛盾。时长端点为课件的240分钟，费用端点为原表观测的100元。",
    "多类校外活动成套漏填且休闲回答冲突": "至少三类活动报告正的校外份额，活动和单程时长却都为0。至少两处选了具名地点，且三处均以同一实际时长超过同一可接受上限，或三处的停留时长均为0且至少两处具名地点连单程也填0。",
    "快速作答且日程超限、三档实际时长超出自报上限": "120至179秒完成问卷，至少一天的时间档下限相加达到30小时，且三处实际单程时长均高于同一受访者自报的可接受上限。",
}


def normalize(value):
    return html.unescape(str(value)).strip() if value is not None else ""


def place_key(value):
    value = unicodedata.normalize("NFKC", normalize(value))
    value = re.sub(r"\s+", "", "".join(c for c in value if unicodedata.category(c) != "Cf"))
    return value.strip("。").replace(",", "，").casefold()


def option(value):
    return str(value).split("〖", 1)[0]


def unlocated_status(key):
    if key in NO_VISIT:
        return "明确无出行"
    if key in NONE_LISTED:
        return "未去所列地点，其他地点未知"
    if key in NO_USUAL:
        return "未给出常去地，出行状态未知"
    if key in UNKNOWN:
        return "占位或无法辨认"
    return None


def read_survey():
    metadata = pd.read_csv(DICTIONARY, keep_default_na=False)
    metadata = metadata.loc[metadata["原Excel列号"].ne("")]
    metadata = metadata.set_index("字段名")
    if not metadata.index.is_unique or not metadata["中文含义"].is_unique:
        raise ValueError("字段名或中文含义重复。")
    book = load_workbook(RAW_SURVEY, read_only=True)
    try:
        rows = book.active.values
        if tuple(metadata["原始表头"]) != next(rows):
            raise ValueError("字段字典与原始问卷表头不一致。")
        raw = pd.DataFrame(rows, columns=metadata.index)
    finally:
        book.close()
    ids = pd.to_numeric(raw["respondent_id"], errors="raise").astype(int)
    if len(raw) != 2633 or not ids.is_unique or not ids.gt(0).all():
        raise ValueError("原始问卷须有 2,633 个唯一正整数序号。")
    raw.index = ids
    raw = raw.drop(columns="respondent_id")
    normalized = raw.map(normalize)
    base = normalized.mask(normalized.isin(list(MISSING)))
    numeric = metadata.index[metadata["数据类型"].eq("数值")].tolist()
    for field in numeric:
        base[field] = pd.to_numeric(base[field], errors="coerce")
    base["submitted_at"] = pd.to_datetime(base["submitted_at"], format="%Y/%m/%d %H:%M:%S")
    return metadata, raw, normalized, base, numeric


class Audit:
    def __init__(self, raw, base):
        self.raw = raw
        self.base = base
        self.rows = []
        self.ids = defaultdict(set)
        self.counts = Counter()
        self.mask = set()
        self.clear_events = []
        self.masks_by_rule = defaultdict(set)
        self.model_flags = defaultdict(set)

    def note(self, rid, rule, fields, reason, *, clear=(), model_flag=None, proposal=None):
        # A numeric zero is always retained, even in the blank-value comparison.
        cleared = [f for f in clear if pd.notna(self.base.at[rid, f]) and self.base.at[rid, f] != 0]
        cells = {(rid, f) for f in cleared}
        self.mask.update(cells)
        if cleared:
            self.clear_events.append((rid, fields, cleared))
        self.masks_by_rule[rule].update(cells)
        self.ids[rule].add(rid)
        self.counts[rule] += 1
        if model_flag:
            self.model_flags[(model_flag, tuple(fields))].add(rid)
        raw_values = " | ".join(str(self.raw.at[rid, f]) if pd.notna(self.raw.at[rid, f]) else "" for f in fields)
        self.rows.append((int(rid), rule, "、".join(fields), raw_values, "、".join(cleared), proposal, reason))


def check_daily(rid, row, audit):
    for activity, prefix in zip(ACTIVITIES, DAILY):
        mode, actual, limit = (prefix + s for s in ("mode", "travel_time", "max_travel_time"))
        share = activity + "_offcampus_pct"
        related = [prefix + s for s in ("activity_time", "spend", "travel_time", "max_travel_time") if prefix + s in row]
        positives = [f for f in related if row[f] > 0]
        if option(row[mode]) == "不适用" and positives:
            audit.note(rid, "交通不适用但填正值", (mode, *positives), "Q19 不适用表示不出校，相关题要求不出校填 0。留空方案屏蔽对应正值。",
                       clear=positives, model_flag=prefix + "na_positive")
        if option(row[mode]) == "不适用" and row[share] > 0:
            audit.note(rid, "交通不适用但有校外比例", (mode, share), "两题口径冲突，保留方式和比例。", model_flag=prefix + "na_with_share")
        if row[share] == 0 and row[actual] > 0 and pd.notna(row[mode]) and option(row[mode]) != "不适用":
            audit.note(rid, "校外比例为零但有出行", (share, mode, actual), "可能反映四舍五入、罕见出行或不同题意。", model_flag=prefix + "zero_share_with_trip")
        if row[actual] > row[limit]:
            audit.note(rid, "实际时长高于可接受时长", (actual, limit), "实际行程可以超出偏好，保留两值。", model_flag=prefix + "above_tolerance")
        fields = [f for f in row.index if f.startswith(activity + "_") and f.endswith("_pct")]
        values = row[fields]
        if values.notna().all() and not np.isclose(values.sum(), 100, atol=0.01):
            reason = "全填零可能表示未开展该活动。" if values.sum() == 0 else "可能为取整或填报口径差异。"
            audit.note(rid, "活动比例全零" if values.sum() == 0 else "活动比例合计偏离100", fields, reason,
                       model_flag=activity + ("_share_all_zero" if values.sum() == 0 else "_share_total_diff"))


def check_delivery(rid, row, audit):
    absent = (("不点外卖", ("delivery_1_", "delivery_2_")), ("没有第二个点外卖的地点", ("delivery_2_",)))
    for rank, (answer, prefixes) in enumerate(absent, 1):
        gate = f"delivery_{rank}_location"
        if row[gate] != answer:
            continue
        suffixes = ("frequency", "category", "reasons", "cost")
        fields = [p + s for p in prefixes for s in suffixes]
        if rank == 1:
            fields.extend(("delivery_2_location", "delivery_platform", "delivery_max_eta"))
        filled = [f for f in fields if pd.notna(row[f]) and row[f] != 0]
        if filled:
            audit.note(rid, "无外卖地点但填写后续题", (gate, *filled), "按外卖题分支屏蔽下游回答，保留原始零值。", clear=filled)


def check_response(rid, row, audit):
    duration = row["duration_value"]
    if duration < 180:
        audit.note(rid, "短时作答", ("duration_value",), "少于 180 秒。少于 120 秒列为优先复核。")
    for period in PERIODS:
        fields = [f for f in row.index if f.startswith(period) and f.endswith("_band")]
        bands = row[fields]
        if bands.isin(LOWER_HOURS.keys()).all() and bands.map(LOWER_HOURS).sum() > 24:
            audit.note(rid, "每日时间档下限合计超过24小时", fields, "使用时间档下限。活动可能重叠，保留答案。", model_flag=period + "time_lower_gt24")
        sleep = period + "sleep_band"
        if row[sleep] in ("无", "<1h"):
            audit.note(rid, "睡眠极短", (sleep,), "睡眠填无或少于一小时，优先核查整组时间回答。", model_flag=period + "sleep_low")
    # Check actual matrix blocks, comparing options within a question and excluding
    # all-zero and all-not-applicable blocks common in legitimate skip patterns.
    matrices = [
        (period, [f for f in row.index if f.startswith(period) and f.endswith("_band")]) for period in PERIODS
    ] + [
        (prefixes[0].split("_")[0] + "_" + suffix, [p + suffix for p in prefixes if p + suffix in row])
        for prefixes, suffixes in (
            (DAILY, ("activity_time", "spend", "mode", "travel_time", "max_travel_time")),
            (LEISURE, ("attraction", "reason", "activity_time", "spend", "mode", "travel_time",
                       "max_travel_time", "travel_cost", "max_travel_cost", "reliability_pct", "min_reliability_pct")),
        ) for suffix in suffixes
    ]
    straight = []
    for name, fields in matrices:
        values = row[fields].tolist()
        filled = [option(v) for v in values if pd.notna(v) and v not in (0, "不适用")]
        if len(filled) == len(fields) and len(set(filled)) == 1:
            straight.append(name)
            audit.note(rid, "题组连续同项", fields, "同一题组所有小项相同，可能是真实回答。", model_flag=name + "straight")
    return len(straight)


def historical_time_candidates(audit):
    book = load_workbook(PRIOR, read_only=True, data_only=True)
    try:
        fields = [(f, 8 + 2 * i) for i, f in enumerate(TIME_FIELDS)]
        for values in list(book["时间修正样本"].values)[1:]:
            rid = int(values[0])
            for field, pos in fields:
                old, proposed = values[pos:pos + 2]
                if old == proposed:
                    continue
                if not np.isclose(old, audit.base.at[rid, field]) or not np.isclose(old * 60, proposed):
                    raise ValueError(f"历史单位建议与原表不一致：{rid} / {field}")
                evidence = f"历史工作簿建议乘 60（{values[2]}）。本轮保留原值。"
                if field in TIME_GROUPS["Q20+21单程"] and proposed > 60:
                    evidence += " 建议值超出原表该题组观测上限 60，原版日常出行时长滑块未取得。"
                if field in TIME_GROUPS["Q48+49单程"] and proposed > 240:
                    evidence += " 建议值超出课件同题截图的 0–240 分钟范围。"
                audit.note(rid, "历史单位换算候选", (field,), evidence, proposal=proposed)
        for values in list(book["时间存疑样本"].values)[1:]:
            rid = int(values[0])
            for group in (values[6] or "").split(";"):
                small = [f for f in TIME_GROUPS.get(group, []) if 0 < audit.base.at[rid, f] <= 6]
                if small:
                    audit.note(rid, "历史时长单位存疑", small, "历史工作簿标为存疑，当前保留原值并列入逐项核查。")
    finally:
        book.close()


def check_leisure(rid, row, audit, canonical_by_key, place_bands, research):
    reviews = []
    named_seen = {}
    for question, prefix in enumerate(LEISURE, 38):
        field = prefix + "destination"
        source = row[field]
        selected = option(source)
        if selected != "其他":
            result, status = source, "问卷标准地点"
        else:
            detail = str(source).partition("〖")[2].rstrip("〗")
            key = place_key(detail)
            result = canonical_by_key.get(key) or PLACE_ALIASES.get(key) or normalize(detail) or None
            relation = PLACE_RELATED.get(key)
            status = unlocated_status(key)
            if status:
                result = None
            elif key in UNSPECIFIED or re.search(r"[、/，]|和.*只去|附近|都去|随便|差不多|海拉鲁|怎么", key):
                result, status = None, "多处、范围不明或语义待核"
            elif relation:
                status = "关联地点，保留具体名称"
            elif result in place_bands and place_bands[result] != f"Q{question}":
                status = "对应其他问卷档，保留作答档"
            elif key in PLACE_ALIASES or key in canonical_by_key:
                status = "同档标准地点或别名" if result in place_bands else "清单外地点别名"
            else:
                status = "其他自由填地点，待核地址"
            reviews.append((int(rid), f"Q{question}", source, result, status, relation,
                            place_bands.get(result)))
        research.at[rid, prefix + "research_place"] = result
        research.at[rid, prefix + "place_status"] = status
        if result in named_seen and status not in ("其他自由填地点，待核地址",):
            audit.note(rid, "跨档重复地点", (named_seen[result], field), "研究名称重复，保留原问卷距离档。")
        if result:
            named_seen[result] = field
        if status == "明确无出行":
            actual_fields = [prefix + s for s in ("activity_time", "spend", "mode", "travel_time", "travel_cost", "reliability_pct")]
            positives = [f for f in actual_fields if pd.notna(row[f]) and row[f] not in (0, "不适用")]
            if positives:
                audit.note(rid, "明确无出行但填写实际活动", (field, *positives),
                           "留空方案屏蔽实际行为追问中的非零或有效方式，原零及偏好回答保留。", clear=positives)
        for actual, limit, rule in (
            ("travel_time", "max_travel_time", "实际时长高于可接受时长"),
            ("travel_cost", "max_travel_cost", "实际费用高于可接受费用"),
            ("min_reliability_pct", "reliability_pct", "实际可靠性低于最低可接受值"),
        ):
            a, b = prefix + actual, prefix + limit
            if row[a] > row[b]:
                audit.note(rid, rule, (a, b), "实际体验可以超出个人偏好，保留原值。")
    choice = row["leisure_choice"]
    for letter, prefix in zip("ABC", LEISURE):
        if choice == "地点" + letter and research.at[rid, prefix + "place_status"] == "明确无出行":
            audit.note(rid, "首选指向明确无出行的地点", ("leisure_choice", prefix + "destination"), "保留 Q41 原答案，复核是否实际存在首选。")
    if option(choice) == "其他":
        detail = str(choice).partition("〖")[2].rstrip("〗")
        key = place_key(detail)
        candidate_key = place_key(canonical_by_key.get(key) or PLACE_ALIASES.get(key) or key)
        matches = [letter for letter, p in zip("ABC", LEISURE)
                   if candidate_key and candidate_key == place_key(research.at[rid, p + "research_place"])]
        result = None
        if len(matches) == 1:
            status = "自填名称唯一对应地点" + matches[0]
            result = research.at[rid, LEISURE["ABC".index(matches[0])] + "research_place"]
        else:
            status = unlocated_status(key) or "保留自填，未指定唯一备选"
        reviews.append((int(rid), "Q41", choice, result, status, None, None))
    return reviews


def clean(raw, normalized, base, numeric):
    audit = Audit(raw, base)
    places = pd.read_csv(PLACES)
    place_bands = places.set_index("调查地点")["问题"].to_dict()
    canonical_by_key = {place_key(p): p for p in place_bands}
    research = pd.DataFrame(index=base.index, columns=[p + s for p in LEISURE for s in ("research_place", "place_status")])
    place_reviews = []
    straight_counts = {}
    for field in numeric:
        numbers = base[field]
        invalid = normalized[field].map(lambda x: x not in MISSING) & (~np.isfinite(numbers) | numbers.lt(0))
        if field.endswith("_pct"):
            invalid |= numbers.gt(100)
        if field in SLIDER_UPPER:
            invalid |= numbers.gt(SLIDER_UPPER[field])
        for rid in numbers.index[invalid]:
            audit.note(rid, "数值无法解析或超范围", (field,), "核对原值，分析时留空。", clear=(field,))
    for rid, row in base.iterrows():
        check_daily(rid, row, audit)
        check_delivery(rid, row, audit)
        straight_counts[rid] = check_response(rid, row, audit)
        place_reviews.extend(check_leisure(rid, row, audit, canonical_by_key, place_bands, research))
        for group, fields in TIME_GROUPS.items():
            positives = [f for f in fields if row[f] > 0]
            if len(positives) >= 2 and all(row[f] <= 6 for f in positives):
                audit.note(rid, "同题组正时长均不超过6", positives, f"{group}至少两项为正且均不超过 6，真实短行程和小时误填都可能存在。")
    historical_time_candidates(audit)
    response_fields = base.drop(columns=["submitted_at", "duration_value"])
    duplicates = response_fields.duplicated(keep=False)
    for rid in response_fields.index[duplicates]:
        audit.note(rid, "整份答案重复待核", (), "除序号、提交时间和答题用时外，各字段相同。保留各原始答卷。")
    masked = base.copy()
    for rid, field in audit.mask:
        masked.at[rid, field] = np.nan
    return audit, masked, research, straight_counts, place_reviews


def screen_survey_responses(base, metadata):
    """Recompute row-level evidence from the raw answers after type normalization."""
    questions = (10, 11, 17, 18, 19, 20, 21, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52)
    blocks = {}
    for question in questions:
        fields = metadata.index[metadata["原始表头"].str.startswith(f"{question}、")]
        blocks[question] = base[fields]
    sizes = {10: 6, 11: 6, 17: 4, 18: 3, 19: 4, 20: 4, 21: 4}
    if any(block.shape[1] != sizes.get(question, 3) for question, block in blocks.items()):
        raise ValueError("整行筛查依赖的问卷题组字段不完整。")
    same = {
        q: block.notna().all(axis=1) & (block.map(option) if q in (19, 47) else block).nunique(axis=1).eq(1)
        for q, block in blocks.items()
    }
    counts = pd.DataFrame(index=base.index)
    counts["用时秒"] = base["duration_value"]
    counts["日常数值同项组"] = pd.DataFrame({q: same[q] for q in (17, 18, 20, 21)}).sum(axis=1)
    counts["休闲数值同项组"] = pd.DataFrame({q: same[q] for q in (44, 46, 48, 49, 50, 51)}).sum(axis=1)
    counts["类别同项组"] = pd.DataFrame({q: same[q] for q in (19, 42, 43, 47)}).sum(axis=1)
    positive_flat = pd.DataFrame({
        q: same[q] & blocks[q].gt(0).all(axis=1) for q in (17, 20, 44, 46, 48, 50)
    }).sum(axis=1)
    counts["实际正值同项组"] = positive_flat

    conflicts = {}
    for activity, p in zip(ACTIVITIES, DAILY):
        shares = base[activity + "_offcampus_pct"]
        mode = base[p + "mode"].map(option)
        actual = base[[f for f in (p + "activity_time", p + "travel_time", p + "spend") if f in base]].gt(0)
        times_positive = actual[p + "activity_time"] & actual[p + "travel_time"]
        conflicts[activity] = (
            (mode.eq("不适用") & ((shares.gt(0) & actual.any(axis=1)) | actual.sum(axis=1).ge(2)))
            | (base[p + "mode"].notna() & mode.ne("不适用") & shares.eq(0) & times_positive)
        )
    counts["出校矛盾活动数"] = pd.DataFrame(conflicts).sum(axis=1)
    counts["双日睡眠极短天数"] = pd.DataFrame({
        p: base[p + "sleep_band"].isin(("无", "<1h")) for p in PERIODS
    }).sum(axis=1)
    hours = pd.concat([blocks[10], blocks[11]], axis=1)
    counts["时间档少于1小时格数"] = hours.eq("<1h").sum(axis=1)
    lower = hours.map(LOWER_HOURS.get)
    counts["日程下限最大小时"] = pd.DataFrame({
        p: lower[blocks[q].columns].sum(axis=1, min_count=6)
        for p, q in zip(PERIODS, (10, 11))
    }).max(axis=1)
    chosen_named = pd.Series(False, index=base.index)
    chosen_named_with_zeros = chosen_named.copy()
    named_with_zeros = pd.DataFrame(index=base.index)
    for letter, p, target in zip("ABC", LEISURE, TARGETS.values()):
        named = base[target].notna() & base[target].map(option).ne("其他")
        chosen = base["leisure_choice"].eq("地点" + letter)
        chosen_named |= named & chosen
        named_with_zeros[letter] = named & base[p + "activity_time"].eq(0) & base[p + "travel_time"].eq(0)
        chosen_named_with_zeros |= chosen & named_with_zeros[letter]
    leisure_zeros = named_with_zeros.sum(axis=1)
    counts["具名地点实际活动与出行时间均为零数"] = leisure_zeros
    counts["跨档时长费用整组触顶数"] = pd.DataFrame({
        q: blocks[q].eq(limit).all(axis=1) for q, limit in ((48, 240), (49, 240), (50, 100), (51, 100))
    }).sum(axis=1)
    counts["校外份额为正且两项时间均零的活动数"] = pd.DataFrame({
        p: base[a + "_offcampus_pct"].gt(0) & base[p + "activity_time"].eq(0) & base[p + "travel_time"].eq(0)
        for a, p in zip(ACTIVITIES, DAILY)
    }).sum(axis=1)
    actual_above = blocks[48].gt(blocks[49].to_numpy()).sum(axis=1)
    counts["实际时长超过个人上限的休闲地点数"] = actual_above
    named_count = base[list(TARGETS.values())].apply(lambda s: s.notna() & s.map(option).ne("其他")).sum(axis=1)

    duration = counts["用时秒"]
    daily = counts["日常数值同项组"]
    leisure = counts["休闲数值同项组"]
    categories = counts["类别同项组"]
    repeated = daily + leisure
    contradiction = counts["出校矛盾活动数"]
    sleep = counts["双日睡眠极短天数"]
    time_lower = counts["日程下限最大小时"]
    both_budgets_flat = same[10] & same[11]
    any_very_low_budget = blocks[10].isin(("无", "<1h")).all(axis=1) | blocks[11].isin(("无", "<1h")).all(axis=1)
    repeated_positive_times = positive_flat.ge(3) & categories.ge(3) & same[48] & blocks[48].gt(0).all(axis=1)
    affirmative = repeated_positive_times | (chosen_named_with_zeros & leisure_zeros.ge(2)) | contradiction.ge(2)
    checks = pd.DataFrame({
        "极短作答": duration.lt(120),
        "跨题组重复且伴随独立异常": daily.ge(2) & leisure.ge(3) & (
            (repeated.ge(7) & categories.ge(2) & affirmative)
            | (repeated.eq(6) & categories.ge(3) & contradiction.ge(2))
        ),
        "具名首选与三处实际时长全部为零": chosen_named & blocks[44].eq(0).all(axis=1) & blocks[48].eq(0).all(axis=1)
        & (blocks[52].eq(0).all(axis=1) | duration.lt(300)) & (categories.ge(2) | repeated.ge(6)),
        "工作日与休息日均整组同项且时间异常": both_budgets_flat & (time_lower.gt(24) | sleep.eq(2)),
        "较短作答叠加其他质量异常": duration.ge(120) & duration.lt(180) & (
            both_budgets_flat | contradiction.ge(2) | (repeated.ge(6) & affirmative) | (sleep.eq(2) & any_very_low_budget)
        ),
        "多类活动反复矛盾并有其他证据": (
            (contradiction.eq(4) & (duration.lt(240) | (positive_flat.ge(2) & categories.ge(3)) | time_lower.ge(27)))
            | (contradiction.eq(3) & (time_lower.ge(27) | sleep.eq(2) | leisure_zeros.ge(2))
               & (duration.lt(300) | both_budgets_flat | repeated.ge(5)))
        ),
        "双日极短睡眠叠加日程大面积同向": sleep.eq(2) & counts["时间档少于1小时格数"].ge(8),
        "多组时长费用同时触顶且日常出校矛盾": counts["跨档时长费用整组触顶数"].ge(3) & contradiction.ge(1),
        "多类校外活动成套漏填且休闲回答冲突": counts["校外份额为正且两项时间均零的活动数"].ge(3) & named_count.ge(2) & (
            (actual_above.eq(3) & same[48] & same[49]) | (blocks[44].eq(0).all(axis=1) & leisure_zeros.ge(2))
        ),
        "快速作答且日程超限、三档实际时长超出自报上限": duration.ge(120) & duration.lt(180) & time_lower.ge(30) & actual_above.eq(3),
    }, index=base.index)
    return checks, counts


def daily_cell_decisions(base):
    """Yield daily-trip changes from fields available in both history and test batches."""
    for activity, prefix in zip(ACTIVITIES, DAILY):
        share, mode = activity + "_offcampus_pct", prefix + "mode"
        times = [prefix + s for s in ("activity_time", "travel_time")]
        related = [prefix + s for s in ("activity_time", "travel_time", "max_travel_time", "spend") if prefix + s in base]
        nonapplicable = base[mode].map(option).eq("不适用")
        confirmed_zero = nonapplicable & base[share].eq(0) & base[related].gt(0).any(axis=1)
        for rid in base.index[confirmed_zero]:
            for field in related:
                if base.at[rid, field] > 0:
                    yield rid, field, "不出校由两题印证", f"{mode}为不适用、{share}为0，相关值为正。"
        confirmed_positive = nonapplicable & base[share].gt(0) & base[times].gt(0).any(axis=1)
        for rid in base.index[confirmed_positive]:
            yield rid, mode, "实际出校由两题印证", f"{share}为正，自报活动或单程时长为正，交通方式填不适用。"


def adjudicate_cells(base, audit):
    revised = base.copy()
    decisions = {}
    model_masks = set()

    def clear(rid, field, reason, evidence):
        if pd.isna(base.at[rid, field]) or base.at[rid, field] == 0:
            return
        decisions[rid, field] = (reason, evidence)
        revised.at[rid, field] = np.nan

    for rule in ("数值无法解析或超范围", "明确无出行但填写实际活动", "无外卖地点但填写后续题"):
        for rid, field in audit.masks_by_rule[rule]:
            clear(rid, field, rule, "按对应原题的数值范围或答题分支处理。")
    for rid, field, reason, evidence in daily_cell_decisions(base):
        clear(rid, field, reason, evidence)
        model_masks.add((rid, field))
    return revised, decisions, model_masks


def save_workbook(book, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        book.save(staging)
        staging.replace(path)


def audit_units(metadata):
    units = metadata["单位"].to_dict()
    units["duration_value"] = "秒（成员清洗日志口径，原导出未标）"
    for p in LEISURE:
        units[p + "travel_time"] = "分钟（课件同题截图）"
        units[p + "max_travel_time"] = "分钟（按配对的实际单程题推定）"
    units["delivery_1_cost"] = "元（课件同题截图）"
    units["delivery_2_cost"] = "元（与首处外卖单价同口径）"
    units["delivery_max_eta"] = "分钟（课件同题截图）"
    return units


def write_row_cleaned(path, metadata, normalized, base, revised, research, audit, decisions, place_reviews, checks, evidence, paths):
    removed = checks.any(axis=1)
    prior60 = checks[list(ROW_RULES)].any(axis=1)
    detailed = evidence.join(paths.evidence)
    old = pd.read_csv(FOLDS).set_index("respondent_id")["Clean_Final保留"].reindex(base.index)
    if old.isna().any() or not old.isin((0, 1)).all():
        raise ValueError("旧版对照清单须覆盖全量样本。")
    excel_row = dict(zip(base.index, range(2, len(base) + 2)))
    masked_count = Counter(rid for rid, _ in decisions)
    field_names = metadata["中文含义"].to_dict()
    research_names = [label for band in ("近档", "中档", "远档") for label in (band + "研究地点", band + "地点状态")]
    book = Workbook()
    book.remove(book.active)
    joined = revised.loc[~removed].join(research)
    joined["research_choice"] = None
    for letter, p in zip("ABC", LEISURE):
        valid_choice = joined["leisure_choice"].eq("地点" + letter) & joined[p + "research_place"].notna()
        joined.loc[valid_choice, "research_choice"] = "地点" + letter
    for rid, question, _, _, status, _, _ in place_reviews:
        if question == "Q41" and status.startswith("自填名称唯一对应") and rid in joined.index:
            joined.at[rid, "research_choice"] = status[-3:]
    headers = ("序号", "原表行", *[field_names[f] for f in joined if f in field_names],
               *research_names, "最常去地点（研究档）", "存疑留空格数")
    worksheet(book, "清洗后问卷", headers,
              ((rid, excel_row[rid], *values, masked_count[rid]) for rid, *values in joined.itertuples()), freeze="C2")
    first = checks.loc[removed].idxmax(axis=1)
    all_reasons = checks.loc[removed].apply(lambda r: "、".join(r.index[r]), axis=1)
    worksheet(book, "整行排除清单", ("序号", "原表行", "首项触发规则", "全部触发规则", *detailed.columns, "旧版也剔除", "上一版也剔除"),
              ((rid, excel_row[rid], first[rid], all_reasons[rid], *values,
                "是" if old[rid] == 0 else "否", "是" if prior60[rid] else "否")
               for rid, *values in detailed.loc[removed].itertuples()),
              widths=(12, 12, 43, 70), freeze="C2")
    pending = (
        evidence["用时秒"].lt(180) | evidence["双日睡眠极短天数"].eq(2) | evidence["出校矛盾活动数"].ge(3)
        | evidence["跨档时长费用整组触顶数"].ge(2) | evidence["校外份额为正且两项时间均零的活动数"].ge(3) | paths.review
    ) & ~removed
    worksheet(book, "保留待复核", ("序号", "原表行", *detailed.columns, "旧版也剔除"),
              ((rid, excel_row[rid], *values, "是" if old[rid] == 0 else "否")
               for rid, *values in detailed.loc[pending].itertuples()), freeze="C2")
    worksheet(book, "逐卷逻辑核查", ("序号", "原表行", "判定", "Q41原答", "日常四类活动的答题关系", "休闲近中远档的答题关系", "整行排除命中理由"),
              ((rid, excel_row[rid], "整行剔除" if removed[rid] else "保留待复核" if pending[rid] else "保留",
                base.at[rid, "leisure_choice"], *paths.describe(rid), all_reasons.get(rid))
               for rid in base.index), widths=(12, 12, 18, 22, 100, 116, 56), freeze="C2", wrap=(5, 6, 7), body_height=62)
    kept_changes = {key: details for key, details in decisions.items() if not removed.at[key[0]]}
    worksheet(book, "逐格留空明细", ("序号", "原表行", "字段", "原 Excel 列", "原表填报", "审定规则", "判定依据"),
              ((rid, excel_row[rid], field, metadata.at[field, "原Excel列号"], audit.raw.at[rid, field], rule, detail)
               for (rid, field), (rule, detail) in sorted(kept_changes.items())), widths=(12, 12, 40, 15, 20, 28, 86), freeze="C2")
    worksheet(book, "自填地点核查", ("序号", "原表行", "题号", "原始选项及文本", "研究位置", "核查状态", "关联地点", "标准地点的原档", "整卷保留"),
              ((rid, excel_row[rid], *details, "是" if not removed.at[rid] else "否") for rid, *details in place_reviews),
              widths=(12, 12, 10, 49, 34, 37, 52, 20, 15), freeze="D2")
    missing = normalized.map(MISSING.get)
    missing_cells = ((base.index[i], base.columns[j]) for i, j in zip(*np.nonzero(missing.notna().to_numpy())))
    worksheet(book, "原始缺失明细", ("序号", "原表行", "字段", "原Excel列", "原表状态", "原表填报", "整卷保留"),
              ((rid, excel_row[rid], f, metadata.at[f, "原Excel列号"], missing.at[rid, f], audit.raw.at[rid, f],
                "是" if not removed.at[rid] else "否") for rid, f in missing_cells), widths=(12, 12, 40, 15, 22, 24, 14))
    areas = metadata["模块"]
    units = audit_units(metadata)
    field_counts = Counter(field for _, field in kept_changes)
    worksheet(book, "字段质量", ("字段", "含义", "模块", "原Excel列", "单位与证据", "跳题", "原始空白", "没有相关信息",
                               "原表数值零", "整卷筛选后存疑留空"),
              ((f, field_names[f], areas[f], meta["原Excel列号"], units[f],
                *[int(missing[f].eq(s).sum()) if f in missing else 0 for s in ("问卷跳过", "原始空白", "没有相关信息")],
                int(base[f].eq(0).sum()) if f in base and meta["数据类型"] == "数值" else 0,
                field_counts[f]) for f, meta in metadata.iterrows()), widths=(38, 44, 20, 14, 34))
    time_rules = {"历史单位换算候选", "历史时长单位存疑", "同题组正时长均不超过6"}
    worksheet(book, "单位复核", ("序号", "原表行", "疑点", "字段", "原始答复", "历史换算候选值", "依据"),
              ((rid, excel_row[rid], rule, fields, raw_values, proposal, reason)
               for rid, rule, fields, raw_values, _, proposal, reason in audit.rows if rule in time_rules),
              widths=(12, 12, 32, 45, 37, 21, 90))
    worksheet(book, "筛除规则", ("规则或统计", "说明", "命中份数", "首项计数"), [
        ("整行筛选", "每条规则从原始回答重新计算。旧版清洗名单只参与结果对照。", int(removed.sum()), int(removed.sum())),
        ("保留的样本", "含局部存疑的答卷仍可使用。日常不出校的成套零值及单独的睡眠异常不触发整行排除。", int((~removed).sum()), None),
        ("相比旧版新增剔除", "原 Clean_Final 保留、本轮排除。", int((removed & old.eq(1)).sum()), None),
        ("相比旧版恢复保留", "原 Clean_Final 排除、本轮保留。", int((~removed & old.eq(0)).sum()), None),
        ("相比上一版新增剔除", "旧规则本来保留、逐卷核查后整行排除。", int((removed & ~prior60).sum()), None),
        ("仍保留待复核", "至少一项强提示仍待确认，样本仍可使用。", int(pending.sum()), None),
        *((rule, definition, int(checks[rule].sum()), int(first.eq(rule).sum()))
          for rule, definition in (ROW_RULES | PATH_RULES).items()),
        ("费用待核的口径", "对具名休闲地点，步行而自报单程费用达到15元、公交或地铁达到50元，用作人工复核提示。这是检查口径，须和其他题组证据共同用于整卷筛查。", None, None),
        ("出校矛盾计数", "不适用且有校外份额和实际正值或至少两项实际值为正。出校方式有效、份额为0且实际活动时间和路程时间都为正也计一类。", None, None),
        ("同项数值来源", "日常为 Q17、18、20、21。休闲为 Q44、46、48、49、50、51。类别为 Q19、42、43、47。", None, None),
        ("广泛的实际正值重复", "至少3个实际时间或费用矩阵填相同正值（每个矩阵内比较），包括休闲单程时长，同时至少3个类别矩阵也同项。", None, None),
        ("复现命令", "python experiment/scripts/reclean_survey.py --row-cleaned", None, None),
    ], widths=(53, 112, 15, 15), wrap=(2,))
    save_workbook(book, path)
    print(f"原始 {len(base):,} 份，整行排除 {removed.sum():,} 份，保留 {len(joined):,} 份。")
    print(f"相比旧版新增排除 {(removed & old.eq(1)).sum():,} 份，恢复保留 {(~removed & old.eq(0)).sum():,} 份。")
    print(path)
    return pending, kept_changes


def write_assessment(path, metadata, normalized, base, numeric, audit, checks, evidence, pending,
                     decisions, place_reviews, model_masks):
    removed = checks.any(axis=1)
    prior53 = checks[list(ROW_RULES)[:7]].any(axis=1)
    prior60 = checks[list(ROW_RULES)].any(axis=1)
    old = pd.read_csv(FOLDS).set_index("respondent_id")["Clean_Final保留"].reindex(base.index).eq(0)
    missing = normalized.map(MISSING.get)
    cohorts = {
        "全量原始": base, "旧版": base.loc[~old], "此前整行版": base.loc[~prior53],
        "逐卷复核前": base.loc[~prior60], "最终版": base.loc[~removed],
    }
    targets = {}
    for name, frame in cohorts.items():
        targets[name] = {f: without_free_text(frame[f]).value_counts().to_dict() for f in TARGETS.values()}
    conditions = {
        "不足120秒": evidence["用时秒"].lt(120), "不足180秒": evidence["用时秒"].lt(180),
        "单日极短睡眠": evidence["双日睡眠极短天数"].eq(1),
        "四类出校矛盾": evidence["出校矛盾活动数"].eq(4),
        "三类及以上出校矛盾": evidence["出校矛盾活动数"].ge(3),
        "至少一天日程下限大于24小时": evidence["日程下限最大小时"].gt(24),
        "跨档至少两组整组触顶": evidence["跨档时长费用整组触顶数"].ge(2),
        "正份额且两项时间为零至少3类": evidence["校外份额为正且两项时间均零的活动数"].ge(3),
    }
    with threadpool_limits(limits=1):
        scores, fold_scores, _, _, flags, original_mask = evaluate(
            metadata, normalized, base, numeric, audit, row_removed=removed, final_masks=model_masks,
        )
    batch_audit = json.loads((ROOT / "data" / "city" / "audit.json").read_text(encoding="utf-8"))
    expected = {BATCH_TABLES[name] + ".xlsx": hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in registered_sources().items()}
    if set(expected) != set(batch_audit["batches"]) or any(
        batch_audit["input_sha256"].get(name) != digest for name, digest in expected.items()
    ):
        raise ValueError("批次核查对应旧原件，请先重新运行 prepare_model_inputs.py。")
    matched_ids = pd.Index(batch_audit["history_isolated_respondent_ids"])
    if not matched_ids.is_unique or not matched_ids.isin(base.index).all():
        raise ValueError("批次核查的历史匹配问卷序号有误。")
    result = {
        "rows_by_cohort": {name: len(frame) for name, frame in cohorts.items()},
        "sha256_source": hashlib.sha256(RAW_SURVEY.read_bytes()).hexdigest(),
        "rows_removed": int(removed.sum()), "rows_review": int(pending.sum()),
        "new_vs_53": base.index[removed & ~prior53].tolist(),
        "new_vs_60": base.index[removed & ~prior60].tolist(),
        "new_vs_old": int((removed & ~old).sum()), "restored_vs_old": int((~removed & old).sum()),
        "common_vs_old": int((removed & old).sum()),
        "rules": [
            (name, definition, int(checks[name].sum()), int(checks.loc[removed].idxmax(axis=1).eq(name).sum()))
            for name, definition in (ROW_RULES | PATH_RULES).items()
        ],
        "audit_indicators": {name: [int(mask.sum()), int((mask & ~removed).sum())] for name, mask in conditions.items()},
        "audit_events": {rule: [int(len(audit.ids[rule])), int(hits)] for rule, hits in audit.counts.items()},
        "masked_by_reason": Counter(definition[0] for definition in decisions.values()),
        "masked_cells": len(decisions), "masked_people": len({rid for rid, _ in decisions}),
        "metadata_fields": len(metadata), "numeric_fields": len(numeric),
        "missing_raw": {status: int(missing.eq(status).sum().sum()) for status in MISSING.values()},
        "missing_kept": {status: int(missing.loc[~removed].eq(status).sum().sum()) for status in MISSING.values()},
        "zeros_raw": int(base[numeric].eq(0).sum().sum()),
        "zeros_kept": int(base.loc[~removed, numeric].eq(0).sum().sum()),
        "raw_cells": int(len(base) * len(metadata)),
        "duplicate_response_rows": int(base.drop(columns=["submitted_at", "duration_value"]).duplicated(keep=False).sum()),
        "place_statuses": Counter(row[4] for row in place_reviews),
        "reviewed_place_rows": len(place_reviews),
        "old_time_candidates": [row[5:] for row in audit.rows if row[1] == "历史单位换算候选"],
        "duration_q": base["duration_value"].quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
        "department_count": {name: int(frame["department"].nunique()) for name, frame in cohorts.items()},
        "targets": targets,
        "batch_input_overlap": [len(matched_ids), int((~removed).loc[matched_ids].sum())],
        "prediction_scores": scores,
        "fold_scores": fold_scores,
        "validation_original_flags": flags,
        "validation_original_masked_people": len({rid for rid, _ in original_mask}),
        "validation_final_masks": sum(1 for rid, _ in model_masks if not removed.at[rid]),
        "model_fit_outcome": "逐题折外正确率。清洗筛除只作用于各训练折，所有策略使用同一组验证学生。",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


def model_data(metadata, normalized, base, numeric, audit):
    batch_headers, _ = read_batch(DEFAULT_BATCH)
    source_headers = set(batch_headers).difference(EXCLUDED_HEADERS)
    features = metadata.index[metadata["原始表头"].isin(source_headers)].tolist()
    allowed = set(features)
    if len(features) != 51 or allowed.intersection(TARGETS.values()):
        raise ValueError("敏感性验证须使用已知的 51 项批次输入。")
    retained = base[features].copy()
    categorical = [f for f in features if f not in numeric]
    for field in categorical:
        if field != "residence":
            retained[field] = without_free_text(retained[field])
        retained[field] = retained[field].astype(object).where(retained[field].notna(), np.nan)
    flags = {}
    for field in features:
        for token, reason in MISSING.items():
            flag = normalized[field].eq(token)
            if flag.any():
                flags[f"{field}__{reason}"] = flag.astype(int)
    for (name, fields), ids in audit.model_flags.items():
        if set(fields) <= allowed:
            flags[name] = base.index.isin(ids) | flags.get(name, False)
    marked = retained.join(pd.DataFrame(flags, index=base.index).astype(int))
    masked = marked.copy()
    usable_masks = {(rid, f) for rid, fields, cleared in audit.clear_events
                    if set(fields) <= allowed for f in cleared}
    for rid, field in usable_masks:
        masked.at[rid, field] = np.nan
    return (retained, marked, masked), categorical, flags, usable_masks


def evaluate(metadata, normalized, base, numeric, audit, row_removed=None, final_masks=()):
    datasets, categorical, flags, masks = model_data(metadata, normalized, base, numeric, audit)
    fold_register = pd.read_csv(FOLDS).set_index("respondent_id").reindex(base.index)
    fit_all = np.ones(len(base), dtype=bool)
    scenarios = [(name, data, fit_all) for name, data in zip(STRATEGIES, datasets)]
    if row_removed is not None:
        directional = datasets[0].copy()
        for rid, field in final_masks:
            if field in directional:
                directional.at[rid, field] = np.nan
        scenarios.extend([
            ("旧版128份筛除", datasets[0], fold_register["Clean_Final保留"].eq(1).to_numpy()),
            ("最终版仅整行筛除", datasets[0], ~row_removed.to_numpy()),
            ("最终版整行筛除及审定单格", directional, ~row_removed.to_numpy()),
        ])
    groups = base["department"].fillna("院系缺失")
    seven = fold_register["测试折"]
    if seven.isna().any() or seven.nunique() != 7:
        raise ValueError("结构化七折须覆盖全量答卷，且恰有七折。")
    splits = {
        "按学生随机五折": list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(base)),
        "按院系留出五折": list(GroupKFold(n_splits=5).split(base, groups=groups)),
        "结构化七折": [(np.flatnonzero(seven.ne(f)), np.flatnonzero(seven.eq(f))) for f in sorted(seven.unique())],
    }
    split_rows = pd.DataFrame(index=base.index)
    split_rows["旧版保留标记"] = fold_register["Clean_Final保留"]
    split_rows["旧版删除原因"] = fold_register["删除原因"]
    labels = pd.DataFrame({q: without_free_text(base[f]) for q, f in zip(("Q38", "Q39", "Q40"), TARGETS.values())})
    if labels.isna().any().any():
        raise ValueError("历史 Q38–Q40 答案缺失。")
    truth = labels.to_numpy(dtype=object)
    affected = base.index.isin({rid for rid, _ in masks})
    aggregate = []
    fold_summary = []
    predictions = []
    for split_name, folds in splits.items():
        oof = np.empty((len(scenarios), len(base), 3), dtype=object)
        test_folds = np.zeros(len(base), dtype=int)
        for fold, (train, test) in enumerate(folds, 1):
            if (test_folds[test] != 0).any() or np.intersect1d(train, test).size:
                raise ValueError(f"分折有重叠：{split_name} / {fold}")
            if split_name == "按院系留出五折" and set(groups.iloc[train]).intersection(groups.iloc[test]):
                raise ValueError(f"同一院系同时出现在训练与验证：{fold}")
            test_folds[test] = fold
            for i, (_, data, fit_mask) in enumerate(scenarios):
                eligible = train[fit_mask[train]]
                number_cols = [f for f in data.columns if f not in categorical]
                prep = ColumnTransformer([
                    ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="【缺失】"),
                                          OneHotEncoder(handle_unknown="ignore", min_frequency=5)), categorical),
                    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), number_cols),
                ])
                x_train = prep.fit_transform(data.iloc[eligible])
                x_test = prep.transform(data.iloc[test])
                for j in range(3):
                    model = LogisticRegression(C=0.3, max_iter=1200, solver="lbfgs")
                    oof[i, test, j] = model.fit(x_train, truth[eligible, j]).predict(x_test)
        if (test_folds == 0).any():
            raise ValueError(f"分折未覆盖全量答卷：{split_name}")
        split_rows[split_name] = test_folds
        correct = oof == truth
        for i, (strategy, _, _) in enumerate(scenarios):
            cohorts = [("全体", fit_all), ("留空影响的同一组学生", affected)]
            if row_removed is not None:
                cohorts.append(("最终版保留学生", ~row_removed.to_numpy()))
            for subset, chosen in cohorts:
                observed = correct[i, chosen]
                kept = correct[0, chosen]
                total = observed.size
                aggregate.append((split_name, subset, strategy, int(chosen.sum()), total, int(observed.sum()),
                                  float(observed.mean()), float(100 * (observed.mean() - kept.mean())),
                                  *map(float, observed.mean(axis=0)),
                                  int((observed & ~kept).sum()), int((~observed & kept).sum())))
            for fold in range(1, len(folds) + 1):
                observed = correct[i, test_folds == fold]
                fold_summary.append((split_name, fold, strategy, len(observed), int(observed.sum()),
                                     float(observed.mean()), *map(float, observed.mean(axis=0))))
        for idx, rid in enumerate(base.index):
            for j, question in enumerate(labels.columns):
                predictions.append((int(rid), split_name, int(test_folds[idx]), question, truth[idx, j],
                                    *oof[:, idx, j], int(affected[idx])))
    return aggregate, fold_summary, split_rows, predictions, len(flags), masks


def scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def worksheet(book, title, headers, records, *, widths=None, freeze="B2", rates=(), wrap=(), body_height=35):
    sheet = book.create_sheet(title)
    sheet.append(list(headers))
    for row_number, cells in enumerate(records, 2):
        values = [scalar(v) for v in cells]
        sheet.append(values)
        for column, value in enumerate(values, 1):
            if isinstance(value, str) and value.startswith("="):
                sheet.cell(row_number, column).data_type = "s"
    sheet.freeze_panes = freeze
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    sheet.row_dimensions[1].height = 33
    for cell in sheet[1]:
        cell.fill = PatternFill("solid", fgColor="194762")
        cell.font = Font(name="Microsoft YaHei", color="FFFFFF", bold=True)
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for i, header in enumerate(headers, 1):
        width = widths[i - 1] if widths and i <= len(widths) else min(38, max(13, 2 * len(header) + 2))
        sheet.column_dimensions[get_column_letter(i)].width = width
    for column in rates:
        for cells in sheet.iter_cols(min_col=column, max_col=column, min_row=2):
            for cell in cells:
                cell.number_format = "0.00%"
    if wrap:
        for line in sheet.iter_rows(min_row=2):
            for i in wrap:
                line[i - 1].alignment = Alignment(vertical="center", wrap_text=True)
            sheet.row_dimensions[line[0].row].height = body_height
    return sheet


def write_workbook(path, metadata, raw, normalized, base, numeric, audit, masked, research, straight, place_reviews, validation):
    aggregate, fold_summary, splits, predictions, flag_count, model_masks = validation
    book = Workbook()
    book.remove(book.active)
    reasons = normalized.map(MISSING.get)
    zero_count = int(base[numeric].eq(0).sum().sum())
    flagged = set().union(*audit.ids.values())
    unit_candidates = [record for record in audit.rows if record[1] == "历史单位换算候选"]
    description = [
        ("原始范围", f"原始问卷 {len(raw):,} 人、{len(metadata)} 列，序号唯一。两份数据工作表均保留全量答卷。"),
        ("建议先看", "日常研究用「保留原值」配合「逐人质检」筛查。按题意屏蔽存疑回答的敏感性分析用「存疑留空」。"),
        ("按原题追溯", "「字段字典」关联中文列名、程序字段名和 Excel 列号。「逐项核查」保留原始回答及处理依据。"),
        ("保留原值", "统一文本转义、日期和数值类型。新增 Q38–Q40 研究地点和核查状态。保留目的地原始选项与自填附注。"),
        ("存疑留空", f"屏蔽 {len(audit.mask):,} 个字段，涉及 {len({rid for rid, _ in audit.mask}):,} 份答卷。两表原有数值零均保留。"),
        ("缺失与零", f"原始空白 {int(reasons.eq('原始空白').sum().sum()):,} 格，问卷跳过 {int(reasons.eq('问卷跳过').sum().sum()):,} 格，没有相关信息 {int(reasons.eq('没有相关信息').sum().sum()):,} 格，数值零 {zero_count:,} 格。"),
        ("逐人质量标记", f"{len(flagged):,} 份命中至少一个核查规则，含可能真实的短行程、相同选项和偏好差异。标记用于复核。"),
        ("优先复核", "少于 120 秒，或少于 180 秒且至少 3 个同项题组，或至少 6 个同项题组。它是本轮复核顺序。"),
        ("连续同项", "对 Q10、11、17–21 及指定休闲矩阵题逐组核查。全零或包含不适用的题组不计入同项。"),
        ("交通冲突", "留空方案屏蔽交通不适用后相应正值。实际超过可接受上限、比例合计偏离 100% 等保留原答。"),
        ("地点与赛题标签", f"逐条整理 Q38–Q41 的 {len(place_reviews):,} 条自填答案。别名写入研究地点；三档赛题标签和原档位沿用原问卷。"),
        ("地点的尺度", "商场、餐馆、校医院等保留具体名称。单填「无」单列为未给出常去地点，后续答案保留。"),
        ("时长单位", f"有 {len(unit_candidates)} 个历史乘 60 建议逐格匹配到原表，作为存疑记录保留。当前没有足够证据把任何值改成小时折算值。"),
        ("单位来源", "课件确认 Q48 同类休闲单程时长以分钟计，外卖单价用元、送达时限用分钟。日常单程及活动时长按字段字典列为推定。"),
        ("单位截图", "archive/2026-11-30/课程资料/survey_leisure.png、survey_delivery.png，课件示例题号与原导出存在差异，以题意对照。"),
        ("折外验证", "三种处理采用同一多分类逻辑回归配置，预测 Q38、Q39、Q40。编码、填补和缩放仅在各自训练折拟合。"),
        ("验证输入", f"使用正式批次已知的 51 项输入，加标记和留空方案另用 {flag_count} 个可由这些字段推导的标记。批次原件仅用于确定字段。"),
        ("留空影响组", f"验证模型的 51 项输入中，{len(model_masks):,} 格被屏蔽，涉及 {len({rid for rid, _ in model_masks}):,} 人。三种策略用同一组人比较。"),
        ("验证切分", f"随机五折种子为 {SEED}，院系五折按整个院系留出，结构化七折的 1–7 对应原 fold00–fold06。三种切分都覆盖 2,633 人。"),
        ("验证适用范围", "验证比较历史问卷上的清洗敏感性。作答时间、休闲追问和研究地点别名不进入预测输入。"),
        ("复现入口", "在 experiment 目录执行 python scripts/reclean_survey.py。"),
    ]
    for source in (RAW_SURVEY, DICTIONARY, PRIOR, FOLDS, PLACES, DEFAULT_BATCH):
        description.append((f"来源 {source.name}", f"{source.relative_to(ROOT).as_posix()}  SHA-256 {hashlib.sha256(source.read_bytes()).hexdigest()}"))
    worksheet(book, "使用说明", ("项目", "说明"), description, widths=(28, 128), wrap=(2,))
    field_names = metadata["中文含义"].to_dict()
    research_names = [label for band in ("近档", "中档", "远档") for label in (band + "研究地点", band + "地点状态")]
    headers = ("序号", "原表行", *[field_names[f] for f in base], *research_names)
    excel_row = dict(zip(base.index, range(2, len(base) + 2)))
    for title, dataset in (("保留原值", base), ("存疑留空", masked)):
        joined = dataset.join(research)
        worksheet(book, title, headers, ((rid, excel_row[rid], *values) for rid, *values in joined.itertuples()), freeze="C2")

    quality = splits.copy()
    quality.insert(0, "原表行", range(2, len(base) + 2))
    quality["答题用时（秒）"] = base["duration_value"]
    quality["同项题组数"] = pd.Series(straight)
    quality["优先复核"] = np.where(
        base["duration_value"].lt(120) | (base["duration_value"].lt(180) & quality["同项题组数"].ge(3))
        | quality["同项题组数"].ge(6), "是", "否")
    for rule, ids in audit.ids.items():
        quality[rule] = quality.index.isin(ids).astype(int)
    masked_count = Counter(rid for rid, _ in audit.mask)
    quality["留空单元格数"] = [masked_count[rid] for rid in quality.index]
    worksheet(book, "逐人质检", ("序号", *quality.columns), quality.itertuples(), freeze="C2")
    worksheet(book, "规则统计", ("核查规则", "涉及份数", "核查记录数", "留空格数（本规则内去重）"),
              ((rule, len(audit.ids[rule]), audit.counts[rule], len(audit.masks_by_rule[rule]))
               for rule in audit.counts), widths=(40, 14, 16, 27))
    worksheet(book, "逐项核查", ("序号", "原表行", "核查规则", "字段", "原始答复", "留空方案屏蔽字段", "历史换算建议", "说明"),
              ((rid, excel_row[rid], *details) for rid, *details in sorted(audit.rows, key=lambda r: (excel_row[r[0]], r[1], r[2]))),
              widths=(12, 12, 35, 52, 52, 52, 20, 82), freeze="C2")
    worksheet(book, "自填地点核查", ("序号", "原表行", "题号", "原始选项及文本", "研究位置", "核查状态", "关联地点", "标准地点的原档"),
              ((rid, excel_row[rid], *details) for rid, *details in place_reviews),
              widths=(12, 12, 10, 49, 34, 37, 52, 20), freeze="D2")
    missing_cells = ((base.index[i], base.columns[j]) for i, j in zip(*np.nonzero(reasons.notna().to_numpy())))
    worksheet(book, "缺失明细", ("序号", "原表行", "字段", "原 Excel 列", "原表状态", "原始值"),
              ((rid, excel_row[rid], field, metadata.at[field, "原Excel列号"], reasons.at[rid, field], raw.at[rid, field])
               for rid, field in missing_cells),
              widths=(12, 12, 38, 16, 22, 25))
    units = audit_units(metadata)
    worksheet(book, "字段字典", ("字段", "中文列名", "原 Excel 列", "原始表头", "数据类型", "单位和依据",
                               "原始空白", "问卷跳过", "没有相关信息", "数值零", "存疑留空格数"),
              ((f, row["中文含义"], row["原Excel列号"], row["原始表头"], row["数据类型"], units[f],
                *((reasons[f].eq(status).sum() for status in MISSING.values()) if f in raw else (0, 0, 0)),
                int(base[f].eq(0).sum()) if f in numeric else 0,
                sum(masked_field == f for _, masked_field in audit.mask)) for f, row in metadata.iterrows()),
              widths=(38, 46, 14, 68, 16, 46, 14, 14, 18, 14, 16))
    worksheet(book, "验证汇总", ("分组", "比较人群", "策略", "人数", "子题数", "答对数", "总体正确率",
                                "较保留原值变化（百分点）", "Q38 正确率", "Q39 正确率", "Q40 正确率", "多答对", "多答错"),
              aggregate, widths=(22, 27, 16, 12, 12, 12, 18, 27, 17, 17, 17, 13, 13), rates=(7, 9, 10, 11))
    worksheet(book, "各折验证", ("分组", "折号", "策略", "验证人数", "答对数", "总体正确率", "Q38 正确率",
                                "Q39 正确率", "Q40 正确率"), fold_summary, rates=(6, 7, 8, 9))
    worksheet(book, "折外预测", ("序号", "分组", "折号", "题号", "真实答案", *STRATEGIES, "留空影响组"),
              predictions, widths=(12, 22, 10, 10, 24, 24, 24, 24, 14))
    save_workbook(book, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--row-cleaned", action="store_true", help="交付重新筛除低质量整行后的答卷表。")
    parser.add_argument("--assessment", type=Path, help="同时保存最终版质量统计和同折预测对照。")
    args = parser.parse_args()
    output = args.output or (ROW_OUTPUT if args.row_cleaned else OUTPUT)
    protected = {RAW_SURVEY, PRIOR, PRIOR.with_name("Clean_Final.xlsx"), DICTIONARY, FOLDS, PLACES, DEFAULT_BATCH}
    if output.suffix.lower() != ".xlsx" or output.resolve() in protected:
        parser.error("输出须为新的 .xlsx 工作文件。")
    if args.assessment and (not args.row_cleaned or args.assessment.suffix.lower() != ".json"):
        parser.error("--assessment 须与 --row-cleaned 同用，并指定 JSON 输出。")
    metadata, raw, normalized, base, numeric = read_survey()
    audit, masked, research, straight, place_reviews = clean(raw, normalized, base, numeric)
    if base.isin(list(MISSING)).any().any() or not base[numeric].eq(0).equals(masked[numeric].eq(0)):
        raise ValueError("清洗结果混入了缺失占位文本，或改变了原始数值零。")
    if args.row_cleaned:
        checks, evidence = screen_survey_responses(base, metadata)
        paths = review_answer_paths(base, research, evidence, ACTIVITIES, DAILY, LEISURE, TARGETS.values(), option)
        checks = checks.join(paths.checks)
        revised, decisions, model_masks = adjudicate_cells(base, audit)
        if not base[numeric].eq(0).equals(revised[numeric].eq(0)):
            raise ValueError("最终版逐格处理改变了原始数值零。")
        pending, kept_changes = write_row_cleaned(
            output, metadata, normalized, base, revised, research, audit, decisions, place_reviews, checks, evidence, paths,
        )
        if args.assessment:
            write_assessment(args.assessment, metadata, normalized, base, numeric, audit, checks, evidence, pending,
                             kept_changes, place_reviews, model_masks)
        return
    print(f"已清查 {len(raw):,} 份答卷，留空方案涉及 {len(audit.mask):,} 格。开始折外对照。", flush=True)
    with threadpool_limits(limits=1):
        validation = evaluate(metadata, normalized, base, numeric, audit)
    print("已完成三种分组的折外验证。正在写入工作簿。", flush=True)
    write_workbook(output, metadata, raw, normalized, base, numeric, audit, masked, research, straight, place_reviews, validation)
    print(output)


if __name__ == "__main__":
    main()
