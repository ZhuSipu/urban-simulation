"""Compare dependent answers within each respondent's original questionnaire."""

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd


PATH_RULES = {
    "三类日常出校冲突叠加多档交通费异常": "至少三类日常出校题相互矛盾，同时至少两个具名休闲地点的交通方式与自报单程费用明显不相称。",
    "快速作答叠加行程时间费用互证异常": "少于180秒，且至少两个具名休闲地点存在方式与费用疑点、三处实际均超出自报时间和费用上限。另一种命中情形为三处均有费用疑点、日常至少三项单程顶格60分，且休闲三处单程和费用分别高度接近。",
    "日程下限过高叠加多档交通费异常": "至少一天六种活动的时间档下限合计达到30小时，且至少两处具名休闲地点的交通方式与单程费用有疑点，至少两处单程达到60分钟。",
    "三个实际单程均顶格且日常有独立异常": "三个具名休闲地点的实际单程一律240分，同时多处费用反常并有日常整组顶格，或三处容忍时长也顶格且日常记录出现可核查的重复或矛盾。",
    "三档单程均不超过6分且日常有多处矛盾": "选了三处具名地点，三处实际单程都在0到6分钟，至少两处步行或骑行单程费用达15元，同时至少两种日常活动出现出校矛盾。",
}

ACTIVITY_LABELS = ("购物", "就医", "自习", "锻炼")
DISTANCE_LABELS = ("近档", "中档", "远档")


@dataclass
class AnswerPaths:
    checks: pd.DataFrame
    evidence: pd.DataFrame
    review: pd.Series
    daily: dict
    leisure: dict

    def describe(self, rid):
        daily_segments = []
        for label, activity in self.daily.items():
            row = activity.loc[rid]
            notes = []
            if row["路径矛盾"]:
                notes.append("占比、方式与两类时长相互矛盾")
            if row["份额正而两种时间零"]:
                notes.append("报告出校但两种时长均为零")
            if row["份额零但路程接近上界"]:
                notes.append("占比为零且实际路程达到55分钟")
            if row["乘车人数待核"]:
                notes.append("打车人数待核")
            daily_segments.append(
                f"{label} {row['份额']}%／{row['方式']}／活动{row['活动']}分／单程{row['实际']}分"
                + (f"〔{'、'.join(notes)}〕" if notes else "")
            )
        leisure_segments = []
        for label, destination in self.leisure.items():
            row = destination.loc[rid]
            notes = []
            if row["首选"]:
                notes.append("Q41首选")
            if row["费用待核"]:
                notes.append("方式与费用待核")
            if row["首选无出行"]:
                notes.append("首选的原文表示无出行")
            if row["无出行仍有实际回答"]:
                notes.append("无出行但填写实际时长或费用")
            if row["具名零时长有费用"]:
                notes.append("具名两项时长为零且有费用")
            if row["乘车人数待核"]:
                notes.append("打车人数待核")
            leisure_segments.append(
                f"{label} {row['地点']}／{row['方式']}／活动{row['活动']}分／单程{row['实际']}分"
                f"（可接受{row['限时']}）／费用{row['费用']:g}元（可接受{row['限费']:g}）"
                + (f"〔{'、'.join(notes)}〕" if notes else "")
            )
        return " | ".join(daily_segments), " | ".join(leisure_segments)


def needs_taxi_count_review(value):
    value = unicodedata.normalize("NFKC", str(value)).strip()
    if not value.startswith("打车"):
        return False
    # The questionnaire asks for a definite passenger count. Ranges and
    # comments remain available in the original response for person-level review.
    return re.fullmatch(r"打车[〖【]\s*[1-6]\s*(?:人|位)?\s*[〗】]", value) is None


def review_answer_paths(base, research, prior_evidence, activities, daily_prefixes, leisure_prefixes, targets, mode_label):
    daily = {}
    for label, key, p in zip(ACTIVITY_LABELS, activities, daily_prefixes):
        share = base[key + "_offcampus_pct"]
        mode = base[p + "mode"].map(mode_label)
        active_mode = base[p + "mode"].notna() & mode.ne("不适用")
        act, travel, tolerance = [base[p + s] for s in ("activity_time", "travel_time", "max_travel_time")]
        actual = base[[f for f in (p + "activity_time", p + "travel_time", p + "spend") if f in base]].gt(0)
        daily[label] = pd.DataFrame({
            "份额": share, "方式": base[p + "mode"], "活动": act, "实际": travel, "限时": tolerance,
            "路径矛盾": (mode.eq("不适用") & ((share.gt(0) & actual.any(axis=1)) | actual.sum(axis=1).ge(2)))
            | (active_mode & share.eq(0) & act.gt(0) & travel.gt(0)),
            "份额正而两种时间零": share.gt(0) & act.eq(0) & travel.eq(0),
            "份额零但路程接近上界": active_mode & share.eq(0) & travel.ge(55),
            "乘车人数待核": base[p + "mode"].map(needs_taxi_count_review),
        })
    leisure = {}
    for letter, label, p, target in zip("ABC", DISTANCE_LABELS, leisure_prefixes, targets):
        dest = base[target]
        named = dest.notna() & dest.map(mode_label).ne("其他")
        mode = base[p + "mode"].map(mode_label)
        act, travel, tolerance, cost, cost_limit = [
            base[p + s] for s in ("activity_time", "travel_time", "max_travel_time", "travel_cost", "max_travel_cost")
        ]
        chosen = base["leisure_choice"].eq("地点" + letter)
        no_trip = research[p + "place_status"].eq("明确无出行")
        fare_review = (mode.eq("步行") & cost.ge(15)) | (mode.isin(("地铁", "公交车")) & cost.ge(50))
        leisure[label] = pd.DataFrame({
            "地点": dest, "方式": base[p + "mode"], "活动": act, "实际": travel, "限时": tolerance,
            "费用": cost, "限费": cost_limit, "具名": named, "首选": chosen,
            "费用待核": named & fare_review,
            "主动交通高费用": named & mode.isin(("步行", "自行车", "电动车")) & cost.ge(15),
            "首选无出行": chosen & no_trip,
            "具名零时长有费用": named & act.eq(0) & travel.eq(0) & cost.gt(0),
            "无出行仍有实际回答": no_trip & (act.gt(0) | travel.gt(0) | cost.gt(0)),
            "乘车人数待核": base[p + "mode"].map(needs_taxi_count_review),
        })

    def matrix(walk, field):
        return pd.DataFrame({label: answers[field] for label, answers in walk.items()})

    def tally(walk, field):
        return matrix(walk, field).sum(axis=1)

    links = pd.DataFrame({
        "日常题链矛盾数": tally(daily, "路径矛盾"),
        "具名交通费用疑点数": tally(leisure, "费用待核"),
        "具名零时长有费用数": tally(leisure, "具名零时长有费用"),
        "首选指向无出行数": tally(leisure, "首选无出行"),
        "明确无出行但有实际回答数": tally(leisure, "无出行仍有实际回答"),
        "乘车人数待核数": tally(daily, "乘车人数待核") + tally(leisure, "乘车人数待核"),
    })
    daily_time = matrix(daily, "实际")
    daily_lim = matrix(daily, "限时")
    leisure_time = matrix(leisure, "实际")
    leisure_lim = matrix(leisure, "限时")
    leisure_act = matrix(leisure, "活动")
    fare = matrix(leisure, "费用")
    fare_lim = matrix(leisure, "限费")
    links["日常路程近或达到上界数"] = daily_time.ge(55).sum(axis=1)
    links["三档实际时长均触顶"] = leisure_time.eq(240).all(axis=1)

    hard_daily = links["日常题链矛盾数"]
    fare_conflicts = links["具名交通费用疑点数"]
    duration = prior_evidence["用时秒"]
    all_named = tally(leisure, "具名").eq(3)
    actual_caps = links["三档实际时长均触顶"]
    complete_daily_cap = daily_time.eq(60).all(axis=1) | daily_lim.eq(60).all(axis=1)
    checks = pd.DataFrame({
        "三类日常出校冲突叠加多档交通费异常": hard_daily.ge(3) & fare_conflicts.ge(2),
        "快速作答叠加行程时间费用互证异常": duration.lt(180) & (
            (fare_conflicts.ge(2) & leisure_time.gt(leisure_lim).all(axis=1) & fare.gt(fare_lim).all(axis=1))
            | (fare_conflicts.eq(3) & daily_time.eq(60).sum(axis=1).ge(3)
               & (leisure_time.max(axis=1) - leisure_time.min(axis=1)).le(10)
               & (fare.max(axis=1) - fare.min(axis=1)).le(10))
        ),
        "日程下限过高叠加多档交通费异常": prior_evidence["日程下限最大小时"].ge(30) & fare_conflicts.ge(2)
        & leisure_time.ge(60).sum(axis=1).ge(2),
        "三个实际单程均顶格且日常有独立异常": actual_caps & all_named & (
            (fare_conflicts.ge(2) & complete_daily_cap)
            | (leisure_lim.eq(240).all(axis=1) & (
                (hard_daily.ge(1) & leisure_act.nunique(axis=1).eq(1) & leisure_act.gt(0).all(axis=1))
                | (tally(daily, "份额零但路程接近上界").ge(2) & daily_time.ge(55).sum(axis=1).ge(3))
            ))
        ),
        "三档单程均不超过6分且日常有多处矛盾": hard_daily.ge(2) & all_named & leisure_time.le(6).all(axis=1)
        & tally(leisure, "主动交通高费用").ge(2),
    }, index=base.index)
    review = (
        fare_conflicts.ge(2) | links["具名零时长有费用数"].ge(2)
        | links["明确无出行但有实际回答数"].ge(2) | links["首选指向无出行数"].gt(0)
        | (actual_caps & all_named)
    )
    return AnswerPaths(checks, links, review, daily, leisure)
