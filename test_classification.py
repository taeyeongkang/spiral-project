
import pandas as pd
from collections import Counter
from unittest.mock import patch

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas


# 공통 준비
df_raw, load_info = load_data(file_path)
df_checked, quality_report, _ = check_quality(df_raw)

if quality_report["status"] == "FAIL":
    raise SystemExit("원본 품질검사 실패")

pivot, _, _ = analyze_industry(df_checked, "CS100010")

QUARTERS = ["20251", "20252", "20253", "20254"]
results = {}


def expect_error(function, message):
    try:
        function()
    except ValueError as e:
        return message in str(e)
    return False


# ==========================================
# 시험 1. 정상 가상 사례 12유형
# ==========================================

changes = {
    "증가": [100, 102, 103, 105],
    "감소": [100, 98, 97, 95],
    "동일": [100, 103, 102, 100]
}

activities = {
    "개·폐업 모두": (3, 4),
    "개업만": (3, 0),
    "폐업만": (0, 4),
    "활동 없음": (0, 0)
}

rows = []
expected = {}

for change, stores in changes.items():
    for activity, (opening, closing) in activities.items():
        area = f"TEST{len(rows) + 1:02d}"

        rows.append({
            "trdar_cd": area,
            "status": "complete",
            "change_type": change,
            **{
                f"stores_Q{i}": value
                for i, value in enumerate(stores, 1)
            },
            "openings_Q2_Q4": opening,
            "closings_Q2_Q4": closing
        })

        expected[area] = f"{change} × {activity}"

# 중간 변동도 없는 동일·무활동 사례
rows.append({
    "trdar_cd": "STATIC",
    "status": "complete",
    "change_type": "동일",
    **{f"stores_Q{i}": 20 for i in range(1, 5)},
    "openings_Q2_Q4": 0,
    "closings_Q2_Q4": 0
})

# Q3 누락으로 보류되는 사례
rows.append({
    "trdar_cd": "PENDING",
    "status": "pending",
    "change_type": pd.NA,
    "stores_Q1": 10,
    "stores_Q2": 12,
    "stores_Q3": pd.NA,
    "stores_Q4": 10,
    "openings_Q2_Q4": pd.NA,
    "closings_Q2_Q4": pd.NA
})

sample = pd.DataFrame(rows).set_index("trdar_cd")
sample_result, sample_report = classify_areas(sample)

results["정상 가상 사례"] = (
    all(
        sample_result.loc[area, "combined_type"] == label
        for area, label in expected.items()
    )
    and sample_report["complete_areas"] == 13
    and sample_report["pending_areas"] == 1
    and sample_result.loc["STATIC", "intermediate_change"] == False
    and pd.isna(sample_result.loc["PENDING", "combined_type"])
    and sample_report["status"] == "PASS"
)


# ==========================================
# 시험 2. 증감 유형 오분류 주입
# ==========================================

complete_areas = pivot.index[
    pivot["status"] == "complete"
]

target = complete_areas[0]

bad_change = pivot.copy()
original = bad_change.loc[target, "change_type"]

bad_change.loc[target, "change_type"] = (
    "감소" if original != "감소" else "증가"
)

results["증감 유형 오분류"] = expect_error(
    lambda: classify_areas(bad_change),
    "증감 유형과 실제 점포 수 불일치"
)


# ==========================================
# 시험 3. 보류 상권 오분류 주입
# ==========================================

pending_areas = pivot.index[
    pivot["status"] == "pending"
]

pending_target = pending_areas[0]

bad_pending = pivot.copy()
bad_pending.loc[pending_target, "change_type"] = "동일"

results["보류 상권 오분류"] = expect_error(
    lambda: classify_areas(bad_pending),
    "보류 상권에 증감 유형이 지정됨"
)


# ==========================================
# 시험 4. 유형별 집계 수치 불일치
# ==========================================

original_value_counts = pd.Series.value_counts

def wrong_value_counts(series, *args, **kwargs):
    counts = original_value_counts(
        series, *args, **kwargs
    )

    if series.name == "combined_type" and not counts.empty:
        counts = counts.copy()
        counts.iloc[0] += 1

    return counts


with patch.object(
    pd.Series, "value_counts", wrong_value_counts
):
    results["유형별 집계 불일치"] = expect_error(
        lambda: classify_areas(pivot),
        "12유형 분류 검산 실패"
    )


# ==========================================
# 시험 5. 원본 기반 독립 전수검사
# ==========================================

def independent_check(industry_code):

    industry = df_raw[
        df_raw["svc_induty_cd"] == industry_code
    ]

    industry_pivot, stats, _ = analyze_industry(
        df_checked, industry_code
    )

    classified, report = classify_areas(industry_pivot)

    mismatches = []
    expected_counts = Counter()
    complete_count = 0
    pending_count = 0

    for area, group in industry.groupby("trdar_cd"):

        records = group.set_index("stdr_yyqu_cd")
        actual = classified.loc[area]

        # 분기 완비 여부 독립 판정
        if (
            len(records) != 4
            or set(records.index) != set(QUARTERS)
        ):
            pending_count += 1

            if (
                actual["status"] != "pending"
                or pd.notna(actual["combined_type"])
            ):
                mismatches.append(area)

            continue

        complete_count += 1

        # 원자료로 점포 수와 활동 재계산
        stores = [
            int(records.loc[q, "similr_induty_stor_co"])
            for q in QUARTERS
        ]

        opening = sum(
            int(records.loc[q, "opbiz_stor_co"])
            for q in QUARTERS[1:]
        )

        closing = sum(
            int(records.loc[q, "clsbiz_stor_co"])
            for q in QUARTERS[1:]
        )

        delta = stores[3] - stores[0]

        if delta > 0:
            change = "증가"
        elif delta < 0:
            change = "감소"
        else:
            change = "동일"

        if opening > 0 and closing > 0:
            activity = "개·폐업 모두"
        elif opening > 0:
            activity = "개업만"
        elif closing > 0:
            activity = "폐업만"
        else:
            activity = "활동 없음"

        expected_type = f"{change} × {activity}"
        expected_counts[expected_type] += 1

        intermediate = (
            stores[1] != stores[0]
            or stores[2] != stores[0]
        )

        # 개별 상권 분류와 핵심 수치 비교
        checks = [
            actual["status"] == "complete",
            actual["combined_type"] == expected_type,
            actual["openings_Q2_Q4"] == opening,
            actual["closings_Q2_Q4"] == closing,
            bool(actual["intermediate_change"]) == intermediate
        ]

        checks.extend(
            actual[f"stores_Q{i}"] == value
            for i, value in enumerate(stores, 1)
        )

        if not all(checks):
            mismatches.append(area)

    # 12개 유형별 집계도 별도로 비교
    counts_ok = all(
        expected_counts.get(label, 0) == count
        for label, count in report["type_counts"].items()
    )

    passed = (
        len(mismatches) == 0
        and counts_ok
        and complete_count == report["complete_areas"]
        and pending_count == report["pending_areas"]
        and len(classified) == stats["total_areas"]
        and report["status"] == "PASS"
    )

    print(
        f"{industry_code}: "
        f"완비 {complete_count}, "
        f"보류 {pending_count}, "
        f"불일치 {len(mismatches)}"
    )

    return passed


results["커피·음료 독립 전수"] = (
    independent_check("CS100010")
)

results["한식음식점 독립 전수"] = (
    independent_check("CS100001")
)


# ==========================================
# 최종 결과
# ==========================================

print("\n========== ④ 분류 시험 결과 ==========")

for name, passed in results.items():
    print(
        f"{name}: {'PASS' if passed else 'FAIL'}"
    )

print(
    f"\n통과: {sum(results.values())} / {len(results)}"
)

if all(results.values()):
    print("전체 시험 PASS")
else:
    raise AssertionError("④ 분류 시험 실패")