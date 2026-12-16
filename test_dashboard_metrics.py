
import json
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas, ALL_TYPES
from dashboard_metrics import build_dashboard_metrics


# ==========================================
# 0. 설정 및 원자료 적재
# ==========================================

CODES = ["CS100010", "CS100001"]

QUARTERS = ["20251", "20252", "20253", "20254"]

RAW_METRICS = {
    "similr_induty_stor_co": "stores",
    "opbiz_stor_co": "openings",
    "clsbiz_stor_co": "closings"
}

EXPECTED = {
    "CS100010": {
        "total": 1531,
        "complete": 1511,
        "q1": 22822,
        "q4": 22348,
        "openings": 2268,
        "closings": 2737
    },
    "CS100001": {
        "total": 1575,
        "complete": 1571,
        "q1": 50639,
        "q4": 50558,
        "openings": 5645,
        "closings": 5668
    }
}

results = []

df_raw, load_info = load_data(file_path)

df_checked, quality_report, _ = check_quality(
    df_raw
)

if quality_report["status"] == "FAIL":
    raise SystemExit("② 원자료 품질검사 실패")


# ==========================================
# 1. 테스트 공통 함수
# ==========================================

def run_test(name, function):

    try:
        detail = function()

        results.append({
            "test": name,
            "status": "PASS",
            "detail": str(detail)
        })

        print(f"{name}: PASS")

    except Exception as e:

        results.append({
            "test": name,
            "status": "FAIL",
            "detail": str(e)
        })

        print(f"{name}: FAIL ({e})")


def expect_qa_error(function, expected_check):

    try:
        function()

    except ValueError as e:

        message = str(e)

        if (
            "대시보드 지표 QA 실패:" not in message
            or f"'{expected_check}'" not in message
        ):
            raise AssertionError(
                f"예상한 QA 오류와 다름: {message}"
            )

        return expected_check

    raise AssertionError(
        f"오류를 탐지하지 못함: {expected_check}"
    )


def expect_input_error(function, expected_message):

    try:
        function()

    except ValueError as e:

        if expected_message not in str(e):
            raise AssertionError(
                f"예상한 입력 오류와 다름: {e}"
            )

        return expected_message

    raise AssertionError(
        f"입력 오류를 차단하지 못함: {expected_message}"
    )


# ==========================================
# 2. 두 업종 분석 결과 준비
# ==========================================

prepared = {}

for code in CODES:

    pivot, stats, _ = analyze_industry(
        df_checked, code
    )

    classified, report = classify_areas(
        pivot
    )

    prepared[code] = {
        "classified": classified,
        "report": report,
        "stats": stats
    }


def fresh_data(code="CS100010"):

    base = prepared[code]

    return (
        base["classified"].copy(deep=True),
        deepcopy(base["report"]),
        deepcopy(base["stats"])
    )


def calculate(code, source=None, data=None,
              report=None, stats=None):

    if source is None:
        source = df_checked

    if data is None:
        data, report, stats = fresh_data(code)

    return build_dashboard_metrics(
        source,
        data,
        report,
        stats,
        code
    )


# ==========================================
# 3. 원자료 독립 재계산
# ==========================================

def independent_reference(code):

    raw = df_raw[
        df_raw["svc_induty_cd"] == code
    ].copy()

    raw["_area"] = raw["trdar_cd"].astype(str)
    raw["_quarter"] = (
        raw["stdr_yyqu_cd"].astype(str)
    )

    # 원본만으로 4분기 완비 상권 재선정
    quarter_sets = (
        raw.groupby("_area")["_quarter"]
        .agg(lambda s: set(s))
    )

    complete_codes = set(
        quarter_sets[
            quarter_sets.apply(
                lambda s: s == set(QUARTERS)
            )
        ].index
    )

    complete_raw = raw[
        raw["_area"].isin(complete_codes)
    ].copy()

    # 원본에서 직접 분기별 합계 계산
    reference_quarters = (
        complete_raw
        .groupby("_quarter")[
            list(RAW_METRICS.keys())
        ]
        .sum()
        .reindex(QUARTERS)
    )

    if reference_quarters.isna().any().any():
        raise AssertionError(
            "독립 집계에 분기 누락 발생"
        )

    reference_quarters = (
        reference_quarters.astype(int)
    )

    # Q1, Q4를 각각 추출해 증감 재계산
    q1 = (
        complete_raw[
            complete_raw["_quarter"] == "20251"
        ]
        .set_index("_area")[
            "similr_induty_stor_co"
        ]
    )

    q4 = (
        complete_raw[
            complete_raw["_quarter"] == "20254"
        ]
        .set_index("_area")[
            "similr_induty_stor_co"
        ]
    )

    delta = q4 - q1

    # Q2~Q4 개업·폐업은 별도 집계
    activity = (
        complete_raw[
            complete_raw["_quarter"].isin(
                QUARTERS[1:]
            )
        ]
        .groupby("_area")[
            ["opbiz_stor_co", "clsbiz_stor_co"]
        ]
        .sum()
    )

    # 변화와 활동을 원본으로 직접 분류
    type_counts = Counter()

    for area in complete_codes:

        difference = int(delta.loc[area])

        opening = int(
            activity.loc[area, "opbiz_stor_co"]
        )

        closing = int(
            activity.loc[area, "clsbiz_stor_co"]
        )

        if difference > 0:
            change = "증가"
        elif difference < 0:
            change = "감소"
        else:
            change = "동일"

        if opening > 0 and closing > 0:
            activity_type = "개·폐업 모두"
        elif opening > 0:
            activity_type = "개업만"
        elif closing > 0:
            activity_type = "폐업만"
        else:
            activity_type = "활동 없음"

        type_counts[
            f"{change} × {activity_type}"
        ] += 1

    return {
        "total": int(raw["_area"].nunique()),
        "complete": len(complete_codes),
        "quarters": reference_quarters,
        "changes": {
            "증가": int((delta > 0).sum()),
            "감소": int((delta < 0).sum()),
            "동일": int((delta == 0).sum())
        },
        "types": type_counts
    }


# ==========================================
# 시험 1, 2. 정상 실행 + 원본 독립 검산
# ==========================================

def test_normal(code):

    (
        summary,
        quarters,
        changes,
        types,
        metadata,
        qa
    ) = calculate(code)

    reference = independent_reference(code)
    expected = EXPECTED[code]

    assert qa["status"] == "PASS"
    assert len(qa["checks"]) == 9
    assert all(qa["checks"].values())

    assert summary["total_areas"] == expected["total"]
    assert summary["complete_areas"] == expected["complete"]
    assert summary["pending_areas"] == (
        expected["total"] - expected["complete"]
    )

    assert summary["total_areas"] == reference["total"]
    assert summary["complete_areas"] == reference["complete"]

    assert summary["stores_Q1"] == expected["q1"]
    assert summary["stores_Q4"] == expected["q4"]

    assert (
        summary["stores_delta_Q4_Q1"]
        == expected["q4"] - expected["q1"]
    )

    assert (
        summary["openings_Q2_Q4"]
        == expected["openings"]
    )

    assert (
        summary["closings_Q2_Q4"]
        == expected["closings"]
    )

    # 분기별 점포·개업·폐업을 원자료와 대조
    for i, quarter in enumerate(QUARTERS):

        assert quarters.iloc[i]["quarter"] == f"Q{i + 1}"

        for raw_col, display_col in RAW_METRICS.items():

            calculated = int(
                quarters.iloc[i][display_col]
            )

            independent = int(
                reference["quarters"].loc[
                    quarter, raw_col
                ]
            )

            assert calculated == independent

    # 증가·감소·동일 분포 독립 대조
    for _, row in changes.iterrows():

        label = row["change_type"]

        assert int(row["count"]) == (
            reference["changes"][label]
        )

    # 12유형 분포 독립 대조
    assert types["combined_type"].tolist() == ALL_TYPES

    for _, row in types.iterrows():

        label = row["combined_type"]

        assert int(row["count"]) == (
            reference["types"].get(label, 0)
        )

    # 상권 메타데이터
    assert len(metadata) == expected["total"]
    assert metadata["trdar_cd"].is_unique
    assert metadata["trdar_cd_nm"].notna().all()

    # 저장된 CSV·JSON도 재확인
    folder = (
        Path("output")
        / "dashboard_metrics"
        / code
    )

    saved_summary = json.loads(
        (folder / "dashboard_summary.json")
        .read_text(encoding="utf-8")
    )

    saved_qa = json.loads(
        (folder / "dashboard_metrics_qa.json")
        .read_text(encoding="utf-8")
    )

    assert saved_summary == summary
    assert saved_qa["status"] == "PASS"
    assert all(saved_qa["checks"].values())

    for filename, current in [
        ("quarter_trends.csv", quarters),
        ("change_distribution.csv", changes),
        ("type_distribution.csv", types)
    ]:

        saved = pd.read_csv(folder / filename)

        pd.testing.assert_frame_equal(
            saved.reset_index(drop=True),
            current.reset_index(drop=True),
            check_dtype=False
        )

    saved_metadata = pd.read_csv(
        folder / "area_metadata.csv",
        dtype={"trdar_cd": str}
    )

    current_metadata = metadata.copy()
    current_metadata["trdar_cd"] = (
        current_metadata["trdar_cd"].astype(str)
    )

    pd.testing.assert_frame_equal(
        saved_metadata.reset_index(drop=True),
        current_metadata.reset_index(drop=True),
        check_dtype=False
    )

    return (
        f"{code}: 원자료 독립 재집계, "
        "9개 QA 및 저장 산출물 일치"
    )


run_test(
    "① 커피·음료 정상·독립 검산",
    lambda: test_normal("CS100010")
)

run_test(
    "② 한식음식점 정상·독립 검산",
    lambda: test_normal("CS100001")
)


# ==========================================
# 시험 3. 피벗 점포 수 변조
# ==========================================

def test_pivot_corruption():

    data, report, stats = fresh_data()

    code = data.index[
        data["status"] == "complete"
    ][0]

    data.at[code, "stores_Q4"] += 1

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "source_pivot_totals"
    )


run_test(
    "③ 점포 수 피벗 불일치",
    test_pivot_corruption
)


# ==========================================
# 시험 4. 증가·감소 유형 변조
# ==========================================

def test_change_corruption():

    data, report, stats = fresh_data()

    code = data.index[
        (data["status"] == "complete")
        & (data["change_type"] == "증가")
    ][0]

    data.at[code, "change_type"] = "감소"

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "change_counts_match"
    )


run_test(
    "④ 증가·감소 유형 불일치",
    test_change_corruption
)


# ==========================================
# 시험 5. 12유형 변조
# ==========================================

def test_type_corruption():

    data, report, stats = fresh_data()

    code = data.index[
        (data["status"] == "complete")
        & (
            data["combined_type"]
            == "증가 × 개·폐업 모두"
        )
    ][0]

    data.at[code, "combined_type"] = (
        "증가 × 개업만"
    )

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "type_counts_match"
    )


run_test(
    "⑤ 12유형 건수 불일치",
    test_type_corruption
)


# ==========================================
# 시험 6. 분류 완료 상권 수 변조
# ==========================================

def test_area_count_corruption():

    data, report, stats = fresh_data()

    report["complete_areas"] += 1

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "area_count_balance"
    )


run_test(
    "⑥ 분류 완료 건수 불일치",
    test_area_count_corruption
)


# ==========================================
# 시험 7. 개업 건수 합계 변조
# ==========================================

def test_activity_corruption():

    data, report, stats = fresh_data()

    stats["total_openings_Q2_Q4"] += 1

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "activity_totals_match"
    )


run_test(
    "⑦ 개업 활동 합계 불일치",
    test_activity_corruption
)


# ==========================================
# 시험 8. 상권명 불일치
# ==========================================

def test_metadata_corruption():

    source = df_checked[
        df_checked["svc_induty_cd"] == "CS100010"
    ].copy()

    data, report, stats = fresh_data()

    code = str(
        data.index[
            data["status"] == "complete"
        ][0]
    )

    matches = source.index[
        source["trdar_cd"].astype(str) == code
    ]

    assert len(matches) == 4

    idx = matches[0]

    source.at[idx, "trdar_cd_nm"] = (
        str(source.at[idx, "trdar_cd_nm"])
        + "_변조"
    )

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            source=source,
            data=data,
            report=report,
            stats=stats
        ),
        "area_metadata_consistent"
    )


run_test(
    "⑧ 상권명 메타데이터 불일치",
    test_metadata_corruption
)


# ==========================================
# 시험 9. 상권 코드 대응 누락
# ==========================================

def test_metadata_coverage():

    source = df_checked[
        df_checked["svc_induty_cd"] == "CS100010"
    ].copy()

    data, report, stats = fresh_data()

    pending_code = str(
        data.index[
            data["status"] == "pending"
        ][0]
    )

    matches = (
        source["trdar_cd"].astype(str)
        == pending_code
    )

    assert matches.any()

    # 보류 상권의 코드만 다른 값으로 변경
    source.loc[matches, "trdar_cd"] = "9999999"

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            source=source,
            data=data,
            report=report,
            stats=stats
        ),
        "area_metadata_coverage"
    )


run_test(
    "⑨ 상권 코드 대응 범위 불일치",
    test_metadata_coverage
)


# ==========================================
# 시험 10. 원본 분기 행 중복
# ==========================================

def test_duplicate_quarter():

    source = df_checked[
        df_checked["svc_induty_cd"] == "CS100010"
    ].copy()

    data, report, stats = fresh_data()

    code = str(
        data.index[
            data["status"] == "complete"
        ][0]
    )

    matching_indices = source.index[
        source["trdar_cd"].astype(str) == code
    ]

    assert len(matching_indices) == 4

    duplicated = source.loc[
        [matching_indices[0]]
    ].copy()

    source = pd.concat(
        [source, duplicated],
        ignore_index=True
    )

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            source=source,
            data=data,
            report=report,
            stats=stats
        ),
        "complete_rows_per_quarter"
    )


run_test(
    "⑩ 원본 분기 행 중복",
    test_duplicate_quarter
)


# ==========================================
# 시험 11. 완비 상권을 보류로 잘못 분류
# ==========================================

def test_pending_corruption():

    data, report, stats = fresh_data()

    code = data.index[
        data["status"] == "complete"
    ][0]

    data.at[code, "status"] = "pending"

    return expect_qa_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "area_count_balance"
    )


run_test(
    "⑪ 완비·보류 분류 불일치",
    test_pending_corruption
)


# ==========================================
# 시험 12. 원본 필수 열 누락
# ==========================================

def test_missing_column():

    source = df_checked.drop(
        columns=["trdar_cd_nm"]
    )

    data, report, stats = fresh_data()

    return expect_input_error(
        lambda: calculate(
            "CS100010",
            source=source,
            data=data,
            report=report,
            stats=stats
        ),
        "원본 필수 열 누락"
    )


run_test(
    "⑫ 원본 필수 열 누락",
    test_missing_column
)


# ==========================================
# 시험 13. 분류표 상권 코드 중복
# ==========================================

def test_duplicate_area():

    data, report, stats = fresh_data()

    data = pd.concat([
        data,
        data.iloc[[0]].copy()
    ])

    return expect_input_error(
        lambda: calculate(
            "CS100010",
            data=data,
            report=report,
            stats=stats
        ),
        "분류표 상권 코드 중복"
    )


run_test(
    "⑬ 분류표 상권 코드 중복",
    test_duplicate_area
)


# ==========================================
# 시험 14. 존재하지 않는 업종
# ==========================================

def test_unknown_industry():

    data, report, stats = fresh_data()

    return expect_input_error(
        lambda: calculate(
            "CS999999",
            data=data,
            report=report,
            stats=stats
        ),
        "업종 자료 없음"
    )


run_test(
    "⑭ 존재하지 않는 업종",
    test_unknown_industry
)


# ==========================================
# 4. 결과 저장
# ==========================================

passed = sum(
    item["status"] == "PASS"
    for item in results
)

final_status = (
    "PASS"
    if passed == len(results)
    else "FAIL"
)

test_report = {
    "executed_at": (
        datetime.now().astimezone().isoformat()
    ),
    "input_sha256": load_info["sha256"],
    "tested_industries": CODES,
    "total_tests": len(results),
    "passed": passed,
    "failed": len(results) - passed,
    "status": final_status,
    "results": results
}

output_dir = Path("output") / "tests"
output_dir.mkdir(
    parents=True, exist_ok=True
)

result_path = (
    output_dir
    / "test_dashboard_metrics_results.json"
)

result_path.write_text(
    json.dumps(
        test_report,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== 대시보드 지표 시험 ==========")
print(f"통과: {passed} / {len(results)}")
print("전체 상태:", final_status)
print("시험 결과 저장 완료")

if final_status != "PASS":
    raise SystemExit(
        "대시보드 지표 시험 실패"
    )