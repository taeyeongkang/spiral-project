
import pandas as pd
import json
from pathlib import Path

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry


# 분석할 업종: 한식음식점
#INDUSTRY_CODE = "CS100001"
INDUSTRY_CODE = "CS100010"

CHANGE_TYPES = ["증가", "감소", "동일"]

ACTIVITY_TYPES = [
    "개·폐업 모두",
    "개업만",
    "폐업만",
    "활동 없음"
]

# 3 × 4 = 12개 유형
ALL_TYPES = [
    f"{change} × {activity}"
    for change in CHANGE_TYPES
    for activity in ACTIVITY_TYPES
]


def classify_areas(pivot_table):

    # 1. 기존 피벗 테이블 복사
    classified_table = pivot_table.copy()

    required_cols = [
        "status", "change_type",
        "stores_Q1", "stores_Q2",
        "stores_Q3", "stores_Q4",
        "openings_Q2_Q4", "closings_Q2_Q4"
    ]

    missing_cols = [
        col for col in required_cols
        if col not in classified_table.columns
    ]

    if missing_cols:
        raise ValueError(
            f"분류 필수 열 누락: {missing_cols}"
        )

    if not classified_table.index.is_unique:
        raise ValueError("상권 코드 중복 발견")

    if not classified_table[
        "status"
    ].isin(["complete", "pending"]).all():
        raise ValueError("잘못된 분류 상태 발견")

    # 2. 완료 / 보류 대상 구분
    complete = classified_table["status"].eq("complete")

    total_count = len(classified_table)
    complete_count = int(complete.sum())
    pending_count = total_count - complete_count

    if complete_count == 0:
        raise ValueError("분류 적격 상권이 없습니다.")

    numeric_cols = [
        "stores_Q1", "stores_Q2",
        "stores_Q3", "stores_Q4",
        "openings_Q2_Q4", "closings_Q2_Q4"
    ]

    if classified_table.loc[
        complete, numeric_cols
    ].isna().any().any():
        raise ValueError("완비 상권의 필수값 결측")

    # 3. 기존 증감 유형 검산
    delta = (
        classified_table["stores_Q4"]
        - classified_table["stores_Q1"]
    )

    expected_change = pd.Series(
        pd.NA,
        index=classified_table.index,
        dtype="string"
    )

    expected_change.loc[complete & (delta > 0)] = "증가"
    expected_change.loc[complete & (delta < 0)] = "감소"
    expected_change.loc[complete & (delta == 0)] = "동일"

    actual_change = classified_table.loc[
        complete, "change_type"
    ].astype("string")

    if not expected_change.loc[
        complete
    ].equals(actual_change):
        raise ValueError("증감 유형과 실제 점포 수 불일치")

    if classified_table.loc[
        ~complete, "change_type"
    ].notna().any():
        raise ValueError("보류 상권에 증감 유형이 지정됨")

    # 4. 개업·폐업 활동 판정
    openings = classified_table["openings_Q2_Q4"]
    closings = classified_table["closings_Q2_Q4"]

    if (
        classified_table.loc[
            complete,
            ["openings_Q2_Q4", "closings_Q2_Q4"]
        ] < 0
    ).any().any():
        raise ValueError("개·폐업 건수 음수 발견")

    classified_table["activity_type"] = pd.Series(
        pd.NA,
        index=classified_table.index,
        dtype="string"
    )

    # 개업과 폐업 모두 발생
    both = complete & (openings > 0) & (closings > 0)

    # 개업만 발생
    opening_only = (
        complete & (openings > 0) & (closings == 0)
    )

    # 폐업만 발생
    closing_only = (
        complete & (openings == 0) & (closings > 0)
    )

    # 개업과 폐업 모두 없음
    no_activity = (
        complete & (openings == 0) & (closings == 0)
    )

    classified_table.loc[
        both, "activity_type"
    ] = "개·폐업 모두"

    classified_table.loc[
        opening_only, "activity_type"
    ] = "개업만"

    classified_table.loc[
        closing_only, "activity_type"
    ] = "폐업만"

    classified_table.loc[
        no_activity, "activity_type"
    ] = "활동 없음"

    # 5. 12개 결합 유형 생성
    classified_table["combined_type"] = pd.Series(
        pd.NA,
        index=classified_table.index,
        dtype="string"
    )

    classified_table.loc[
        complete, "combined_type"
    ] = (
        classified_table.loc[
            complete, "change_type"
        ].astype("string")
        + " × "
        + classified_table.loc[
            complete, "activity_type"
        ]
    )

    # 6. 중간 분기 변동 플래그
    # Q2 또는 Q3 점포 수가 Q1과 다른지 확인
    intermediate = (
        (classified_table["stores_Q2"]
         != classified_table["stores_Q1"])
        |
        (classified_table["stores_Q3"]
         != classified_table["stores_Q1"])
    )

    classified_table["intermediate_change"] = pd.Series(
        pd.NA,
        index=classified_table.index,
        dtype="boolean"
    )

    classified_table.loc[
        complete, "intermediate_change"
    ] = intermediate.loc[complete]

    # 7. 12유형별 상권 수 계산
    type_counts = (
        classified_table.loc[
            complete, "combined_type"
        ]
        .value_counts()
        .reindex(ALL_TYPES, fill_value=0)
    )

    type_counts_dict = {
        name: int(count)
        for name, count in type_counts.items()
    }

    type_pct = {
        name: round(count / complete_count * 100, 2)
        for name, count in type_counts_dict.items()
    }

    # 8. 분류 결과 자동 검산
    qa_checks = {
        "total_balance": (
            total_count == complete_count + pending_count
        ),
        "type_count_balance": (
            sum(type_counts_dict.values()) == complete_count
        ),
        "complete_has_one_type": (
            classified_table.loc[
                complete, "combined_type"
            ].notna().all()
        ),
        "pending_has_no_type": (
            classified_table.loc[
                ~complete,
                ["activity_type", "combined_type"]
            ].isna().all().all()
        ),
        "valid_type_labels": (
            classified_table.loc[
                complete, "combined_type"
            ].isin(ALL_TYPES).all()
        )
    }

    qa_checks = {
        key: bool(value)
        for key, value in qa_checks.items()
    }

    classification_report = {
        "total_areas": total_count,
        "complete_areas": complete_count,
        "pending_areas": pending_count,
        "type_counts": type_counts_dict,
        "type_pct": type_pct,
        "qa_checks": qa_checks,
        "status": (
            "PASS" if all(qa_checks.values()) else "FAIL"
        )
    }

    if classification_report["status"] == "FAIL":
        raise ValueError(
            f"12유형 분류 검산 실패: {qa_checks}"
        )

    return classified_table, classification_report


# 9. 직접 실행
if __name__ == "__main__":

    # ① 원본 적재
    df_raw, load_info = load_data(file_path)

    # ② 품질검사
    df_checked, quality_report, anomaly_log = (
        check_quality(df_raw)
    )

    if quality_report["status"] == "FAIL":
        raise SystemExit("품질검사 FAIL")

    # ③ 피벗·통계
    pivot_table, stats_summary, analysis_metrics = (
        analyze_industry(df_checked, INDUSTRY_CODE)
    )

    # ④ 12유형 분류
    classified_table, classification_report = (
        classify_areas(pivot_table)
    )

    # 기존 ③ 단계 통계와 분류 결과 대조
    if (
        classification_report["total_areas"]
        != stats_summary["total_areas"]
        or classification_report["complete_areas"]
        != stats_summary["complete_areas"]
        or classification_report["pending_areas"]
        != stats_summary["pending_areas"]
    ):
        raise ValueError("③·④ 단계 상권 수 불일치")

    classification_report["industry_code"] = INDUSTRY_CODE
    classification_report["input_sha256"] = (
        load_info["sha256"]
    )

    # 업종별 출력 폴더 자동 생성
    output_dir = (
        Path("output") / "classification" / INDUSTRY_CODE
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    classified_table.to_csv(
        output_dir / "classified_table.csv",
        encoding="utf-8-sig",
        index_label="trdar_cd"
    )

    # 유형별 집계표
    type_summary = pd.DataFrame({
        "type": list(
            classification_report["type_counts"].keys()
        ),
        "count": list(
            classification_report["type_counts"].values()
        ),
        "pct": list(
            classification_report["type_pct"].values()
        )
    })

    type_summary.to_csv(
        output_dir / "classification_counts.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with open(
        output_dir / "classification_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            classification_report,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("④ 12유형 분류 결과")
    print(json.dumps(
        classification_report,
        ensure_ascii=False,
        indent=4
    ))

    print("\n분류 결과 저장 완료")