
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas, ALL_TYPES
from selection import select_cases


# ==========================================
# 0. 기본 설정
# ==========================================

# INDUSTRY_CODE = "CS100010"
INDUSTRY_CODE = "CS100001"

INDUSTRY_NAMES = {
    "CS100010": "커피·음료",
    "CS100001": "한식음식점"
}

STORE_COLS = [
    "stores_Q1",
    "stores_Q2",
    "stores_Q3",
    "stores_Q4"
]

VALUE_COLS = STORE_COLS + [
    "openings_Q2_Q4",
    "closings_Q2_Q4"
]


def as_count(value, name):
    """점포·개폐업 건수를 음이 아닌 정수로 검사"""

    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: 숫자 변환 실패")

    if (
        not math.isfinite(number)
        or number < 0
        or not number.is_integer()
    ):
        raise ValueError(f"{name}: 잘못된 건수 {value}")

    return int(number)


def get_change(delta):
    if delta > 0:
        return "증가"
    elif delta < 0:
        return "감소"
    return "동일"


def get_activity(opening, closing):
    if opening > 0 and closing > 0:
        return "개·폐업 모두"
    elif opening > 0:
        return "개업만"
    elif closing > 0:
        return "폐업만"
    return "활동 없음"


# ==========================================
# 1. 설명문 생성 함수
# ==========================================

def generate_narratives(
    classified_table,
    classification_report,
    selected_cases,
    stats_summary
):

    df = classified_table.copy()
    selected = selected_cases.copy()

    # 상권 코드는 문자열 기준으로 비교
    df.index = df.index.astype(str)
    selected.index = selected.index.astype(str)

    qa_checks = {}

    def require(name, condition):
        passed = bool(condition)
        qa_checks[name] = passed

        if not passed:
            raise ValueError(f"⑥ 설명문 QA 실패: {name}")

    # --------------------------------------
    # 2. 입력자료 기본 검증
    # --------------------------------------

    required_df = VALUE_COLS + [
        "status",
        "change_type",
        "combined_type"
    ]

    required_selected = required_df + [
        "selection_order",
        "selection_type",
        "selection_reason"
    ]

    require(
        "classified_columns",
        all(col in df.columns for col in required_df)
    )

    require(
        "selected_columns",
        all(
            col in selected.columns
            for col in required_selected
        )
    )

    require(
        "unique_area_codes",
        df.index.is_unique
        and selected.index.is_unique
        and not df.index.hasnans
        and not selected.index.hasnans
    )

    require(
        "classification_status",
        classification_report.get("status") == "PASS"
    )

    require(
        "valid_status",
        df["status"].isin(["complete", "pending"]).all()
    )

    complete = df["status"].eq("complete")
    pending = df["status"].eq("pending")

    total_count = len(df)
    complete_count = int(complete.sum())
    pending_count = int(pending.sum())

    require(
        "total_balance",
        total_count == complete_count + pending_count
    )

    require(
        "classification_report_balance",
        classification_report.get("total_areas") == total_count
        and classification_report.get("complete_areas")
        == complete_count
        and classification_report.get("pending_areas")
        == pending_count
    )

    require(
        "stats_summary_balance",
        stats_summary.get("total_areas") == total_count
    )

    require(
        "pending_has_no_type",
        df.loc[pending, "combined_type"].isna().all()
    )

    # --------------------------------------
    # 3. 전체 유형별 건수 검산
    # --------------------------------------

    actual_types = df.loc[
        complete, "combined_type"
    ]

    actual_counts = Counter(actual_types.dropna())

    reported_counts = classification_report.get(
        "type_counts", {}
    )

    require(
        "complete_type_assigned",
        actual_types.notna().all()
    )

    require(
        "valid_type_labels",
        set(actual_counts).issubset(set(ALL_TYPES))
    )

    require(
        "type_counts_match",
        set(reported_counts) == set(ALL_TYPES)
        and all(
            reported_counts[label]
            == actual_counts.get(label, 0)
            for label in ALL_TYPES
        )
    )

    require(
        "type_count_balance",
        sum(actual_counts.values()) == complete_count
    )

    # --------------------------------------
    # 4. 업종 전체 설명문
    # --------------------------------------

    change_counts = {
        change: int(
            (df.loc[complete, "change_type"] == change).sum()
        )
        for change in ["증가", "감소", "동일"]
    }

    require(
        "change_count_balance",
        sum(change_counts.values()) == complete_count
    )

    industry_code = classification_report.get(
        "industry_code", "미지정"
    )

    industry_name = INDUSTRY_NAMES.get(
        industry_code, industry_code
    )

    def count_text(change):
        count = change_counts[change]
        pct = count / complete_count * 100

        return f"{count:,}곳({pct:.2f}%)"

    overall_narrative = (
        f"2025년 서울시 상권분석서비스(점포-상권) "
        f"자료를 기준으로 {industry_name} 업종의 "
        f"상권 변화를 분석하였다.\n\n"

        f"전체 분석 대상은 {total_count:,}개 상권이며, "
        f"이 중 {complete_count:,}개 상권은 "
        f"1~4분기 자료가 완비되어 유형을 분류하였다. "
        f"나머지 {pending_count:,}개 상권은 "
        f"분기 자료가 완비되지 않아 분류를 보류하였다.\n\n"

        f"분류 완료 상권 중 1분기 대비 4분기 "
        f"점포 수가 증가한 상권은 "
        f"{count_text('증가')}, "
        f"감소한 상권은 {count_text('감소')}, "
        f"동일한 상권은 {count_text('동일')}이었다.\n\n"

        f"점포 수 변화와 별도로 개·폐업 활동은 "
        f"2~4분기의 기록을 합산하여 분류하였다. "
        f"따라서 점포 수가 동일하더라도 "
        f"개업 또는 폐업 활동이 존재할 수 있다.\n\n"

        f"이 결과는 관측된 점포 수와 개·폐업 건수의 "
        f"변화 양상을 설명하는 것이며, "
        f"변화의 원인, 매출이나 수익성, "
        f"향후 성장 가능성을 입증하지 않는다."
    )

    # --------------------------------------
    # 5. 선정 사례 기본 검증
    # --------------------------------------

    require(
        "selected_count",
        3 <= len(selected) <= 5
    )

    require(
        "selected_areas_exist",
        set(selected.index).issubset(set(df.index))
    )

    selected = selected.sort_values("selection_order")

    orders = [
        as_count(value, "selection_order")
        for value in selected["selection_order"]
    ]

    require(
        "selection_order",
        orders == list(range(1, len(selected) + 1))
    )

    require(
        "unique_selection_types",
        selected["selection_type"].is_unique
    )

    # ⑤ 유지·무활동 선정 기준의 중앙값
    eligible = df.loc[
        complete & (df["stores_Q1"] >= 20)
    ].copy()

    stable_mask = (
        eligible[STORE_COLS].nunique(axis=1) == 1
    )

    no_activity_mask = (
        eligible["openings_Q2_Q4"]
        + eligible["closings_Q2_Q4"]
        == 0
    )

    stable_candidates = eligible.loc[
        stable_mask & no_activity_mask
    ]

    median_size = (
        float(stable_candidates["stores_Q1"].median())
        if not stable_candidates.empty
        else None
    )

    # --------------------------------------
    # 6. 사례별 설명문 생성
    # --------------------------------------

    narrative_rows = []

    for area_code, row in selected.iterrows():

        source = df.loc[area_code]

        require(
            f"{area_code}_complete",
            source["status"] == "complete"
            and row["status"] == "complete"
        )

        # ⑤ 결과와 ④ 분류자료의 수치 대조
        source_values = [
            as_count(source[col], f"{area_code}_{col}")
            for col in VALUE_COLS
        ]

        selected_values = [
            as_count(row[col], f"{area_code}_{col}")
            for col in VALUE_COLS
        ]

        require(
            f"{area_code}_source_match",
            source_values == selected_values
            and source["change_type"] == row["change_type"]
            and source["combined_type"] == row["combined_type"]
        )

        q1, q2, q3, q4, opening, closing = (
            selected_values
        )

        require(
            f"{area_code}_minimum_size",
            q1 >= 20
        )

        delta = q4 - q1
        pct = abs(delta) / q1 * 100

        change = get_change(delta)
        activity = get_activity(opening, closing)
        combined = f"{change} × {activity}"

        require(
            f"{area_code}_classification",
            row["change_type"] == change
            and row["combined_type"] == combined
        )

        # 선정 이유에 필요한 수치 재계산
        differences = [
            q2 - q1,
            q3 - q2,
            q4 - q3
        ]

        increase_quarters = sum(
            d > 0 for d in differences
        )

        decrease_quarters = sum(
            d < 0 for d in differences
        )

        middle_range = max(
            abs(q2 - q1),
            abs(q3 - q1)
        )

        activity_total = opening + closing

        selection_type = row["selection_type"]

        # ----------------------------------
        # 7. 선정 유형 및 이유 검증
        # ----------------------------------

        if selection_type == "최대 증가":
            valid_rule = delta > 0

            expected_reason = (
                f"증가 {delta}개, "
                f"상대 증가율 {pct:.2f}%, "
                f"증가 분기 {increase_quarters}개"
            )

        elif selection_type == "최대 감소":
            valid_rule = delta < 0

            expected_reason = (
                f"감소 {abs(delta)}개, "
                f"상대 감소율 {pct:.2f}%, "
                f"감소 분기 {decrease_quarters}개"
            )

        elif selection_type == "동일·활동 존재":
            valid_rule = (
                delta == 0 and activity_total > 0
            )

            expected_reason = (
                f"Q1=Q4, 개·폐업 활동 합계 "
                f"{activity_total}건"
            )

        elif selection_type == "동일·중간 변동":
            valid_rule = (
                delta == 0 and middle_range > 0
            )

            expected_reason = (
                f"Q1=Q4, 중간 최대 편차 "
                f"{middle_range}개"
            )

        elif selection_type == "4분기 유지·무활동":
            valid_rule = (
                q1 == q2 == q3 == q4
                and activity_total == 0
                and median_size is not None
            )

            if median_size is None:
                raise ValueError(
                    "유지·무활동 후보 중앙값 계산 실패"
                )

            distance = abs(q1 - median_size)

            expected_reason = (
                "4분기 점포 수 일정·무활동, "
                f"후보 중앙값 {median_size:.1f}개, "
                f"중앙값 거리 {distance:.1f}개"
            )

        else:
            raise ValueError(
                f"알 수 없는 선정 유형: {selection_type}"
            )

        require(
            f"{area_code}_selection_rule",
            valid_rule
        )

        require(
            f"{area_code}_selection_reason",
            row["selection_reason"] == expected_reason
        )

        # ----------------------------------
        # 8. 고정 문장 템플릿
        # ----------------------------------

        if delta > 0:
            change_sentence = (
                f"1분기 대비 4분기에 "
                f"{delta}개({pct:.2f}%) 증가하였다."
            )

        elif delta < 0:
            change_sentence = (
                f"1분기 대비 4분기에 "
                f"{abs(delta)}개({pct:.2f}%) 감소하였다."
            )

        else:
            change_sentence = (
                "1분기와 4분기의 점포 수가 "
                "동일하였다."
            )

        narrative = (
            f"상권 코드 {area_code}의 2025년 점포 수는 "
            f"1분기 {q1}개, 2분기 {q2}개, "
            f"3분기 {q3}개, 4분기 {q4}개로 "
            f"집계되었다. "

            f"{change_sentence} "

            f"2~4분기에는 개업 {opening}건, "
            f"폐업 {closing}건이 기록되었다. "

            f"이에 따른 분류 유형은 "
            f"'{combined}'이다. "

            f"이 상권은 '{selection_type}' "
            f"사례로 선정되었으며, "
            f"선정 근거는 {expected_reason}이다. "

            f"다만 이 수치만으로 변화의 원인이나 "
            f"상권의 수익성을 판단할 수는 없다."
        )

        narrative_rows.append({
            "trdar_cd": area_code,
            "selection_order": int(
                row["selection_order"]
            ),
            "selection_type": selection_type,
            "combined_type": combined,
            "stores_Q1": q1,
            "stores_Q2": q2,
            "stores_Q3": q3,
            "stores_Q4": q4,
            "delta_Q4_Q1": delta,
            "openings_Q2_Q4": opening,
            "closings_Q2_Q4": closing,
            "selection_reason": expected_reason,
            "narrative": narrative
        })

    case_narratives = pd.DataFrame(narrative_rows)

    require(
        "narrative_count",
        len(case_narratives) == len(selected)
    )

    require(
        "narrative_has_no_empty",
        case_narratives["narrative"].notna().all()
        and case_narratives["narrative"].str.len().gt(0).all()
    )

    # --------------------------------------
    # 9. 설명문 QA 결과
    # --------------------------------------

    narrative_qa_log = {
        "executed_at": (
            datetime.now().astimezone().isoformat()
        ),
        "industry_code": industry_code,
        "total_areas": total_count,
        "complete_areas": complete_count,
        "pending_areas": pending_count,
        "selected_count": len(case_narratives),
        "qa_checks": qa_checks,
        "status": "PASS",
        "limitations": [
            "분류는 관측된 점포 수와 개폐업 기록에 근거함",
            "선정 사례는 통계적 대표 표본이 아님",
            "인과관계, 수익성, 미래 전망을 추정하지 않음",
            "보고서 파일 자체의 정합성은 ⑦에서 별도 검증"
        ]
    }

    return (
        case_narratives,
        overall_narrative,
        narrative_qa_log
    )


# ==========================================
# 10. 직접 실행
# ==========================================

if __name__ == "__main__":

    output_dir = (
        Path("output") / "narrative" / INDUSTRY_CODE
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ① 원본 적재
        df_raw, load_info = load_data(file_path)

        # ② 품질검사
        df_checked, quality_report, anomaly_log = (
            check_quality(df_raw)
        )

        if quality_report["status"] == "FAIL":
            raise ValueError("② 품질검사 FAIL")

        # ③ 피벗·통계
        pivot_table, stats_summary, analysis_metrics = (
            analyze_industry(df_checked, INDUSTRY_CODE)
        )

        # ④ 12유형 분류
        classified_table, classification_report = (
            classify_areas(pivot_table)
        )

        classification_report = dict(
            classification_report
        )
        classification_report["industry_code"] = (
            INDUSTRY_CODE
        )

        # ⑤ 대조 사례 선정
        selected_cases, selection_log = (
            select_cases(classified_table)
        )

        if selection_log["status"] != "PASS":
            raise ValueError("⑤ 사례 선정 PASS 조건 미충족")

        # ⑥ 설명문 생성
        (
            case_narratives,
            overall_narrative,
            narrative_qa_log
        ) = generate_narratives(
            classified_table,
            classification_report,
            selected_cases,
            stats_summary
        )

        narrative_qa_log["input_sha256"] = (
            load_info["sha256"]
        )

        # 사례별 설명문 저장
        case_narratives.to_csv(
            output_dir / "case_narratives.csv",
            index=False,
            encoding="utf-8-sig"
        )

        # 전체 업종 설명문 저장
        with open(
            output_dir / "overall_narrative.txt",
            "w",
            encoding="utf-8"
        ) as f:
            f.write(overall_narrative)

        # QA 결과 저장
        with open(
            output_dir / "narrative_qa_log.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                narrative_qa_log,
                f,
                ensure_ascii=False,
                indent=4
            )

        print("⑥ 규칙 기반 설명문 생성 결과")
        print()
        print(overall_narrative)

        print("\n선정 사례별 설명문")

        for _, row in case_narratives.iterrows():
            print(
                f"\n{row['selection_order']}. "
                f"{row['trdar_cd']} / "
                f"{row['selection_type']}"
            )
            print(row["narrative"])

        print(
            "\nQA 상태:",
            narrative_qa_log["status"]
        )
        print("설명문 저장 완료")

    except Exception as e:

        # 실패 시 정상 완료로 표시하지 않음
        fail_log = {
            "industry_code": INDUSTRY_CODE,
            "status": "FAIL",
            "error": str(e)
        }

        with open(
            output_dir / "narrative_qa_log.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                fail_log,
                f,
                ensure_ascii=False,
                indent=4
            )

        raise