
import pandas as pd
import json
from pathlib import Path

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas


# 분석할 업종: 커피·음료
#INDUSTRY_CODE = "CS100010"
INDUSTRY_CODE = "CS100001"

STORE_COLS = [
    "stores_Q1", "stores_Q2",
    "stores_Q3", "stores_Q4"
]


def select_cases(classified_table):

    # 1. 분류 결과 복사 및 필수 열 확인
    df = classified_table.copy()

    required_cols = STORE_COLS + [
        "status",
        "change_type",
        "combined_type",
        "openings_Q2_Q4",
        "closings_Q2_Q4"
    ]

    missing = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"선정 필수 열 누락: {missing}")

    if not df.index.is_unique or df.index.hasnans:
        raise ValueError("상권 코드 중복 또는 결측")

    # 2. 사례 선정 후보만 추출
    # 전체 상권의 분류 모집단은 변경하지 않음
    eligible = df[
        (df["status"] == "complete")
        & (df["stores_Q1"] >= 20)
    ].copy()

    if eligible.empty:
        raise ValueError("사례 선정 적격 후보가 없습니다.")

    eligible["area_code"] = eligible.index.astype(str)

    numeric_cols = STORE_COLS + [
        "openings_Q2_Q4",
        "closings_Q2_Q4"
    ]

    for col in numeric_cols:
        eligible[col] = pd.to_numeric(
            eligible[col], errors="coerce"
        )

    if eligible[numeric_cols].isna().any().any():
        raise ValueError("사례 선정 후보의 필수값 결측")

    if (eligible[numeric_cols] < 0).any().any():
        raise ValueError("사례 선정 후보의 음수값 발견")

    # 3. 선정 기준에 사용할 보조 지표
    eligible["delta"] = (
        eligible["stores_Q4"]
        - eligible["stores_Q1"]
    )

    eligible["relative_change"] = (
        eligible["delta"] / eligible["stores_Q1"]
    )

    eligible["decrease_abs"] = (
        -eligible["delta"]
    )

    eligible["relative_decrease"] = (
        -eligible["relative_change"]
    )

    # 증가·감소한 분기 수
    differences = [
        eligible[f"stores_Q{i}"]
        - eligible[f"stores_Q{i-1}"]
        for i in range(2, 5)
    ]

    eligible["increase_quarters"] = sum(
        (diff > 0).astype(int)
        for diff in differences
    )

    eligible["decrease_quarters"] = sum(
        (diff < 0).astype(int)
        for diff in differences
    )

    # 개업·폐업 활동 합계
    eligible["activity_total"] = (
        eligible["openings_Q2_Q4"]
        + eligible["closings_Q2_Q4"]
    )

    # Q1 대비 중간 분기 최대 편차
    eligible["middle_range"] = pd.concat(
        [
            (eligible["stores_Q2"]
             - eligible["stores_Q1"]).abs(),
            (eligible["stores_Q3"]
             - eligible["stores_Q1"]).abs()
        ],
        axis=1
    ).max(axis=1)

    # 4. 사례 유형별 후보 조건과 정렬 규칙
    same_end = (
        eligible["stores_Q1"]
        == eligible["stores_Q4"]
    )

    stable = eligible[STORE_COLS].nunique(axis=1).eq(1)

    rules = [
        (
            "최대 증가",
            eligible["delta"] > 0,
            [
                "delta", "relative_change",
                "increase_quarters", "area_code"
            ],
            [False, False, False, True]
        ),
        (
            "최대 감소",
            eligible["delta"] < 0,
            [
                "decrease_abs", "relative_decrease",
                "decrease_quarters", "area_code"
            ],
            [False, False, False, True]
        ),
        (
            "동일·활동 존재",
            same_end & (eligible["activity_total"] > 0),
            ["activity_total", "area_code"],
            [False, True]
        ),
        (
            "동일·중간 변동",
            same_end & (eligible["middle_range"] > 0),
            ["middle_range", "area_code"],
            [False, True]
        ),
        (
            "4분기 유지·무활동",
            stable & (eligible["activity_total"] == 0),
            ["median_distance", "area_code"],
            [True, True]
        )
    ]

    # 5. 순서대로 사례 선정
    selected_codes = set()
    selected_rows = []
    history = []

    for slot, (rule_name, condition,
               sort_cols, ascending) in enumerate(rules, 1):

        before = eligible.loc[condition].copy()

        # 앞선 규칙에서 선정한 상권 제외
        excluded = sorted(
            set(before["area_code"]) & selected_codes
        )

        candidates = before[
            ~before["area_code"].isin(selected_codes)
        ].copy()

        record = {
            "slot": slot,
            "selection_rule": rule_name,
            "candidates_before_exclusion": len(before),
            "excluded_previously_selected": excluded,
            "candidates_after_exclusion": len(candidates)
        }

        # 후보가 없으면 임의 보충하지 않음
        if candidates.empty:
            record["status"] = "NO_CANDIDATE"
            record["selected_area"] = None
            history.append(record)
            continue

        # ⑤ 중앙값 규모와의 거리 계산
        median_size = None

        if rule_name == "4분기 유지·무활동":
            median_size = float(
                candidates["stores_Q1"].median()
            )

            candidates["median_distance"] = (
                candidates["stores_Q1"] - median_size
            ).abs()

        # 사전 정의한 기준에 따라 정렬
        ranked = candidates.sort_values(
            by=sort_cols,
            ascending=ascending,
            kind="mergesort"
        )

        winner = ranked.iloc[0]
        area_code = winner["area_code"]

        # 최종 상권 코드 기준 적용 전 동률 후보
        tied = ranked.copy()

        for col in sort_cols[:-1]:
            tied = tied[
                tied[col] == winner[col]
            ]

        tie_codes = tied["area_code"].tolist()

        # 6. 선정 사유 작성
        if rule_name == "최대 증가":
            reason = (
                f"증가 {winner['delta']:.0f}개, "
                f"상대 증가율 "
                f"{winner['relative_change']*100:.2f}%, "
                f"증가 분기 {winner['increase_quarters']:.0f}개"
            )

        elif rule_name == "최대 감소":
            reason = (
                f"감소 {winner['decrease_abs']:.0f}개, "
                f"상대 감소율 "
                f"{winner['relative_decrease']*100:.2f}%, "
                f"감소 분기 {winner['decrease_quarters']:.0f}개"
            )

        elif rule_name == "동일·활동 존재":
            reason = (
                "Q1=Q4, "
                f"개·폐업 활동 합계 "
                f"{winner['activity_total']:.0f}건"
            )

        elif rule_name == "동일·중간 변동":
            reason = (
                "Q1=Q4, "
                f"중간 최대 편차 "
                f"{winner['middle_range']:.0f}개"
            )

        else:
            reason = (
                "4분기 점포 수 일정·무활동, "
                f"후보 중앙값 {median_size:.1f}개, "
                f"중앙값 거리 "
                f"{winner['median_distance']:.1f}개"
            )

        selected = ranked.iloc[[0]].copy()
        selected["selection_order"] = len(selected_rows) + 1
        selected["selection_type"] = rule_name
        selected["selection_reason"] = reason

        selected_rows.append(selected)
        selected_codes.add(area_code)

        record.update({
            "status": "SELECTED",
            "selected_area": area_code,
            "reason": reason,
            "sort_columns": sort_cols,
            "sort_ascending": ascending,
            "tie_candidates": tie_codes,
            "median_size": median_size
        })

        history.append(record)

    # 7. 결과 테이블 생성
    if selected_rows:
        selected_cases = pd.concat(
            selected_rows
        ).sort_values("selection_order")

        selected_cases = selected_cases.drop(
            columns=["area_code"]
        )

    else:
        selected_cases = pd.DataFrame(
            columns=list(df.columns) + [
                "selection_order",
                "selection_type",
                "selection_reason"
            ]
        )

    # 8. 선정 결과 검증
    selected_count = len(selected_cases)

    if not selected_cases.index.is_unique:
        raise ValueError("선정 사례 중복 발견")

    if selected_count > 5:
        raise ValueError("선정 사례 수가 5곳을 초과")

    selection_log = {
        "candidate_min_Q1": 20,
        "middle_range_definition": (
            "max(abs(Q2-Q1), abs(Q3-Q1))"
        ),
        "selection_count": selected_count,
        "selection_history": history,
        "status": (
            "PASS" if 3 <= selected_count <= 5
            else "WARN"
        )
    }

    return selected_cases, selection_log


# 9. 프로그램 직접 실행
if __name__ == "__main__":

    # ① 원본 적재
    df_raw, load_info = load_data(file_path)

    # ② 품질검사
    df_checked, quality_report, anomaly_log = (
        check_quality(df_raw)
    )

    if quality_report["status"] == "FAIL":
        raise SystemExit("② 품질검사 FAIL")

    # ③ 피벗·통계
    pivot_table, stats_summary, analysis_metrics = (
        analyze_industry(df_checked, INDUSTRY_CODE)
    )

    # ④ 12유형 분류
    classified_table, classification_report = (
        classify_areas(pivot_table)
    )

    # ⑤ 사례 선정
    selected_cases, selection_log = (
        select_cases(classified_table)
    )

    selection_log["industry_code"] = INDUSTRY_CODE
    selection_log["input_sha256"] = load_info["sha256"]

    # 업종별 결과 저장
    output_dir = (
        Path("output") / "selection" / INDUSTRY_CODE
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_cases.to_csv(
        output_dir / "selected_cases.csv",
        index_label="trdar_cd",
        encoding="utf-8-sig"
    )

    with open(
        output_dir / "selection_log.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            selection_log,
            f,
            ensure_ascii=False,
            indent=4
        )

    # 결과 출력
    print("⑤ 대조 사례 선정 결과")

    for area_code, row in selected_cases.iterrows():
        print(
            f"{row['selection_order']}. "
            f"{area_code} / "
            f"{row['selection_type']}"
        )
        print(f"   선정 이유: {row['selection_reason']}")

    print("\n선정 건수:", selection_log["selection_count"])
    print("선정 상태:", selection_log["status"])
    print("선정 결과 저장 완료")