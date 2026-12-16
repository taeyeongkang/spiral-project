
import pandas as pd
import json
from pathlib import Path

from load_data import load_data, file_path
from quality_check import check_quality


# 분석할 업종
#INDUSTRY_CODE = "CS100010"
INDUSTRY_CODE = "CS100001"

# 2025년 1~4분기
QUARTERS = ["20251", "20252", "20253", "20254"]

# 원자료 열과 분석용 이름
METRICS = {
    "similr_induty_stor_co": "stores",
    "opbiz_stor_co": "openings",
    "clsbiz_stor_co": "closings"
}


def analyze_industry(df_checked, industry_code):

    # 1. 선택 업종 추출
    selected = df_checked[
        df_checked["svc_induty_cd"] == industry_code
    ].copy()

    if selected.empty:
        raise ValueError(
            f"해당 업종의 데이터가 없습니다: {industry_code}"
        )

    # 2. 분기별 피벗 테이블
    tables = []

    for source_col, name in METRICS.items():

        table = selected.pivot(
            index="trdar_cd",
            columns="stdr_yyqu_cd",
            values=source_col
        )

        # 누락 분기는 NaN으로 유지
        table = table.reindex(columns=QUARTERS)

        table.columns = [
            f"{name}_Q{i}" for i in range(1, 5)
        ]

        tables.append(table)

    pivot_table = pd.concat(tables, axis=1)
    pivot_table = pivot_table.sort_index()

    # 3. 완료 / 보류 상태 연결
    quarter_status = selected.groupby(
        "trdar_cd"
    )["quarter_status"].first()

    pivot_table["status"] = quarter_status

    # 각 상권의 누락 분기 기록
    def find_missing(row):
        missing = []

        for i in range(1, 5):
            if pd.isna(row[f"stores_Q{i}"]):
                missing.append(f"Q{i}")

        return ",".join(missing)

    pivot_table["missing_quarters"] = (
        pivot_table.apply(find_missing, axis=1)
    )

    # 4. 분류 적격 상권 확인
    complete = pivot_table["status"].eq("complete")

    total_count = len(pivot_table)
    complete_count = int(complete.sum())
    pending_count = total_count - complete_count

    if complete_count == 0:
        raise ValueError(
            "분석 가능한 4분기 완비 상권이 없습니다."
        )

    # 5. 점포 수 증감 계산
    delta = (
        pivot_table["stores_Q4"]
        - pivot_table["stores_Q1"]
    )

    # 보류 상권은 Q1/Q4가 있어도 증감 분류 제외
    pivot_table["delta_Q4_Q1"] = delta.where(complete)

    pivot_table["change_type"] = pd.Series(
        pd.NA,
        index=pivot_table.index,
        dtype="string"
    )

    pivot_table.loc[
        complete & (delta > 0), "change_type"
    ] = "증가"

    pivot_table.loc[
        complete & (delta < 0), "change_type"
    ] = "감소"

    pivot_table.loc[
        complete & (delta == 0), "change_type"
    ] = "동일"

    # 6. Q2~Q4 개업·폐업 합계
    for name in ["openings", "closings"]:

        cols = [
            f"{name}_Q{i}" for i in (2, 3, 4)
        ]

        pivot_table[f"{name}_Q2_Q4"] = (
            pivot_table[cols]
            .sum(axis=1, min_count=3)
            .where(complete)
        )

    # 7. 증가·감소·동일 통계
    change_counts = {
        name: int(
            (pivot_table["change_type"] == name).sum()
        )
        for name in ["증가", "감소", "동일"]
    }

    change_pct = {
        name: round(count / complete_count * 100, 2)
        for name, count in change_counts.items()
    }

    complete_delta = pivot_table.loc[
        complete, "delta_Q4_Q1"
    ]

    stats_summary = {
        "industry_code": industry_code,
        "total_areas": total_count,
        "complete_areas": complete_count,
        "pending_areas": pending_count,
        "completion_rate_pct": round(
            complete_count / total_count * 100, 2
        ),
        "change_counts": change_counts,
        "change_pct": change_pct,
        "delta_mean": round(
            float(complete_delta.mean()), 2
        ),
        "delta_median": float(
            complete_delta.median()
        ),
        "total_openings_Q2_Q4": int(
            pivot_table.loc[
                complete, "openings_Q2_Q4"
            ].sum()
        ),
        "total_closings_Q2_Q4": int(
            pivot_table.loc[
                complete, "closings_Q2_Q4"
            ].sum()
        )
    }

    # 8. 통계·원자료 검산
    balance_ok = (
        total_count == complete_count + pending_count
    )

    classification_ok = (
        sum(change_counts.values()) == complete_count
    )

    # 완비 상권의 피벗에 결측이 없는지 검사
    pivot_columns = [
        f"{name}_Q{i}"
        for name in METRICS.values()
        for i in range(1, 5)
    ]

    complete_values_ok = not (
        pivot_table.loc[
            complete, pivot_columns
        ].isna().any().any()
    )

    # 원본 집계와 피벗 집계의 분기별 합계 대조
    source_totals_ok = True

    for i, quarter in enumerate(QUARTERS, 1):

        raw_rows = selected[
            (selected["quarter_status"] == "complete")
            & (selected["stdr_yyqu_cd"] == quarter)
        ]

        for source_col, name in METRICS.items():

            raw_total = raw_rows[source_col].sum()

            pivot_total = pivot_table.loc[
                complete, f"{name}_Q{i}"
            ].sum()

            if raw_total != pivot_total:
                source_totals_ok = False

    qa_checks = {
        "total_balance": bool(balance_ok),
        "change_count_balance": bool(classification_ok),
        "complete_values": bool(complete_values_ok),
        "source_pivot_totals": bool(source_totals_ok)
    }

    analysis_metrics = {
        "industry_code": industry_code,
        "change_definition": "Q4 - Q1",
        "activity_period": "Q2~Q4",
        "pending_rule": "4분기 미완비 시 분류 보류",
        "qa_checks": qa_checks,
        "status": (
            "PASS" if all(qa_checks.values()) else "FAIL"
        )
    }

    if analysis_metrics["status"] == "FAIL":
        raise ValueError(
            f"통계 검산 실패: {qa_checks}"
        )

    return pivot_table, stats_summary, analysis_metrics


# 9. 프로그램 직접 실행
if __name__ == "__main__":

    # 기존 ① 원본 적재
    df_raw, load_info = load_data(file_path)

    # 기존 ② 품질검사
    df_checked, quality_report, anomaly_log = (
        check_quality(df_raw)
    )

    if quality_report["status"] == "FAIL":
        raise SystemExit(
            "품질검사 FAIL: 분석을 중단합니다."
        )

    # ③ 피벗·통계
    pivot_table, stats_summary, analysis_metrics = (
        analyze_industry(df_checked, INDUSTRY_CODE)
    )

    analysis_metrics["input_sha256"] = (
        load_info["sha256"]
    )

    # 결과 저장
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    pivot_table.to_csv(
        output_dir / "analysis_pivot.csv",
        encoding="utf-8-sig"
    )

    pending_areas = pivot_table[
        pivot_table["status"] == "pending"
    ][["status", "missing_quarters"]]

    pending_areas.to_csv(
        output_dir / "pending_areas.csv",
        encoding="utf-8-sig"
    )

    with open(
        output_dir / "stats_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            stats_summary, f,
            ensure_ascii=False, indent=4
        )

    with open(
        output_dir / "analysis_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            analysis_metrics, f,
            ensure_ascii=False, indent=4
        )

    print("③ 피벗·통계 분석 결과")
    print(json.dumps(
        stats_summary,
        ensure_ascii=False,
        indent=4
    ))

    print("\n검산 결과")
    print(json.dumps(
        analysis_metrics,
        ensure_ascii=False,
        indent=4
    ))

    print("\n분석 결과 저장 완료")