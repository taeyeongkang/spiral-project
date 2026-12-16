
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas, ALL_TYPES


# ==========================================
# 0. 기본 설정
# ==========================================

# INDUSTRY_CODE = "CS100010"
INDUSTRY_CODE = "CS100001"

QUARTERS = ["20251", "20252", "20253", "20254"]

METRICS = {
    "similr_induty_stor_co": "stores",
    "opbiz_stor_co": "openings",
    "clsbiz_stor_co": "closings"
}


# ==========================================
# 1. 대시보드용 지표 생성
# ==========================================

def build_dashboard_metrics(
    df_checked,
    classified_table,
    classification_report,
    stats_summary,
    industry_code
):

    # 1-1. 필수 열 확인
    required_raw = {
        "svc_induty_cd",
        "svc_induty_cd_nm",
        "trdar_cd",
        "trdar_cd_nm",
        "trdar_se_cd_nm",
        "stdr_yyqu_cd"
    } | set(METRICS.keys())

    required_table = {
        "status",
        "change_type",
        "combined_type"
    } | {
        f"{name}_Q{i}"
        for name in METRICS.values()
        for i in range(1, 5)
    }

    if not required_raw.issubset(df_checked.columns):
        raise ValueError(
            "원본 필수 열 누락: "
            f"{sorted(required_raw - set(df_checked.columns))}"
        )

    if not required_table.issubset(classified_table.columns):
        raise ValueError(
            "분류 필수 열 누락: "
            f"{sorted(required_table - set(classified_table.columns))}"
        )

    # 1-2. 선택 업종 추출
    source = df_checked[
        df_checked["svc_induty_cd"] == industry_code
    ].copy()

    if source.empty:
        raise ValueError(
            f"업종 자료 없음: {industry_code}"
        )

    data = classified_table.copy()

    if not data.index.is_unique:
        raise ValueError("분류표 상권 코드 중복")

    complete = data["status"].eq("complete")
    n_complete = int(complete.sum())

    if n_complete == 0:
        raise ValueError("분류 완료 상권 없음")

    complete_codes = data.index[
        complete
    ].astype(str)

    source_complete = source[
        source["trdar_cd"].astype(str).isin(
            complete_codes
        )
    ]

    checks = {}

    # ======================================
    # 2. 대상 상권 수 대조
    # ======================================

    checks["area_count_balance"] = (
        len(data)
        == classification_report["total_areas"]
        == stats_summary["total_areas"]
        and n_complete
        == classification_report["complete_areas"]
        == stats_summary["complete_areas"]
        and len(data) - n_complete
        == classification_report["pending_areas"]
    )

    # ======================================
    # 3. 분기별 점포·개폐업 집계
    # ======================================

    quarter_rows = []
    row_count_ok = True
    source_totals_ok = True

    for i, quarter in enumerate(QUARTERS, 1):

        frame = source_complete[
            source_complete["stdr_yyqu_cd"] == quarter
        ]

        row_count_ok = (
            row_count_ok
            and len(frame) == n_complete
            and frame["trdar_cd"].is_unique
        )

        item = {
            "quarter": f"Q{i}"
        }

        for raw_col, name in METRICS.items():

            value = int(frame[raw_col].sum())

            item[name] = value

            pivot_total = int(
                data.loc[
                    complete, f"{name}_Q{i}"
                ].sum()
            )

            source_totals_ok = (
                source_totals_ok
                and value == pivot_total
            )

        quarter_rows.append(item)

    quarter_trends = pd.DataFrame(
        quarter_rows
    )

    checks["complete_rows_per_quarter"] = bool(
        row_count_ok
    )

    checks["source_pivot_totals"] = bool(
        source_totals_ok
    )

    checks["store_delta_match"] = bool(
        int(
            quarter_trends.iloc[-1]["stores"]
            - quarter_trends.iloc[0]["stores"]
        )
        == int(
            (
                data.loc[complete, "stores_Q4"]
                - data.loc[complete, "stores_Q1"]
            ).sum()
        )
    )

    # ======================================
    # 4. 증가·감소·동일 분포
    # ======================================

    change_labels = ["증가", "감소", "동일"]

    change_counts = (
        data.loc[complete, "change_type"]
        .value_counts()
    )

    change_distribution = pd.DataFrame({
        "change_type": change_labels,
        "count": [
            int(change_counts.get(label, 0))
            for label in change_labels
        ]
    })

    change_distribution["pct"] = (
        change_distribution["count"]
        / n_complete * 100
    ).round(2)

    checks["change_counts_match"] = (
        int(change_distribution["count"].sum())
        == n_complete
        and all(
            int(change_counts.get(label, 0))
            == stats_summary["change_counts"][label]
            for label in change_labels
        )
    )

    # ======================================
    # 5. 12유형 분포
    # ======================================

    counts = (
        data.loc[complete, "combined_type"]
        .value_counts()
    )

    type_distribution = pd.DataFrame({
        "combined_type": ALL_TYPES,
        "count": [
            int(counts.get(label, 0))
            for label in ALL_TYPES
        ]
    })

    type_distribution["pct"] = (
        type_distribution["count"]
        / n_complete * 100
    ).round(2)

    checks["type_counts_match"] = (
        int(type_distribution["count"].sum())
        == n_complete
        and all(
            int(counts.get(label, 0))
            == classification_report["type_counts"][label]
            for label in ALL_TYPES
        )
    )

    # ======================================
    # 6. 상권명·상권 구분 연결
    # ======================================

    metadata_columns = [
        "trdar_cd",
        "trdar_cd_nm",
        "trdar_se_cd_nm"
    ]

    metadata = source[
        metadata_columns
    ].copy()

    consistent = all(
        metadata.groupby("trdar_cd")[col]
        .nunique(dropna=False)
        .le(1)
        .all()
        for col in metadata_columns[1:]
    )

    metadata = (
        metadata
        .drop_duplicates("trdar_cd")
        .sort_values("trdar_cd")
    )

    checks["area_metadata_consistent"] = bool(
        consistent
    )

    checks["area_metadata_coverage"] = (
        set(metadata["trdar_cd"].astype(str))
        == set(data.index.astype(str))
    )

    # ======================================
    # 7. 업종 전체 핵심 지표
    # ======================================

    q1 = int(
        quarter_trends.iloc[0]["stores"]
    )

    q4 = int(
        quarter_trends.iloc[-1]["stores"]
    )

    openings = int(
        quarter_trends.loc[1:, "openings"].sum()
    )

    closings = int(
        quarter_trends.loc[1:, "closings"].sum()
    )

    checks["activity_totals_match"] = (
        openings
        == stats_summary["total_openings_Q2_Q4"]
        and closings
        == stats_summary["total_closings_Q2_Q4"]
    )

    # 모든 기본 QA를 통과해야 산출물을 생성
    if not all(checks.values()):
        failed = [
            name for name, passed in checks.items()
            if not passed
        ]

        raise ValueError(
            f"대시보드 지표 QA 실패: {failed}"
        )

    industry_names = (
        source["svc_induty_cd_nm"]
        .dropna()
        .unique()
    )

    if len(industry_names) != 1:
        raise ValueError(
            "업종명 불일치 또는 누락"
        )

    summary = {
        "industry_code": industry_code,
        "industry_name_source": str(
            industry_names[0]
        ),
        "year": 2025,
        "total_areas": int(len(data)),
        "complete_areas": n_complete,
        "pending_areas": int(
            len(data) - n_complete
        ),
        "stores_Q1": q1,
        "stores_Q4": q4,
        "stores_delta_Q4_Q1": q4 - q1,
        "stores_change_pct": (
            round((q4 - q1) / q1 * 100, 2)
            if q1 else None
        ),
        "openings_Q2_Q4": openings,
        "closings_Q2_Q4": closings,
        "population_rule": (
            "Q1~Q4 자료가 모두 있는 같은 상권 집합"
        ),
        "activity_period": "Q2~Q4"
    }

    qa_log = {
        "executed_at": (
            datetime.now().astimezone().isoformat()
        ),
        "industry_code": industry_code,
        "checks": {
            k: bool(v)
            for k, v in checks.items()
        },
        "status": "PASS"
    }

    return (
        summary,
        quarter_trends,
        change_distribution,
        type_distribution,
        metadata,
        qa_log
    )


# ==========================================
# 8. 직접 실행
# ==========================================

if __name__ == "__main__":

    # ① 원본 적재
    df_raw, load_info = load_data(
        file_path
    )

    # ② 품질검사
    df_checked, quality_report, _ = (
        check_quality(df_raw)
    )

    if quality_report["status"] == "FAIL":
        raise SystemExit(
            "원자료 품질검사 실패"
        )

    # ③ 통계·피벗
    pivot, stats_summary, analysis_metrics = (
        analyze_industry(
            df_checked, INDUSTRY_CODE
        )
    )

    # ④ 12유형 분류
    classified, classification_report = (
        classify_areas(pivot)
    )

    # 대시보드 지표 생성
    (
        summary,
        quarters,
        changes,
        types,
        metadata,
        qa
    ) = build_dashboard_metrics(
        df_checked,
        classified,
        classification_report,
        stats_summary,
        INDUSTRY_CODE
    )

    # 업종별 결과 저장
    output_dir = (
        Path("output")
        / "dashboard_metrics"
        / INDUSTRY_CODE
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    (output_dir / "dashboard_summary.json").write_text(
        json.dumps(
            summary, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )

    quarters.to_csv(
        output_dir / "quarter_trends.csv",
        index=False,
        encoding="utf-8-sig"
    )

    changes.to_csv(
        output_dir / "change_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    types.to_csv(
        output_dir / "type_distribution.csv",
        index=False,
        encoding="utf-8-sig"
    )

    metadata.to_csv(
        output_dir / "area_metadata.csv",
        index=False,
        encoding="utf-8-sig"
    )

    (output_dir / "dashboard_metrics_qa.json").write_text(
        json.dumps(
            qa, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )

    print("대시보드 지표 산출 결과")

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ))

    print("\n분기별 합계")

    print(quarters.to_string(index=False))

    print("\nQA 상태:", qa["status"])
    print("저장 폴더:", output_dir)