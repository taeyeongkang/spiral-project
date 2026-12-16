
import json
from pathlib import Path
import pandas as pd

from load_data import load_data, file_path

# 검사 기준
KEYS = ["stdr_yyqu_cd", "trdar_cd", "svc_induty_cd"]
PAIR = ["trdar_cd", "svc_induty_cd"]
QUARTERS = {"20251", "20252", "20253", "20254"}

CORE_NUMERIC = [
    "similr_induty_stor_co",
    "opbiz_stor_co",
    "clsbiz_stor_co"
]

OPTIONAL_NUMERIC = [
    "stor_co", "frc_stor_co", "opbiz_rt", "clsbiz_rt"
]

LOG_COLUMNS = KEYS + [
    "issue_code", "severity", "source_row_present"
]


def check_quality(df_raw):

    # 1. 원본 보존 및 검사 준비
    df_checked = df_raw.copy()
    logs = []
    issue_counts = {}
    fatal = False

    # 예외를 기록하는 내부 함수
    def log_mask(mask, issue_code, severity):
        nonlocal fatal

        mask = mask.fillna(False)
        count = int(mask.sum())

        if count == 0:
            return

        issue_counts[issue_code] = count

        rows = df_checked.loc[mask, KEYS].copy()
        rows["issue_code"] = issue_code
        rows["severity"] = severity
        rows["source_row_present"] = True
        logs.append(rows[LOG_COLUMNS])

        if severity == "FAIL":
            fatal = True

    # 2. 필수 열 확인
    required = KEYS + CORE_NUMERIC
    missing_cols = [
        col for col in required
        if col not in df_checked.columns
    ]

    if missing_cols:
        raise ValueError(
            f"품질검사 필수 열 누락: {missing_cols}"
        )

    # 3. 식별키 결측 및 중복 검사
    for col in KEYS:
        blank = (
            df_checked[col].isna() |
            df_checked[col].astype("string").str.strip().eq("")
        )

        log_mask(blank, f"missing_key_{col}", "FAIL")
        df_checked[col] = df_checked[col].astype("string")

    log_mask(
        df_checked.duplicated(KEYS, keep=False),
        "duplicate_key",
        "FAIL"
    )

    # 4. 유효 분기 검사
    log_mask(
        ~df_checked["stdr_yyqu_cd"].isin(QUARTERS),
        "unexpected_quarter",
        "FAIL"
    )

    # 5. 수치형 열 검사
    for col in CORE_NUMERIC + OPTIONAL_NUMERIC:

        if col not in df_checked.columns:
            issue_counts[f"missing_optional_column_{col}"] = 1
            continue

        converted = pd.to_numeric(
            df_checked[col], errors="coerce"
        )

        severity = "FAIL" if col in CORE_NUMERIC else "WARN"

        log_mask(
            converted.isna() | (converted < 0),
            f"invalid_numeric_{col}",
            severity
        )

        df_checked[col] = converted

    # 6. 전체점포수 산술 정합성
    if not fatal and {
        "stor_co", "frc_stor_co"
    }.issubset(df_checked.columns):

        log_mask(
            df_checked["similr_induty_stor_co"] !=
            df_checked["stor_co"] + df_checked["frc_stor_co"],
            "store_total_mismatch",
            "FAIL"
        )

    report = {
        "rows": int(len(df_checked)),
        "columns_in_original": int(len(df_raw.columns)),
        "issue_counts": issue_counts
    }

    # 치명적 오류가 없으면 나머지 검사 진행
    if not fatal:

        # 7. 분기 완비 검사
        quarter_sets = df_checked.groupby(
            PAIR
        )["stdr_yyqu_cd"].agg(set)

        pending = quarter_sets[
            quarter_sets.map(len) < 4
        ]

        missing_records = []

        for (trdar, industry), present in pending.items():
            for quarter in sorted(QUARTERS - present):
                missing_records.append({
                    "stdr_yyqu_cd": quarter,
                    "trdar_cd": trdar,
                    "svc_induty_cd": industry,
                    "issue_code": "missing_quarter",
                    "severity": "WARN",
                    "source_row_present": False
                })

        if missing_records:
            logs.append(
                pd.DataFrame(missing_records)[LOG_COLUMNS]
            )
            issue_counts["missing_quarter"] = len(missing_records)

        complete_count = int(
            (quarter_sets.map(len) == 4).sum()
        )
        pending_count = len(pending)

        quarter_count = df_checked.groupby(
            PAIR
        )["stdr_yyqu_cd"].transform("nunique")

        df_checked["quarter_status"] = (
            quarter_count.eq(4).map({
                True: "complete",
                False: "pending"
            })
        )

        report.update({
            "total_pairs": len(quarter_sets),
            "complete_pairs": complete_count,
            "pending_pairs": pending_count,
            "missing_quarter_records": len(missing_records)
        })

        # 8. 개업 건수와 개업률 예외
        if "opbiz_rt" in df_checked.columns:
            log_mask(
                (df_checked["opbiz_stor_co"] > 0) &
                (df_checked["opbiz_rt"] == 0),
                "opening_count_positive_rate_zero",
                "WARN"
            )

        # 9. 폐업 건수와 폐업률 예외
        if "clsbiz_rt" in df_checked.columns:
            log_mask(
                (df_checked["clsbiz_stor_co"] > 0) &
                (df_checked["clsbiz_rt"] == 0),
                "closing_count_positive_rate_zero",
                "WARN"
            )

        # 10. 점포수 0인데 폐업 건수가 있는 경우
        log_mask(
            (df_checked["similr_induty_stor_co"] == 0) &
            (df_checked["clsbiz_stor_co"] > 0),
            "zero_store_positive_closing",
            "WARN"
        )

        # 11. 비율 100 초과 경고
        if "opbiz_rt" in df_checked.columns:
            log_mask(
                df_checked["opbiz_rt"] > 100,
                "opening_rate_over_100",
                "WARN"
            )

        if "clsbiz_rt" in df_checked.columns:
            log_mask(
                df_checked["clsbiz_rt"] > 100,
                "closing_rate_over_100",
                "WARN"
            )

    # 12. 종합 판정
    report["status"] = (
        "FAIL" if fatal else
        "WARN" if issue_counts else
        "PASS"
    )

    anomaly_log = (
        pd.concat(logs, ignore_index=True)
        if logs else pd.DataFrame(columns=LOG_COLUMNS)
    )

    return df_checked, report, anomaly_log


# 직접 실행할 때만 작동
if __name__ == "__main__":

    df_raw, load_info = load_data(file_path)

    df_checked, quality_report, anomaly_log = (
        check_quality(df_raw)
    )

    quality_report["input_sha256"] = load_info["sha256"]

    # 결과 저장 폴더
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    # JSON 검사 보고서
    with open(
        output_dir / "quality_report.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            quality_report,
            f,
            ensure_ascii=False,
            indent=4
        )

    # CSV 예외 목록
    anomaly_log.to_csv(
        output_dir / "anomaly_log.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("품질검사 결과")
    print(json.dumps(
        quality_report,
        ensure_ascii=False,
        indent=4
    ))

    print(f"예외 로그 행 수: {len(anomaly_log):,}")

    if quality_report["status"] == "FAIL":
        raise SystemExit(
            "품질검사 FAIL: 다음 단계 진행 중단"
        )