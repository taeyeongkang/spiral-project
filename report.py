from report_qa import audit_report_outputs
from dashboard_view import build_dashboard_section, audit_dashboard_outputs

import json
from datetime import datetime
from pathlib import Path
from html import escape

import pandas as pd

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas, ALL_TYPES
from selection import select_cases
from narrative import (
    generate_narratives,
    INDUSTRY_NAMES
)


# ==========================================
# 0. 기본 설정
# ==========================================

# INDUSTRY_CODE = "CS100010"
# INDUSTRY_CODE = "CS100001"
INDUSTRY_CODE = "CS300009"

STORE_COLS = [
    "stores_Q1", "stores_Q2",
    "stores_Q3", "stores_Q4"
]


def generate_report(
    classified_table,
    classification_report,
    selected_cases,
    selection_log,
    case_narratives,
    overall_narrative,
    narrative_qa_log,
    stats_summary,
    input_sha256,
    output_dir,
    dashboard_html=""
):

    output_dir = Path(output_dir)
    checks = {}

    def check(name, condition):
        passed = bool(condition)
        checks[name] = passed

        if not passed:
            raise ValueError(f"⑦ 보고서 QA 실패: {name}")

    # --------------------------------------
    # 1. 상위 단계의 정상 완료 여부
    # --------------------------------------

    check(
        "classification_pass",
        classification_report["status"] == "PASS"
    )

    check(
        "selection_pass",
        selection_log["status"] == "PASS"
    )

    check(
        "narrative_pass",
        narrative_qa_log["status"] == "PASS"
        and all(
            narrative_qa_log["qa_checks"].values()
        )
    )

    df = classified_table.copy()
    complete = df[df["status"] == "complete"]

    total = len(df)
    complete_count = len(complete)
    pending_count = total - complete_count

    # --------------------------------------
    # 2. 전체 통계 재확인
    # --------------------------------------

    check(
        "area_count_balance",
        total == (
            classification_report["total_areas"]
        )
        and complete_count == (
            classification_report["complete_areas"]
        )
        and pending_count == (
            classification_report["pending_areas"]
        )
        and total == stats_summary["total_areas"]
    )

    change_counts = {
        name: int(
            complete["change_type"].eq(name).sum()
        )
        for name in ["증가", "감소", "동일"]
    }

    check(
        "change_count_balance",
        sum(change_counts.values()) == complete_count
    )

    # 12유형별 건수 검산
    type_counts = (
        complete["combined_type"]
        .value_counts()
        .reindex(ALL_TYPES, fill_value=0)
    )

    reported = classification_report["type_counts"]

    check(
        "type_counts_match",
        all(
            int(type_counts[name]) == int(reported[name])
            for name in ALL_TYPES
        )
    )

    check(
        "type_count_balance",
        int(type_counts.sum()) == complete_count
    )

    # --------------------------------------
    # 3. 설명문·선정 사례 대조
    # --------------------------------------

    selected = selected_cases.sort_values(
        "selection_order"
    )

    cases = case_narratives.sort_values(
        "selection_order"
    ).reset_index(drop=True)

    selected_codes = selected.index.astype(str).tolist()
    narrative_codes = cases["trdar_cd"].astype(str).tolist()

    check(
        "selected_count",
        3 <= len(selected_codes) <= 5
        and len(selected_codes) == len(narrative_codes)
        and len(selected_codes) == selection_log["selection_count"]
    )

    check(
        "selected_codes_match",
        selected_codes == narrative_codes
        and len(set(selected_codes)) == len(selected_codes)
    )

    for _, row in cases.iterrows():

        code = str(row["trdar_cd"])
        source = selected.loc[code]

        check(
            f"{code}_selection_match",
            row["selection_type"] == source["selection_type"]
            and row["selection_reason"]
            == source["selection_reason"]
            and row["combined_type"]
            == source["combined_type"]
        )

        for col in STORE_COLS + [
            "openings_Q2_Q4",
            "closings_Q2_Q4"
        ]:
            check(
                f"{code}_{col}_match",
                int(row[col]) == int(source[col])
            )

        check(
            f"{code}_narrative_present",
            isinstance(row["narrative"], str)
            and len(row["narrative"].strip()) > 0
        )

    # --------------------------------------
    # 4. 근거 CSV 구성
    # --------------------------------------

    industry_code = classification_report["industry_code"]

    industry_name = INDUSTRY_NAMES.get(
        industry_code, industry_code
    )

    summary = pd.DataFrame([{
        "industry_code": industry_code,
        "industry_name": industry_name,
        "year": 2025,
        "total_areas": total,
        "complete_areas": complete_count,
        "pending_areas": pending_count,
        "increase_areas": change_counts["증가"],
        "decrease_areas": change_counts["감소"],
        "same_areas": change_counts["동일"],
        "selected_count": len(cases),
        "input_sha256": input_sha256
    }])

    count_table = pd.DataFrame({
        "combined_type": ALL_TYPES,
        "count": [
            int(type_counts[name]) for name in ALL_TYPES
        ],
        "pct": [
            round(int(type_counts[name])
                  / complete_count * 100, 2)
            for name in ALL_TYPES
        ]
    })

    # --------------------------------------
    # 5. HTML 보고서 구성
    # --------------------------------------

    def paragraphs(text):
        return "\n".join(
            f"<p>{escape(part.strip())}</p>"
            for part in text.split("\n\n")
            if part.strip()
        )

    # 업종 전체 통계 표
    summary_table = pd.DataFrame([{
        "전체 상권": f"{total:,}",
        "분류 완료": f"{complete_count:,}",
        "분류 보류": f"{pending_count:,}",
        "증가": f"{change_counts['증가']:,}",
        "감소": f"{change_counts['감소']:,}",
        "동일": f"{change_counts['동일']:,}"
    }]).to_html(index=False, border=0, escape=True)

    # 12유형 분포 표
    display_counts = count_table.rename(columns={
        "combined_type": "12유형",
        "count": "상권 수",
        "pct": "비율(%)"
    })

    count_html = display_counts.to_html(
        index=False, border=0, escape=True
    )

    # 선정 사례 통계 표
    case_columns = [
        "trdar_cd",
        "selection_type",
        "combined_type",
        "stores_Q1",
        "stores_Q2",
        "stores_Q3",
        "stores_Q4",
        "delta_Q4_Q1",
        "openings_Q2_Q4",
        "closings_Q2_Q4"
    ]

    display_cases = cases[case_columns].rename(columns={
        "trdar_cd": "상권 코드",
        "selection_type": "선정 기준",
        "combined_type": "12유형",
        "stores_Q1": "Q1",
        "stores_Q2": "Q2",
        "stores_Q3": "Q3",
        "stores_Q4": "Q4",
        "delta_Q4_Q1": "증감",
        "openings_Q2_Q4": "개업",
        "closings_Q2_Q4": "폐업"
    })

    cases_html = display_cases.to_html(
        index=False, border=0, escape=True
    )

    # 사례별 상세 설명
    case_sections = []

    for _, row in cases.iterrows():

        case_sections.append(
            "<article>"
            f"<h3>{int(row['selection_order'])}. "
            f"{escape(str(row['selection_type']))} "
            f"— {escape(str(row['trdar_cd']))}</h3>"
            f"<p>{escape(str(row['narrative']))}</p>"
            "</article>"
        )

    detailed_narratives = "\n".join(case_sections)

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(industry_name)} 상권 변화 브리핑</title>
<style>
    body {{
        font-family: "Malgun Gothic", Arial, sans-serif;
        margin: 40px auto;
        max-width: 1100px;
        padding: 0 20px;
        line-height: 1.7;
        color: #242424;
    }}
    h1, h2, h3 {{ color: #203b52; }}
    h1 {{ border-bottom: 3px solid #203b52; padding-bottom: 12px; }}
    h2 {{ margin-top: 42px; }}
    table {{
        border-collapse: collapse;
        width: 100%;
        margin: 18px 0;
        font-size: 14px;
    }}
    th, td {{
        border: 1px solid #d5dce2;
        padding: 9px;
        text-align: center;
    }}
    th {{ background: #edf2f6; }}
    article {{
        border-top: 1px solid #d5dce2;
        margin-top: 20px;
    }}
    .meta, .limitations {{
        color: #555;
        font-size: 14px;
    }}
    .scroll-table {{ overflow-x: auto; }}
    @media print {{
        body {{ margin: 15mm; max-width: none; padding: 0; }}
        article {{ break-inside: avoid; }}
    }}
</style>
</head>
<body>

<h1>2025년 서울 상권 변화 브리핑</h1>
<p class="meta">
업종: {escape(industry_name)} ({escape(industry_code)})<br>
자료: 서울시 상권분석서비스(점포-상권), 2025년
</p>

{dashboard_html}

<h2>1. 분석 대상 및 변화 분포</h2>
<div class="scroll-table">{summary_table}</div>
{paragraphs(overall_narrative)}

<h2>2. 12유형별 분류 결과</h2>
<div class="scroll-table">{count_html}</div>

<h2>3. 대조 사례 선정 결과</h2>
<p>Q1 점포 수 20개 이상인 4분기 완비 상권을 대상으로
사전에 정한 기준에 따라 대조 사례를 선정하였다.</p>
<div class="scroll-table">{cases_html}</div>

<h2>4. 사례별 상세 설명</h2>
{detailed_narratives}

<h2>5. 해석상의 한계</h2>
<p class="limitations">
선정 사례는 통계적 대표 표본이나 창업 입지 추천이 아니다.
점포 수와 개·폐업 건수만으로 변화의 원인, 수익성,
미래 성장 가능성을 입증할 수 없다.
</p>

<h2>6. 자료 출처 및 재현 정보</h2>
<p class="meta">
입력 원본 SHA-256:<br>
<code>{escape(input_sha256)}</code>
</p>

</body>
</html>"""

    # --------------------------------------
    # 6. 파일 저장
    # --------------------------------------

    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "analysis_summary.csv"
    counts_path = output_dir / "classification_counts.csv"
    cases_path = output_dir / "selected_cases.csv"
    html_path = output_dir / "report.html"

    summary.to_csv(
        summary_path, index=False, encoding="utf-8-sig"
    )

    count_table.to_csv(
        counts_path, index=False, encoding="utf-8-sig"
    )

    cases.to_csv(
        cases_path, index=False, encoding="utf-8-sig"
    )

    html_path.write_text(html, encoding="utf-8")

    # --------------------------------------
    # 7. 저장 후 기본 검증
    # --------------------------------------

    paths = [
        summary_path,
        counts_path,
        cases_path,
        html_path
    ]

    check(
        "output_files_exist",
        all(p.exists() and p.stat().st_size > 0 for p in paths)
    )

    read_summary = pd.read_csv(summary_path)
    read_counts = pd.read_csv(counts_path)
    read_cases = pd.read_csv(
        cases_path, dtype={"trdar_cd": str}
    )

    check(
        "saved_summary_match",
        int(read_summary.loc[0, "total_areas"]) == total
        and int(read_summary.loc[0, "complete_areas"])
        == complete_count
        and int(read_summary.loc[0, "pending_areas"])
        == pending_count
    )

    check(
        "saved_type_counts_match",
        read_counts["count"].astype(int).tolist()
        == count_table["count"].tolist()
        and int(read_counts["count"].sum()) == complete_count
    )

    check(
        "saved_cases_match",
        read_cases["trdar_cd"].tolist() == narrative_codes
        and read_cases["selection_reason"].tolist()
        == cases["selection_reason"].tolist()
        and all(
            read_cases[col].astype(int).tolist()
            == cases[col].astype(int).tolist()
            for col in STORE_COLS + [
                "openings_Q2_Q4",
                "closings_Q2_Q4"
            ]
        )
    )

    saved_html = html_path.read_text(encoding="utf-8")

    check(
        "html_basic_structure",
        "<!DOCTYPE html>" in saved_html
        and "12유형별 분류 결과" in saved_html
        and "대조 사례 선정 결과" in saved_html
        and escape(industry_name) in saved_html
    )

    # 이번 단계에서는 실제 HTML 수치의 독립 파싱은
    # 아직 수행하지 않음. ⑦-2의 검증 대상으로 남김.

    # 저장된 HTML과 CSV를 다시 읽어 최종 검증
    audit_result = audit_report_outputs(
        output_dir,
        expected_industry=industry_code,
        expected_sha256=input_sha256,
        verify_log=False
    )

    check(
        "saved_report_audit",
        audit_result["status"] == "PASS"
    )

    if dashboard_html:
        dashboard_audit = audit_dashboard_outputs(
            output_dir, expected_industry=industry_code,
            expected_sha256=input_sha256
        )
        check("saved_dashboard_audit", dashboard_audit["status"] == "PASS")

    qa_log = {        
        "executed_at": datetime.now().astimezone().isoformat(),
        "industry_code": industry_code,
        "input_sha256": input_sha256,
        "total_areas": total,
        "complete_areas": complete_count,
        "pending_areas": pending_count,
        "selected_count": len(cases),
        "checks": checks,
        "status": "PASS",
        "validation_scope": (
            "상위 단계 검산, 근거 CSV 검증, "
            "저장된 HTML 표·설명문·대시보드 차트 대조"
        ),
        "remaining_validation": (
            "미사용 업종 적용, 최종 화면 육안 검사, "
            "신규 SVG 변조에 대한 추가 오류 주입 시험"
        )
    }

    return qa_log


# ==========================================
# 8. 전체 파이프라인 실행
# ==========================================

if __name__ == "__main__":

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        Path("output")
        / "report"
        / INDUSTRY_CODE
        / run_id
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ① 적재
        df_raw, load_info = load_data(file_path)

        # ② 품질검사
        df_checked, quality_report, anomaly_log = (
            check_quality(df_raw)
        )

        if quality_report["status"] == "FAIL":
            raise ValueError("② 품질검사 실패")

        # ③ 통계
        pivot, stats_summary, analysis_metrics = (
            analyze_industry(df_checked, INDUSTRY_CODE)
        )

        # ④ 12유형 분류
        classified, classification_report = (
            classify_areas(pivot)
        )

        classification_report = dict(
            classification_report
        )
        classification_report["industry_code"] = (
            INDUSTRY_CODE
        )

        # ⑤ 사례 선정
        selected, selection_log = select_cases(classified)

        if selection_log["status"] != "PASS":
            raise ValueError("⑤ 사례 선정 기준 미충족")

        # ⑥ 설명문
        cases, overall, narrative_qa = generate_narratives(
            classified,
            classification_report,
            selected,
            stats_summary
        )

        # 대시보드 지표 및 HTML 시각화 구성
        dashboard_html = build_dashboard_section(
            df_checked, classified, classification_report,
            stats_summary, cases, INDUSTRY_CODE,
            load_info["sha256"], output_dir
        )

        # ⑦ 보고서
        qa_log = generate_report(
            classified,
            classification_report,
            selected,
            selection_log,
            cases,
            overall,
            narrative_qa,
            stats_summary,
            load_info["sha256"],
            output_dir,
            dashboard_html=dashboard_html
        )

        # 마지막에 PASS 기록
        (output_dir / "qa_log.json").write_text(
            json.dumps(
                qa_log, ensure_ascii=False, indent=4
            ),
            encoding="utf-8"
        )

        print("⑦ HTML 브리핑 생성 완료")
        print("업종:", INDUSTRY_CODE)
        print("QA 상태:", qa_log["status"])
        print("출력 폴더:", output_dir)
        print("결과 파일: report.html 및 근거 CSV·JSON")

    except Exception as e:

        fail_log = {
            "executed_at": (
                datetime.now().astimezone().isoformat()
            ),
            "industry_code": INDUSTRY_CODE,
            "status": "FAIL",
            "error": str(e)
        }

        (output_dir / "qa_log.json").write_text(
            json.dumps(
                fail_log, ensure_ascii=False, indent=4
            ),
            encoding="utf-8"
        )

        print("⑦ 보고서 생성 실패:", e)
        raise