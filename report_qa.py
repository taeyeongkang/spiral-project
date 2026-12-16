
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd


# ==========================================
# 1. HTML 표와 사례 설명문 추출
# ==========================================

class ReportHTMLParser(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)

        self.tables = []
        self.articles = []

        self.table = None
        self.row = None
        self.cell = None

        self.article = None
        self.article_paragraph = None

    def handle_starttag(self, tag, attrs):

        if tag == "table":
            self.table = []

        elif tag == "tr" and self.table is not None:
            self.row = []

        elif tag in ("th", "td") and self.row is not None:
            self.cell = []

        elif tag == "article":
            self.article = []

        elif tag == "p" and self.article is not None:
            self.article_paragraph = []

    def handle_data(self, data):

        if self.cell is not None:
            self.cell.append(data)

        if self.article_paragraph is not None:
            self.article_paragraph.append(data)

    def handle_endtag(self, tag):

        if tag in ("th", "td") and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None

        elif tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None

        elif tag == "table" and self.table is not None:
            self.tables.append(self.table)
            self.table = None

        elif tag == "p" and self.article_paragraph is not None:
            self.article.append(
                "".join(self.article_paragraph).strip()
            )
            self.article_paragraph = None

        elif tag == "article" and self.article is not None:
            self.articles.append("\n".join(self.article))
            self.article = None


# ==========================================
# 2. 저장된 보고서 최종 검증
# ==========================================

def audit_report_outputs(
    report_dir,
    expected_industry=None,
    expected_sha256=None,
    verify_log=True
):

    folder = Path(report_dir)
    checks = {}

    def require(name, condition):

        checks[name] = bool(condition)

        if not condition:
            raise ValueError(
                f"⑦ 최종 QA 실패: {name}"
            )

    # --------------------------------------
    # 3. 필수 파일 존재 여부
    # --------------------------------------

    files = [
        "report.html",
        "analysis_summary.csv",
        "classification_counts.csv",
        "selected_cases.csv"
    ]

    if verify_log:
        files.append("qa_log.json")

    require(
        "required_files",
        all(
            (folder / name).is_file()
            and (folder / name).stat().st_size > 0
            for name in files
        )
    )

    # --------------------------------------
    # 4. 근거 CSV 다시 읽기
    # --------------------------------------

    summary = pd.read_csv(
        folder / "analysis_summary.csv",
        dtype={"industry_code": str}
    )

    counts = pd.read_csv(
        folder / "classification_counts.csv"
    )

    cases = pd.read_csv(
        folder / "selected_cases.csv",
        dtype={"trdar_cd": str}
    )

    require(
        "summary_columns",
        len(summary) == 1
        and {
            "industry_code", "industry_name", "year",
            "total_areas", "complete_areas",
            "pending_areas", "increase_areas",
            "decrease_areas", "same_areas",
            "selected_count", "input_sha256"
        }.issubset(summary.columns)
    )

    require(
        "counts_columns",
        {
            "combined_type", "count", "pct"
        }.issubset(counts.columns)
    )

    case_columns = {
        "trdar_cd", "selection_order",
        "selection_type", "combined_type",
        "stores_Q1", "stores_Q2",
        "stores_Q3", "stores_Q4",
        "delta_Q4_Q1",
        "openings_Q2_Q4", "closings_Q2_Q4",
        "selection_reason", "narrative"
    }

    require(
        "cases_columns",
        case_columns.issubset(cases.columns)
    )

    # --------------------------------------
    # 5. 전체 통계 검증
    # --------------------------------------

    meta = summary.iloc[0]

    code = str(meta["industry_code"])
    sha = str(meta["input_sha256"])

    total = int(meta["total_areas"])
    complete = int(meta["complete_areas"])
    pending = int(meta["pending_areas"])

    changes = [
        int(meta[f"{name}_areas"])
        for name in ["increase", "decrease", "same"]
    ]

    selected_count = int(meta["selected_count"])

    require(
        "source_identity",
        re.fullmatch(r"[0-9a-f]{64}", sha) is not None
        and (
            expected_industry is None
            or code == expected_industry
        )
        and (
            expected_sha256 is None
            or sha == expected_sha256
        )
        and int(meta["year"]) == 2025
    )

    require(
        "summary_balance",
        total == complete + pending
        and sum(changes) == complete
        and complete > 0
        and 3 <= selected_count <= 5
    )

    # --------------------------------------
    # 6. 12유형별 CSV 검증
    # --------------------------------------

    change_words = ["증가", "감소", "동일"]

    activity_words = [
        "개·폐업 모두",
        "개업만",
        "폐업만",
        "활동 없음"
    ]

    expected_types = [
        f"{change} × {activity}"
        for change in change_words
        for activity in activity_words
    ]

    require(
        "csv_type_labels",
        counts["combined_type"].tolist()
        == expected_types
        and counts["combined_type"].is_unique
    )

    count_values = [
        int(value) for value in counts["count"]
    ]

    grouped_counts = [
        sum(count_values[i * 4:(i + 1) * 4])
        for i in range(3)
    ]

    require(
        "csv_type_balance",
        all(value >= 0 for value in count_values)
        and sum(count_values) == complete
        and grouped_counts == changes
    )

    require(
        "csv_type_pct",
        all(
            abs(
                float(row["pct"])
                - round(
                    int(row["count"]) / complete * 100,
                    2
                )
            ) < 1e-8
            for _, row in counts.iterrows()
        )
    )

    # --------------------------------------
    # 7. 선정 사례 CSV 검증
    # --------------------------------------

    require(
        "csv_case_balance",
        len(cases) == selected_count
        and cases["trdar_cd"].notna().all()
        and cases["trdar_cd"].is_unique
        and cases["selection_type"].is_unique
        and cases["selection_order"].astype(int).tolist()
        == list(range(1, selected_count + 1))
        and all(
            int(row["stores_Q1"]) >= 20
            and int(row["delta_Q4_Q1"])
            == (
                int(row["stores_Q4"])
                - int(row["stores_Q1"])
            )
            for _, row in cases.iterrows()
        )
    )

    # --------------------------------------
    # 8. 실제 HTML 읽기
    # --------------------------------------

    raw_html = (
        folder / "report.html"
    ).read_text(encoding="utf-8")

    parser = ReportHTMLParser()
    parser.feed(raw_html)

    require(
        "html_structure",
        "<!DOCTYPE html>" in raw_html
        and len(parser.tables) == 3
        and len(parser.articles) == selected_count
        and f"({code})" in raw_html
        and sha in raw_html
    )

    # --------------------------------------
    # 9. HTML 전체 통계표 대조
    # --------------------------------------

    expected_summary = [
        [
            "전체 상권", "분류 완료", "분류 보류",
            "증가", "감소", "동일"
        ],
        [
            f"{value:,}"
            for value in [
                total, complete, pending
            ] + changes
        ]
    ]

    require(
        "html_summary_table",
        parser.tables[0] == expected_summary
    )

    # --------------------------------------
    # 10. HTML 12유형표 대조
    # --------------------------------------

    expected_counts_table = [
        ["12유형", "상권 수", "비율(%)"]
    ]

    for _, row in counts.iterrows():

        expected_counts_table.append([
            str(row["combined_type"]),
            str(int(row["count"])),
            f'{float(row["pct"]):.2f}'
        ])

    require(
        "html_type_table",
        parser.tables[1] == expected_counts_table
    )

    # --------------------------------------
    # 11. HTML 선정 사례표 대조
    # --------------------------------------

    expected_case_table = [[
        "상권 코드", "선정 기준", "12유형",
        "Q1", "Q2", "Q3", "Q4",
        "증감", "개업", "폐업"
    ]]

    numeric_case_cols = [
        "stores_Q1",
        "stores_Q2",
        "stores_Q3",
        "stores_Q4",
        "delta_Q4_Q1",
        "openings_Q2_Q4",
        "closings_Q2_Q4"
    ]

    for _, row in cases.iterrows():

        expected_case_table.append(
            [
                str(row["trdar_cd"]),
                str(row["selection_type"]),
                str(row["combined_type"])
            ]
            + [
                str(int(row[col]))
                for col in numeric_case_cols
            ]
        )

    require(
        "html_case_table",
        parser.tables[2] == expected_case_table
    )

    # --------------------------------------
    # 12. HTML 사례별 설명문 대조
    # --------------------------------------

    require(
        "html_case_narratives",
        parser.articles
        == cases["narrative"].astype(str).tolist()
    )

    # --------------------------------------
    # 13. HTML 전체 설명문 주요 수치
    # --------------------------------------

    expected_overall = [
        f"전체 분석 대상은 {total:,}개 상권",
        f"이 중 {complete:,}개 상권",
        f"나머지 {pending:,}개 상권"
    ]

    for label, value in zip(
        ["증가", "감소", "동일"],
        changes
    ):
        expected_overall.append(
            f"{label}한 상권은 "
            f"{value:,}곳({value / complete * 100:.2f}%)"
        )

    require(
        "html_overall_narrative",
        all(
            fragment in raw_html
            for fragment in expected_overall
        )
    )

    # --------------------------------------
    # 14. 최종 QA 로그 확인
    # --------------------------------------

    if verify_log:

        log = json.loads(
            (folder / "qa_log.json").read_text(
                encoding="utf-8"
            )
        )

        require(
            "qa_log_pass",
            log.get("status") == "PASS"
            and isinstance(log.get("checks"), dict)
            and all(
                value is True
                for value in log["checks"].values()
            )
            and log["checks"].get(
                "saved_report_audit"
            ) is True
        )

        require(
            "qa_log_match",
            log.get("industry_code") == code
            and log.get("input_sha256") == sha
            and log.get("total_areas") == total
            and log.get("complete_areas") == complete
            and log.get("pending_areas") == pending
            and log.get("selected_count") == selected_count
        )

    return {
        "status": "PASS",
        "checks": checks,
        "industry_code": code,
        "selected_count": selected_count
    }
