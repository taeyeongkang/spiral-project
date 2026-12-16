
import json
import shutil
import tempfile

from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas
from selection import select_cases
from narrative import generate_narratives
from report import generate_report
from report_qa import audit_report_outputs


# ==========================================
# 0. 기본 설정
# ==========================================

REPORT_ROOT = Path("output") / "report"

EXPECTED_SHA256 = (
    "afe3c49336e4c64e3e4066db1bb61034ab7c238916ff473a37d7667fbb4e1d68"
)

FILES = [
    "report.html",
    "analysis_summary.csv",
    "classification_counts.csv",
    "selected_cases.csv",
    "qa_log.json"
]

results = []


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


def expect_error(function, expected_check):

    expected_message = (
        f"⑦ 최종 QA 실패: {expected_check}"
    )

    try:
        function()

    except ValueError as e:

        if str(e) != expected_message:
            raise AssertionError(
                f"예상한 오류와 다름: {e}"
            )

        return expected_check

    raise AssertionError(
        f"오류를 탐지하지 못함: {expected_check}"
    )


# ==========================================
# 1. 최근 정상 보고서 폴더 검색
# ==========================================

def find_latest_run(industry_code):

    base = REPORT_ROOT / industry_code

    if not base.is_dir():
        raise FileNotFoundError(
            f"보고서 폴더 없음: {base}"
        )

    folders = sorted(
        [
            p for p in base.iterdir()
            if p.is_dir()
        ],
        reverse=True
    )

    for folder in folders:

        log_path = folder / "qa_log.json"

        if not log_path.is_file():
            continue

        log = json.loads(
            log_path.read_text(encoding="utf-8")
        )

        if (
            log.get("status") == "PASS"
            and log.get("checks", {}).get(
                "saved_report_audit"
            ) is True
        ):
            return folder

    raise FileNotFoundError(
        f"{industry_code}: 최종 QA 통과 폴더 없음"
    )


coffee_dir = find_latest_run("CS100010")
korean_dir = find_latest_run("CS100001")


# ==========================================
# 2. 정상 보고서 검사
# ==========================================

def test_normal(folder, industry_code):

    result = audit_report_outputs(
        folder,
        expected_industry=industry_code,
        expected_sha256=EXPECTED_SHA256,
        verify_log=True
    )

    assert result["status"] == "PASS"
    assert all(result["checks"].values())
    assert result["selected_count"] == 5

    return f"{industry_code}: 보고서 정합성 확인"


run_test(
    "① 커피·음료 정상 보고서",
    lambda: test_normal(
        coffee_dir, "CS100010"
    )
)

run_test(
    "② 한식음식점 정상 보고서",
    lambda: test_normal(
        korean_dir, "CS100001"
    )
)


# ==========================================
# 3. 임시 복사본을 이용한 오류 주입
# ==========================================

def test_corruption(mutate, expected_check):

    with tempfile.TemporaryDirectory() as temp:

        target = Path(temp)

        # 한식음식점 정상 보고서 복사
        for name in FILES:
            shutil.copy2(
                korean_dir / name,
                target / name
            )

        # 복사본에만 오류 주입
        mutate(target)

        return expect_error(
            lambda: audit_report_outputs(
                target,
                expected_industry="CS100001",
                expected_sha256=EXPECTED_SHA256,
                verify_log=True
            ),
            expected_check
        )


def replace_html(old_text, new_text):

    def mutate(folder):

        path = folder / "report.html"
        html = path.read_text(encoding="utf-8")

        if old_text not in html:
            raise AssertionError(
                f"변경할 문자열이 없습니다: {old_text}"
            )

        html = html.replace(
            old_text, new_text, 1
        )

        path.write_text(
            html, encoding="utf-8"
        )

    return mutate


# ==========================================
# 시험 3. HTML 전체 상권 수 변조
# ==========================================

run_test(
    "③ HTML 전체 통계 불일치",
    lambda: test_corruption(
        replace_html(
            "<td>1,575</td>",
            "<td>1,576</td>"
        ),
        "html_summary_table"
    )
)


# ==========================================
# 시험 4. HTML 유형별 건수 변조
# ==========================================

run_test(
    "④ HTML 유형별 건수 불일치",
    lambda: test_corruption(
        replace_html(
            "<td>349</td>",
            "<td>350</td>"
        ),
        "html_type_table"
    )
)


# ==========================================
# 시험 5. HTML 사례 점포 수 변조
# ==========================================

run_test(
    "⑤ HTML 사례 수치 불일치",
    lambda: test_corruption(
        replace_html(
            "<td>493</td>",
            "<td>494</td>"
        ),
        "html_case_table"
    )
)


# ==========================================
# 시험 6. HTML 사례 설명문 변조
# ==========================================

run_test(
    "⑥ HTML 사례 설명문 불일치",
    lambda: test_corruption(
        replace_html(
            "선정 근거는 증가 21개",
            "선정 근거는 증가 22개"
        ),
        "html_case_narratives"
    )
)


# ==========================================
# 시험 7. HTML 전체 설명문 변조
# ==========================================

run_test(
    "⑦ HTML 전체 설명문 불일치",
    lambda: test_corruption(
        replace_html(
            "전체 분석 대상은 1,575개 상권",
            "전체 분석 대상은 1,576개 상권"
        ),
        "html_overall_narrative"
    )
)


# ==========================================
# 시험 8. 유형별 CSV 수치 변조
# ==========================================

def corrupt_type_csv(folder):

    path = folder / "classification_counts.csv"

    df = pd.read_csv(path)

    # 첫 유형을 1 증가, 둘째 유형을 1 감소
    # 전체 합계와 변화 유형 소계는 유지
    df.loc[0, "count"] += 1
    df.loc[1, "count"] -= 1

    df["pct"] = (
        df["count"] / 1571 * 100
    ).round(2)

    assert df["count"].sum() == 1571

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


run_test(
    "⑧ 유형별 CSV 불일치",
    lambda: test_corruption(
        corrupt_type_csv,
        "html_type_table"
    )
)


# ==========================================
# 시험 9. 선정 사례 CSV 변조
# ==========================================

def corrupt_case_csv(folder):

    path = folder / "selected_cases.csv"

    df = pd.read_csv(
        path,
        dtype={"trdar_cd": str}
    )

    df.loc[0, "stores_Q4"] += 1
    df.loc[0, "delta_Q4_Q1"] += 1

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


run_test(
    "⑨ 선정 사례 CSV 불일치",
    lambda: test_corruption(
        corrupt_case_csv,
        "html_case_table"
    )
)


# ==========================================
# 시험 10. HTML 파일 누락
# ==========================================

def remove_html(folder):

    (folder / "report.html").unlink()


run_test(
    "⑩ 필수 HTML 파일 누락",
    lambda: test_corruption(
        remove_html,
        "required_files"
    )
)


# ==========================================
# 시험 11. QA 로그 실패 상태 주입
# ==========================================

def corrupt_qa_log(folder):

    path = folder / "qa_log.json"

    log = json.loads(
        path.read_text(encoding="utf-8")
    )

    log["status"] = "FAIL"

    path.write_text(
        json.dumps(
            log,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )


run_test(
    "⑪ 실패 QA 로그 차단",
    lambda: test_corruption(
        corrupt_qa_log,
        "qa_log_pass"
    )
)


# ==========================================
# 시험 12. 보고서 생성 전 유형 건수 변조
# ==========================================

def test_bad_report_input():

    df_raw, load_info = load_data(file_path)

    df_checked, quality_report, _ = (
        check_quality(df_raw)
    )

    assert quality_report["status"] != "FAIL"

    pivot, stats, _ = analyze_industry(
        df_checked, "CS100010"
    )

    classified, report = classify_areas(pivot)

    report = deepcopy(report)
    report["industry_code"] = "CS100010"

    selected, selection_log = select_cases(
        classified
    )

    cases, overall, narrative_qa = (
        generate_narratives(
            classified,
            report,
            selected,
            stats
        )
    )

    # 전체 합계는 유지하면서 유형별 건수 조작
    bad_report = deepcopy(report)

    counts = bad_report["type_counts"]

    nonzero = [
        label for label, count in counts.items()
        if count > 0
    ]

    assert len(nonzero) >= 2

    first, second = nonzero[:2]

    old_total = sum(counts.values())

    counts[first] += 1
    counts[second] -= 1

    assert sum(counts.values()) == old_total

    with tempfile.TemporaryDirectory() as temp:

        try:
            generate_report(
                classified,
                bad_report,
                selected,
                selection_log,
                cases,
                overall,
                narrative_qa,
                stats,
                load_info["sha256"],
                temp
            )

        except ValueError as e:

            expected = (
                "⑦ 보고서 QA 실패: type_counts_match"
            )

            if str(e) != expected:
                raise AssertionError(
                    f"예상한 오류와 다름: {e}"
                )

        else:
            raise AssertionError(
                "유형별 건수 오류를 탐지하지 못했습니다."
            )

        # 정상 QA 결과가 생성되지 않아야 함
        assert not (
            Path(temp) / "qa_log.json"
        ).exists()

    return "잘못된 유형 건수의 보고서 생성 차단"


run_test(
    "⑫ 보고서 입력 수치 오류 차단",
    test_bad_report_input
)


# ==========================================
# 최종 결과 정리 및 저장
# ==========================================

passed = sum(
    result["status"] == "PASS"
    for result in results
)

test_report = {
    "executed_at": (
        datetime.now().astimezone().isoformat()
    ),
    "input_sha256": EXPECTED_SHA256,
    "tested_industries": [
        "CS100010",
        "CS100001"
    ],
    "total_tests": len(results),
    "passed": passed,
    "failed": len(results) - passed,
    "status": (
        "PASS" if passed == len(results)
        else "FAIL"
    ),
    "results": results
}

output_dir = Path("output") / "tests"
output_dir.mkdir(parents=True, exist_ok=True)

result_path = (
    output_dir / "test_report_results.json"
)

result_path.write_text(
    json.dumps(
        test_report,
        ensure_ascii=False,
        indent=4
    ),
    encoding="utf-8"
)

print("\n========== ⑦ 최종 보고서 시험 ==========")
print(f"통과: {passed} / {len(results)}")
print("전체 상태:", test_report["status"])
print("시험 결과 저장 완료")

if test_report["status"] == "FAIL":
    raise SystemExit("⑦ 최종 보고서 시험 실패")