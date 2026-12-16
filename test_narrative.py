
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas
from selection import select_cases
from narrative import generate_narratives


# ==========================================
# 0. 공통 준비
# ==========================================

df_raw, load_info = load_data(file_path)

df_checked, quality_report, _ = check_quality(df_raw)

if quality_report["status"] == "FAIL":
    raise SystemExit("② 원본 품질검사 실패")

results = []


def prepare_industry(industry_code):
    """업종별 ③~⑤ 결과를 준비"""

    pivot, stats, _ = analyze_industry(
        df_checked, industry_code
    )

    classified, report = classify_areas(pivot)

    report = deepcopy(report)
    report["industry_code"] = industry_code

    selected, selection_log = select_cases(classified)

    if selection_log["status"] != "PASS":
        raise ValueError("⑤ 사례 선정 PASS 조건 미충족")

    return classified, report, selected, stats


# 두 업종의 검증 기준 데이터
coffee = prepare_industry("CS100010")
korean = prepare_industry("CS100001")


def copy_coffee():
    """원본 검증 데이터를 훼손하지 않고 복사"""

    classified, report, selected, stats = coffee

    return (
        classified.copy(deep=True),
        deepcopy(report),
        selected.copy(deep=True),
        deepcopy(stats)
    )


def run_test(name, test_function):
    try:
        detail = test_function()

        results.append({
            "test": name,
            "status": "PASS",
            "detail": detail
        })

        print(f"{name}: PASS")

    except Exception as e:

        results.append({
            "test": name,
            "status": "FAIL",
            "detail": str(e)
        })

        print(f"{name}: FAIL ({e})")


def expect_qa_error(data, expected_check):
    """예상한 QA 오류가 발생해야 통과"""

    expected_message = (
        f"⑥ 설명문 QA 실패: {expected_check}"
    )

    try:
        generate_narratives(*data)

    except ValueError as e:

        if expected_message not in str(e):
            raise AssertionError(
                f"예상한 QA 오류와 다름: {e}"
            )

        return expected_check

    raise AssertionError(
        f"오류를 탐지하지 못함: {expected_check}"
    )


# ==========================================
# 시험 1·2. 실제 업종 정상 재생성
# ==========================================

def test_normal_industry(
    data, industry_code, expected_total,
    expected_complete, expected_pending,
    expected_codes
):
    classified, report, selected, stats = data

    cases, overall, qa_log = generate_narratives(
        classified, report, selected, stats
    )

    assert qa_log["status"] == "PASS"
    assert all(qa_log["qa_checks"].values())

    assert qa_log["industry_code"] == industry_code
    assert qa_log["total_areas"] == expected_total
    assert qa_log["complete_areas"] == expected_complete
    assert qa_log["pending_areas"] == expected_pending

    assert len(cases) == len(expected_codes)

    assert (
        cases["trdar_cd"].astype(str).tolist()
        == expected_codes
    )

    # 전체 설명문의 건수 검증
    assert f"{expected_total:,}개 상권" in overall
    assert f"{expected_complete:,}개 상권" in overall
    assert f"{expected_pending:,}개 상권" in overall

    # 사례별 설명문의 주요 수치와 입력 대조
    for _, row in cases.iterrows():

        area = str(row["trdar_cd"])
        text = row["narrative"]
        source = classified.loc[area]

        assert row["combined_type"] == source["combined_type"]

        for i in range(1, 5):
            count = int(source[f"stores_Q{i}"])

            assert row[f"stores_Q{i}"] == count

            assert (
                f"{i}분기 {count}개" in text
            )

        opening = int(source["openings_Q2_Q4"])
        closing = int(source["closings_Q2_Q4"])

        assert f"개업 {opening}건" in text
        assert f"폐업 {closing}건" in text

        assert row["selection_reason"] in text

    return (
        f"{industry_code}: 설명문 {len(cases)}건, "
        "수치·선정 이유 일치"
    )


run_test(
    "① 커피·음료 정상 생성",
    lambda: test_normal_industry(
        coffee,
        "CS100010",
        1531, 1511, 20,
        [
            "3120030", "3120055", "3120072",
            "3110062", "3120025"
        ]
    )
)

run_test(
    "② 한식음식점 정상 생성",
    lambda: test_normal_industry(
        korean,
        "CS100001",
        1575, 1571, 4,
        [
            "3120149", "3120197", "3120243",
            "3130052", "3110273"
        ]
    )
)


# ==========================================
# 시험 3. 점포 수 불일치 주입
# ==========================================

def test_wrong_store_count():

    classified, report, selected, stats = copy_coffee()

    target = selected.index[0]

    selected.loc[target, "stores_Q4"] += 1

    return expect_qa_error(
        (classified, report, selected, stats),
        f"{target}_source_match"
    )


run_test(
    "③ 점포 수 불일치",
    test_wrong_store_count
)


# ==========================================
# 시험 4. 분류 유형 조작
# ==========================================

def test_wrong_combined_type():

    classified, report, selected, stats = copy_coffee()

    target = selected.index[0]

    selected.loc[
        target, "combined_type"
    ] = "동일 × 활동 없음"

    return expect_qa_error(
        (classified, report, selected, stats),
        f"{target}_source_match"
    )


run_test(
    "④ 결합 유형 불일치",
    test_wrong_combined_type
)


# ==========================================
# 시험 5. 선정 이유 조작
# ==========================================

def test_wrong_reason():

    classified, report, selected, stats = copy_coffee()

    target = selected.index[0]

    selected.loc[
        target, "selection_reason"
    ] = "증가 999개, 상대 증가율 999%"

    return expect_qa_error(
        (classified, report, selected, stats),
        f"{target}_selection_reason"
    )


run_test(
    "⑤ 선정 이유 불일치",
    test_wrong_reason
)


# ==========================================
# 시험 6. 유형별 건수 조작
# 전체 합계는 변경하지 않음
# ==========================================

def test_wrong_type_counts():

    classified, report, selected, stats = copy_coffee()

    counts = report["type_counts"]

    nonzero = [
        key for key, value in counts.items()
        if value > 0
    ]

    assert len(nonzero) >= 2

    first, second = nonzero[:2]

    original_total = sum(counts.values())

    counts[first] += 1
    counts[second] -= 1

    # 합계가 같아도 오류를 발견해야 함
    assert sum(counts.values()) == original_total

    return expect_qa_error(
        (classified, report, selected, stats),
        "type_counts_match"
    )


run_test(
    "⑥ 유형별 건수 불일치",
    test_wrong_type_counts
)


# ==========================================
# 시험 7. 존재하지 않는 상권 코드
# ==========================================

def test_missing_area():

    classified, report, selected, stats = copy_coffee()

    target = selected.index[0]

    selected = selected.rename(
        index={target: "9999999"}
    )

    return expect_qa_error(
        (classified, report, selected, stats),
        "selected_areas_exist"
    )


run_test(
    "⑦ 존재하지 않는 상권",
    test_missing_area
)


# ==========================================
# 시험 8. 선정 순서 중복
# ==========================================

def test_wrong_order():

    classified, report, selected, stats = copy_coffee()

    target = selected.index[0]

    selected.loc[
        target, "selection_order"
    ] = 2

    return expect_qa_error(
        (classified, report, selected, stats),
        "selection_order"
    )


run_test(
    "⑧ 선정 순서 중복",
    test_wrong_order
)


# ==========================================
# 시험 9. 선정 유형과 실제 조건 불일치
# ==========================================

def test_wrong_selection_type():

    classified, report, selected, stats = copy_coffee()

    first, second = selected.index[:2]

    # 최대 증가와 최대 감소의 선정 유형 교환
    # 유형별 유일성은 유지하므로
    # 실제 선정 조건 검사가 오류를 발견해야 함
    selected.loc[
        first, "selection_type"
    ], selected.loc[
        second, "selection_type"
    ] = (
        selected.loc[second, "selection_type"],
        selected.loc[first, "selection_type"]
    )

    return expect_qa_error(
        (classified, report, selected, stats),
        f"{first}_selection_rule"
    )


run_test(
    "⑨ 선정 조건 불일치",
    test_wrong_selection_type
)


# ==========================================
# 시험 10. Q1 최소 규모 위반
# ==========================================

def test_minimum_size():

    classified, report, selected, stats = copy_coffee()

    target = selected.index[0]

    # ④와 ⑤의 수치를 똑같이 바꿔
    # source_match 검사를 통과하도록 구성
    # 그다음 Q1 하한 검사가 잡아야 함
    classified.loc[target, "stores_Q1"] = 19
    selected.loc[target, "stores_Q1"] = 19

    return expect_qa_error(
        (classified, report, selected, stats),
        f"{target}_minimum_size"
    )


run_test(
    "⑩ 최소 규모 위반",
    test_minimum_size
)


# ==========================================
# 시험 11. 선정 이유 열 누락
# ==========================================

def test_missing_column():

    classified, report, selected, stats = copy_coffee()

    selected = selected.drop(
        columns=["selection_reason"]
    )

    return expect_qa_error(
        (classified, report, selected, stats),
        "selected_columns"
    )


run_test(
    "⑪ 선정 이유 열 누락",
    test_missing_column
)


# ==========================================
# 최종 시험 결과 저장
# ==========================================

passed = sum(
    result["status"] == "PASS"
    for result in results
)

test_report = {
    "executed_at": (
        datetime.now().astimezone().isoformat()
    ),
    "input_sha256": load_info["sha256"],
    "industries": [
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

with open(
    output_dir / "test_narrative_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        test_report,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\n========== ⑥ 설명문 시험 결과 ==========")

print(f"통과: {passed} / {len(results)}")
print("전체 상태:", test_report["status"])
print("시험 결과 저장 완료")

if test_report["status"] == "FAIL":
    raise SystemExit("⑥ 설명문 시험 실패")
