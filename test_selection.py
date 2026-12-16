
import pandas as pd
import json
from pathlib import Path
from datetime import datetime

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry
from classification import classify_areas
from selection import select_cases


# ==========================================
# 0. 공통 준비
# ==========================================

df_raw, load_info = load_data(file_path)

df_checked, quality_report, _ = check_quality(df_raw)

if quality_report["status"] == "FAIL":
    raise SystemExit("원본 품질검사 실패")

results = []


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


def expect_error(function, message):
    try:
        function()
    except ValueError as e:
        return message in str(e)

    return False


# ==========================================
# 시험 1·2. 실제 업종 선정 결과 재현
# ==========================================

def test_real_industry(code, expected_codes):

    pivot, stats, _ = analyze_industry(
        df_checked, code
    )

    classified, report = classify_areas(pivot)

    selected, log = select_cases(classified)

    actual_codes = selected.index.astype(str).tolist()

    assert actual_codes == expected_codes, (
        f"선정 상권 불일치: {actual_codes}"
    )

    assert log["status"] == "PASS"
    assert len(selected) == 5
    assert selected.index.is_unique

    assert selected["status"].eq("complete").all()
    assert selected["stores_Q1"].ge(20).all()

    logged_codes = [
        item["selected_area"]
        for item in log["selection_history"]
        if item["status"] == "SELECTED"
    ]

    assert actual_codes == logged_codes

    return f"{code}: 5곳 선정 및 기존 결과 일치"


# 커피·음료
run_test(
    "① 커피·음료 선정 재현",
    lambda: test_real_industry(
        "CS100010",
        [
            "3120030",
            "3120055",
            "3120072",
            "3110062",
            "3120025"
        ]
    )
)

# 한식음식점
run_test(
    "② 한식음식점 선정 재현",
    lambda: test_real_industry(
        "CS100001",
        [
            "3120149",
            "3120197",
            "3120243",
            "3130052",
            "3110273"
        ]
    )
)


# ==========================================
# 가상 시험용 데이터 생성
# ==========================================

def make_case(code, stores, opening, closing,
              status="complete"):

    delta = stores[3] - stores[0]

    if status == "pending":
        change = pd.NA
        combined = pd.NA
    else:
        change = (
            "증가" if delta > 0
            else "감소" if delta < 0
            else "동일"
        )

        if opening > 0 and closing > 0:
            activity = "개·폐업 모두"
        elif opening > 0:
            activity = "개업만"
        elif closing > 0:
            activity = "폐업만"
        else:
            activity = "활동 없음"

        combined = f"{change} × {activity}"

    return {
        "trdar_cd": code,
        "status": status,
        "change_type": change,
        "combined_type": combined,
        "stores_Q1": stores[0],
        "stores_Q2": stores[1],
        "stores_Q3": stores[2],
        "stores_Q4": stores[3],
        "openings_Q2_Q4": opening,
        "closings_Q2_Q4": closing
    }


sample = pd.DataFrame([
    # 최대 증가: 동률이면 코드 오름차순
    make_case("I02", [20, 22, 23, 25], 1, 1),
    make_case("I01", [20, 22, 23, 25], 1, 1),

    # 최대 감소: 감소량 동률, 상대 감소율 비교
    make_case("D01", [30, 30, 27, 26], 1, 3),
    make_case("D02", [40, 39, 37, 36], 1, 3),

    # 동일·활동 존재와 중간 변동의 중복 후보
    make_case("A01", [30, 37, 30, 30], 6, 6),
    make_case("A02", [30, 33, 30, 30], 5, 5),

    # 유지·무활동: 중앙값 거리 동률
    make_case("S01", [21, 21, 21, 21], 0, 0),
    make_case("S02", [23, 23, 23, 23], 0, 0),

    # Q1 규모 하한 미충족
    make_case("X19", [19, 19, 19, 100], 1, 1),

    # 분류 보류
    make_case(
        "P99", [20, 25, 25, 100], 1, 1,
        status="pending"
    )
]).set_index("trdar_cd")


# ==========================================
# 시험 3. 동률·중복·후보 제외
# ==========================================

def test_ties_and_duplicates():

    selected, log = select_cases(sample)

    expected = [
        "I01",
        "D01",
        "A01",
        "A02",
        "S01"
    ]

    assert selected.index.tolist() == expected
    assert selected.index.is_unique
    assert log["status"] == "PASS"

    # 동률은 상권 코드로 결정
    assert set(
        log["selection_history"][0]["tie_candidates"]
    ) == {"I01", "I02"}

    # A01이 ③에서 선정되어 ④에서는 제외
    assert "A01" in (
        log["selection_history"][3]
        ["excluded_previously_selected"]
    )

    # 유지·무활동 중앙값 거리 동률
    assert set(
        log["selection_history"][4]["tie_candidates"]
    ) == {"S01", "S02"}

    # 규모 하한 미충족과 보류 상권은 제외
    assert "X19" not in selected.index
    assert "P99" not in selected.index

    return "동률·중복·Q1 하한·보류 제외 정상"


run_test(
    "③ 동률·중복·후보 제외",
    test_ties_and_duplicates
)


# ==========================================
# 시험 4. 다섯 번째 유형 후보 없음
# ==========================================

def test_missing_slot():

    test_data = sample.drop(
        index=["S01", "S02"]
    )

    selected, log = select_cases(test_data)

    assert len(selected) == 4
    assert log["status"] == "PASS"

    assert (
        log["selection_history"][4]["status"]
        == "NO_CANDIDATE"
    )

    return "4곳 선정, 마지막 후보 없음 기록"


run_test(
    "④ 후보 일부 부족",
    test_missing_slot
)


# ==========================================
# 시험 5. 선정 사례 3곳 미만
# ==========================================

def test_insufficient_cases():

    test_data = sample.loc[["S01"]].copy()

    selected, log = select_cases(test_data)

    assert len(selected) == 1
    assert log["status"] == "WARN"

    return "1곳 선정 시 WARN 처리"


run_test(
    "⑤ 선정 사례 3곳 미만",
    test_insufficient_cases
)


# ==========================================
# 시험 6. 선정 적격 후보 0곳
# ==========================================

def test_no_eligible():

    test_data = sample.loc[
        ["X19", "P99"]
    ].copy()

    assert expect_error(
        lambda: select_cases(test_data),
        "사례 선정 적격 후보가 없습니다"
    )

    return "적격 후보 0곳 차단"


run_test(
    "⑥ 선정 적격 후보 0곳",
    test_no_eligible
)


# ==========================================
# 시험 7. 상권 코드 중복
# ==========================================

def test_duplicate_area():

    test_data = pd.concat([
        sample,
        sample.loc[["I01"]]
    ])

    assert expect_error(
        lambda: select_cases(test_data),
        "상권 코드 중복 또는 결측"
    )

    return "상권 코드 중복 탐지"


run_test(
    "⑦ 상권 코드 중복",
    test_duplicate_area
)


# ==========================================
# 시험 8. 음수값 주입
# ==========================================

def test_negative_store():

    test_data = sample.copy()

    test_data.loc["I01", "stores_Q2"] = -1

    assert expect_error(
        lambda: select_cases(test_data),
        "사례 선정 후보의 음수값 발견"
    )

    return "음수 점포 수 탐지"


run_test(
    "⑧ 점포 수 음수값",
    test_negative_store
)


# ==========================================
# 최종 결과 및 로그 저장
# ==========================================

passed = sum(
    r["status"] == "PASS" for r in results
)

test_report = {
    "executed_at": datetime.now().astimezone().isoformat(),
    "input_sha256": load_info["sha256"],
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
    output_dir / "test_selection_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        test_report,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\n========== ⑤ 선정 시험 결과 ==========")
print(f"통과: {passed} / {len(results)}")
print("전체 상태:", test_report["status"])
print("시험 결과 저장 완료")

if test_report["status"] == "FAIL":
    raise SystemExit("⑤ 사례 선정 시험 실패")