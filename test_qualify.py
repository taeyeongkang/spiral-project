
import pandas as pd

from load_data import load_data, file_path
from quality_check import check_quality


# 0. 원본 CSV 불러오기
df_raw, load_info = load_data(file_path)

# 원본 검사 결과를 비교 기준으로 저장
_, base_report, _ = check_quality(df_raw)

print("기준 원자료 상태:", base_report["status"])


# ==========================================
# 시험 1. 복합키 중복
# ==========================================

# 첫 번째 행을 한 번 더 추가
df_test1 = pd.concat(
    [df_raw, df_raw.iloc[[0]]],
    ignore_index=True
)

_, report1, log1 = check_quality(df_test1)

duplicate_count = report1["issue_counts"].get(
    "duplicate_key", 0
)

test1_pass = (
    report1["status"] == "FAIL"
    and duplicate_count == 2
    and (
        log1["issue_code"] == "duplicate_key"
    ).sum() == 2
)

print("\n[시험 1] 복합키 중복")
print("품질 판정:", report1["status"])
print("중복으로 표시된 행:", duplicate_count)
print("시험 결과:", "PASS" if test1_pass else "FAIL")


# ==========================================
# 시험 2. 식별키 결측
# ==========================================

# 원본의 복사본 생성
df_test2 = df_raw.copy()

# 첫 번째 행의 상권 코드를 결측 처리
df_test2.loc[df_test2.index[0], "trdar_cd"] = pd.NA

_, report2, log2 = check_quality(df_test2)

missing_count = report2["issue_counts"].get(
    "missing_key_trdar_cd", 0
)

test2_pass = (
    report2["status"] == "FAIL"
    and missing_count == 1
    and (
        log2["issue_code"] == "missing_key_trdar_cd"
    ).sum() == 1
)

print("\n[시험 2] 상권 코드 결측")
print("품질 판정:", report2["status"])
print("식별키 결측 행:", missing_count)
print("시험 결과:", "PASS" if test2_pass else "FAIL")


# ==========================================
# 시험 3. Q3 분기 누락
# ==========================================

# 커피·음료 업종에서 4분기 완비 상권 찾기
coffee = df_raw[
    df_raw["svc_induty_cd"] == "CS100010"
]

quarter_counts = coffee.groupby(
    "trdar_cd"
)["stdr_yyqu_cd"].nunique()

complete_areas = quarter_counts[
    quarter_counts == 4
]

if complete_areas.empty:
    raise ValueError("시험할 완비 상권이 없습니다.")

target_area = complete_areas.index[0]

# 선택한 상권의 2025년 3분기 행만 찾기
mask = (
    (df_raw["trdar_cd"] == target_area)
    & (df_raw["svc_induty_cd"] == "CS100010")
    & (df_raw["stdr_yyqu_cd"] == "20253")
)

if mask.sum() != 1:
    raise ValueError("시험 대상 Q3 행이 정확히 1개가 아닙니다.")

# 시험용 데이터에서 Q3 행 제거
df_test3 = df_raw.loc[~mask].copy()

checked3, report3, log3 = check_quality(df_test3)

# 제거한 상권의 나머지 분기 확인
target_rows = checked3[
    (checked3["trdar_cd"] == target_area)
    & (checked3["svc_induty_cd"] == "CS100010")
]

# 누락분기 로그에 기록되었는지 확인
missing_log = log3[
    (log3["issue_code"] == "missing_quarter")
    & (log3["trdar_cd"] == target_area)
    & (log3["svc_induty_cd"] == "CS100010")
    & (log3["stdr_yyqu_cd"] == "20253")
]

test3_pass = (
    report3["status"] == "WARN"
    and report3["complete_pairs"]
        == base_report["complete_pairs"] - 1
    and report3["pending_pairs"]
        == base_report["pending_pairs"] + 1
    and report3["missing_quarter_records"]
        == base_report["missing_quarter_records"] + 1
    and len(target_rows) == 3
    and target_rows["quarter_status"].eq("pending").all()
    and len(missing_log) == 1
    and missing_log["source_row_present"].eq(False).all()
)

print("\n[시험 3] Q3 분기 누락")
print("대상 상권 코드:", target_area)
print("품질 판정:", report3["status"])
print("해당 상권 분류 상태:",
      target_rows["quarter_status"].unique())
print("시험 결과:", "PASS" if test3_pass else "FAIL")


# ==========================================
# 최종 시험 결과
# ==========================================

results = [test1_pass, test2_pass, test3_pass]

print("\n========== 최종 결과 ==========")
print("통과:", sum(results), "/ 3")

if all(results):
    print("전체 시험 PASS")
else:
    raise AssertionError("예외 주입 시험 실패")