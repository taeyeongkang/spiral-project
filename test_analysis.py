
import pandas as pd
from unittest.mock import patch

from load_data import load_data, file_path
from quality_check import check_quality
from analysis import analyze_industry


# 시험할 업종: 한식음식점
INDUSTRY_CODE = "CS100001"

# 0. 원본 적재 및 품질검사
df_raw, load_info = load_data(file_path)

df_checked, quality_report, anomaly_log = (
    check_quality(df_raw)
)

if quality_report["status"] == "FAIL":
    raise SystemExit("원본 품질검사 실패")

# 정상 분석 결과를 비교 기준으로 사용
base_pivot, base_stats, base_metrics = (
    analyze_industry(df_checked, INDUSTRY_CODE)
)

print("기준 분석 상태:", base_metrics["status"])

# 4분기가 완비된 상권 하나 선택
target_area = base_pivot.index[
    base_pivot["status"].eq("complete")
][0]


# ==========================================
# 시험 1. 피벗 수치 불일치
# ==========================================

# 기존 pandas pivot 함수 보존
original_pivot = pd.DataFrame.pivot

def corrupted_pivot(self, *args, **kwargs):

    table = original_pivot(self, *args, **kwargs)

    # 점포 수 피벗에만 의도적 오류 주입
    if kwargs.get("values") == "similr_induty_stor_co":

        table.loc[target_area, "20251"] += 1

    return table


test1_pass = False

try:
    # 이 구간에서만 pivot 동작을 임시 변경
    with patch.object(
        pd.DataFrame, "pivot", corrupted_pivot
    ):
        analyze_industry(df_checked, INDUSTRY_CODE)

except ValueError as e:
    test1_pass = (
        "통계 검산 실패" in str(e)
        and "'source_pivot_totals': False" in str(e)
    )

print("\n[시험 1] 피벗 수치 불일치")
print("시험 결과:", "PASS" if test1_pass else "FAIL")


# ==========================================
# 시험 2. Q3 누락 시 분석 상태 확인
# ==========================================

mask = (
    (df_raw["trdar_cd"] == target_area)
    & (df_raw["svc_induty_cd"] == INDUSTRY_CODE)
    & (df_raw["stdr_yyqu_cd"] == "20253")
)

if mask.sum() != 1:
    raise ValueError("Q3 시험 대상이 정확히 1행이 아닙니다.")

# 원본을 수정하지 않고 시험용 행만 제거
df_test2 = df_raw.loc[~mask].copy()

# 품질 상태를 다시 계산
checked2, quality2, log2 = check_quality(df_test2)

# 변경된 데이터를 분석
pivot2, stats2, metrics2 = analyze_industry(
    checked2, INDUSTRY_CODE
)

test2_pass = (
    quality2["status"] == "WARN"
    and metrics2["status"] == "PASS"
    and stats2["total_areas"] == base_stats["total_areas"]
    and stats2["complete_areas"]
        == base_stats["complete_areas"] - 1
    and stats2["pending_areas"]
        == base_stats["pending_areas"] + 1
    and pivot2.loc[target_area, "status"] == "pending"
    and pivot2.loc[target_area, "missing_quarters"] == "Q3"
    and pd.isna(pivot2.loc[target_area, "change_type"])
)

print("\n[시험 2] Q3 누락")
print("대상 상권:", target_area)
print("완비 상권:", stats2["complete_areas"])
print("보류 상권:", stats2["pending_areas"])
print("시험 결과:", "PASS" if test2_pass else "FAIL")


# ==========================================
# 시험 3. 적격 상권 0곳
# ==========================================

# 분류 보류 상권만 추출
pending_only = df_checked[
    (df_checked["svc_induty_cd"] == INDUSTRY_CODE)
    & (df_checked["quarter_status"] == "pending")
].copy()

if pending_only.empty:
    raise ValueError("시험할 보류 상권이 없습니다.")

test3_pass = False

try:
    analyze_industry(pending_only, INDUSTRY_CODE)

except ValueError as e:
    test3_pass = (
        "4분기 완비 상권이 없습니다" in str(e)
    )

print("\n[시험 3] 적격 상권 0곳")
print("시험 결과:", "PASS" if test3_pass else "FAIL")


# ==========================================
# 최종 결과
# ==========================================

results = [test1_pass, test2_pass, test3_pass]

print("\n========== 최종 결과 ==========")
print("통과:", sum(results), "/ 3")

if all(results):
    print("전체 시험 PASS")
else:
    raise AssertionError("③ 오류 주입 시험 실패")