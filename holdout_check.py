
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from load_data import load_data, file_path


# ==========================================
# 0. 사전 확정 조건
# ==========================================

EXCLUDED = {"CS100010", "CS100001"}
SEED = "Spiral-2025-Holdout-v1"

QUARTERS = ["20251", "20252", "20253", "20254"]

METRICS = {
    "similr_induty_stor_co": "stores",
    "opbiz_stor_co": "openings",
    "clsbiz_stor_co": "closings"
}

output_dir = Path("output") / "tests"
output_dir.mkdir(parents=True, exist_ok=True)

selection_path = output_dir / "holdout_selection.json"

df_raw, load_info = load_data(file_path)

sha256 = load_info["sha256"]


# ==========================================
# 1. 검증 대상 선정
# ==========================================

if len(sys.argv) == 1:

    if selection_path.exists():

        selected = json.loads(
            selection_path.read_text(encoding="utf-8")
        )

        print("기존에 확정한 검증 대상")

    else:

        industries = (
            df_raw[
                ["svc_induty_cd", "svc_induty_cd_nm"]
            ]
            .drop_duplicates()
            .copy()
        )

        candidates = industries[
            ~industries["svc_induty_cd"].isin(EXCLUDED)
        ].copy()

        assert candidates["svc_induty_cd"].is_unique

        candidates["selection_key"] = (
            candidates["svc_induty_cd"].apply(
                lambda code: hashlib.sha256(
                    f"{SEED}:{code}".encode("utf-8")
                ).hexdigest()
            )
        )

        row = candidates.sort_values(
            "selection_key"
        ).iloc[0]

        selected = {
            "selected_at": datetime.now().astimezone().isoformat(),
            "seed": SEED,
            "input_sha256": sha256,
            "excluded": sorted(EXCLUDED),
            "candidate_count": len(candidates),
            "industry_code": str(row["svc_induty_cd"]),
            "industry_name": str(row["svc_induty_cd_nm"]),
            "selection_key": row["selection_key"]
        }

        selection_path.write_text(
            json.dumps(
                selected, ensure_ascii=False, indent=2
            ),
            encoding="utf-8"
        )

        print("제3 업종 검증 대상 확정")

    print(json.dumps(
        selected, ensure_ascii=False, indent=2
    ))

    raise SystemExit(0)


# ==========================================
# 2. 검증 대상 보고서 불러오기
# ==========================================

from dashboard_view import audit_dashboard_outputs

selected = json.loads(
    selection_path.read_text(encoding="utf-8")
)

code = selected["industry_code"]
folder = Path(sys.argv[1])

assert selected["input_sha256"] == sha256

summary = json.loads(
    (folder / "dashboard_summary.json")
    .read_text(encoding="utf-8")
)

qa = json.loads(
    (folder / "qa_log.json")
    .read_text(encoding="utf-8")
)

quarters = pd.read_csv(folder / "quarter_trends.csv")
changes = pd.read_csv(folder / "change_distribution.csv")
types = pd.read_csv(folder / "type_distribution.csv")

cases = pd.read_csv(
    folder / "selected_cases.csv",
    dtype={"trdar_cd": str}
)

assert summary["industry_code"] == code
assert qa["input_sha256"] == sha256


# ==========================================
# 3. 원자료 독립 재집계
# ==========================================

source = df_raw[
    df_raw["svc_induty_cd"] == code
].copy()

source["trdar_cd"] = source["trdar_cd"].astype(str)
source["stdr_yyqu_cd"] = source["stdr_yyqu_cd"].astype(str)

assert not source.duplicated(
    ["trdar_cd", "stdr_yyqu_cd"]
).any()

quarter_sets = source.groupby(
    "trdar_cd"
)["stdr_yyqu_cd"].agg(set)

complete_codes = set(
    quarter_sets[
        quarter_sets.apply(
            lambda s: s == set(QUARTERS)
        )
    ].index
)

complete = source[
    source["trdar_cd"].isin(complete_codes)
].copy()

n = len(complete_codes)

assert n > 0

assert summary["total_areas"] == len(quarter_sets)
assert summary["complete_areas"] == n
assert summary["pending_areas"] == len(quarter_sets) - n

reference = complete.groupby(
    "stdr_yyqu_cd"
)[list(METRICS)].sum().reindex(QUARTERS)

assert not reference.isna().any().any()

for i, quarter in enumerate(QUARTERS):

    assert quarters.iloc[i]["quarter"] == f"Q{i + 1}"

    for raw_col, display_col in METRICS.items():

        assert int(
            quarters.iloc[i][display_col]
        ) == int(
            reference.loc[quarter, raw_col]
        )

q1 = int(reference.iloc[0]["similr_induty_stor_co"])
q4 = int(reference.iloc[-1]["similr_induty_stor_co"])

assert summary["stores_Q1"] == q1
assert summary["stores_Q4"] == q4
assert summary["stores_delta_Q4_Q1"] == q4 - q1

assert summary["stores_change_pct"] == (
    round((q4 - q1) / q1 * 100, 2) if q1 else None
)

assert summary["openings_Q2_Q4"] == int(
    reference.iloc[1:]["opbiz_stor_co"].sum()
)

assert summary["closings_Q2_Q4"] == int(
    reference.iloc[1:]["clsbiz_stor_co"].sum()
)

print("① 분석 대상 및 분기별 지표 독립 검산: PASS")


# ==========================================
# 4. 증가·감소·동일 및 12유형 검산
# ==========================================

change_counts = Counter()
type_counts = Counter()

area_values = {}

for area, rows in complete.groupby("trdar_cd"):

    rows = rows.set_index(
        "stdr_yyqu_cd"
    ).reindex(QUARTERS)

    stores = rows["similr_induty_stor_co"].astype(int).tolist()

    openings = int(rows.iloc[1:]["opbiz_stor_co"].sum())
    closings = int(rows.iloc[1:]["clsbiz_stor_co"].sum())

    delta = stores[-1] - stores[0]

    if delta > 0:
        change = "증가"
    elif delta < 0:
        change = "감소"
    else:
        change = "동일"

    if openings > 0 and closings > 0:
        activity = "개·폐업 모두"
    elif openings > 0:
        activity = "개업만"
    elif closings > 0:
        activity = "폐업만"
    else:
        activity = "활동 없음"

    change_counts[change] += 1
    type_counts[f"{change} × {activity}"] += 1

    area_values[area] = {
        "stores": stores,
        "openings": openings,
        "closings": closings
    }

expected_changes = {
    label: change_counts[label]
    for label in ["증가", "감소", "동일"]
}

expected_types = {
    f"{change} × {activity}":
        type_counts[f"{change} × {activity}"]
    for change in ["증가", "감소", "동일"]
    for activity in [
        "개·폐업 모두", "개업만", "폐업만", "활동 없음"
    ]
}

assert len(changes) == 3
assert len(types) == 12

assert dict(zip(
    changes["change_type"], changes["count"]
)) == expected_changes

assert dict(zip(
    types["combined_type"], types["count"]
)) == expected_types

for frame in [changes, types]:

    for _, row in frame.iterrows():

        assert abs(
            float(row["pct"])
            - round(int(row["count"]) / n * 100, 2)
        ) < 0.000001

print("② 변화 유형 및 12유형 독립 검산: PASS")


# ==========================================
# 5. 대표 사례 검산
# ==========================================

assert 3 <= len(cases) <= 5
assert cases["trdar_cd"].is_unique

for _, row in cases.iterrows():

    area = row["trdar_cd"]

    assert area in complete_codes

    ref = area_values[area]

    assert ref["stores"][0] >= 20

    assert [
        int(row[f"stores_Q{i}"])
        for i in range(1, 5)
    ] == ref["stores"]

    assert int(row["openings_Q2_Q4"]) == ref["openings"]
    assert int(row["closings_Q2_Q4"]) == ref["closings"]

print("③ 대표 사례 기본 조건 및 원자료 수치: PASS")


# ==========================================
# 6. 최종 보고서 및 대시보드 QA
# ==========================================

assert qa["status"] == "PASS"

assert qa["checks"]["saved_report_audit"] is True
assert qa["checks"]["saved_dashboard_audit"] is True

audit = audit_dashboard_outputs(
    folder,
    expected_industry=code,
    expected_sha256=sha256
)

assert audit["status"] == "PASS"

print("④ 보고서 및 대시보드 QA: PASS")


# ==========================================
# 7. 검증 결과 저장
# ==========================================

result = {
    "executed_at": datetime.now().astimezone().isoformat(),
    "selection": selected,
    "report_folder": str(folder),
    "summary": summary,
    "change_counts": expected_changes,
    "type_counts": expected_types,
    "selected_cases": len(cases),
    "checks": {
        "independent_quarter_metrics": True,
        "independent_classification": True,
        "selected_case_values": True,
        "report_dashboard_qa": True
    },
    "status": "PASS"
}

(output_dir / "holdout_test_results.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n========== 제3 업종 적용 검증 ==========")
print("검증 업종:", selected["industry_name"], code)
print("전체 상태: PASS")
print("검증 결과 저장 완료")
