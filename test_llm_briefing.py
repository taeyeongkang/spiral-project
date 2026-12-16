"""Spiral v2.1 offline regression, fault injection and control-flow tests.
Run: python test_llm_briefing.py
Uses five frozen real run directories; never calls external APIs.
"""
import argparse
import copy
import hashlib
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import llm_briefing as app

BASE = Path(__file__).resolve().parent
VERSION = "2.1"
RUNS = [
    ("food", "CS100001/20261127_175104_688930", "ANSWERABLE", True),
    ("coffee", "CS100010/20261127_175124_313239", "ANSWERABLE", True),
    ("fruit", "CS300009/20261127_175137_471202", "ANSWERABLE", True),
    ("insufficient", "CS300009/20261127_175149_828303", "INSUFFICIENT_EVIDENCE", False),
    ("conflict", "CS100001/20261127_175205_266703", "CONFLICTING_EVIDENCE", False),
]
CORE = {"STORE_CHANGE", "AREA_DISTRIBUTION", "ACTIVITY_BALANCE", "STORE_DEFINITION",
        "ACTIVITY_RATE_DEFINITION", "SYNTHESIS", "LIMITATION", "QUARTER_PATH"}
SNAPSHOT = {
    "CS100001": ([50639, 50565, 50575, 50558], 5645, 5668, 1575, 1571, 4),
    "CS100010": ([22822, 22703, 22500, 22348], 2268, 2737, 1531, 1511, 20),
    "CS300009": ([7600, 7536, 7506, 7422], 253, 413, 1121, 1067, 54),
}
SENTINEL = "UNVERIFIED_DRAFT_999999: 폐업 때문에 무조건 매출 증가"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reject(fn, expected):
    try:
        fn()
    except ValueError as exc:
        check(expected in str(exc), f"다른 이유로 차단됨: {exc}")
        return
    raise AssertionError("잘못된 입력을 허용함")


def load_run(root, entry):
    name, relative, status, default = entry
    path = root / relative
    ctx = read(path / "generation_context.json")
    check(ctx["briefing_version"] == VERSION, "실행 버전 불일치")
    return SimpleNamespace(name=name, path=path, status=status, default=default,
                           ctx=ctx, plan=read(path / "llm_plan.json"))


def catalog_for(run, metrics=None, hits=None, question=None, default=None):
    return app.build_claim_catalog(
        run.ctx["metrics"] if metrics is None else metrics,
        run.ctx["retrieved_documents"] if hits is None else hits,
        run.ctx["question"] if question is None else question,
        run.default if default is None else default)


def validate(run, plan):
    catalog, required, status, _ = catalog_for(run)
    return app.validate_plan(plan, catalog, required, status, run.default)


def independent_metrics(context):
    """Derive reference values from stored tables, not from saved metric IDs."""
    s = context["summary"]
    qs = context["quarters"]
    stores = [int(q["stores"]) for q in qs]
    openings = sum(int(q["openings"]) for q in qs[1:])
    closings = sum(int(q["closings"]) for q in qs[1:])
    complete = s["complete_areas"]
    check([q["quarter"] for q in qs] == ["Q1", "Q2", "Q3", "Q4"], "분기 순서")
    check((stores, openings, closings, s["total_areas"], complete, s["pending_areas"])
          == SNAPSHOT[s["industry_code"]], "동결한 기준 수치 불일치")
    check(s["total_areas"] == complete + s["pending_areas"], "모집단 합계")
    result = {"total_areas": s["total_areas"], "complete_areas": complete,
              "pending_areas": s["pending_areas"], "stores_delta": stores[-1] - stores[0],
              "stores_change_pct": round((stores[-1] - stores[0]) / stores[0] * 100, 2),
              "openings": openings, "closings": closings, "net_activity": openings - closings}
    result.update({f"stores_q{i}": v for i, v in enumerate(stores, 1)})
    group_ids = {"증가": "increase_areas", "감소": "decrease_areas", "동일": "unchanged_areas"}
    check(sum(int(row["count"]) for row in context["changes"]) == complete, "증감 분포 합계")
    check(len(context["types"]) == 12 and sum(int(row["count"]) for row in context["types"]) == complete,
          "12유형 합계")
    for row in context["changes"]:
        key = group_ids[row["change_type"]]
        count = int(row["count"])
        result[key] = count
        result[key + "_pct"] = round(count / complete * 100, 2)
    for i, row in enumerate(context["types"], 1):
        result[f"type_{i:02d}"] = int(row["count"])
    return result


def replay(run):
    ctx = run.ctx
    metrics = app.build_metrics(ctx["bi_context"])
    check(metrics == ctx["metrics"], "지표 사전 재현 실패")
    check({k: v["value"] for k, v in metrics.items()} == independent_metrics(ctx["bi_context"]),
          "독립 수치 재계산 불일치")
    catalog, required, status, reason = catalog_for(run, metrics=metrics)
    expected_ids = CORE if run.default else ({"SALES_FORMULA_CONFLICT"} if run.name == "conflict" else set())
    check(required == expected_ids and status == run.status, "사전 기대 상태/필수 ID 불일치")
    check(catalog == ctx["claim_catalog"] and sorted(required) == ctx["required_claims"], "후보 재현 실패")
    check(ctx["expected_status"] == status and ctx["policy_reason"] == reason, "저장 정책 불일치")
    qa = read(run.path / "ai_qa_log.json")
    attempts = read(run.path / "generation_attempts.json")
    check(qa["briefing_version"] == VERSION and qa["status"] == "PASS", "QA 기록 불일치")
    check(qa["expected_status"] == status and qa["answer_status"] == status, "QA 상태 불일치")
    check(qa["attempt_count"] == len(attempts) == 1 and qa["attempts"] == attempts, "시도 기록 불일치")
    check(attempts[0]["status"] == "PASS" and attempts[0]["finish_reason"] == "stop", "응답 완료 기록 오류")
    check(read(run.path / "raw_response.json") == read(run.path / "attempt_1_raw.json") == run.plan,
          "실제 응답과 선택 계획 불일치")
    result, checks = validate(run, run.plan)
    check(all(checks.values()) and qa["checks"] == checks, "QA 재현 실패")
    check(result == read(run.path / "ai_briefing.json"), "최종 JSON 재현 실패")
    rendered = app.render_briefing(result, metrics, ctx["retrieved_documents"], ctx["bi_context"], ctx["question"])
    if status == "INSUFFICIENT_EVIDENCE":
        rendered += ("\n\n처리 사유: " + reason + "\n현재 구현 범위 밖이라는 판정이 "
                     "모든 관련 문헌에 답이 없음을 뜻하지는 않습니다.")
    check(rendered == (run.path / "ai_briefing.txt").read_text(encoding="utf-8"), "최종 TXT 재현 실패")
    check((run.path / "llm_draft.txt").read_text(encoding="utf-8") ==
          "[검토용 LLM 초안 — 검증된 최종 결과 아님]\n\n" + run.plan["draft"], "초안 보존 불일치")
    sources = {h["chunk_id"]: h for h in ctx["retrieved_documents"]}
    for claim in result["claims"]:
        for citation in claim["citations"]:
            h = sources[citation["chunk_id"]]
            check(" ".join(citation["quote"].split()) in " ".join(h["content"].split()), "인용 불일치")
    if run.name == "conflict":
        quotes = {c["quote"] for c in result["claims"][0]["citations"]}
        check(quotes == {"보정비율을 곱하여", "추정매출액 = 카드결제금액 / 보정비율"}, "상충 양쪽 인용 누락")
    if run.name == "insufficient":
        check(result["claims"] == [], "근거 부족에서 주장 생성")


def mutate_plan(run, edit, expected):
    plan = copy.deepcopy(run.plan)
    edit(plan)
    reject(lambda: validate(run, plan), expected)


def changed_metrics(run, **values):
    metrics = copy.deepcopy(run.ctx["metrics"])
    for key, value in values.items():
        metrics[key]["value"] = value
    return metrics


def boundary(run, series, openings, closings, direction, path, balance, equal):
    values = {f"stores_q{i}": v for i, v in enumerate(series, 1)}
    values.update(stores_delta=series[-1]-series[0],
                  stores_change_pct=round((series[-1]-series[0])/series[0]*100, 2),
                  openings=openings, closings=closings, net_activity=openings-closings)
    catalog, required, status, _ = catalog_for(run, metrics=changed_metrics(run, **values))
    check(status == "ANSWERABLE" and required == CORE, "경계 상태 오류")
    for key, text in [("STORE_CHANGE", direction), ("QUARTER_PATH", path), ("ACTIVITY_BALANCE", balance),
                      ("SYNTHESIS", "수치상 일치한다" if equal else "서로 일치하지 않는다")]:
        check(text in catalog[key]["text"], f"경계 분기 오류: {key}")


def query_policy(run, question, status, ids):
    catalog, required, actual, _ = catalog_for(run, question=question, default=False)
    check(actual == status and required == set(ids), "질문 정책 결과 불일치")
    check(set(catalog) == set(ids), "질문 후보 범위 불일치")


def fake_response(plan, finish="stop", refusal=None):
    raw = plan if isinstance(plan, str) else json.dumps(plan, ensure_ascii=False)
    return SimpleNamespace(model="offline-mock", usage=None,
                           choices=[SimpleNamespace(finish_reason=finish,
                            message=SimpleNamespace(content=raw, refusal=refusal))])


def mock_main(run, responses, success, count, expected_error=None):
    """Execute real main with API/retrieval/BI I/O mocked, using temporary outputs."""
    with tempfile.TemporaryDirectory(prefix="spiral-test-") as temp:
        root = Path(temp)
        report = root / "existing_report"
        report.mkdir()
        sentinel = report / "report.html"
        sentinel.write_bytes(b"BI report must not be changed")
        before = sentinel.read_bytes()
        output = root / "ai_briefing"
        argv = ["llm_briefing.py", "--report-dir", str(report)]
        if not run.default:
            argv += ["--question", run.ctx["question"]]
        with patch.object(app, "OUTPUT_DIR", output), \
             patch.object(app, "load_bi_context", return_value=run.ctx["bi_context"]), \
             patch.object(app, "load_index", return_value=(None, run.ctx["index_info"], {})), \
             patch.object(app, "create_client", return_value=object()), \
             patch.object(app, "retrieve_many", return_value=[run.ctx["retrieved_documents"]]), \
             patch.object(app, "generate_plan", side_effect=responses) as gen, \
             patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            try:
                app.main()
                actual_success = True
            except SystemExit as exc:
                check(exc.code == 1, f"예상치 못한 종료 코드: {exc.code}")
                actual_success = False
        check(actual_success == success, "main 성공/실패 상태 불일치")
        check(gen.call_count == count, "재시도 횟수 불일치")
        logs = list(output.glob("*/*/ai_qa_log.json"))
        check(len(logs) == 1, "실행 QA 로그 누락")
        p = logs[0].parent
        qa = read(logs[0])
        check(qa["status"] == ("PASS" if success else "FAIL"), "실행 QA 상태 오류")
        check(len(qa["attempts"]) == count, "시도 로그 개수 오류")
        check(len(list(p.glob("attempt_*_raw.json"))) == count, "원본 응답 보존 개수 오류")
        if expected_error:
            check(expected_error in qa["attempts"][0]["error"], "오류 기록 불일치")
            if count > 1:
                check(expected_error in gen.call_args_list[1].args[-1], "오류 피드백 전달 실패")
        for filename in ["ai_briefing.txt", "ai_briefing.json"]:
            check((p / filename).exists() == success, "최종 출력 차단/생성 오류")
        if success:
            check(SENTINEL not in (p / "ai_briefing.txt").read_text(encoding="utf-8"), "초안 유입")
        check(sentinel.read_bytes() == before and list(report.iterdir()) == [sentinel], "모의 BI 파일 변경")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=BASE / "output" / "ai_briefing")
    parser.add_argument("--output", type=Path, default=BASE / "output" / "tests" / "llm_briefing_test_results.json")
    args = parser.parse_args()
    check(app.BRIEFING_VERSION == VERSION, "llm_briefing.py v2.1 필요")
    results = []

    def test(group, name, fn):
        try:
            fn()
            status, error = "PASS", None
        except Exception as exc:
            status, error = "FAIL", f"{type(exc).__name__}: {exc}"
        results.append({"group": group, "name": name, "status": status, "error": error})
        print(f"[{status}] {group} / {name}" + (f" — {error}" if error else ""))

    runs = {entry[0]: load_run(args.runs_dir, entry) for entry in RUNS}
    for run in runs.values():
        test("replay", run.name, lambda r=run: replay(r))
    food, insuff, conflict = runs["food"], runs["insufficient"], runs["conflict"]
    mutations = [
        ("unknown ID", lambda p: p["claim_ids"].append("FAKE_ID"), "허용되지 않은 분석 ID"),
        ("duplicate ID", lambda p: p["claim_ids"].append(p["claim_ids"][0]), "분석 ID 중복"),
        ("missing synthesis", lambda p: p["claim_ids"].remove("SYNTHESIS"), "필수 분석 누락"),
        ("missing quarter path", lambda p: p["claim_ids"].remove("QUARTER_PATH"), "필수 분석 누락"),
        ("empty IDs", lambda p: p.update(claim_ids=[]), "필수 분석 누락"),
        ("wrong status", lambda p: p.update(status="INSUFFICIENT_EVIDENCE"), "답변 상태 불일치"),
        ("unknown status", lambda p: p.update(status="UNKNOWN"), "답변 상태 불일치"),
        ("wrong ID type", lambda p: p.update(claim_ids="STORE_CHANGE"), "분석 ID 목록 형식 오류"),
        ("wrong draft type", lambda p: p.update(draft=123), "검토용 초안 형식 오류"),
        ("extra field", lambda p: p.update(text="injected"), "LLM 출력 구조 불일치"),
        ("missing field", lambda p: p.pop("draft"), "LLM 출력 구조 불일치"),
    ]
    for name, edit, expected in mutations:
        test("fault", name, lambda e=edit, x=expected: mutate_plan(food, e, x))
    test("fault", "insufficient with claims", lambda: mutate_plan(insuff, lambda p: p.update(claim_ids=["STORE_CHANGE"]), "허용되지 않은 분석 ID"))
    test("fault", "conflict wrong status", lambda: mutate_plan(conflict, lambda p: p.update(status="ANSWERABLE"), "답변 상태 불일치"))
    test("fault", "conflict missing claim", lambda: mutate_plan(conflict, lambda p: p.update(claim_ids=[]), "필수 분석 누락"))

    def optional():
        plan = copy.deepcopy(food.plan)
        plan["claim_ids"].append("UNCHANGED_WITH_ACTIVITY")
        result, _ = validate(food, plan)
        check(len(result["claims"]) == len(CORE)+1, "선택 분석 미반영")
    test("boundary", "valid optional claim", optional)
    for name, series, op, cl, direction, path, balance, equal in [
        ("increase", [100, 100, 105, 110], 20, 10, "증가하였다", "감소 없이 증가", "개업 건수가 폐업 건수보다 많다", True),
        ("decrease", [100, 95, 95, 90], 5, 12, "감소하였다", "증가 없이 감소", "폐업 건수가 개업 건수보다 많다", False),
        ("constant", [100, 100, 100, 100], 8, 8, "동일하게 유지", "모든 분기에서", "개업 건수와 폐업 건수가 같다", True),
        ("fluctuating", [100, 105, 95, 100], 8, 10, "동일하게 유지", "증가와 감소가", "폐업 건수가 개업 건수보다 많다", False),
    ]:
        test("boundary", name, lambda s=series,o=op,c=cl,d=direction,p=path,b=balance,e=equal: boundary(food,s,o,c,d,p,b,e))

    def same_activity_zero():
        keys = [k for k,v in food.ctx["metrics"].items() if k.startswith("type_") and v["label"].startswith("동일 ×") and not v["label"].endswith("활동 없음")]
        check(len(keys) == 3, "동일 활동 유형 수 오류")
        catalog, _, _, _ = catalog_for(food, metrics=changed_metrics(food, **{k:0 for k in keys}))
        check("UNCHANGED_WITH_ACTIVITY" not in catalog, "활동이 없는데 있다고 서술")
    test("boundary", "no unchanged-with-activity", same_activity_zero)

    for chunk in ["seoul-p02-s01", "seoul-p02-s02"]:
        test("evidence", "missing " + chunk, lambda c=chunk: reject(lambda: catalog_for(food, hits=[h for h in food.ctx["retrieved_documents"] if h["chunk_id"] != c]), "필요한 공식 문헌 누락"))
    def altered_store():
        hits = copy.deepcopy(food.ctx["retrieved_documents"])
        for h in hits:
            if h["chunk_id"] == "seoul-p02-s01": h["content"] = "당기 운영 점포수"
        reject(lambda: catalog_for(food,hits=hits), "필요한 공식 문헌 누락")
    test("evidence", "missing source formula", altered_store)
    for content in ["보정비율을 곱하여", "추정매출액 = 카드결제금액 / 보정비율", ""]:
        def missing_side(text=content):
            hits = copy.deepcopy(conflict.ctx["retrieved_documents"])
            for h in hits:
                if h["chunk_id"] == "seoul-p03-s02": h["content"] = text
            cat, req, status, _ = catalog_for(conflict, hits=hits)
            check(status == "INSUFFICIENT_EVIDENCE" and not cat and not req, "상충 근거 부족 처리 실패")
        test("evidence", "conflict partial: " + (content or "empty"), missing_side)

    for question, status, ids in [
        ("점포 수의 의미가 무엇인가요?", "ANSWERABLE", ["STORE_DEFINITION"]),
        ("폐업률 계산 방법을 설명해 주세요.", "ANSWERABLE", ["ACTIVITY_RATE_DEFINITION"]),
        ("점포 수 정의와 폐업률 계산을 함께 설명해 주세요.", "ANSWERABLE", ["STORE_DEFINITION", "ACTIVITY_RATE_DEFINITION"]),
        ("내년 청과상 점포 수를 예측해 주세요.", "INSUFFICIENT_EVIDENCE", []),
        ("청과상 창업 수익률을 알려 주세요.", "INSUFFICIENT_EVIDENCE", []),
    ]:
        test("new_question_policy", question, lambda q=question,s=status,i=ids: query_policy(food,q,s,i))

    def isolate():
        plan = copy.deepcopy(food.plan)
        plan["draft"] = SENTINEL + " 이십점팔 퍼센트 감소"
        result, _ = validate(food, plan)
        baseline, _ = validate(food, food.plan)
        check(result == baseline, "초안이 최종 JSON에 영향")
        rendered = app.render_briefing(result, food.ctx["metrics"], food.ctx["retrieved_documents"], food.ctx["bi_context"], food.ctx["question"])
        check(SENTINEL not in rendered and "이십점팔" not in rendered, "초안이 최종 TXT에 유입")
    test("isolation", "false numbers and causal draft excluded", isolate)

    bad = copy.deepcopy(food.plan)
    bad["claim_ids"].remove("QUARTER_PATH")
    good = copy.deepcopy(food.plan)
    good["draft"] = SENTINEL
    test("control_flow", "first attempt success", lambda: mock_main(food,[fake_response(good)],True,1))
    test("control_flow", "retry then success", lambda: mock_main(food,[fake_response(bad),fake_response(good)],True,2,"필수 분석 누락"))
    test("control_flow", "retry exhausted blocks output", lambda: mock_main(food,[fake_response(bad) for _ in range(3)],False,3,"필수 분석 누락"))
    test("control_flow", "malformed JSON then recovery", lambda: mock_main(food,[fake_response("{"),fake_response(good)],True,2))
    test("control_flow", "refusal exhausted blocks output", lambda: mock_main(food,[fake_response("",refusal="mock refusal") for _ in range(3)],False,3,"LLM 응답 거부"))

    # Exploratory diagnostics: do not fold known scope limitations into PASS counts.
    diagnostics = []
    for question, expectation in [
        ("점포 수 정의와 자료 업데이트 시기를 함께 알려줘.", "두 요청 모두 답변하거나 미지원 부분 명시"),
        ("분기 자료 업데이트 시기는 언제인가요?", "현재 고정 검색 문맥 및 자동응답 지원 범위 확인"),
    ]:
        # These tests use fixed already-retrieved evidence, not a new vector search.
        cat, req, status, reason = catalog_for(food, question=question, default=False)
        diagnostics.append({"question":question,"observed_status":status,"claim_ids":sorted(cat),
                            "reason":reason,"review_target":expectation,"scope":"fixed retrieved context"})
    passed = sum(r["status"] == "PASS" for r in results)
    report = {"executed_at":datetime.now().astimezone().isoformat(),"briefing_version":VERSION,
              "source_sha256":hashlib.sha256(Path(app.__file__).read_bytes()).hexdigest(),
              "source_hash_meaning":"code under test, not proof of code used in archived runs",
              "run_ids":[entry[1] for entry in RUNS],"api_calls":0,"total":len(results),"passed":passed,
              "failed":len(results)-passed,"status":"PASS" if passed==len(results) else "FAIL",
              "results":results,"scope_diagnostics":diagnostics,
              "limitations":["Archived BI/RAG inputs; no full CSV or Chroma re-run.","New questions test policy with fixed retrieved evidence, not live retrieval or generation.","Control-flow tests mock external services and use temporary BI sentinel.","No general semantic correctness or LLM autonomy guarantee."]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"\n{passed}/{len(results)} PASS | {report['status']}")
    for d in diagnostics:
        print("[DIAGNOSTIC]",d["question"],"=>",d["observed_status"],d["claim_ids"])
    print("Saved:",args.output)
    return 0 if report["status"]=="PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
