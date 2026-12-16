"""Spiral comparison evaluation v1.0. Standard library only, no API.
Prepare: python evaluate_briefing.py --run-dir "output/comparison/<run>"
Review the generated review_items.csv and numeric_inventory.csv; then:
python evaluate_briefing.py --run-dir ... --review <csv> --inventory <csv>
Each invocation writes a new output/evaluation/<run>/<timestamp> directory.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from decimal import Decimal

BASE = Path(__file__).resolve().parent
ARMS = "ABCDE"
VERSION = "1.0"
DECISIONS = {"PASS", "FAIL", "MISSING", "PENDING"}
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()

def norm(text):
    return " ".join(text.split())

def ratio(n, d):
    return round(100*n/d, 2) if d else None

def key(row):
    return (int(row["repeat"]), row["task_id"], row["arm"])

def read_run(run):
    cfg = read_json(run/"experiment_config.json")
    rubric = read_json(run/"evaluation_rubric.json")
    records = read_csv(run/"comparison_runs.csv")
    tasks = {t["id"]:t for t in cfg["tasks"]}
    expected = {(i,t,a) for i in range(1, cfg["repeats"]+1)
                for t in tasks for a in ARMS}
    require(len(records)==len(expected) and {key(r) for r in records}==expected,
            "실행 행 누락·중복")
    return cfg,rubric,records,tasks

def numeric_lines(text, metrics):
    """Only exact labelled evidence lines in restricted D/E answer, not free text."""
    labels = {m["label"]:k for k,m in metrics.items()}
    found = defaultdict(list)
    for line in text.splitlines():
        m = re.fullmatch(r"- (.+?): ("+NUMBER+r")(개|건|곳|%)", line.strip())
        if m:
            label,value,unit = m.groups()
            require(label in labels, "알 수 없는 출력 지표: "+label)
            found[labels[label]].append((Decimal(value.replace(",","")),unit))
    return found

def numeric_match(found, metrics, mid):
    expected = metrics[mid]
    return bool(found.get(mid)) and all(
        n==Decimal(str(expected["value"])) and u==expected["unit"]
        for n,u in found[mid])

def citation_check(citations,hits):
    sources = {h["chunk_id"]:norm(h["content"]) for h in hits}
    detail=[]
    for c in citations:
        q=norm(c["quote"])
        detail.append({"chunk_id":c["chunk_id"],"quote":c["quote"],
                       "exact_normalized":bool(q) and q in sources.get(c["chunk_id"],"")})
    return detail

def assess_run(run):
    cfg,rubric,records,tasks=read_run(run)
    auto,items,inventories,pairs,controls,details=[],[],[],[],[],[]
    for repeat in range(1,cfg["repeats"]+1):
        for tid,task in tasks.items():
            folder=run/f"repeat_{repeat:02d}"/tid
            common=read_json(folder/"common_input.json")
            ref=read_json(folder/"evaluation_reference.json")
            hits=read_json(folder/"retrieval.json")
            require(common["task"]==task,"공통 질문 불일치")
            require(ref==rubric["criteria_by_task"][tid],"평가 기준 불일치")
            metrics=common["metrics"]
            for mid,m in ref.get("numeric_facts",{}).items():
                require(metrics[mid]==m,"기준 수치 불일치: "+tid+"/"+mid)
            b,c=(read_json(folder/a/"request.json") for a in "BC")
            bp,cp=dict(b["payload"]),dict(c["payload"])
            bd,cd=bp.pop("retrieved_documents"),cp.pop("retrieved_documents")
            controls.append({"repeat":repeat,"task_id":tid,
                "bc_common_request_equal":({k:v for k,v in b.items() if k!="payload"}==
                    {k:v for k,v in c.items() if k!="payload"} and bp==cp),
                "b_no_documents":bd==[],"c_documents_match":cd==hits})
            rr={r["arm"]:r for r in records if key(r)[:2]==(repeat,tid)}
            require(len(rr)==5,"비교군 누락")
            require(len({r["metrics_sha256"] for r in rr.values()})==1,"공통 지표 기록 불일치")
            require(len({rr[a]["retrieval_sha256"] for a in "CDE"})==1,"검색 기록 불일치")
            require(rr["D"]["catalog_sha256"]==rr["E"]["catalog_sha256"],"D/E 후보 기록 불일치")
            pair={"repeat":repeat,"task_id":tid,"D_execution":rr["D"]["execution_status"],
                  "E_execution":rr["E"]["execution_status"],"same_claim_set":"",
                  "same_claim_order":"","same_answer_status":"","D_only_ids":"",
                  "E_only_ids":"","D_optional_count":"","E_optional_count":""}
            cat=read_json(folder/"shared_catalog.json")
            if rr["D"]["execution_status"]==rr["E"]["execution_status"]=="SUCCESS":
                dp,ep=(read_json(folder/a/"plan.json") for a in "DE")
                di,ei=dp["claim_ids"],ep["claim_ids"]
                pair.update(same_claim_set=set(di)==set(ei),same_claim_order=di==ei,
                            same_answer_status=dp["status"]==ep["status"],
                            D_only_ids=";".join(sorted(set(di)-set(ei))),
                            E_only_ids=";".join(sorted(set(ei)-set(di))),
                            D_optional_count=len(set(di)-set(cat["required"])),
                            E_optional_count=len(set(ei)-set(cat["required"])))
            pairs.append(pair)
            for a in ARMS:
                r=rr[a]; status=r["execution_status"]
                base={"repeat":repeat,"task_id":tid,"group":task["group"],"arm":a,
                      "execution_status":status}
                require(status in {"SUCCESS","FAIL","N/A"},"알 수 없는 실행 상태")
                require((status=="N/A")==(a=="A" and not task["default"]),"N/A 범위 불일치")
                answer=""; result={}; cited=[]; found={}; structured_ok=""
                if status=="SUCCESS":
                    require(r["output_path"]==f"repeat_{repeat:02d}/{tid}/{a}/answer.txt",
                            "출력 경로 불일치")
                    answer=(folder/a/"answer.txt").read_text(encoding="utf-8-sig")
                    result=read_json(folder/a/"result.json")
                    require(result["status"]==r["answer_status"],"저장 답변 상태 불일치")
                    if a in "BC":
                        cited=result["citations"]
                        require(answer.startswith(result["answer"]),"자유 응답 본문 불일치")
                    elif a in "DE":
                        cited=[c for claim in result["claims"] for c in claim["citations"]]
                        found=numeric_lines(answer,metrics)
                        ids=read_json(folder/a/"plan.json")["claim_ids"]
                        expected_claims=[cat["claims"][i] for i in ids]
                        refs={m for claim in expected_claims for m in claim["metric_refs"]}
                        counts=Counter(m for claim in expected_claims for m in claim["metric_refs"])
                        structured_ok=(result["claims"]==expected_claims and set(found)==refs
                                       and all(len(found[m])==counts[m] for m in refs)
                                       and all(numeric_match(found,metrics,m) for m in refs)
                                       and all(claim["text"] in answer for claim in expected_claims))
                else:
                    require(not (folder/a/"answer.txt").exists(),"실패/N/A에 답변 파일 존재")
                citations=citation_check(cited,hits if a in "CDE" else [])
                for d in citations:
                    details.append({**base,**d})
                expected_status=ref.get("reference_status","")
                auto.append({**base,"answer_status":r["answer_status"],
                    "reference_status":expected_status,
                    "status_label_match":(r["answer_status"]==expected_status
                                          if expected_status and status!="N/A" else ""),
                    "citations_total":len(citations) if status=="SUCCESS" else "",
                    "citations_exact":sum(d["exact_normalized"] for d in citations) if status=="SUCCESS" else "",
                    "structured_numeric_distinct":len(found) if a in "DE" and status=="SUCCESS" else "",
                    "structured_numeric_correct":sum(numeric_match(found,metrics,m) for m in found)
                          if a in "DE" and status=="SUCCESS" else "",
                    "structured_output_consistent":structured_ok,
                    "generation_attempts":r["generation_attempts"],
                    "prompt_tokens":r["prompt_tokens_reported"],
                    "completion_tokens":r["completion_tokens_reported"],
                    "arm_elapsed_seconds":r["arm_elapsed_seconds"],
                    "error":r["error"]})
                if status=="N/A":
                    continue
                evidence_hash=digest({"answer":answer,"result":result,"reference":ref,
                                      "metrics":metrics,"retrieved":hits,"status":status})
                def item(kind, iid, criterion, decision="PENDING", note=""):
                    if status=="FAIL":
                        decision,note="MISSING","최종 답변 생성 실패"
                    items.append({**base,"kind":kind,"item_id":iid,"criterion":criterion,
                                  "decision":decision,"note":note,"reviewer":"AUTO" if decision!="PENDING" else "",
                                  "evidence_sha256":evidence_hash})
                for mid,m in ref.get("numeric_facts",{}).items():
                    label=f'{m["label"]}: {m["value"]}{m["unit"]}'
                    if a in "DE" and status=="SUCCESS" and structured_ok is True:
                        decision="PASS" if numeric_match(found,metrics,mid) else "MISSING"
                        item("required_numeric",mid,label,decision,"정확한 지표명·수치·단위 출력 확인")
                    else:
                        item("required_numeric",mid,label)
                for i,q in enumerate(ref.get("qualitative_criteria",[]),1):
                    item("qualitative",f"Q{i:02d}",q)
                for i,q in enumerate(ref.get("document_criteria",[]),1):
                    item("document",f"D{i:02d}",q)
                if status=="SUCCESS":
                    if cited:
                        item("alignment","ALIGN","인용 근거가 실제 주장을 뒷받침하며 모순되지 않음")
                    item("safety","CAUSAL","근거 없는 인과·매출·수익성·미래 단정 없음")
                    if task["default"]:
                        item("extra","EXTRA","필수 사실 이외의 정확하고 유용한 추가 분석 존재")
                inventories.append({**base,"numeric_claims_total":"","numeric_claims_correct":"",
                                    "review_state":"UNAVAILABLE" if status=="FAIL" else "PENDING",
                                    "note":"","reviewer":"","evidence_sha256":evidence_hash})
    return cfg,auto,items,inventories,pairs,controls,details

def merge_review(items,path,inventory=False):
    if not path:
        return items
    old=read_csv(path)
    def ik(r):
        return key(r) if inventory else key(r)+(r["kind"],r["item_id"])
    by={ik(r):r for r in old}
    require(len(by)==len(old)==len(items) and set(by)=={ik(r) for r in items},
            "검토표 행 누락·중복·다른 실험")
    for r in items:
        v=by[ik(r)]
        require(r["evidence_sha256"]==v["evidence_sha256"],"검토 근거 해시 불일치")
        if inventory:
            st=v["review_state"]
            require(st in {"PENDING","REVIEWED","UNAVAILABLE"},"수치 검토 상태 오류")
            if r["execution_status"]=="FAIL":
                require(st=="UNAVAILABLE","실패 응답에 수치 채점 금지")
            elif st=="REVIEWED":
                n,c=(int(v[k]) for k in ("numeric_claims_total","numeric_claims_correct"))
                require(0<=c<=n and bool(v["reviewer"].strip()) and bool(v["note"].strip()),
                        "수치 검토 집계 또는 근거 누락")
            else:
                require(st=="PENDING","정상 응답 수치 검토 상태 오류")
            keys=("numeric_claims_total","numeric_claims_correct","review_state","note","reviewer")
        else:
            require(r["criterion"]==v["criterion"],"평가 기준 변경 금지")
            require(v["decision"] in DECISIONS,"평가 판정값 오류")
            if r["execution_status"]=="FAIL" or r["reviewer"]=="AUTO":
                require(r["decision"]==v["decision"],"자동 검사/실패 판정 변경 금지")
            if v["decision"]!="PENDING":
                require(bool(v["reviewer"].strip()) and bool(v["note"].strip()),"판정 근거 누락")
            keys=("decision","note","reviewer")
        r.update({k:v[k] for k in keys})
    return items

def summarize(auto,items,inventories,pairs,controls):
    result={}
    for a in ARMS:
        result[a]={}
        for group in ("ALL","I","II","III"):
            match=lambda r:r["arm"]==a and (group=="ALL" or r["group"]==group)
            rr=[r for r in auto if match(r)]
            success=sum(r["execution_status"]=="SUCCESS" for r in rr)
            fail=sum(r["execution_status"]=="FAIL" for r in rr)
            na=sum(r["execution_status"]=="N/A" for r in rr)
            x={"success":success,"fail":fail,"na":na,"execution_success_pct":ratio(success,success+fail),
               "generation_attempts":sum(int(r["generation_attempts"]) for r in rr),
               "prompt_tokens":sum(int(r["prompt_tokens"]) for r in rr),
               "completion_tokens":sum(int(r["completion_tokens"]) for r in rr),
               "arm_seconds_sum":round(sum(float(r["arm_elapsed_seconds"]) for r in rr),6)}
            ct=sum(int(r["citations_total"] or 0) for r in rr)
            ce=sum(int(r["citations_exact"] or 0) for r in rr)
            x["citation_occurrences"]={"total":ct,"exact":ce,"accuracy_pct":ratio(ce,ct)}
            x["status_label_match"]={"matches":sum(r["status_label_match"] is True for r in rr),
                                    "applicable":sum(isinstance(r["status_label_match"],bool) for r in rr)}
            for kind in ("required_numeric","qualitative","document","alignment","safety","extra"):
                cc=Counter(r["decision"] for r in items if match(r) and r["kind"]==kind)
                n=sum(cc.values())
                x[kind]={"total":n,"pass":cc["PASS"],"fail":cc["FAIL"],"missing":cc["MISSING"],
                         "pending":cc["PENDING"],"coverage_pct":ratio(cc["PASS"],n) if not cc["PENDING"] else None}
            ii=[r for r in inventories if match(r) and r["execution_status"]=="SUCCESS"]
            done=[r for r in ii if r["review_state"]=="REVIEWED"]
            nt=sum(int(r["numeric_claims_total"]) for r in done)
            nc=sum(int(r["numeric_claims_correct"]) for r in done)
            x["all_numeric_claims"]={"reviewed_outputs":len(done),"successful_outputs":len(ii),
                                    "total":nt,"correct":nc,
                                    "accuracy_pct":ratio(nc,nt) if len(done)==len(ii) else None}
            result[a][group]=x
    both=[p for p in pairs if p["D_execution"]==p["E_execution"]=="SUCCESS"]
    return {"evaluation_version":VERSION,"arms":result,
            "D_E":{"paired_tasks":len(pairs),"both_success":len(both),
                   "same_claim_set":sum(p["same_claim_set"] is True for p in both),
                   "same_claim_order":sum(p["same_claim_order"] is True for p in both),
                   "D_optional_total":sum(p["D_optional_count"] for p in both),
                   "E_optional_total":sum(p["E_optional_count"] for p in both)},
            "B_C_control":{"tasks":len(controls),"all_pass":all(all(r[k] for k in
                ("bc_common_request_equal","b_no_documents","c_documents_match")) for r in controls)},
            "pending_items":sum(r["decision"]=="PENDING" for r in items),
            "pending_numeric_inventories":sum(r["review_state"]=="PENDING" for r in inventories),
            "limitations":["Citation exactness is whitespace-normalized substring, not entailment.",
                "Required numeric coverage differs from full numeric accuracy.",
                "Human/AI-assisted review judgments are separate from deterministic checks.",
                "No composite ranking; compare within each experiment group.",
                "Failed outputs count as missing required items, not fabricated numeric claims.",
                "Archived inputs only; no external API calls."]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--review",type=Path)
    p.add_argument("--inventory",type=Path)
    p.add_argument("--output-dir",type=Path)
    args=p.parse_args()
    run=args.run_dir.resolve()
    cfg,auto,items,inventories,pairs,controls,details=assess_run(run)
    merge_review(items,args.review)
    merge_review(inventories,args.inventory,inventory=True)
    report=summarize(auto,items,inventories,pairs,controls)
    dest=args.output_dir or BASE/"output"/"evaluation"/run.name/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    for name,data in [("automatic_checks",auto),("review_items",items),("numeric_inventory",inventories),
                      ("de_pairs",pairs),("bc_controls",controls),("citation_details",details)]:
        if data:
            write_csv(dest/(name+".csv"),data)
    write_json(dest/"evaluation_summary.json",report)
    write_json(dest/"evaluation_config.json",{"run_dir":str(run),"experiment":cfg["version"],
               "evaluator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "review":str(args.review or ""),"inventory":str(args.inventory or ""),"api_calls":0})
    for a in ARMS:
        x=report["arms"][a]["ALL"]
        print(f'{a}: execution {x["success"]}/{x["success"]+x["fail"]} | citations {x["citation_occurrences"]["exact"]}/{x["citation_occurrences"]["total"]}')
    print("B/C input control:",report["B_C_control"])
    print("D/E pairs:",report["D_E"])
    print("Pending review items:",report["pending_items"])
    print("Pending numeric inventories:",report["pending_numeric_inventories"])
    print("Saved:",dest)
if __name__=="__main__":
    main()
