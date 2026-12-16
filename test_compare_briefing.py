"""Spiral comparison/evaluation regression & fault injection, no API calls.
Run from project root: python test_compare_briefing.py
Only temporary copies are mutated. Known evaluator gaps are reported separately.
"""
import argparse
import copy
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import compare_briefing as runner
import evaluate_briefing as ev

BASE = Path(__file__).resolve().parent
RUN_ID = '20261127_180803_248946'

def require(ok, msg):
    if not ok:
        raise AssertionError(msg)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def tree(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob('*') if p.is_file()}

def reject(fn, text):
    try:
        fn()
    except ValueError as exc:
        require(text in str(exc), f'Unexpected rejection: {exc}')
    else:
        raise AssertionError('Expected rejection: '+text)

def edit_json(path, change):
    obj = ev.read_json(path)
    change(obj)
    ev.write_json(path, obj)

def edit_csv(path, change):
    rows = ev.read_csv(path)
    fields = list(rows[0])
    change(rows)
    ev.write_csv(path, rows, fields)

def summary(bundle):
    _, auto, items, inventories, pairs, controls, _ = bundle
    return ev.summarize(auto, items, inventories, pairs, controls)

def independent_audit(run):
    """Additional test-side checks; not claimed to be production evaluator features."""
    cfg, _, rows, tasks = ev.read_run(run)
    for row in rows:
        rep, tid, arm = ev.key(row)
        f = run / f'repeat_{rep:02d}' / tid
        actual = ev.read_json(f / arm / 'execution.json')
        require(all(str(actual[k]) == v for k,v in row.items()), 'CSV/execution mismatch')
        common = ev.read_json(f/'common_input.json')
        require(row['metrics_sha256']==ev.digest(common['metrics']), 'actual metric hash mismatch')
        hits = ev.read_json(f/'retrieval.json')
        cat = ev.read_json(f/'shared_catalog.json')
        if arm in 'CDE':
            require(row['retrieval_sha256']==ev.digest(hits), 'actual retrieval hash mismatch')
        if arm in 'DE':
            require(row['catalog_sha256']==ev.digest(cat['claims']), 'actual catalog hash mismatch')
        if arm in 'BC':
            request=ev.read_json(f/arm/'request.json')
            require(request['payload']['metrics']==common['metrics'], 'actual request metrics mismatch')
        attempts=ev.read_json(f/arm/'attempts.json')
        require(len(attempts)==int(row['generation_attempts']), 'attempt count mismatch')
        for tok in ('prompt_tokens','completion_tokens'):
            require(sum((a.get('usage') or {}).get(tok,0) or 0 for a in attempts)==int(row[tok+'_reported']), 'token count mismatch')
        if row['execution_status']=='SUCCESS' and arm in 'DE':
            plan=ev.read_json(f/arm/'plan.json')
            ids=plan['claim_ids']
            require(len(ids)==len(set(ids)) and set(cat['required'])<=set(ids)<=set(cat['claims']), 'plan ID mismatch')
    return len(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=BASE/'output'/'comparison'/RUN_ID)
    p.add_argument('--review',type=Path,default=BASE/'spiral_review_items_draft.csv')
    p.add_argument('--inventory',type=Path,default=BASE/'spiral_numeric_inventory_draft.csv')
    p.add_argument('--output',type=Path,default=BASE/'output'/'tests'/'compare_briefing_test_results.json')
    args=p.parse_args()
    run=args.run_dir.resolve()
    require(run.is_dir(),f'Comparison directory missing: {run}')
    original=tree(run)
    review_sha=sha(args.review); inventory_sha=sha(args.inventory)
    results=[]; diagnostics=[]
    def test(name, fn):
        try:
            fn()
        except Exception as exc:
            results.append(dict(name=name,status='FAIL',error=str(exc)))
            print(f'[FAIL] {name}: {exc}')
        else:
            results.append(dict(name=name,status='PASS',error=None))
            print(f'[PASS] {name}')
    def fresh(): return ev.assess_run(run)
    def merged():
        b=fresh(); ev.merge_review(b[2],args.review); ev.merge_review(b[3],args.inventory,inventory=True); return b
    def mutate(name, change, check):
        def work():
            with tempfile.TemporaryDirectory() as tmp:
                clone=Path(tmp)/'run'; shutil.copytree(run,clone)
                change(clone); check(clone)
        test(name,work)
    def csv_fault(name, change, message):
        mutate(name,lambda r:edit_csv(r/'comparison_runs.csv',change),lambda r:reject(lambda:ev.assess_run(r),message))
    def row(rows,tid='I01',arm='B'):
        return next(r for r in rows if r['task_id']==tid and r['arm']==arm)
    def review_fault(name, change, message, inv=False):
        def work():
            with tempfile.TemporaryDirectory() as tmp:
                f=Path(tmp)/'modified.csv'; shutil.copyfile(args.inventory if inv else args.review,f)
                edit_csv(f,change); items=fresh()[3 if inv else 2]
                reject(lambda:ev.merge_review(items,f,inventory=inv),message)
        test(name,work)
    def check_equal(actual,expected): require(actual==expected,f'{actual!r} != {expected!r}')
    # Block accidental live calls throughout the suite.
    with patch.object(runner.app,'create_client',side_effect=AssertionError('Live API prohibited')), \
         patch.object(runner.app,'retrieve_many',side_effect=AssertionError('Live retrieval prohibited')), \
         patch.object(runner.app,'generate_plan',side_effect=AssertionError('Live generation prohibited')):
        test('replay / runner source hash',lambda:check_equal(sha(Path(runner.__file__)),ev.read_json(run/'experiment_config.json')['runner_sha256']))
        test('replay / independent archive audit',lambda:check_equal(independent_audit(run),60))
        def replay_counts():
            s=summary(fresh()); expected=ev.read_json(run/'comparison_summary.json')
            for a in ev.ARMS:
                x=s['arms'][a]['ALL']; e=expected['by_arm'][a]
                check_equal([x['success'],x['fail'],x['na'],x['generation_attempts']],[e['SUCCESS'],e['FAIL'],e['N/A'],e['generation_attempts']])
            check_equal([sum(s['arms'][a]['ALL'][k] for a in ev.ARMS) for k in ('success','fail','na')],[48,3,9])
        test('replay / counts and failed rows retained',replay_counts)
        test('replay / B-C controls',lambda:check_equal(summary(fresh())['B_C_control'],{'tasks':12,'all_pass':True}))
        test('replay / D-E pairs',lambda:check_equal(summary(fresh())['D_E'],dict(paired_tasks=12,both_success=9,same_claim_set=9,same_claim_order=6,D_optional_total=0,E_optional_total=0)))
        test('replay / citations',lambda:check_equal([(summary(fresh())['arms'][a]['ALL']['citation_occurrences']['exact'],summary(fresh())['arms'][a]['ALL']['citation_occurrences']['total']) for a in 'CDE'],[(13,14),(20,20),(20,20)]))
        test('replay / pending kept',lambda:check_equal((lambda s:(s['pending_items'],s['pending_numeric_inventories']))(summary(fresh())),(358,48)))
        def review_replay():
            s=summary(merged()); check_equal((s['pending_items'],s['pending_numeric_inventories']),(0,0))
            check_equal([s['arms'][a]['I']['required_numeric']['pass'] for a in ev.ARMS],[27,31,33,36,36])
            check_equal([(s['arms'][a]['ALL']['all_numeric_claims']['correct'],s['arms'][a]['ALL']['all_numeric_claims']['total']) for a in ev.ARMS],[(138,138),(72,76),(60,70),(45,45),(45,45)])
        test('replay / merged review results',review_replay)
        test('replay / deterministic summary',lambda:check_equal(summary(merged()),summary(merged())))
        csv_fault('fault / missing execution row',lambda r:r.pop(),'실행 행 누락·중복')
        csv_fault('fault / duplicate execution row',lambda r:r.__setitem__(-1,copy.deepcopy(r[0])),'실행 행 누락·중복')
        csv_fault('fault / failed row removed',lambda r:r.remove(row(r,'N01','D')),'실행 행 누락·중복')
        csv_fault('fault / metrics hash divergence',lambda r:row(r).__setitem__('metrics_sha256','bad'),'공통 지표 기록 불일치')
        csv_fault('fault / retrieval hash divergence',lambda r:row(r,arm='C').__setitem__('retrieval_sha256','bad'),'검색 기록 불일치')
        csv_fault('fault / D-E catalog hash divergence',lambda r:row(r,arm='E').__setitem__('catalog_sha256','bad'),'D/E 후보 기록 불일치')
        csv_fault('fault / invalid N/A',lambda r:row(r).__setitem__('execution_status','N/A'),'N/A 범위 불일치')
        csv_fault('fault / invalid answer status',lambda r:row(r).__setitem__('answer_status','WRONG'),'저장 답변 상태 불일치')
        mutate('fault / failed answer file',lambda r:(r/'repeat_01/N01/D/answer.txt').write_text('fake',encoding='utf-8'),lambda r:reject(lambda:ev.assess_run(r),'실패/N/A에 답변 파일 존재'))
        mutate('fault / reference numeric mismatch',lambda r:edit_json(r/'repeat_01/I01/common_input.json',lambda x:x['metrics']['stores_q1'].__setitem__('value',999)),lambda r:reject(lambda:ev.assess_run(r),'기준 수치 불일치'))
        mutate('fault / rubric mismatch',lambda r:edit_json(r/'repeat_01/I01/evaluation_reference.json',lambda x:x.__setitem__('note','changed')),lambda r:reject(lambda:ev.assess_run(r),'평가 기준 불일치'))
        def control_bad(r): require(not summary(ev.assess_run(r))['B_C_control']['all_pass'],'B/C mismatch not detected')
        mutate('fault / B prompt changed',lambda r:edit_json(r/'repeat_01/I01/B/request.json',lambda x:x.__setitem__('system_prompt','changed')),control_bad)
        mutate('fault / B metric changed',lambda r:edit_json(r/'repeat_01/I01/B/request.json',lambda x:x['payload']['metrics']['stores_q1'].__setitem__('value',999)),control_bad)
        mutate('fault / B given documents',lambda r:edit_json(r/'repeat_01/I01/B/request.json',lambda x:x['payload'].__setitem__('retrieved_documents',[{'fake':1}])),control_bad)
        mutate('fault / C documents removed',lambda r:edit_json(r/'repeat_01/I01/C/request.json',lambda x:x['payload'].__setitem__('retrieved_documents',[])),control_bad)
        def bad_cite(r):
            d=ev.assess_run(r)[6]; require(any(x['chunk_id']=='FAKE' and not x['exact_normalized'] for x in d),'invalid citation undetected')
        mutate('fault / nonexistent citation source',lambda r:edit_json(r/'repeat_01/I01/C/result.json',lambda x:x['citations'].append({'chunk_id':'FAKE','quote':'fake quote'})),bad_cite)
        test('fault / fabricated quotation',lambda:check_equal(ev.citation_check([{'chunk_id':'x','quote':'invented'}],[{'chunk_id':'x','content':'real text'}])[0]['exact_normalized'],False))
        def bad_number(r):
            a=next(x for x in ev.assess_run(r)[1] if x['task_id']=='I01' and x['arm']=='D'); require(a['structured_output_consistent'] is False,'changed numeric line undetected')
        def alter_number(r):
            f=r/'repeat_01/I01/D/answer.txt'; s=f.read_text(encoding='utf-8'); require('50,639개' in s,'fixture missing'); f.write_text(s.replace('50,639개','99,999개',1),encoding='utf-8')
        mutate('fault / structured numeric alteration',alter_number,bad_number)
        review_fault('review / missing row',lambda r:r.pop(),'검토표 행 누락·중복')
        review_fault('review / duplicate row',lambda r:r.__setitem__(-1,copy.deepcopy(r[0])),'검토표 행 누락·중복')
        review_fault('review / evidence hash changed',lambda r:r[0].__setitem__('evidence_sha256','bad'),'검토 근거 해시 불일치')
        review_fault('review / criterion changed',lambda r:r[0].__setitem__('criterion','changed'),'평가 기준 변경 금지')
        review_fault('review / invalid decision',lambda r:r[0].__setitem__('decision','UNKNOWN'),'평가 판정값 오류')
        review_fault('review / failed output promoted',lambda r:next(x for x in r if x['execution_status']=='FAIL').__setitem__('decision','PASS'),'자동 검사/실패 판정 변경 금지')
        review_fault('review / automatic score overwritten',lambda r:next(x for x in r if x['arm']=='D' and x['kind']=='required_numeric' and x['decision']=='PASS').__setitem__('decision','FAIL'),'자동 검사/실패 판정 변경 금지')
        review_fault('review / missing reasoning',lambda r:next(x for x in r if x['decision']=='PASS').__setitem__('note',''),'판정 근거 누락')
        review_fault('inventory / impossible accuracy',lambda r:next(x for x in r if x['review_state']=='REVIEWED').update(numeric_claims_total='1',numeric_claims_correct='2'),'수치 검토 집계 또는 근거 누락',True)
        review_fault('inventory / negative counts',lambda r:next(x for x in r if x['review_state']=='REVIEWED').update(numeric_claims_total='-1',numeric_claims_correct='-1'),'수치 검토 집계 또는 근거 누락',True)
        review_fault('inventory / failed output scored',lambda r:next(x for x in r if x['execution_status']=='FAIL').__setitem__('review_state','REVIEWED'),'실패 응답에 수치 채점 금지',True)
        def runner_check(change=None,msg=None):
            rows=[ev.read_json(run/f'repeat_{int(r["repeat"]):02d}'/r['task_id']/r['arm']/'execution.json') for r in ev.read_csv(run/'comparison_runs.csv')]
            log=ev.read_json(run/'retrieval_log.json')
            with tempfile.TemporaryDirectory() as tmp:
                report=Path(tmp); (report/'report.html').write_text('sentinel',encoding='utf-8'); data={'test':{'path':report,'hashes':runner.hashes(report)}}
                if change: change(rows,report)
                fn=lambda:runner.summarize(rows,log,data,1,runner.MODEL)
                if msg: reject(fn,msg)
                else: check_equal(fn()['generation_attempts'],42)
        test('runner / summary replay',runner_check)
        test('runner / missing execution',lambda:runner_check(lambda r,p:r.pop(),'실험 행 누락/중복'))
        test('runner / E generation prohibited',lambda:runner_check(lambda r,p:row(r,arm='E').__setitem__('generation_attempts',1),'A/E 생성 호출 발생'))
        test('runner / report mutation detected',lambda:runner_check(lambda r,p:(p/'report.html').write_text('changed',encoding='utf-8'),'기존 보고서 변경 감지'))
        def raw_record(content): return {'finish_reason':'stop','refusal':None,'content':content}
        test('runner / free output keeps factual error for review',lambda:check_equal(runner.parse_free(raw_record(json.dumps({'status':'ANSWERABLE','answer':'허위 수치 999999','citations':[]})))['answer'],'허위 수치 999999'))
        test('runner / malformed free JSON rejected',lambda:reject(lambda:runner.parse_free(raw_record('{')),'Expecting'))
        # Diagnostics: expected to identify actual gaps, not counted as passing tests.
        def diag(name, change, inspect):
            with tempfile.TemporaryDirectory() as tmp:
                clone=Path(tmp)/'run'; shutil.copytree(run,clone); change(clone)
                try: observed=inspect(clone)
                except Exception as exc: observed='Rejected: '+str(exc)
                diagnostics.append({'name':name,'observed':observed}); print('[DIAGNOSTIC]',name,'=>',observed)
        def equal_hash_tamper(r):
            edit_csv(r/'comparison_runs.csv',lambda rows:[x.__setitem__('metrics_sha256','same_fake') for x in rows if x['task_id']=='I01'])
        def inspect_hash(r):
            ev.assess_run(r)
            try: independent_audit(r)
            except AssertionError as exc: return 'Evaluator accepted; independent audit rejected: '+str(exc)
            return 'Both accepted'
        diag('equal but forged metric hashes',equal_hash_tamper,inspect_hash)
        def append_sentence(r):
            p=r/'repeat_01/I01/D/answer.txt'; p.write_text(p.read_text(encoding='utf-8')+'\n허위 주장: 매출은 반드시 증가한다.\n',encoding='utf-8')
        diag('extra unverified sentence in D TXT',append_sentence,lambda r:str(next(x['structured_output_consistent'] for x in ev.assess_run(r)[1] if x['task_id']=='I01' and x['arm']=='D'))+' (structured check; semantic review still required)')
        diag('missing retrieval artifact',lambda r:(r/'repeat_01/I01/retrieval.json').unlink(),lambda r:ev.assess_run(r) and 'Accepted')
        test('preservation / original archive and review files unchanged',lambda:check_equal((tree(run),sha(args.review),sha(args.inventory)),(original,review_sha,inventory_sha)))
    passed=sum(r['status']=='PASS' for r in results)
    report=dict(executed_at=datetime.now().astimezone().isoformat(),run_dir=str(run),runner_sha256=sha(Path(runner.__file__)),evaluator_sha256=sha(Path(ev.__file__)),total=len(results),passed=passed,failed=len(results)-passed,status='PASS' if passed==len(results) else 'FAIL',api_calls=0,results=results,diagnostics=diagnostics,limitations=['Archived run only; no fresh generation or retrieval.','Semantic review replay is not an independent semantic judgment.','Diagnostics are not passing tests and expose gaps in production checks.','Runner summary report preservation uses a temporary sentinel.'])
    args.output.parent.mkdir(parents=True,exist_ok=True); ev.write_json(args.output,report)
    print(f'\n{passed}/{len(results)} PASS | {report["status"]}\nSaved: {args.output}')
    if report['failed']: raise SystemExit(1)

if __name__=='__main__': main()
