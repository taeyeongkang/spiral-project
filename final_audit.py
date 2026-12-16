"""Spiral final release audit v1.0 (frozen comparison run, no API).
python final_audit.py [--run-dir PATH]
Original comparison/report files are read-only. PASS means integrity, not semantic truth.
"""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import compare_briefing as runner
import evaluate_briefing as ev

app = runner.app
BASE = Path(__file__).resolve().parent
VERSION = '1.0'
RUN_ID = '20261127_180803_248946'
# Reference calculated from the submitted archive before audit, not from current inputs.
ARCHIVE_FILES = 432
ARCHIVE_SHA256 = '56141d5e54a4f45313be4dea1a049e14ee12c8e4d66b66e81eb37929969a7e8f'
RUNNER_SHA256 = '435c6d621a4b7e03f109f0e310b611a657e8ebce82368d6f5dc135cdbda8a23f'
APP_SHA256 = '811b8c06fd58fd7d181c7e6aa9903672f40c6819ac7dac813a8dc017fd35ee23'
RAW_NAME = '서울시 상권분석서비스(점포-상권)_2025년.csv'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tree(root):
    require(root.is_dir(), f'폴더 누락: {root}')
    paths = list(root.rglob('*'))
    require(not any(p.is_symlink() for p in paths), f'심볼릭 링크 금지: {root}')
    return {p.relative_to(root).as_posix(): sha(p) for p in paths if p.is_file()}


def read(path):
    return ev.read_json(path)


def exact_text(path, expected):
    # Universal newline conversion permits Windows CRLF only; no strip/substring match.
    require(path.read_text(encoding='utf-8') == expected,
            f'전체 출력 불일치: {path}')


def rebuild_restricted(folder, task, context, metrics, hits, shared, arm):
    catalog, required, expected, reason = shared
    policy = {'catalog': catalog, 'required': sorted(required),
              'policy_status': expected, 'reason': reason}
    require(read(folder/'policy.json') == policy, f'정책 불일치: {folder}')
    plan = read(folder/'plan.json')
    if arm == 'E':
        ids = [k for k in runner.E_ORDER if k in required] + sorted(required-set(runner.E_ORDER))
        require(plan == {'status': expected, 'claim_ids': ids, 'draft': ''},
                f'E 고정 선택 정책 위반: {folder}')
    else:
        records = read(folder/'attempts.json')
        require(records and records[-1]['validation'] == 'PASS', f'D 최종 시도 미통과: {folder}')
        require(json.loads(records[-1]['content']) == plan, f'D 원본 응답/계획 불일치: {folder}')
    result, checks = app.validate_plan(plan, catalog, required, expected, task['default'])
    require(read(folder/'result.json') == result, f'재생성 결과 JSON 불일치: {folder}')
    require(read(folder/'checks.json') == checks and all(checks.values()), f'QA 기록 불일치: {folder}')
    for claim in result['claims']:
        for c in claim['citations']:
            require(app.find_quote(hits, c['chunk_id'], c['quote']) == c,
                    f'인용 원문 불일치: {folder}')
    text = app.render_briefing(result, metrics, hits, context, task['question'])
    if result['status'] == 'INSUFFICIENT_EVIDENCE':
        text += ('\n\n처리 사유: '+reason+
                 '\n현재 구현 범위 밖이라는 판정이 모든 관련 문헌에 답이 없음을 뜻하지는 않습니다.')
    exact_text(folder/'answer.txt', text)
    return result, text


def audit_project(run_dir, project_dir=BASE):
    """Raise on any discrepancy. No writes. Integration must call this again before use."""
    run = Path(run_dir).resolve()
    base = Path(project_dir).resolve()
    original = tree(run)
    require(sha(Path(runner.__file__)) == RUNNER_SHA256, '동결 비교 코드 해시 불일치')
    require(app.BRIEFING_VERSION == '2.1' and sha(Path(app.__file__)) == APP_SHA256,
            '동결 v2.1 소스 해시 불일치')
    raw, pdf = base/RAW_NAME, base/'knowledge'/'seoul_info.pdf'
    require(sha(raw) == app.INPUT_SHA256, '실제 CSV 해시 불일치')
    require(sha(pdf) == runner.KNOWLEDGE_HASH, '실제 PDF 해시 불일치')
    cfg, rubric, rows, tasks = ev.read_run(run)
    require(cfg['tasks'] == runner.TASKS and cfg['repeats'] == 1 and cfg['arms'] == runner.ARMS,
            '동결 실험 설계 불일치')
    require(cfg['runner_sha256'] == RUNNER_SHA256 and cfg['llm_briefing_sha256'] == APP_SHA256,
            '실험 소스 기록 불일치')
    require(cfg['index_info']['source_sha256'] == sha(pdf), '검색 문헌 해시 불일치')
    require(cfg['free_prompt'] == runner.FREE_PROMPT and cfg['restricted_prompt'] == app.SYSTEM_PROMPT,
            '실험 프롬프트 불일치')
    reports = {}
    for code, stamp in runner.REPORTS.items():
        path = base/'output'/'report'/code/stamp
        files = tree(path)
        require(files == cfg['report_hashes'][code], f'실제 BI 파일 해시 불일치: {code}')
        context = app.load_bi_context(path)
        require(context['summary']['industry_code'] == code, f'BI 업종 불일치: {code}')
        reports[code] = (path, files, context, app.build_metrics(context))
    retrieval = read(run/'retrieval_log.json')
    require(len(retrieval) == 12 and {(x['repeat'],x['task_id']) for x in retrieval} == {(1,t) for t in tasks},
            '검색 기록 누락·중복')
    rlog = {x['task_id']: x for x in retrieval}
    by_key = {ev.key(r): r for r in rows}
    counts = Counter()
    eligible = []
    for tid, task in tasks.items():
        f = run/'repeat_01'/tid
        path, files, context, metrics = reports[task['code']]
        common = read(f/'common_input.json')
        query = app.DEFAULT_RETRIEVAL_QUERY if task['default'] else task['question']
        require(common['task'] == task and common['bi_context'] == context and common['metrics'] == metrics
                and common['retrieval_query'] == query and common['report_dir'] == cfg['report_paths'][task['code']],
                f'실제 BI/공통 입력 불일치: {tid}')
        ref = runner.reference(task, metrics)
        require(read(f/'evaluation_reference.json') == ref == rubric['criteria_by_task'][tid],
                f'평가 기준 불일치: {tid}')
        hits = read(f/'retrieval.json')
        require(hits and all(h['source_sha256'] == runner.KNOWLEDGE_HASH and h['source'] == pdf.name for h in hits),
                f'검색 출처 불일치: {tid}')
        require(rlog[tid]['status'] == 'SUCCESS' and rlog[tid]['query'] == query and
                rlog[tid]['hits_sha256'] == runner.digest(hits), f'검색 실제 해시 불일치: {tid}')
        shared = app.build_claim_catalog(metrics, hits, task['question'], task['default'])
        cat, req, status, reason = shared
        require(read(f/'shared_catalog.json') == {'claims':cat,'required':sorted(req),'policy_status':status,'reason':reason},
                f'분석 후보 재생성 불일치: {tid}')
        for arm in runner.ARMS:
            row = by_key[(1,tid,arm)]
            folder = f/arm
            actual = read(folder/'execution.json')
            require(set(actual) == set(row) and all(str(actual[k]) == v for k,v in row.items()),
                    f'CSV/execution 불일치: {tid}/{arm}')
            require(row['metrics_sha256'] == runner.digest(metrics), f'실제 지표 해시 불일치: {tid}/{arm}')
            require(row['retrieval_sha256'] == (runner.digest(hits) if arm in 'CDE' else ''),
                    f'실제 검색 해시 불일치: {tid}/{arm}')
            require(row['catalog_sha256'] == (runner.digest(cat) if arm in 'DE' else ''),
                    f'실제 후보 해시 불일치: {tid}/{arm}')
            attempts = read(folder/'attempts.json')
            require(len(attempts) == int(row['generation_attempts']), f'시도 횟수 불일치: {tid}/{arm}')
            require(arm not in 'AE' or not attempts, f'A/E 생성 요청 금지: {tid}/{arm}')
            for tok in ('prompt_tokens','completion_tokens'):
                require(sum((a.get('usage') or {}).get(tok,0) or 0 for a in attempts) == int(row[tok+'_reported']),
                        f'토큰 기록 불일치: {tid}/{arm}')
            if arm in 'BC':
                request = {'model':cfg['model'],'temperature':0.0,'response_format':'json_object',
                           'system_prompt':runner.FREE_PROMPT,
                           'payload':runner.free_payload(task,context,metrics,hits if arm=='C' else [])}
                require(read(folder/'request.json') == request, f'B/C 실제 요청 불일치: {tid}/{arm}')
            execution = row['execution_status']
            require(execution in ('SUCCESS','FAIL','N/A') and (execution=='N/A')==(arm=='A' and not task['default']),
                    f'실행 상태 불일치: {tid}/{arm}')
            counts[execution] += 1
            if execution != 'SUCCESS':
                require(not (folder/'answer.txt').exists() and not (folder/'result.json').exists()
                        and not row['output_path'] and not row['answer_status'], f'실패/N/A 출력 존재: {tid}/{arm}')
                continue
            require(row['output_path'] == f'repeat_01/{tid}/{arm}/answer.txt' and
                    read(folder/'result.json')['status'] == row['answer_status'], f'출력 기록 불일치: {tid}/{arm}')
            if arm == 'A':
                require(sha(folder/'source_report.html') == files['report.html'], f'A 원본 HTML 불일치: {tid}')
                exact_text(folder/'answer.txt', runner.baseline_a(path, context))
                counts['A_replayed'] += 1
            elif arm in 'BC':
                result = runner.parse_free(read(folder/'attempt_1.json'))
                require(result == read(folder/'result.json'), f'자유 생성 원본 불일치: {tid}/{arm}')
                exact_text(folder/'answer.txt', result['answer']+'\n\n[문헌 인용]\n'+'\n'.join(
                    f'{c["chunk_id"]}: {c["quote"]}' for c in result['citations']))
                counts['BC_replayed'] += 1
            else:
                result, text = rebuild_restricted(folder, task, context, metrics, hits, shared, arm)
                counts[arm+'_replayed'] += 1
                if arm == 'E' and task['default']:
                    require(result['status']=='ANSWERABLE', f'기본 브리핑 답변 불가: {tid}')
                    eligible.append({'task_id':tid,'industry_code':task['code'],
                                     'report_dir':str(path),'report_sha256':files['report.html'],
                                     'answer_path':str(folder/'answer.txt'),'answer_sha256':sha(folder/'answer.txt'),
                                     'result_sha256':sha(folder/'result.json'), 'answer_status':result['status']})
    require(dict((k,counts[k]) for k in ('SUCCESS','FAIL','N/A')) == {'SUCCESS':48,'FAIL':3,'N/A':9},
            '동결 실행 건수 불일치')
    require(len(eligible)==3 and counts['D_replayed']==9 and counts['E_replayed']==12,
            '최종 브리핑 재현 건수 불일치')
    # Independent fixed anchor: even coordinated modification of all archived records fails.
    require(len(original)==ARCHIVE_FILES and runner.digest(original)==ARCHIVE_SHA256,
            '동결 실험 전체 파일 해시 불일치')
    require(tree(run)==original, '감사 중 실험 자료 변경')
    for code,(path, files, _, _) in reports.items():
        require(tree(path)==files, f'감사 중 BI 파일 변경: {code}')
    require(sha(raw)==app.INPUT_SHA256 and sha(pdf)==runner.KNOWLEDGE_HASH, '감사 중 원자료 변경')
    return {'status':'PASS','version':VERSION,'run_dir':str(run),'archive_files':len(original),
            'archive_sha256':runner.digest(original),'raw_sha256':sha(raw),'knowledge_sha256':sha(pdf),
            'report_count':len(reports),'report_file_count':sum(len(x[1]) for x in reports.values()),
            'rows':len(rows),'counts':dict(counts),'eligible_for_integration':eligible,
            'api_calls':0,'semantic_review':'NOT_INDEPENDENTLY_VALIDATED',
            'limitations':['Frozen archive only; no new retrieval or source CSV analysis.',
                           'PDF hash and archived retrieval integrity, not fresh page extraction.',
                           'Integrity does not certify free text truth or semantic completeness.',
                           'Only three default E outputs eligible; HTML integration not yet tested.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=BASE/'output'/'comparison'/RUN_ID)
    args=p.parse_args()
    out=BASE/'output'/'final_audit'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    try:
        result=audit_project(args.run_dir)
    except Exception as exc:
        result={'status':'FAIL','version':VERSION,'error':str(exc),'eligible_for_integration':[], 'api_calls':0}
    result['executed_at']=datetime.now().astimezone().isoformat()
    result['audit_source_sha256']=sha(Path(__file__))
    runner.dump(out/'final_audit.json',result)
    if result['status']=='PASS':
        print('BI reports:',result['report_count'],'| files:',result['report_file_count'])
        print('Archive files:',result['archive_files'],'| execution rows:',result['rows'])
        print('Replay:',result['counts'])
        print('Eligible E briefings:',len(result['eligible_for_integration']))
    else:
        print('ERROR:',result['error'])
    print('Final integrity audit:',result['status'])
    print('Saved:',out/'final_audit.json')
    if result['status']!='PASS':
        raise SystemExit(1)


if __name__=='__main__':
    main()
