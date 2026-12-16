"""Offline final-audit regression and fault injection; only temporary copies modified."""
import csv
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import final_audit as audit

BASE = Path(__file__).resolve().parent
RUN = BASE/'output'/'comparison'/audit.RUN_ID


def main():
    results = []
    before = audit.tree(RUN)
    report_paths = [BASE/'output'/'report'/code/stamp for code,stamp in audit.runner.REPORTS.items()]
    report_before = {str(p):audit.tree(p) for p in report_paths}
    raw = BASE/audit.RAW_NAME
    pdf = BASE/'knowledge'/'seoul_info.pdf'
    raw_before, pdf_before = audit.sha(raw),audit.sha(pdf)

    def test(name, fn):
        try:
            fn()
            results.append({'name':name,'status':'PASS'})
            print('[PASS]',name)
        except Exception as e:
            results.append({'name':name,'status':'FAIL','error':str(e)})
            print('[FAIL]',name,str(e))

    with tempfile.TemporaryDirectory(prefix='spiral_final_audit_') as temp:
        base=Path(temp)
        run=base/'comparison'
        shutil.copytree(RUN,run)
        for p in report_paths:
            shutil.copytree(p,base/p.relative_to(BASE))
        (base/'knowledge').mkdir()
        shutil.copyfile(pdf,base/pdf.relative_to(BASE))
        shutil.copyfile(raw,base/raw.name)

        def replay():
            r=audit.audit_project(run,base)
            audit.require(r['status']=='PASS' and len(r['eligible_for_integration'])==3 and
                          r['counts']['D_replayed']==9 and r['counts']['E_replayed']==12,'replay mismatch')
        test('normal / archived outputs replay', replay)

        def mutate(paths, change, expected):
            originals={p:p.read_bytes() for p in paths}
            try:
                change()
                try:
                    audit.audit_project(run,base)
                except (ValueError,FileNotFoundError) as exc:
                    audit.require(expected in str(exc),f'Unexpected rejection: {exc}')
                else:
                    raise AssertionError('Expected rejection: '+expected)
            finally:
                for p,data in originals.items():
                    p.write_bytes(data)

        def append(p,text):
            with p.open('ab') as f: f.write(text.encode('utf-8'))
        def edit(p,fn):
            obj=json.loads(p.read_text(encoding='utf-8')); fn(obj)
            p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
        d=run/'repeat_01'/'I01'/'D'/'answer.txt'
        e=run/'repeat_01'/'I01'/'E'/'answer.txt'
        test('fault / extra unverified D sentence',lambda:mutate([d],lambda:append(d,'\n허위 주장: 매출은 반드시 증가한다.'),'전체 출력 불일치'))
        test('fault / extra unverified E sentence',lambda:mutate([e],lambda:append(e,'\n허위 주장: 매출은 반드시 증가한다.'),'전체 출력 불일치'))
        test('fault / E numerical alteration',lambda:mutate([e],lambda:e.write_text(e.read_text(encoding='utf-8').replace('50,639개','99,999개'),encoding='utf-8'),'전체 출력 불일치'))
        csvpath=run/'comparison_runs.csv'
        execpaths=[run/'repeat_01'/'I01'/a/'execution.json' for a in 'ABCDE']
        def forge():
            with csvpath.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
            for r in rows:
                if r['task_id']=='I01': r['metrics_sha256']='a'*64
            with csvpath.open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            for p in execpaths: edit(p,lambda x:x.update(metrics_sha256='a'*64))
        test('fault / coordinated CSV and execution hash forgery',lambda:mutate([csvpath,*execpaths],forge,'실제 지표 해시 불일치'))
        retrieval=run/'repeat_01'/'I01'/'retrieval.json'
        test('fault / retrieval artifact missing',lambda:mutate([retrieval],retrieval.unlink,'retrieval.json'))
        cat=run/'repeat_01'/'I01'/'shared_catalog.json'
        test('fault / catalog changed',lambda:mutate([cat],lambda:edit(cat,lambda x:x['claims']['STORE_CHANGE'].update(text='허위 주장')),'분석 후보 재생성 불일치'))
        report=base/report_paths[0].relative_to(BASE)/'report.html'
        test('fault / original BI HTML changed',lambda:mutate([report],lambda:append(report,'\n<!-- modified -->'),'실제 BI 파일 해시 불일치'))
        p=base/pdf.relative_to(BASE)
        test('fault / PDF hash changed',lambda:mutate([p],lambda:append(p,'modified'),'실제 PDF 해시 불일치'))
        p=base/raw.name
        test('fault / raw CSV hash changed',lambda:mutate([p],lambda:append(p,'modified'),'실제 CSV 해시 불일치'))
        p=run/'comparison_summary.json'
        test('fault / fixed archive anchor mismatch',lambda:mutate([p],lambda:edit(p,lambda x:x.update(semantic_evaluation='changed')),'동결 실험 전체 파일 해시 불일치'))
        test('normal / restored archive replay', replay)

    def preserved():
        audit.require(audit.tree(RUN)==before and all(audit.tree(p)==report_before[str(p)] for p in report_paths)
                      and audit.sha(raw)==raw_before and audit.sha(pdf)==pdf_before,'Original inputs changed')
    test('preservation / original inputs unchanged',preserved)
    passed=sum(r['status']=='PASS' for r in results)
    payload={'executed_at':datetime.now().astimezone().isoformat(),'total':len(results),'passed':passed,
             'failed':len(results)-passed,'status':'PASS' if passed==len(results) else 'FAIL','api_calls':0,
             'audit_source_sha256':audit.sha(Path(audit.__file__)),'results':results,
             'limitations':['Fault injection on temporary copies, not live API or retrieval.','Integrity checks do not certify semantic correctness.']}
    out=BASE/'output'/'tests'/'final_audit_test_results.json'
    audit.runner.dump(out,payload)
    print(f'{passed}/{len(results)} PASS | {payload["status"]}')
    print('Saved:',out)
    if payload['status']!='PASS': raise SystemExit(1)

if __name__=='__main__': main()
