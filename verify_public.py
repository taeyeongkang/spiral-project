"""Run only the nine public data/BI/holdout suites in an isolated copy."""
import json, os, shutil, tempfile
from datetime import datetime
from pathlib import Path
import test_all as t
BASE=Path(__file__).resolve().parent
inputs=[Path(t.RAW),t.TESTS/'holdout_selection.json',Path('test_all.py')]
inputs += [p.relative_to(BASE) for p in BASE.glob('*.py') if p.name not in ('verify_public.py','restore_full_inputs.py')]
inputs += [Path('output/report')/c/s for c,s in t.REPORTS.items()]
inputs += [Path('output/dashboard_metrics')/c for c in ('CS100001','CS100010')]
before=t.snapshot(BASE,inputs)
dest=BASE/'output'/'public_regression'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');dest.mkdir(parents=True)
env=os.environ.copy()
for key in ('OPENAI_API_KEY','AZURE_OPENAI_API_KEY','PYTHONOPTIMIZE','PYTHONPATH'):env.pop(key,None)
env['PYTHONIOENCODING']='utf-8'
with tempfile.TemporaryDirectory(prefix='spiral_public_') as tmp:
    root=Path(tmp);t.copy_inputs(root,inputs)
    rows=[t.run_suite(root,dest,s,env) for s in t.SUITES[:9]]
    unchanged=t.snapshot(root,inputs)==before
r={'suites':rows,'passed_tests':sum(x['passed'] for x in rows),'expected_tests':sum(x[1] for x in t.SUITES[:9]),'workspace_preserved':unchanged,'original_preserved':t.snapshot(BASE,inputs)==before,'scope':'Public data/BI and holdout; no fresh AI calls or replay of private fixtures'}
r['status']='PASS' if r['passed_tests']==r['expected_tests'] and r['workspace_preserved'] and r['original_preserved'] else 'FAIL'
(dest/'public_regression.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print(r['status'],r['passed_tests'],r['expected_tests']);raise SystemExit(r['status']!='PASS')
