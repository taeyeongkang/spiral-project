
"""Offline regression of the frozen Spiral release in a temporary copy."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
TESTS = Path('output/tests')
RAW = '서울시 상권분석서비스(점포-상권)_2025년.csv'
REPORTS = {'CS100001': '20261127_162626_399748',
           'CS100010': '20261127_162614_451243',
           'CS300009': '20261127_163432_004773'}
AI_RUNS = ['CS100001/20261127_175104_688930',
           'CS100010/20261127_175124_313239',
           'CS300009/20261127_175137_471202',
           'CS300009/20261127_175149_828303',
           'CS100001/20261127_175205_266703']
# script, expected count, fresh JSON (None = terminal summary), arguments
SUITES = [
    ('test_qualify.py', 3, None, []),
    ('test_analysis.py', 3, None, []),
    ('test_classification.py', 6, None, []),
    ('test_selection.py', 8, 'test_selection_results.json', []),
    ('test_narrative.py', 11, 'test_narrative_results.json', []),
    ('test_report.py', 12, 'test_report_results.json', []),
    ('test_dashboard_metrics.py', 14, 'test_dashboard_metrics_results.json', []),
    ('test_dashboard_view.py', 10, 'test_dashboard_view_results.json', []),
    ('holdout_check.py', 4, 'holdout_test_results.json',
     ['output/report/CS300009/' + REPORTS['CS300009']]),
    ('test_llm_briefing.py', 42, 'llm_briefing_test_results.json', []),
    ('test_compare_briefing.py', 45, 'compare_briefing_test_results.json', []),
    ('test_final_audit.py', 13, 'final_audit_test_results.json', []),
    ('test_final_integration.py', 21, 'final_integration_test_results.json', []),
]
MODULES = ['load_data', 'quality_check', 'analysis', 'classification', 'selection',
           'narrative', 'report', 'report_qa', 'dashboard_metrics', 'dashboard_view',
           'rag_retriever', 'llm_briefing', 'compare_briefing', 'evaluate_briefing',
           'final_audit', 'integrate_briefing']
INPUTS = ([Path(m + '.py') for m in MODULES] + [Path(s[0]) for s in SUITES]
          + [Path(RAW), Path('knowledge/seoul_info.pdf'),
             Path('spiral_review_items_draft.csv'), Path('spiral_numeric_inventory_draft.csv'),
             TESTS / 'holdout_selection.json', Path('test_all.py')]
          + [Path('output/report') / c / t for c, t in REPORTS.items()]
          + [Path('output/dashboard_metrics') / c for c in ('CS100001', 'CS100010')]
          + [Path('output/ai_briefing') / p for p in AI_RUNS]
          + [Path('output/comparison/20261127_180803_248946'),
             Path('output/integrated/20261127_184909_609266')])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def snapshot(root, inputs):
    result = {}
    for rel in inputs:
        p = root / rel
        require(p.exists(), f'필수 입력 누락: {rel}')
        require(not p.is_symlink(), f'심볼릭 링크 금지: {rel}')
        for f in ([p] if p.is_file() else sorted(p.rglob('*'))):
            require(not f.is_symlink(), f'심볼릭 링크 금지: {f}')
            if f.is_file():
                result[f.relative_to(root).as_posix()] = sha(f)
    return result


def copy_inputs(root, inputs):
    for rel in inputs:
        source, target = BASE / rel, root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


def counts(script, expected, path, stdout):
    if path is None:
        matches = re.findall(r'^\s*통과:\s*(\d+)\s*/\s*(\d+)\s*$', stdout, re.M)
        require(len(matches) == 1 and '전체 시험 PASS' in stdout, '최종 집계 불일치')
        passed, total = map(int, matches[0])
    else:
        data = read(path)
        require(data['status'] == 'PASS', '개별 JSON 상태 FAIL')
        if script == 'holdout_check.py':
            checks = data['checks']
            require(data['selection']['industry_code'] == 'CS300009', '제3 업종 불일치')
            require(set(checks) == {'independent_quarter_metrics', 'independent_classification',
                                    'selected_case_values', 'report_dashboard_qa'}, '검사 항목 불일치')
            total, passed = len(checks), sum(v is True for v in checks.values())
        else:
            rows = data['results']
            total = data.get('total', data.get('total_tests'))
            passed = sum(r['status'] == 'PASS' for r in rows)
            names = [(r.get('group'), r.get('name', r.get('test'))) for r in rows]
            require(all(isinstance(n, str) and n for _, n in names), '시험 이름 누락')
            require(len(set(names)) == len(rows), '중복 시험 이름')
            require(total == len(rows) and data['passed'] == passed, '개별 집계 불일치')
            require(data.get('failed', total - passed) == total - passed, '실패 집계 불일치')
        require(data.get('api_calls', 0) == 0, '예상하지 않은 API 호출 기록')
    require(total == expected and passed == expected, f'기대 {expected}개, 실제 {passed}/{total}')
    return passed


def run_suite(root, dest, suite, env):
    script, expected, filename, args = suite
    path = root / TESTS / filename if filename else None
    entry = {'script': script, 'expected': expected, 'passed': 0, 'status': 'FAIL'}
    print(f'\n[RUN] {script} ({expected} tests)', flush=True)
    log = dest / (Path(script).stem + '.log')
    try:
        require(path is None or not path.exists(), '이전 시험 결과가 복사됨')
        proc = subprocess.run([sys.executable, '-X', 'utf8', script, *args],
                              cwd=root, env=env, capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=600)
        entry['returncode'] = proc.returncode
        log.write_text(proc.stdout + '\n--- STDERR ---\n' + proc.stderr, encoding='utf-8')
        if path is not None and path.is_file():
            shutil.copy2(path, dest / filename)
        require(proc.returncode == 0, f'종료 코드 {proc.returncode}; 로그 확인')
        entry['passed'] = counts(script, expected, path, proc.stdout)
        entry['status'] = 'PASS'
    except subprocess.TimeoutExpired as exc:
        log.write_bytes((exc.stdout or b'') + b'\n--- STDERR ---\n' + (exc.stderr or b''))
        entry['error'] = '시험 제한시간 초과 (600초)'
    except Exception as exc:
        entry['error'] = str(exc)
    print(f'[{entry["status"]}] {script}: {entry["passed"]}/{expected}'
          + (' | ' + entry['error'] if 'error' in entry else ''), flush=True)
    return entry


def main():
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest = BASE / 'output' / 'final_regression' / stamp
    dest.mkdir(parents=True, exist_ok=False)
    inputs = INPUTS + ([Path('rag_index.py')] if (BASE / 'rag_index.py').is_file() else [])
    expected = sum(s[1] for s in SUITES)
    result = {'executed_at': datetime.now().astimezone().isoformat(),
              'expected_suites': len(SUITES), 'expected_tests': expected,
              'suites': [], 'original_preserved': False, 'workspace_preserved': False,
              'historical_only': {'rag_index': 11, 'retriever': 12, 'live_llm': 5},
              'limitations': ['Frozen 2025 release only; no new API or index tests scheduled.',
                              'Not a network sandbox or independent semantic/visual audit.',
                              'Failed suites receive no certified passes in the combined count.']}
    before = None
    try:
        before = snapshot(BASE, inputs)
        write(dest / 'input_manifest.json', before)
        env = os.environ.copy()
        for key in ('OPENAI_API_KEY', 'AZURE_OPENAI_API_KEY', 'PYTHONOPTIMIZE', 'PYTHONPATH'):
            env.pop(key, None)
        env['PYTHONIOENCODING'] = 'utf-8'
        with tempfile.TemporaryDirectory(prefix='spiral_regression_') as temp:
            root = Path(temp)
            copy_inputs(root, inputs)
            require(snapshot(root, inputs) == before, '격리 복사본 해시 불일치')
            for suite in SUITES:
                result['suites'].append(run_suite(root, dest, suite, env))
                write(dest / 'final_regression.json', result)
            result['workspace_preserved'] = snapshot(root, inputs) == before
    except Exception as exc:
        result['error'] = str(exc)
        print('[ERROR]', exc, flush=True)
    finally:
        if before is not None:
            try:
                result['original_preserved'] = snapshot(BASE, inputs) == before
            except Exception as exc:
                result['preservation_error'] = str(exc)
        passed = sum(s['passed'] for s in result['suites'])
        suites_passed = sum(s['status'] == 'PASS' for s in result['suites'])
        ok = (suites_passed == len(SUITES) and passed == expected
              and result['original_preserved'] and result['workspace_preserved']
              and 'error' not in result)
        result.update(passed_tests=passed, passed_suites=suites_passed,
                      status='PASS' if ok else 'FAIL')
        write(dest / 'final_regression.json', result)
        print(f'\nSuites: {suites_passed}/{len(SUITES)}')
        print(f'Offline tests: {passed}/{expected} | {result["status"]}')
        print('Original inputs preserved:', result['original_preserved'])
        print('Historical-only tests (not rerun): 28')
        print('Saved:', dest / 'final_regression.json')
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
