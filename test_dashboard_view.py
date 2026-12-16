"""Regression and fault injection tests for dashboard HTML and evidence files."""
import json
import re
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from dashboard_view import (audit_dashboard_outputs, _svg_line, _svg_bars, _audit_svg_geometry)

ROOT = Path('output') / 'report'
CODES = ['CS100010', 'CS100001']
RESULTS = []


def latest_dashboard_report(code):
    base = ROOT / code
    for folder in sorted(base.iterdir(), reverse=True):
        if not folder.is_dir() or not (folder/'qa_log.json').exists():
            continue
        log = json.loads((folder/'qa_log.json').read_text(encoding='utf-8'))
        if log.get('status') == 'PASS' and log.get('checks',{}).get('saved_dashboard_audit') is True:
            return folder
    raise FileNotFoundError(f'대시보드 QA 통과 보고서 없음: {code}')


def run_case(name, fn):
    try:
        fn()
        RESULTS.append({'test':name,'status':'PASS'})
        print(name+': PASS')
    except Exception as e:
        RESULTS.append({'test':name,'status':'FAIL','detail':str(e)})
        print(name+': FAIL ('+str(e)+')')


def expect_rejection(fn, message):
    try:
        fn()
    except ValueError as e:
        if message in str(e):
            return
        raise AssertionError(f'예상한 오류가 아님: {e}')
    raise AssertionError('변조를 탐지하지 못함')


def clean(code):
    folder = latest_dashboard_report(code)
    log = json.loads((folder/'qa_log.json').read_text(encoding='utf-8'))
    audit = audit_dashboard_outputs(folder, expected_industry=code,
                                    expected_sha256=log['input_sha256'])
    assert audit['status'] == 'PASS'


def injection(mutator, expected_message):
    original = latest_dashboard_report('CS100001')
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / 'test'
        shutil.copytree(original, folder)
        mutator(folder)
        expect_rejection(lambda: audit_dashboard_outputs(folder), expected_message)


def mutate_svg(folder):
    p = folder/'report.html'
    html = p.read_text(encoding='utf-8')
    target = re.search(r'(data-chart="quarter-stores" data-values=")([0-9,\-]+)(")', html)
    assert target
    vals = target.group(2).split(',')
    vals[0] = str(int(vals[0]) + 1)
    html = html[:target.start(2)] + ','.join(vals) + html[target.end(2):]
    p.write_text(html, encoding='utf-8')


def mutate_quarter_csv(folder):
    path = folder/'quarter_trends.csv'
    df = pd.read_csv(path)
    df.loc[0,'stores'] += 1
    df.to_csv(path, index=False, encoding='utf-8-sig')


def mutate_case_json(folder):
    p = folder/'dashboard_chart_data.json'
    obj = json.loads(p.read_text(encoding='utf-8'))
    obj['cases'][0]['values'][0] += 1
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')


def mutate_chart(folder, chart_id, transform):
    path = folder/'report.html'
    html = path.read_text(encoding='utf-8')
    pattern = r'<svg\b[^>]*data-chart="' + re.escape(chart_id) + r'"[^>]*>.*?</svg>'
    match = re.search(pattern, html, flags=re.S)
    assert match, f'차트 없음: {chart_id}'
    altered = transform(match.group())
    assert altered != match.group(), '오류 주입 대상 없음'
    path.write_text(html[:match.start()] + altered + html[match.end():], encoding='utf-8')


def mutate_axis_tick(folder):
    mutate_chart(folder, 'quarter-stores', lambda svg: re.sub(
        r'(class="db-axis-tick"[^>]*>)[0-9,]+', r'\g<1>999,999', svg, count=1))


def mutate_line_point(folder):
    mutate_chart(folder, 'quarter-stores', lambda svg: re.sub(
        r'(<polyline points="[0-9.]+,)([0-9.]+)',
        lambda m: m.group(1) + str(float(m.group(2))+10), svg, count=1))


def mutate_activity_scale(folder):
    mutate_chart(folder, 'quarter-openings', lambda svg: re.sub(
        r'(data-scale-max=")([0-9]+)',
        lambda m: m.group(1) + str(int(m.group(2))+1), svg, count=1))


def mutate_bar_length(folder):
    mutate_chart(folder, 'quarter-closings', lambda svg: re.sub(
        r'(class="db-bar-value"[^>]*width=")([0-9.]+)',
        lambda m: m.group(1) + str(float(m.group(2))+10), svg, count=1))


def test_edge_cases():
    # 동일값, 0, Q1=0, 급변 등 경계값에서도 축과 좌표가 유효해야 한다.
    for vals in ([0,0,0,0], [20,20,20,20], [0,1,0,3], [1,1000,3,0]):
        svg = _svg_line(vals, 'quarter-stores')
        bars = _svg_bars(['Q2','Q3','Q4'], [0,0,0], 'quarter-openings',
                         scale_max=1, unit='건')
        bars += _svg_bars(['Q2','Q3','Q4'], [0,0,0], 'quarter-closings',
                          scale_max=1, unit='건')
        _audit_svg_geometry(svg+bars, {
            'quarter-stores':vals,
            'quarter-openings':[0,0,0],
            'quarter-closings':[0,0,0]
        })


run_case('① 커피 대시보드 정상', lambda: clean('CS100010'))
run_case('② 한식 대시보드 정상', lambda: clean('CS100001'))
run_case('③ SVG 점포 수 변조 탐지', lambda: injection(mutate_svg, 'SVG 입력값 불일치'))
run_case('④ 분기 CSV 변조 탐지', lambda: injection(mutate_quarter_csv, 'JSON과 근거 CSV 불일치'))
run_case('⑤ 선정 사례 JSON 변조 탐지', lambda: injection(mutate_case_json, '선정 사례 데이터 불일치'))

run_case('⑥ 세로축 눈금 변조 탐지', lambda: injection(mutate_axis_tick, 'SVG 표현 불일치'))
run_case('⑦ 선그래프 좌표 변조 탐지', lambda: injection(mutate_line_point, 'SVG 표현 불일치'))
run_case('⑧ 개폐업 공통 척도 변조 탐지', lambda: injection(mutate_activity_scale, 'SVG 표현 불일치'))
run_case('⑨ 막대 길이 변조 탐지', lambda: injection(mutate_bar_length, 'SVG 표현 불일치'))
run_case('⑩ 동일값·0·급변 경계값', test_edge_cases)

passed = sum(r['status'] == 'PASS' for r in RESULTS)
status = 'PASS' if passed == len(RESULTS) else 'FAIL'
result = {'total_tests':len(RESULTS), 'passed':passed, 'status':status, 'results':RESULTS}
out = Path('output')/'tests'/'test_dashboard_view_results.json'
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(f'대시보드 HTML 시험: {passed}/{len(RESULTS)} — {status}')
if status != 'PASS':
    raise SystemExit('대시보드 HTML 시험 실패')
