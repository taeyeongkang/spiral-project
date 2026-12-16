"""Offline, auditable SVG dashboard add-on for Spiral's report.py."""
import json
import re
import math
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

import pandas as pd

from dashboard_metrics import build_dashboard_metrics


def _line_axis(values):
    """Integer axis ticks with padding; never below zero for store counts."""
    lo, hi = min(values), max(values)
    if lo < 0:
        raise ValueError("음수 점포 수")
    pad = max(1, (hi-lo)*0.15)
    lower, upper = max(0, lo-pad), hi+pad
    target = max(1, (upper-lower)/4)
    magnitude = 10**math.floor(math.log10(target))
    step = int(next(v*magnitude for v in (1, 2, 5, 10)
                    if v*magnitude >= target))
    start = max(0, math.floor(lower/step)*step)
    end = math.ceil(upper/step)*step
    return list(range(start, end+1, step))


def _svg_line(values, chart_id, width=650, height=250):
    values = [int(v) for v in values]
    if len(values) != 4:
        raise ValueError("분기별 점포 수는 4개여야 합니다")
    left, top, right, bottom = 72, 36, 42, 60
    w, h = width-left-right, height-top-bottom
    ticks = _line_axis(values)
    lo, hi = ticks[0], ticks[-1]
    x = [left + j*w/3 for j in range(4)]
    y = [top + h - (v-lo)/(hi-lo)*h for v in values]
    coords = ' '.join(f'{a:.1f},{b:.1f}' for a, b in zip(x,y))
    grid = ''
    for tick in ticks:
        yy = top + h - (tick-lo)/(hi-lo)*h
        grid += (
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
            f'<text class="db-axis-tick" x="{left-8}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{tick:,}</text>'
        )
    marks = ''.join(
        f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="#2563eb"/>'
        f'<text class="db-point-value" x="{xx:.1f}" y="{yy-11:.1f}" text-anchor="middle" font-size="12" fill="#17365d">{v:,}</text>'
        f'<text x="{xx:.1f}" y="{height-37}" text-anchor="middle" font-size="12" fill="#475569">Q{j+1}</text>'
        for j,(xx,yy,v) in enumerate(zip(x,y,values))
    )
    change = (f'{(values[-1]-values[0])/values[0]*100:+.2f}%'
              if values[0] else '미산출(Q1=0)')
    caption = (f'세로축 {lo:,}~{hi:,}개 · Q1 대비 {change}'
               + (' · 0부터 시작하지 않음' if lo else ''))
    return (f'<svg class="db-svg" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="분기별 점포 수 추이" data-chart="{escape(chart_id, quote=True)}" '
            f'data-values="{",".join(map(str,values))}" data-axis-min="{lo}" data-axis-max="{hi}">'
            f'<text x="8" y="16" font-size="12" fill="#475569">점포 수(개)</text>'
            f'{grid}<polyline points="{coords}" fill="none" stroke="#2563eb" stroke-width="3"/>'
            f'{marks}<text class="db-axis-caption" x="{width/2}" y="{height-12}" text-anchor="middle" font-size="12" fill="#475569">{escape(caption)}</text></svg>')


def _svg_bars(labels, values, chart_id, suffixes=None, width=650, scale_max=None, unit="곳"):
    vals = [int(v) for v in values]
    maxv = max(vals + [1]) if scale_max is None else int(scale_max)
    if maxv < max(vals + [1]) or any(n < 0 for n in vals):
        raise ValueError("막대그래프 척도 오류")
    height = 58 + 34*len(vals)
    label_space = 230 if len(vals) > 4 else 92
    bar_left = label_space + 9
    bar_max = width - bar_left - 104
    suffixes = suffixes or [f"{v:,}{unit}" for v in vals]
    rows = []
    for i,(label,v,suffix) in enumerate(zip(labels,vals,suffixes)):
        y = 24 + i*34
        barwidth = (v/maxv)*bar_max
        rows.append(
            f'<text x="{label_space}" y="{y+11}" text-anchor="end" font-size="12" fill="#334155">{escape(str(label))}</text>'
            f'<rect x="{bar_left}" y="{y-1}" width="{bar_max}" height="17" rx="4" fill="#eff3f8"/>'
            f'<rect class="db-bar-value" x="{bar_left}" y="{y-1}" width="{barwidth:.1f}" height="17" rx="4" fill="#4f83cc"/>'
            f'<text x="{bar_left+bar_max+8}" y="{y+12}" font-size="12" fill="#334155">{escape(str(suffix))}</text>'
        )
    return (f'<svg class="db-svg" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{escape(chart_id, quote=True)}" '
            f'data-chart="{escape(chart_id, quote=True)}" data-values="{",".join(map(str,vals))}" data-scale-max="{maxv}">'
            f'{"".join(rows)}'
            f'<text class="db-bar-min" x="{bar_left}" y="{height-9}" font-size="12" fill="#475569">0</text>'
            f'<text class="db-bar-max" x="{bar_left+bar_max}" y="{height-9}" text-anchor="end" font-size="12" fill="#475569">{maxv:,}{unit}</text></svg>')


def _card(label, value, detail=''):
    return (f'<div class="db-card"><div class="db-card-label">{escape(label)}</div>'
            f'<div class="db-card-number">{escape(str(value))}</div>'
            f'<div class="db-card-detail">{escape(detail)}</div></div>')


def build_dashboard_section(df_checked, classified_table, classification_report,
                            stats_summary, case_narratives, industry_code,
                            input_sha256, output_dir):
    """Save evidence files and return a self-contained dashboard HTML fragment."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    summary, quarters, changes, types, metadata, qa = build_dashboard_metrics(
        df_checked, classified_table, classification_report, stats_summary, industry_code
    )
    if qa['status'] != 'PASS' or not all(qa['checks'].values()):
        raise ValueError('대시보드 지표 QA 실패')

    case_rows = case_narratives.sort_values('selection_order')
    meta_by_code = metadata.copy()
    meta_by_code['trdar_cd'] = meta_by_code['trdar_cd'].astype(str)
    meta_by_code = meta_by_code.set_index('trdar_cd')
    cases = []
    for _, row in case_rows.iterrows():
        code = str(row['trdar_cd'])
        if code not in meta_by_code.index:
            raise ValueError(f'선정 상권 메타데이터 누락: {code}')
        values = [int(row[f'stores_Q{i}']) for i in range(1,5)]
        cases.append({
            'code':code, 'name':str(meta_by_code.loc[code,'trdar_cd_nm']),
            'category':str(meta_by_code.loc[code,'trdar_se_cd_nm']),
            'selection_type':str(row['selection_type']), 'values':values,
            'opening':int(row['openings_Q2_Q4']),
            'closing':int(row['closings_Q2_Q4'])
        })

    # CSVs are the evidence supporting the visuals.
    for name, frame in [
        ('quarter_trends.csv', quarters),
        ('change_distribution.csv', changes),
        ('type_distribution.csv', types),
        ('area_metadata.csv', metadata)
    ]:
        frame.to_csv(folder/name, index=False, encoding='utf-8-sig')
    (folder/'dashboard_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'dashboard_metrics_qa.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')

    chart_data = {
        'industry_code':industry_code, 'sha256':input_sha256,
        'summary':summary,
        'quarters':quarters.to_dict('records'),
        'changes':changes.to_dict('records'),
        'types':types.to_dict('records'),
        'cases':cases
    }
    (folder/'dashboard_chart_data.json').write_text(json.dumps(chart_data,ensure_ascii=False,indent=2),encoding='utf-8')

    qvals = quarters['stores'].astype(int).tolist()
    openings = quarters['openings'].astype(int).tolist()[1:]
    closings = quarters['closings'].astype(int).tolist()[1:]
    activity_scale = max(openings + closings + [1])
    cv = changes['count'].astype(int).tolist()
    tv = types['count'].astype(int).tolist()
    cp = changes['pct'].tolist()

    inc = int(changes.loc[changes['change_type'] == '증가', 'count'].iloc[0])
    dec = int(changes.loc[changes['change_type'] == '감소', 'count'].iloc[0])
    net = summary['stores_delta_Q4_Q1']
    lead = '감소' if dec > inc else '증가' if inc > dec else '증가·감소 동일'
    difference = abs(dec - inc)
    main_type = types.loc[types['count'].idxmax()]
    interpretation = (
        f'<div class="db-panel"><h3>분석적 관찰</h3>'
        f'<p>완비 상권의 점포 수 합계는 Q1 {summary["stores_Q1"]:,}개에서 Q4 {summary["stores_Q4"]:,}개로 '
        f'{net:+,}개 변했습니다. 이는 동일한 완비 상권 집합의 순변화입니다.</p>'
        f'<p>점포 수 증가 상권은 {inc:,}곳, 감소 상권은 {dec:,}곳입니다. '
        f'{lead} 상권이 {difference:,}곳 더 많지만, 상권 수의 차이를 점포 수 순증감과 동일시할 수는 없습니다.</p>'
        f'<p>12유형 중 가장 많은 유형은 {escape(str(main_type["combined_type"]))} '
        f'({int(main_type["count"]):,}곳)입니다. 원인·수익성·미래 변화를 이 결과만으로 추론하지 않습니다.</p>'
        '</div>'
    )

    cards = ''.join([
        _card('전체 상권',f"{summary['total_areas']:,}",'2025년 해당 업종'),
        _card('4분기 완비',f"{summary['complete_areas']:,}",'비교 대상'),
        _card('분류 보류',f"{summary['pending_areas']:,}",'분기 누락'),
        _card('Q1 점포 수',f"{summary['stores_Q1']:,}",'완비 상권 합계'),
        _card('Q4 점포 수',f"{summary['stores_Q4']:,}",'완비 상권 합계'),
        _card('Q1→Q4 변화',f"{summary['stores_delta_Q4_Q1']:+,}",
              f"{summary['stores_change_pct']:+.2f}%" if summary['stores_change_pct'] is not None else '분모 0으로 비율 미산출')
    ])
    cases_html = ''.join(
        '<div class="db-panel">'
        f'<h4>{escape(c["selection_type"])} · {escape(c["name"])} ({escape(c["code"])})</h4>'
        f'<p class="db-small">{escape(c["category"])} · Q2~Q4 개업 {c["opening"]:,}건 · 폐업 {c["closing"]:,}건</p>'
        f'{_svg_line(c["values"],"case-"+c["code"])}'
        '</div>' for c in cases
    )

    css = '''<style>
    .db-root {font-family:"Malgun Gothic",Arial,sans-serif; margin-top:20px;}
    .db-root h2 {margin-top:32px;} .db-root h3 {margin-top:10px;color:#263e5c;}
    .db-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;}
    .db-panels {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;}
    .db-card,.db-panel {border:1px solid #dce4ec;border-radius:12px;padding:14px;background:#fff;min-width:0;}
    .db-card {background:#f6f9fc;} .db-card-label {font-size:13px;color:#62748b;}
    .db-card-number {font-size:26px;font-weight:700;color:#203b52;}
    .db-card-detail,.db-small {font-size:12px;color:#62748b;}
    .db-svg {display:block;width:100%;height:auto;}
    .db-note {border-left:3px solid #64748b;padding:10px 14px;background:#f5f7fa;color:#435064;font-size:14px;}
    @media(max-width:680px){.db-grid,.db-panels{grid-template-columns:1fr 1fr;}}
    @media(max-width:480px){.db-grid,.db-panels{grid-template-columns:1fr;}}
    @media print {.db-panel,.db-card{break-inside:avoid;} .db-panels{grid-template-columns:repeat(2,minmax(0,1fr));}}
    </style>'''
    # Each SVG carries integer chart data for automated cross-checks.
    html = f'''<section id="dashboard-v1" class="db-root">
    {css}
    <h2>대시보드 · 2025년 현황</h2>
    <div class="db-grid">{cards}</div>
    <div class="db-note">비교 기준: 같은 4분기 완비 상권 집합. Q1→Q4는 점포 수의 순변화이며 개업−폐업 건수와 동일한 지표가 아닙니다.</div>
    <div class="db-panels">
      <div class="db-panel"><h3>분기별 점포 수 합계</h3>{_svg_line(qvals,'quarter-stores')}</div>
      <div class="db-panel"><h3>Q2~Q4 개업 건수</h3><p class="db-small">폐업 그래프와 동일 척도 (0~{activity_scale:,}건)</p>{_svg_bars(['Q2','Q3','Q4'],openings,'quarter-openings',scale_max=activity_scale,unit='건')}</div>
      <div class="db-panel"><h3>Q2~Q4 폐업 건수</h3><p class="db-small">개업 그래프와 동일 척도 (0~{activity_scale:,}건)</p>{_svg_bars(['Q2','Q3','Q4'],closings,'quarter-closings',scale_max=activity_scale,unit='건')}</div>
      <div class="db-panel"><h3>상권 변화 분포</h3>{_svg_bars(changes['change_type'].tolist(),cv,'changes',[f'{v:,}곳 ({p:.2f}%)' for v,p in zip(cv,cp)])}</div>
    </div>
    <div class="db-panel"><h3>12유형별 상권 분포</h3>{_svg_bars(types['combined_type'].tolist(),tv,'types',[f'{v:,}곳' for v in tv])}</div>
    {interpretation}
    <h2>대표 상권 {len(cases)}곳의 분기별 변화</h2><p class="db-small">사례별 세로축 범위가 다를 수 있습니다. 변화 규모는 눈금과 증감률을 함께 비교하세요.</p><div class="db-panels">{cases_html}</div>
    <p class="db-small">자료: 서울시 상권분석서비스(점포-상권) 2025년. 핵심 지표: similr_induty_stor_co / opbiz_stor_co / clsbiz_stor_co. 원본 SHA-256: {escape(input_sha256)}. 분석의 원인·수익성·미래 예측은 이 자료만으로 확정할 수 없습니다.</p>
    </section>'''
    return html


def _audit_svg_geometry(html, expected):
    """Check displayed ticks, point coordinates and bar lengths, not only data-values."""
    try:
        charts = {}
        for raw_svg in re.findall(r'<svg\b[^>]*>.*?</svg>', html, flags=re.S):
            node = ET.fromstring(raw_svg)
            key = node.get('data-chart')
            if key in expected:
                charts[key] = node
        if set(charts) != set(expected):
            raise ValueError('차트 누락')

        def elements(node, tag, cls):
            return [e for e in node.iter(tag) if e.get('class') == cls]

        def near(a, b):
            return math.isclose(float(a), float(b), rel_tol=0, abs_tol=0.051)

        shared_max = max(expected['quarter-openings'] + expected['quarter-closings'] + [1])
        for key, values in expected.items():
            node = charts[key]
            _, _, width, height = map(float, node.attrib['viewBox'].split())
            if key == 'quarter-stores' or key.startswith('case-'):
                lo, hi = int(node.attrib['data-axis-min']), int(node.attrib['data-axis-max'])
                ticks = elements(node, 'text', 'db-axis-tick')
                tick_values = [int(e.text.replace(',', '')) for e in ticks]
                if not (0 <= lo <= min(values) <= max(values) <= hi and lo < hi):
                    raise ValueError(f'{key}: 세로축 범위 오류')
                if tick_values != _line_axis(values) or [lo, hi] != [tick_values[0], tick_values[-1]]:
                    raise ValueError(f'{key}: 세로축 눈금 오류')
                for tick, el, grid in zip(tick_values, ticks, node.findall('line')):
                    y = 36 + (height-36-60)*(hi-tick)/(hi-lo)
                    if not (near(el.get('y'), y+4) and near(grid.get('y1'), y)
                            and near(grid.get('y2'), y)):
                        raise ValueError(f'{key}: 눈금 좌표 오류')
                if len(node.findall('line')) != len(ticks):
                    raise ValueError(f'{key}: 눈금선 개수 오류')
                labels = elements(node, 'text', 'db-point-value')
                points = node.find('polyline').attrib['points'].split()
                circles = node.findall('circle')
                if len(points) != len(values) or len(circles) != len(values) or len(labels) != len(values):
                    raise ValueError(f'{key}: 점 개수 오류')
                for j, (value, point, circle, label) in enumerate(zip(values, points, circles, labels)):
                    x = 72 + j*(width-72-42)/3
                    y = 36 + (height-36-60)*(hi-value)/(hi-lo)
                    px, py = point.split(',')
                    if not (near(px,x) and near(py,y)
                            and near(circle.get('cx'),x) and near(circle.get('cy'),y)
                            and near(label.get('x'),x) and near(label.get('y'),y-11)
                            and label.text == f'{value:,}'):
                        raise ValueError(f'{key}: 선그래프 좌표·수치 오류')
                pct = f'{(values[-1]-values[0])/values[0]*100:+.2f}%' if values[0] else '미산출(Q1=0)'
                caption = f'세로축 {lo:,}~{hi:,}개 · Q1 대비 {pct}' + (' · 0부터 시작하지 않음' if lo else '')
                if [e.text for e in elements(node, 'text', 'db-axis-caption')] != [caption]:
                    raise ValueError(f'{key}: 세로축 설명 오류')
            else:
                is_activity = key in ('quarter-openings', 'quarter-closings')
                maxv = shared_max if is_activity else max(values+[1])
                unit = '건' if is_activity else '곳'
                if int(node.attrib['data-scale-max']) != maxv:
                    raise ValueError(f'{key}: 막대 척도 오류')
                if ([e.text for e in elements(node, 'text', 'db-bar-min')] != ['0']
                        or [e.text for e in elements(node, 'text', 'db-bar-max')] != [f'{maxv:,}{unit}']):
                    raise ValueError(f'{key}: 막대 척도 표시 오류')
                left = (230 if len(values)>4 else 92)+9
                bar_max = width-left-104
                bars = elements(node, 'rect', 'db-bar-value')
                if len(bars) != len(values):
                    raise ValueError(f'{key}: 막대 개수 오류')
                for i, (value, bar) in enumerate(zip(values, bars)):
                    if not (near(bar.get('width'), value/maxv*bar_max)
                            and near(bar.get('x'),left) and near(bar.get('y'),23+i*34)):
                        raise ValueError(f'{key}: 막대 길이·좌표 오류')
    except (ValueError, KeyError, AttributeError, TypeError, IndexError, ET.ParseError) as e:
        raise ValueError(f'대시보드 SVG 표현 불일치: {e}') from e


def audit_dashboard_outputs(report_dir, expected_industry=None, expected_sha256=None):
    """Cross-check embedded SVG datasets against dashboard evidence files."""
    folder = Path(report_dir)
    data = json.loads((folder/'dashboard_chart_data.json').read_text(encoding='utf-8'))
    summary = json.loads((folder/'dashboard_summary.json').read_text(encoding='utf-8'))
    q = pd.read_csv(folder/'quarter_trends.csv')
    changes = pd.read_csv(folder/'change_distribution.csv')
    types = pd.read_csv(folder/'type_distribution.csv')
    cases = pd.read_csv(folder/'selected_cases.csv',dtype={'trdar_cd':str})
    meta = pd.read_csv(folder/'area_metadata.csv',dtype={'trdar_cd':str})
    html = (folder/'report.html').read_text(encoding='utf-8')
    log = json.loads((folder/'dashboard_metrics_qa.json').read_text(encoding='utf-8'))

    if (expected_industry is not None and data['industry_code'] != expected_industry) or (expected_sha256 is not None and data['sha256'] != expected_sha256):
        raise ValueError('대시보드 출처 불일치')
    if summary != data['summary'] or log['status'] != 'PASS' or not all(log['checks'].values()):
        raise ValueError('대시보드 요약 또는 지표 QA 불일치')
    if data['quarters'] != q.to_dict('records') or data['changes'] != changes.to_dict('records') or data['types'] != types.to_dict('records'):
        raise ValueError('대시보드 차트 JSON과 근거 CSV 불일치')
    if int(q.iloc[0]['stores']) != int(summary['stores_Q1']) or int(q.iloc[-1]['stores']) != int(summary['stores_Q4']):
        raise ValueError('대시보드 분기 합계와 요약 불일치')
    if int(changes['count'].sum()) != int(summary['complete_areas']) or int(types['count'].sum()) != int(summary['complete_areas']):
        raise ValueError('대시보드 분류 건수 불일치')
    if len(cases) != len(data['cases']) or not meta['trdar_cd'].is_unique:
        raise ValueError('대시보드 사례 개수 또는 메타데이터 중복')
    for c,(_,row) in zip(data['cases'],cases.sort_values('selection_order').iterrows()):
        if c['code'] != row['trdar_cd'] or c['values'] != [int(row[f'stores_Q{i}']) for i in range(1,5)]:
            raise ValueError('대시보드 선정 사례 데이터 불일치')
        rowmeta = meta.loc[meta['trdar_cd'] == c['code']]
        if len(rowmeta) != 1 or str(rowmeta.iloc[0]['trdar_cd_nm']) != c['name']:
            raise ValueError('대시보드 사례 상권명 불일치')
    expected = {
        'quarter-stores':q['stores'].astype(int).tolist(),
        'quarter-openings':q['openings'].astype(int).tolist()[1:],
        'quarter-closings':q['closings'].astype(int).tolist()[1:],
        'changes':changes['count'].astype(int).tolist(),
        'types':types['count'].astype(int).tolist(),
    }
    expected.update({f"case-{c['code']}":c['values'] for c in data['cases']})
    found = re.findall(r'<svg\b[^>]*data-chart="([^"]+)"[^>]*data-values="([0-9,\-]+)"',html)
    actual = {key:[int(v) for v in vals.split(',')] for key,vals in found}
    if len(found) != len(expected) or actual != expected:
        raise ValueError('대시보드 SVG 입력값 불일치')
    _audit_svg_geometry(html, expected)
    # Key interpretive facts are deterministic functions of the evidence CSVs.
    inc = int(changes.loc[changes['change_type'] == '증가', 'count'].iloc[0])
    dec = int(changes.loc[changes['change_type'] == '감소', 'count'].iloc[0])
    expected_strings = [
        f'Q1 {summary["stores_Q1"]:,}개에서 Q4 {summary["stores_Q4"]:,}개',
        f'{summary["stores_delta_Q4_Q1"]:+,}개 변했습니다',
        f'점포 수 증가 상권은 {inc:,}곳, 감소 상권은 {dec:,}곳',
    ]
    if not all(fragment in html for fragment in expected_strings):
        raise ValueError('대시보드 분석문 수치 불일치')
    if 'id="dashboard-v1"' not in html:
        raise ValueError('대시보드 영역 누락')
    return {'status':'PASS','checks':{'dashboard_csv_json':True,'dashboard_cases':True,'dashboard_svg_values':True,'dashboard_svg_geometry':True}}
