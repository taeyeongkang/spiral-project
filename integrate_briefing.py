"""Spiral A+E frozen release integration v1.0. No fresh generation or retrieval.
Run: python integrate_briefing.py
All outputs are written outside the original BI and comparison directories.
"""
import argparse
import hashlib
import html
import json
import re
import shutil
import tempfile
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import final_audit as audit

BASE = Path(__file__).resolve().parent
VERSION = '1.0'
MARKER = b'<h2>1. '  # original BI section following the dashboard
BEGIN = b'<!-- SPIRAL-AE-BEGIN -->'
END = b'<!-- SPIRAL-AE-END -->'
CODES = {'CS100001': '한식음식점', 'CS100010': '커피-음료', 'CS300009': '청과상'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def checked_bytes(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f'입력 해시 불일치: {path}')
    return data


def section_bytes(answer, entry, archive_hash):
    """Only display markup is added; the approved text is escaped, never rewritten."""
    require(answer.startswith('# 나선(Spiral) AI 분석 브리핑\n'), '브리핑 제목 불일치')
    parts = re.split(r'(?m)(?=^## \d+\. )', answer)
    require(len(parts) == 9, 'E 기본 브리핑의 8개 분석 항목 불일치')
    blocks = []
    for i, part in enumerate(parts):
        blocks.append(f'<pre class="ae-text" data-ae-part="{i}">{html.escape(part)}</pre>')
    return (BEGIN.decode() + '\n<section id="spiral-evidence-v1" aria-labelledby="ae-title">\n'
        '<style>\n'
        '#spiral-evidence-v1{margin:36px 0;padding:20px;border:1px solid #d5dce2;border-radius:12px;background:#f6f9fc;}\n'
        '#spiral-evidence-v1 h2{margin:0 0 12px;}\n'
        '#spiral-evidence-v1 .ae-text{font-family:inherit;font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.7;padding:14px;margin:10px 0;background:white;border:1px solid #d5dce2;border-radius:8px;}\n'
        '#spiral-evidence-v1 .ae-meta{font-size:13px;color:#435064;overflow-wrap:anywhere;}\n'
        '#spiral-evidence-v1 .ae-note{border-left:3px solid #64748b;padding:10px 12px;background:white;}\n'
        '@media print{#spiral-evidence-v1{padding:10px;background:white;}#spiral-evidence-v1 .ae-text{break-inside:avoid;}}\n'
        '</style>\n<h2 id="ae-title">공식 근거 기반 분석 브리핑 (E)</h2>\n'
        '<p class="ae-note">기존 BI 분석(A)에 보존된 공식 문헌 검색 결과와 규칙 기반 브리핑(E)을 결합했습니다. '
        '이 통합 과정에서는 생성 LLM 및 신규 검색 API를 호출하지 않았습니다. '
        '무결성 감사는 통과했으나 독립적인 의미 검토는 완료되지 않았습니다. '
        '점포 자료만으로 매출 변화 자체도 판단할 수 없습니다.</p>\n'
        + '\n'.join(blocks) + '\n'
        '<p class="ae-meta">공식 지표 설명: <a href="seoul_info.pdf">seoul_info.pdf (보존 원문)</a><br>\n'
        f'비교실험: {html.escape(audit.RUN_ID)} / {html.escape(entry["task_id"])} / E<br>\n'
        f'원본 BI HTML SHA-256: {html.escape(entry["report_sha256"])}<br>\n'
        f'브리핑 원본 SHA-256: {html.escape(entry["answer_sha256"])}<br>\n'
        f'동결 비교실험 SHA-256: {html.escape(archive_hash)}</p>\n'
        '</section>\n' + END.decode() + '\n').encode('utf-8')


class Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.active = False
        self.sections = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section' and attrs.get('id') == 'spiral-evidence-v1':
            self.sections += 1
        if tag == 'pre' and 'data-ae-part' in attrs:
            require(not self.active and attrs['data-ae-part'] == str(len(self.parts)), '브리핑 블록 순서 오류')
            self.parts.append('')
            self.active = True
        elif self.active:
            raise ValueError('브리핑 본문 내부 HTML 태그 금지')

    def handle_endtag(self, tag):
        if self.active:
            require(tag == 'pre', '브리핑 본문 내부 종료 태그 금지')
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.parts[-1] += data


def compose(source, answer, entry, archive_hash):
    require(source.count(MARKER) == 1 and source.count(b'</body>') == 1, 'BI HTML 삽입 위치 불일치')
    require(BEGIN not in source and END not in source and b'id="spiral-evidence-v1"' not in source,
            '이미 통합된 HTML 또는 예약 표식 발견')
    index = source.index(MARKER)
    require(source.index(b'id="dashboard-v1"') < index < source.index(b'</body>'), '대시보드 이후 삽입 위치 오류')
    return source[:index] + section_bytes(answer, entry, archive_hash) + source[index:]


def verify_html(actual, source, answer, entry, archive_hash):
    require(actual.count(BEGIN) == actual.count(END) == 1, '통합 표식 누락·중복')
    start, end = actual.index(BEGIN), actual.index(END) + len(END)
    require(start < end and actual[end:end+1] == b'\n', '통합 표식 순서 오류')
    require(actual[:start] + actual[end+1:] == source, '기존 BI HTML 전체 복원 불일치')
    require(actual == compose(source, answer, entry, archive_hash), '통합 HTML 전체 불일치')
    parser = Extractor()
    parser.feed(actual.decode('utf-8'))
    parser.close()
    require(parser.sections == 1 and len(parser.parts) == 9 and not parser.active, '통합 HTML 구조 불일치')
    require(''.join(parser.parts) == answer, '브라우저용 브리핑 텍스트 전체 불일치')
    return {'original_html_restored': True, 'full_html_match': True, 'briefing_text_match': True, 'one_section': True}


def index_bytes(entries):
    links = '\n'.join(f'<li><a href="{html.escape(e["file"], quote=True)}">{html.escape(CODES[e["industry_code"]])} ({e["industry_code"]})</a></li>' for e in entries)
    return ('<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>나선 | 2025년 통합 보고서</title><style>body{font-family:"Malgun Gothic",Arial,sans-serif;max-width:800px;margin:40px auto;padding:0 20px;line-height:1.8;color:#203b52}li{margin:12px 0}a{color:#174a86}</style></head>'
            '<body><h1>나선(Spiral) | 2025년 서울 상권 통합 보고서</h1><p>기존 BI(A) + 공식 근거 기반 브리핑(E) · 보존 실험 기반 제출용 스냅샷</p><ul>'
            +links+'</ul><p><a href="seoul_info.pdf">공식 지표 설명 PDF</a></p><p>무결성 검사와 의미적 타당성은 별개입니다. 독립 의미 검토 미완료.</p></body></html>').encode('utf-8')


def integrate(run_dir, project_dir=BASE, output_root=None):
    base = Path(project_dir).resolve()
    run = Path(run_dir).resolve()
    root = Path(output_root or base/'output'/'integrated').resolve()
    protected = [run, base/'output'/'comparison', base/'output'/'report', base/'knowledge']
    require(not any(root == p or p in root.parents for p in protected), '출력 폴더가 원본 보호 범위 내부입니다.')
    # Fresh audit, not a previous PASS file. No output created until this succeeds.
    report = audit.audit_project(run, base)
    require(report['status'] == 'PASS', '최종 감사 실패')
    eligible = report['eligible_for_integration']
    require(len(eligible) == 3 and {e['industry_code'] for e in eligible} == set(CODES), '통합 대상 업종 불일치')
    cfg = audit.read(run/'experiment_config.json')
    raw = base/audit.RAW_NAME
    pdf = base/'knowledge'/'seoul_info.pdf'
    pdf_data = checked_bytes(pdf, report['knowledge_sha256'])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest = root/stamp
    # A temporary staging directory is published only after all checks pass.
    stage = Path(tempfile.mkdtemp(prefix='.staging_', dir=root))
    try:
        entries = []
        for e in eligible:
            code = e['industry_code']
            require(e['answer_status'] == 'ANSWERABLE', '통합 대상 응답 상태 불일치')
            original = Path(e['report_dir'])/'report.html'
            answer_path = Path(e['answer_path'])
            source = checked_bytes(original, e['report_sha256'])
            text = checked_bytes(answer_path, e['answer_sha256']).decode('utf-8').replace('\r\n','\n')
            checked_bytes(answer_path.with_name('result.json'), e['result_sha256'])
            result = compose(source, text, e, report['archive_sha256'])
            name = f'report_{code}.html'
            target = stage/name
            target.write_bytes(result)
            checks = verify_html(target.read_bytes(), source, text, e, report['archive_sha256'])
            entries.append({**e, 'file': name, 'integrated_sha256': audit.sha(target), 'checks': checks})
        (stage/'seoul_info.pdf').write_bytes(pdf_data)
        (stage/'index.html').write_bytes(index_bytes(entries))
        require(audit.sha(stage/'seoul_info.pdf') == report['knowledge_sha256'], '복사된 공식 PDF 불일치')
        require((stage/'index.html').read_bytes() == index_bytes(entries), '색인 HTML 불일치')
        require(audit.runner.digest(audit.tree(run)) == report['archive_sha256'], '통합 중 비교실험 변경')
        for e in eligible:
            require(audit.tree(Path(e['report_dir'])) == cfg['report_hashes'][e['industry_code']], '통합 중 기존 BI 파일 변경')
        require(audit.sha(raw) == report['raw_sha256'] and audit.sha(pdf) == report['knowledge_sha256'], '통합 중 원자료 변경')
        manifest = {'status': 'PASS', 'version': VERSION, 'executed_at': datetime.now().astimezone().isoformat(),
                    'mode': 'A+E', 'api_calls': 0, 'source_audit': report, 'reports': entries,
                    'source_preserved': True, 'index_sha256': audit.sha(stage/'index.html'),
                    'pdf_sha256': audit.sha(stage/'seoul_info.pdf'), 'integration_source_sha256': audit.sha(Path(__file__)),
                    'audit_source_sha256': audit.sha(Path(audit.__file__)), 'semantic_review': 'NOT_INDEPENDENTLY_VALIDATED',
                    'limitations': ['Frozen 2025 three-industry release only; no new analysis or retrieval.', 'HTML text/byte integrity is not a visual or semantic audit.']}
        save_json(stage/'integration_qa.json', manifest)
        require(not dest.exists(), '출력 폴더 충돌')
        stage.rename(dest)
        return dest, manifest
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=BASE/'output'/'comparison'/audit.RUN_ID)
    args = p.parse_args()
    try:
        dest, result = integrate(args.run_dir)
    except Exception as exc:
        fail = BASE/'output'/'integration_failures'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        fail.mkdir(parents=True, exist_ok=False)
        save_json(fail/'integration_qa.json', {'status':'FAIL', 'error':str(exc), 'api_calls':0, 'version':VERSION})
        print('Integration: FAIL', str(exc))
        print('Saved:', fail/'integration_qa.json')
        raise SystemExit(1)
    for e in result['reports']:
        print('[PASS]', e['industry_code'], e['file'], '| original + complete briefing match')
    print('Original inputs preserved: PASS')
    print('Integration: PASS | reports:', len(result['reports']), '| API calls: 0')
    print('Saved:', dest)
    print('Open:', dest/'index.html')


if __name__ == '__main__':
    main()
