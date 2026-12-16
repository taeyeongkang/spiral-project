
"""Offline A+E release regression and fault injection."""
import argparse
import json
import shutil
import tempfile
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import final_audit as audit
import integrate_briefing as app

BASE = Path(__file__).resolve().parent
RUN = BASE / 'output' / 'comparison' / audit.RUN_ID
RELEASE = BASE / 'output' / 'integrated' / '20261127_184909_609266'


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def expect_rejection(fn, expected):
    try:
        fn()
    except (ValueError, AssertionError, FileNotFoundError) as exc:
        require(expected in str(exc), f'Unexpected rejection: {exc}')
    else:
        raise AssertionError('Expected rejection: ' + expected)


def check_release(folder, trusted):
    """Check saved package against a fresh source audit, not its own QA alone."""
    qa = read(folder / 'integration_qa.json')
    require(qa['status'] == 'PASS' and qa['mode'] == 'A+E'
            and qa['version'] == app.VERSION and qa['api_calls'] == 0
            and qa['source_preserved'] is True, 'QA status mismatch')
    require(qa['integration_source_sha256'] == audit.sha(Path(app.__file__))
            and qa['audit_source_sha256'] == audit.sha(Path(audit.__file__)),
            'QA source hash mismatch')
    for key in ('status', 'archive_sha256', 'raw_sha256', 'knowledge_sha256',
                'archive_files', 'rows', 'counts', 'report_count', 'report_file_count'):
        require(qa['source_audit'][key] == trusted[key], 'Source audit mismatch: ' + key)
    require(qa['semantic_review'] == 'NOT_INDEPENDENTLY_VALIDATED', 'Semantic status mismatch')
    expected = trusted['eligible_for_integration']
    entries = qa['reports']
    require([e['industry_code'] for e in entries] == [e['industry_code'] for e in expected],
            'Industry list mismatch')
    files = {'index.html', 'integration_qa.json', 'seoul_info.pdf'}
    for entry, ref in zip(entries, expected):
        code = ref['industry_code']
        for key in ('task_id', 'industry_code', 'report_sha256', 'answer_sha256',
                    'result_sha256', 'answer_status'):
            require(entry[key] == ref[key], 'Entry mismatch: ' + key)
        name = f'report_{code}.html'
        require(entry['file'] == name, 'Report name mismatch')
        files.add(name)
        source = app.checked_bytes(Path(ref['report_dir']) / 'report.html', ref['report_sha256'])
        answer = app.checked_bytes(Path(ref['answer_path']), ref['answer_sha256']).decode('utf-8').replace('\r\n', '\n')
        app.checked_bytes(Path(ref['answer_path']).with_name('result.json'), ref['result_sha256'])
        actual = (folder / name).read_bytes()
        checks = app.verify_html(actual, source, answer, ref, trusted['archive_sha256'])
        require(entry['checks'] == checks and all(checks.values()), 'HTML QA mismatch')
        require(audit.sha(folder / name) == entry['integrated_sha256'], 'HTML hash mismatch')
    require((folder / 'index.html').read_bytes() == app.index_bytes(entries), 'Index content mismatch')
    require(audit.sha(folder / 'index.html') == qa['index_sha256'], 'Index hash mismatch')
    require(audit.sha(folder / 'seoul_info.pdf') == trusted['knowledge_sha256'] == qa['pdf_sha256'],
            'PDF hash mismatch')
    require(set(audit.tree(folder)) == files, 'Package file list mismatch')
    return qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--integrated-dir', type=Path, default=RELEASE)
    args = parser.parse_args()
    release = args.integrated_dir.resolve()
    results = []

    def test(name, fn):
        try:
            fn()
            results.append({'name': name, 'status': 'PASS'})
            print('[PASS]', name)
        except Exception as exc:
            results.append({'name': name, 'status': 'FAIL', 'error': str(exc)})
            print('[FAIL]', name, str(exc))

    def snapshot():
        reports = {code: audit.tree(BASE / 'output' / 'report' / code / stamp)
                   for code, stamp in audit.runner.REPORTS.items()}
        return (audit.tree(RUN), audit.tree(release), reports,
                audit.sha(BASE / audit.RAW_NAME), audit.sha(BASE / 'knowledge' / 'seoul_info.pdf'))

    before = snapshot()
    # Block all external search/generation entry points during this test.
    with patch.object(audit.app, 'load_index', side_effect=AssertionError('Unexpected index load')) as index, \
         patch.object(audit.app, 'create_client', side_effect=AssertionError('Unexpected API client')) as client, \
         patch.object(audit.app, 'retrieve_many', side_effect=AssertionError('Unexpected retrieval')) as retrieval, \
         patch.object(audit.app, 'generate_plan', side_effect=AssertionError('Unexpected generation')) as generation, \
         tempfile.TemporaryDirectory(prefix='spiral_integration_') as temp:
        tmp = Path(temp)
        trusted = audit.audit_project(RUN, BASE)
        test('normal / archived release', lambda: check_release(release, trusted))

        def regenerate():
            dest, manifest = app.integrate(RUN, BASE, tmp / 'normal')
            check_release(dest, trusted)
            require(manifest['status'] == 'PASS' and len(manifest['reports']) == 3, 'Integration failed')
            for name in ('index.html', 'seoul_info.pdf', *(f'report_{code}.html' for code in app.CODES)):
                require((dest / name).read_bytes() == (release / name).read_bytes(), 'Reproduction mismatch: ' + name)
        test('normal / regenerate all three reports', regenerate)

        def mutate(change, expected):
            folder = tmp / 'mutated'
            shutil.copytree(release, folder)
            try:
                change(folder)
                expect_rejection(lambda: check_release(folder, trusted), expected)
            finally:
                shutil.rmtree(folder)

        name = 'report_CS100001.html'

        def replace(folder, filename, old, new):
            path = folder / filename
            data = path.read_bytes()
            require(old in data, 'Fault injection target missing')
            path.write_bytes(data.replace(old, new, 1))

        def edit_qa(folder, change):
            path = folder / 'integration_qa.json'
            obj = read(path)
            change(obj)
            write(path, obj)

        test('fault / extra briefing sentence', lambda: mutate(
            lambda p: replace(p, name, app.END, '허위 주장: 매출은 반드시 증가한다.\n'.encode() + app.END), '통합 HTML 전체 불일치'))
        # Alter the added section only, leaving original BI numbers intact.
        def alter_number(folder):
            path = folder / name
            data = path.read_bytes()
            start = data.index(app.BEGIN)
            require(b'50,639' in data[start:], 'Fault injection target missing')
            path.write_bytes(data[:start] + data[start:].replace(b'50,639', b'99,999', 1))
        test('fault / briefing number altered', lambda: mutate(alter_number, '통합 HTML 전체 불일치'))
        test('fault / original BI altered', lambda: mutate(
            lambda p: replace(p, name, b'</body>', b'<!-- modified --></body>'), '기존 BI HTML 전체 복원 불일치'))
        test('fault / duplicate marker', lambda: mutate(
            lambda p: replace(p, name, app.END, app.END + app.END), '통합 표식 누락·중복'))
        test('fault / missing marker', lambda: mutate(
            lambda p: replace(p, name, app.END, b''), '통합 표식 누락·중복'))
        test('fault / swapped industry HTML', lambda: mutate(
            lambda p: shutil.copyfile(p / 'report_CS100010.html', p / name), '기존 BI HTML 전체 복원 불일치'))
        test('fault / missing linked report', lambda: mutate(lambda p: (p / name).unlink(), name))
        test('fault / broken index link', lambda: mutate(
            lambda p: replace(p, 'index.html', name.encode(), b'missing.html'), 'Index content mismatch'))
        test('fault / PDF altered', lambda: mutate(
            lambda p: (p / 'seoul_info.pdf').write_bytes(b'wrong PDF'), 'PDF hash mismatch'))
        test('fault / PDF missing', lambda: mutate(lambda p: (p / 'seoul_info.pdf').unlink(), 'seoul_info.pdf'))
        test('fault / QA industry changed', lambda: mutate(
            lambda p: edit_qa(p, lambda q: q['reports'][0].update(industry_code='FAKE')), 'Industry list mismatch'))
        test('fault / QA source hash changed', lambda: mutate(
            lambda p: edit_qa(p, lambda q: q['source_audit'].update(archive_sha256='fake')), 'Source audit mismatch'))
        test('fault / extra package file', lambda: mutate(
            lambda p: (p / 'extra.txt').write_text('extra'), 'Package file list mismatch'))

        def bad_archive():
            run = tmp / 'bad_archive'
            shutil.copytree(RUN, run)
            path = run / 'repeat_01' / 'I01' / 'E' / 'answer.txt'
            with path.open('ab') as f:
                f.write(b'\nUNVERIFIED')
            root = tmp / 'blocked'
            expect_rejection(lambda: app.integrate(run, BASE, root), '전체 출력 불일치')
            require(not root.exists(), 'Output created despite failed audit')
        test('control / fresh audit rejects altered source', bad_archive)

        def invalid_status():
            altered = deepcopy(trusted)
            altered['status'] = 'FAIL'
            root = tmp / 'bad_status'
            with patch.object(audit, 'audit_project', return_value=altered):
                expect_rejection(lambda: app.integrate(RUN, BASE, root), '최종 감사 실패')
            require(not root.exists(), 'Output created despite failed audit status')
        test('control / failed audit status blocks output', invalid_status)

        def cleanup():
            root = tmp / 'cleanup'
            verify = app.verify_html
            calls = []
            def fail_second(*args):
                calls.append(1)
                if len(calls) == 2:
                    raise ValueError('Injected second report failure')
                return verify(*args)
            with patch.object(app, 'verify_html', side_effect=fail_second):
                expect_rejection(lambda: app.integrate(RUN, BASE, root), 'Injected second report failure')
            require(len(calls) == 2 and root.is_dir() and not list(root.iterdir()), 'Incomplete release remains')
        test('control / staging cleaned on partial failure', cleanup)
        test('control / protected output path rejected', lambda: expect_rejection(
            lambda: app.integrate(RUN, BASE, RUN / 'forbidden'), '출력 폴더가 원본 보호 범위 내부'))
        test('control / external calls blocked', lambda: require(
            all(m.call_count == 0 for m in (index, client, retrieval, generation)), 'External call attempted'))

    test('preservation / original inputs unchanged', lambda: require(snapshot() == before, 'Original inputs changed'))
    passed = sum(r['status'] == 'PASS' for r in results)
    payload = {'executed_at': datetime.now().astimezone().isoformat(),
               'integrated_dir': str(release), 'total': len(results), 'passed': passed,
               'failed': len(results) - passed, 'status': 'PASS' if passed == len(results) else 'FAIL',
               'api_calls': 0, 'integration_source_sha256': audit.sha(Path(app.__file__)),
               'results': results,
               'limitations': ['Frozen release only; not visual or independent semantic review.',
                               'Faults on temporary copies; check_release is a test-side verifier.',
                               'Paths in archived QA are not trusted for input lookup.']}
    out = BASE / 'output' / 'tests' / 'final_integration_test_results.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, payload)
    print(f'{passed}/{len(results)} PASS | {payload["status"]}')
    print('Saved:', out)
    if payload['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()