
"""CSS-only visual derivative of the frozen Spiral A+E release."""
import hashlib
import json
import tempfile
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'output' / 'integrated' / '20261127_184909_609266'
OUTPUT = BASE / 'output' / 'polished'
EXPECTED = {
    'index.html': '40a58c56f8be3d86e533196e5c392a01286c59acf496fa74fce412369a10161e',
    'report_CS100001.html': '1be207197ced74cdfaad630f3d872dff45327a8ef0ef328977e58bc7cf633561',
    'report_CS100010.html': 'ce857baebc1b25055d21fe1052a38dfba714889281e2da6fd5b2c85c5c509907',
    'report_CS300009.html': '89230c313b2b79c0aff20ae37c002d503e84107eb480c5c52a993692e0677a5c',
    'seoul_info.pdf': '96ea4644855b3ee222df360d1b37a5151282f064b533024a29eca7deaf331661',
    'integration_qa.json': '93321d35a511d8208762f33f70816d235be56150b1ea8d38cdb0f13641268d67',
}
HTMLS = [name for name in EXPECTED if name.endswith('.html')]
BEGIN = b'<!-- SPIRAL_VISUAL_V1_BEGIN -->'
END = b'<!-- SPIRAL_VISUAL_V1_END -->'
CSS = '''<style id="spiral-visual-v1">
body { overflow-wrap: anywhere; }
@media screen and (max-width: 480px) {
    body { margin: 24px auto; padding: 0 12px; }
    .scroll-table { max-width: 100%; }
}
@media print {
    .db-root h2, #ae-title, body > h2 { break-after: avoid; }
    .db-root h2 + p, body > h2 + p { break-after: avoid; }
    .ae-note { break-inside: avoid; }
}
</style>'''
PATCH = BEGIN + b'\n' + CSS.encode('utf-8') + b'\n' + END + b'\n'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_source(source):
    require(source.is_dir(), f'원본 폴더 없음: {source}')
    require({p.name for p in source.iterdir()} == set(EXPECTED),
            '원본 파일 목록 불일치 (ZIP은 폴더 밖에 보관)')
    data = {}
    for name, expected in EXPECTED.items():
        p = source / name
        require(p.is_file() and not p.is_symlink(), f'원본 파일 오류: {name}')
        data[name] = p.read_bytes()
        require(sha(data[name]) == expected, f'원본 해시 불일치: {name}')
    return data


def add_style(original):
    require(original.count(b'</head>') == 1, 'head 종료 표식 오류')
    require(BEGIN not in original and END not in original, '이미 보정된 HTML')
    return original.replace(b'</head>', PATCH + b'</head>', 1)


def verify_html(original, polished):
    require(polished.count(BEGIN) == polished.count(END) == 1, '보정 표식 오류')
    require(polished.count(PATCH) == 1, 'CSS 보정 내용 불일치')
    require(polished.replace(PATCH, b'', 1) == original, '원본 HTML 복원 불일치')
    require(polished == add_style(original), '보정 위치 불일치')


def polish(source=SOURCE, output=OUTPUT):
    source, output = source.resolve(), output.resolve()
    require(source != output and source not in output.parents and output not in source.parents,
            '원본과 출력 폴더는 분리해야 합니다')
    originals = read_source(source)
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest = output / stamp
    with tempfile.TemporaryDirectory(prefix='.staging_', dir=output) as temp:
        stage = Path(temp) / 'release'
        stage.mkdir()
        hashes = {}
        for name in HTMLS:
            target = stage / name
            target.write_bytes(add_style(originals[name]))
            actual = target.read_bytes()
            verify_html(originals[name], actual)
            hashes[name] = sha(actual)
            print('[PASS]', name, '| CSS only / original restored')
        for name, target_name in [('seoul_info.pdf', 'seoul_info.pdf'),
                                  ('integration_qa.json', 'source_integration_qa.json')]:
            target = stage / target_name
            target.write_bytes(originals[name])
            require(target.read_bytes() == originals[name], f'복사 불일치: {name}')
            hashes[target_name] = sha(target.read_bytes())
        require(read_source(source) == originals, '원본 자료 변경')
        qa = {'status': 'PASS', 'version': '1.0',
              'executed_at': datetime.now().astimezone().isoformat(),
              'source_dir': str(source), 'source_sha256': EXPECTED,
              'output_sha256': hashes, 'css_sha256': sha(PATCH),
              'original_preserved': True, 'html_restored': len(HTMLS),
              'api_calls': 0, 'visual_review': 'PENDING',
              'limitations': ['CSS-only derivative; original regression applies to source release.',
                              'Byte integrity is not browser or semantic validation.',
                              'source_integration_qa.json describes the original, not this derivative.']}
        (stage / 'polish_qa.json').write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding='utf-8')
        require(not dest.exists(), '출력 경로 충돌')
        stage.rename(dest)
    print('Polish integrity: PASS | HTML: 4/4 | API calls: 0')
    print('Open:', dest / 'index.html')
    return dest


if __name__ == '__main__':
    try:
        polish()
    except Exception as exc:
        print('[FAIL]', exc)
        raise SystemExit(1)
