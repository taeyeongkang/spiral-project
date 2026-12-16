# Spiral — 서울 상권 분석·공식 근거 브리핑

2025년 서울시 공공데이터 304,775행, 12유형 분류, 3개 업종 BI 및 AI 비교실험. 개인 교육 파이널 프로젝트.

## 시연과 재현
- [정적 대시보드](docs/index.html): GitHub Pages main /docs 또는 `python -m http.server 8000`으로 실행. 공식 PDF 직접 연결.
- [데이터 출처 및 해시](DATA_SOURCES.md): 실제 동결 CSV 원본 수록.
- `python -m pip install -r requirements-public.txt` → `python -X utf8 verify_public.py` (공개 데이터/BI 9개 시험 모음, 목표 71건).
- 기존 전체 회귀시험은 13개 모음 192건. AI 비교 입력에는 문헌 발췌·프롬프트 및 원본 경로가 포함되어 공개 재배포하지 않는다. 전체 재현은 발표용 원본 ZIP 보유자만 `python restore_full_inputs.py "Spiral Project.zip" ../spiral-local-audit` → 해당 새 폴더에서 전체 의존성 설치 후 `python -X utf8 test_all.py`. 원본 해시를 유지하며 별도 폴더에 복원한다. 복원한 비공개 자료는 업로드 금지.
- [보존 평가 기록](evidence/final_regression.json), [비교 결과](evidence/evaluation_summary.csv). 이번 시험 결과는 evidence의 별도 파일 참조.
- 공개 저장소는 완전한 AI 재현본이 아니다. 새 임베딩·LLM 호출, 외부 사용자 효과 검증 미수행.

## 설계 및 판단
순증감으로 가려지는 개·폐업 활동을 분류하고, 정형 브리핑에 생성 LLM이 추가로 기여하는지를 비교·제거검사했다. 기존 BI와 규칙 기반 공식 근거 브리핑(A+E)을 선택했으며, 자유형 RAG의 의미 중심 질의는 후속 과제다. 인간이 문제·판단기준·검수·최종 선택을 담당하고 AI의 조사·구현·시험 지원을 활용했다.

## 2026-12-16 공개 준비 최종 점검

- [새 공개 회귀시험 결과](evidence/public_regression_rerun_2026-12-16.json): 9개 모음 71/71, 원본과 시험 작업공간 보존 확인. 기존 192/192와 구분.
- Git 추적 제외 규칙을 보정하여 동결 CSV 및 필요한 `output/` 시험 입력을 실제 커밋에 포함할 수 있게 했습니다. 새 실행 출력과 비공개 AI 입력은 제외합니다.
- 로컬 시연은 저장소 루트에서 `python -m http.server 8000 --directory docs` 실행 후 브라우저 `http://127.0.0.1:8000/` 접속. 서버 종료 Ctrl+C. Pages는 main /docs.
- CSV가 25 MiB를 초과하므로 브라우저 드래그앤드롭 대신 GitHub Desktop 또는 Git CLI로 업로드합니다.
- 전체 192건 신규 실행, 실제 GitHub Pages 배포는 미완료입니다. 공개본에 없는 전체 AI 입력은 기존 원본 보유자만 복원 가능합니다.
