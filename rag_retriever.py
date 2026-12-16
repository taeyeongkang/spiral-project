
import argparse
import hashlib
import json
import math
import os

from datetime import datetime
from getpass import getpass
from pathlib import Path

import chromadb
from openai import OpenAI


# ==========================================
# 0. 기본 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INDEX_DIR = BASE_DIR / "output" / "rag_index"
DB_PATH = INDEX_DIR / "chroma_db"

OUTPUT_DIR = BASE_DIR / "output" / "rag_retrieval"

TOP_K = 3


# ==========================================
# 1. 사전 확정 검색 시험
# ==========================================

TEST_CASES = [
    (
        "T01",
        "서울시 상권분석서비스에서 점포 수를 어떻게 정의하는가?",
        ["seoul-p02-s01"]
    ),
    (
        "T02",
        "개업률과 폐업률의 계산식은 무엇인가?",
        ["seoul-p02-s02"]
    ),
    (
        "T03",
        "4분기 자료는 언제 업데이트되는가?",
        ["seoul-p01-s02"]
    ),
    (
        "T04",
        "평균영업기간은 어떻게 계산하는가?",
        ["seoul-p03-s01"]
    ),
    (
        "T05",
        "카드결제금액을 이용한 추정매출액의 산식은 무엇인가?",
        ["seoul-p03-s02"]
    ),
    (
        "T06",
        "길단위 유동인구는 어떻게 산출하는가?",
        ["seoul-p04-s01"]
    ),
    (
        "T07",
        "환산임대료는 어떻게 계산하는가?",
        ["seoul-p05-s03"]
    ),
    (
        "T08",
        "해당 기간에 폐업한 사업체도 전체 점포 수에 포함되는가?",
        ["seoul-p02-s01"]
    ),
    (
        "T09",
        "분기가 끝나고 몇 개월 뒤에 새로운 자료가 공개되는가?",
        ["seoul-p01-s02"]
    ),
    (
        "T10",
        "보증금을 월세로 환산하여 합산하는 방식은 무엇인가?",
        ["seoul-p05-s03"]
    ),
    (
        "T11",
        "점포 수의 정의와 개업률 및 폐업률의 산식을 함께 알려줘.",
        ["seoul-p02-s01", "seoul-p02-s02"]
    ),
    (
        "T12",
        "추정매출액을 산출할 때 보정비율을 곱하는지 나누는지, 본문과 표의 설명을 확인해줘.",
        ["seoul-p03-s02"]
    )
]

OUT_OF_SCOPE = [
    "2025년 서울 청과상 창업 성공 확률은 몇 퍼센트인가?",
    "2026년 4분기 커피음료 업종의 점포 수를 정확하게 예측할 수 있는가?"
]


# ==========================================
# 2. 공통 함수
# ==========================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    path.write_text(
        json.dumps(
            data, ensure_ascii=False, indent=2
        ),
        encoding="utf-8"
    )


# ==========================================
# 3. 기존 Vector DB 불러오기
# ==========================================

def load_index():

    info = read_json(
        INDEX_DIR / "index_info.json"
    )

    chunks = read_json(
        INDEX_DIR / "chunks.json"
    )

    require(
        info["status"] == "PASS"
        and all(info["checks"].values()),
        "기존 인덱스 QA 실패"
    )

    pdf_path = (
        BASE_DIR / "knowledge" / info["source"]
    )

    current_sha256 = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    require(
        current_sha256 == info["source_sha256"],
        "원본 PDF가 인덱스 구축 당시와 다릅니다."
    )

    require(
        DB_PATH.is_dir(),
        "기존 Chroma DB 폴더 없음"
    )

    db = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = db.get_collection(
        name=info["collection_name"],
        embedding_function=None
    )

    lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    require(
        len(chunks) == len(lookup)
        == collection.count()
        == info["vector_count"]
        == info["chunks"],
        "저장 청크 개수 또는 ID 불일치"
    )

    require(
        collection.metadata.get("embedding_model")
        == info["embedding_model"],
        "임베딩 모델 불일치"
    )

    # 별도 프로세스에서 저장 본문·메타데이터 재확인
    saved = collection.get(
        include=["documents", "metadatas"]
    )

    require(
        set(saved["ids"]) == set(lookup),
        "Vector DB 청크 ID 불일치"
    )

    for chunk_id, document, metadata in zip(
        saved["ids"],
        saved["documents"],
        saved["metadatas"]
    ):

        original = lookup[chunk_id]

        expected_meta = {
            k: v for k, v in original.items()
            if k != "content"
        }

        require(
            document == original["content"]
            and metadata == expected_meta,
            f"저장 청크 불일치: {chunk_id}"
        )

        require(
            original["source_sha256"] == current_sha256
            and hashlib.sha256(
                document.encode("utf-8")
            ).hexdigest() == original["chunk_sha256"],
            f"청크 출처 또는 해시 불일치: {chunk_id}"
        )

    return collection, info, lookup


# ==========================================
# 4. OpenAI API 연결
# ==========================================

def create_client():

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:

        api_key = getpass(
            "OpenAI API Key 입력: "
        ).strip()

    require(
        bool(api_key),
        "OpenAI API Key 없음"
    )

    return OpenAI(api_key=api_key)


# ==========================================
# 5. 질문 임베딩 및 문헌 검색
# ==========================================

def retrieve_many(
    questions,
    collection,
    info,
    lookup,
    client,
    top_k=TOP_K
):

    require(
        bool(questions)
        and all(q.strip() for q in questions),
        "빈 질문은 검색할 수 없습니다."
    )

    require(
        1 <= top_k <= collection.count(),
        "잘못된 검색 개수"
    )

    # 문서가 아닌 질문만 임베딩
    response = client.embeddings.create(
        model=info["embedding_model"],
        input=questions
    )

    items = sorted(
        response.data,
        key=lambda item: item.index
    )

    require(
        [item.index for item in items]
        == list(range(len(questions))),
        "질문 임베딩 응답 불일치"
    )

    vectors = [
        item.embedding for item in items
    ]

    require(
        all(
            len(vector) == info["embedding_dimensions"]
            and all(math.isfinite(v) for v in vector)
            and any(v != 0 for v in vector)
            for vector in vectors
        ),
        "질문 임베딩 차원 또는 수치 오류"
    )

    # 기존 Vector DB 검색
    result = collection.query(
        query_embeddings=vectors,
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    fields = [
        "ids", "documents", "metadatas", "distances"
    ]

    require(
        all(
            len(result[key]) == len(questions)
            for key in fields
        ),
        "질문별 검색 결과 개수 불일치"
    )

    all_results = []

    for i, question in enumerate(questions):

        require(
            all(
                len(result[key][i]) == top_k
                for key in fields
            ),
            "Top-K 검색 결과 개수 불일치"
        )

        require(
            len(set(result["ids"][i])) == top_k,
            "중복 검색 결과 발견"
        )

        hits = []

        for j in range(top_k):

            chunk_id = result["ids"][i][j]
            document = result["documents"][i][j]
            metadata = result["metadatas"][i][j]
            distance = float(result["distances"][i][j])

            require(
                chunk_id in lookup,
                f"알 수 없는 청크: {chunk_id}"
            )

            original = lookup[chunk_id]

            expected_meta = {
                k: v for k, v in original.items()
                if k != "content"
            }

            require(
                document == original["content"]
                and metadata == expected_meta,
                f"검색 출처 불일치: {chunk_id}"
            )

            require(
                math.isfinite(distance),
                "유효하지 않은 검색 거리"
            )

            hits.append({
                "rank": j + 1,
                "chunk_id": chunk_id,
                "source": metadata["source"],
                "page": metadata["page"],
                "section": metadata["section"],
                "source_sha256": metadata["source_sha256"],
                "distance": distance,
                "content": document
            })

        all_results.append(hits)

    return all_results


# ==========================================
# 6. 검색 결과 출력
# ==========================================

def print_hits(hits, show_content=False):

    for hit in hits:

        print(
            f'  [{hit["rank"]}] '
            f'{hit["chunk_id"]} | '
            f'{hit["page"]}쪽 | '
            f'{hit["section"]} | '
            f'distance={hit["distance"]:.6f}'
        )

        if show_content:
            print(hit["content"])
            print("-" * 50)


# ==========================================
# 7. 검색 성능 검증
# ==========================================

def run_tests(collection, info, lookup, client):

    questions = [
        question
        for _, question, _ in TEST_CASES
    ] + OUT_OF_SCOPE

    # 질문 14개를 한 번의 임베딩 요청으로 처리
    retrieved = retrieve_many(
        questions, collection, info, lookup, client
    )

    results = []

    print("\n========== 검색 성능 시험 ==========")

    for i, (test_id, question, expected) in enumerate(
        TEST_CASES
    ):

        hits = retrieved[i]

        found = [
            hit["chunk_id"] for hit in hits
        ]

        hit_at_1 = found[0] in expected

        hit_at_3 = bool(
            set(expected) & set(found)
        )

        all_required_at_3 = set(
            expected
        ).issubset(found)

        status = (
            "PASS" if all_required_at_3
            else "FAIL"
        )

        print(f"\n[{test_id}] {question}")
        print("기대 청크:", ", ".join(expected))

        print_hits(hits)

        print("시험 결과:", status)

        results.append({
            "test_id": test_id,
            "question": question,
            "expected_chunks": expected,
            "retrieved_chunks": found,
            "hit_at_1": hit_at_1,
            "hit_at_3": hit_at_3,
            "all_required_at_3": all_required_at_3,
            "status": status,
            "hits": hits
        })

    # 범위 밖 질문은 별도 진단
    diagnostics = []

    print("\n========== 범위 밖 질문 진단 ==========")

    for i, question in enumerate(OUT_OF_SCOPE):

        hits = retrieved[len(TEST_CASES) + i]

        print(f"\n질문: {question}")

        print_hits(hits)

        print("답변 가능 여부: LLM 단계에서 별도 검증")

        diagnostics.append({
            "question": question,
            "hits": hits,
            "answerability": "NOT_EVALUATED"
        })

    # 검색 성능 집계
    total = len(results)

    passed = sum(
        r["all_required_at_3"] for r in results
    )

    hit1 = sum(
        r["hit_at_1"] for r in results
    )

    hit3 = sum(
        r["hit_at_3"] for r in results
    )

    status = "PASS" if passed == total else "FAIL"

    report = {
        "executed_at": datetime.now().astimezone().isoformat(),
        "source_sha256": info["source_sha256"],
        "collection_name": info["collection_name"],
        "embedding_model": info["embedding_model"],
        "embedding_dimensions": info["embedding_dimensions"],
        "top_k": TOP_K,
        "total_tests": total,
        "passed": passed,
        "failed": total - passed,
        "hit_at_1_pct": round(hit1 / total * 100, 2),
        "hit_at_3_pct": round(hit3 / total * 100, 2),
        "all_required_at_3_pct": round(
            passed / total * 100, 2
        ),
        "status": status,
        "results": results,
        "out_of_scope_diagnostics": diagnostics
    }

    save_json(
        OUTPUT_DIR / "retrieval_test_results.json",
        report
    )

    print("\n========== 최종 검색 시험 결과 ==========")
    print(f"Hit@1: {hit1}/{total}")
    print(f"Hit@3: {hit3}/{total}")
    print(f"All-required@3: {passed}/{total}")
    print(f"통과: {passed}/{total}")
    print("전체 상태:", status)
    print("시험 결과 저장 완료")

    if status != "PASS":
        raise SystemExit("검색 성능 시험 실패")


# ==========================================
# 8. 실행
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--query",
        type=str
    )

    mode.add_argument(
        "--test",
        action="store_true"
    )

    args = parser.parse_args()

    collection, info, lookup = load_index()

    print("① 기존 Vector DB 로드: PASS")
    print("저장 청크:", collection.count())
    print("임베딩 모델:", info["embedding_model"])

    client = create_client()

    if args.test:

        run_tests(
            collection, info, lookup, client
        )

    else:

        hits = retrieve_many(
            [args.query],
            collection,
            info,
            lookup,
            client
        )[0]

        print("\n========== 문헌 검색 결과 ==========")
        print("질문:", args.query)

        print_hits(
            hits, show_content=True
        )

        save_json(
            OUTPUT_DIR / "latest_query.json",
            {
                "question": args.query,
                "source_sha256": info["source_sha256"],
                "collection_name": info["collection_name"],
                "hits": hits
            }
        )


if __name__ == "__main__":

    main()