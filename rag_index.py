
import argparse
import hashlib
import json
import math
import os

from datetime import datetime
from getpass import getpass
from pathlib import Path

from pypdf import PdfReader


# ==========================================
# 0. 기본 설정
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "knowledge" / "seoul_info.pdf"

OUTPUT_DIR = BASE_DIR / "output" / "rag_index"

DB_PATH = OUTPUT_DIR / "chroma_db"

EMBEDDING_MODEL = "text-embedding-3-small"

EXPECTED_SECTIONS = {
    1: [
        "데이터 제공 단위",
        "데이터 업데이트 시기",
        "데이터 다운로드 안내",
        "원천 데이터 수급처 요약"
    ],
    2: [
        "점포수",
        "개/폐업률",
        "신생기업 생존율",
        "연차별 생존율"
    ],
    3: [
        "평균영업기간",
        "추정매출액"
    ],
    4: [
        "유동인구(길단위 유동인구)",
        "건물단위 유동인구"
    ],
    5: [
        "직장인구",
        "주거인구",
        "환산임대료",
        "가구세대",
        "소득 정보",
        "아파트 정보",
        "주요 집객시설",
        "교통카드 정보"
    ]
}


# ==========================================
# 1. 공통 함수
# ==========================================

def sha256_text(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def normalize_title(text):

    return "".join(text.split())


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def require(condition, message):

    if not condition:
        raise ValueError(message)


# ==========================================
# 2. PDF 로드
# ==========================================

def load_pdf():

    if not PDF_PATH.exists():

        raise FileNotFoundError(
            f"PDF 파일 없음: {PDF_PATH}"
        )

    source_sha256 = hashlib.sha256(
        PDF_PATH.read_bytes()
    ).hexdigest()

    reader = PdfReader(PDF_PATH)

    require(
        len(reader.pages) == 5,
        "예상한 PDF 페이지 수와 다름"
    )

    pages = []

    for number, page in enumerate(
        reader.pages, start=1
    ):

        text = page.extract_text(
            extraction_mode="layout"
        )

        require(
            bool(text and text.strip()),
            f"{number}쪽 텍스트 추출 실패"
        )

        pages.append({
            "page": number,
            "text": text
        })

    return pages, source_sha256


# ==========================================
# 3. 제목 기준 청크 분할
# ==========================================

def split_chunks(pages, source_sha256):

    chunks = []

    for page in pages:

        page_number = page["page"]

        sections = page["text"].split("⚫")[1:]

        expected = EXPECTED_SECTIONS[page_number]

        require(
            len(sections) == len(expected),
            f"{page_number}쪽 청크 수 불일치"
        )

        for i, section in enumerate(
            sections, start=1
        ):

            lines = [
                line.strip()
                for line in section.splitlines()
                if line.strip()
            ]

            require(
                len(lines) >= 2,
                f"{page_number}쪽 빈 청크 발견"
            )

            title = lines[0]

            expected_title = expected[i - 1]

            require(
                normalize_title(title)
                == normalize_title(expected_title),
                f"제목 불일치: {title}"
            )

            # 원문의 제목·정의·산식을 함께 보존
            content = "\n".join(lines)

            chunk_id = (
                f"seoul-p{page_number:02d}-"
                f"s{i:02d}"
            )

            chunks.append({
                "chunk_id": chunk_id,
                "source": PDF_PATH.name,
                "publisher": "서울시 상권분석서비스",
                "source_type": "공식 지표 안내",
                "source_sha256": source_sha256,
                "page": page_number,
                "section": expected_title,
                "content": content,
                "chunk_sha256": sha256_text(content)
            })

    return chunks


# ==========================================
# 4. 청크 품질검사
# ==========================================

def check_chunks(chunks):

    ids = [c["chunk_id"] for c in chunks]

    hashes = [
        sha256_text(" ".join(c["content"].split()))
        for c in chunks
    ]

    expected_count = sum(
        len(v) for v in EXPECTED_SECTIONS.values()
    )

    checks = {
        "chunk_count": (
            len(chunks) == expected_count
        ),
        "unique_chunk_ids": (
            len(ids) == len(set(ids))
        ),
        "duplicate_content_absent": (
            len(hashes) == len(set(hashes))
        ),
        "empty_content_absent": all(
            c["content"].strip()
            for c in chunks
        ),
        "page_coverage": (
            {c["page"] for c in chunks}
            == set(EXPECTED_SECTIONS)
        ),
        "section_coverage": all(
            [
                c["section"]
                for c in chunks
                if c["page"] == page
            ] == sections
            for page, sections
            in EXPECTED_SECTIONS.items()
        )
    }

    failed = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    require(
        not failed,
        f"청크 QA 실패: {failed}"
    )

    return checks


# ==========================================
# 5. OpenAI Embedding
# ==========================================

def create_embeddings(chunks):

    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:

        api_key = getpass(
            "OpenAI API Key 입력: "
        ).strip()

    require(
        bool(api_key),
        "OpenAI API Key가 없습니다."
    )

    client = OpenAI(api_key=api_key)

    documents = [
        c["content"] for c in chunks
    ]

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=documents
    )

    items = sorted(
        response.data,
        key=lambda item: item.index
    )

    require(
        [item.index for item in items]
        == list(range(len(chunks))),
        "임베딩 응답 인덱스 불일치"
    )

    embeddings = [
        item.embedding
        for item in items
    ]

    dimensions = {
        len(vector) for vector in embeddings
    }

    require(
        len(dimensions) == 1
        and min(dimensions) > 0,
        "임베딩 차원 불일치"
    )

    require(
        all(
            all(math.isfinite(v) for v in vector)
            and any(v != 0 for v in vector)
            for vector in embeddings
        ),
        "유효하지 않은 임베딩 발견"
    )

    return embeddings


# ==========================================
# 6. Chroma Vector DB 저장
# ==========================================

def save_vector_db(
    chunks,
    embeddings,
    source_sha256
):

    import chromadb

    chunkset_sha256 = sha256_text(
        "".join(
            c["chunk_sha256"] for c in chunks
        )
    )

    # 원자료 또는 청크 내용이 바뀌면
    # 별도의 Collection으로 저장
    collection_name = (
        f"seoul-{source_sha256[:12]}-"
        f"{chunkset_sha256[:12]}-emb3small"
    )

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={
            "embedding_model": EMBEDDING_MODEL
        }
    )

    ids = [
        c["chunk_id"] for c in chunks
    ]

    documents = [
        c["content"] for c in chunks
    ]

    metadatas = [
        {
            key: value
            for key, value in c.items()
            if key != "content"
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    return collection, collection_name


# ==========================================
# 7. 저장 후 재조회 검사
# ==========================================

def check_vector_db(
    collection, chunks, embeddings
):

    require(
        collection.count() == len(chunks),
        "Vector DB 저장 개수 불일치"
    )

    saved = collection.get(
        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    lookup = {
        c["chunk_id"]: (c, vector)
        for c, vector in zip(
            chunks, embeddings
        )
    }

    require(
        set(saved["ids"]) == set(lookup),
        "저장된 청크 ID 불일치"
    )

    require(
        all(
            len(saved[key]) == len(chunks)
            for key in [
                "ids",
                "documents",
                "metadatas",
                "embeddings"
            ]
        ),
        "Vector DB 반환 데이터 개수 불일치"
    )

    for i, chunk_id in enumerate(saved["ids"]):

        original, vector = lookup[chunk_id]

        require(
            saved["documents"][i]
            == original["content"],
            f"청크 본문 불일치: {chunk_id}"
        )

        expected_meta = {
            key: value
            for key, value in original.items()
            if key != "content"
        }

        require(
            saved["metadatas"][i]
            == expected_meta,
            f"메타데이터 불일치: {chunk_id}"
        )

        stored_vector = saved["embeddings"][i]

        require(
            len(stored_vector) == len(vector),
            f"벡터 차원 불일치: {chunk_id}"
        )

        require(
            all(
                math.isclose(
                    float(a),
                    float(b),
                    rel_tol=1e-6,
                    abs_tol=1e-7
                )
                for a, b in zip(
                    stored_vector, vector
                )
            ),
            f"저장 벡터 불일치: {chunk_id}"
        )

    return {
        "vector_count_match": True,
        "stored_ids_match": True,
        "stored_documents_match": True,
        "stored_metadata_match": True,
        "stored_embeddings_match": True
    }


# ==========================================
# 8. 실행
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--extract-only",
        action="store_true"
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # PDF 로드
    pages, source_sha256 = load_pdf()

    print(f"① PDF 로드: {len(pages)}쪽")

    save_json(
        OUTPUT_DIR / "pages.json",
        pages
    )

    # 청크 생성
    chunks = split_chunks(
        pages,
        source_sha256
    )

    print(f"② 청크 분할: {len(chunks)}개")

    save_json(
        OUTPUT_DIR / "chunks.json",
        chunks
    )

    # 청크 QA
    checks = check_chunks(chunks)

    print("③ 청크 품질검사: PASS")

    print("\n========== 청크 목록 ==========")

    for chunk in chunks:

        print(
            f'{chunk["chunk_id"]} | '
            f'{chunk["page"]}쪽 | '
            f'{chunk["section"]} | '
            f'{len(chunk["content"])}자'
        )

    if args.extract_only:

        save_json(
            OUTPUT_DIR / "chunk_qa.json",
            {
                "source_sha256": source_sha256,
                "checks": checks,
                "status": "PASS"
            }
        )

        print("\n텍스트 추출 및 청크 검증 완료")
        print("임베딩·Vector DB 생성은 미실행")

        return

    # 임베딩 생성
    embeddings = create_embeddings(chunks)

    print("\n④ 임베딩 생성: PASS")

    print("임베딩 개수:", len(embeddings))
    print("벡터 차원:", len(embeddings[0]))

    # Vector DB 저장
    collection, collection_name = (
        save_vector_db(
            chunks,
            embeddings,
            source_sha256
        )
    )

    print("⑤ Vector DB 저장: PASS")

    # 저장된 데이터 재조회
    vector_checks = check_vector_db(
        collection,
        chunks,
        embeddings
    )

    checks.update(vector_checks)

    print("⑥ 저장 데이터 재조회 검사: PASS")

    index_info = {
        "executed_at": (
            datetime.now().astimezone().isoformat()
        ),
        "source": PDF_PATH.name,
        "source_sha256": source_sha256,
        "pages": len(pages),
        "chunks": len(chunks),
        "chunking_method": "section_based",
        "chunk_overlap": 0,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": len(embeddings[0]),
        "collection_name": collection_name,
        "vector_count": collection.count(),
        "checks": checks,
        "status": "PASS"
    }

    save_json(
        OUTPUT_DIR / "index_info.json",
        index_info
    )

    print("\n========== RAG 인덱스 생성 결과 ==========")

    print(json.dumps(
        index_info,
        ensure_ascii=False,
        indent=2
    ))

    print("\n전체 상태: PASS")
    print("저장 폴더:", OUTPUT_DIR)


if __name__ == "__main__":

    main()