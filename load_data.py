import pandas as pd
import hashlib
import json
from pathlib import Path
from datetime import datetime

# 원본 CSV 설정
file_path = Path("서울시 상권분석서비스(점포-상권)_2025년.csv")

expected_hash = (
    "afe3c49336e4c64e3e4066db1bb61034"
    "ab7c238916ff473a37d7667fbb4e1d68"
)

required_cols = [
    "stdr_yyqu_cd",
    "trdar_cd",
    "svc_induty_cd",
    "similr_induty_stor_co",
    "opbiz_stor_co",
    "clsbiz_stor_co"
]

def load_data(file_path):

    # 1. 파일 존재 확인
    if not file_path.is_file():
        raise FileNotFoundError(
            f"CSV 파일이 없습니다: {file_path}"
        )

    # 2. 원본 SHA-256 계산
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    file_hash = sha256.hexdigest()

    if file_hash != expected_hash:
        raise ValueError("원본 CSV 해시가 기준값과 다릅니다.")

    # 3. CSV 적재
    df_raw = pd.read_csv(
        file_path,
        encoding="cp949",
        dtype={
            "stdr_yyqu_cd": "string",
            "trdar_cd": "string",
            "svc_induty_cd": "string"
        },
        low_memory=False
    )

    # 4. 필수 열 확인
    missing_cols = [
        col for col in required_cols
        if col not in df_raw.columns
    ]

    if missing_cols:
        raise ValueError(
            f"필수 열 누락: {missing_cols}"
        )

    # 5. 적재 정보 생성
    load_info = {
        "file_name": file_path.name,
        "loaded_at": datetime.now().astimezone().isoformat(),
        "encoding": "cp949",
        "sha256": file_hash,
        "rows": len(df_raw),
        "columns": len(df_raw.columns),
        "status": "PASS"
    }

    return df_raw, load_info


# 프로그램 실행
if __name__ == "__main__":

    df_raw, load_info = load_data(file_path)

    print("원본 적재 결과")
    print(json.dumps(
        load_info,
        ensure_ascii=False,
        indent=4
    ))

    # 검사 기록 저장
    with open("load_info.json", "w", encoding="utf-8") as f:
        json.dump(
            load_info,
            f,
            ensure_ascii=False,
            indent=4
        )