import os
import json
from pathlib import Path
from typing import List

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

CHUNKS_PATH = "data/chunks.json"
INDEX_PATH = "data/faiss.index"
METADATA_PATH = "data/metadata.json"

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: str):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def split_text_by_length(text: str, max_chars: int = 2200, overlap: int = 250) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + max_chars, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end == text_len:
            break

        start = max(end - overlap, start + 1)

    return chunks


def split_long_chunk(chunk: dict, max_chars: int = 2200, overlap: int = 250) -> List[dict]:
    content = chunk.get("content", "")
    parts = split_text_by_length(content, max_chars=max_chars, overlap=overlap)

    if len(parts) == 1:
        new_chunk = dict(chunk)
        new_chunk["sub_id"] = 0
        new_chunk["sub_count"] = 1
        return [new_chunk]

    split_chunks = []
    for i, part in enumerate(parts):
        new_chunk = dict(chunk)
        new_chunk["content"] = part
        new_chunk["sub_id"] = i
        new_chunk["sub_count"] = len(parts)
        split_chunks.append(new_chunk)

    return split_chunks


def expand_chunks(chunks: List[dict]) -> List[dict]:
    expanded = []
    for chunk in chunks:
        expanded.extend(split_long_chunk(chunk))
    return expanded


def build_embedding_text(chunk: dict) -> str:
    section_type = chunk.get("section_type", "")
    article_no = chunk.get("article_no") or ""
    title = chunk.get("title", "")
    page = chunk.get("page", "")
    effective_date = chunk.get("effective_date", "")
    keywords = ", ".join(chunk.get("keywords", []))
    content = chunk.get("content", "")
    sub_id = chunk.get("sub_id", 0)
    sub_count = chunk.get("sub_count", 1)

    return (
        f"기관명: 동서대학교\n"
        f"문서유형: {section_type}\n"
        f"조문번호: {article_no}\n"
        f"제목: {title}\n"
        f"시행일: {effective_date}\n"
        f"페이지: {page}\n"
        f"분할조각: {sub_id + 1}/{sub_count}\n"
        f"키워드: {keywords}\n"
        f"본문:\n{content}"
    ).strip()


def get_embeddings(client: OpenAI, texts: List[str]) -> List[List[float]]:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 .env에 없습니다.")

    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(f"{CHUNKS_PATH} 파일이 없습니다. preprocess.py를 먼저 실행하세요.")

    client = OpenAI(api_key=api_key)

    original_chunks = load_json(CHUNKS_PATH)
    if not original_chunks:
        raise ValueError("chunks.json이 비어 있습니다.")

    print(f"원본 chunk 수: {len(original_chunks)}")

    expanded_chunks = expand_chunks(original_chunks)
    print(f"분할 후 chunk 수: {len(expanded_chunks)}")

    texts = [build_embedding_text(chunk) for chunk in expanded_chunks]

    embeddings = []
    batch_size = 20

    for i in tqdm(range(0, len(texts), batch_size), desc="임베딩 생성 중"):
        batch = texts[i:i + batch_size]
        batch_embeddings = get_embeddings(client, batch)
        embeddings.extend(batch_embeddings)

    vectors = np.array(embeddings, dtype="float32")

    faiss.normalize_L2(vectors)
    dimension = vectors.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    faiss.write_index(index, INDEX_PATH)
    save_json(expanded_chunks, METADATA_PATH)

    print(f"\n벡터 차원 수: {dimension}")
    print(f"저장된 벡터 수: {index.ntotal}")
    print(f"인덱스 저장 완료: {INDEX_PATH}")
    print(f"메타데이터 저장 완료: {METADATA_PATH}")


if __name__ == "__main__":
    main()