import re
import json
from pathlib import Path
from typing import Dict, List, Tuple

import fitz  # PyMuPDF

from keyword_rules import FLAT_KEYWORDS

PDF_PATH = "data/school_rules.pdf"
CHUNKS_PATH = "data/chunks.json"


def save_json(data, path):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def clean_page_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"학칙\s+2-1-1-\d+\s*", "", text)
    text = re.sub(r"2-1-1-\d+\s+제\d+장\s+\S+\s*", "", text)
    text = re.sub(r"2-1-1-\d+\s*", "", text)

    text = re.sub(r"\n{2,}", "\n", text).strip()
    return text


def extract_text_by_page(pdf_path: str) -> List[Dict]:
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {pdf_path}")

    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        text = page.get_text("text")
        text = clean_page_text(text)
        pages.append({"page": i + 1, "text": text})

    return pages


def infer_keywords(text: str, title: str = "") -> List[str]:
    base_text = f"{title} {text}"
    found = []

    for keyword in FLAT_KEYWORDS:
        if keyword in base_text:
            found.append(keyword)

    extra_keywords = [
        "시행일", "경과조치", "적용례", "별표", "별지",
        "입학정원", "모집정원", "학위", "융합연계전공"
    ]
    for keyword in extra_keywords:
        if keyword in base_text:
            found.append(keyword)

    return sorted(list(set(found)))


def build_full_text(pages: List[Dict]) -> str:
    parts = []
    for page in pages:
        parts.append(f"\n[[PAGE:{page['page']}]]\n{page['text']}")
    return "\n".join(parts)


def split_main_and_rest(full_text: str) -> Tuple[str, str]:
    m = re.search(r"부\s*칙", full_text)
    if not m:
        return full_text, ""
    start = m.start()
    return full_text[:start].strip(), full_text[start:].strip()


def split_articles(main_text: str) -> List[Dict]:
    article_pattern = re.compile(
        r"(?:(?<=\n)|(?<=\]\]\n))(제\s*\d+조(?:의\s*\d+)?\s*\([^)]+\))"
    )
    matches = list(article_pattern.finditer(main_text))
    if not matches:
        return []

    chunks = []
    last_known_page = 1

    for idx, match in enumerate(matches):
        start = match.start(1)
        end = matches[idx + 1].start(1) if idx + 1 < len(matches) else len(main_text)

        raw_chunk = main_text[start:end].strip()
        header = match.group(1)
        header_clean = re.sub(r"\s+", "", header)

        m = re.match(r"(제\d+조(?:의\d+)?)\(([^)]+)\)", header_clean)
        if m:
            article_no = m.group(1)
            title = m.group(2)
        else:
            article_no = header_clean
            title = ""

        page_matches = re.findall(r"\[\[PAGE:(\d+)\]\]", raw_chunk)
        if page_matches:
            page_no = int(page_matches[0])
            last_known_page = page_no
        else:
            page_no = last_known_page

        cleaned = re.sub(r"\[\[PAGE:\d+\]\]", "", raw_chunk).strip()
        cleaned = re.sub(r"\n제\s*\d+\s*장\s+[^\n]+", "\n", cleaned)
        cleaned = re.sub(r"\n<장명\s+개정[^>\n]*>", "\n", cleaned)
        cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()

        chunks.append({
            "section_type": "article",
            "article_no": article_no,
            "title": title,
            "page": page_no,
            "content": cleaned,
            "keywords": infer_keywords(cleaned, title),
        })

    return chunks


def split_addenda_and_appendices(rest_text: str) -> List[Dict]:
    if not rest_text:
        return []

    chunks = []
    last_known_page = 1

    appendix_pattern = re.compile(
        r"(\[\s*별표\s*\d+\s*\]|\(\s*별지서식\s*\d+\s*\))"
    )

    appendix_matches = list(appendix_pattern.finditer(rest_text))
    first_appendix_pos = appendix_matches[0].start(1) if appendix_matches else len(rest_text)

    addendum_text = rest_text[:first_appendix_pos].strip()
    appendix_text = rest_text[first_appendix_pos:].strip()

    addendum_pattern = re.compile(
        r"(?:(?<=\n)|(?<=\]\]\n))(부\s*칙(?:\s*<[^>\n]+>)?)"
    )

    if addendum_text:
        addendum_matches = list(addendum_pattern.finditer(addendum_text))

        if not addendum_matches:
            addendum_matches = [re.match(r".*", addendum_text)]

        for idx, match in enumerate(addendum_matches):
            if hasattr(match, "start"):
                start = match.start(1) if match.lastindex else match.start()
            else:
                start = 0

            if idx + 1 < len(addendum_matches):
                next_match = addendum_matches[idx + 1]
                if hasattr(next_match, "start"):
                    end = next_match.start(1) if next_match.lastindex else next_match.start()
                else:
                    end = len(addendum_text)
            else:
                end = len(addendum_text)

            raw_chunk = addendum_text[start:end].strip()
            if not raw_chunk:
                continue

            page_matches = re.findall(r"\[\[PAGE:(\d+)\]\]", raw_chunk)
            if page_matches:
                page_no = int(page_matches[0])
                last_known_page = page_no
            else:
                page_no = last_known_page

            cleaned = re.sub(r"\[\[PAGE:\d+\]\]", "", raw_chunk).strip()
            cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()

            effective_date = None
            date_match = re.search(
                r"(?:시행일|이\s*개정규정은|이\s*개정학칙은|이\s*변경학칙은|이\s*학칙은|이\s*규정은)[^0-9]*"
                r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일",
                cleaned
            )
            if date_match:
                yyyy, mm, dd = date_match.groups()
                effective_date = f"{yyyy}-{int(mm):02d}-{int(dd):02d}"

            title = "부칙"
            if effective_date:
                title = f"부칙 ({effective_date})"

            chunks.append({
                "section_type": "addendum",
                "article_no": None,
                "title": title,
                "effective_date": effective_date,
                "page": page_no,
                "content": cleaned,
                "keywords": infer_keywords(cleaned, title),
            })

    if appendix_text:
        appendix_matches = list(appendix_pattern.finditer(appendix_text))

        for idx, match in enumerate(appendix_matches):
            start = match.start(1)
            end = appendix_matches[idx + 1].start(1) if idx + 1 < len(appendix_matches) else len(appendix_text)

            raw_chunk = appendix_text[start:end].strip()
            page_matches = re.findall(r"\[\[PAGE:(\d+)\]\]", raw_chunk)
            if page_matches:
                page_no = int(page_matches[0])
                last_known_page = page_no
            else:
                page_no = last_known_page

            cleaned = re.sub(r"\[\[PAGE:\d+\]\]", "", raw_chunk).strip()
            cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()

            title_match = re.search(
                r"(\[\s*별표\s*\d+\s*\][^\n]*|\(\s*별지서식\s*\d+\s*\)[^\n]*)",
                cleaned
            )
            if title_match:
                title = re.sub(r"\s+", " ", title_match.group(1)).strip()
            else:
                first_line = cleaned.split("\n", 1)[0].strip()
                title = re.sub(r"\s+", " ", first_line)

            chunks.append({
                "section_type": "appendix",
                "article_no": None,
                "title": title,
                "page": page_no,
                "content": cleaned,
                "keywords": infer_keywords(cleaned, title),
            })

    return chunks


def assign_chunk_ids(chunks: List[Dict]) -> List[Dict]:
    for idx, chunk in enumerate(chunks):
        chunk["chunk_id"] = idx
    return chunks


def main():
    pages = extract_text_by_page(PDF_PATH)
    full_text = build_full_text(pages)
    main_text, rest_text = split_main_and_rest(full_text)

    article_chunks = split_articles(main_text)
    rest_chunks = split_addenda_and_appendices(rest_text)

    all_chunks = assign_chunk_ids(article_chunks + rest_chunks)
    save_json(all_chunks, CHUNKS_PATH)

    print(f"총 페이지 수: {len(pages)}")
    print(f"본문 조항 수: {len(article_chunks)}")
    print(f"부칙/별표/별지 수: {len(rest_chunks)}")
    print(f"총 chunk 수: {len(all_chunks)}")
    print(f"저장 완료: {CHUNKS_PATH}")


if __name__ == "__main__":
    main()