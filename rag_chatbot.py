import os
import re
import json
from collections import defaultdict
from typing import Dict, List, Tuple

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from keyword_rules import KEYWORD_MAP

load_dotenv()

INDEX_PATH = "data/faiss.index"
METADATA_PATH = "data/metadata.json"

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class RuleRAGChatbot:
    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY가 없습니다. .env를 확인하세요.")

        if not os.path.exists(INDEX_PATH):
            raise FileNotFoundError(f"{INDEX_PATH} 파일이 없습니다. build_index.py를 먼저 실행하세요.")

        if not os.path.exists(METADATA_PATH):
            raise FileNotFoundError(f"{METADATA_PATH} 파일이 없습니다. build_index.py를 먼저 실행하세요.")

        self.client = OpenAI(api_key=api_key)
        self.index = faiss.read_index(INDEX_PATH)
        self.metadata = load_json(METADATA_PATH)

    # -----------------------------
    # 1) 질문 정규화 / 확장
    # -----------------------------
    def normalize_query(self, query: str) -> str:
        q = query.strip().lower()

        q = re.sub(r"[?!.~,]+", " ", q)
        q = re.sub(r"\s+", " ", q).strip()

        replacements = {
            "몇학기": "몇 학기",
            "몇학점": "몇 학점",
            "가능할까요": "가능",
            "가능한가요": "가능",
            "될까요": "기준",
            "되나요": "기준",
            "어떻게 돼": "기준",
            "어떻게 되나요": "기준",
            "최대 몇 학기": "최대 학기",
            "몇 학기까지": "학기 한도",
            "어떻게 생겼어": "양식",
            "어떻게 생겼나요": "양식",
            "보여줘": "양식",
            "보여 줄래": "양식",
        }

        for old, new in replacements.items():
            q = q.replace(old, new)

        return q

    def expand_query_for_search(self, query: str) -> str:
        q = self.normalize_query(query)
        extras = []

        if "휴학" in q:
            extras.extend(["일반휴학", "휴학", "학기 한도"])
        if "복학" in q:
            extras.extend(["복학"])
        if "제적" in q:
            extras.extend(["제적"])
        if "등록금" in q:
            extras.extend(["등록금", "반환"])
        if "졸업" in q:
            extras.extend(["졸업", "학점"])
        if "수료증" in q:
            extras.extend(["수료증", "별지서식", "서식", "수료"])
        if "학위증" in q:
            extras.extend(["학위증", "별지서식", "서식", "학위"])
        if "별지서식" in q:
            extras.extend(["별지서식", "서식"])
        if any(word in q for word in ["정원", "모집", "학과", "학부", "전공"]):
            extras.extend(["입학정원표", "모집정원", "별표"])

        expanded = q
        if extras:
            expanded += " " + " ".join(sorted(set(extras)))

        return expanded.strip()

    # -----------------------------
    # 2) 학교명 가드레일
    # -----------------------------
    def detect_institution_mismatch(self, query: str):
        """
        동서대학교 전용 챗봇용 기관명 가드레일
        - 동서대학교 / 동서대 / DSU: 허용
        - 우리학교 / 울학교 / 우리대학 / 본교: 허용
        - 다른 대학명이 명시되면 차단
        """
        allowed_names = {"동서대학교", "동서대", "DSU"}
        allowed_generic_refs = {
            "우리학교", "우리 학교",
            "울학교", "울 학교",
            "우리대학", "우리 대학",
            "본교"
        }

        if any(name in query for name in allowed_names):
            return None

        if any(ref in query for ref in allowed_generic_refs):
            return None

        # 1) 'OO대학교' 형태는 그대로 탐지
        university_matches = re.findall(r"([가-힣A-Za-z0-9]+대학교)", query)

        # 2) 'OO대' 약칭은 너무 넓게 잡으면 '최대' 같은 일반 단어가 걸리므로 예외 처리
        short_univ_matches = re.findall(r"\b([가-힣A-Za-z0-9]{2,10}대)\b", query)

        stopwords = {
            "최대", "상대", "절대", "반대", "세대", "시대", "근대", "현대",
            "증대", "확대", "축대", "기대", "교대", "막대"
        }

        candidates = []

        for school in university_matches:
            candidates.append(school.replace(" ", "").strip())

        for school in short_univ_matches:
            school = school.replace(" ", "").strip()
            if school not in stopwords:
                candidates.append(school)

        candidates = sorted(set(candidates), key=len, reverse=True)

        for school in candidates:
            if school not in allowed_names and not school.startswith("동서대"):
                return school

        return None
    # -----------------------------
    # 3) 질문 범위 분류
    # -----------------------------
    def classify_query_scope_rule(self, query: str) -> str:
        query = self.normalize_query(query)

        general_keywords = [
            "안녕", "하이", "반가워", "ㅎㅇ",
            "배고파", "졸려", "피곤해", "심심해",
            "고마워", "감사", "잘자", "좋은 아침",
            "뭐해", "뭐하니", "기분", "힘들어", "우울",
            "재밌는", "농담", "소개", "누구야", "이름이 뭐야"
        ]

        if any(keyword in query for keyword in general_keywords):
            return "general"

        rule_keywords = [
            "학칙", "규정", "규칙", "조문",
            "휴학", "복학", "제적", "자퇴",
            "등록", "등록금", "반환",
            "수강", "수강신청", "수강변경",
            "학점", "졸업", "수료", "학위",
            "시험", "성적", "장학",
            "입학", "편입", "재입학", "전과",
            "별표", "별지", "별지서식", "서식",
            "시행일", "경과조치", "적용례",
            "우리학교", "우리 학교", "우리대학", "우리 대학", "본교",
            "동서대학교", "동서대",
            "모집", "정원", "모집정원", "입학정원",
            "학과", "학부", "전공", "융합전공", "연계전공",
            "인원", "선발", "정시", "수시",
            "학사", "교과", "이수",
            "수료증", "학위증", "증명서"
        ]

        if any(keyword in query for keyword in rule_keywords):
            return "rule"

        rule_patterns = [
            r"[가-힣A-Za-z0-9]+학과",
            r"[가-힣A-Za-z0-9]+학부",
            r"[가-힣A-Za-z0-9]+전공",
            r"\d+\s*학점",
            r"\d+\s*학기",
            r"\d+\s*명"
        ]

        for pattern in rule_patterns:
            if re.search(pattern, query):
                return "rule"

        if len(query) <= 6:
            return "general"

        return "unknown"

    def classify_query_scope_with_llm(self, query: str) -> str:
        system_prompt = (
            "너는 동서대학교 학칙 챗봇의 질문 분류기이다. "
            "사용자 질문을 아래 3가지 중 하나로만 분류하라.\n"
            "1. rule: 동서대학교 학칙/학사 규정/조문/부칙/별표/별지서식 관련 질문\n"
            "2. general: 일반 대화, 인사, 감정 표현, 잡담, 학칙과 무관한 질문\n"
            "3. unknown: 학교 관련인지 애매하거나 질문이 너무 모호한 경우\n\n"
            "반드시 rule, general, unknown 중 하나만 출력하라."
        )

        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"질문: {query}"},
            ],
            temperature=0
        )

        result = response.choices[0].message.content.strip().lower()

        if "rule" in result:
            return "rule"
        if "general" in result:
            return "general"
        return "unknown"

    def classify_query_scope(self, query: str) -> str:
        first = self.classify_query_scope_rule(query)
        if first in ["rule", "general"]:
            return first
        return self.classify_query_scope_with_llm(query)

    # -----------------------------
    # 4) 검색 보조
    # -----------------------------
    def extract_query_keywords(self, query: str) -> List[str]:
        query = self.normalize_query(query)
        found = []

        for category, keywords in KEYWORD_MAP.items():
            if category in query:
                found.append(category)
            for keyword in keywords:
                if keyword in query:
                    found.append(keyword)

        extra_keywords = [
            "시행일", "경과조치", "적용례",
            "별표", "별지", "별지서식", "서식",
            "입학정원", "모집정원", "정원", "모집",
            "학위", "학위명", "학위증",
            "수료", "수료증",
            "증명서",
            "학사경고",
            "휴학", "복학", "제적",
            "수강", "수강신청", "수강변경",
            "등록", "등록금", "반환",
            "졸업", "졸업학점", "졸업종합시험",
            "학점", "이수학점", "수료학점",
            "학과", "학부", "전공", "인원", "선발"
        ]

        for keyword in extra_keywords:
            if keyword in query:
                found.append(keyword)

        return sorted(set(found))

    def infer_section_type_priority(self, query: str) -> List[str]:
        query = self.normalize_query(query)

        if any(word in query for word in ["시행일", "경과조치", "적용례", "언제부터", "언제 시행"]):
            return ["addendum", "article", "appendix"]

        if any(word in query for word in [
            "별표", "별지", "별지서식", "서식",
            "입학정원", "모집정원", "정원", "모집",
            "학위명", "학위증", "수료증", "증명서",
            "학과", "학부", "전공", "인원"
        ]):
            return ["appendix", "article", "addendum"]

        return ["article", "addendum", "appendix"]

    def embed_query(self, query: str) -> np.ndarray:
        search_query = self.expand_query_for_search(query)

        response = self.client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[search_query]
        )
        vector = np.array(response.data[0].embedding, dtype="float32").reshape(1, -1)
        faiss.normalize_L2(vector)
        return vector

    def score_candidate(
        self,
        item: Dict,
        query: str,
        query_keywords: List[str],
        preferred_types: List[str]
    ) -> float:
        query = self.normalize_query(query)
        score = 0.0

        item_keywords = item.get("keywords", [])
        content = item.get("content", "")
        title = item.get("title", "")
        section_type = item.get("section_type", "")

        if section_type == preferred_types[0]:
            score += 8.0
        elif len(preferred_types) > 1 and section_type == preferred_types[1]:
            score += 3.0
        else:
            score -= 2.0

        for kw in query_keywords:
            if kw in item_keywords:
                score += 4.0
            elif kw in title:
                score += 3.0
            elif kw in content:
                score += 1.5

        # 휴학 질문 보정 강화
        if "휴학" in query and "일반휴학" in title:
            score += 4.0
        if "휴학" in query and "휴학" in title:
            score += 2.0
        if "학기 한도" in query and ("일반휴학" in title or "휴학" in content):
            score += 3.0
        if "최대 학기" in query and ("일반휴학" in title or "휴학" in content):
            score += 3.0

        if "복학" in query and "복학" in title:
            score += 2.0
        if "제적" in query and "제적" in title:
            score += 2.0
        if "등록금" in query and "등록금" in title:
            score += 2.0
        if "졸업" in query and "졸업" in title:
            score += 2.0
        if "학점" in query and "학점" in title:
            score += 2.0
        if ("입학정원" in query or "모집정원" in query or "정원" in query) and "입학정원표" in title:
            score += 4.0

        # 별지서식 직접 보정
        if "수료증" in query and "수료증" in title:
            score += 6.0
        if "학위증" in query and "학위증" in title:
            score += 6.0
        if "별지서식" in query and "별지서식" in title:
            score += 5.0
        if "증명서" in query and ("수료증" in title or "학위증" in title):
            score += 4.0

        if "수료증" in query and "수료증" in content:
            score += 3.0
        if "학위증" in query and "학위증" in content:
            score += 3.0

        return score

    def deduplicate_results(self, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        grouped = defaultdict(list)
        for item in candidates:
            grouped[item["chunk_id"]].append(item)

        merged = []
        for chunk_id, items in grouped.items():
            best_item = sorted(items, key=lambda x: x["final_score"], reverse=True)[0].copy()
            items_sorted = sorted(items, key=lambda x: x.get("sub_id", 0))
            merged_content = "\n".join([x["content"] for x in items_sorted])

            best_item["content"] = merged_content
            best_item["matched_sub_count"] = len(items_sorted)
            merged.append(best_item)

        merged = sorted(merged, key=lambda x: x["final_score"], reverse=True)
        return merged[:top_k]

    def search(self, query: str, top_k: int = 5) -> Tuple[List[Dict], List[str], List[str]]:
        query_keywords = self.extract_query_keywords(query)
        preferred_types = self.infer_section_type_priority(query)

        query_vector = self.embed_query(query)

        search_k = min(max(top_k * 10, 40), len(self.metadata))
        scores, indices = self.index.search(query_vector, search_k)

        candidates = []
        for idx, sim in zip(indices[0], scores[0]):
            if idx == -1:
                continue

            item = self.metadata[idx].copy()
            vector_score = float(sim)
            keyword_score = self.score_candidate(item, query, query_keywords, preferred_types)
            final_score = vector_score * 10.0 + keyword_score

            item["vector_score"] = vector_score
            item["keyword_score"] = keyword_score
            item["final_score"] = final_score
            candidates.append(item)

        candidates = sorted(candidates, key=lambda x: x["final_score"], reverse=True)
        final_results = self.deduplicate_results(candidates, top_k=top_k)

        return final_results, query_keywords, preferred_types

    # -----------------------------
    # 5) 답변 생성
    # -----------------------------
    def build_context(self, search_results: List[Dict], max_items: int = 3) -> str:
        context_parts = []

        for item in search_results[:max_items]:
            section_type = item.get("section_type", "")
            article_no = item.get("article_no") or "-"
            title = item.get("title", "")
            page = item.get("page", "")
            effective_date = item.get("effective_date", "")
            content = item.get("content", "")

            context_parts.append(
                f"[기관명: 동서대학교 | 문서유형: {section_type} | 조문번호: {article_no} | 제목: {title} | 페이지: {page} | 시행일: {effective_date}]\n"
                f"{content}\n"
            )

        return "\n".join(context_parts)

    def generate_answer(self, query: str, search_results: List[Dict]) -> str:
        context = self.build_context(search_results, max_items=3)

        system_prompt = (
            "너는 동서대학교 학칙 검색 도우미이다. "
            "현재 제공된 문서는 동서대학교 학칙 1개 문서에 대한 본문, 부칙, 별표, 별지뿐이다. "
            "질문에 '우리학교', '우리대학', '울학교', '본교' 같은 표현이 있으면 동서대학교를 의미하는 것으로 간주한다. "
            "반드시 제공된 근거만 사용해서 답변해야 한다. "
            "문서에 없는 내용을 추측하지 마라. "
            "질문에 직접 관련된 내용만 간단하고 자연스럽게 답변하라.\n\n"
            "답변 형식:\n"
            "1. 핵심 답변\n"
            "2. 관련 근거\n"
            "3. 참고사항\n"
        )

        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"질문:\n{query}\n\n검색된 근거 문서:\n{context}\n\n위 근거만 사용해서 답변해줘."},
            ],
            temperature=0.2,
        )

        return response.choices[0].message.content

    # -----------------------------
    # 6) 일반 대화 응답
    # -----------------------------
    def generate_general_response(self, query: str) -> str:
        q = query.strip()

        if any(word in q for word in ["안녕", "하이", "반가워", "ㅎㅇ"]):
            return (
                "안녕하세요. 저는 동서대학교 학칙 전용 챗봇이에요.\n\n"
                "휴학, 복학, 제적, 등록금, 졸업, 학점, 모집 정원, 수료증, 학위증 같은 질문을 주시면 더 정확하게 도와드릴 수 있어요."
            )

        if any(word in q for word in ["고마워", "감사"]):
            return (
                "천만에요. 동서대학교 학칙 관련해서 궁금한 점이 있으면 바로 이어서 물어보세요.\n\n"
                "예를 들면 휴학, 등록금 반환, 졸업 학점, 수료증, 학위증 같은 질문이 좋아요."
            )

        if any(word in q for word in ["배고파", "졸려", "피곤해", "심심해", "우울", "힘들어"]):
            return (
                "지금은 간식을 챙겨드리진 못하지만, 동서대학교 학칙 질문은 꽤 든든하게 답해드릴 수 있어요.\n\n"
                "휴학, 제적, 수강, 졸업, 모집 정원, 수료증, 학위증 같은 내용이 궁금하면 말씀해주세요."
            )

        if any(word in q for word in ["누구야", "소개", "이름이 뭐야"]):
            return (
                "저는 동서대학교 학칙 검색 도우미예요.\n\n"
                "동서대학교 학칙 문서를 바탕으로 휴학, 복학, 제적, 등록금, 학점, 모집 정원, 수료증, 학위증 같은 질문에 답해드릴 수 있어요."
            )

        return (
            "저는 동서대학교 학칙 전용 챗봇이에요.\n\n"
            "가장 잘하는 건 학칙 관련 질문이에요. 예를 들면 휴학, 복학, 제적, 등록금 반환, 졸업 학점, 모집 정원, 수료증, 학위증처럼 질문해주시면 정확하게 도와드릴게요."
        )

    def generate_unknown_response(self) -> str:
        return (
            "질문 의도는 이해했는데, 학칙 관련 내용인지 조금만 더 구체적으로 적어주면 더 정확하게 도와드릴 수 있어요.\n\n"
            "예를 들면\n"
            "- 휴학은 최대 몇 학기까지 가능한가요?\n"
            "- 등록금 반환 기준은 어떻게 되나요?\n"
            "- 디지털콘텐츠학과 모집 정원은 몇 명인가요?\n"
            "- 수료증은 어떻게 생겼나요?\n"
            "- 학위증 양식은 어떻게 생겼나요?\n"
            "처럼 물어보면 바로 찾아드릴게요."
        )

    # -----------------------------
    # 7) 메인 처리
    # -----------------------------
    def ask(self, query: str, top_k: int = 5):
        mismatch_school = self.detect_institution_mismatch(query)

        if mismatch_school:
            answer = (
                f"현재 이 챗봇은 동서대학교 학칙 문서만 기반으로 검색하도록 구성되어 있어요.\n\n"
                f"질문에는 '{mismatch_school}'가 포함되어 있지만, 현재 인덱스에는 해당 학교의 규정 문서가 없습니다.\n\n"
                f"동서대학교 학칙 관련 질문이라면 이어서 도와드릴게요."
            )
            return answer, [], [], []

        scope = self.classify_query_scope(query)

        if scope == "general":
            return self.generate_general_response(query), [], [], []

        if scope == "unknown":
            return self.generate_unknown_response(), [], [], []

        search_results, query_keywords, preferred_types = self.search(query, top_k=top_k)
        answer = self.generate_answer(query, search_results)
        return answer, search_results, query_keywords, preferred_types


if __name__ == "__main__":
    print("rag_chatbot.py 실행 시작")
    chatbot = RuleRAGChatbot()
    print("챗봇 로딩 완료")

    while True:
        user_query = input("\n질문을 입력하세요 (종료: exit): ").strip()
        if user_query.lower() == "exit":
            print("종료합니다.")
            break

        answer, search_results, query_keywords, preferred_types = chatbot.ask(user_query, top_k=5)

        print("\n[추출 키워드]")
        print(query_keywords)

        print("\n[우선 탐색 section_type]")
        print(preferred_types)

        print("\n[답변]")
        print(answer)

        print("\n[검색 결과]")
        if not search_results:
            print("- 검색 결과 없음")
        else:
            for item in search_results:
                print(
                    f"- {item.get('section_type')} | "
                    f"{item.get('article_no')} | "
                    f"{item.get('title')} | "
                    f"page={item.get('page')} | "
                    f"vector={item.get('vector_score'):.4f} | "
                    f"keyword={item.get('keyword_score'):.2f} | "
                    f"final={item.get('final_score'):.2f}"
                )