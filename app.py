import streamlit as st
from pathlib import Path
from rag_chatbot import RuleRAGChatbot

st.set_page_config(
    page_title="동서대학교 학칙 챗봇",
    page_icon="📘",
    layout="wide"
)

PAGE_IMAGE_DIR = Path("data/page_images")

st.markdown("""
<style>
.block-container {
    max-width: 980px;
    padding-top: 1.6rem;
    padding-bottom: 2rem;
}

html, body, [class*="css"] {
    font-family: "Pretendard", "Noto Sans KR", sans-serif;
}

.hero-box {
    background: linear-gradient(135deg, #0f172a, #1d4ed8);
    padding: 28px 30px;
    border-radius: 24px;
    color: white;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.18);
    margin-bottom: 24px;
}

.hero-title {
    font-size: 1.95rem;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero-desc {
    font-size: 1rem;
    line-height: 1.65;
    opacity: 0.95;
}

.section-label {
    font-size: 1rem;
    font-weight: 700;
    color: #cbd5e1;
    margin: 18px 0 10px 0;
}

.user-row {
    display: flex;
    justify-content: flex-end;
    margin: 14px 0 10px 0;
}

.bot-row {
    display: flex;
    justify-content: flex-start;
    margin: 10px 0 18px 0;
}

.user-bubble {
    max-width: 74%;
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white;
    padding: 14px 18px;
    border-radius: 18px 18px 4px 18px;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.18);
    line-height: 1.65;
    font-size: 0.98rem;
    font-weight: 600;
    word-break: keep-all;
}

.bot-bubble {
    max-width: 84%;
    background: #f8fafc;
    color: #0f172a;
    padding: 18px 20px;
    border-radius: 18px 18px 18px 4px;
    border: 1px solid #dbeafe;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.08);
    line-height: 1.8;
    font-size: 0.98rem;
    word-break: keep-all;
}

.keyword-badge {
    display: inline-block;
    padding: 6px 10px;
    border-radius: 999px;
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    font-size: 0.8rem;
    font-weight: 600;
    margin-right: 6px;
    margin-top: 6px;
}

.quick-btn-note {
    color: #94a3b8;
    font-size: 0.88rem;
    margin-bottom: 8px;
}

.note-text {
    color: #94a3b8;
    font-size: 0.9rem;
    text-align: center;
    margin-top: 22px;
}

.evidence-image-note {
    color: #94a3b8;
    font-size: 0.84rem;
    margin-top: 6px;
    margin-bottom: 8px;
}

div[data-testid="stTextInput"] input {
    border-radius: 16px !important;
    padding: 15px 16px !important;
    border: 1px solid #334155 !important;
    font-size: 1rem !important;
}

div.stButton > button {
    border-radius: 14px !important;
    font-weight: 700 !important;
}

div[data-testid="stExpander"] {
    border-radius: 16px !important;
    overflow: hidden;
    border: 1px solid #334155 !important;
    background: transparent !important;
}

div[data-testid="stExpander"] details summary {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_chatbot():
    return RuleRAGChatbot()

chatbot = load_chatbot()

if "example_query" not in st.session_state:
    st.session_state.example_query = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "last_keywords" not in st.session_state:
    st.session_state.last_keywords = []


def get_page_image_path(page):
    if not page:
        return None
    try:
        page_num = int(page)
    except (TypeError, ValueError):
        return None

    image_path = PAGE_IMAGE_DIR / f"page_{page_num}.png"
    return image_path if image_path.exists() else None


def should_show_image_first(item: dict) -> bool:
    section_type = item.get("section_type", "")
    title = item.get("title", "") or ""
    content = item.get("content", "") or ""

    appendix_like = section_type == "appendix"
    form_like = "별지서식" in title or "수료증" in title
    table_like = any(keyword in title for keyword in ["입학정원표", "학사학위수여표", "별표"])
    content_hint = any(keyword in content for keyword in ["수료증", "입학정원", "모집단위", "학위명"])

    return appendix_like or form_like or table_like or content_hint


st.markdown("""
<div class="hero-box">
    <div class="hero-title">📘 동서대학교 학칙 RAG 챗봇</div>
    <div class="hero-desc">
        동서대학교 학칙 문서를 기반으로 검색해
        질문에 맞는 근거 중심 답변을 제공합니다.
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# 1) 대화 영역 먼저
# -----------------------------
if st.session_state.chat_history:
    st.markdown('<div class="section-label">대화</div>', unsafe_allow_html=True)

    current = st.session_state.chat_history[-1]

    st.markdown(
        f'<div class="user-row"><div class="user-bubble">{current["question"]}</div></div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="bot-row"><div class="bot-bubble">{current["answer"]}</div></div>',
        unsafe_allow_html=True
    )

    if st.session_state.last_keywords:
        badges = "".join(
            [f'<span class="keyword-badge">{kw}</span>' for kw in st.session_state.last_keywords]
        )
        st.markdown(badges, unsafe_allow_html=True)

# -----------------------------
# 2) 근거 문서는 있을 때만 표시
# -----------------------------
if st.session_state.last_sources:
    st.markdown('<div class="section-label">근거 문서</div>', unsafe_allow_html=True)

    for idx, item in enumerate(st.session_state.last_sources, start=1):
        section_type = item.get("section_type", "")
        article_no = item.get("article_no") or "-"
        title = item.get("title", "")
        page = item.get("page", "")
        keywords = item.get("keywords", [])
        content = item.get("content", "")
        effective_date = item.get("effective_date", "")

        label = f"{idx}. {article_no} | {title} | page {page}"

        with st.expander(label):
            meta = [
                f"문서유형: {section_type}",
                f"조문번호: {article_no}",
                f"제목: {title}",
                f"페이지: {page}",
            ]
            if effective_date:
                meta.append(f"시행일: {effective_date}")

            st.write(" / ".join(meta))

            image_path = get_page_image_path(page)
            image_first = should_show_image_first(item)

            if image_first and image_path:
                st.image(
                    str(image_path),
                    caption=f"문서 원본 페이지 이미지 (page {page})",
                    use_column_width=True
                )
                st.markdown(
                    '<div class="evidence-image-note">표나 서식은 텍스트보다 원본 페이지 이미지로 보는 것이 더 자연스럽습니다.</div>',
                    unsafe_allow_html=True
                )

                show_text = st.checkbox("텍스트로도 보기", key=f"show_text_{idx}")
                if show_text:
                    if keywords:
                        st.caption(f"키워드: {', '.join(keywords)}")
                    st.write(content)
                 
            else:
                if keywords:
                    st.caption(f"키워드: {', '.join(keywords)}")
                st.write(content)

# -----------------------------
# 3) 입력창은 맨 아래
# -----------------------------
st.markdown('<div class="section-label">질문 입력</div>', unsafe_allow_html=True)

user_query = st.text_input(
    "질문 입력",
    value=st.session_state.example_query,
    placeholder="예: 휴학은 몇 학기까지 가능한가요?",
    label_visibility="collapsed"
)

search_button = st.button("질문하기", type="primary", use_container_width=True)

if search_button:
    if not user_query.strip():
        st.warning("질문을 입력해주세요.")
    else:
        with st.spinner("학칙을 검색하고 답변을 생성하는 중입니다..."):
            answer, search_results, query_keywords, preferred_types = chatbot.ask(user_query, top_k=5)

        st.session_state.chat_history.append({
            "question": user_query,
            "answer": answer
        })
        st.session_state.last_sources = search_results
        st.session_state.last_keywords = query_keywords
        st.session_state.example_query = ""
        st.rerun()

# -----------------------------
# 4) 자주 묻는 질문
# -----------------------------
st.markdown('<div class="section-label">자주 묻는 질문</div>', unsafe_allow_html=True)
st.markdown('<div class="quick-btn-note">버튼을 누르면 질문 입력칸에 자동으로 채워집니다.</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    if st.button("휴학", use_container_width=True):
        st.session_state.example_query = "휴학은 몇 학기까지 가능한가요?"
        st.rerun()

with col2:
    if st.button("제적", use_container_width=True):
        st.session_state.example_query = "제적은 어떤 경우 되나요?"
        st.rerun()

with col3:
    if st.button("등록금 반환", use_container_width=True):
        st.session_state.example_query = "등록금 반환 기준은 어떻게 되나요?"
        st.rerun()

with col4:
    if st.button("입학정원표", use_container_width=True):
        st.session_state.example_query = "입학정원표는 어디에 있나요?"
        st.rerun()

st.markdown(
    '<div class="note-text">이 챗봇은 동서대학교 학칙 문서 전용입니다.</div>',
    unsafe_allow_html=True
)