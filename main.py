import os
import uuid
import json
import hashlib
from pathlib import Path
from datetime import date
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# --- LangChain & deps ---
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

############################################
# App Config
############################################
st.set_page_config(page_title="연애 히스토리 코치 - MVP", page_icon="💘", layout="wide")

st.title("💘 연애 히스토리 코치 (MVP)")
st.caption("저장 시 요약 → 3개 이상 전체 분석 → 요약 기반 대화 · 사이드바에서 OpenAI 키 등록 · 로컬 파일 영속화")

############################################
# Local 'Virtual DB' (JSONL)
############################################
DATA_DIR = Path(".love_diary_data")
DB_FILE = DATA_DIR / "entries.jsonl"   # one JSON per line: {id,date,text,summary}
DATA_DIR.mkdir(parents=True, exist_ok=True)

@st.cache_data(show_spinner=False)
def load_entries_from_file(db_path: Path):
    entries = []
    if db_path.exists():
        with db_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries

def append_entry_to_file(db_path: Path, entry: dict):
    with db_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

############################################
# Sidebar: Model / Mode / API Key
############################################
model_name = st.sidebar.selectbox("LLM 모델", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
mode = st.sidebar.radio("조언 모드", ["다정한 참견", "이성적 분석"], index=0)

if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")

with st.sidebar:
    st.markdown("### 🔐 OpenAI API Key")
    input_key = st.text_input("API 키 입력", value="", type="password", help="세션에만 저장됩니다.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("적용"):
            if input_key.strip():
                st.session_state.api_key = input_key.strip()
                st.success("API 키가 세션에 적용되었습니다.")
            else:
                st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")
                if st.session_state.api_key:
                    st.info("입력값이 없어 .env 키로 설정했습니다.")
                else:
                    st.warning("키가 비어 있습니다. 일부 기능이 비활성화됩니다.")
    with c2:
        if st.button("키 지우기"):
            st.session_state.api_key = ""
            st.info("세션의 API 키를 제거했습니다.")

    if st.button("💬 채팅 초기화"):
        st.session_state.pop("chat_history", None)

api_key = st.session_state.api_key

############################################
# Cached resources to avoid repeated API calls
############################################
@st.cache_resource(show_spinner=False)
def get_llm(model_name: str, api_key: str):
    return ChatOpenAI(model=model_name, temperature=0.4, openai_api_key=api_key)

@st.cache_resource(show_spinner=False)
def get_embeddings(api_key: str):
    return OpenAIEmbeddings(openai_api_key=api_key)

############################################
# Load entries from file into session
############################################
if "entries" not in st.session_state:
    st.session_state.entries = load_entries_from_file(DB_FILE)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

############################################
# Prompt templates
############################################
ENTRY_SUM_TMPL = PromptTemplate.from_template(
    """
    아래 일기의 핵심을 구조화 요약하세요. 각 항목은 1~2줄.
    - 사건:
    - 감정:
    - 니즈/경계:
    - 주의 신호(있으면):
    일기:
    {text}
    날짜: {date}
    """
)

PATTERN_TMPL = PromptTemplate.from_template(
    """
    당신은 연애 패턴을 진단하는 분석가입니다. 아래는 여러 날의 '요약' 목록입니다.
    이 요약들만을 근거로 최종 리포트를 작성하세요.

    ## 반복 패턴
    - 
    ## 강점
    - 
    ## 리스크/주의 신호
    - 
    ## 나의 욕구 & 경계선(초안)
    - 
    ## 나와 맞는 사람(초안)
    - 
    ## 다음 7일 실험 플랜(측정 가능한 행동 3개)
    1. 
    2. 
    3. 

    요약 목록:
    {summaries}
    """
)

CHAT_TMPL_NICE = PromptTemplate.from_template(
    """
    당신은 공감적이고 따뜻한 연애 코치입니다. 아래 '요약 컨텍스트'를 참고해 사용자의 메시지에 답하세요.
    - 과한 추정 금지, 모르겠으면 물어보기
    - 이모지 1~2개까지 허용, 5문장 이내 권장
    요약 컨텍스트:\n{context}\n\n사용자: {message}\n코치:
    """
)

CHAT_TMPL_ANALYTIC = PromptTemplate.from_template(
    """
    당신은 분석적인 관계 컨설턴트입니다. 아래 '요약 컨텍스트'를 근거로 답하세요.
    - 1) 관찰 2) 가설 3) 다음 행동(측정 기준 포함)을 간결한 불릿으로
    - 모르면 모른다고 말하고 필요한 정보를 질문
    요약 컨텍스트:\n{context}\n\n사용자: {message}\n컨설턴트:
    """
)

############################################
# Helpers with caching
############################################
def summaries_payload(entries):
    return [(e["id"], e["date"], e["summary"]) for e in entries]

def payload_digest(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()

@st.cache_resource(show_spinner=False)
def cached_retriever(payload, _digest: str, api_key: str):
    if not api_key:
        return None
    docs = [Document(page_content=s, metadata={"id": i, "date": d}) for (i, d, s) in payload]
    vs = FAISS.from_documents(docs, get_embeddings(api_key))
    return vs.as_retriever(search_kwargs={"k": 4})

def build_retriever(entries, api_key: str):
    if not entries:
        return None
    payload = summaries_payload(entries)
    dg = payload_digest(payload)
    return cached_retriever(payload, dg, api_key)

@st.cache_data(show_spinner=False)
def cached_pattern_report(summaries_text: str, _digest: str, model_name: str, api_key: str):
    if not api_key:
        return "(API 키가 없어 리포트를 생성할 수 없습니다.)"
    llm = get_llm(model_name, api_key)
    return (PATTERN_TMPL | llm | StrOutputParser()).invoke({"summaries": summaries_text})

def compute_pattern_report(entries, model_name: str, api_key: str):
    if len(entries) < 3:
        return None
    payload = summaries_payload(entries)
    dg = payload_digest(payload)
    summaries_text = "\n\n".join([s for (_id, _date, s) in payload])
    return cached_pattern_report(summaries_text, dg, model_name, api_key)

############################################
# 1) 새 일기 작성 & 저장 (요약 + 로컬 DB append)
############################################
st.subheader("📝 새 일기 작성")
colA, colB = st.columns([1, 3])
with colA:
    input_date = st.date_input("날짜", value=date.today())
with colB:
    input_text = st.text_area("내용", height=160, placeholder="오늘 있었던 일과 감정, 니즈, 경계를 자유롭게 적어주세요")

if st.button("💾 저장"):
    if not input_text.strip():
        st.error("내용을 입력해주세요.")
    elif not api_key:
        st.error("OpenAI API 키가 필요합니다. 사이드바에서 키를 등록해 주세요.")
    else:
        with st.spinner("요약 생성 중…"):
            llm = get_llm(model_name, api_key)
            summary = (ENTRY_SUM_TMPL | llm | StrOutputParser()).invoke({"text": input_text.strip(), "date": str(input_date)})
        entry = {
            "id": str(uuid.uuid4())[:8],
            "date": str(input_date),
            "text": input_text.strip(),
            "summary": summary,
        }
        st.session_state.entries.append(entry)
        append_entry_to_file(DB_FILE, entry)  # <-- 로컬 파일에 영속화
        st.success(f"저장 완료! (로컬: {DB_FILE})")

############################################
# 2) 저장 목록 & 전체 분석
############################################
entries = st.session_state.entries
retriever = build_retriever(entries, api_key)

st.subheader("📚 저장된 기록")
if not entries:
    st.info("아직 저장된 일기가 없어요.")
else:
    for e in reversed(entries):
        with st.expander(f"{e['date']} · #{e['id']}"):
            st.markdown("**원문**\n\n" + e["text"])
            st.markdown("---")
            st.markdown("**요약**\n\n" + e["summary"])

# 내보내기/초기화 유틸
colx, coly = st.columns(2)
with colx:
    if DB_FILE.exists():
        with DB_FILE.open("r", encoding="utf-8") as f:
            st.download_button("entries.jsonl 다운로드", data=f.read(), file_name="entries.jsonl")
    else:
        st.caption("아직 로컬 파일이 없습니다.")
with coly:
    if st.button("⚠️ 전체 삭제(로컬 + 세션)"):
        st.session_state.entries = []
        try:
            if DB_FILE.exists():
                DB_FILE.unlink()
        except Exception:
            pass
        st.success("모든 기록을 삭제했습니다.")

st.subheader("📙 패턴 리포트 (요약 기반)")
report = compute_pattern_report(entries, model_name, api_key)
if report:
    st.markdown(report)
else:
    st.caption("요약이 3개 이상 쌓이면 전체 분석을 제공합니다.")

############################################
# 3) 대화 코치 (요약으로 RAG)
############################################
st.subheader("💬 대화 코치")
if not st.session_state.chat_history:
    if mode == "다정한 참견":
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": (
                "dd님 오늘은 어떤 고민이 있으세요? 🧡\n"
                "원하시면 [다정한 참견] 모드로, 최근 상황이나 감정을 편하게 말해보셔도 좋아요 :)"
            ),
        })
    else:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": (
                "반갑습니다. [이성적 분석] 모드입니다. 현재 상황을 간단히 설명해 주세요.\n"
                "예: 연락 빈도, 최근 갈등, 이별 통보/통보받음 여부 등."
            ),
        })

for m in st.session_state.chat_history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_msg = st.chat_input("메시지를 입력하세요…")
if user_msg:
    st.session_state.chat_history.append({"role": "user", "content": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    context = ""
    if retriever:
        docs = retriever.get_relevant_documents(user_msg)
        context = "\n\n".join([f"[{d.metadata.get('date')}]\n{d.page_content}" for d in docs])

    if not api_key:
        resp = "(API 키가 없어 답변을 생성할 수 없습니다. 사이드바에서 키를 등록해 주세요.)"
    else:
        llm = get_llm(model_name, api_key)
        if mode == "다정한 참견":
            resp = (CHAT_TMPL_NICE | llm | StrOutputParser()).invoke({"context": context, "message": user_msg})
        else:
            resp = (CHAT_TMPL_ANALYTIC | llm | StrOutputParser()).invoke({"context": context, "message": user_msg})

    st.session_state.chat_history.append({"role": "assistant", "content": resp})
    with st.chat_message("assistant"):
        st.markdown(resp)

st.sidebar.markdown("---")
st.sidebar.caption("Made with Streamlit × LangChain · MVP")
