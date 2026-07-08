"""멀티유저/멀티세션 RAG 챗봇 — Supabase 사용자·세션·벡터 저장."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import secrets
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
LOG_DIR = REPO_ROOT / "logs"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBED_BATCH_SIZE = 10
CHAT_MEMORY_LIMIT = 50
PBKDF2_ITERATIONS = 100_000

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""

STYLE_CSS = """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
"""


# ---------------------------------------------------------------------------
# Config & logging
# ---------------------------------------------------------------------------
def get_config_value(key: str) -> str:
    """Load a config value from st.secrets first, then os.environ."""
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(key, "").strip()


def _setup_logging() -> logging.Logger:
    """Configure logging with writable-path fallback for Streamlit Cloud."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    candidates = [
        LOG_DIR,
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    for log_dir in candidates:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            probe = log_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            fh = logging.FileHandler(log_dir / log_name, encoding="utf-8")
            fh.setLevel(logging.WARNING)
            fh.setFormatter(fmt)
            root.addHandler(fh)
            break
        except (PermissionError, OSError):
            continue

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers_chatbot")


logger = _setup_logging()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _missing_keys() -> list[str]:
    missing: list[str] = []
    for key in ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY"):
        if not get_config_value(key):
            missing.append(key)
    return missing


def get_supabase_client() -> Client | None:
    url = get_config_value("SUPABASE_URL")
    key = get_config_value("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def get_llm() -> ChatOpenAI:
    api_key = get_config_value("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return ChatOpenAI(model=MODEL_NAME, temperature=0.7, api_key=api_key)


def get_embeddings() -> OpenAIEmbeddings:
    api_key = get_config_value("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return OpenAIEmbeddings(api_key=api_key)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return f"{salt}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, expected = stored_hash.split(":", 1)
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            PBKDF2_ITERATIONS,
        )
        return digest.hex() == expected
    except ValueError:
        return False


def _current_user_id() -> str | None:
    user = st.session_state.get("logged_in_user")
    if not user:
        return None
    return user.get("id")


def _format_memory_block(messages: list[dict[str, str]], max_items: int = CHAT_MEMORY_LIMIT) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str,
    context: str,
    memory_text: str,
) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = remove_separators(str(getattr(out, "content", out) or ""))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def generate_session_title(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    prompt = (
        "다음 첫 질문과 답변을 바탕으로 대화 세션 제목을 한국어로 20자 이내 한 줄로 작성하세요.\n"
        "따옴표, 설명, 부가 문장 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{user_q}\n\n[답변]\n{answer[:2000]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = str(getattr(out, "content", out) or "").strip().strip("\"'")
        if title:
            return title[:80]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Session title generation failed: %s", exc)
    return user_q[:40] or "새 세션"


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def register_user(client: Client, login_id: str, password: str) -> dict[str, str] | None:
    login_id = login_id.strip()
    if not login_id or not password:
        return None
    existing = client.table("user").select("id").eq("login_id", login_id).execute()
    if existing.data:
        return None
    row = {
        "id": str(uuid.uuid4()),
        "login_id": login_id,
        "password_hash": hash_password(password),
        "created_at": _utc_now_iso(),
    }
    client.table("user").insert(row).execute()
    return {"id": row["id"], "login_id": login_id}


def login_user(client: Client, login_id: str, password: str) -> dict[str, str] | None:
    login_id = login_id.strip()
    if not login_id or not password:
        return None
    resp = (
        client.table("user")
        .select("id, login_id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return None
    row = rows[0]
    if not verify_password(password, row["password_hash"]):
        return None
    return {"id": row["id"], "login_id": row["login_id"]}


def logout_user() -> None:
    st.session_state.logged_in_user = None
    clear_screen_state()
    st.session_state.sessions_cache = []


# ---------------------------------------------------------------------------
# Supabase session / vector (user-scoped)
# ---------------------------------------------------------------------------
def fetch_sessions(client: Client, user_id: str) -> list[dict[str, Any]]:
    resp = (
        client.table("chat_sessions")
        .select("id, title, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return list(resp.data or [])


def fetch_messages(client: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    resp = (
        client.table("chat_messages")
        .select("role, content")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("created_at")
        .execute()
    )
    return [{"role": row["role"], "content": row["content"]} for row in (resp.data or [])]


def fetch_vector_file_names(client: Client, user_id: str, session_id: str) -> list[str]:
    resp = (
        client.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    names = sorted({row["file_name"] for row in (resp.data or []) if row.get("file_name")})
    return names


def _replace_messages(
    client: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    (
        client.table("chat_messages")
        .delete()
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    if not messages:
        return
    rows = [
        {
            "user_id": user_id,
            "session_id": session_id,
            "role": m["role"],
            "content": m["content"],
        }
        for m in messages
    ]
    client.table("chat_messages").insert(rows).execute()


def _copy_vector_documents(
    client: Client,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> None:
    resp = (
        client.table("vector_documents")
        .select("file_name, content, metadata, embedding")
        .eq("user_id", user_id)
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return
    payload = [
        {
            "user_id": user_id,
            "session_id": target_session_id,
            "file_name": row["file_name"],
            "content": row["content"],
            "metadata": row.get("metadata") or {},
            "embedding": row["embedding"],
        }
        for row in rows
    ]
    for i in range(0, len(payload), EMBED_BATCH_SIZE):
        client.table("vector_documents").insert(payload[i : i + EMBED_BATCH_SIZE]).execute()


def upsert_current_session(
    client: Client,
    user_id: str,
    *,
    session_id: str,
    messages: list[dict[str, str]],
    title: str | None = None,
) -> None:
    update_payload: dict[str, Any] = {"updated_at": _utc_now_iso()}
    if title:
        update_payload["title"] = title
    (
        client.table("chat_sessions")
        .update(update_payload)
        .eq("user_id", user_id)
        .eq("id", session_id)
        .execute()
    )
    _replace_messages(client, user_id, session_id, messages)


def create_session(
    client: Client,
    user_id: str,
    *,
    title: str,
    messages: list[dict[str, str]],
    copy_vectors_from: str | None = None,
) -> str:
    new_id = str(uuid.uuid4())
    client.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
    ).execute()
    _replace_messages(client, user_id, new_id, messages)
    if copy_vectors_from:
        _copy_vector_documents(client, user_id, copy_vectors_from, new_id)
    return new_id


def ensure_session(client: Client, user_id: str, title: str = "새 세션") -> str:
    session_id = st.session_state.get("current_session_id")
    if session_id:
        return session_id
    new_id = str(uuid.uuid4())
    client.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
    ).execute()
    st.session_state.current_session_id = new_id
    return new_id


def auto_save_session(client: Client, user_id: str) -> None:
    messages = st.session_state.chat_history
    if not messages:
        return

    llm = get_llm()
    session_id = ensure_session(client, user_id)

    title: str | None = None
    if not st.session_state.session_title_locked:
        first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
        first_assistant = next((m["content"] for m in messages if m["role"] == "assistant"), "")
        if first_user and first_assistant:
            title = generate_session_title(llm, first_user, first_assistant)
            st.session_state.session_title_locked = True

    upsert_current_session(client, user_id, session_id=session_id, messages=messages, title=title)
    st.session_state.sessions_cache = fetch_sessions(client, user_id)


def manual_save_session(client: Client, user_id: str) -> str | None:
    messages = st.session_state.chat_history
    if not messages:
        return None

    llm = get_llm()
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    first_assistant = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    title = (
        generate_session_title(llm, first_user, first_assistant)
        if first_user and first_assistant
        else "새 세션"
    )

    source_vectors = st.session_state.current_session_id
    new_id = create_session(
        client,
        user_id,
        title=title,
        messages=messages,
        copy_vectors_from=source_vectors,
    )
    st.session_state.current_session_id = new_id
    st.session_state.session_title_locked = True
    st.session_state.sessions_cache = fetch_sessions(client, user_id)
    st.session_state.selected_session_id = new_id
    return new_id


def load_session_into_state(client: Client, user_id: str, session_id: str) -> None:
    messages = fetch_messages(client, user_id, session_id)
    file_names = fetch_vector_file_names(client, user_id, session_id)
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = messages[-CHAT_MEMORY_LIMIT:]
    st.session_state.current_session_id = session_id
    st.session_state.processed_names = file_names
    st.session_state.session_title_locked = True
    st.session_state.selected_session_id = session_id


def delete_session_from_db(client: Client, user_id: str, session_id: str) -> None:
    (
        client.table("chat_sessions")
        .delete()
        .eq("user_id", user_id)
        .eq("id", session_id)
        .execute()
    )


def clear_screen_state() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.current_session_id = None
    st.session_state.processed_names = []
    st.session_state.session_title_locked = False
    st.session_state.selected_session_id = None
    st.session_state.show_vectordb = False


def _load_pdf_documents(uploaded_files: list[Any]) -> dict[str, list[Any]]:
    docs_by_file: dict[str, list[Any]] = {}
    for uf in uploaded_files:
        suffix = Path(uf.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs_by_file[uf.name] = loader.load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return docs_by_file


def store_pdfs_in_supabase(
    client: Client,
    uploaded_files: list[Any],
    user_id: str,
    session_id: str,
) -> list[str]:
    docs_by_file = _load_pdf_documents(uploaded_files)
    if not docs_by_file:
        return []

    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    processed_names: list[str] = []

    (
        client.table("vector_documents")
        .delete()
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )

    for file_name, docs in docs_by_file.items():
        splits = splitter.split_documents(docs)
        if not splits:
            continue
        processed_names.append(file_name)

        for i in range(0, len(splits), EMBED_BATCH_SIZE):
            batch = splits[i : i + EMBED_BATCH_SIZE]
            texts = [doc.page_content for doc in batch]
            vectors = embeddings.embed_documents(texts)
            rows = []
            for doc, vector in zip(batch, vectors):
                meta = dict(doc.metadata or {})
                meta["file_name"] = file_name
                rows.append(
                    {
                        "user_id": user_id,
                        "session_id": session_id,
                        "file_name": file_name,
                        "content": doc.page_content,
                        "metadata": meta,
                        "embedding": vector,
                    }
                )
            client.table("vector_documents").insert(rows).execute()

    return processed_names


def retrieve_documents(
    client: Client,
    question: str,
    user_id: str,
    session_id: str,
    *,
    match_count: int = 10,
) -> list[Document]:
    embeddings = get_embeddings()
    query_embedding = embeddings.embed_query(question)

    try:
        resp = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": match_count,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in resp.data or []:
            docs.append(
                Document(
                    page_content=row.get("content", ""),
                    metadata={
                        "file_name": row.get("file_name"),
                        "session_id": row.get("session_id"),
                        **(row.get("metadata") or {}),
                    },
                )
            )
        return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC retrieval failed, falling back: %s", exc)

    resp = (
        client.table("vector_documents")
        .select("file_name, content, metadata")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    fallback_docs = [
        Document(
            page_content=row.get("content", ""),
            metadata={"file_name": row.get("file_name"), **(row.get("metadata") or {})},
        )
        for row in (resp.data or [])
    ]
    if not fallback_docs:
        return []

    q = question.lower()
    scored = []
    for doc in fallback_docs:
        score = sum(1 for token in q.split() if token and token in doc.page_content.lower())
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for score, doc in scored[:match_count] if score > 0] or fallback_docs[:match_count]


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults: dict[str, Any] = {
        "logged_in_user": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": None,
        "selected_session_id": None,
        "sessions_cache": [],
        "session_title_locked": False,
        "show_vectordb": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _inject_styles() -> None:
    st.markdown(STYLE_CSS, unsafe_allow_html=True)


def _render_header(title_html: str) -> None:
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(title_html, unsafe_allow_html=True)
    with c3:
        st.empty()


def _render_auth_screen(client: Client) -> None:
    _inject_styles()
    _render_header(
        """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
"""
    )

    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown("### 로그인 / 회원가입")
        tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

        with tab_login:
            login_id = st.text_input("아이디", key="auth_login_id")
            password = st.text_input("비밀번호", type="password", key="auth_login_pw")
            if st.button("로그인", use_container_width=True, key="btn_login"):
                try:
                    user = login_user(client, login_id, password)
                    if user:
                        st.session_state.logged_in_user = user
                        st.session_state.sessions_cache = fetch_sessions(client, user["id"])
                        st.success(f"'{user['login_id']}'님, 환영합니다!")
                        st.rerun()
                    else:
                        st.error("아이디 또는 비밀번호가 올바르지 않습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("로그인 실패: %s", exc)
                    st.error(f"로그인 중 오류가 발생했습니다: {exc}")

        with tab_signup:
            signup_id = st.text_input("아이디", key="auth_signup_id")
            signup_pw = st.text_input("비밀번호", type="password", key="auth_signup_pw")
            signup_pw2 = st.text_input("비밀번호 확인", type="password", key="auth_signup_pw2")
            if st.button("회원가입", use_container_width=True, key="btn_signup"):
                if not signup_id.strip():
                    st.warning("아이디를 입력해 주세요.")
                elif not signup_pw:
                    st.warning("비밀번호를 입력해 주세요.")
                elif signup_pw != signup_pw2:
                    st.warning("비밀번호가 일치하지 않습니다.")
                else:
                    try:
                        user = register_user(client, signup_id, signup_pw)
                        if user:
                            st.session_state.logged_in_user = user
                            st.session_state.sessions_cache = fetch_sessions(client, user["id"])
                            st.success(f"회원가입이 완료되었습니다. '{user['login_id']}'님, 환영합니다!")
                            st.rerun()
                        else:
                            st.error("이미 사용 중인 아이디이거나 입력값이 올바르지 않습니다.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("회원가입 실패: %s", exc)
                        st.error(f"회원가입 중 오류가 발생했습니다: {exc}")


def _on_session_select_change(user_id: str) -> None:
    selected = st.session_state.get("session_selector")
    if not selected:
        return
    client = get_supabase_client()
    if client is None:
        return
    load_session_into_state(client, user_id, selected)


def _render_sidebar(client: Client, user_id: str, login_id: str) -> None:
    with st.sidebar:
        st.markdown(f"**로그인:** `{login_id}`")
        if st.button("로그아웃", use_container_width=True):
            logout_user()
            st.rerun()

        st.markdown("---")
        st.markdown("### 세션 관리")

        session_options = st.session_state.sessions_cache
        option_map = {s["id"]: s["title"] for s in session_options}
        option_ids = list(option_map.keys())

        current_selected = st.session_state.selected_session_id
        if current_selected not in option_ids:
            current_selected = option_ids[0] if option_ids else None

        if option_ids:
            selected_index = option_ids.index(current_selected) if current_selected in option_ids else 0
            st.selectbox(
                "세션 선택",
                options=option_ids,
                index=selected_index,
                format_func=lambda sid: option_map.get(sid, sid),
                key="session_selector",
                on_change=lambda: _on_session_select_change(user_id),
            )
            if st.session_state.get("session_selector"):
                st.session_state.selected_session_id = st.session_state.session_selector
        else:
            st.info("저장된 세션이 없습니다.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("세션저장", use_container_width=True):
                try:
                    new_id = manual_save_session(client, user_id)
                    if new_id:
                        st.success("새 세션이 저장되었습니다.")
                    else:
                        st.warning("저장할 대화가 없습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("세션 저장 실패: %s", exc)
                    st.error(f"세션 저장 중 오류: {exc}")
                st.rerun()

        with col2:
            if st.button("세션로드", use_container_width=True):
                target = st.session_state.get("session_selector") or st.session_state.selected_session_id
                if not target:
                    st.warning("불러올 세션을 선택해 주세요.")
                else:
                    try:
                        load_session_into_state(client, user_id, target)
                        st.success("세션을 불러왔습니다.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("세션 로드 실패: %s", exc)
                        st.error(f"세션 로드 중 오류: {exc}")
                    st.rerun()

        col3, col4 = st.columns(2)
        with col3:
            if st.button("세션삭제", use_container_width=True):
                target = st.session_state.get("session_selector") or st.session_state.current_session_id
                if not target:
                    st.warning("삭제할 세션을 선택해 주세요.")
                else:
                    try:
                        delete_session_from_db(client, user_id, target)
                        if st.session_state.current_session_id == target:
                            clear_screen_state()
                        st.session_state.sessions_cache = fetch_sessions(client, user_id)
                        st.success("세션이 삭제되었습니다.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("세션 삭제 실패: %s", exc)
                        st.error(f"세션 삭제 중 오류: {exc}")
                    st.rerun()

        with col4:
            if st.button("화면초기화", use_container_width=True):
                clear_screen_state()
                st.rerun()

        if st.button("vectordb", use_container_width=True):
            st.session_state.show_vectordb = not st.session_state.show_vectordb

        st.markdown("---")
        st.markdown(f"**LLM 모델:** `{MODEL_NAME}`")

        uploads = st.file_uploader("PDF 파일 업로드", type=["pdf"], accept_multiple_files=True)
        if st.button("파일 처리하기"):
            if not uploads:
                st.warning("업로드된 PDF가 없습니다.")
            else:
                try:
                    session_id = ensure_session(client, user_id)
                    names = store_pdfs_in_supabase(client, list(uploads), user_id, session_id)
                    st.session_state.current_session_id = session_id
                    st.session_state.processed_names = names
                    auto_save_session(client, user_id)
                    st.success("PDF 처리 및 자동 저장이 완료되었습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        if st.session_state.show_vectordb:
            sid = st.session_state.current_session_id
            if sid:
                try:
                    names = fetch_vector_file_names(client, user_id, sid)
                    if names:
                        st.markdown("**Vector DB 파일 목록**")
                        for name in names:
                            st.text(f"- {name}")
                    else:
                        st.info("현재 세션에 저장된 벡터 문서가 없습니다.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Vector DB 조회 오류: {exc}")
            else:
                st.info("활성 세션이 없습니다. PDF를 처리하거나 세션을 로드해 주세요.")

        mem_count = len(st.session_state.conversation_memory)
        file_count = len(st.session_state.processed_names)
        current_sid = st.session_state.current_session_id or "(없음)"
        settings_text = (
            f"모델: {MODEL_NAME}\n"
            f"현재 세션 ID: {current_sid}\n"
            f"처리된 PDF 파일 수: {file_count}\n"
            f"대화 기록(메시지) 수: {mem_count}"
        )
        st.text(settings_text)


def _render_dashboard(client: Client) -> None:
    user = st.session_state.logged_in_user
    if not user:
        return

    user_id = user["id"]
    login_id = user["login_id"]

    _inject_styles()
    _render_header(
        """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
"""
    )

    if not st.session_state.sessions_cache:
        try:
            st.session_state.sessions_cache = fetch_sessions(client, user_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("세션 목록 로드 실패: %s", exc)
            st.error(f"세션 목록을 불러오지 못했습니다: {exc}")
            return

    _render_sidebar(client, user_id, login_id)

    if not st.session_state.chat_history:
        st.markdown(
            f"### 안녕하세요, **{login_id}**님!\n\n"
            "PDF를 업로드하고 질문을 입력하면 문서 기반으로 답변해 드립니다. "
            "대화는 자동으로 저장되며, 사이드바에서 세션을 관리할 수 있습니다."
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(remove_separators(msg["content"]))

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.conversation_memory) > CHAT_MEMORY_LIMIT:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-CHAT_MEMORY_LIMIT:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            llm = get_llm()
            session_id = ensure_session(client, user_id)
            mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
            docs = retrieve_documents(client, user_input, user_id, session_id)

            if docs:
                context = "\n\n".join(d.page_content for d in docs)
                messages = _build_rag_messages(user_input, context, mem_txt)
            else:
                sys = f"{ANSWER_STYLE_SYSTEM}\n\n[대화 맥락]\n{mem_txt or '(없음)'}"
                messages = [SystemMessage(content=sys), HumanMessage(content=user_input)]

            acc = ""
            for chunk in llm.stream(messages):
                piece = getattr(chunk, "content", "") or ""
                if piece:
                    acc += piece
                    placeholder.markdown(remove_separators(acc) + "▌")
            full_answer = remove_separators(acc)
            placeholder.markdown(full_answer)

            if full_answer and not full_answer.lstrip().startswith("# 오류"):
                follow = _generate_followup_section(llm, user_input, full_answer)
                if follow:
                    full_answer += follow
                    placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청을 처리하는 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

        st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
        st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
        if len(st.session_state.conversation_memory) > CHAT_MEMORY_LIMIT:
            st.session_state.conversation_memory = st.session_state.conversation_memory[-CHAT_MEMORY_LIMIT:]

        try:
            auto_save_session(client, user_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("자동 저장 실패: %s", exc)
            st.warning(f"자동 저장에 실패했습니다: {exc}")


def main() -> None:
    st.set_page_config(page_title="숭실대학교 RAG 챗봇", page_icon="📚", layout="wide")
    _init_session()

    missing = _missing_keys()
    if missing:
        st.error(
            "다음 환경변수가 설정되어 있지 않습니다: "
            + ", ".join(missing)
            + f"\n\n로컬: `{ENV_PATH}` | Streamlit Cloud: Secrets 탭"
        )
        return

    client = get_supabase_client()
    if client is None:
        st.error("Supabase 클라이언트를 초기화할 수 없습니다.")
        return

    if not st.session_state.logged_in_user:
        _render_auth_screen(client)
        return

    _render_dashboard(client)


if __name__ == "__main__":
    main()
