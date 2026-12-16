"""
chatbot.py — Streamlit Chatbot Frontend
Full chat UI with message history, source display, and confidence indicator.
Run with: streamlit run app/frontend/chatbot.py
"""

import sqlite3
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
import requests
from app.backend import chat_history
from app.core.issue_logging import get_issue_logger

API_URL = "http://localhost:8000"
issue_logger = get_issue_logger()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bavatino - Intelligent Assistant Professional",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
css_path = Path(__file__).with_name("styles") / "chatbot.css"
st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def history_call(action, *args):
    try:
        return action(*args)
    except (sqlite3.Error, OSError, ValueError) as e:
        issue_logger.error("Chat history operation failed: %s", type(e).__name__)
        st.error("Unable to access chat history. Check that the data folder is writable.")
        st.stop()


history_call(chat_history.initialize)
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "pending_category" not in st.session_state:
    st.session_state.pending_category = None
if "chat_error" not in st.session_state:
    st.session_state.chat_error = None
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None
    if any(message["role"] == "user" for message in st.session_state.messages):
        st.session_state.current_chat_id = history_call(
            chat_history.create_chat, st.session_state.messages
        )
if st.session_state.current_chat_id:
    st.session_state.messages = history_call(
        chat_history.load_messages, st.session_state.current_chat_id
    )


def save_message(message):
    if st.session_state.current_chat_id is None:
        st.session_state.current_chat_id = history_call(chat_history.create_chat, [message])
    else:
        history_call(chat_history.append_message, st.session_state.current_chat_id, message)
    st.session_state.messages.append(message)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="brand" aria-label="BAVATINO Intelligent Assistant Professional">'
        '<div class="brand-name">BAVATINO</div>'
        '<div class="brand-subtitle">Intelligent Assistant Professional</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    search = st.text_input("Find a chat", placeholder="⌕  Find a chat", label_visibility="collapsed")
    chats = history_call(chat_history.list_chats)
    st.markdown(
        f'<div class="chat-list-heading"><span>My chats ({len(chats)})</span></div>',
        unsafe_allow_html=True,
    )
    matching_chats = [chat for chat in chats if search.casefold() in chat["title"].casefold()]
    if not matching_chats:
        st.caption("No matching chats." if search else "No chats yet.")
    with st.container(key="chat_history_container"):
        for chat in matching_chats:
            updated = datetime.fromisoformat(chat["updated_at"]).astimezone().strftime("%b %d, %Y")
            if st.button(
                f'{chat["title"]}  \n*{updated}*',
                key=f'history_{chat["id"]}',
                type="primary" if chat["id"] == st.session_state.current_chat_id else "secondary",
                use_container_width=True,
            ):
                st.session_state.current_chat_id = chat["id"]
                st.session_state.pending_question = None
                st.session_state.pending_category = None
                st.session_state.chat_error = None
                st.rerun()
    with st.container(key="sidebar_footer"):
        if st.button("+  New chat", use_container_width=True, key="new_chat"):
            st.session_state.messages = []
            st.session_state.current_chat_id = None
            st.session_state.pending_question = None
            st.session_state.pending_category = None
            st.session_state.chat_error = None
            st.rerun()
        st.markdown(
            '<div class="sidebar-copyright">Copyright © 2026 All Right Reserved</div>',
            unsafe_allow_html=True,
        )


# ── Helper: call the API and render the response ──────────────────────────────
def ask_and_render(question: str, category: str | None = None):
    """Send question to API and render the response in the chat."""
    with st.chat_message("assistant"):
        with st.spinner("Searching documentation..."):
            try:
                resp = requests.post(
                    f"{API_URL}/query",
                    json    = {"question": question, "category": category},
                    timeout = 30,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data["sources"]
                conf = data["confidence"]
                lat = data["latency_ms"]
                ok = data["ok"]
            except requests.exceptions.ConnectionError:
                issue_logger.error("Chatbot could not connect to the API")
                st.session_state.chat_error = "Cannot reach the API. Make sure `python run.py` is running."
                return
            except requests.exceptions.HTTPError as e:
                issue_logger.error("Chatbot API request returned HTTP %s", e.response.status_code)
                try:
                    detail = e.response.json().get("detail")
                except (ValueError, AttributeError):
                    detail = None
                st.session_state.chat_error = f"Error: {detail or e}"
                return
            except Exception as e:
                issue_logger.error("Chatbot request failed: %s", type(e).__name__)
                st.session_state.chat_error = f"Error: {e}"
                return

        st.markdown(answer)

        if sources:
            sources_html = "".join(
                f'<span class="source-tag">📄 {s}</span>' for s in sources
            )
            st.markdown(
                f'<div class="sources-meta">'
                f'<span class="sources-meta-label">Sources:</span>{sources_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

        c_cls = "confidence-high" if conf >= 0.7 else "confidence-low"
        flag  = "" if ok else " ⚠️ _Low confidence — verify this answer_"
        st.markdown(
            f'<span class="answer-meta"><span class="{c_cls}">'
            f"Confidence: {conf:.0%}</span>"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{lat} ms{flag}</span>",
            unsafe_allow_html=True,
        )

    save_message({
        "role":    "assistant",
        "content": answer,
        "meta":    {"sources": sources, "confidence": conf, "latency_ms": lat, "ok": ok},
    })


# ── Welcome message (only when chat is empty and no pending question) ─────────
if not st.session_state.messages and not st.session_state.pending_question:
    st.markdown(
        '<div class="main-header">Hello Boss,<br>how can we help?<span class="main-subtitle">Start a chat with our AI assistant for instant support.<br>When needed, it will connect you with the team or create a case.</span></div>',
        unsafe_allow_html=True,
    )
    suggestions = [
        ("Product", "What is Let's Talk, and how can you help me?", "product"),
        ("Features", "What task management features does Let's Talk include?", "features"),
        ("Pricing", "What is the difference between the Free, Pro, and Enterprise plans?", "pricing"),
        ("Troubleshooting", "How can I troubleshoot a login issue?", "troubleshooting"),
    ]
    st.markdown('<div class="suggestion-list">', unsafe_allow_html=True)
    for i, (label, question, category) in enumerate(suggestions):
        if st.button(
            f"•  {label}: {question}",
            use_container_width=True,
            key=f"sug_{i}",
        ):
            st.session_state.pending_question = question
            st.session_state.pending_category = category
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# ── Display existing messages ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-question">{escape(msg["content"])}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            if meta.get("sources"):
                sources_html = "".join(
                    f'<span class="source-tag">📄 {s}</span>'
                    for s in meta["sources"]
                )
                st.markdown(
                    f'<div class="sources-meta">'
                    f'<span class="sources-meta-label">Sources:</span>{sources_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            conf  = meta.get("confidence", 0)
            lat   = meta.get("latency_ms", 0)
            ok    = meta.get("ok", False)
            c_cls = "confidence-high" if conf >= 0.7 else "confidence-low"
            flag  = "" if ok else " ⚠️ _Low confidence — verify this answer_"
            st.markdown(
                f'<span class="answer-meta"><span class="{c_cls}">'
                f"Confidence: {conf:.0%}</span>"
                f"&nbsp;&nbsp;·&nbsp;&nbsp;{lat} ms{flag}</span>",
                unsafe_allow_html=True,
            )

if st.session_state.chat_error:
    with st.chat_message("assistant"):
        st.error(st.session_state.chat_error)

# ── Process pending question (from suggestion buttons) ────────────────────────
if st.session_state.pending_question:
    question = st.session_state.pending_question
    category = st.session_state.pending_category
    st.session_state.pending_question = None          # clear before rendering
    st.session_state.pending_category = None
    st.session_state.chat_error = None
    save_message({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(
            f'<div class="user-question">{escape(question)}</div>',
            unsafe_allow_html=True,
        )
    ask_and_render(question, category)
    st.rerun()

# ── Chat input (typed questions) ──────────────────────────────────────────────
if prompt := st.chat_input("Ask Agent anything"):
    st.session_state.chat_error = None
    save_message({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(
            f'<div class="user-question">{escape(prompt)}</div>',
            unsafe_allow_html=True,
        )
    ask_and_render(prompt)
    st.rerun()

st.markdown(
    '<div class="app-footer">Agents can make mistakes. Please review carefully.</div>',
    unsafe_allow_html=True,
)
