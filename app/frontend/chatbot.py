"""
chatbot.py — Streamlit Chatbot Frontend
Full chat UI with message history, source display, and confidence indicator.
Run with: streamlit run app/frontend/chatbot.py
"""

import sqlite3
from datetime import datetime

import streamlit as st
import requests
from app.backend import chat_history
from app.core.issue_logging import get_issue_logger

API_URL = "http://localhost:8000"
issue_logger = get_issue_logger()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intelligent Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root { --sidebar-width: 288px; }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    #MainMenu, footer { visibility: hidden; }
    header, [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 620px;
        padding: 0 24px 94px;
        margin: 0 auto;
    }

    [data-testid="stSidebar"] {
        width: var(--sidebar-width) !important;
        background: #ffffff;
        border-right: 1px solid #e9ebf0;
        padding: 0;
        overflow-x: hidden;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 100%;
        padding: 8px 12px 20px;
    }

    .brand {
        min-height: 42px;
        display: flex;
        flex-direction: column;
        align-items: flex-start;
        justify-content: center;
        margin: 0 42px 12px 2px;
    }
    .brand-name {
        display: flex;
        align-items: center;
        font-size: 25.2px;
        font-weight: 700;
        line-height: 1;
        letter-spacing: 2.8px;
        color: #17191d;
    }
    .brand-name::after {
        content: "";
        width: 5px;
        height: 5px;
        margin-left: 5px;
        border-radius: 50%;
        background: #6c5ce7;
    }
    .brand-subtitle {
        margin-top: 6px;
        font-size: 11px;
        font-weight: 500;
        line-height: 1;
        letter-spacing: 0.2px;
        color: #777c85;
    }

    [data-testid="stSidebar"] [data-testid="stTextInput"] input {
        height: 36px;
        min-height: 36px;
        border: 1px solid #dfe2e7;
        border-radius: 16px;
        font-size: 16.8px;
        color: #777c85;
    }
    .chat-list-heading {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 14px 2px 6px;
        color: #777c85;
        font-size: 15.6px;
        font-weight: 600;
    }
    .chat-list {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    .chat-row {
        min-height: 58px;
        display: flex;
        align-items: flex-start;
        gap: 8px;
        padding: 9px 8px 7px;
        border-radius: 7px;
        color: #30343a;
    }
    .chat-row.active { background: #edf0f8; }
    .chat-row-icon {
        width: 20px;
        height: 20px;
        border-radius: 50%;
        background: #dfe5ff;
        color: #4c63c7;
        display: grid;
        place-items: center;
        font-size: 8px;
        flex: 0 0 auto;
    }
    .chat-row-text { min-width: 0; display: flex; flex-direction: column; }
    .chat-row-text strong {
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-size: 15.6px;
        line-height: 21.6px;
        color: #202328;
    }
    .chat-row-text small {
        font-size: 14.4px;
        line-height: 19.2px;
        color: #9ba0a8;
    }
    [data-testid="stSidebar"] .st-key-new_chat button {
        position: fixed;
        left: 6px;
        bottom: 20px;
        width: calc(var(--sidebar-width) - 12px);
        height: 40px;
        min-height: 40px;
        border: 0;
        border-radius: 7px;
        background: #17191d;
        color: #ffffff;
        font-size: 16.8px;
    }

    [data-testid="stSidebar"] .nav-wrap {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    [data-testid="stSidebar"] .nav-item {
        display: flex;
        align-items: center;
        height: 49px;
        padding: 0 14px;
        border-radius: 18px;
        color: #777d87;
        font-size: 17px;
        text-decoration: none;
    }
    [data-testid="stSidebar"] .nav-item.active {
        background: #edf0f4;
        color: #202124;
        font-weight: 500;
    }
    [data-testid="stSidebar"] .nav-icon {
        width: 24px;
        margin-right: 15px;
        text-align: center;
        font-size: 18px;
    }
    [data-testid="stSidebar"] .nav-divider {
        height: 1px;
        background: #e4e6ea;
        margin: 18px 0 18px;
    }
    [data-testid="stSidebar"] .sidebar-footer {
        position: fixed;
        left: 29px;
        bottom: 25px;
        display: flex;
        gap: 24px;
        color: #747985;
        font-size: 16px;
    }
    [data-testid="stSidebar"] .profile-badge {
        position: fixed;
        left: 244px;
        bottom: 20px;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: #5b55d9;
        color: white;
        display: grid;
        place-items: center;
        font-weight: 700;
        font-size: 13px;
    }

    .main-header {
        position: absolute;
        top: 300px;
        left: 50%;
        transform: translateX(-50%);
        width: 620px;
        text-align: center;
        margin: 0;
        font-size: 33.6px;
        line-height: 1.12;
        font-weight: 600;
        letter-spacing: -0.4px;
        color: #1d1e20;
    }
    .main-subtitle {
        display: block;
        margin-top: 14px;
        font-size: 16.8px;
        line-height: 1.5;
        font-weight: 400;
        color: #9ba0a8;
    }

    .quick-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
        margin: 12px 0 26px;
    }
    .quick-action,
    .suggestion-card {
        height: 68px;
        border: 1px solid #edf0f3;
        border-radius: 9px;
        background: #fbfbfc;
        box-shadow: 0 1px 2px rgba(20, 25, 35, 0.02);
        display: flex;
        align-items: center;
        padding: 0 18px;
        color: #202124;
        font-size: 16px;
        font-weight: 500;
    }
    .quick-action .quick-icon {
        width: 24px;
        font-size: 21px;
        margin-right: 12px;
    }

    div[data-testid="stColumn"] .stButton button {
        min-height: 36px;
        border: 0;
        border-radius: 5px;
        background: transparent;
        color: #202124;
        font-size: 16.8px;
        font-weight: 400;
        text-align: left;
        padding: 2px 8px;
        box-shadow: none;
    }
    div[data-testid="stColumn"] .stButton button:hover {
        border-color: #d8dbe2;
        background: #fafafa;
        color: #202124;
    }
    [data-testid="stSidebar"] .stButton button p,
    div[data-testid="stColumn"] .stButton button p {
        font-size: inherit;
    }
    [data-testid="stSidebar"] [class*="st-key-history_"] button {
        justify-content: flex-start;
        text-align: left;
        border: 0;
        border-radius: 7px;
        color: #202328;
        background: transparent;
        padding: 8px;
    }
    [data-testid="stSidebar"] [class*="st-key-history_"] [data-testid="stBaseButton-primary"] {
        background: #edf0f8;
    }

    .suggestion-heading {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #9aa0aa;
        font-size: 15px;
        margin: 2px 0 10px;
    }

    .suggestion-card {
        height: 66px;
        display: block;
        padding: 11px 14px;
    }
    .suggestion-card strong {
        display: block;
        font-size: 15px;
        line-height: 20px;
        color: #202124;
    }
    .suggestion-card span {
        display: block;
        margin-top: 3px;
        color: #a2a6af;
        font-size: 13px;
    }

    [data-testid="stChatInput"] {
        position: fixed;
        left: calc(var(--sidebar-width) + (100vw - var(--sidebar-width) - 620px) / 2);
        bottom: 87px;
        width: 620px;
        max-width: 620px;
        margin: 0 auto;
        border: 1px solid #7d84d8;
        border-radius: 18px;
        background: #fff;
        box-shadow: none;
        padding: 4px 8px;
    }
    [data-testid="stChatInput"] textarea {
        font-size: 19.2px;
        min-height: 36px;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #b6bbc4;
    }

    .app-footer {
        position: fixed;
        left: calc(var(--sidebar-width) + (100vw - var(--sidebar-width) - 620px) / 2);
        bottom: 56px;
        width: 620px;
        text-align: center;
        color: #6b7078;
        font-size: 15.6px;
        z-index: 100;
        pointer-events: none;
    }

    .block-container [data-testid="stColumn"] {
        position: fixed;
        left: calc(var(--sidebar-width) + (100vw - var(--sidebar-width) - 620px) / 2);
        bottom: 205px;
        width: 620px;
    }
    .block-container [data-testid="stColumn"] [data-testid="stButton"] {
        width: 100%;
    }

    .composer-tools {
        position: fixed;
        left: calc(288px + ((100vw - 288px - 900px) / 2));
        right: calc((100vw - 288px - 900px) / 2);
        bottom: 112px;
        max-width: 900px;
        height: 72px;
        z-index: 100;
        background: #ffffff;
        border-radius: 10px;
    }
    .add-skills {
        height: 32px;
        color: #696e78;
        font-size: 14px;
        padding: 4px 0 10px 0;
    }
    .tool-row {
        height: 40px;
        display: flex;
        align-items: center;
        gap: 20px;
        color: #30343b;
        font-size: 17px;
    }
    .tool-row .purple-tool {
        color: #6557ed;
        margin-right: 4px;
    }
    .tool-row .right-tools {
        margin-left: auto;
        display: flex;
        gap: 18px;
    }

    [data-testid="stChatMessage"] {
        background: transparent;
        border: 0;
    }
    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
        border-radius: 12px;
        background: #f7f8fa;
        border: 1px solid #edf0f3;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        font-size: 19.2px;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        font-size: inherit;
    }

    .source-tag {
        display: inline-block;
        background: #e8f4fd;
        color: #1a6fa8;
        border-radius: 6px;
        padding: 2px 10px;
        font-size: 0.78em;
        margin: 2px 3px 2px 0;
        border: 1px solid #b8d9f0;
    }
    .confidence-high { color: #1e8c3a; font-weight: 600; }
    .confidence-low  { color: #c0392b; font-weight: 600; }

    @media (max-width: 900px) {
        :root { --sidebar-width: 264px; }
        .block-container { padding: 30px 18px 20px; }
        .quick-grid { grid-template-columns: 1fr; }
    }
</style>
""", unsafe_allow_html=True)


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
        '<div class="brand" aria-label="BAVATINO Intelligent Assistant">'
        '<div class="brand-name">BAVATINO</div>'
        '<div class="brand-subtitle">Intelligent Assistant</div>'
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
    for chat in matching_chats:
        updated = datetime.fromisoformat(chat["updated_at"]).astimezone().strftime("%b %d, %Y")
        if st.button(
            f'{chat["title"]}  \n{updated}',
            key=f'history_{chat["id"]}',
            type="primary" if chat["id"] == st.session_state.current_chat_id else "secondary",
            use_container_width=True,
        ):
            st.session_state.current_chat_id = chat["id"]
            st.session_state.pending_question = None
            st.session_state.chat_error = None
            st.rerun()
    if st.button("+  New chat", use_container_width=True, key="new_chat"):
        st.session_state.messages = []
        st.session_state.current_chat_id = None
        st.session_state.pending_question = None
        st.session_state.chat_error = None
        st.rerun()


# ── Main area ─────────────────────────────────────────────────────────────────
category_param = None

# ── Helper: call the API and render the response ──────────────────────────────
def ask_and_render(question: str):
    """Send question to API and render the response in the chat."""
    with st.chat_message("assistant"):
        with st.spinner("Searching documentation..."):
            try:
                resp = requests.post(
                    f"{API_URL}/query",
                    json    = {"question": question, "category": category_param},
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
            st.markdown(f"**Sources:** {sources_html}", unsafe_allow_html=True)

        c_cls = "confidence-high" if conf >= 0.7 else "confidence-low"
        flag  = "" if ok else " ⚠️ _Low confidence — verify this answer_"
        st.markdown(
            f'<span class="{c_cls}">Confidence: {conf:.0%}</span>'
            f"&nbsp;&nbsp;·&nbsp;&nbsp;{lat} ms{flag}",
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

# ── Display existing messages ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            if meta.get("sources"):
                sources_html = "".join(
                    f'<span class="source-tag">📄 {s}</span>'
                    for s in meta["sources"]
                )
                st.markdown(f"**Sources:** {sources_html}", unsafe_allow_html=True)
            conf  = meta.get("confidence", 0)
            lat   = meta.get("latency_ms", 0)
            ok    = meta.get("ok", False)
            c_cls = "confidence-high" if conf >= 0.7 else "confidence-low"
            flag  = "" if ok else " ⚠️ _Low confidence — verify this answer_"
            st.markdown(
                f'<span class="{c_cls}">Confidence: {conf:.0%}</span>'
                f"&nbsp;&nbsp;·&nbsp;&nbsp;{lat} ms{flag}",
                unsafe_allow_html=True,
            )

if st.session_state.chat_error:
    with st.chat_message("assistant"):
        st.error(st.session_state.chat_error)

# ── Process pending question (from suggestion buttons) ────────────────────────
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None          # clear before rendering

    
    st.session_state.chat_error = None
    save_message({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)
    ask_and_render(question)
    st.rerun()

# ── Chat input (typed questions) ──────────────────────────────────────────────
if prompt := st.chat_input("Ask Agent anything"):
    st.session_state.chat_error = None
    save_message({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    ask_and_render(prompt)
    st.rerun()

st.markdown(
    '<div class="app-footer">Agents can make mistakes. Please review carefully.</div>',
    unsafe_allow_html=True,
)

# ── Suggested questions (shown when chat is empty) ────────────────────────────
if not st.session_state.messages and not st.session_state.pending_question:
    st.markdown('<div class="suggestion-list">', unsafe_allow_html=True)
    suggestions = [
        ("How much paid time off do I have left?", "How much paid time off do I have left?"),
        ("Show number of entrants by country", "Show number of entrants by country"),
        ("Show number of inactive workers by country", "Show number of inactive workers by country"),
    ]
    cols = st.columns(1)
    for i, (label, question) in enumerate(suggestions):
        card = cols[0].button(f"▣  {label}", use_container_width=True, key=f"sug_{i}")
        if card:
            st.session_state.pending_question = question
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
