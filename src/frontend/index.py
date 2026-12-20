"""
index.py — Streamlit Chatbot Frontend
Full chat UI with message history, source display, and confidence indicator.
Run with: streamlit run src/frontend/index.py
"""

import base64
import sqlite3
import threading
import time
import uuid
import re
import json
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import requests
from src.api import chat_history
from src.agent.issue_logging import get_issue_logger

API_URL = "http://localhost:8000"
issue_logger = get_issue_logger()
frontend_dir = Path(__file__).resolve().parent
project_root = Path(__file__).resolve().parents[2]


@st.cache_resource
def request_store():
    return {}


@st.cache_data
def load_png_data_uri(path: str) -> str:
    image = Path(path).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}"


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bavatino - Let's Talk",
    page_icon=frontend_dir / "assets" / "favicon_io" / "favicon-32x32.png",
    layout="wide",
    initial_sidebar_state="auto",
)

favicon_path = frontend_dir / "assets" / "favicon_io" / "favicon-32x32.png"
favicon_data_uri = load_png_data_uri(str(favicon_path))

# Apply the saved theme before custom CSS and application content are rendered.
components.html(
    f"""
    <script>
    (function() {{
        const parentWin = window.parent;
        const theme = parentWin.localStorage.getItem('bavatino-theme') === 'dark'
            ? 'dark'
            : 'light';
        parentWin.document.documentElement.dataset.theme = theme;
        if (parentWin.document.body) parentWin.document.body.dataset.theme = theme;
        const favicon = parentWin.document.getElementById('bavatino-favicon')
            || parentWin.document.createElement('link');
        favicon.id = 'bavatino-favicon';
        favicon.rel = 'icon';
        favicon.type = 'image/png';
        favicon.href = '{favicon_data_uri}';
        parentWin.document.head.appendChild(favicon);
        const savedChatId = parentWin.localStorage.getItem('bavatino-active-chat');
        const url = new URL(parentWin.location.href);
        if (savedChatId && !url.searchParams.has('chat_id')) {{
            url.searchParams.set('chat_id', savedChatId);
            parentWin.location.replace(url);
        }}
        parentWin.__bavatinoReady?.();
    }})();
    </script>
    """,
    height=0,
)

# Custom CSS
css_path = frontend_dir / "styles" / "chatbot.css"
st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
suggestions_path = project_root / "data" / "suggestions.json"


@st.cache_data
def load_suggestions(path: str):
    suggestions = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(suggestions, list) or not all(
        isinstance(item, dict)
        and all(isinstance(item.get(key), str) and item[key] for key in ("label", "question", "category"))
        for item in suggestions
    ):
        raise ValueError("Suggestion data must contain label, question, and category strings")
    return suggestions


def render_response_header(latency_ms):
    latency_seconds = latency_ms / 1000
    st.markdown(
        f'<div class="response-header">'
        f'<span class="completion-meta">Completed in {latency_seconds:.2f} s</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_confidence(confidence):
    is_high_confidence = confidence >= 0.85
    confidence_class = "confidence-high" if is_high_confidence else "confidence-low"
    guidance = "Verify this answer." if is_high_confidence else "Verify this answer carefully."
    st.markdown(
        f'<span class="answer-meta confidence-meta">'
        f'<span class="{confidence_class}">Confidence: {confidence:.0%}</span>'
        f' · {guidance}</span>',
        unsafe_allow_html=True,
    )


def format_answer(answer):
    escaped_currency = re.sub(r"(?<!\\)\$(?=\d)", r"\\$", answer)
    return re.sub(
        r"(?im)^Source:\s*(.+?)\s*$",
        lambda match: f"*Source: {match.group(1)}*",
        escaped_currency,
    )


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
if "request_in_progress" not in st.session_state:
    st.session_state.request_in_progress = False
if "active_request" not in st.session_state:
    st.session_state.active_request = None
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = st.query_params.get("chat_id") or None
    if any(message["role"] == "user" for message in st.session_state.messages):
        st.session_state.current_chat_id = history_call(
            chat_history.create_chat, st.session_state.messages
        )
if st.session_state.current_chat_id:
    st.query_params["chat_id"] = st.session_state.current_chat_id
    st.session_state.messages = history_call(
        chat_history.load_messages, st.session_state.current_chat_id
    )


def save_message(message):
    if st.session_state.current_chat_id is None:
        st.session_state.current_chat_id = history_call(chat_history.create_chat, [message])
    else:
        history_call(chat_history.append_message, st.session_state.current_chat_id, message)
    st.session_state.messages.append(message)


def stop_request():
    request_id = st.session_state.active_request
    request = request_store().get(request_id) if request_id else None
    if request:
        request["cancelled"].set()
    st.session_state.active_request = None
    st.session_state.request_in_progress = False
    st.session_state.chat_error = "Response stopped."


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    logo_path = frontend_dir / "assets" / "bavatino-logo-white.png"
    logo_data_uri = load_png_data_uri(str(logo_path))
    st.markdown(
        f'<div class="brand-logo-wrap"><img src="{logo_data_uri}" alt="Bavatino"></div>',
        unsafe_allow_html=True,
    )
    search = st.text_input("Find a conversation", placeholder="Find a conversation", label_visibility="collapsed")
    chats = history_call(chat_history.list_chats)
    st.markdown(
        f'<div class="chat-list-heading"><span>My conversations ({len(chats)})</span></div>',
        unsafe_allow_html=True,
    )
    matching_chats = [chat for chat in chats if search.casefold() in chat["title"].casefold()]
    if not matching_chats:
        st.caption("No matching conversations." if search else "No conversations yet.")
    with st.container(key="chat_history_container"):
        for chat in matching_chats:
            updated = datetime.fromisoformat(chat["updated_at"]).astimezone().strftime("%b %d, %Y · %H:%M:%S")
            if st.button(
                f'{chat["title"]}  \n*{updated}*',
                key=f'history_{chat["id"]}',
                type="primary" if chat["id"] == st.session_state.current_chat_id else "secondary",
                use_container_width=True,
            ):
                if st.session_state.active_request:
                    stop_request()
                st.session_state.current_chat_id = chat["id"]
                st.session_state.pending_question = None
                st.session_state.pending_category = None
                st.session_state.chat_error = None
                st.rerun()
    with st.container(key="sidebar_footer"):
        if st.button("New conversation", use_container_width=True, key="new_chat", icon=":material/comment:"):
            if st.session_state.active_request:
                stop_request()
            st.session_state.messages = []
            st.session_state.current_chat_id = None
            st.session_state.pending_question = None
            st.session_state.pending_category = None
            st.session_state.chat_error = None
            st.rerun()
        st.markdown(
            '<div class="sidebar-copyright">Copyright © 2026 - All Right Reserved.</div>',
            unsafe_allow_html=True,
        )


def render_answer(data):
    """Render and persist a completed API response."""
    answer = data["answer"]
    sources = data["sources"]
    conf = data["confidence"]
    lat = data["latency_ms"]
    ok = data["ok"]
    with st.chat_message("assistant"):
        render_response_header(lat)
        st.markdown(format_answer(answer))
        render_confidence(conf)

    save_message({
        "role":    "assistant",
        "content": answer,
        "meta":    {"sources": sources, "confidence": conf, "latency_ms": lat, "ok": ok},
    })


def _request_worker(request_id, question, category):
    request = request_store()[request_id]
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={"question": question, "category": category},
            timeout=30,
        )
        response.raise_for_status()
        if not request["cancelled"].is_set():
            request["data"] = response.json()
    except requests.exceptions.ConnectionError:
        request["error"] = "Cannot reach the API. Make sure `python main.py` is running."
    except requests.exceptions.HTTPError as exc:
        issue_logger.error("Connection API request returned HTTP %s", exc.response.status_code)
        try:
            detail = exc.response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        request["error"] = f"Error: {detail or exc}"
    except Exception as exc:
        issue_logger.error("Connection API request failed: %s", type(exc).__name__)
        request["error"] = f"Error: {exc}"
    finally:
        request["complete"].set()


def finish_request(request_id):
    request = request_store().get(request_id)
    if not request:
        return
    st.session_state.active_request = None
    st.session_state.request_in_progress = False
    if request["cancelled"].is_set():
        request_store().pop(request_id, None)
        return
    st.session_state.chat_error = request["error"]
    if request["data"]:
        render_answer(request["data"])
    request_store().pop(request_id, None)


def ask_and_render(question: str, category: str | None = None):
    """Start a cancellable question request."""
    request_id = uuid.uuid4().hex
    request_store()[request_id] = {
        "cancelled": threading.Event(),
        "complete": threading.Event(),
        "data": None,
        "error": None,
        "started_at": time.monotonic(),
    }
    st.session_state.active_request = request_id
    st.session_state.request_in_progress = True
    threading.Thread(
        target=_request_worker,
        args=(request_id, question, category),
        daemon=True,
    ).start()

    request = request_store()[request_id]
    request["complete"].wait(0.05)
    if request["complete"].is_set():
        finish_request(request_id)
    else:
        st.rerun()


@st.fragment(run_every=0.15)
def processing_request():
    request_id = st.session_state.active_request
    request = request_store().get(request_id) if request_id else None
    if not request:
        return
    elapsed_seconds = time.monotonic() - request["started_at"]
    st.markdown('<div class="processing-state" aria-hidden="true"></div>', unsafe_allow_html=True)
    st.button("■", key="stop_request", help="Stop response", on_click=stop_request)
    st.markdown(
        f'<span class="processing-caption">Reasoning, please wait... in '
        f'{elapsed_seconds:.1f} seconds.</span>',
        unsafe_allow_html=True,
    )
    if request["complete"].is_set():
        finish_request(request_id)
        st.rerun(scope="app")


# ── Welcome message (only when chat is empty and no pending question) ─────────
if not st.session_state.messages and not st.session_state.pending_question:
    st.markdown(
        '<div class="main-header">'
        '<span class="welcome-eyebrow">Bavatino intelligent assistant</span>'
        '<span class="welcome-title">Hello friend,<br><span>let\'s talk.</span></span>'
        '<span class="main-subtitle">Get precise, source-based guidance for Let\'s Talk.<br>'
        'Choose a topic below or ask anything in the conversation box.</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    suggestions = load_suggestions(str(suggestions_path))
    st.markdown('<div class="suggestion-list">', unsafe_allow_html=True)
    for i, suggestion in enumerate(suggestions):
        label = suggestion["label"]
        question = suggestion["question"]
        category = suggestion["category"]
        if st.button(
            f"{label}: {question}",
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
            if "meta" in msg:
                meta = msg["meta"]
                render_response_header(
                    meta.get("latency_ms", 0),
                )
            st.markdown(format_answer(msg["content"]))
        if msg["role"] == "assistant" and "meta" in msg:
            meta = msg["meta"]
            render_confidence(
                meta.get("confidence", 0),
            )

if st.session_state.chat_error:
    with st.chat_message("assistant"):
        st.error(st.session_state.chat_error)

if st.session_state.active_request:
    processing_request()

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
if prompt := st.chat_input("Ask anything..."):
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
    '<div class="app-footer" aria-live="off">The Agent could make mistakes. Please verify carefully.</div>',
    unsafe_allow_html=True,
)

components.html(
    """
    <script>
    (function() {
        const parentWin = window.parent;
        const doc = parentWin.document;
        const activeChatId = __ACTIVE_CHAT_ID__;
        if (activeChatId) {
            parentWin.localStorage.setItem('bavatino-active-chat', activeChatId);
            const url = new URL(parentWin.location.href);
            url.searchParams.set('chat_id', activeChatId);
            parentWin.history.replaceState(null, '', url);
        } else {
            parentWin.localStorage.removeItem('bavatino-active-chat');
            const url = new URL(parentWin.location.href);
            url.searchParams.delete('chat_id');
            parentWin.history.replaceState(null, '', url);
        }
        function updateThemeButton(button, theme) {
            const isDark = theme === 'dark';
            button.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
            button.setAttribute('title', isDark ? 'Switch to light mode' : 'Switch to dark mode');
            button.setAttribute('aria-pressed', String(isDark));
            button.innerHTML = isDark
                ? '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42M17.65 17.65l1.42 1.42M2 12h2M20 12h2M4.93 19.07l1.42-1.42M17.65 6.35l1.42-1.42"></path></svg>'
                : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 14.6A8.5 8.5 0 0 1 9.4 3.5 8.5 8.5 0 1 0 20.5 14.6Z"></path></svg>';
        }
        function applyTheme(theme) {
            doc.documentElement.dataset.theme = theme;
            doc.body.dataset.theme = theme;
            parentWin.localStorage.setItem('bavatino-theme', theme);
            const button = doc.querySelector('.theme-toggle');
            if (button) updateThemeButton(button, theme);
        }
        function ensureThemeToggle() {
            const toolbar = doc.querySelector('[data-testid="stToolbar"]');
            if (!toolbar || toolbar.querySelector('.theme-toggle')) return;
            const button = doc.createElement('button');
            button.type = 'button';
            button.className = 'theme-toggle';
            const currentTheme = doc.body.dataset.theme || 'light';
            updateThemeButton(button, currentTheme);
            button.addEventListener('click', () => {
                applyTheme(doc.body.dataset.theme === 'dark' ? 'light' : 'dark');
            });
            toolbar.insertBefore(button, toolbar.firstChild);
        }
        const savedTheme = doc.documentElement.dataset.theme
            || parentWin.localStorage.getItem('bavatino-theme')
            || 'light';
        applyTheme(savedTheme === 'dark' ? 'dark' : 'light');
        function positionWelcome() {
            if (!doc.querySelector('.main-header')) return;
            const main = doc.querySelector('.stMain');
            if (main) main.scrollTop = 0;
        }
        function alignStopButton() {
            const submitBtn = doc.querySelector('[data-testid="stChatInputSubmitButton"]');
            const stopWrap = doc.querySelector('.st-key-stop_request');
            if (!submitBtn || !stopWrap) return;
            const rect = submitBtn.getBoundingClientRect();
            if (rect.width === 0 && rect.height === 0) return;
            stopWrap.style.position = 'fixed';
            stopWrap.style.top = (rect.top + rect.height / 2) + 'px';
            stopWrap.style.left = (rect.left + rect.width / 2) + 'px';
            stopWrap.style.right = 'auto';
            stopWrap.style.bottom = 'auto';
            stopWrap.style.transform = 'translate(-50%, -50%)';
            stopWrap.style.margin = '0';
            stopWrap.style.zIndex = '102';
        }
        function placeFooter() {
            const footer = doc.querySelector('.app-footer');
            const bottom = doc.querySelector('[data-testid="stBottom"]');
            if (footer && bottom && footer.parentElement !== bottom) {
                bottom.appendChild(footer);
            }
            if (footer && bottom) {
                bottom.style.paddingBottom = '26px';
                bottom.style.isolation = 'isolate';
                footer.style.zIndex = '1003';
            }
        }
        if (parentWin.__stopBtnCleanup) {
            parentWin.__stopBtnCleanup();
        }
        const mo = new MutationObserver(() => {
            ensureThemeToggle();
            alignStopButton();
            placeFooter();
        });
        mo.observe(doc.body, { childList: true, subtree: true });
        const ro = new ResizeObserver(alignStopButton);
        ro.observe(doc.body);
        parentWin.addEventListener('resize', alignStopButton);
        parentWin.addEventListener('scroll', alignStopButton, true);
        parentWin.__stopBtnCleanup = function() {
            mo.disconnect();
            ro.disconnect();
            parentWin.removeEventListener('resize', alignStopButton);
            parentWin.removeEventListener('scroll', alignStopButton, true);
        };
        ensureThemeToggle();
        placeFooter();
        alignStopButton();
        parentWin.requestAnimationFrame(alignStopButton);
        positionWelcome();
        const welcomePositioner = parentWin.setInterval(positionWelcome, 100);
        parentWin.setTimeout(
            () => parentWin.clearInterval(welcomePositioner),
            2500
        );
    })();
    </script>
    """.replace("__ACTIVE_CHAT_ID__", json.dumps(st.session_state.current_chat_id)),
    height=0,
)
