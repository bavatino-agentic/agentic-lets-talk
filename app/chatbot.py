"""
chatbot.py — Streamlit Chatbot Frontend
Full chat UI with message history, source display, and confidence indicator.
Run with: streamlit run app/chatbot.py
"""

import streamlit as st
import requests
import time

API_URL = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Let's Talk - Support Assistant will help you",
    page_icon  = "💬",
    layout     = "wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stChatMessage { border-radius: 12px; margin-bottom: 8px; }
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
    .status-dot-green { color: #27ae60; }
    .status-dot-red   { color: #e74c3c; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🤖 Let's Talk")
    st.markdown("---")

    # Health check
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        st.markdown("🟢 **API Connected**")
        st.caption(f"Model: `{health['model']}`")
        st.caption(f"Docs indexed: {health['chunks_indexed']}")
    except Exception:
        st.markdown("🔴 **API Offline**")
        st.caption("Start the server with: `python run.py`")
        st.stop()

    st.markdown("---")

    # Category filter
    st.markdown("**Filter by topic**")
    category = st.radio(
        label     = "Category",
        options   = ["All topics", "Pricing", "Features", "Troubleshooting"],
        index     = 0,
        label_visibility = "collapsed",
    )
    category_param = None if category == "All topics" else category.lower()

    st.markdown("---")

    # Stats
    if "messages" in st.session_state and len(st.session_state.messages) > 1:
        user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
        st.metric("Questions asked", len(user_msgs))

    # Clear chat
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Let's Talk AI Assistant · 2026 Edition")


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("💬 Let's Talk Support Assistant")
st.caption("Ask anything about pricing, features, or troubleshooting.")

# ── Initialise session state ──────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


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
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the API. Make sure `python run.py` is running.")
                return
            except Exception as e:
                st.error(f"Error: {e}")
                return

        answer  = data["answer"]
        sources = data["sources"]
        conf    = data["confidence"]
        lat     = data["latency_ms"]
        ok      = data["ok"]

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

    st.session_state.messages.append({
        "role":    "assistant",
        "content": answer,
        "meta":    {"sources": sources, "confidence": conf, "latency_ms": lat, "ok": ok},
    })


# ── Welcome message (only when chat is empty and no pending question) ─────────
if not st.session_state.messages and not st.session_state.pending_question:
    with st.chat_message("assistant"):
        st.markdown(
            "Hi! I'm the lets-talk support assistant. I can answer questions about "
            "**pricing plans**, **features**, and **troubleshooting**. What would you like to know?"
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

# ── Process pending question (from suggestion buttons) ────────────────────────
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None          # clear before rendering

    
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)
    ask_and_render(question)

# ── Chat input (typed questions) ──────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about Let's Talk..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    ask_and_render(prompt)

# ── Suggested questions (shown when chat is empty) ────────────────────────────
if not st.session_state.messages and not st.session_state.pending_question:
    st.markdown("---")
    st.markdown("**Try asking:**")
    cols = st.columns(3)
    suggestions = [
        "How many projects on the free tier?",
        "How much does the Pro plan cost?",
        "Does the free tier include Jira?",
        "Can I recover a deleted task?",
        "Is there a free trial?",
        "How do I reset my password?",
    ]
    for i, s in enumerate(suggestions):
        if cols[i % 3].button(s, use_container_width=True, key=f"sug_{i}"):
            #st.session_state.messages.append({"role": "user", "content": s})
            st.session_state.pending_question = s     # set pending, don't rerun
            st.rerun()
