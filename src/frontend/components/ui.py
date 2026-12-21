"""Shared frontend rendering, assets, and browser integration."""

import base64
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.agent.issue_logging import get_issue_logger

API_URL = "http://localhost:8000"
FRONTEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
issue_logger = get_issue_logger()


@st.cache_resource
def request_store():
    return {}


@st.cache_data
def load_png_data_uri(path: str) -> str:
    image = Path(path).read_bytes()
    return f"data:image/png;base64,{base64.b64encode(image).decode('ascii')}"


@st.cache_data
def load_suggestions(path: str):
    suggestions = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(suggestions, list) or not all(
        isinstance(item, dict)
        and all(
            isinstance(item.get(key), str) and item[key]
            for key in ("label", "question", "category")
        )
        for item in suggestions
    ):
        raise ValueError(
            "Suggestion data must contain label, question, and category strings"
        )
    return suggestions


def show_api_error(response, fallback: str) -> None:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    st.error(detail or fallback)


def configure_page() -> None:
    st.set_page_config(
        page_title="Bavatino - Let's Talk",
        page_icon=FRONTEND_DIR / "assets" / "favicon_io" / "favicon-32x32.png",
        layout="wide",
        initial_sidebar_state="auto",
    )
    favicon_path = FRONTEND_DIR / "assets" / "favicon_io" / "favicon-32x32.png"
    favicon_data_uri = load_png_data_uri(str(favicon_path))
    components.html(
        f"""
        <script>
        (function() {{
            const parentWin = window.parent;
            const theme = parentWin.localStorage.getItem('bavatino-theme') === 'dark'
                ? 'dark' : 'light';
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
    css_path = FRONTEND_DIR / "styles" / "chatbot.css"
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def render_browser_bridge() -> None:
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
            function applyTheme(theme) {
                doc.documentElement.dataset.theme = theme;
                doc.body.dataset.theme = theme;
                parentWin.localStorage.setItem('bavatino-theme', theme);
            }
            const requestedTheme = __REQUESTED_THEME__;
            const savedTheme = requestedTheme
                || doc.documentElement.dataset.theme
                || parentWin.localStorage.getItem('bavatino-theme')
                || 'light';
            applyTheme(savedTheme === 'dark' ? 'dark' : 'light');
            function bindUploadPopupTrigger() {
                if (doc.body.dataset.bavatinoUploadPopupBound === 'true') return;
                doc.body.addEventListener('click', (event) => {
                    const uploadButton = event.target.closest?.(
                        '[data-testid="stChatInput"] button[aria-label="Upload files"]'
                    );
                    if (!uploadButton) return;
                    const popupButtons = [
                        ...doc.querySelectorAll('.st-key-open_upload_popup button')
                    ].filter(button => button.isConnected);
                    const popupButton = popupButtons.at(-1);
                    if (!popupButton) return;
                    event.preventDefault();
                    event.stopPropagation();
                    event.stopImmediatePropagation();
                    parentWin.setTimeout(() => popupButton.click(), 0);
                }, true);
                doc.body.dataset.bavatinoUploadPopupBound = 'true';
            }
            bindUploadPopupTrigger();
            function positionWelcome() {
                if (!doc.querySelector('.main-header')) return;
                const main = doc.querySelector('.stMain');
                if (main) main.scrollTop = 0;
            }
            function alignComposerControls() {
                const themeControl = doc.querySelector(
                    '.st-key-theme_toggle_toolbar'
                );
                const sidebar = doc.querySelector('[data-testid="stSidebar"]');
                if (themeControl && sidebar) {
                    const sidebarRect = sidebar.getBoundingClientRect();
                    const compensation = Math.max(0, -sidebarRect.left);
                    themeControl.style.position = 'fixed';
                    themeControl.style.right = 'auto';
                    themeControl.style.left = (
                        parentWin.innerWidth - 100 + compensation
                    ) + 'px';
                    themeControl.style.width = '34px';
                }
                const submitBtn = doc.querySelector(
                    '[data-testid="stChatInputSubmitButton"]'
                );
                const stopWrap = doc.querySelector('.st-key-stop_request');
                if (submitBtn && stopWrap) {
                    const rect = submitBtn.getBoundingClientRect();
                    if (rect.width && rect.height) {
                        stopWrap.style.position = 'fixed';
                        stopWrap.style.top = (rect.top + rect.height / 2) + 'px';
                        stopWrap.style.left = (rect.left + rect.width / 2) + 'px';
                        stopWrap.style.right = 'auto';
                        stopWrap.style.bottom = 'auto';
                        stopWrap.style.transform = 'translate(-50%, -50%)';
                        stopWrap.style.margin = '0';
                        stopWrap.style.zIndex = '102';
                    }
                }
                const drawer = doc.querySelector('.st-key-knowledge_upload_drawer');
                const sidebarForDrawer = doc.querySelector('[data-testid="stSidebar"]');
                if (drawer && sidebarForDrawer) {
                    const sidebarRect = sidebarForDrawer.getBoundingClientRect();
                    const left = sidebarRect.width > 0 && sidebarRect.right > 0
                        ? sidebarRect.right : 0;
                    const width = Math.max(parentWin.innerWidth - left, 0) + 'px';
                    drawer.style.left = left + 'px';
                    drawer.style.width = width;
                }
            }
            const observer = new MutationObserver(alignComposerControls);
            observer.observe(doc.body, { childList: true, subtree: true });
            const resizeObserver = new ResizeObserver(alignComposerControls);
            resizeObserver.observe(doc.body);
            parentWin.__stopBtnCleanup?.();
            parentWin.__stopBtnCleanup = function() {
                observer.disconnect();
                resizeObserver.disconnect();
            };
            alignComposerControls();
            parentWin.requestAnimationFrame(alignComposerControls);
            positionWelcome();
            const timer = parentWin.setInterval(positionWelcome, 100);
            parentWin.setTimeout(() => parentWin.clearInterval(timer), 2500);
        })();
        </script>
        """.replace(
            "__ACTIVE_CHAT_ID__", json.dumps(st.session_state.current_chat_id)
        ).replace(
            "__REQUESTED_THEME__", json.dumps(st.session_state.ui_theme)
        ),
        height=0,
    )
