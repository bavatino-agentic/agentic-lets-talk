import os
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.applications import Starlette
from starlette.testclient import TestClient
from streamlit.web.server.app_discovery import discover_asgi_app

from src.frontend import index as frontend_index
from src.frontend.components import ui

ROOT = Path(__file__).resolve().parents[1]


class FrontendBootTests(unittest.TestCase):
    def test_index_is_discovered_as_asgi_app(self):
        result = discover_asgi_app(ROOT / "src" / "frontend" / "index.py")
        self.assertTrue(result.is_asgi_app)
        self.assertEqual(result.import_string, "index:app")

    def test_config_toml_sets_viewer_toolbar_and_bavatino_themes(self):
        config_path = ROOT / ".streamlit" / "config.toml"
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(data["client"]["toolbarMode"], "viewer")
        self.assertEqual(data["theme"]["light"]["backgroundColor"], "#F4F2F8")
        self.assertEqual(data["theme"]["dark"]["backgroundColor"], "#120E1B")

    def test_boot_html_route_light_and_dark_cookies(self):
        test_app = Starlette(routes=frontend_index.build_boot_routes())
        client = TestClient(test_app)
        dark_client = TestClient(test_app, cookies={"bavatino-theme": "dark"})

        for route in ("/", "/index.html"):
            light_resp = client.get(route)
            self.assertEqual(light_resp.status_code, 200)
            self.assertEqual(light_resp.headers.get("cache-control"), "no-cache")
            light_html = light_resp.text
            self.assertIn("<title>Bavatino - Let's Talk</title>", light_html)
            self.assertNotIn("<title>Streamlit</title>", light_html)
            self.assertIn('id="bavatino-favicon"', light_html)
            self.assertIn('<html lang="en" data-theme="light">', light_html)
            self.assertIn('<body data-theme="light">', light_html)

            head_end = light_html.index("</head>")
            boot_css_pos = light_html.index('<style id="bavatino-boot-css">')
            self.assertLess(boot_css_pos, head_end)
            boot_css_end = light_html.index("</style>", boot_css_pos)
            boot_css = light_html[boot_css_pos:boot_css_end]
            for token in (
                "#F4F2F8",
                "#120E1B",
                '[data-testid="stSkeleton"]',
                '[data-testid="stAppDeployButton"]',
                '[data-testid="stMainMenu"]',
                "html::before",
                "html::after",
            ):
                self.assertIn(token, boot_css)
            self.assertNotIn("#0e1117", boot_css.lower())

            root_pos = light_html.index('<div id="root"></div>')
            app_css_pos = light_html.index('<style id="bavatino-app-css">')
            bridge_js_pos = light_html.index('<script id="bavatino-bridge-js">')
            self.assertGreater(app_css_pos, root_pos)
            self.assertGreater(bridge_js_pos, root_pos)

            dark_resp = dark_client.get(route)
            self.assertEqual(dark_resp.status_code, 200)
            self.assertIn('<html lang="en" data-theme="dark">', dark_resp.text)
            self.assertIn('<body data-theme="dark">', dark_resp.text)

    def test_toolbar_control_css_audit(self):
        css = (ROOT / "src" / "frontend" / "styles" / "chatbot.css").read_text(
            encoding="utf-8"
        )
        for token in (
            "[data-testid=\"stToolbar\"] > div",
            "flex: 1 1 auto;",
            "min-width: 0;",
            "width: auto;",
            '[data-testid="stSkeleton"]',
            "display: none !important;",
            '#MainMenu,\n[data-testid="stMainMenu"]',
            "pointer-events: none !important;",
            "pointer-events: auto !important;",
            '[data-testid="stToolbar"]::after',
            ".st-key-theme_toggle_toolbar",
            ".st-key-open_upload_popup",
            "right: 66px !important;",
            "right: 112px !important;",
            "z-index: 2100 !important;",
            '[data-testid="stExpandSidebarButton"]',
        ):
            self.assertIn(token, css)

    def test_asgi_boot_skips_markdown_style_and_components_html(self):
        fake_session_state = type("State", (), {"current_chat_id": "chat-123"})()
        fake_query_params = {}
        with patch.dict(os.environ, {"BAVATINO_ASGI_BOOT": "1"}), \
             patch.object(ui.st, "set_page_config") as mock_page_config, \
             patch.object(ui.st, "markdown") as mock_markdown, \
             patch.object(ui.components, "html") as mock_components_html, \
             patch.object(ui.st, "session_state", fake_session_state), \
             patch.object(ui.st, "query_params", fake_query_params):
            ui.configure_page()
            mock_page_config.assert_called_once()
            mock_markdown.assert_not_called()
            mock_components_html.assert_not_called()

            ui.render_browser_bridge()
            mock_components_html.assert_not_called()
            mock_markdown.assert_called_once()
            emitted_html = mock_markdown.call_args.args[0]
            self.assertIn("bavatino-bridge-state", emitted_html)
            self.assertIn('data-active-chat-id="chat-123"', emitted_html)
            self.assertEqual(fake_query_params.get("chat_id"), "chat-123")


if __name__ == "__main__":
    unittest.main()
