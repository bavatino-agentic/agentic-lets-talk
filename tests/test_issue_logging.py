import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import requests
from fastapi.testclient import TestClient
from openai import NotFoundError
from streamlit.testing.v1 import AppTest

from app.backend import chat_history
from app.core import issue_logging


class IssueLoggingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.log_path = Path(cls.temp_dir.name) / "issue.log"
        cls.path_patch = patch.object(issue_logging, "ISSUE_LOG_PATH", cls.log_path)
        cls.path_patch.start()
        cls.history_patch = patch.object(
            chat_history, "DATABASE_PATH", Path(cls.temp_dir.name) / "chat_history.sqlite3"
        )
        cls.history_patch.start()
        cls.logger = logging.getLogger("lets_talk.issues")
        for handler in cls.logger.handlers[:]:
            cls.logger.removeHandler(handler)
            handler.close()
        from app import api
        cls.api = api

    @classmethod
    def tearDownClass(cls):
        for handler in cls.logger.handlers[:]:
            cls.logger.removeHandler(handler)
            handler.close()
        cls.path_patch.stop()
        cls.history_patch.stop()
        cls.temp_dir.cleanup()

    def test_api_logs_provider_failure_without_request_content(self):
        response = httpx.Response(404, request=httpx.Request("POST", "https://example.test"))
        error = NotFoundError("sensitive provider detail", response=response, body=None)
        engine = unittest.mock.Mock()
        engine.model = "test-model"
        engine.query.side_effect = error
        with patch.object(self.api, "get_engine", return_value=engine):
            with TestClient(self.api.app) as client:
                result = client.post("/query", json={"question": "private question"})
        self.assertEqual(result.status_code, 503)
        self.assertIn("sensitive provider detail", result.json()["detail"])
        log = self.log_path.read_text(encoding="utf-8")
        self.assertIn("LLM API returned HTTP 404", log)
        self.assertIn("API request returned HTTP 503", log)
        self.assertNotIn("private question", log)
        self.assertNotIn("sensitive provider detail", log)

    def test_chatbot_logs_http_failure_without_response_details(self):
        response = requests.Response()
        response.status_code = 503
        response.url = "http://localhost:8000/query"
        response._content = b'{"detail":"sensitive provider detail"}'
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "chatbot.py")).run()
        with patch("requests.post", return_value=response):
            app.chat_input[0].set_value("private question").run()
        self.assertFalse(app.exception)
        self.assertIn("sensitive provider detail", app.error[0].value)
        log = self.log_path.read_text(encoding="utf-8")
        self.assertIn("Chatbot API request returned HTTP 503", log)
        self.assertNotIn("private question", log)
        self.assertNotIn("sensitive provider detail", log)


if __name__ == "__main__":
    unittest.main()
