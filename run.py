"""
launch.py — Single entry point
Starts the FastAPI backend and Streamlit frontend together.
Usage: python launch.py
"""

import subprocess
import sys
import time
import os
import threading
import webbrowser
from pathlib import Path
from dotenv import load_dotenv

# ── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

# ── Check API key ─────────────────────────────────────────────────────────────
# if not os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("GOOGLE_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
#    print()
#    print("ERROR: No API key found.")
#    print()
#    print("Please create a .env file in this folder with your key:")
#    print("  GOOGLE_API_KEY=your_key_here")
#    print()
#    print("Get a free DeepSeek key at: https://platform.deepseek.com")
#    print()
#    sys.exit(1)

# ── Configuration ─────────────────────────────────────────────────────────────
API_PORT       = 8000
STREAMLIT_PORT = 8501
API_URL        = f"http://localhost:{API_PORT}"
FRONTEND_URL   = f"http://localhost:{STREAMLIT_PORT}"

print()
print("=" * 55)
print("  TaskFlow FAQ Chatbot")
print("=" * 55)
print()


def run_api():
    """Start the FastAPI backend."""
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "app.api:app",
        "--host", "0.0.0.0",
        "--port", str(API_PORT),
        "--log-level", "warning",  # quiet — only show warnings+
    ])


def run_streamlit():
    """Start the Streamlit frontend."""
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "app/chatbot.py",
        "--server.port", str(STREAMLIT_PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ])


def wait_for_api(timeout=60):
    """Wait until the API is responding."""
    import urllib.request
    import urllib.error
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(f"{API_URL}/health", timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


# ── Start API in background thread ────────────────────────────────────────────
print("Starting API server...")
api_thread = threading.Thread(target=run_api, daemon=True)
api_thread.start()

# ── Wait for API to be ready ──────────────────────────────────────────────────
print("Building or loading document index (first run may take ~30 seconds)...")
if not wait_for_api(timeout=120):
    print("ERROR: API did not start in time. Check for errors above.")
    sys.exit(1)

print(f"API ready at {API_URL}")
print(f"API docs at {API_URL}/docs")

# ── Start Streamlit in background thread ──────────────────────────────────────
print()
print("Starting chatbot UI...")
ui_thread = threading.Thread(target=run_streamlit, daemon=True)
ui_thread.start()

# ── Wait a moment then open browser ──────────────────────────────────────────
time.sleep(4)
print()
print("=" * 55)
print(f"  Chatbot:  {FRONTEND_URL}")
print(f"  API docs: {API_URL}/docs")
print()
print("  Press Ctrl+C to stop.")
print("=" * 55)
print()

webbrowser.open(FRONTEND_URL)

# ── Keep running ──────────────────────────────────────────────────────────────
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print()
    print("Shutting down. Goodbye.")
