"""
main.py — Single entry point
Starts the FastAPI backend and Streamlit frontend together.
Usage: python main.py
"""

import socket
import subprocess
import sys
import time
import os
import webbrowser
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError as exc:
    if exc.name != "dotenv":
        raise

    project_dir = Path(__file__).resolve().parent
    venv_candidates = [
        project_dir / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
        project_dir / ".genai_venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
    ]
    venv_python = next((path for path in venv_candidates if path.exists()), venv_candidates[0])
    current_python = Path(sys.executable).resolve()

    if venv_python.exists() and current_python != venv_python.resolve():
        print(f"Switching to project virtual environment: {venv_python}", flush=True)
        result = subprocess.run(
            [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]]
        )
        sys.exit(result.returncode)

    print(
        "ERROR: Missing dependency 'python-dotenv'. "
        "Install the project dependencies with:\n"
        f'  "{venv_python}" -m pip install -r "{project_dir / "requirements.txt"}"'
    )
    sys.exit(1)

from src.agent.issue_logging import get_issue_logger

issue_logger = get_issue_logger()

# ── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

# ── Check LLM configuration ───────────────────────────────────────────────────
llm_base_url = os.environ.get("LLM_API_BASE_URL")
llm_model = os.environ.get("LLM_MODEL")
if not llm_base_url or not llm_model:
    issue_logger.error("Launcher configuration is incomplete: LLM_API_BASE_URL or LLM_MODEL missing")
    print(
        "\nERROR: LLM API configuration is incomplete."
        + "Set LLM_API_BASE_URL and LLM_MODEL in .env:"
        + "  LLM_API_BASE_URL=https://your-provider.example/v1"
        + "  LLM_API_KEY=your_api_key_here"
        + "  LLM_MODEL=your-model-name"
    )
    sys.exit(1)

# ── Configuration ─────────────────────────────────────────────────────────────
API_PORT       = 8000
STREAMLIT_PORT = 8501
API_URL        = f"http://localhost:{API_PORT}"
FRONTEND_URL   = f"http://localhost:{STREAMLIT_PORT}"

print("\n" +"=" * 55)
print("  Let's Cook - Intelligent Proffessional Assistant.")
print("=" * 55 + "\n")

project_dir = Path(__file__).resolve().parent


def _is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if a TCP server is already accepting connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _terminate_process_tree(proc: subprocess.Popen | None) -> None:
    """Terminate a child process and any subprocesses it spawned."""
    if proc is None or proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def start_api() -> subprocess.Popen:
    """Start the FastAPI backend with auto-reload scoped to src/."""
    return subprocess.Popen([
        sys.executable, "-m", "uvicorn",
        "src.api.conn:app",
        "--host", "0.0.0.0",
        "--port", str(API_PORT),
        "--reload",
        "--reload-dir", str(project_dir / "src"),
        "--log-level", "warning",  # quiet — only show warnings+
    ])


def start_streamlit() -> subprocess.Popen:
    """Start the Streamlit frontend."""
    return subprocess.Popen([
        sys.executable, "-m", "streamlit", "run",
        str(project_dir / "src" / "frontend" / "index.py"),
        "--server.port", str(STREAMLIT_PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ])


def wait_for_api(api_proc: subprocess.Popen, timeout: int = 120) -> bool:
    """Wait until the spawned API process is responding."""
    import urllib.request
    start = time.time()
    while time.time() - start < timeout:
        if api_proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"{API_URL}/health", timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


# ── Fail fast if a stale backend is already occupying API_PORT ────────────────
if _is_port_in_use(API_PORT):
    issue_logger.error("Port %s is already in use; refusing to attach to stale API server", API_PORT)
    print(
        f"\nERROR: Port {API_PORT} is already in use by another process (likely an old API server).\n"
        "Stop it first in PowerShell, then re-run `python main.py`:\n"
        f"  Get-NetTCPConnection -LocalPort {API_PORT} -State Listen | "
        "ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }\n"
    )
    sys.exit(1)

api_proc: subprocess.Popen | None = None
ui_proc: subprocess.Popen | None = None

try:
    # ── Start API server ──────────────────────────────────────────────────────
    print("Starting API server...")
    api_proc = start_api()

    # ── Wait for API to be ready ──────────────────────────────────────────────
    print("Building or loading document index (first run may take ~30 seconds)...")
    if not wait_for_api(api_proc, timeout=120):
        issue_logger.error("API server did not become ready within 120 seconds")
        print("ERROR: API did not start in time. Check for errors above.")
        sys.exit(1)

    print(f"API ready at {API_URL}")
    print(f"API docs at {API_URL}/docs")

    # ── Start Streamlit frontend ──────────────────────────────────────────────
    print()
    print("Starting chatbot UI...")
    ui_proc = start_streamlit()

    # ── Wait a moment then open browser ───────────────────────────────────────
    time.sleep(1)
    print("\n" + "=" * 55)
    print(f"  Chatbot:  {FRONTEND_URL}")
    print(f"  API docs: {API_URL}/docs")
    print("\n     *Press Ctrl+C to stop.")
    print("=" * 55 + "\n")

    webbrowser.open(FRONTEND_URL)

    # ── Keep running ──────────────────────────────────────────────────────────
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nShutting down. See you next time.")
finally:
    _terminate_process_tree(ui_proc)
    _terminate_process_tree(api_proc)