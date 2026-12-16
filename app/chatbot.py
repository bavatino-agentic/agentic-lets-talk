"""Compatibility entry point for the Streamlit frontend."""

import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parent / "frontend" / "chatbot.py"),
    run_name="__main__",
)
