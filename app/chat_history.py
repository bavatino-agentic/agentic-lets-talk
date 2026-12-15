"""Compatibility entry point for backend chat persistence."""

import sys

from app.backend import chat_history as backend_chat_history

sys.modules[__name__] = backend_chat_history
