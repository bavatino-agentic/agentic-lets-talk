"""Compatibility entry point for the backend RAG engine."""

import sys

from app.backend import rag_engine as backend_rag_engine

sys.modules[__name__] = backend_rag_engine
