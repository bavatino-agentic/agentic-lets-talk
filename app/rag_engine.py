"""Compatibility entry point for the backend RAG engine."""

import sys

from app.core import rag_engine as core_rag_engine

sys.modules[__name__] = core_rag_engine
