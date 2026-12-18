"""Compatibility entry point for the FastAPI backend."""

import sys

from app.backend import conn as backend_conn

sys.modules[__name__] = backend_conn
