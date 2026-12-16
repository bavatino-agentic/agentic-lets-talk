"""Compatibility entry point for the FastAPI backend."""

import sys

from app.backend import api as backend_api

sys.modules[__name__] = backend_api
