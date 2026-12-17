"""Backward-compatible import for the centralized gateway policy guard."""

from app.core.gateway.input_guard import guard_input


moderate_input = guard_input
