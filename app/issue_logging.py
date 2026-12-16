"""Compatibility entry point for shared runtime logging."""

import sys

from app.core import issue_logging as core_issue_logging

sys.modules[__name__] = core_issue_logging
