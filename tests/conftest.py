"""Shared pytest configuration.

Unit tests must never reach external services implicitly: disable the GIBS
capabilities warm-up thread and keep any imagery cache inside a temp dir.
Live-service checks live in tests/test_live_integration.py and are opt-in.
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("GIBS_WARMUP", "false")
os.environ.setdefault("GIBS_CACHE_DIR", tempfile.mkdtemp(prefix="fireline-gibs-test-"))
