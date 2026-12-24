"""Small JSON-over-HTTPS client with timeouts, bounded retries and per-host pacing."""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

logger = logging.getLogger(__name__)

USER_AGENT = "fireline-environment/1.0"

# (status, body bytes) — injectable for fixture-based unit tests.
HttpGet = Callable[[str, float], tuple[int, bytes]]


class SourceError(RuntimeError):
    """A data source failed: unreachable, timed out, HTTP error, or invalid response."""

    def __init__(self, message: str, *, code: str, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


def default_http_get(url: str, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https hosts
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read() if exc.fp else b""


class JsonClient:
    def __init__(self, *, http_get: HttpGet | None = None, timeout_s: float = 30.0, retries: int = 2,
                 min_interval_s: float = 0.0, sleep: Callable[[float], None] = time.sleep) -> None:
        self._get = http_get or default_http_get
        self.timeout_s = timeout_s
        self.retries = retries
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._lock = threading.Lock()
        self._last = 0.0

    def get_bytes(self, base: str, params: dict[str, Any]) -> bytes:
        """GET base?params and return the raw body, for images."""
        url = f"{base}?{urllib.parse.urlencode(params, safe=',:')}" if params else base
        try:
            status, body = self._get(url, self.timeout_s)
        except (TimeoutError, OSError) as exc:  # URLError is an OSError
            raise SourceError(f"unreachable ({type(exc).__name__})", code="unreachable") from exc
        if status != 200:
            raise SourceError(f"HTTP {status}", code="http_error", status=status)
        return body

    def get_json(self, base: str, params: dict[str, Any]) -> tuple[Any, str]:
        """GET base?params → (decoded JSON, url). Retries timeouts, 429/5xx and empty bodies."""
        url = f"{base}?{urllib.parse.urlencode(params, safe=',')}" if params else base
        last_err: SourceError | None = None
        for attempt in range(self.retries + 1):
            if attempt:
                self._sleep(min(2.0 * attempt, 6.0))
            with self._lock:  # pace requests to one host (ORNL throttles bursts)
                wait = self.min_interval_s - (time.monotonic() - self._last)
                if wait > 0:
                    self._sleep(wait)
                self._last = time.monotonic()
            try:
                status, body = self._get(url, self.timeout_s)
            except (TimeoutError, socket.timeout):
                last_err = SourceError(f"timed out after {self.timeout_s:.0f} s", code="timeout")
                continue
            except (urllib.error.URLError, OSError) as exc:
                last_err = SourceError(f"unreachable ({type(exc).__name__})", code="unreachable")
                continue
            if status == 429 or status >= 500:
                last_err = SourceError(f"HTTP {status}", code="http_error", status=status)
                continue
            if not body.strip():
                last_err = SourceError(f"empty response (HTTP {status})", code="empty_response", status=status)
                continue
            try:
                data = json.loads(body)
            except ValueError:
                raise SourceError(f"invalid JSON (HTTP {status}): {body[:160]!r}", code="invalid_json",
                                  status=status) from None
            if status != 200:
                reason = data.get("reason") if isinstance(data, dict) else None
                raise SourceError(f"HTTP {status}: {reason or str(data)[:200]}", code="http_error", status=status)
            return data, url
        assert last_err is not None
        raise last_err
