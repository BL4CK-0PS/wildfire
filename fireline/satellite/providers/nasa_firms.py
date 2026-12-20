"""Official NASA FIRMS Area CSV API client.

Endpoint format:
    GET https://firms.modaps.eosdis.nasa.gov/api/area/csv/{MAP_KEY}/{SOURCE}/{WEST},{SOUTH},{EAST},{NORTH}/{DAY_RANGE}

Reliability & security guarantees:
- Reads credentials exclusively from SatelliteConfig (populated from NASA_FIRMS_MAP_KEY).
- Never logs or includes the API key in URLs, exceptions, or returned objects.
- Bounded request timeout and bounded exponential backoff on transient failures.
- Never retries authentication errors (HTTP 401/403 or FIRMS invalid-key responses).
"""

from __future__ import annotations

import logging
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Callable

from ..config import (
    MAX_FIRMS_DAY_RANGE,
    SUPPORTED_VIIRS_SOURCES,
    BoundingBox,
    SatelliteConfig,
    scrub_secret,
)
from ..models import ProviderFetchResult

logger = logging.getLogger(__name__)


class FirmsError(RuntimeError):
    """Base error for NASA FIRMS provider failures (messages are always scrubbed)."""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class FirmsConfigError(FirmsError):
    """Missing API key or invalid source/bounding-box/day-range configuration."""


class FirmsAuthError(FirmsError):
    """Invalid or unauthorized NASA FIRMS MAP_KEY (never retried)."""


class FirmsRateLimitError(FirmsError):
    """HTTP 429 rate-limit response from NASA FIRMS."""


class FirmsHTTPError(FirmsError):
    """Non-success HTTP status returned by NASA FIRMS."""


class FirmsTimeoutError(FirmsError):
    """Network request timed out."""


class FirmsConnectionError(FirmsError):
    """DNS, TLS, or socket failure contacting NASA FIRMS."""


class FirmsInvalidResponseError(FirmsError):
    """Unexpected non-CSV response body returned by NASA FIRMS."""


# Signature: (url, timeout_s) -> (http_status, body_text, headers_dict)
HttpGetFn = Callable[[str, float], tuple[int, str, dict[str, str]]]


def _default_http_get(url: str, timeout_s: float) -> tuple[int, str, dict[str, str]]:
    req = urllib.request.Request(
        url,
        method="GET",
        headers={
            "Accept": "text/csv, text/plain;q=0.9, */*;q=0.1",
            "User-Agent": "TheFireline-SatelliteIngest/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        status = int(getattr(resp, "status", 200))
        headers = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read().decode("utf-8", errors="replace")
        return status, body, headers


def _check_text_error_payload(body: str, api_key: str | None) -> None:
    """Detect FIRMS plain-text error messages sometimes returned with HTTP 200."""
    sample = body.strip("\ufeff \t\r\n")
    if not sample:
        return
    first_line = sample.splitlines()[0].strip()
    lower = first_line.lower()

    if lower.startswith(("<!doctype", "<html", "{", "[")):
        raise FirmsInvalidResponseError(
            "NASA FIRMS returned non-CSV content (HTML/JSON).",
            status_code=200,
            retryable=False,
        )

    if "invalid map_key" in lower or "unauthorized" in lower or "map_key" in lower and "invalid" in lower:
        raise FirmsAuthError(
            "NASA FIRMS rejected the configured MAP_KEY.",
            status_code=401,
            retryable=False,
        )

    if "rate limit" in lower or "transaction limit" in lower or "exceeded" in lower:
        raise FirmsRateLimitError(
            scrub_secret(f"NASA FIRMS rate/transaction limit reached: {first_line[:160]}", api_key),
            status_code=429,
            retryable=True,
        )

    if (
        "invalid day" in lower
        or "maximum number of days" in lower
        or "invalid area" in lower
        or "invalid source" in lower
        or (lower.startswith("error") and "," not in first_line)
    ):
        raise FirmsInvalidResponseError(
            scrub_secret(f"NASA FIRMS returned error payload: {first_line[:160]}", api_key),
            status_code=200,
            retryable=False,
        )


def _count_csv_data_rows(raw_csv: str) -> int:
    lines = [ln for ln in raw_csv.strip("\ufeff \t\r\n").splitlines() if ln.strip()]
    return max(0, len(lines) - 1) if lines else 0


class NasaFirmsProvider:
    """HTTP client for NASA FIRMS VIIRS NRT active-fire area CSV API."""

    def __init__(
        self,
        config: SatelliteConfig | None = None,
        *,
        http_get: HttpGetFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or SatelliteConfig.from_env()
        self._http_get = http_get or _default_http_get
        self._sleep = sleep_fn

    def build_url(self, source: str, bbox: BoundingBox, day_range: int) -> str:
        if not self.config.is_configured or not self.config.api_key:
            raise FirmsConfigError("NASA_FIRMS_MAP_KEY is not configured.", retryable=False)
        if source not in SUPPORTED_VIIRS_SOURCES:
            raise FirmsConfigError(
                f"Unsupported FIRMS source '{source}'. Expected one of {', '.join(SUPPORTED_VIIRS_SOURCES)}.",
                retryable=False,
            )
        if not (1 <= int(day_range) <= MAX_FIRMS_DAY_RANGE):
            raise FirmsConfigError(
                f"day_range must be between 1 and {MAX_FIRMS_DAY_RANGE}.",
                retryable=False,
            )
        return (
            f"{self.config.base_url}/{self.config.api_key}/{source}/"
            f"{bbox.as_firms_param()}/{int(day_range)}"
        )

    def redact_url(self, url: str) -> str:
        return scrub_secret(url, self.config.api_key)

    def _backoff_delay(self, attempt: int, retry_after_header: str | None = None) -> float:
        if retry_after_header:
            try:
                parsed = float(retry_after_header.strip())
                if parsed > 0:
                    return min(parsed, self.config.backoff_max_s)
            except ValueError:
                pass
        return min(self.config.backoff_base_s * (2 ** attempt), self.config.backoff_max_s)

    def fetch_data_availability(self) -> dict[str, dict[str, str]]:
        """Query FIRMS for the date range each dataset currently covers (single attempt)."""
        if not self.config.is_configured or not self.config.api_key:
            raise FirmsConfigError("NASA_FIRMS_MAP_KEY is not configured.", retryable=False)
        url = f"{availability_url_from_area_url(self.config.base_url)}/{self.config.api_key}/all"
        try:
            status, body, _headers = self._http_get(url, self.config.timeout_s)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            try:
                body = exc.read(512).decode("utf-8", errors="replace")
            except Exception:
                body = ""
            exc.close()
        except (TimeoutError, socket.timeout):
            raise FirmsTimeoutError("FIRMS data_availability request timed out.", retryable=True) from None
        except (urllib.error.URLError, OSError) as exc:
            raise FirmsConnectionError(
                scrub_secret(f"FIRMS data_availability connection failed: {str(exc)[:120]}", self.config.api_key),
                retryable=True,
            ) from None
        if status in (401, 403) or (status == 400 and "map_key" in body.lower()):
            raise FirmsAuthError(f"NASA FIRMS rejected the MAP_KEY (HTTP {status}).", status_code=status)
        if status != 200:
            raise FirmsHTTPError(f"FIRMS data_availability failed (HTTP {status}).", status_code=status)
        _check_text_error_payload(body, self.config.api_key)
        return parse_data_availability_csv(body)

    def fetch_area_csv(
        self,
        source: str,
        *,
        bbox: BoundingBox | None = None,
        day_range: int | None = None,
    ) -> ProviderFetchResult:
        """Fetch raw active-fire CSV observations for a source and bounding box."""
        resolved_bbox = bbox or self.config.bbox
        resolved_days = self.config.day_range if day_range is None else int(day_range)
        url = self.build_url(source, resolved_bbox, resolved_days)
        safe_url = self.redact_url(url)

        last_error: FirmsError | None = None
        max_attempts = 1 + int(self.config.max_retries)

        for attempt in range(max_attempts):
            started = time.monotonic()
            retry_after: str | None = None
            try:
                status, body, headers = self._http_get(url, self.config.timeout_s)
                retry_after = headers.get("retry-after")
                latency_ms = round((time.monotonic() - started) * 1000.0, 2)

                if status in (401, 403) or (status == 400 and "map_key" in body.lower()):
                    raise FirmsAuthError(
                        f"NASA FIRMS authentication failed (HTTP {status}).",
                        status_code=status,
                        retryable=False,
                    )
                if status == 429:
                    raise FirmsRateLimitError(
                        "NASA FIRMS rate limit exceeded (HTTP 429).",
                        status_code=429,
                        retryable=True,
                    )
                if status >= 500:
                    raise FirmsHTTPError(
                        f"NASA FIRMS server error (HTTP {status}).",
                        status_code=status,
                        retryable=True,
                    )
                if status >= 400:
                    raise FirmsHTTPError(
                        f"NASA FIRMS request rejected (HTTP {status}).",
                        status_code=status,
                        retryable=False,
                    )

                _check_text_error_payload(body, self.config.api_key)

                return ProviderFetchResult(
                    source=source,
                    raw_csv=body,
                    row_count=_count_csv_data_rows(body),
                    http_status=status,
                    fetched_at=datetime.now(timezone.utc).isoformat(),
                    latency_ms=latency_ms,
                )

            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                err_body = ""
                try:
                    err_body = exc.read(512).decode("utf-8", errors="replace")
                except Exception:
                    pass
                try:
                    exc.close()
                except Exception:
                    pass
                if code in (401, 403) or (code == 400 and "map_key" in err_body.lower()):
                    raise FirmsAuthError(
                        f"NASA FIRMS authentication failed (HTTP {code}).",
                        status_code=code,
                        retryable=False,
                    ) from None
                if code == 429:
                    last_error = FirmsRateLimitError(
                        "NASA FIRMS rate limit exceeded (HTTP 429).",
                        status_code=429,
                        retryable=True,
                    )
                elif code >= 500:
                    last_error = FirmsHTTPError(
                        f"NASA FIRMS server error (HTTP {code}).",
                        status_code=code,
                        retryable=True,
                    )
                else:
                    raise FirmsHTTPError(
                        scrub_secret(f"NASA FIRMS request rejected (HTTP {code}).", self.config.api_key),
                        status_code=code,
                        retryable=False,
                    ) from None

            except (TimeoutError, socket.timeout):
                last_error = FirmsTimeoutError(
                    f"NASA FIRMS request timed out after {self.config.timeout_s}s.",
                    retryable=True,
                )

            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    last_error = FirmsTimeoutError(
                        f"NASA FIRMS request timed out after {self.config.timeout_s}s.",
                        retryable=True,
                    )
                else:
                    reason_text = scrub_secret(str(exc.reason), self.config.api_key)
                    last_error = FirmsConnectionError(
                        f"Connection to NASA FIRMS failed: {reason_text[:160]}",
                        retryable=True,
                    )

            except FirmsError as exc:
                if not exc.retryable:
                    raise
                last_error = exc

            except OSError as exc:
                err_text = scrub_secret(str(exc), self.config.api_key)
                last_error = FirmsConnectionError(
                    f"Network error contacting NASA FIRMS: {err_text[:160]}",
                    retryable=True,
                )

            if attempt < max_attempts - 1 and last_error is not None and last_error.retryable:
                delay = self._backoff_delay(attempt, retry_after)
                logger.warning(
                    "FIRMS fetch attempt %d/%d failed for %s (%s); retrying in %.2fs.",
                    attempt + 1,
                    max_attempts,
                    safe_url,
                    type(last_error).__name__,
                    delay,
                )
                self._sleep(delay)
            else:
                break

        if last_error is not None:
            raise last_error
        raise FirmsError("NASA FIRMS fetch failed without explicit error.")


def availability_url_from_area_url(area_base_url: str) -> str:
    """Derive the official FIRMS data_availability CSV base from the Area API base URL."""
    base = area_base_url.rstrip("/")
    if base.endswith("/area/csv"):
        return base[: -len("/area/csv")] + "/data_availability/csv"
    return base.rsplit("/api/", 1)[0] + "/api/data_availability/csv"


def parse_data_availability_csv(body: str) -> dict[str, dict[str, str]]:
    """Parse `data_id,min_date,max_date` rows; malformed rows are skipped."""
    import csv
    import io

    text = body.strip("\ufeff \t\r\n")
    if not text:
        return {}
    reader = csv.DictReader(io.StringIO(text))
    fields = {f.strip().lower() for f in (reader.fieldnames or [])}
    if not {"data_id", "min_date", "max_date"} <= fields:
        raise FirmsInvalidResponseError("FIRMS data_availability response lacks expected columns.", status_code=200)
    out: dict[str, dict[str, str]] = {}
    for row in reader:
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        try:
            min_d = datetime.strptime(r["min_date"], "%Y-%m-%d").date().isoformat()
            max_d = datetime.strptime(r["max_date"], "%Y-%m-%d").date().isoformat()
        except (KeyError, ValueError):
            continue
        if r.get("data_id"):
            out[r["data_id"].upper()] = {"min_date": min_d, "max_date": max_d}
    return out


