# Shared HTTP client with timeout, retries, per-source rate limiting, SQLite caching, and ID helpers.

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlencode

import requests

from src.core.db import Database

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60
DEFAULT_USER_AGENT = "ResearchIntelligenceDiscoverySystem/1.0"
_SENSITIVE_PARAM_NAMES = {"api_key", "apikey", "key", "token", "x-api-key"}
_MAX_RETRY_AFTER_SECONDS = 60.0

_RATE_LIMIT_LOCK = threading.Lock()
_LAST_REQUEST_BY_SOURCE: dict[str, float] = {}


class APIError(RuntimeError):
    """Raised when an external academic API request fails after retries."""

    def __init__(
        self,
        source: str,
        message: str,
        *,
        status_code: Optional[int] = None,
    ) -> None:
        self.source = source
        self.status_code = status_code
        super().__init__(f"[{source}] {message}")


def redact_secrets(text: str, secrets: Sequence[Optional[str]]) -> str:
    """Replace any non-empty secret value in text with [REDACTED]."""
    redacted = text
    for secret in secrets:
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def collapse_whitespace(text: Optional[str]) -> Optional[str]:
    """Collapse runs of whitespace to single spaces; return None if blank."""
    if not text:
        return None
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return cleaned if cleaned else None


def normalize_doi(raw_doi: Optional[str]) -> Optional[str]:
    """Normalize a DOI URL or string to bare lowercase form."""
    if not raw_doi:
        return None
    value = str(raw_doi).strip()
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE)
    value = value.strip().lower()
    return value if value else None


def normalize_arxiv_id(raw_arxiv: Optional[str]) -> Optional[str]:
    """Normalize an arXiv URL or ID to its unversioned identifier."""
    if not raw_arxiv:
        return None
    value = str(raw_arxiv).strip()
    value = re.sub(r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf)/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^arxiv:\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\.pdf$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"v\d+$", "", value, flags=re.IGNORECASE)
    value = value.strip().lower()
    return value if value else None


def normalize_title(raw_title: Optional[str]) -> str:
    """Normalize a paper title for duplicate matching."""
    cleaned = collapse_whitespace(raw_title) or ""
    cleaned = cleaned.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def reset_rate_limit_state() -> None:
    """Clear tracked per-source request timestamps (useful in unit tests)."""
    with _RATE_LIMIT_LOCK:
        _LAST_REQUEST_BY_SOURCE.clear()


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    try:
        delay = float(value.strip())
    except ValueError:
        return None
    if delay < 0:
        return None
    return min(delay, _MAX_RETRY_AFTER_SECONDS)


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


class BaseAPIClient:
    """Base HTTP GET client enforcing timeout, retries, pacing, and 24-hour SQLite caching."""

    def __init__(
        self,
        source: str,
        *,
        min_interval: float = 0.0,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        cache_ttl: float = DEFAULT_CACHE_TTL_SECONDS,
        db: Optional[Database] = None,
        session: Optional[requests.Session] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        default_headers: Optional[Mapping[str, str]] = None,
        cache_only: bool = False,
    ) -> None:
        self.source = source
        self.min_interval = max(0.0, float(min_interval))
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.cache_ttl = float(cache_ttl)
        self.db = db
        self.session = session or requests.Session()
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.cache_only = bool(cache_only)
        self.default_headers: dict[str, str] = {"User-Agent": DEFAULT_USER_AGENT}
        if default_headers:
            self.default_headers.update(default_headers)

    def make_cache_key(self, url: str, params: Optional[Mapping[str, Any]] = None) -> str:
        """Build a stable SHA-256 cache key excluding sensitive query parameters."""
        filtered_params: dict[str, Any] = {}
        if params:
            for key, value in params.items():
                if key.lower() in _SENSITIVE_PARAM_NAMES:
                    continue
                if value is not None:
                    filtered_params[str(key)] = value
        encoded = json.dumps(
            {"source": self.source, "url": url, "params": filtered_params},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _wait_for_rate_limit(self) -> None:
        if self.min_interval <= 0:
            return
        with _RATE_LIMIT_LOCK:
            now = self.clock_fn()
            last = _LAST_REQUEST_BY_SOURCE.get(self.source)
            wait_seconds = 0.0
            if last is not None:
                elapsed = now - last
                if elapsed < self.min_interval:
                    wait_seconds = self.min_interval - elapsed
            if wait_seconds > 0:
                self.sleep_fn(wait_seconds)
                now = self.clock_fn()
            _LAST_REQUEST_BY_SOURCE[self.source] = now

    def _collect_secrets(
        self,
        params: Optional[Mapping[str, Any]],
        headers: Optional[Mapping[str, str]],
    ) -> list[str]:
        secrets: list[str] = []
        if params:
            for key, value in params.items():
                if key.lower() in _SENSITIVE_PARAM_NAMES and value:
                    secrets.append(str(value))
        for hdr_map in (self.default_headers, headers or {}):
            for key, value in hdr_map.items():
                if key.lower() in _SENSITIVE_PARAM_NAMES or key.lower() == "authorization":
                    if value:
                        secrets.append(str(value))
        return secrets

    def get(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        response_type: str = "json",
        use_cache: bool = True,
    ) -> Any:
        """Perform a cached, rate-limited GET request with retries on 429 and 5xx responses."""
        if response_type not in {"json", "text"}:
            raise ValueError(f"Unsupported response_type: {response_type}")

        cache_key = self.make_cache_key(url, params)
        if use_cache and self.db is not None:
            cached = self.db.get_api_cache(cache_key, max_age_seconds=self.cache_ttl)
            if cached is not None:
                if response_type == "text":
                    return cached.get("text", "") if isinstance(cached, dict) else str(cached)
                return cached

        if self.cache_only:
            raise APIError(
                self.source,
                "DEMO_MODE=1 is active and no cached response was found for this query.",
            )

        merged_headers = dict(self.default_headers)
        if headers:
            merged_headers.update(headers)
        secrets = self._collect_secrets(params, headers)

        last_error: Optional[APIError] = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.session.get(
                    url,
                    params=params,
                    headers=merged_headers,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                safe_msg = redact_secrets(str(exc), secrets)
                if params and "api_key" in {k.lower() for k in params}:
                    safe_msg = redact_secrets(
                        safe_msg, [urlencode({"api_key": params.get("api_key", "")})]
                    )
                last_error = APIError(self.source, f"Network error: {safe_msg}")
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                raise last_error from None

            status = int(response.status_code)
            if _is_retryable_status(status):
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                last_error = APIError(
                    self.source,
                    f"HTTP {status} from {url}",
                    status_code=status,
                )
                if attempt < self.max_retries:
                    delay = retry_after if retry_after is not None else float(2**attempt)
                    self.sleep_fn(delay)
                    continue
                raise last_error

            if status >= 400:
                raise APIError(
                    self.source,
                    f"HTTP {status} from {url}",
                    status_code=status,
                )

            if response_type == "text":
                payload_text = response.text
                if use_cache and self.db is not None:
                    self.db.set_api_cache(cache_key, self.source, {"text": payload_text})
                return payload_text

            try:
                payload_json = response.json()
            except ValueError as exc:
                raise APIError(self.source, f"Invalid JSON response: {exc}") from None

            if use_cache and self.db is not None:
                self.db.set_api_cache(cache_key, self.source, payload_json)
            return payload_json

        if last_error is not None:
            raise last_error
        raise APIError(self.source, f"Request failed for {url}")
