# Google Gemini structured-output client with retries, SQLite caching, friendly quota errors, and FakeClient for tests.

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable, Optional, Sequence, Type, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from src.api.base import redact_secrets
from src.core.config import Settings, load_settings
from src.core.db import Database

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MAX_RETRIES = 3


class GeminiError(RuntimeError):
    """Base error raised when a Gemini API call fails."""


class GeminiQuotaError(GeminiError):
    """Raised when Gemini rate limits or free-tier quota are exhausted."""


def compute_llm_cache_key(prompt: str, model: str, schema: Type[BaseModel]) -> str:
    """Compute a stable SHA-256 cache key from prompt, model, and Pydantic JSON schema."""
    payload = json.dumps(
        {
            "prompt": prompt,
            "model": model,
            "schema_name": schema.__name__,
            "schema": schema.model_json_schema(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_quota_or_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")
    )


def _is_retryable_server_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int) and (code == 429 or 500 <= code < 600):
        return True
    msg = str(exc).lower()
    return any(token in msg for token in ("500", "502", "503", "504", "unavailable", "timeout"))


class GeminiClient:
    """Structured-output Gemini client with SQLite caching and retries on 429 / invalid JSON."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        settings: Optional[Settings] = None,
        db: Optional[Database] = None,
        max_retries: int = DEFAULT_GEMINI_MAX_RETRIES,
        sleep_fn: Callable[[float], None] = time.sleep,
        sdk_client: Optional[Any] = None,
        cache_only: Optional[bool] = None,
    ) -> None:
        active_settings = settings or load_settings()
        self.api_key = api_key or active_settings.gemini_api_key
        self.model = model or active_settings.gemini_model
        self.db = db
        self.max_retries = max(0, int(max_retries))
        self.sleep_fn = sleep_fn
        self._sdk_client = sdk_client
        self.cache_only = (
            bool(cache_only) if cache_only is not None else bool(active_settings.demo_mode)
        )

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        if not self.api_key:
            raise GeminiError(
                "Missing GEMINI_API_KEY in .env. Copy '.env.example' to '.env' and set GEMINI_API_KEY."
            )
        self._sdk_client = genai.Client(api_key=self.api_key)
        return self._sdk_client

    def _call_model(self, prompt: str, schema: Type[T]) -> Any:
        sdk = self._get_sdk_client()
        config = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
        )
        return sdk.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

    @staticmethod
    def _parse_response(response: Any, schema: Type[T]) -> T:
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if isinstance(parsed, schema):
                return parsed
            return schema.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if isinstance(raw_text, str) and raw_text.strip():
            return schema.model_validate_json(raw_text)

        raise ValueError("Gemini returned an empty or unparseable response.")

    def generate(self, prompt: str, schema: Type[T], *, use_cache: bool = True) -> T:
        """Generate a validated Pydantic object from Gemini, using SQLite cache and retries."""
        cache_key = compute_llm_cache_key(prompt, self.model, schema)
        if use_cache and self.db is not None:
            cached_json = self.db.get_llm_cache(cache_key)
            if cached_json is not None:
                try:
                    return schema.model_validate_json(cached_json)
                except ValidationError:
                    pass

        if self.cache_only:
            raise GeminiError(
                "DEMO_MODE=1 is active and no cached Gemini response was found for this request."
            )

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._call_model(prompt, schema)
                result = self._parse_response(response, schema)
                if use_cache and self.db is not None:
                    self.db.set_llm_cache(
                        cache_key,
                        self.model,
                        schema.__name__,
                        result.model_dump_json(),
                    )
                return result
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                raise GeminiError(
                    f"Gemini returned invalid structured JSON after {self.max_retries + 1} attempts: {exc}"
                ) from None
            except genai_errors.APIError as exc:
                last_exc = exc
                safe_err = redact_secrets(str(exc), [self.api_key])
                is_quota = _is_quota_or_rate_limit_error(exc)
                if (is_quota or _is_retryable_server_error(exc)) and attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                if is_quota:
                    raise GeminiQuotaError(
                        "Gemini API rate limit or free-tier quota exceeded. "
                        "Wait a moment or check your Gemini quota before retrying."
                    ) from None
                raise GeminiError(f"Gemini API error: {safe_err}") from None
            except Exception as exc:
                last_exc = exc
                safe_err = redact_secrets(str(exc), [self.api_key])
                is_quota = _is_quota_or_rate_limit_error(exc)
                if (is_quota or _is_retryable_server_error(exc)) and attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                if is_quota:
                    raise GeminiQuotaError(
                        "Gemini API rate limit or free-tier quota exceeded. "
                        "Wait a moment or check your Gemini quota before retrying."
                    ) from None
                raise GeminiError(f"Gemini request failed: {safe_err}") from None

        raise GeminiError(f"Gemini request failed: {last_exc}")


class FakeClient:
    """Offline deterministic Gemini replacement for unit and end-to-end tests."""

    def __init__(
        self,
        responses: Optional[Sequence[Any]] = None,
        *,
        responder: Optional[Callable[[str, Type[BaseModel]], Any]] = None,
        model: str = "fake-gemini-model",
        db: Optional[Database] = None,
        max_retries: int = DEFAULT_GEMINI_MAX_RETRIES,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._queue = list(responses or [])
        self._responder = responder
        self.model = model
        self.db = db
        self.max_retries = max(0, int(max_retries))
        self.sleep_fn = sleep_fn or (lambda _s: None)
        self.prompts: list[str] = []
        self.calls: int = 0

    def generate(self, prompt: str, schema: Type[T], *, use_cache: bool = True) -> T:
        """Return a validated schema instance from queued/callable fake responses."""
        self.prompts.append(prompt)
        cache_key = compute_llm_cache_key(prompt, self.model, schema)
        if use_cache and self.db is not None:
            cached_json = self.db.get_llm_cache(cache_key)
            if cached_json is not None:
                try:
                    return schema.model_validate_json(cached_json)
                except ValidationError:
                    pass

        for attempt in range(self.max_retries + 1):
            self.calls += 1
            if self._queue:
                outcome = self._queue.pop(0)
            elif self._responder is not None:
                outcome = self._responder(prompt, schema)
            else:
                raise GeminiError("FakeClient has no responses configured.")

            if isinstance(outcome, Exception):
                is_quota = _is_quota_or_rate_limit_error(outcome)
                if (is_quota or _is_retryable_server_error(outcome)) and attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                if is_quota:
                    raise GeminiQuotaError(
                        "Gemini API rate limit or free-tier quota exceeded. "
                        "Wait a moment or check your Gemini quota before retrying."
                    ) from None
                raise GeminiError(str(outcome)) from None

            try:
                if isinstance(outcome, schema):
                    result = outcome
                elif isinstance(outcome, BaseModel):
                    result = schema.model_validate(outcome.model_dump())
                elif isinstance(outcome, str):
                    result = schema.model_validate_json(outcome)
                elif isinstance(outcome, dict):
                    result = schema.model_validate(outcome)
                else:
                    raise ValueError(f"Unsupported FakeClient outcome type: {type(outcome)}")
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                if attempt < self.max_retries:
                    self.sleep_fn(float(2**attempt))
                    continue
                raise GeminiError(
                    f"Gemini returned invalid structured JSON after {self.max_retries + 1} attempts: {exc}"
                ) from None

            if use_cache and self.db is not None:
                self.db.set_llm_cache(
                    cache_key,
                    self.model,
                    schema.__name__,
                    result.model_dump_json(),
                )
            return result

        raise GeminiError("FakeClient exhausted retries.")
