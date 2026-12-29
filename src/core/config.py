# Typed application settings loaded from .env without exposing secret keys.

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence, Union

from dotenv import dotenv_values
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_KEY_ENV_TO_FIELD: dict[str, str] = {
    "GEMINI_API_KEY": "gemini_api_key",
    "OPENALEX_API_KEY": "openalex_api_key",
    "SEMANTIC_SCHOLAR_API_KEY": "semantic_scholar_api_key",
}


class MissingConfigError(ValueError):
    """Raised when one or more required configuration keys are missing."""


def _clean_optional_str(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _parse_bool(value: Optional[Union[str, bool]]) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Typed application settings with secret redaction."""

    gemini_api_key: Optional[str] = Field(default=None, repr=False)
    gemini_model: str = "gemini-3.8-flash"
    openalex_api_key: Optional[str] = Field(default=None, repr=False)
    semantic_scholar_api_key: Optional[str] = Field(default=None, repr=False)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    data_dir: Path = Path("data")
    db_path: Path = Path("data/research.db")
    pdfs_dir: Path = Path("data/pdfs")
    demo_mode: bool = False

    @field_validator("gemini_api_key", "openalex_api_key", "semantic_scholar_api_key", mode="before")
    @classmethod
    def _normalize_secret(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_str(value)

    @field_validator("gemini_model", mode="before")
    @classmethod
    def _normalize_gemini_model(cls, value: Optional[str]) -> str:
        cleaned = _clean_optional_str(value)
        return cleaned or "gemini-3.8-flash"

    @field_validator("embedding_model", mode="before")
    @classmethod
    def _normalize_embedding_model(cls, value: Optional[str]) -> str:
        cleaned = _clean_optional_str(value)
        return cleaned or "sentence-transformers/all-MiniLM-L6-v2"

    def __repr__(self) -> str:
        return (
            "Settings("
            f"gemini_api_key={'***' if self.gemini_api_key else None!r}, "
            f"gemini_model={self.gemini_model!r}, "
            f"openalex_api_key={'***' if self.openalex_api_key else None!r}, "
            f"semantic_scholar_api_key={'***' if self.semantic_scholar_api_key else None!r}, "
            f"embedding_model={self.embedding_model!r}, "
            f"data_dir={self.data_dir!r}, "
            f"db_path={self.db_path!r}, "
            f"pdfs_dir={self.pdfs_dir!r}, "
            f"demo_mode={self.demo_mode!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def safe_summary(self) -> dict[str, Union[str, bool]]:
        """Return a non-secret status summary safe for logs and UI."""
        return {
            "GEMINI_API_KEY": bool(self.gemini_api_key),
            "GEMINI_MODEL": self.gemini_model,
            "OPENALEX_API_KEY": bool(self.openalex_api_key),
            "SEMANTIC_SCHOLAR_API_KEY": bool(self.semantic_scholar_api_key),
            "EMBEDDING_MODEL": self.embedding_model,
            "DEMO_MODE": self.demo_mode,
        }

    def require_keys(self, keys: Sequence[str]) -> None:
        """Ensure every requested environment key is present and non-empty."""
        missing: list[str] = []
        for env_name in keys:
            field_name = _KEY_ENV_TO_FIELD.get(env_name, env_name.lower())
            val = getattr(self, field_name, None)
            if not val:
                missing.append(env_name)
        if missing:
            joined = ", ".join(missing)
            raise MissingConfigError(
                f"Missing required configuration key(s) in .env: {joined}. "
                "Copy '.env.example' to '.env' and set the missing value(s)."
            )

    def require_key(self, env_name: str) -> str:
        """Return a required configuration key value or raise MissingConfigError."""
        self.require_keys([env_name])
        field_name = _KEY_ENV_TO_FIELD.get(env_name, env_name.lower())
        return str(getattr(self, field_name))

    def require_gemini_api_key(self) -> str:
        """Return GEMINI_API_KEY or raise a clear MissingConfigError."""
        return self.require_key("GEMINI_API_KEY")


def load_settings(
    env_path: Optional[Union[Path, str]] = None,
    *,
    required_keys: Sequence[str] = (),
    require_gemini: bool = False,
) -> Settings:
    """Load typed settings from a .env file and validate any required keys."""
    if env_path is not None:
        resolved_env = Path(env_path)
        env_map: dict[str, Optional[str]] = (
            dict(dotenv_values(resolved_env)) if resolved_env.exists() else {}
        )
        allow_os_fallback = False
        default_env_exists = True
    else:
        default_env = PROJECT_ROOT / ".env"
        default_env_exists = default_env.exists()
        env_map = dict(dotenv_values(default_env)) if default_env_exists else {}
        allow_os_fallback = True

    def get_val(key: str) -> Optional[str]:
        val = _clean_optional_str(env_map.get(key))
        if val is None and allow_os_fallback and (
            key not in _KEY_ENV_TO_FIELD or not default_env_exists
        ):
            val = _clean_optional_str(os.environ.get(key))
        return val

    data_dir = Path(get_val("DATA_DIR") or "data")
    db_path = Path(get_val("DB_PATH") or str(data_dir / "research.db"))
    pdfs_dir = Path(get_val("PDFS_DIR") or str(data_dir / "pdfs"))

    settings = Settings(
        gemini_api_key=get_val("GEMINI_API_KEY"),
        gemini_model=get_val("GEMINI_MODEL") or "gemini-3.8-flash",
        openalex_api_key=get_val("OPENALEX_API_KEY"),
        semantic_scholar_api_key=get_val("SEMANTIC_SCHOLAR_API_KEY"),
        embedding_model=get_val("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2",
        data_dir=data_dir,
        db_path=db_path,
        pdfs_dir=pdfs_dir,
        demo_mode=_parse_bool(get_val("DEMO_MODE")),
    )

    needed = list(required_keys)
    if require_gemini and "GEMINI_API_KEY" not in needed:
        needed.append("GEMINI_API_KEY")
    if needed:
        settings.require_keys(needed)

    return settings
