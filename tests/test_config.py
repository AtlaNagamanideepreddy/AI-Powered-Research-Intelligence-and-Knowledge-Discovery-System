# Unit tests for typed .env configuration loading, secret redaction, and missing-key errors.

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.config import MissingConfigError, load_settings


def test_load_settings_defaults_without_env_file(tmp_path: Path) -> None:
    missing_env = tmp_path / ".env"
    settings = load_settings(env_path=missing_env)

    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.8-flash"
    assert settings.openalex_api_key is None
    assert settings.semantic_scholar_api_key is None
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.demo_mode is False


def test_load_settings_from_env_and_secret_redaction(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=super-secret-gemini-value",
                "GEMINI_MODEL=gemini-3.8-flash",
                "OPENALEX_API_KEY=secret-oa-key",
                "SEMANTIC_SCHOLAR_API_KEY=",
                "EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2",
                "DEMO_MODE=1",
            ]
        ),
        encoding="utf-8",
    )

    settings = load_settings(env_path=env_file, require_gemini=True)

    assert settings.require_gemini_api_key() == "super-secret-gemini-value"
    assert settings.openalex_api_key == "secret-oa-key"
    assert settings.semantic_scholar_api_key is None
    assert settings.demo_mode is True

    # Secrets must never appear in repr, str, or safe_summary.
    assert "super-secret-gemini-value" not in repr(settings)
    assert "super-secret-gemini-value" not in str(settings)
    assert "secret-oa-key" not in repr(settings)

    summary = settings.safe_summary()
    assert summary["GEMINI_API_KEY"] is True
    assert summary["OPENALEX_API_KEY"] is True
    assert summary["SEMANTIC_SCHOLAR_API_KEY"] is False


def test_missing_required_key_raises_clear_message(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=\nOPENALEX_API_KEY=ok-key\n", encoding="utf-8")

    with pytest.raises(MissingConfigError) as exc_info:
        load_settings(env_path=env_file, require_gemini=True)

    message = str(exc_info.value)
    assert "GEMINI_API_KEY" in message
    assert ".env" in message
    assert "ok-key" not in message


def test_require_multiple_keys_lists_all_missing(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("", encoding="utf-8")

    with pytest.raises(MissingConfigError) as exc_info:
        load_settings(
            env_path=env_file,
            required_keys=["GEMINI_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"],
        )

    message = str(exc_info.value)
    assert "GEMINI_API_KEY" in message
    assert "SEMANTIC_SCHOLAR_API_KEY" in message
