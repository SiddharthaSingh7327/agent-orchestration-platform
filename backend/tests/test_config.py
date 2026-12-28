"""Tests for centralized settings and secret handling."""

from pydantic import SecretStr

from app.core.config import Settings


def test_defaults_when_unset() -> None:
    settings = Settings(_env_file=None)
    assert settings.openai_api_key is None
    assert settings.gemini_api_key is None
    assert settings.groq_api_key is None
    assert settings.default_llm_provider == "mock"
    assert settings.default_temperature == 0.7
    assert settings.default_max_tokens == 512


def test_api_keys_are_masked_in_repr() -> None:
    settings = Settings(_env_file=None, openai_api_key="super-secret-value")
    # SecretStr keeps the value out of repr/str output.
    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in str(settings)
    assert isinstance(settings.openai_api_key, SecretStr)
    # The real value is only available via explicit unwrapping.
    assert settings.openai_api_key.get_secret_value() == "super-secret-value"
