"""Tests for centralized settings and secret handling."""

from pydantic import SecretStr

from app.core.config import Settings, has_credential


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


def test_has_credential_requires_non_empty_value() -> None:
    # Regression: a present-but-blank SecretStr is not None but must count as
    # "not configured" (it is falsy because SecretStr defines __len__).
    assert has_credential(None) is False
    assert has_credential(SecretStr("")) is False
    assert has_credential(SecretStr("   ")) is False
    assert has_credential(SecretStr("real-key")) is True
