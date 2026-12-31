"""Tests for key-gated LLM provider registration in the container."""

from app.core.config import Settings
from app.core.container import build_llm_registry


def _settings(**overrides: object) -> Settings:
    # _env_file=None isolates these tests from any local .env file.
    return Settings(_env_file=None, **overrides)


def test_only_mock_registered_without_keys() -> None:
    registry = build_llm_registry(_settings())
    assert registry.list_providers() == ["mock"]


def test_real_providers_registered_when_keys_present() -> None:
    registry = build_llm_registry(
        _settings(
            openai_api_key="a",
            gemini_api_key="b",
            groq_api_key="c",
        )
    )
    assert registry.list_providers() == ["gemini", "groq", "mock", "openai"]


def test_partial_keys_register_subset() -> None:
    registry = build_llm_registry(_settings(groq_api_key="c"))
    assert registry.list_providers() == ["groq", "mock"]


def test_configured_model_is_applied() -> None:
    registry = build_llm_registry(
        _settings(openai_api_key="a", openai_model="custom-openai-model")
    )
    assert registry.get("openai").default_model == "custom-openai-model"


def test_empty_and_whitespace_keys_are_not_registered() -> None:
    # Regression: a present-but-blank key (e.g. ``GROQ_API_KEY=`` in .env) must
    # NOT register a provider. Previously an empty key slipped past detection and
    # produced a confusing "provider is not registered" error downstream.
    registry = build_llm_registry(
        _settings(openai_api_key="", groq_api_key="   ", gemini_api_key="valid")
    )
    assert registry.list_providers() == ["gemini", "mock"]
