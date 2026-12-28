"""Tests for the LLM provider registry."""

import pytest

from app.llm.providers.mock import MockLLMProvider
from app.llm.registry import (
    DuplicateProviderError,
    LLMProviderRegistry,
    ProviderNotFoundError,
)


def test_register_and_get() -> None:
    registry = LLMProviderRegistry()
    provider = MockLLMProvider()
    registry.register(provider)
    assert registry.get("mock") is provider
    assert "mock" in registry
    assert len(registry) == 1


def test_list_providers_is_sorted() -> None:
    registry = LLMProviderRegistry()
    registry.register(MockLLMProvider())
    assert registry.list_providers() == ["mock"]


def test_duplicate_registration_raises() -> None:
    registry = LLMProviderRegistry()
    registry.register(MockLLMProvider())
    with pytest.raises(DuplicateProviderError, match="mock"):
        registry.register(MockLLMProvider())


def test_get_unknown_provider_raises() -> None:
    registry = LLMProviderRegistry()
    with pytest.raises(ProviderNotFoundError, match="missing"):
        registry.get("missing")
