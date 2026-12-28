"""Tests for the router factory and container wiring."""

import pytest

from app.core.config import Settings
from app.core.container import build_orchestrator
from app.llm.registry import LLMProviderRegistry
from app.services.router import KeywordRouter
from app.services.routing.factory import build_router
from app.services.routing.hybrid import HybridRouter
from app.services.routing.llm import LLMRouter
from tests.conftest import ScriptedLLMProvider


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def _registry_with_mock() -> LLMProviderRegistry:
    registry = LLMProviderRegistry()
    registry.register(ScriptedLLMProvider(text="rag"))
    return registry


def test_default_strategy_is_keyword() -> None:
    router = build_router(_settings(), _registry_with_mock())
    assert isinstance(router, KeywordRouter)


def test_llm_strategy_builds_llm_router() -> None:
    router = build_router(
        _settings(routing_strategy="llm", routing_provider="mock"),
        _registry_with_mock(),
    )
    assert isinstance(router, LLMRouter)


def test_hybrid_strategy_builds_hybrid_router() -> None:
    router = build_router(
        _settings(routing_strategy="hybrid", routing_provider="mock"),
        _registry_with_mock(),
    )
    assert isinstance(router, HybridRouter)


def test_invalid_strategy_raises() -> None:
    with pytest.raises(ValueError, match="invalid routing strategy"):
        build_router(_settings(routing_strategy="nonsense"), _registry_with_mock())


def test_build_orchestrator_defaults_to_keyword() -> None:
    orchestrator = build_orchestrator(_settings())
    # Internal check: the default orchestrator uses a keyword router.
    assert isinstance(orchestrator._router, KeywordRouter)
