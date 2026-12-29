"""Tests for fallback wiring in the routing factory."""

from app.core.config import Settings
from app.llm.providers.fallback import FallbackLLMProvider
from app.llm.registry import LLMProviderRegistry
from app.services.routing.factory import build_fallback_provider, build_router
from app.services.routing.llm import LLMRouter
from tests.conftest import ScriptedLLMProvider


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def _registry(*names: str) -> LLMProviderRegistry:
    registry = LLMProviderRegistry()
    for name in names:
        registry.register(ScriptedLLMProvider(name=name, model=f"{name}-model"))
    return registry


def test_fallback_disabled_by_default_uses_single_provider() -> None:
    router = build_router(
        _settings(routing_strategy="llm", routing_provider="mock"),
        _registry("mock"),
    )
    assert isinstance(router, LLMRouter)
    assert not isinstance(router._provider, FallbackLLMProvider)
    assert router._provider.name == "mock"


def test_fallback_enabled_builds_fallback_provider() -> None:
    router = build_router(
        _settings(
            routing_strategy="llm",
            llm_fallback_enabled=True,
            llm_fallback_chain="gemini,groq,openai",
        ),
        _registry("gemini", "groq", "openai"),
    )
    assert isinstance(router, LLMRouter)
    assert isinstance(router._provider, FallbackLLMProvider)
    # Model override is cleared in fallback mode (each provider uses its own).
    assert router._model is None


def test_build_fallback_skips_unavailable_providers() -> None:
    # "ghost" is not registered and must be skipped gracefully.
    fb = build_fallback_provider(
        _settings(llm_fallback_chain="ghost,gemini,groq"),
        _registry("gemini", "groq"),
    )
    assert [p.name for p in fb._providers] == ["gemini", "groq"]


def test_fallback_preserves_chain_order() -> None:
    fb = build_fallback_provider(
        _settings(llm_fallback_chain="groq,gemini"),
        _registry("gemini", "groq"),
    )
    assert [p.name for p in fb._providers] == ["groq", "gemini"]
