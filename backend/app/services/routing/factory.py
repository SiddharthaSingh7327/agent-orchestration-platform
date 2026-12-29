"""Factory that builds a router from configuration.

Keeps strategy selection in one place so the container stays small. Keyword
routing is the default, preserving backward compatibility.
"""

from app.core.config import Settings
from app.llm.base import BaseLLMProvider
from app.llm.providers.fallback import FallbackLLMProvider
from app.llm.registry import LLMProviderRegistry
from app.services.router import KeywordRouter
from app.services.routing.base import BaseRouter
from app.services.routing.hybrid import HybridRouter
from app.services.routing.llm import LLMRouter
from app.services.routing.schemas import RoutingStrategy


def _parse_strategy(value: str) -> RoutingStrategy:
    try:
        return RoutingStrategy(value.lower())
    except ValueError as exc:
        allowed = ", ".join(s.value for s in RoutingStrategy)
        raise ValueError(
            f"invalid routing strategy '{value}' (allowed: {allowed})"
        ) from exc


def build_fallback_provider(
    settings: Settings, llm_registry: LLMProviderRegistry
) -> FallbackLLMProvider:
    """Build a fallback provider from the configured chain.

    Provider names that are not registered (e.g. missing API key) are skipped,
    so the chain degrades gracefully to the available providers.
    """
    names = [name.strip() for name in settings.llm_fallback_chain.split(",")]
    providers = [
        llm_registry.get(name)
        for name in names
        if name and name in llm_registry
    ]
    return FallbackLLMProvider(
        providers=providers,
        max_attempts_per_provider=settings.llm_fallback_max_attempts_per_provider,
        backoff_base_seconds=settings.llm_fallback_backoff_base_seconds,
        overall_timeout_seconds=settings.llm_fallback_overall_timeout_seconds,
    )


def _resolve_routing_provider(
    settings: Settings, llm_registry: LLMProviderRegistry
) -> tuple[BaseLLMProvider, str | None]:
    """Resolve the provider (and model override) used for LLM routing.

    Returns the fallback provider when enabled (model override cleared, since
    each provider uses its own model), otherwise the single configured provider.
    """
    if settings.llm_fallback_enabled:
        return build_fallback_provider(settings, llm_registry), None
    return llm_registry.get(settings.routing_provider), settings.routing_model


def build_router(
    settings: Settings, llm_registry: LLMProviderRegistry
) -> BaseRouter:
    """Build the configured router.

    Args:
        settings: Application settings (strategy, provider, model, fallback).
        llm_registry: Registry used to resolve the routing LLM provider(s).

    Returns:
        A ready-to-use router implementing :class:`BaseRouter`.
    """
    strategy = _parse_strategy(settings.routing_strategy)

    if strategy is RoutingStrategy.KEYWORD:
        return KeywordRouter()

    # LLM and hybrid both need a provider (single or fallback chain).
    provider, model = _resolve_routing_provider(settings, llm_registry)
    llm_router = LLMRouter(provider=provider, model=model)

    if strategy is RoutingStrategy.LLM:
        return llm_router
    return HybridRouter(llm_router=llm_router, keyword_router=KeywordRouter())
