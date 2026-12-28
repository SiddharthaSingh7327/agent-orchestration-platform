"""Factory that builds a router from configuration.

Keeps strategy selection in one place so the container stays small. Keyword
routing is the default, preserving backward compatibility.
"""

from app.core.config import Settings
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


def build_router(
    settings: Settings, llm_registry: LLMProviderRegistry
) -> BaseRouter:
    """Build the configured router.

    Args:
        settings: Application settings (strategy, provider, model).
        llm_registry: Registry used to resolve the routing LLM provider.

    Returns:
        A ready-to-use router implementing :class:`BaseRouter`.
    """
    strategy = _parse_strategy(settings.routing_strategy)

    if strategy is RoutingStrategy.KEYWORD:
        return KeywordRouter()

    # LLM and hybrid both need a provider (resolved lazily from the registry).
    provider = llm_registry.get(settings.routing_provider)
    llm_router = LLMRouter(provider=provider, model=settings.routing_model)

    if strategy is RoutingStrategy.LLM:
        return llm_router
    return HybridRouter(llm_router=llm_router, keyword_router=KeywordRouter())
