"""Tests for the hybrid router (LLM with keyword fallback)."""

import pytest

from app.llm.exceptions import ProviderTimeoutError
from app.services.router import KeywordRouter
from app.services.routing.hybrid import HybridRouter
from app.services.routing.llm import LLMRouter
from app.services.routing.schemas import RoutingStrategy
from tests.conftest import ScriptedLLMProvider


def _hybrid(provider: ScriptedLLMProvider) -> HybridRouter:
    return HybridRouter(
        llm_router=LLMRouter(provider=provider),
        keyword_router=KeywordRouter(),
    )


@pytest.mark.anyio
async def test_hybrid_uses_llm_when_successful() -> None:
    router = _hybrid(ScriptedLLMProvider(text="search"))
    decision = await router.decide("completely ambiguous phrasing")

    assert decision.agent == "search"
    assert decision.strategy is RoutingStrategy.HYBRID
    assert decision.used_keyword_fallback is False
    assert decision.provider == "mock"


@pytest.mark.anyio
async def test_hybrid_falls_back_on_provider_timeout() -> None:
    router = _hybrid(ScriptedLLMProvider(error=ProviderTimeoutError("t")))
    # Keyword routing should pick sql from "table".
    decision = await router.decide("show rows in the table")

    assert decision.agent == "sql"
    assert decision.strategy is RoutingStrategy.HYBRID
    assert decision.used_keyword_fallback is True
    assert decision.provider is None


@pytest.mark.anyio
async def test_hybrid_falls_back_on_invalid_classification() -> None:
    router = _hybrid(ScriptedLLMProvider(text="not-a-valid-agent"))
    decision = await router.decide("tell me something interesting")

    assert decision.agent == "rag"  # keyword default route
    assert decision.used_keyword_fallback is True
