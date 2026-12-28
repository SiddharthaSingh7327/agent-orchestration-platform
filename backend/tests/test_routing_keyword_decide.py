"""Tests for KeywordRouter's new async decide() interface (backward compat)."""

import pytest

from app.services.router import KeywordRouter
from app.services.routing.base import BaseRouter
from app.services.routing.schemas import RoutingStrategy


def test_keyword_router_is_a_base_router() -> None:
    assert isinstance(KeywordRouter(), BaseRouter)
    assert KeywordRouter.strategy is RoutingStrategy.KEYWORD


@pytest.mark.anyio
async def test_decide_returns_keyword_decision() -> None:
    decision = await KeywordRouter().decide("show rows in the table")

    assert decision.agent == "sql"
    assert decision.strategy is RoutingStrategy.KEYWORD
    assert decision.used_keyword_fallback is False
    assert decision.provider is None
    assert decision.model is None
    assert decision.latency_ms >= 0


def test_legacy_sync_route_still_works() -> None:
    # The original synchronous API is preserved unchanged.
    assert KeywordRouter().route("explain the policy") == "rag"
