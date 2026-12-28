"""Hybrid routing: LLM classification with keyword fallback.

Tries the LLM router first. On any :class:`RoutingError` (provider error,
timeout, or invalid classification) it falls back to deterministic keyword
routing and flags the decision with ``used_keyword_fallback=True``.
"""

import time

from app.services.router import KeywordRouter
from app.services.routing.base import BaseRouter
from app.services.routing.exceptions import RoutingError
from app.services.routing.llm import LLMRouter
from app.services.routing.schemas import RoutingDecision, RoutingStrategy


class HybridRouter(BaseRouter):
    """Uses the LLM router, falling back to keyword routing on failure."""

    strategy = RoutingStrategy.HYBRID

    def __init__(self, llm_router: LLMRouter, keyword_router: KeywordRouter) -> None:
        self._llm_router = llm_router
        self._keyword_router = keyword_router

    async def decide(self, query: str) -> RoutingDecision:
        start = time.perf_counter()
        try:
            decision = await self._llm_router.decide(query)
        except RoutingError:
            # Fall back to deterministic keyword routing.
            agent = self._keyword_router.route(query)
            latency_ms = (time.perf_counter() - start) * 1000
            return RoutingDecision(
                agent=agent,
                strategy=RoutingStrategy.HYBRID,
                latency_ms=round(latency_ms, 3),
                used_keyword_fallback=True,
            )

        # LLM succeeded: report as hybrid, preserving provider/model/tokens.
        latency_ms = (time.perf_counter() - start) * 1000
        return decision.model_copy(
            update={
                "strategy": RoutingStrategy.HYBRID,
                "latency_ms": round(latency_ms, 3),
                "used_keyword_fallback": False,
            }
        )
