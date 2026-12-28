"""Keyword-based request router.

The router decides which agent should handle a query using a simple, explainable
keyword-matching strategy. This is deliberately lightweight for the foundation
stage; it can later be replaced by an LLM- or embedding-based router without
changing the orchestrator.

Routing rules (evaluated in order):

1. If the query contains any SQL-related keyword, route to the ``sql`` agent.
2. Else if it contains any search-related keyword, route to the ``search`` agent.
3. Otherwise fall back to the default route: the ``rag`` agent.

The default route is ``rag`` because retrieval-augmented generation is the most
general-purpose handler for open-ended knowledge questions.
"""

import time

from app.services.routing.base import BaseRouter
from app.services.routing.schemas import RoutingDecision, RoutingStrategy

# Canonical agent names used across the platform.
RAG_AGENT = "rag"
SQL_AGENT = "sql"
SEARCH_AGENT = "search"

# The documented fallback when no keywords match.
DEFAULT_ROUTE = RAG_AGENT

# Keyword sets. Lowercase; matched as substrings against the lowered query.
SQL_KEYWORDS: frozenset[str] = frozenset(
    {"sql", "database", "table", "select", "rows", "schema", "join", "column"}
)
SEARCH_KEYWORDS: frozenset[str] = frozenset(
    {"search", "web", "latest", "news", "google", "current", "today", "weather"}
)


class KeywordRouter(BaseRouter):
    """Routes queries to an agent name based on keyword matching."""

    strategy = RoutingStrategy.KEYWORD

    def route(self, query: str) -> str:
        """Select the target agent name for a query (synchronous, legacy API).

        Args:
            query: The user's query text.

        Returns:
            The name of the agent that should handle the query.
        """
        lowered = query.lower()

        if any(keyword in lowered for keyword in SQL_KEYWORDS):
            return SQL_AGENT
        if any(keyword in lowered for keyword in SEARCH_KEYWORDS):
            return SEARCH_AGENT
        return DEFAULT_ROUTE

    async def decide(self, query: str) -> RoutingDecision:
        """Return a :class:`RoutingDecision` based on keyword matching."""
        start = time.perf_counter()
        agent = self.route(query)
        latency_ms = (time.perf_counter() - start) * 1000
        return RoutingDecision(
            agent=agent,
            strategy=RoutingStrategy.KEYWORD,
            latency_ms=round(latency_ms, 3),
        )
