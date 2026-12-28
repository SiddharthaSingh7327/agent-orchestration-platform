"""Schemas for routing decisions.

A ``RoutingDecision`` is the standardized, strategy-independent result of
choosing an agent for a query. It is used internally by the orchestrator (the
public REST response contract is unchanged) and is handy for logging and tests.
"""

from enum import Enum

from pydantic import BaseModel


class RoutingStrategy(str, Enum):
    """The configured strategy used to route a query."""

    KEYWORD = "keyword"
    LLM = "llm"
    HYBRID = "hybrid"


class RoutingDecision(BaseModel):
    """The outcome of routing a single query.

    Attributes:
        agent: Selected agent name (always one of the allowed agents).
        strategy: The routing strategy that produced this decision.
        provider: LLM provider name, when an LLM was used.
        model: LLM model name, when an LLM was used.
        latency_ms: Routing time in milliseconds.
        input_tokens: Prompt tokens used by routing, when available.
        output_tokens: Completion tokens used by routing, when available.
        total_tokens: Total tokens used by routing, when available.
        used_keyword_fallback: True if keyword routing was used as a fallback.
    """

    agent: str
    strategy: RoutingStrategy
    provider: str | None = None
    model: str | None = None
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    used_keyword_fallback: bool = False
