"""Tests for the LLM router."""

import pytest

from app.llm.base import BaseLLMProvider
from app.llm.exceptions import ProviderAPIError, ProviderTimeoutError
from app.llm.schemas import LLMRequest, LLMResponse
from app.services.routing.exceptions import InvalidClassificationError, RoutingError
from app.services.routing.llm import LLMRouter, _parse_agent
from app.services.routing.schemas import RoutingStrategy
from tests.conftest import ScriptedLLMProvider


@pytest.mark.anyio
@pytest.mark.parametrize("agent", ["rag", "sql", "search"])
async def test_successful_classification_for_each_agent(agent: str) -> None:
    router = LLMRouter(provider=ScriptedLLMProvider(text=agent))
    decision = await router.decide("some user query")

    assert decision.agent == agent
    assert decision.strategy is RoutingStrategy.LLM
    assert decision.used_keyword_fallback is False


@pytest.mark.anyio
async def test_classification_tolerates_surrounding_text() -> None:
    router = LLMRouter(provider=ScriptedLLMProvider(text="I think: SQL."))
    decision = await router.decide("q")
    assert decision.agent == "sql"


@pytest.mark.anyio
async def test_routing_metrics_are_populated() -> None:
    router = LLMRouter(
        provider=ScriptedLLMProvider(text="rag", name="mock", model="m1"),
    )
    decision = await router.decide("q")

    assert decision.provider == "mock"
    assert decision.model == "m1"
    assert decision.input_tokens == 5
    assert decision.output_tokens == 1
    assert decision.total_tokens == 6
    assert decision.latency_ms >= 0


@pytest.mark.anyio
async def test_model_override_is_forwarded() -> None:
    router = LLMRouter(provider=ScriptedLLMProvider(text="rag"), model="override-x")
    decision = await router.decide("q")
    assert decision.model == "override-x"


@pytest.mark.anyio
@pytest.mark.parametrize("bad_text", ["", "banana", "delete everything", "rag or sql"])
async def test_invalid_output_raises(bad_text: str) -> None:
    router = LLMRouter(provider=ScriptedLLMProvider(text=bad_text))
    with pytest.raises(InvalidClassificationError):
        await router.decide("q")


@pytest.mark.anyio
async def test_provider_error_becomes_routing_error() -> None:
    router = LLMRouter(provider=ScriptedLLMProvider(error=ProviderAPIError("boom")))
    with pytest.raises(RoutingError) as excinfo:
        await router.decide("q")
    assert "boom" not in str(excinfo.value)  # sanitized


@pytest.mark.anyio
async def test_timeout_becomes_routing_error() -> None:
    router = LLMRouter(provider=ScriptedLLMProvider(error=ProviderTimeoutError("t")))
    with pytest.raises(RoutingError):
        await router.decide("q")


def test_parse_agent_only_returns_allowed_names() -> None:
    assert _parse_agent("rag") == "rag"
    with pytest.raises(InvalidClassificationError):
        _parse_agent("rm -rf /")


class _ReasoningStarvationProvider(BaseLLMProvider):
    """Simulates a reasoning model: empty content unless the token budget is big.

    Reproduces the Groq GPT-OSS failure where reasoning tokens consume a tiny
    ``max_tokens`` budget, leaving empty content (``finish_reason='length'``).
    """

    def __init__(self, min_tokens: int, answer: str = "sql") -> None:
        super().__init__(name="groq", default_model="openai/gpt-oss-20b")
        self._min_tokens = min_tokens
        self._answer = answer

    async def generate(self, request: LLMRequest) -> LLMResponse:
        starved = request.max_tokens < self._min_tokens
        return LLMResponse(
            text="" if starved else self._answer,
            provider=self.name,
            model=self.resolve_model(request),
            input_tokens=20,
            output_tokens=request.max_tokens if starved else 25,
            total_tokens=None,
            latency_ms=1.0,
            finish_reason="length" if starved else "stop",
            reasoning_tokens=request.max_tokens if starved else 13,
        )


@pytest.mark.anyio
async def test_reasoning_model_budget_is_large_enough() -> None:
    # Regression: with the previous 8-token budget this empties content and the
    # router raised InvalidClassificationError. The current budget must succeed.
    router = LLMRouter(provider=_ReasoningStarvationProvider(min_tokens=64))
    decision = await router.decide("how many orders were placed last month?")
    assert decision.agent == "sql"


@pytest.mark.anyio
async def test_tiny_budget_reproduces_empty_content_failure() -> None:
    # Documents the original failure mode: a tiny budget starves reasoning
    # models, yielding empty content that strict validation correctly rejects.
    router = LLMRouter(provider=_ReasoningStarvationProvider(min_tokens=64), max_tokens=8)
    with pytest.raises(InvalidClassificationError):
        await router.decide("q")


def test_default_routing_budget_is_generous() -> None:
    from app.services.routing.llm import ROUTING_MAX_TOKENS

    # Must comfortably exceed a single word to leave room for reasoning tokens.
    assert ROUTING_MAX_TOKENS >= 256
