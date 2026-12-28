"""Tests for the LLM router."""

import pytest

from app.llm.exceptions import ProviderAPIError, ProviderTimeoutError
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
