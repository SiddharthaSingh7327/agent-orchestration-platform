"""Tests for the LLM request/response schemas."""

import pytest
from pydantic import ValidationError

from app.llm.schemas import LLMRequest, LLMResponse


def test_request_defaults() -> None:
    request = LLMRequest(prompt="hello")
    assert request.prompt == "hello"
    assert request.system_prompt is None
    assert request.model is None
    assert request.temperature == 0.7
    assert request.max_tokens == 512


def test_request_strips_prompt() -> None:
    assert LLMRequest(prompt="  hi  ").prompt == "hi"


def test_request_accepts_overrides() -> None:
    request = LLMRequest(
        prompt="hi",
        system_prompt="be concise",
        model="gpt-x",
        temperature=0.0,
        max_tokens=16,
    )
    assert request.system_prompt == "be concise"
    assert request.model == "gpt-x"
    assert request.temperature == 0.0
    assert request.max_tokens == 16


@pytest.mark.parametrize("bad_prompt", ["", "   ", "\n\t"])
def test_empty_prompt_is_rejected(bad_prompt: str) -> None:
    with pytest.raises(ValidationError):
        LLMRequest(prompt=bad_prompt)


@pytest.mark.parametrize("bad_temp", [-0.1, 2.1])
def test_temperature_out_of_range_is_rejected(bad_temp: float) -> None:
    with pytest.raises(ValidationError):
        LLMRequest(prompt="hi", temperature=bad_temp)


@pytest.mark.parametrize("bad_tokens", [0, -5])
def test_non_positive_max_tokens_is_rejected(bad_tokens: int) -> None:
    with pytest.raises(ValidationError):
        LLMRequest(prompt="hi", max_tokens=bad_tokens)


def test_response_allows_null_usage_and_cost() -> None:
    response = LLMResponse(
        text="out",
        provider="mock",
        model="mock-1",
        latency_ms=1.0,
    )
    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.total_tokens is None
    assert response.cost_usd is None


def test_response_full_fields() -> None:
    response = LLMResponse(
        text="out",
        provider="mock",
        model="mock-1",
        input_tokens=3,
        output_tokens=5,
        total_tokens=8,
        latency_ms=2.5,
        cost_usd=0.0,
    )
    assert response.total_tokens == 8
    assert response.cost_usd == 0.0
