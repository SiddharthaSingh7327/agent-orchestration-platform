"""Tests for the deterministic MockLLMProvider."""

import pytest

from app.llm.providers.mock import MockLLMProvider
from app.llm.schemas import LLMRequest


@pytest.mark.anyio
async def test_mock_generation_basic() -> None:
    provider = MockLLMProvider()
    response = await provider.generate(LLMRequest(prompt="hello world"))

    assert response.provider == "mock"
    assert response.model == "mock-1"
    assert "hello world" in response.text
    assert response.text.startswith("[MOCK-LLM:mock-1]")
    assert response.latency_ms >= 0
    assert response.cost_usd == 0.0


@pytest.mark.anyio
async def test_mock_generation_is_deterministic() -> None:
    provider = MockLLMProvider()
    request = LLMRequest(prompt="same input")
    first = await provider.generate(request)
    second = await provider.generate(request)
    # Text and token accounting are deterministic (latency may differ).
    assert first.text == second.text
    assert first.input_tokens == second.input_tokens
    assert first.output_tokens == second.output_tokens
    assert first.total_tokens == second.total_tokens


@pytest.mark.anyio
async def test_mock_token_counts_add_up() -> None:
    provider = MockLLMProvider()
    response = await provider.generate(LLMRequest(prompt="one two three"))
    assert response.input_tokens is not None
    assert response.output_tokens is not None
    assert response.total_tokens == response.input_tokens + response.output_tokens


@pytest.mark.anyio
async def test_mock_respects_model_override() -> None:
    provider = MockLLMProvider()
    response = await provider.generate(
        LLMRequest(prompt="hi", model="custom-model")
    )
    assert response.model == "custom-model"
    assert "[MOCK-LLM:custom-model]" in response.text


@pytest.mark.anyio
async def test_mock_includes_system_prompt() -> None:
    provider = MockLLMProvider()
    response = await provider.generate(
        LLMRequest(prompt="hi", system_prompt="be terse")
    )
    assert "be terse" in response.text
