"""Tests for the real LLM providers using mocked SDK clients.

No SDKs are installed and no network/billable calls are made: every provider is
constructed with an injected fake async client whose return values and errors we
control.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.llm.exceptions import (
    ProviderAPIError,
    ProviderConfigurationError,
    ProviderTimeoutError,
)
from app.llm.providers.gemini_provider import GeminiProvider
from app.llm.providers.groq_provider import GroqProvider
from app.llm.providers.openai_provider import OpenAIProvider
from app.llm.schemas import LLMRequest


# --- Fake SDK response/client builders -------------------------------------


def _openai_style_response(
    content: str = "hello from provider",
    prompt_tokens: int | None = 11,
    completion_tokens: int | None = 7,
    total_tokens: int | None = 18,
    finish_reason: str = "stop",
    reasoning_tokens: int | None = None,
) -> SimpleNamespace:
    usage = None
    if prompt_tokens is not None:
        details = (
            SimpleNamespace(reasoning_tokens=reasoning_tokens)
            if reasoning_tokens is not None
            else None
        )
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            completion_tokens_details=details,
        )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _openai_style_client(create: AsyncMock) -> SimpleNamespace:
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


def _gemini_style_client(generate: AsyncMock) -> SimpleNamespace:
    return SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    )


class _FakeTimeoutError(Exception):
    """Named to be classified as a timeout by class-name matching."""


_FakeTimeoutError.__name__ = "APITimeoutError"


class _FakeUpstreamError(Exception):
    """A generic SDK error."""


_FakeUpstreamError.__name__ = "APIStatusError"


# --- OpenAI / Groq (OpenAI-compatible) -------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("provider_cls", "name", "default_model"),
    [
        (OpenAIProvider, "openai", "gpt-4o-mini"),
        (GroqProvider, "groq", "openai/gpt-oss-20b"),
    ],
)
async def test_openai_compatible_success(provider_cls, name, default_model) -> None:
    create = AsyncMock(return_value=_openai_style_response())
    provider = provider_cls(api_key="test-key", client=_openai_style_client(create))

    response = await provider.generate(LLMRequest(prompt="hi", system_prompt="be nice"))

    assert response.provider == name
    assert response.model == default_model
    assert response.text == "hello from provider"
    assert response.input_tokens == 11
    assert response.output_tokens == 7
    assert response.total_tokens == 18
    assert response.cost_usd is None
    assert response.latency_ms >= 0

    # System + user messages were forwarded correctly.
    _, kwargs = create.call_args
    assert kwargs["model"] == default_model
    assert kwargs["messages"][0] == {"role": "system", "content": "be nice"}
    assert kwargs["messages"][1] == {"role": "user", "content": "hi"}


@pytest.mark.anyio
async def test_groq_sends_reasoning_effort_for_gpt_oss() -> None:
    # Regression: GPT-OSS reasoning models need low reasoning effort so a short
    # classification does not exhaust the token budget and return empty content.
    create = AsyncMock(return_value=_openai_style_response(content="sql"))
    provider = GroqProvider(api_key="k", client=_openai_style_client(create))

    await provider.generate(LLMRequest(prompt="hi"))

    assert create.call_args.kwargs["model"] == "openai/gpt-oss-20b"
    assert create.call_args.kwargs["reasoning_effort"] == "low"


@pytest.mark.anyio
async def test_groq_omits_reasoning_effort_for_non_reasoning_model() -> None:
    # Non-GPT-OSS models reject reasoning_effort with a 400, so it must not be
    # sent for them.
    create = AsyncMock(return_value=_openai_style_response(content="sql"))
    provider = GroqProvider(
        api_key="k", default_model="llama-3.3-70b", client=_openai_style_client(create)
    )

    await provider.generate(LLMRequest(prompt="hi"))

    assert "reasoning_effort" not in create.call_args.kwargs


@pytest.mark.anyio
async def test_openai_does_not_send_reasoning_effort() -> None:
    create = AsyncMock(return_value=_openai_style_response())
    provider = OpenAIProvider(api_key="k", client=_openai_style_client(create))

    await provider.generate(LLMRequest(prompt="hi"))

    assert "reasoning_effort" not in create.call_args.kwargs


@pytest.mark.anyio
async def test_openai_compatible_extracts_finish_reason_and_reasoning_tokens() -> None:
    create = AsyncMock(
        return_value=_openai_style_response(
            content="", finish_reason="length", reasoning_tokens=8
        )
    )
    provider = GroqProvider(api_key="k", client=_openai_style_client(create))

    response = await provider.generate(LLMRequest(prompt="hi"))

    assert response.finish_reason == "length"
    assert response.reasoning_tokens == 8
    assert response.text == ""


@pytest.mark.anyio
async def test_openai_model_override() -> None:
    create = AsyncMock(return_value=_openai_style_response())
    provider = OpenAIProvider(api_key="k", client=_openai_style_client(create))

    response = await provider.generate(LLMRequest(prompt="hi", model="gpt-4o"))

    assert response.model == "gpt-4o"
    assert create.call_args.kwargs["model"] == "gpt-4o"


@pytest.mark.anyio
async def test_openai_missing_usage_returns_none() -> None:
    create = AsyncMock(return_value=_openai_style_response(prompt_tokens=None))
    provider = OpenAIProvider(api_key="k", client=_openai_style_client(create))

    response = await provider.generate(LLMRequest(prompt="hi"))

    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.total_tokens is None


@pytest.mark.anyio
async def test_openai_timeout_is_normalized() -> None:
    create = AsyncMock(side_effect=_FakeTimeoutError())
    provider = OpenAIProvider(api_key="k", client=_openai_style_client(create))

    with pytest.raises(ProviderTimeoutError):
        await provider.generate(LLMRequest(prompt="hi"))


@pytest.mark.anyio
async def test_groq_api_error_is_normalized() -> None:
    create = AsyncMock(side_effect=_FakeUpstreamError("secret-ish detail"))
    provider = GroqProvider(api_key="k", client=_openai_style_client(create))

    with pytest.raises(ProviderAPIError) as excinfo:
        await provider.generate(LLMRequest(prompt="hi"))
    # The upstream message is never surfaced in the standardized error.
    assert "secret-ish detail" not in str(excinfo.value)


@pytest.mark.anyio
async def test_missing_api_key_raises_configuration_error() -> None:
    provider = OpenAIProvider(api_key=None)  # no injected client either
    with pytest.raises(ProviderConfigurationError):
        await provider.generate(LLMRequest(prompt="hi"))


# --- Gemini -----------------------------------------------------------------


@pytest.mark.anyio
async def test_gemini_success_and_token_extraction() -> None:
    gemini_response = SimpleNamespace(
        text="hello from gemini",
        usage_metadata=SimpleNamespace(
            prompt_token_count=4,
            candidates_token_count=6,
            total_token_count=10,
        ),
    )
    generate = AsyncMock(return_value=gemini_response)
    provider = GeminiProvider(api_key="k", client=_gemini_style_client(generate))

    response = await provider.generate(
        LLMRequest(prompt="hi", system_prompt="be terse", model="gemini-1.5-pro")
    )

    assert response.provider == "gemini"
    assert response.model == "gemini-1.5-pro"
    assert response.text == "hello from gemini"
    assert response.input_tokens == 4
    assert response.output_tokens == 6
    assert response.total_tokens == 10
    assert response.cost_usd is None

    kwargs = generate.call_args.kwargs
    assert kwargs["model"] == "gemini-1.5-pro"
    assert kwargs["contents"] == "hi"
    assert kwargs["config"]["system_instruction"] == "be terse"
    assert kwargs["config"]["max_output_tokens"] == 512


@pytest.mark.anyio
async def test_gemini_timeout_is_normalized() -> None:
    generate = AsyncMock(side_effect=_FakeTimeoutError())
    provider = GeminiProvider(api_key="k", client=_gemini_style_client(generate))

    with pytest.raises(ProviderTimeoutError):
        await provider.generate(LLMRequest(prompt="hi"))


@pytest.mark.anyio
async def test_gemini_missing_credentials() -> None:
    provider = GeminiProvider(api_key=None)
    with pytest.raises(ProviderConfigurationError):
        await provider.generate(LLMRequest(prompt="hi"))
