"""Offline tests for the cross-provider fallback provider."""

import pytest

from app.llm.exceptions import (
    FallbackExhaustedError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderRateLimitError,
    ProviderServiceError,
    ProviderTimeoutError,
)
from app.llm.providers.fallback import FallbackLLMProvider
from app.llm.schemas import LLMRequest
from tests.conftest import ScriptedLLMProvider


def _p(name: str, model: str, **kwargs: object) -> ScriptedLLMProvider:
    return ScriptedLLMProvider(name=name, model=model, **kwargs)


def _fallback(*providers: ScriptedLLMProvider, **kwargs: object) -> FallbackLLMProvider:
    kwargs.setdefault("backoff_base_seconds", 0.0)
    return FallbackLLMProvider(providers=list(providers), **kwargs)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_primary_success() -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", text="rag"),
        _p("groq", "groq-y", text="sql"),
    )
    result = await fb.run(LLMRequest(prompt="hi"))

    assert result.response.provider == "gemini"
    assert result.response.text == "rag"
    assert len(result.attempts) == 1
    assert result.attempts[0].success is True
    assert result.attempts[0].provider == "gemini"


@pytest.mark.anyio
async def test_secondary_success_after_recoverable_error() -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", error=ProviderTimeoutError("t")),
        _p("groq", "groq-y", text="sql"),
    )
    result = await fb.run(LLMRequest(prompt="hi"))

    assert result.response.provider == "groq"  # which provider generated it
    assert [a.success for a in result.attempts] == [False, True]
    assert result.attempts[0].failure_category == "timeout"
    assert result.attempts[1].success is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error",
    [ProviderTimeoutError("t"), ProviderRateLimitError("r"), ProviderServiceError("s")],
)
async def test_recoverable_errors_trigger_fallback(error: Exception) -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", error=error),
        _p("groq", "groq-y", text="rag"),
    )
    result = await fb.run(LLMRequest(prompt="hi"))
    assert result.response.provider == "groq"


@pytest.mark.anyio
async def test_complete_failure_raises_standardized_error() -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", error=ProviderTimeoutError("t")),
        _p("groq", "groq-y", error=ProviderServiceError("s")),
    )
    with pytest.raises(FallbackExhaustedError) as excinfo:
        await fb.run(LLMRequest(prompt="hi"))

    assert "all llm providers failed" in str(excinfo.value)
    assert len(excinfo.value.attempts) == 2
    # Sanitized: no raw upstream text leaked.
    assert "t" != str(excinfo.value)


@pytest.mark.anyio
async def test_retry_limit_with_backoff() -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", error=ProviderTimeoutError("t")),
        max_attempts_per_provider=3,
    )
    with pytest.raises(FallbackExhaustedError) as excinfo:
        await fb.run(LLMRequest(prompt="hi"))

    # The single provider was retried exactly 3 times.
    assert len(excinfo.value.attempts) == 3
    assert all(a.failure_category == "timeout" for a in excinfo.value.attempts)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error",
    [ProviderAuthError("a"), ProviderBadRequestError("b")],
)
async def test_non_recoverable_error_stops_immediately(error: Exception) -> None:
    secondary = _p("groq", "groq-y", text="rag")
    fb = _fallback(_p("gemini", "gemini-x", error=error), secondary)

    with pytest.raises(FallbackExhaustedError) as excinfo:
        await fb.run(LLMRequest(prompt="hi"))

    # Only the first provider was attempted; no blind fallback.
    assert len(excinfo.value.attempts) == 1
    assert excinfo.value.attempts[0].provider == "gemini"
    assert "non-recoverable" in str(excinfo.value)


@pytest.mark.anyio
async def test_no_eligible_providers() -> None:
    fb = _fallback()  # empty chain
    with pytest.raises(FallbackExhaustedError):
        await fb.run(LLMRequest(prompt="hi"))


@pytest.mark.anyio
async def test_each_provider_uses_its_own_model() -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", error=ProviderTimeoutError("t")),
        _p("groq", "groq-y", text="rag"),
    )
    # Request carries an override that must NOT be passed between providers.
    result = await fb.run(LLMRequest(prompt="hi", model="user-requested-model"))

    assert result.response.model == "groq-y"  # provider's own configured model
    assert result.attempts[0].model == "gemini-x"
    assert result.attempts[1].model == "groq-y"


@pytest.mark.anyio
async def test_overall_timeout_budget_exhausted_upfront() -> None:
    fb = _fallback(
        _p("gemini", "gemini-x", text="rag"),
        overall_timeout_seconds=0.0,
    )
    with pytest.raises(FallbackExhaustedError) as excinfo:
        await fb.run(LLMRequest(prompt="hi"))
    assert "timeout budget" in str(excinfo.value)


@pytest.mark.anyio
async def test_overall_timeout_budget_stops_retries() -> None:
    # Large backoff but tiny budget: after the first failure the budget runs out.
    fb = FallbackLLMProvider(
        providers=[_p("gemini", "gemini-x", error=ProviderTimeoutError("t"))],
        max_attempts_per_provider=10,
        backoff_base_seconds=10.0,
        overall_timeout_seconds=0.05,
    )
    with pytest.raises(FallbackExhaustedError) as excinfo:
        await fb.run(LLMRequest(prompt="hi"))
    # Far fewer than 10 attempts because the budget cut retries short.
    assert len(excinfo.value.attempts) < 10


@pytest.mark.anyio
async def test_generate_returns_only_response() -> None:
    fb = _fallback(_p("gemini", "gemini-x", text="rag"))
    response = await fb.generate(LLMRequest(prompt="hi"))
    assert response.provider == "gemini"
    assert response.text == "rag"
