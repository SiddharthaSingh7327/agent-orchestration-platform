"""Offline tests for the provider smoke-test diagnostics.

No real SDK, network, or billable call is made: the core logic is exercised
with injected providers, and the CLI is driven without ``--live`` (dry run) or
with a fake registry provider.
"""

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.diagnostics import cli
from app.diagnostics.smoke import (
    SUPPORTED_PROVIDERS,
    credential_status,
    diagnose_provider,
    run_smoke_test,
)
from app.llm.base import BaseLLMProvider
from app.llm.exceptions import ProviderTimeoutError
from app.llm.schemas import LLMRequest, LLMResponse
from tests.conftest import ScriptedLLMProvider


class _EmptyReasoningProvider(BaseLLMProvider):
    """Reasoning model that spends the whole budget on reasoning: empty content."""

    def __init__(self) -> None:
        super().__init__(name="groq", default_model="openai/gpt-oss-20b")

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            text="",
            provider=self.name,
            model=self.resolve_model(request),
            input_tokens=20,
            output_tokens=request.max_tokens,
            total_tokens=20 + request.max_tokens,
            latency_ms=1.0,
            finish_reason="length",
            reasoning_tokens=request.max_tokens,
        )


def _settings(**overrides: object) -> Settings:
    # Ignore any real .env so the test environment is deterministic.
    return Settings(_env_file=None, **overrides)


# --- credential status (never exposes the key) -----------------------------


def test_credential_status_reports_configured_without_value() -> None:
    settings = _settings(gemini_api_key=SecretStr("secret-value"))
    status = credential_status(settings, "gemini")

    assert status.configured is True
    assert status.provider == "gemini"
    # The secret value must not leak through the model.
    assert "secret-value" not in status.model
    assert "secret-value" not in repr(status)


def test_credential_status_not_configured() -> None:
    status = credential_status(_settings(), "groq")
    assert status.configured is False


def test_credential_status_empty_key_is_not_configured() -> None:
    # Regression: a present-but-empty key (e.g. ``GROQ_API_KEY=`` in .env) was
    # reported as "loaded" because the check used ``is not None``. It must now be
    # reported as NOT configured, matching build_llm_registry().
    assert credential_status(_settings(groq_api_key=""), "groq").configured is False
    assert (
        credential_status(_settings(groq_api_key="   "), "groq").configured is False
    )


def test_credential_status_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError):
        credential_status(_settings(), "openai")


def test_supported_providers_are_gemini_and_groq() -> None:
    assert set(SUPPORTED_PROVIDERS) == {"gemini", "groq"}


# --- run_smoke_test (offline, injected providers) --------------------------


@pytest.mark.anyio
async def test_smoke_test_success_reports_metrics() -> None:
    provider = ScriptedLLMProvider(text="sql", name="gemini", usage=(7, 2, 9))
    result = await run_smoke_test(provider, query="how many rows are in orders?")

    assert result.ok is True
    assert result.provider == "gemini"
    assert result.classification == "sql"
    assert result.classification_valid is True
    assert result.total_tokens == 9
    assert result.latency_ms is not None
    assert result.error is None


@pytest.mark.anyio
async def test_smoke_test_invalid_classification() -> None:
    provider = ScriptedLLMProvider(text="definitely-not-an-agent", name="groq")
    result = await run_smoke_test(provider)

    assert result.ok is False
    assert result.classification_valid is False
    assert result.classification is None
    assert result.error  # sanitized message present


@pytest.mark.anyio
async def test_smoke_test_provider_error_is_sanitized() -> None:
    provider = ScriptedLLMProvider(
        name="gemini", error=ProviderTimeoutError("the 'gemini' request timed out")
    )
    result = await run_smoke_test(provider)

    assert result.ok is False
    assert result.latency_ms is None
    assert result.total_tokens is None
    # No raw upstream text / keys — just the sanitized routing message.
    assert result.error == "llm routing provider call failed"


@pytest.mark.anyio
async def test_smoke_test_model_override() -> None:
    provider = ScriptedLLMProvider(text="search", name="groq", model="default-model")
    result = await run_smoke_test(provider, model="override-model")

    assert result.ok is True
    assert result.model == "override-model"


# --- diagnostic mode (offline) ---------------------------------------------


@pytest.mark.anyio
async def test_diagnose_success_reports_raw_response() -> None:
    provider = ScriptedLLMProvider(text="sql", name="groq")
    result = await diagnose_provider(provider, query="count the orders")

    assert result.classification == "sql"
    assert result.classification_valid is True
    assert result.raw_response_text == "sql"
    assert result.error is None


@pytest.mark.anyio
async def test_diagnose_surfaces_empty_content_from_reasoning() -> None:
    # Regression: reproduces the confirmed Groq GPT-OSS failure. The diagnostic
    # must show empty content, finish_reason='length', and reasoning tokens so
    # the cause (reasoning-token starvation) is visible, while strict validation
    # still (correctly) reports the classification as invalid.
    result = await diagnose_provider(_EmptyReasoningProvider())

    assert result.classification_valid is False
    assert result.classification is None
    assert result.raw_response_text == ""
    assert result.finish_reason == "length"
    assert result.reasoning_tokens is not None and result.reasoning_tokens > 0
    assert result.error is None  # the call itself succeeded; content was empty


# --- CLI (offline / dry run) -----------------------------------------------


def test_cli_dry_run_makes_no_call(monkeypatch, capsys) -> None:
    # Pretend gemini is configured, but omit --live: no API call should happen.
    secret = "super-secret-key-xyz-123"
    monkeypatch.setattr(
        cli, "Settings", lambda: _settings(gemini_api_key=SecretStr(secret))
    )

    def _boom(*_args, **_kwargs):  # pragma: no cover - must not be called
        raise AssertionError("no provider registry should be built in a dry run")

    monkeypatch.setattr(cli, "build_llm_registry", _boom)

    result = cli.main(["--provider", "gemini"])
    out = capsys.readouterr().out

    assert result is None
    assert "dry run only" in out
    assert "key=loaded" in out
    # The secret value is never printed.
    assert secret not in out


def test_cli_reports_missing_credential(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "Settings", lambda: _settings())
    result = cli.main(["--provider", "groq", "--live"])
    out = capsys.readouterr().out

    assert result is None
    assert "missing or empty" in out


def test_cli_empty_key_is_informative_and_builds_no_registry(
    monkeypatch, capsys
) -> None:
    # Regression: an empty key + --live must NOT reach the registry (which would
    # raise the misleading "provider is not registered"); it reports clearly.
    monkeypatch.setattr(cli, "Settings", lambda: _settings(groq_api_key=""))

    def _boom(*_args, **_kwargs):  # pragma: no cover - must not be called
        raise AssertionError("registry must not be built for an empty key")

    monkeypatch.setattr(cli, "build_llm_registry", _boom)

    result = cli.main(["--provider", "groq", "--live"])
    out = capsys.readouterr().out

    assert result is None
    assert "missing or empty" in out
    assert "not registered" not in out  # no misleading downstream error
    # The preamble shows groq as MISSING, consistent with registration.
    assert "groq    key=MISSING" in out


def test_cli_live_with_fake_registry(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli, "Settings", lambda: _settings(groq_api_key=SecretStr("k"))
    )

    class _FakeRegistry:
        def get(self, name: str) -> ScriptedLLMProvider:
            return ScriptedLLMProvider(text="rag", name=name)

    monkeypatch.setattr(cli, "build_llm_registry", lambda _settings: _FakeRegistry())

    result = cli.main(["--provider", "groq", "--live"])
    out = capsys.readouterr().out

    assert result is not None
    assert result.ok is True
    assert result.classification == "rag"
    assert "status=OK" in out


def test_cli_diagnose_shows_finish_reason_and_hint(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        cli, "Settings", lambda: _settings(groq_api_key=SecretStr("k"))
    )

    class _FakeRegistry:
        def get(self, name: str) -> _EmptyReasoningProvider:
            return _EmptyReasoningProvider()

    monkeypatch.setattr(cli, "build_llm_registry", lambda _settings: _FakeRegistry())

    result = cli.main(["--provider", "groq", "--live", "--diagnose"])
    out = capsys.readouterr().out

    assert result is not None
    assert result.finish_reason == "length"
    assert result.classification_valid is False
    assert "finish_reason=length" in out
    assert "reasoning=" in out
    assert "hint:" in out  # explains the token-budget exhaustion
