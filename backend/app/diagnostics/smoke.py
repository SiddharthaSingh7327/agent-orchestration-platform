"""Live provider smoke tests.

A *smoke test* sends exactly **one** small classification request to a single
real provider and reports whether it works end to end: credential loading, the
model name in use, the returned classification, latency, token consumption, and
a sanitized error if anything fails.

Design notes:
- Credentials are read from :class:`~app.core.config.Settings` and are **never**
  printed or returned; only a boolean "configured" flag is exposed.
- Routing logic is **reused** via :class:`~app.services.routing.llm.LLMRouter`
  driving a single provider. Cross-provider fallback is intentionally bypassed,
  so each provider is verified in isolation.
- The core :func:`run_smoke_test` takes an injected provider, so it is fully
  testable offline with no SDK, network, or billable call.
"""

from pydantic import BaseModel

from app.core.config import Settings, has_credential
from app.llm.base import BaseLLMProvider
from app.services.routing.exceptions import InvalidClassificationError, RoutingError
from app.services.routing.llm import LLMRouter, _parse_agent

#: Providers that can be smoke-tested independently.
SUPPORTED_PROVIDERS: tuple[str, ...] = ("gemini", "groq")

#: A single, deterministic probe query. It only needs to be clearly routable so
#: the model can return a valid classification; its label is not asserted.
DEFAULT_SMOKE_QUERY = "Summarize the key points from our internal onboarding guide."

_CREDENTIAL_ATTR: dict[str, str] = {
    "gemini": "gemini_api_key",
    "groq": "groq_api_key",
}
_MODEL_ATTR: dict[str, str] = {
    "gemini": "gemini_model",
    "groq": "groq_model",
}


class CredentialStatus(BaseModel):
    """Whether a provider's credential is loaded, plus its configured model.

    The API key value itself is never stored or exposed here.
    """

    provider: str
    configured: bool
    model: str


class DiagnosticResult(BaseModel):
    """Verbose, opt-in view of a single classification call.

    Surfaces exactly what the model returned so empty/truncated output can be
    diagnosed: the raw response text, the completion ``finish_reason``, and
    token usage (including reasoning tokens) when the provider reports them.
    Never contains credentials.
    """

    provider: str
    model: str
    raw_response_text: str
    classification: str | None = None
    classification_valid: bool = False
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    error: str | None = None


class SmokeResult(BaseModel):
    """The outcome of a single-provider smoke test.

    Token counts and latency are ``None`` when the request failed or the
    provider did not report them. ``error`` is always a sanitized, provider-safe
    message (never raw upstream text or credentials).
    """

    provider: str
    model: str
    live: bool
    ok: bool
    classification: str | None = None
    classification_valid: bool = False
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    error: str | None = None


def credential_status(settings: Settings, provider: str) -> CredentialStatus:
    """Report whether ``provider``'s credential is loaded and its model name.

    Raises:
        ValueError: If ``provider`` is not a supported smoke-test provider.
    """
    if provider not in SUPPORTED_PROVIDERS:
        allowed = ", ".join(SUPPORTED_PROVIDERS)
        raise ValueError(f"unsupported provider '{provider}' (allowed: {allowed})")
    secret = getattr(settings, _CREDENTIAL_ATTR[provider])
    return CredentialStatus(
        provider=provider,
        # A present-but-empty key (e.g. ``GROQ_API_KEY=``) is NOT configured;
        # this matches the registration check so the two never disagree.
        configured=has_credential(secret),
        model=getattr(settings, _MODEL_ATTR[provider]),
    )


async def run_smoke_test(
    provider: BaseLLMProvider,
    query: str = DEFAULT_SMOKE_QUERY,
    model: str | None = None,
) -> SmokeResult:
    """Run one classification request against a single provider.

    Uses :class:`LLMRouter` with exactly one provider (no fallback). Exactly one
    small ``generate`` call is issued. All provider/routing failures are caught
    and reported as a sanitized ``error`` rather than raised.

    Args:
        provider: The provider to exercise.
        query: The probe query (one small request).
        model: Optional model override; defaults to the provider's model.

    Returns:
        A :class:`SmokeResult` describing the outcome.
    """
    router = LLMRouter(provider=provider, model=model)
    resolved_model = model or provider.default_model

    try:
        decision = await router.decide(query)
    except InvalidClassificationError as exc:
        # The provider responded, but the output was not a valid agent name.
        return SmokeResult(
            provider=provider.name,
            model=resolved_model,
            live=True,
            ok=False,
            classification_valid=False,
            error=str(exc),
        )
    except RoutingError as exc:
        # Provider error/timeout; message is already sanitized.
        return SmokeResult(
            provider=provider.name,
            model=resolved_model,
            live=True,
            ok=False,
            classification_valid=False,
            error=str(exc),
        )

    return SmokeResult(
        provider=decision.provider or provider.name,
        model=decision.model or resolved_model,
        live=True,
        ok=True,
        classification=decision.agent,
        classification_valid=True,
        latency_ms=decision.latency_ms,
        input_tokens=decision.input_tokens,
        output_tokens=decision.output_tokens,
        total_tokens=decision.total_tokens,
    )


async def diagnose_provider(
    provider: BaseLLMProvider,
    query: str = DEFAULT_SMOKE_QUERY,
    model: str | None = None,
) -> DiagnosticResult:
    """Run one classification call and report the raw response for diagnosis.

    Issues the identical classification request the router uses (one small
    request), then shows the raw content, finish reason, and token usage —
    including reasoning tokens — so empty/truncated output can be attributed to
    reasoning-token starvation, truncation, empty content, or bad formatting.

    All provider/routing failures are captured as a sanitized ``error`` rather
    than raised. Credentials are never included.
    """
    router = LLMRouter(provider=provider, model=model)
    resolved_model = model or provider.default_model

    try:
        response = await router.classify_raw(query)
    except RoutingError as exc:
        return DiagnosticResult(
            provider=provider.name,
            model=resolved_model,
            raw_response_text="",
            error=str(exc),
        )

    # Parse with the SAME strict validator the router uses; record validity
    # without raising so the raw response is always reported.
    classification: str | None = None
    classification_valid = False
    try:
        classification = _parse_agent(response.text)
        classification_valid = True
    except InvalidClassificationError:
        classification_valid = False

    return DiagnosticResult(
        provider=response.provider or provider.name,
        model=response.model or resolved_model,
        raw_response_text=response.text,
        classification=classification,
        classification_valid=classification_valid,
        finish_reason=response.finish_reason,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        total_tokens=response.total_tokens,
        reasoning_tokens=response.reasoning_tokens,
    )
