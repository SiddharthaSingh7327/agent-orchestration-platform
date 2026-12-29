"""Cross-provider LLM fallback.

``FallbackLLMProvider`` wraps an ordered chain of providers (e.g. Gemini → Groq
→ OpenAI) behind the standard :class:`BaseLLMProvider` interface, so routing can
use it exactly like any single provider.

Behaviour:
- Tries providers in order. On a **recoverable** error (timeout, rate limit,
  temporary service failure) it retries the same provider up to a bounded number
  of attempts with exponential backoff, then advances to the next provider.
- On a **non-recoverable** error (bad request, auth/config) it stops immediately
  — it does not retry or fall back blindly.
- An overall timeout budget bounds the total wall-clock time across all attempts
  and backoffs.
- Each provider uses its **own** configured model; the incoming model override
  is cleared so incompatible model names are never passed between providers.
- Returns the successful provider's actual response (its `provider`/`model`
  identify the generator). If no eligible provider succeeds, raises a
  standardized, sanitized :class:`FallbackExhaustedError`.
"""

import asyncio
import time

from pydantic import BaseModel

from app.llm.base import BaseLLMProvider
from app.llm.exceptions import (
    FallbackExhaustedError,
    ProviderError,
    failure_category,
    is_recoverable,
)
from app.llm.schemas import LLMRequest, LLMResponse

FALLBACK_PROVIDER = "fallback"


class FallbackAttempt(BaseModel):
    """Execution metadata for a single provider attempt."""

    provider: str
    model: str
    latency_ms: float
    success: bool
    failure_category: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class FallbackResult(BaseModel):
    """The successful response plus the metadata of every attempt made."""

    response: LLMResponse
    attempts: list[FallbackAttempt]


class FallbackLLMProvider(BaseLLMProvider):
    """Executes a request across an ordered chain of providers."""

    def __init__(
        self,
        providers: list[BaseLLMProvider],
        max_attempts_per_provider: int = 1,
        backoff_base_seconds: float = 0.2,
        overall_timeout_seconds: float = 30.0,
        name: str = FALLBACK_PROVIDER,
    ) -> None:
        default_model = providers[0].default_model if providers else "none"
        super().__init__(name=name, default_model=default_model)
        self._providers = providers
        self._max_attempts_per_provider = max(1, max_attempts_per_provider)
        self._backoff_base_seconds = max(0.0, backoff_base_seconds)
        self._overall_timeout_seconds = overall_timeout_seconds

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """BaseLLMProvider entry point: return the successful response only."""
        return (await self.run(request)).response

    async def run(self, request: LLMRequest) -> FallbackResult:
        """Execute the chain and return the response plus attempt metadata.

        Raises:
            FallbackExhaustedError: On a non-recoverable error, an exhausted
                timeout budget, or when all eligible providers fail.
        """
        if not self._providers:
            raise FallbackExhaustedError("no eligible llm providers are configured")

        deadline = time.monotonic() + self._overall_timeout_seconds
        attempts: list[FallbackAttempt] = []

        for provider in self._providers:
            for attempt_index in range(self._max_attempts_per_provider):
                if time.monotonic() >= deadline:
                    raise FallbackExhaustedError(
                        "llm fallback exceeded its overall timeout budget",
                        attempts=attempts,
                    )

                # Each provider uses its own configured model (clear override).
                attempt_request = request.model_copy(update={"model": None})

                start = time.perf_counter()
                try:
                    response = await provider.generate(attempt_request)
                except ProviderError as exc:
                    latency_ms = (time.perf_counter() - start) * 1000
                    attempts.append(
                        FallbackAttempt(
                            provider=provider.name,
                            model=provider.default_model,
                            latency_ms=round(latency_ms, 3),
                            success=False,
                            failure_category=failure_category(exc),
                        )
                    )

                    if not is_recoverable(exc):
                        # Do not retry or fall back on non-recoverable errors.
                        raise FallbackExhaustedError(
                            "llm fallback stopped on a non-recoverable error "
                            f"({failure_category(exc)})",
                            attempts=attempts,
                        ) from exc

                    # Recoverable: back off before retrying the same provider.
                    is_last = attempt_index == self._max_attempts_per_provider - 1
                    if not is_last:
                        await self._backoff(attempt_index, deadline)
                    continue

                latency_ms = (time.perf_counter() - start) * 1000
                attempts.append(
                    FallbackAttempt(
                        provider=response.provider,
                        model=response.model,
                        latency_ms=round(latency_ms, 3),
                        success=True,
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        total_tokens=response.total_tokens,
                    )
                )
                return FallbackResult(response=response, attempts=attempts)

        raise FallbackExhaustedError("all llm providers failed", attempts=attempts)

    async def _backoff(self, attempt_index: int, deadline: float) -> None:
        """Sleep with exponential backoff, never exceeding the time budget."""
        backoff = self._backoff_base_seconds * (2**attempt_index)
        remaining = deadline - time.monotonic()
        sleep_for = min(backoff, max(remaining, 0.0))
        if sleep_for > 0:
            await asyncio.sleep(sleep_for)
