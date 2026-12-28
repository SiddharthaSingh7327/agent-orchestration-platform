"""Deterministic mock LLM provider for offline development and testing.

The mock performs no network calls. For a given request it always returns the
same text, so it is safe to assert on in tests. Token counts are computed with a
simple, explicit word-count tokenizer (clearly a mock, not a vendor tokenizer),
and cost is reported as 0.0 because the mock is free to run.
"""

import time

from app.llm.base import BaseLLMProvider
from app.llm.schemas import LLMRequest, LLMResponse

MOCK_PROVIDER = "mock"
MOCK_DEFAULT_MODEL = "mock-1"


def _count_tokens(text: str) -> int:
    """Deterministic, mock token count based on whitespace-separated words."""
    return len(text.split())


class MockLLMProvider(BaseLLMProvider):
    """A provider that echoes a deterministic, clearly-labelled response."""

    def __init__(self, default_model: str = MOCK_DEFAULT_MODEL) -> None:
        super().__init__(name=MOCK_PROVIDER, default_model=default_model)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        model = self.resolve_model(request)

        system_part = (
            f"[system: {request.system_prompt}] " if request.system_prompt else ""
        )
        text = f"[MOCK-LLM:{model}] {system_part}response to: {request.prompt}"

        input_text = f"{request.system_prompt or ''} {request.prompt}"
        input_tokens = _count_tokens(input_text)
        output_tokens = _count_tokens(text)
        latency_ms = (time.perf_counter() - start) * 1000

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            latency_ms=round(latency_ms, 3),
            cost_usd=0.0,
        )
