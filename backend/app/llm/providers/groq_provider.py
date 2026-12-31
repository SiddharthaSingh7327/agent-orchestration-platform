"""Groq provider built on the official ``groq`` async SDK.

Groq exposes an OpenAI-compatible chat-completions API, so this reuses the
shared base class. The SDK is imported lazily.
"""

from typing import Any

from app.llm.providers.openai_compatible import OpenAICompatibleProvider
from app.llm.schemas import LLMRequest

GROQ_PROVIDER = "groq"
# Current production model (llama-3.1-8b-instant was shut down on 2026-08-16
# for free/developer tiers; Groq recommends openai/gpt-oss-20b as replacement).
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"

# GPT-OSS models on Groq are reasoning models: they spend completion tokens on
# hidden reasoning before emitting content, and those tokens count against the
# token budget. Requesting low reasoning effort keeps reasoning small so a short
# classification does not exhaust the budget and return empty content. Only
# GPT-OSS accepts this parameter (others reject it with a 400), so it is scoped
# by model id. See https://console.groq.com/docs/reasoning.
_REASONING_MODEL_PREFIXES = ("openai/gpt-oss-", "gpt-oss-")
REASONING_EFFORT = "low"


class GroqProvider(OpenAICompatibleProvider):
    """Generates completions via Groq's OpenAI-compatible API."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("default_model", GROQ_DEFAULT_MODEL)
        super().__init__(name=GROQ_PROVIDER, **kwargs)

    def _create_client(self, api_key: str, timeout: float) -> Any:
        from groq import AsyncGroq

        return AsyncGroq(api_key=api_key, timeout=timeout)

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        return model.startswith(_REASONING_MODEL_PREFIXES)

    def _extra_create_kwargs(
        self, model: str, request: LLMRequest
    ) -> dict[str, Any]:
        if self._is_reasoning_model(model):
            return {"reasoning_effort": REASONING_EFFORT}
        return {}
