"""Groq provider built on the official ``groq`` async SDK.

Groq exposes an OpenAI-compatible chat-completions API, so this reuses the
shared base class. The SDK is imported lazily.
"""

from typing import Any

from app.llm.providers.openai_compatible import OpenAICompatibleProvider

GROQ_PROVIDER = "groq"
GROQ_DEFAULT_MODEL = "llama-3.1-8b-instant"


class GroqProvider(OpenAICompatibleProvider):
    """Generates completions via Groq's OpenAI-compatible API."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("default_model", GROQ_DEFAULT_MODEL)
        super().__init__(name=GROQ_PROVIDER, **kwargs)

    def _create_client(self, api_key: str, timeout: float) -> Any:
        from groq import AsyncGroq

        return AsyncGroq(api_key=api_key, timeout=timeout)
