"""OpenAI provider built on the official ``openai`` async SDK.

The SDK is imported lazily so the rest of the application (and the test suite)
can run without the package installed.
"""

from typing import Any

from app.llm.providers.openai_compatible import OpenAICompatibleProvider

OPENAI_PROVIDER = "openai"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIProvider(OpenAICompatibleProvider):
    """Generates completions via OpenAI's chat-completions API."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("default_model", OPENAI_DEFAULT_MODEL)
        super().__init__(name=OPENAI_PROVIDER, **kwargs)

    def _create_client(self, api_key: str, timeout: float) -> Any:
        from openai import AsyncOpenAI

        return AsyncOpenAI(api_key=api_key, timeout=timeout)
