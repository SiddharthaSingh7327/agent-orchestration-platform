"""Base class for OpenAI-compatible chat-completion providers.

Both OpenAI and Groq expose the same ``chat.completions.create`` interface and
the same ``usage`` shape, so they share this implementation. Subclasses only
supply a client factory (which lazily imports the relevant SDK).

The SDK client can be injected via the constructor, which keeps the provider
fully testable offline with no SDK installed and no billable API calls.
"""

import time
from abc import abstractmethod
from typing import Any

from pydantic import SecretStr

from app.llm.base import BaseLLMProvider
from app.llm.exceptions import ProviderConfigurationError, classify_exception
from app.llm.providers._utils import build_chat_messages, unwrap_key
from app.llm.schemas import LLMRequest, LLMResponse


class OpenAICompatibleProvider(BaseLLMProvider):
    """Shared logic for providers speaking the OpenAI chat-completions API."""

    def __init__(
        self,
        name: str,
        default_model: str,
        api_key: str | SecretStr | None = None,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        super().__init__(name=name, default_model=default_model)
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    @abstractmethod
    def _create_client(self, api_key: str, timeout: float) -> Any:
        """Create and return the vendor SDK's async client."""
        raise NotImplementedError

    def _get_client(self) -> Any:
        """Return the injected client or lazily build the real SDK client."""
        if self._client is None:
            api_key = unwrap_key(self._api_key)
            if not api_key:
                raise ProviderConfigurationError(
                    f"the '{self.name}' API key is not configured"
                )
            self._client = self._create_client(api_key, self._timeout)
        return self._client

    async def generate(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        model = self.resolve_model(request)
        messages = build_chat_messages(request)

        start = time.perf_counter()
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - normalized to ProviderError
            raise classify_exception(self.name, exc) from exc
        latency_ms = (time.perf_counter() - start) * 1000

        text = ""
        choices = getattr(response, "choices", None) or []
        if choices:
            message = getattr(choices[0], "message", None)
            text = getattr(message, "content", None) or ""

        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        output_tokens = getattr(usage, "completion_tokens", None) if usage else None
        total_tokens = getattr(usage, "total_tokens", None) if usage else None

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 3),
            cost_usd=None,
        )
