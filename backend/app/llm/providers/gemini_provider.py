"""Gemini provider built on the official ``google-genai`` async SDK.

Uses the asynchronous ``client.aio.models.generate_content`` API. The SDK is
imported lazily, and the client can be injected for offline testing.
"""

import time
from typing import Any

from pydantic import SecretStr

from app.llm.base import BaseLLMProvider
from app.llm.exceptions import ProviderConfigurationError, classify_exception
from app.llm.providers._utils import unwrap_key
from app.llm.schemas import LLMRequest, LLMResponse

GEMINI_PROVIDER = "gemini"
# Current GA model (gemini-1.5-flash was retired on 2025-09-29).
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"


class GeminiProvider(BaseLLMProvider):
    """Generates completions via Google's Gemini (google-genai) API."""

    def __init__(
        self,
        default_model: str = GEMINI_DEFAULT_MODEL,
        api_key: str | SecretStr | None = None,
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        super().__init__(name=GEMINI_PROVIDER, default_model=default_model)
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    def _get_client(self) -> Any:
        """Return the injected client or lazily build the real SDK client."""
        if self._client is None:
            api_key = unwrap_key(self._api_key)
            if not api_key:
                raise ProviderConfigurationError(
                    f"the '{self.name}' API key is not configured"
                )
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=api_key,
                # google-genai expresses the timeout in milliseconds.
                http_options=types.HttpOptions(timeout=int(self._timeout * 1000)),
            )
        return self._client

    async def generate(self, request: LLMRequest) -> LLMResponse:
        client = self._get_client()
        model = self.resolve_model(request)

        # Passed as a plain dict so no SDK types import is needed at call time.
        config: dict[str, Any] = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_tokens,
        }
        if request.system_prompt:
            config["system_instruction"] = request.system_prompt

        start = time.perf_counter()
        try:
            response = await client.aio.models.generate_content(
                model=model,
                contents=request.prompt,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 - normalized to ProviderError
            raise classify_exception(self.name, exc) from exc
        latency_ms = (time.perf_counter() - start) * 1000

        text = getattr(response, "text", None) or ""

        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = (
            getattr(usage, "candidates_token_count", None) if usage else None
        )
        total_tokens = getattr(usage, "total_token_count", None) if usage else None
        # Gemini "thinking" models report thought tokens separately (counted
        # against the output budget), analogous to reasoning tokens elsewhere.
        reasoning_tokens = (
            getattr(usage, "thoughts_token_count", None) if usage else None
        )

        # finish_reason lives on the first candidate; normalize to a plain string.
        finish_reason: str | None = None
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            raw_finish = getattr(candidates[0], "finish_reason", None)
            if raw_finish is not None:
                finish_reason = getattr(raw_finish, "name", None) or str(raw_finish)

        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=round(latency_ms, 3),
            cost_usd=None,
            finish_reason=finish_reason,
            reasoning_tokens=reasoning_tokens,
        )
