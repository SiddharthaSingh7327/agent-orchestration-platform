"""Shared helpers for concrete LLM providers."""

from pydantic import SecretStr

from app.llm.schemas import LLMRequest


def unwrap_key(key: str | SecretStr | None) -> str | None:
    """Return the plaintext API key, unwrapping a ``SecretStr`` if needed."""
    if key is None:
        return None
    if isinstance(key, SecretStr):
        return key.get_secret_value()
    return str(key)


def build_chat_messages(request: LLMRequest) -> list[dict[str, str]]:
    """Build an OpenAI-style ``messages`` list from a request."""
    messages: list[dict[str, str]] = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})
    messages.append({"role": "user", "content": request.prompt})
    return messages
