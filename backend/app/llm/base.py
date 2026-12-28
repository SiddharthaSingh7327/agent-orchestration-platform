"""Abstract base class for LLM providers.

Every provider (mock, and later OpenAI/Gemini/Groq) subclasses
``BaseLLMProvider`` and implements the asynchronous :meth:`generate` method.
A single, minimal interface lets the registry and agents treat all providers
uniformly and swap them without code changes.
"""

from abc import ABC, abstractmethod

from app.llm.schemas import LLMRequest, LLMResponse


class BaseLLMProvider(ABC):
    """Abstract LLM provider with a name, a default model, and generate()."""

    def __init__(self, name: str, default_model: str) -> None:
        """Store provider identity.

        Args:
            name: Unique provider name used for registration and lookup.
            default_model: Model used when a request does not override it.
        """
        self.name = name
        self.default_model = default_model

    def resolve_model(self, request: LLMRequest) -> str:
        """Return the model to use for a request (override or default)."""
        return request.model or self.default_model

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a completion for the given request.

        Args:
            request: The validated generation request.

        Returns:
            A standardized :class:`LLMResponse`.
        """
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(name={self.name!r})"
