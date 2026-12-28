"""In-memory registry of LLM providers.

Mirrors the agent registry pattern: providers are registered by their unique
name and retrieved on demand. Registration and lookup failures raise explicit,
descriptive errors.
"""

from app.llm.base import BaseLLMProvider


class DuplicateProviderError(Exception):
    """Raised when registering a provider whose name is already taken."""


class ProviderNotFoundError(Exception):
    """Raised when requesting a provider that is not registered."""


class LLMProviderRegistry:
    """Stores LLM providers keyed by their unique name."""

    def __init__(self) -> None:
        self._providers: dict[str, BaseLLMProvider] = {}

    def register(self, provider: BaseLLMProvider) -> None:
        """Register a provider.

        Args:
            provider: The provider instance to add.

        Raises:
            DuplicateProviderError: If a provider with the same name exists.
        """
        if provider.name in self._providers:
            raise DuplicateProviderError(
                f"a provider named '{provider.name}' is already registered"
            )
        self._providers[provider.name] = provider

    def get(self, name: str) -> BaseLLMProvider:
        """Retrieve a provider by name.

        Args:
            name: The provider's registered name.

        Returns:
            The matching provider instance.

        Raises:
            ProviderNotFoundError: If no provider with that name is registered.
        """
        try:
            return self._providers[name]
        except KeyError:
            available = ", ".join(sorted(self._providers)) or "none"
            raise ProviderNotFoundError(
                f"no provider named '{name}' is registered (available: {available})"
            ) from None

    def list_providers(self) -> list[str]:
        """Return the sorted names of all registered providers."""
        return sorted(self._providers)

    def __contains__(self, name: object) -> bool:
        return name in self._providers

    def __len__(self) -> int:
        return len(self._providers)
