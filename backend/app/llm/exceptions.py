"""Standardized, provider-independent LLM exceptions.

Concrete providers wrap vendor SDK errors in these types so callers can handle
failures uniformly. Messages are deliberately generic: they never contain API
keys or raw upstream error text, so sensitive details are not leaked into logs
or API responses. The original exception is still chained via ``__cause__`` for
local debugging.
"""


class ProviderError(Exception):
    """Base class for all LLM provider failures."""


class ProviderConfigurationError(ProviderError):
    """Raised when a provider is misconfigured (e.g. missing API key)."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds its timeout."""


class ProviderAPIError(ProviderError):
    """Raised when a provider returns an error or cannot be reached."""


def classify_exception(provider: str, exc: Exception) -> ProviderError:
    """Map an arbitrary SDK exception to a safe, standardized provider error.

    Classification is based on the exception's class name so it works without
    importing (or installing) any specific vendor SDK. The returned message is
    generic and contains no upstream text or credentials.

    Args:
        provider: Name of the provider that failed.
        exc: The original exception raised by the SDK.

    Returns:
        A standardized :class:`ProviderError` subclass.
    """
    name = type(exc).__name__.lower()
    if "timeout" in name:
        return ProviderTimeoutError(f"the '{provider}' request timed out")
    if "connection" in name:
        return ProviderAPIError(f"could not reach the '{provider}' provider")
    return ProviderAPIError(f"the '{provider}' provider returned an error")
