"""Standardized routing exceptions.

Routing failures are normalized into these types with sanitized messages — they
never contain API keys or raw upstream error text. Hybrid routing catches
``RoutingError`` to trigger keyword fallback; LLM-only routing lets it propagate
so the API can return a sanitized error.
"""


class RoutingError(Exception):
    """Base class for routing failures (provider errors, timeouts, bad output)."""


class InvalidClassificationError(RoutingError):
    """Raised when an LLM returns an output that is not a valid agent name."""
