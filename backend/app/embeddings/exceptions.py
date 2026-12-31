"""Standardized embedding errors with sanitized, fixed messages.

Messages never contain input text or raw model/library errors. The original
exception remains chained via ``__cause__`` for local debugging.
"""


class EmbeddingError(Exception):
    """Base class for embedding failures."""


class EmbeddingModelError(EmbeddingError):
    """The model could not be loaded or failed during inference."""


class InvalidEmbeddingInputError(EmbeddingError):
    """Input text is empty, too long, or yields no usable embedding."""


class EmbeddingDimensionError(EmbeddingError):
    """A vector has the wrong shape or contains non-finite values."""
