"""Abstract base class for embedding providers.

Mirrors ``BaseLLMProvider``: an async public interface with interchangeable
implementations. Subclasses supply small synchronous hooks; this class runs
them in a worker thread, batches inputs, validates output, and normalizes
errors, so every provider behaves the same way.
"""

import asyncio
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from app.embeddings.exceptions import (
    EmbeddingError,
    EmbeddingModelError,
    InvalidEmbeddingInputError,
)
from app.embeddings.vectors import Vector, as_matrix

T = TypeVar("T")


@dataclass(frozen=True)
class EmbeddingModelInfo:
    """Static properties of an embedding model.

    Attributes:
        dimension: Length of each embedding vector.
        max_tokens: Maximum input length in tokens, including special tokens.
    """

    dimension: int
    max_tokens: int


class BaseEmbeddingProvider(ABC):
    """Turns text into fixed-size embedding vectors."""

    def __init__(self, name: str, model: str, batch_size: int = 32) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        self.name = name
        self.model = model
        self.batch_size = batch_size
        self._info: EmbeddingModelInfo | None = None
        # Serializes model loading and inference across worker threads.
        self._lock = threading.Lock()

    # --- Hooks for concrete providers (run in a worker thread) --------------

    @abstractmethod
    def _load(self) -> EmbeddingModelInfo:
        """Load the model if needed and describe it."""

    @abstractmethod
    def _count_tokens(self, texts: list[str]) -> list[int]:
        """Count tokens per text without truncation, special tokens included."""

    @abstractmethod
    def _encode_batch(self, texts: list[str]) -> Any:
        """Return one vector per text for a single batch."""

    # --- Public async interface ---------------------------------------------

    async def info(self) -> EmbeddingModelInfo:
        """Return model properties, loading the model on first use."""
        if self._info is not None:
            return self._info
        return await self._run(self._ensure_loaded)

    async def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return the untruncated token count of each text."""
        items = _validate_texts(texts)
        if not items:
            return []
        return await self._run(lambda: self._count_tokens(items))

    async def split_to_fit(self, texts: Sequence[str]) -> list[list[str]]:
        """Split each text into consecutive segments that fit ``max_tokens``.

        Texts within the limit come back unchanged as a single segment.
        """
        items = _validate_texts(texts)
        if not items:
            return []
        return await self._run(lambda: self._split_all(items))

    async def embed(self, texts: Sequence[str]) -> Vector:
        """Embed texts in batches and return a ``(len(texts), dimension)`` array.

        Zero vectors are returned as-is; callers decide how to treat them.

        Raises:
            InvalidEmbeddingInputError: For blank text or text over the token
                limit. Input is never silently truncated.
            EmbeddingModelError: If the model fails.
            EmbeddingDimensionError: If the model output is malformed.
        """
        items = _validate_texts(texts)
        return await self._run(lambda: self._embed_all(items))

    # --- Internals -----------------------------------------------------------

    async def _run(self, func: Callable[[], T]) -> T:
        return await asyncio.to_thread(self._guarded, func)

    def _guarded(self, func: Callable[[], T]) -> T:
        with self._lock:
            try:
                self._ensure_loaded()
                return func()
            except EmbeddingError:
                raise
            except Exception as exc:  # noqa: BLE001 - normalized below
                raise EmbeddingModelError(
                    f"The '{self.name}' embedding model failed."
                ) from exc

    def _ensure_loaded(self) -> EmbeddingModelInfo:
        if self._info is None:
            info = self._load()
            if not info.dimension or info.dimension <= 0 or info.max_tokens <= 0:
                raise EmbeddingModelError(
                    f"The '{self.name}' embedding model has an unknown dimension "
                    "or token limit."
                )
            self._info = info
        return self._info

    def _embed_all(self, texts: list[str]) -> Vector:
        info = self._ensure_loaded()
        if not texts:
            return np.empty((0, info.dimension), dtype=np.float32)
        batches: list[Vector] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            if any(count > info.max_tokens for count in self._count_tokens(batch)):
                raise InvalidEmbeddingInputError(
                    f"Text exceeds the embedding model limit of "
                    f"{info.max_tokens} tokens."
                )
            batches.append(
                as_matrix(self._encode_batch(batch), info.dimension, len(batch))
            )
        return np.vstack(batches)

    def _split_all(self, texts: list[str]) -> list[list[str]]:
        limit = self._ensure_loaded().max_tokens
        return [
            [text] if count <= limit else self._split_one(text, count, limit)
            for text, count in zip(texts, self._count_tokens(texts))
        ]

    def _fits(self, text: str, limit: int) -> bool:
        return self._count_tokens([text])[0] <= limit

    def _split_one(self, text: str, count: int, limit: int) -> list[str]:
        """Cut text into roughly equal segments, each verified to fit."""
        segments: list[str] = []
        rest = text.strip()
        while count > limit:
            pieces = -(-count // limit)  # ceiling division
            cut = max(1, -(-len(rest) // pieces))
            while not self._fits(rest[:cut], limit):
                if cut == 1:
                    raise InvalidEmbeddingInputError(
                        "Text cannot be split to fit the embedding model limit."
                    )
                cut = max(1, int(cut * 0.8))
            if cut < len(rest):
                boundary = _word_boundary(rest, cut)
                if boundary != cut and self._fits(rest[:boundary], limit):
                    cut = boundary
            segment = rest[:cut].strip()
            if segment:
                segments.append(segment)
            rest = rest[cut:].strip()
            count = self._count_tokens([rest])[0] if rest else 0
        if rest:
            segments.append(rest)
        return segments

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(name={self.name!r}, model={self.model!r})"


def _word_boundary(text: str, cut: int) -> int:
    """Move ``cut`` back to the last whitespace in the latter half, if any."""
    for index in range(cut, cut // 2, -1):
        if text[index].isspace():
            return index
    return cut


def _validate_texts(texts: Sequence[str]) -> list[str]:
    if isinstance(texts, str):
        raise InvalidEmbeddingInputError("Expected a list of texts.")
    items = list(texts)
    if any(not isinstance(t, str) or not t.strip() for t in items):
        raise InvalidEmbeddingInputError("Text to embed must not be empty.")
    return items
