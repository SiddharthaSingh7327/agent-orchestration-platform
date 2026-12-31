"""Deterministic mock embedding provider for offline development and tests.

Each word is hashed into one vector slot, so texts sharing words score higher.
This captures lexical overlap only and has no semantic understanding.
"""

import hashlib
import re

import numpy as np

from app.embeddings.base import BaseEmbeddingProvider, EmbeddingModelInfo

MOCK_EMBEDDING_PROVIDER = "mock"
MOCK_EMBEDDING_MODEL = "mock-hash-1"


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Hashed bag-of-words embeddings. Text without words gives a zero vector."""

    def __init__(
        self, dimension: int = 256, max_tokens: int = 256, batch_size: int = 32
    ) -> None:
        super().__init__(MOCK_EMBEDDING_PROVIDER, MOCK_EMBEDDING_MODEL, batch_size)
        self._dimension = dimension
        self._max_tokens = max_tokens

    def _load(self) -> EmbeddingModelInfo:
        return EmbeddingModelInfo(self._dimension, self._max_tokens)

    def _count_tokens(self, texts: list[str]) -> list[int]:
        # Whitespace-separated words, or characters for unspaced runs over 50.
        return [sum(-(-len(w) // 50) for w in text.split()) for text in texts]

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                matrix[row, int.from_bytes(digest[:4], "big") % self._dimension] += 1
        return matrix
