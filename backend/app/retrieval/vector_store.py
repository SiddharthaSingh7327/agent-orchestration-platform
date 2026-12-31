"""In-memory vector store with exact cosine similarity search.

Vectors are grouped per document and inserted or removed as a whole, so a
document is never partially indexed. A chunk may own several vectors (one per
segment of an oversized chunk); its score is that of its best segment.
"""

import heapq
import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.documents.exceptions import (
    DocumentIsolationError,
    DuplicateDocumentError,
    StorageLimitError,
)
from app.documents.schemas import DocumentChunk
from app.embeddings.exceptions import (
    EmbeddingDimensionError,
    InvalidEmbeddingInputError,
)
from app.embeddings.vectors import Vector, as_matrix, normalize, norms


@dataclass(frozen=True)
class DocumentVectors:
    """Validated, normalized vectors for one document, ready to be stored.

    ``owners[i]`` is the index in ``chunks`` of the chunk that produced row i.
    """

    document_id: str
    chunks: tuple[DocumentChunk, ...]
    owners: NDArray[np.intp]
    matrix: Vector

    @classmethod
    def build(
        cls,
        document_id: str,
        chunks: Sequence[DocumentChunk],
        owners: Sequence[int],
        vectors: Vector,
        dimension: int,
    ) -> "DocumentVectors":
        """Validate and normalize vectors without touching the store."""
        matrix = as_matrix(vectors, dimension, len(owners))
        if not len(owners):
            raise InvalidEmbeddingInputError(
                "The document produced no usable embeddings."
            )
        if any(c.metadata.document_id != document_id for c in chunks):
            raise DocumentIsolationError("A chunk does not belong to this document.")
        owner_index = np.asarray(owners, dtype=np.intp)
        if owner_index.min() < 0 or owner_index.max() >= len(chunks):
            raise EmbeddingDimensionError("A vector refers to an unknown chunk.")
        if (norms(matrix) == 0).any():
            raise InvalidEmbeddingInputError("Zero vectors cannot be indexed.")
        return cls(document_id, tuple(chunks), owner_index, normalize(matrix))

    def __len__(self) -> int:
        return len(self.owners)


@dataclass(frozen=True)
class SearchHit:
    """One retrieved chunk and its cosine similarity score."""

    chunk: DocumentChunk
    score: float


class InMemoryVectorStore:
    """Thread-safe store of chunk embeddings with a fixed dimension."""

    def __init__(self, max_vectors: int = 50_000) -> None:
        self.max_vectors = max_vectors
        self._documents: dict[str, DocumentVectors] = {}
        self._dimension: int | None = None
        self._size = 0
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return self._size

    def __contains__(self, document_id: object) -> bool:
        return document_id in self._documents

    def check_capacity(self, additional: int) -> None:
        """Raise if ``additional`` more vectors would exceed the limit."""
        if self._size + additional > self.max_vectors:
            raise StorageLimitError(
                f"The vector store limit of {self.max_vectors} vectors would be "
                "exceeded. Delete documents to free space."
            )

    def add(self, entry: DocumentVectors) -> None:
        """Store all vectors of one document atomically."""
        dimension = entry.matrix.shape[1]
        with self._lock:
            if entry.document_id in self._documents:
                raise DuplicateDocumentError("This document is already indexed.")
            if self._dimension not in (None, dimension):
                raise EmbeddingDimensionError(
                    f"The vector store expects {self._dimension} dimensions."
                )
            self.check_capacity(len(entry))
            self._documents[entry.document_id] = entry
            self._dimension = dimension
            self._size += len(entry)

    def delete(self, document_id: str) -> None:
        """Remove every vector of a document. Unknown IDs are ignored."""
        with self._lock:
            entry = self._documents.pop(document_id, None)
            if entry is not None:
                self._size -= len(entry)

    def search(
        self,
        query: Vector,
        top_k: int,
        min_score: float | None = None,
        document_ids: Collection[str] | None = None,
    ) -> list[SearchHit]:
        """Return up to ``top_k`` chunks ranked by descending similarity.

        ``document_ids=None`` searches everything; a collection restricts the
        search to those documents. ``min_score`` is inclusive.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        with self._lock:
            dimension = self._dimension
            if document_ids is None:
                entries = list(self._documents.values())
            else:
                entries = [
                    self._documents[d]
                    for d in dict.fromkeys(document_ids)
                    if d in self._documents
                ]

        vector = np.asarray(query, dtype=np.float32).reshape(1, -1)
        vector = as_matrix(vector, dimension or vector.shape[1], 1)
        if norms(vector)[0] == 0:
            raise InvalidEmbeddingInputError("The query produced an empty embedding.")
        vector = normalize(vector)[0]

        hits: list[SearchHit] = []
        for entry in entries:
            scores = np.clip(entry.matrix @ vector, -1.0, 1.0)
            best = np.full(len(entry.chunks), -np.inf, dtype=np.float32)
            np.maximum.at(best, entry.owners, scores)
            keep = np.isfinite(best)
            if min_score is not None:
                keep &= best >= min_score
            candidates = np.flatnonzero(keep)
            order = candidates[np.argsort(-best[candidates], kind="stable")]
            hits.extend(
                SearchHit(entry.chunks[i], float(best[i])) for i in order[:top_k]
            )
        # nlargest is stable, so ties keep insertion order.
        return heapq.nlargest(top_k, hits, key=lambda hit: hit.score)
