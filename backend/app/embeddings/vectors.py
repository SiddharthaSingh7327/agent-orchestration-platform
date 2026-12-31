"""Vector validation and cosine similarity helpers."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.embeddings.exceptions import EmbeddingDimensionError

Vector = NDArray[np.float32]


def as_matrix(values: Any, dimension: int, rows: int | None = None) -> Vector:
    """Convert model output to a validated ``(rows, dimension)`` float matrix.

    Raises:
        EmbeddingDimensionError: On a wrong shape or NaN/infinite values.
    """
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingDimensionError("Embeddings have an invalid shape.") from exc
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise EmbeddingDimensionError(
            f"Embeddings must have {dimension} dimensions."
        )
    if rows is not None and matrix.shape[0] != rows:
        raise EmbeddingDimensionError("Unexpected number of embeddings returned.")
    if not np.isfinite(matrix).all():
        raise EmbeddingDimensionError("Embeddings contain non-finite values.")
    return matrix


def norms(matrix: Vector) -> NDArray[np.float64]:
    """Return the L2 norm of each row (float64 avoids overflow)."""
    return np.linalg.norm(matrix.astype(np.float64), axis=1)


def normalize(matrix: Vector) -> Vector:
    """Scale each row to unit length. Zero rows stay zero."""
    lengths = norms(matrix)
    safe = np.where(lengths > 0, lengths, 1.0)
    return (matrix / safe[:, None]).astype(np.float32)


def cosine_similarity(a: Sequence[float] | Vector, b: Sequence[float] | Vector) -> float:
    """Cosine similarity in [-1, 1]. Returns 0.0 if either vector is zero."""
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    if first.ndim != 1 or first.shape != second.shape:
        raise EmbeddingDimensionError("Vectors must have the same dimension.")
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return 0.0
    return float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
