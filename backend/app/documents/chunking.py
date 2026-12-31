"""Configurable character-based text chunking with overlap."""

from collections.abc import Iterator
from dataclasses import dataclass

from app.documents.exceptions import InvalidChunkingConfigError


@dataclass(frozen=True)
class ChunkingConfig:
    """Chunking parameters, measured in characters."""

    chunk_size: int = 1000
    chunk_overlap: int = 200

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise InvalidChunkingConfigError("chunk_size must be greater than 0.")
        if self.chunk_overlap < 0:
            raise InvalidChunkingConfigError("chunk_overlap must not be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise InvalidChunkingConfigError(
                "chunk_overlap must be smaller than chunk_size."
            )

    @property
    def step(self) -> int:
        """Distance between the starts of consecutive chunks."""
        return self.chunk_size - self.chunk_overlap


@dataclass(frozen=True)
class TextSpan:
    """A window of text and its offsets in the source string."""

    start: int
    end: int
    text: str


def split_text(text: str, config: ChunkingConfig) -> Iterator[TextSpan]:
    """Yield overlapping windows of at most ``config.chunk_size`` characters.

    Consecutive windows share exactly ``config.chunk_overlap`` characters.
    Windows containing only whitespace are skipped. A generator is used so the
    caller can stop early when a chunk limit is reached.
    """
    length = len(text)
    start = 0
    while start < length:
        end = min(start + config.chunk_size, length)
        window = text[start:end]
        if window.strip():
            yield TextSpan(start=start, end=end, text=window)
        if end == length:
            break
        start += config.step
