"""Tests for configurable text chunking."""

import pytest

from app.documents.chunking import ChunkingConfig, split_text
from app.documents.exceptions import InvalidChunkingConfigError


def test_chunks_respect_size_and_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    spans = list(split_text(text, ChunkingConfig(chunk_size=10, chunk_overlap=3)))
    assert [s.text for s in spans] == ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"]
    for previous, current in zip(spans, spans[1:]):
        assert previous.text[-3:] == current.text[:3]
    for span in spans:
        assert text[span.start : span.end] == span.text


def test_zero_overlap_partitions_text() -> None:
    text = "x" * 25
    spans = list(split_text(text, ChunkingConfig(chunk_size=10, chunk_overlap=0)))
    assert [len(s.text) for s in spans] == [10, 10, 5]


def test_short_or_exact_text_is_one_chunk() -> None:
    config = ChunkingConfig(chunk_size=10, chunk_overlap=5)
    assert len(list(split_text("short", config))) == 1
    assert len(list(split_text("x" * 10, config))) == 1


def test_blank_windows_are_skipped() -> None:
    config = ChunkingConfig(chunk_size=4, chunk_overlap=0)
    assert list(split_text("", config)) == []
    spans = list(split_text("abcd    efgh", config))
    assert [(s.start, s.text) for s in spans] == [(0, "abcd"), (8, "efgh")]


@pytest.mark.parametrize(
    ("size", "overlap"), [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)]
)
def test_invalid_config_is_rejected(size: int, overlap: int) -> None:
    with pytest.raises(InvalidChunkingConfigError):
        ChunkingConfig(chunk_size=size, chunk_overlap=overlap)
