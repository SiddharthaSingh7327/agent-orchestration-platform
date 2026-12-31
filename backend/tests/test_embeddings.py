"""Offline tests for embedding providers and vector helpers."""

import asyncio
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.core.config import Settings
from app.core.container import build_embedding_provider
from app.embeddings import cli
from app.embeddings.exceptions import (
    EmbeddingDimensionError,
    EmbeddingModelError,
    InvalidEmbeddingInputError,
)
from app.embeddings.providers.mock import MockEmbeddingProvider
from app.embeddings.providers.sentence_transformer import SentenceTransformerProvider
from app.embeddings.vectors import as_matrix, cosine_similarity, normalize

# Captured at import, before the autouse guard replaces it.
_REAL_BUILD_ENCODER = SentenceTransformerProvider._build_encoder


class RecordingProvider(MockEmbeddingProvider):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.batches: list[int] = []
        self.threads: list[int] = []

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        self.batches.append(len(texts))
        self.threads.append(threading.get_ident())
        return super()._encode_batch(texts)


class FakeEncoder:
    """Stands in for a SentenceTransformer model (2 special tokens)."""

    def __init__(self, max_seq_length: int = 8) -> None:
        self.max_seq_length = max_seq_length
        self.calls: list[dict] = []
        self.prompts: dict[str, str] = {}
        self.default_prompt_name: str | None = None

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def tokenizer(self, texts, add_special_tokens, truncation, verbose):
        assert add_special_tokens and not truncation
        return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}

    def encode(self, texts, **kwargs):
        self.calls.append(kwargs)
        return np.ones((len(texts), 3), dtype=np.float32)


@pytest.mark.anyio
async def test_mock_embeddings_are_deterministic() -> None:
    first = await MockEmbeddingProvider().embed(["hello world", "other"])
    second = await MockEmbeddingProvider().embed(["hello world", "other"])
    assert first.shape == (2, 256)
    assert np.array_equal(first, second)
    assert not np.array_equal(first[0], first[1])


@pytest.mark.anyio
async def test_embedding_runs_in_batches_off_the_event_loop() -> None:
    provider = RecordingProvider(batch_size=4)
    result = await provider.embed([f"text {i}" for i in range(10)])
    assert provider.batches == [4, 4, 2]
    assert result.shape[0] == 10
    assert threading.get_ident() not in provider.threads


@pytest.mark.anyio
async def test_event_loop_stays_responsive_during_embedding() -> None:
    release = threading.Event()

    class Blocking(MockEmbeddingProvider):
        def _encode_batch(self, texts):
            assert release.wait(timeout=5)
            return super()._encode_batch(texts)

    task = asyncio.create_task(Blocking().embed(["hello"]))
    await asyncio.sleep(0.01)  # would hang if embedding blocked the loop
    assert not task.done()
    release.set()
    assert (await task).shape == (1, 256)


@pytest.mark.anyio
async def test_empty_inputs() -> None:
    provider = MockEmbeddingProvider(dimension=8)
    assert (await provider.embed([])).shape == (0, 8)
    assert await provider.count_tokens([]) == []
    assert await provider.split_to_fit([]) == []
    for bad in ([""], ["ok", "   "], "not a list"):
        with pytest.raises(InvalidEmbeddingInputError):
            await provider.embed(bad)


@pytest.mark.anyio
async def test_oversized_text_is_rejected_or_split() -> None:
    provider = MockEmbeddingProvider(max_tokens=5)
    text = " ".join(f"w{i}" for i in range(23))
    with pytest.raises(InvalidEmbeddingInputError):
        await provider.embed([text])

    short, segments = await provider.split_to_fit(["short text", text])
    assert short == ["short text"]
    assert " ".join(segments) == text  # nothing dropped
    assert max(await provider.count_tokens(segments)) <= 5


@pytest.mark.anyio
async def test_unspaced_oversized_text_is_split() -> None:
    provider = MockEmbeddingProvider(max_tokens=2)
    text = "x" * 450
    (segments,) = await provider.split_to_fit([text])
    assert "".join(segments) == text
    assert max(await provider.count_tokens(segments)) <= 2


@pytest.mark.anyio
@pytest.mark.parametrize(
    "output", [np.ones((1, 3)), np.ones((2, 4)), np.full((1, 4), np.nan), [[1], [1, 2]]]
)
async def test_malformed_model_output_is_rejected(output) -> None:
    class Bad(MockEmbeddingProvider):
        def _encode_batch(self, texts):
            return output

    with pytest.raises(EmbeddingDimensionError):
        await Bad(dimension=4).embed(["hello"])


@pytest.mark.anyio
async def test_model_errors_are_sanitized() -> None:
    class Broken(MockEmbeddingProvider):
        def _encode_batch(self, texts):
            raise RuntimeError("internal detail")

    with pytest.raises(EmbeddingModelError) as excinfo:
        await Broken().embed(["hello"])
    assert "internal detail" not in str(excinfo.value)


def test_cosine_similarity() -> None:
    assert cosine_similarity([1, 0], [5, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 2]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
    assert cosine_similarity([0, 0], [1, 0]) == 0.0
    with pytest.raises(EmbeddingDimensionError):
        cosine_similarity([1, 0], [1, 0, 0])


def test_normalize_keeps_zero_rows() -> None:
    result = normalize(as_matrix([[3, 4], [0, 0]], 2))
    assert result[0] == pytest.approx([0.6, 0.8])
    assert not result[1].any()


@pytest.mark.anyio
async def test_sentence_transformer_with_injected_encoder() -> None:
    encoder = FakeEncoder()
    provider = SentenceTransformerProvider(batch_size=2, encoder=encoder)
    assert provider.model == "all-MiniLM-L6-v2"
    info = await provider.info()
    assert (info.dimension, info.max_tokens) == (3, 8)
    assert await provider.count_tokens(["a b"]) == [4]

    assert (await provider.embed(["a", "b", "c"])).shape == (3, 3)
    assert len(encoder.calls) == 2
    assert encoder.calls[0]["batch_size"] == 2

    with pytest.raises(InvalidEmbeddingInputError):
        await provider.embed(["a b c d e f g"])  # 9 tokens with specials


@pytest.mark.anyio
async def test_sentence_transformer_counts_default_prompt() -> None:
    encoder = FakeEncoder()
    encoder.prompts = {"q": "query: "}
    encoder.default_prompt_name = "q"
    provider = SentenceTransformerProvider(encoder=encoder)
    assert await provider.count_tokens(["a b"]) == [5]


@pytest.mark.anyio
async def test_model_loading_is_lazy_and_local_by_default(monkeypatch) -> None:
    created: list[dict] = []

    def factory(name, **kwargs):
        created.append({"name": name, **kwargs})
        return FakeEncoder()

    monkeypatch.setattr(
        SentenceTransformerProvider, "_build_encoder", _REAL_BUILD_ENCODER
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    provider = build_embedding_provider(
        Settings(_env_file=None, embedding_model="custom-model")
    )
    assert created == []
    await provider.info()
    await provider.embed(["a"])
    assert len(created) == 1
    assert created[0]["name"] == "custom-model"
    assert created[0]["local_files_only"] is True
    assert created[0]["trust_remote_code"] is False


@pytest.mark.anyio
async def test_model_load_failure_is_sanitized(monkeypatch) -> None:
    def factory(name, **kwargs):
        raise OSError("/private/cache/path")

    monkeypatch.setattr(
        SentenceTransformerProvider, "_build_encoder", _REAL_BUILD_ENCODER
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    with pytest.raises(EmbeddingModelError) as excinfo:
        await SentenceTransformerProvider().info()
    assert "--download" in str(excinfo.value)
    assert "/private" not in str(excinfo.value)


def test_mock_provider_selected_by_settings() -> None:
    settings = Settings(
        _env_file=None, embedding_provider="mock", embedding_batch_size=7
    )
    provider = build_embedding_provider(settings)
    assert isinstance(provider, MockEmbeddingProvider)
    assert provider.batch_size == 7


def test_cli_reports_failure_without_download(monkeypatch, capsys) -> None:
    seen: list[bool] = []

    class Unavailable(MockEmbeddingProvider):
        def __init__(self, model, device, allow_download) -> None:
            super().__init__()
            seen.append(allow_download)

        def _load(self):
            raise EmbeddingModelError("unavailable")

    monkeypatch.setattr(cli, "Settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(cli, "SentenceTransformerProvider", Unavailable)
    assert cli.main([]) == 1
    assert cli.main(["--download"]) == 1
    assert seen == [False, True]
    assert "error=unavailable" in capsys.readouterr().out
