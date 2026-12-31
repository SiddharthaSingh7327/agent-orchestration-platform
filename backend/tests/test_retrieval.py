"""Offline tests for the vector store, indexing, and retrieval endpoint."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.container import build_document_service, get_document_service
from app.documents.chunking import ChunkingConfig
from app.documents.exceptions import (
    DocumentIsolationError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    StorageLimitError,
)
from app.documents.repository import InMemoryDocumentRepository
from app.documents.schemas import ChunkMetadata, DocumentChunk, DocumentType
from app.documents.service import DocumentService
from app.embeddings.exceptions import (
    EmbeddingDimensionError,
    EmbeddingModelError,
    InvalidEmbeddingInputError,
)
from app.embeddings.providers.mock import MockEmbeddingProvider
from app.main import app
from app.retrieval.schemas import RetrievalRequest
from app.retrieval.service import RetrievalService
from app.retrieval.vector_store import DocumentVectors, InMemoryVectorStore
from tests.conftest import make_pdf

SEARCH = "/api/v1/retrieval/search"


def _chunk(doc: str, index: int = 0) -> DocumentChunk:
    return DocumentChunk(
        id=f"{doc}-{index}",
        text=f"text {index}",
        metadata=ChunkMetadata(
            document_id=doc,
            source_filename=f"{doc}.txt",
            file_type=DocumentType.TEXT,
            chunk_index=index,
            start_char=0,
            end_char=6,
        ),
    )


def _entry(doc: str, vectors, owners=None) -> DocumentVectors:
    owners = list(range(len(vectors))) if owners is None else owners
    chunks = [_chunk(doc, i) for i in range(max(owners) + 1)]
    matrix = np.asarray(vectors, dtype=np.float32)
    return DocumentVectors.build(doc, chunks, owners, matrix, matrix.shape[1])


def _service(provider=None, max_vectors=100, chunking=None, **repo_kwargs):
    store = InMemoryVectorStore(max_vectors=max_vectors)
    repo = InMemoryDocumentRepository(vector_store=store, **repo_kwargs)
    retrieval = RetrievalService(provider or MockEmbeddingProvider(), store)
    return DocumentService(repo, chunking, retrieval=retrieval)


def _query(text: str, **kwargs) -> RetrievalRequest:
    return RetrievalRequest(query=text, **kwargs)


# --- Vector store -----------------------------------------------------------


@pytest.fixture
def store() -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    store.add(_entry("a", [[0, 1], [10, 0]]))  # magnitude must not matter
    store.add(_entry("b", [[1, 1], [-1, 0]]))
    return store


def test_search_ranks_by_cosine_similarity(store) -> None:
    hits = store.search([1, 0], top_k=10)
    assert [h.chunk.id for h in hits] == ["a-1", "b-0", "a-0", "b-1"]
    assert [h.score for h in hits] == pytest.approx([1.0, 0.7071, 0.0, -1.0], abs=1e-4)
    assert hits[0].chunk.metadata.source_filename == "a.txt"


def test_top_k_and_threshold(store) -> None:
    assert len(store.search([1, 0], top_k=2)) == 2
    assert [h.chunk.id for h in store.search([1, 0], 10, min_score=0.5)] == [
        "a-1",
        "b-0",
    ]


def test_document_filter(store) -> None:
    hits = store.search([1, 0], 10, document_ids=["b", "b"])
    assert [h.chunk.id for h in hits] == ["b-0", "b-1"]
    assert store.search([1, 0], 10, document_ids=[]) == []


def test_multi_vector_chunk_uses_best_segment() -> None:
    store = InMemoryVectorStore()
    store.add(_entry("a", [[0, 1], [1, 0], [1, 1]], owners=[0, 0, 1]))
    hits = store.search([1, 0], 10)
    assert [h.chunk.id for h in hits] == ["a-0", "a-1"]
    assert hits[0].score == pytest.approx(1.0)


def test_store_delete(store) -> None:
    store.delete("a")
    store.delete("a")
    assert len(store) == 2
    assert {h.chunk.metadata.document_id for h in store.search([1, 0], 10)} == {"b"}


def test_store_validation(store) -> None:
    with pytest.raises(EmbeddingDimensionError):
        store.search([1, 0, 0], 1)
    with pytest.raises(InvalidEmbeddingInputError):
        store.search([0, 0], 1)
    with pytest.raises(EmbeddingDimensionError):
        store.add(_entry("c", [[1, 0, 0]]))
    with pytest.raises(DuplicateDocumentError):
        store.add(_entry("a", [[1, 0]]))
    with pytest.raises(InvalidEmbeddingInputError):
        _entry("c", [[0, 0]])
    with pytest.raises(DocumentIsolationError):
        DocumentVectors.build("x", [_chunk("y")], [0], np.ones((1, 2)), 2)
    assert len(store) == 4


def test_store_limit_rejects_whole_document() -> None:
    store = InMemoryVectorStore(max_vectors=3)
    store.add(_entry("a", [[1, 0], [0, 1]]))
    with pytest.raises(StorageLimitError):
        store.add(_entry("b", [[1, 0], [0, 1]]))
    assert len(store) == 2 and "b" not in store


def test_empty_store_returns_no_hits() -> None:
    assert InMemoryVectorStore().search([1, 0], 5) == []


# --- Indexing through DocumentService ---------------------------------------


@pytest.mark.anyio
async def test_ingest_indexes_and_delete_removes_vectors() -> None:
    service = _service()
    a = await service.aingest("a.txt", b"cats purr softly")
    b = await service.aingest("b.txt", b"rockets launch into orbit")
    store = service.retrieval.store
    assert len(store) == 2

    result = await service.search(_query("rockets orbit"))
    assert result.results[0].metadata.document_id == b.id
    assert [r.rank for r in result.results] == [1, 2]

    service.delete(b.id)
    assert len(store) == 1 and b.id not in store
    result = await service.search(_query("rockets orbit"))
    assert [r.metadata.document_id for r in result.results] == [a.id]
    with pytest.raises(DocumentNotFoundError):
        await service.search(_query("rockets", document_ids=[b.id]))


@pytest.mark.anyio
async def test_oversized_chunk_tail_remains_searchable() -> None:
    service = _service(MockEmbeddingProvider(max_tokens=6))
    text = " ".join(["filler"] * 30 + ["zebra", "giraffe", "okapi"])
    doc = await service.aingest("a.txt", text.encode())
    await service.aingest("b.txt", b"unrelated words here")
    assert doc.chunk_count == 1

    top = (await service.search(_query("zebra giraffe okapi", top_k=1))).results[0]
    assert top.metadata.document_id == doc.id
    assert top.text == text  # original chunk and metadata are preserved


@pytest.mark.anyio
async def test_failed_batch_leaves_nothing_stored() -> None:
    class FailsSecondBatch(MockEmbeddingProvider):
        calls = 0

        def _encode_batch(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("boom")
            return super()._encode_batch(texts)

    service = _service(
        FailsSecondBatch(batch_size=1),
        chunking=ChunkingConfig(chunk_size=10, chunk_overlap=0),
    )
    with pytest.raises(EmbeddingModelError):
        await service.aingest("a.txt", b"alpha beta gamma delta")
    assert service.list_documents() == []
    assert len(service.retrieval.store) == 0


@pytest.mark.anyio
async def test_capacity_lost_during_embedding_rolls_back() -> None:
    service = _service(max_vectors=1)
    retrieval = service.retrieval
    original = retrieval.prepare

    async def racing_prepare(document_id, chunks):
        vectors = await original(document_id, chunks)
        retrieval.store.add(_entry("other", [[1.0] * 256]))
        return vectors

    retrieval.prepare = racing_prepare
    with pytest.raises(StorageLimitError):
        await service.aingest("a.txt", b"hello")
    assert service.list_documents() == []


@pytest.mark.anyio
async def test_zero_vectors() -> None:
    service = _service(chunking=ChunkingConfig(chunk_size=5, chunk_overlap=0))
    with pytest.raises(InvalidEmbeddingInputError):
        await service.aingest("a.txt", b"-----")
    assert service.list_documents() == []

    doc = await service.aingest("b.txt", b"hello-----")
    assert doc.chunk_count == 2 and len(service.retrieval.store) == 1
    with pytest.raises(InvalidEmbeddingInputError):
        await service.search(_query("???"))


@pytest.mark.anyio
async def test_overlong_query_is_rejected() -> None:
    service = _service(MockEmbeddingProvider(max_tokens=3))
    with pytest.raises(InvalidEmbeddingInputError):
        await service.search(_query("one two three four"))


@pytest.mark.anyio
async def test_repository_storage_limits() -> None:
    service = _service(max_documents=1)
    doc = await service.aingest("a.txt", b"hello")
    with pytest.raises(StorageLimitError):
        await service.aingest("b.txt", b"world")
    service.delete(doc.id)
    await service.aingest("b.txt", b"world")

    service = _service(max_stored_chars=8)
    doc = await service.aingest("a.txt", b"hello")
    with pytest.raises(StorageLimitError):
        await service.aingest("b.txt", b"world")
    service.delete(doc.id)
    await service.aingest("b.txt", b"world")


@pytest.mark.anyio
async def test_settings_configure_retrieval() -> None:
    service = build_document_service(
        Settings(
            _env_file=None,
            embedding_provider="mock",
            retrieval_top_k=2,
            retrieval_min_score=0.9,
            vector_store_max_vectors=10,
        )
    )
    assert service.retrieval.store.max_vectors == 10
    await service.aingest("a.txt", b"alpha")
    await service.aingest("b.txt", b"beta")
    result = await service.search(_query("alpha"))
    assert (result.top_k, result.min_score, len(result.results)) == (2, 0.9, 1)
    assert Settings(_env_file=None, retrieval_min_score="").retrieval_min_score is None


# --- REST endpoint ----------------------------------------------------------


@pytest.fixture
def client():
    service = _service(max_documents=3)
    app.dependency_overrides[get_document_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def _upload(client, name, content, mime="text/plain"):
    return client.post("/api/v1/documents", files={"file": (name, content, mime)})


def test_api_search_flow(client) -> None:
    pdf = make_pdf("Payroll runs monthly.", "Vacation requests need approval.")
    a = _upload(client, "handbook.pdf", pdf, "application/pdf").json()
    b = _upload(client, "notes.txt", b"vacation planning").json()

    body = client.post(SEARCH, json={"query": "vacation requests", "top_k": 2}).json()
    assert body["provider"] == "mock" and body["top_k"] == 2
    assert len(body["results"]) == 2
    assert body["results"][0]["score"] >= body["results"][1]["score"]

    filtered = client.post(
        SEARCH,
        json={"query": "vacation requests", "document_ids": [a["id"]], "min_score": 0.3},
    ).json()["results"]
    assert len(filtered) == 1
    hit = filtered[0]
    assert hit["rank"] == 1 and hit["chunk_id"].startswith(a["id"])
    assert hit["metadata"]["source_filename"] == "handbook.pdf"
    assert hit["metadata"]["page_number"] == 2

    client.delete(f"/api/v1/documents/{a['id']}")
    remaining = client.post(SEARCH, json={"query": "vacation"}).json()["results"]
    assert [r["metadata"]["document_id"] for r in remaining] == [b["id"]]
    gone = client.post(SEARCH, json={"query": "x", "document_ids": [a["id"]]})
    assert gone.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": "  "},
        {"query": "x", "top_k": 0},
        {"query": "x", "top_k": 51},
        {"query": "x", "min_score": 1.5},
        {"query": "x", "document_ids": []},
        {"query": "!!!"},
    ],
)
def test_api_rejects_invalid_search(client, payload) -> None:
    assert client.post(SEARCH, json=payload).status_code == 422


def test_api_storage_limit_returns_507(client) -> None:
    for _ in range(3):
        assert _upload(client, "a.txt", b"hello").status_code == 201
    assert _upload(client, "a.txt", b"hello").status_code == 507


def test_api_model_failure_returns_503() -> None:
    class Broken(MockEmbeddingProvider):
        def _load(self):
            raise RuntimeError("internal detail")

    service = _service(Broken())
    app.dependency_overrides[get_document_service] = lambda: service
    try:
        client = TestClient(app)
        for response in (
            _upload(client, "a.txt", b"hello"),
            client.post(SEARCH, json={"query": "hello"}),
        ):
            assert response.status_code == 503
            assert "internal detail" not in response.text
        assert client.get("/api/v1/documents").json() == {"documents": []}
    finally:
        app.dependency_overrides.clear()
