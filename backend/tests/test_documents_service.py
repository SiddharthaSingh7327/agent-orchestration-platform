"""Tests for ingestion, metadata preservation, and document isolation."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.container import build_document_service
from app.documents.chunking import ChunkingConfig
from app.documents.exceptions import (
    DocumentIsolationError,
    DocumentNotFoundError,
    DocumentTooLargeError,
    DuplicateDocumentError,
    EmptyDocumentError,
    InvalidChunkingConfigError,
)
from app.documents.repository import InMemoryDocumentRepository
from app.documents.schemas import DocumentType
from app.documents.service import DocumentService, IngestionLimits
from tests.conftest import make_pdf


@pytest.fixture
def repo() -> InMemoryDocumentRepository:
    return InMemoryDocumentRepository()


@pytest.fixture
def service(repo: InMemoryDocumentRepository) -> DocumentService:
    return DocumentService(repo, ChunkingConfig(chunk_size=20, chunk_overlap=5))


def test_pdf_chunks_preserve_citation_metadata(service: DocumentService) -> None:
    pdf = make_pdf("Alpha " * 10, "Beta content")
    doc = service.ingest("report.pdf", pdf, "application/pdf")
    chunks = service.get_chunks(doc.id)

    assert doc.file_type is DocumentType.PDF
    assert doc.page_count == 2
    assert doc.size_bytes == len(pdf)
    assert doc.chunk_count == len(chunks) > 2
    assert [c.metadata.chunk_index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.metadata.document_id == doc.id
        assert chunk.metadata.source_filename == "report.pdf"
        assert chunk.metadata.file_type is DocumentType.PDF
        expected_page = 2 if "Beta" in chunk.text else 1
        assert chunk.metadata.page_number == expected_page


def test_text_chunks_have_no_page_number(service: DocumentService) -> None:
    doc = service.ingest("notes.txt", b"hello world")
    (chunk,) = service.get_chunks(doc.id)
    assert doc.page_count is None
    assert chunk.metadata.page_number is None
    assert chunk.metadata.source_filename == "notes.txt"


def test_ids_are_unique_even_for_identical_uploads(service: DocumentService) -> None:
    first = service.ingest("same.txt", b"content " * 10)
    second = service.ingest("same.txt", b"content " * 10)
    assert first.id != second.id
    ids = [c.id for d in (first, second) for c in service.get_chunks(d.id)]
    assert len(ids) == len(set(ids))


def test_per_upload_chunking_override(service: DocumentService) -> None:
    doc = service.ingest("a.txt", b"x" * 100, chunk_size=50, chunk_overlap=0)
    assert (doc.chunk_size, doc.chunk_overlap, doc.chunk_count) == (50, 0, 2)


def test_settings_configure_service() -> None:
    settings = Settings(
        _env_file=None,
        document_max_upload_bytes=100,
        document_chunk_size=10,
        document_chunk_overlap=2,
    )
    service = build_document_service(settings)
    assert service.limits.max_upload_bytes == 100
    assert service.chunking == ChunkingConfig(chunk_size=10, chunk_overlap=2)
    with pytest.raises(InvalidChunkingConfigError):
        build_document_service(Settings(_env_file=None, document_chunk_size=100))


def test_rejected_uploads_store_nothing(repo: InMemoryDocumentRepository) -> None:
    service = DocumentService(
        repo,
        ChunkingConfig(chunk_size=5, chunk_overlap=0),
        IngestionLimits(max_upload_bytes=50, max_chunks=3),
    )
    with pytest.raises(DocumentTooLargeError):
        service.ingest("a.txt", b"x" * 51)
    with pytest.raises(DocumentTooLargeError):
        service.ingest("a.txt", b"x" * 40)  # too many chunks
    with pytest.raises(EmptyDocumentError):
        service.ingest("a.txt", b"")
    assert service.list_documents() == []


def test_content_is_stored_verbatim_as_data(service: DocumentService) -> None:
    payload = "{{7*7}} __import__('os').system('echo hi') <script>x</script>"
    doc = service.ingest("a.txt", payload.encode(), chunk_size=500, chunk_overlap=0)
    assert service.get_chunks(doc.id)[0].text == payload


def test_documents_are_isolated(
    service: DocumentService, repo: InMemoryDocumentRepository
) -> None:
    a = service.ingest("a.txt", b"alpha")
    b = service.ingest("b.txt", b"bravo")
    (chunk_a,) = repo.get_chunks(a.id)
    (chunk_b,) = repo.get_chunks(b.id)

    assert repo.get_chunk(a.id, chunk_a.id) == chunk_a
    with pytest.raises(DocumentNotFoundError):
        repo.get_chunk(a.id, chunk_b.id)

    repo.delete(a.id)
    with pytest.raises(DocumentNotFoundError):
        repo.get_chunks(a.id)
    assert repo.get(b.id) == b
    assert repo.get_chunks(b.id) == [chunk_b]


def test_repository_rejects_foreign_chunks_and_duplicates(
    service: DocumentService, repo: InMemoryDocumentRepository
) -> None:
    a = service.ingest("a.txt", b"alpha")
    other = a.model_copy(update={"id": "other"})
    with pytest.raises(DocumentIsolationError):
        repo.add(other, repo.get_chunks(a.id))
    with pytest.raises(DocumentNotFoundError):
        repo.get("other")
    with pytest.raises(DuplicateDocumentError):
        repo.add(a, [])


def test_returned_data_cannot_mutate_store(
    service: DocumentService, repo: InMemoryDocumentRepository
) -> None:
    doc = service.ingest("a.txt", b"alpha")
    chunks = repo.get_chunks(doc.id)
    with pytest.raises(ValidationError):
        chunks[0].text = "changed"  # type: ignore[misc]
    chunks.clear()
    assert len(repo.get_chunks(doc.id)) == 1
