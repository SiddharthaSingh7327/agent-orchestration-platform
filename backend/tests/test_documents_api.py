"""Integration tests for the document REST endpoints."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.container import get_document_service
from app.documents.repository import InMemoryDocumentRepository
from app.documents.service import DocumentService, IngestionLimits
from app.main import app
from tests.conftest import make_pdf

URL = "/api/v1/documents"
MAX_BYTES = 20_000


@pytest.fixture
def client() -> Iterator[TestClient]:
    service = DocumentService(
        InMemoryDocumentRepository(),
        limits=IngestionLimits(max_upload_bytes=MAX_BYTES),
    )
    app.dependency_overrides[get_document_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def _upload(
    client: TestClient,
    name: str = "notes.txt",
    content: bytes = b"hello world",
    mime: str = "text/plain",
    **form: int,
):
    return client.post(URL, files={"file": (name, content, mime)}, data=form)


def test_upload_list_and_delete(client: TestClient) -> None:
    assert client.get(URL).json() == {"documents": []}

    created = _upload(client)
    assert created.status_code == 201
    doc = created.json()
    assert doc["filename"] == "notes.txt"
    assert doc["file_type"] == "text"
    assert doc["chunk_count"] == 1

    assert client.get(URL).json() == {"documents": [doc]}

    deleted = client.delete(f"{URL}/{doc['id']}")
    assert deleted.status_code == 204
    assert client.get(URL).json() == {"documents": []}
    assert client.get(f"{URL}/{doc['id']}/chunks").status_code == 404


def test_pdf_upload_exposes_page_metadata(client: TestClient) -> None:
    doc = _upload(client, "guide.pdf", make_pdf("One", "Two"), "application/pdf").json()
    assert doc["page_count"] == 2

    body = client.get(f"{URL}/{doc['id']}/chunks").json()
    assert body["document_id"] == doc["id"]
    assert [c["metadata"]["page_number"] for c in body["chunks"]] == [1, 2]
    assert {c["metadata"]["source_filename"] for c in body["chunks"]} == {"guide.pdf"}


def test_chunking_can_be_set_per_upload(client: TestClient) -> None:
    doc = _upload(client, content=b"x" * 100, chunk_size=40, chunk_overlap=10).json()
    assert (doc["chunk_size"], doc["chunk_overlap"], doc["chunk_count"]) == (40, 10, 3)


def test_deleting_one_document_keeps_others(client: TestClient) -> None:
    a = _upload(client, "a.txt", b"alpha").json()
    b = _upload(client, "b.txt", b"bravo").json()
    client.delete(f"{URL}/{a['id']}")
    assert client.get(URL).json() == {"documents": [b]}
    chunks = client.get(f"{URL}/{b['id']}/chunks").json()["chunks"]
    assert [c["text"] for c in chunks] == ["bravo"]


def test_unknown_document_returns_404(client: TestClient) -> None:
    assert client.delete(f"{URL}/missing").status_code == 404
    assert client.get(f"{URL}/missing/chunks").status_code == 404


def test_missing_file_returns_422(client: TestClient) -> None:
    assert client.post(URL).status_code == 422


@pytest.mark.parametrize(
    ("name", "content", "mime", "status"),
    [
        ("a.exe", b"MZ", "application/octet-stream", 415),
        ("a.txt", b"hi", "image/png", 415),
        ("a.txt", b"", "text/plain", 422),
        ("a.txt", b"   ", "text/plain", 422),
        ("a.txt", b"\xff\xfe", "text/plain", 422),
        ("a.pdf", b"%PDF-1.7 PRIVATE-MARKER", "application/pdf", 422),
        ("a.txt", b"x" * (MAX_BYTES + 1), "text/plain", 413),
        ("a.txt", b"x" * 200_000, "text/plain", 413),
    ],
)
def test_invalid_uploads_are_rejected(
    client: TestClient, name: str, content: bytes, mime: str, status: int
) -> None:
    response = _upload(client, name, content, mime)
    assert response.status_code == status
    assert "PRIVATE-MARKER" not in response.text
    assert client.get(URL).json() == {"documents": []}


def test_oversized_streamed_upload_is_rejected(client: TestClient) -> None:
    def body() -> Iterator[bytes]:
        for _ in range(20):
            yield b"x" * 10_000

    response = client.post(
        URL,
        content=body(),
        headers={"content-type": "multipart/form-data; boundary=abc"},
    )
    assert response.status_code == 413


def test_invalid_chunking_returns_422(client: TestClient) -> None:
    response = _upload(client, chunk_size=10, chunk_overlap=10)
    assert response.status_code == 422
