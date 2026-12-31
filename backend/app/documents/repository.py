"""In-memory document repository with document-level isolation.

Each document and its chunks live in a separate entry keyed by document ID.
Chunks can only be read through their owning document's ID, and deleting one
document never affects another. Contents are lost when the process exits.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass

from app.documents.exceptions import (
    DocumentIsolationError,
    DocumentNotFoundError,
    DuplicateDocumentError,
)
from app.documents.schemas import Document, DocumentChunk


@dataclass(frozen=True)
class _StoredDocument:
    document: Document
    chunks: dict[str, DocumentChunk]


class InMemoryDocumentRepository:
    """Thread-safe store of documents and their chunks."""

    def __init__(self) -> None:
        self._store: dict[str, _StoredDocument] = {}
        self._lock = threading.Lock()

    def add(self, document: Document, chunks: Sequence[DocumentChunk]) -> None:
        """Store a document and its chunks atomically.

        Raises:
            DuplicateDocumentError: If the document ID is already stored.
            DocumentIsolationError: If a chunk belongs to another document or
                chunk IDs repeat.
        """
        by_id: dict[str, DocumentChunk] = {}
        for chunk in chunks:
            if chunk.metadata.document_id != document.id:
                raise DocumentIsolationError(
                    "A chunk does not belong to this document."
                )
            if chunk.id in by_id:
                raise DocumentIsolationError("Chunk IDs must be unique.")
            by_id[chunk.id] = chunk

        with self._lock:
            if document.id in self._store:
                raise DuplicateDocumentError("A document with this ID exists.")
            self._store[document.id] = _StoredDocument(document, by_id)

    def _entry(self, document_id: str) -> _StoredDocument:
        with self._lock:
            entry = self._store.get(document_id)
        if entry is None:
            raise DocumentNotFoundError("Document not found.")
        return entry

    def get(self, document_id: str) -> Document:
        """Return one document's metadata."""
        return self._entry(document_id).document

    def list_documents(self) -> list[Document]:
        """Return all documents in insertion order."""
        with self._lock:
            return [entry.document for entry in self._store.values()]

    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        """Return only the chunks owned by ``document_id``."""
        return list(self._entry(document_id).chunks.values())

    def get_chunk(self, document_id: str, chunk_id: str) -> DocumentChunk:
        """Return a chunk only if it belongs to ``document_id``."""
        chunk = self._entry(document_id).chunks.get(chunk_id)
        if chunk is None:
            raise DocumentNotFoundError("Chunk not found in this document.")
        return chunk

    def delete(self, document_id: str) -> None:
        """Remove one document and all of its chunks."""
        with self._lock:
            if self._store.pop(document_id, None) is None:
                raise DocumentNotFoundError("Document not found.")
