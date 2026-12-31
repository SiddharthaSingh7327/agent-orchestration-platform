"""In-memory document repository with document-level isolation.

Each document and its chunks live in a separate entry keyed by document ID.
Chunks can only be read through their owning document's ID, and deleting one
document never affects another. Contents are lost when the process exits.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.documents.exceptions import (
    DocumentIsolationError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    StorageLimitError,
)
from app.documents.schemas import Document, DocumentChunk

if TYPE_CHECKING:
    from app.retrieval.vector_store import DocumentVectors, InMemoryVectorStore


@dataclass(frozen=True)
class _StoredDocument:
    document: Document
    chunks: dict[str, DocumentChunk]
    stored_chars: int


class InMemoryDocumentRepository:
    """Thread-safe store of documents and their chunks.

    When a vector store is attached, a document's vectors are written and
    removed together with the document under the same lock.
    """

    def __init__(
        self,
        max_documents: int | None = None,
        max_stored_chars: int | None = None,
        vector_store: "InMemoryVectorStore | None" = None,
    ) -> None:
        self.max_documents = max_documents
        self.max_stored_chars = max_stored_chars
        self._vector_store = vector_store
        self._store: dict[str, _StoredDocument] = {}
        self._stored_chars = 0
        self._lock = threading.Lock()

    def check_capacity(self, chunks: Sequence[DocumentChunk]) -> None:
        """Raise ``StorageLimitError`` if one more document would not fit."""
        self._check_capacity(sum(len(c.text) for c in chunks))

    def _check_capacity(self, chars: int) -> None:
        if self.max_documents is not None and len(self._store) >= self.max_documents:
            raise StorageLimitError(
                f"The limit of {self.max_documents} stored documents is reached. "
                "Delete documents to free space."
            )
        if (
            self.max_stored_chars is not None
            and self._stored_chars + chars > self.max_stored_chars
        ):
            raise StorageLimitError(
                "The total stored text limit would be exceeded. "
                "Delete documents to free space."
            )

    def add(
        self,
        document: Document,
        chunks: Sequence[DocumentChunk],
        vectors: "DocumentVectors | None" = None,
    ) -> None:
        """Store a document, its chunks, and its vectors atomically.

        Raises:
            DuplicateDocumentError: If the document ID is already stored.
            DocumentIsolationError: If a chunk belongs to another document or
                chunk IDs repeat.
            StorageLimitError: If a storage limit would be exceeded.
        """
        if self._vector_store is not None and (
            vectors is None or vectors.document_id != document.id
        ):
            raise DocumentIsolationError("Vectors for this document are required.")
        by_id: dict[str, DocumentChunk] = {}
        for chunk in chunks:
            if chunk.metadata.document_id != document.id:
                raise DocumentIsolationError(
                    "A chunk does not belong to this document."
                )
            if chunk.id in by_id:
                raise DocumentIsolationError("Chunk IDs must be unique.")
            by_id[chunk.id] = chunk

        chars = sum(len(c.text) for c in by_id.values())
        with self._lock:
            if document.id in self._store:
                raise DuplicateDocumentError("A document with this ID exists.")
            self._check_capacity(chars)
            if self._vector_store is not None and vectors is not None:
                # Atomic: raises before anything is stored.
                self._vector_store.add(vectors)
            self._store[document.id] = _StoredDocument(document, by_id, chars)
            self._stored_chars += chars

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
        """Remove one document with all of its chunks and vectors."""
        with self._lock:
            entry = self._store.pop(document_id, None)
            if entry is None:
                raise DocumentNotFoundError("Document not found.")
            self._stored_chars -= entry.stored_chars
            if self._vector_store is not None:
                self._vector_store.delete(document_id)
