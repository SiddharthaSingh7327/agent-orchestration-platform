"""Document ingestion service: validate, extract, chunk, and store."""

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from app.documents.chunking import ChunkingConfig, split_text
from app.documents.exceptions import DocumentTooLargeError, EmptyDocumentError
from app.documents.extractors import (
    detect_document_type,
    extract_pdf,
    extract_text,
    sanitize_filename,
)
from app.documents.repository import InMemoryDocumentRepository
from app.documents.schemas import ChunkMetadata, Document, DocumentChunk, DocumentType


@dataclass(frozen=True)
class IngestionLimits:
    """Upper bounds applied to every upload."""

    max_upload_bytes: int = 10 * 1024 * 1024
    max_pages: int = 500
    max_text_chars: int = 10_000_000
    max_chunks: int = 20_000


class DocumentService:
    """Coordinates ingestion and access to stored documents."""

    def __init__(
        self,
        repository: InMemoryDocumentRepository,
        chunking: ChunkingConfig | None = None,
        limits: IngestionLimits | None = None,
    ) -> None:
        self._repository = repository
        self.chunking = chunking or ChunkingConfig()
        self.limits = limits or IngestionLimits()

    def too_large_error(self) -> DocumentTooLargeError:
        """Build the error used when an upload exceeds the size limit."""
        return DocumentTooLargeError(
            f"The file exceeds the upload limit of "
            f"{self.limits.max_upload_bytes} bytes."
        )

    def _resolve_chunking(
        self, chunk_size: int | None, chunk_overlap: int | None
    ) -> ChunkingConfig:
        return ChunkingConfig(
            chunk_size=self.chunking.chunk_size if chunk_size is None else chunk_size,
            chunk_overlap=(
                self.chunking.chunk_overlap if chunk_overlap is None else chunk_overlap
            ),
        )

    def ingest(
        self,
        filename: str | None,
        content: bytes,
        content_type: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Document:
        """Validate and store one uploaded document.

        Nothing is stored unless every step succeeds. Each PDF page is chunked
        separately so that every chunk cites exactly one page.

        Raises:
            DocumentError: If the upload or chunking settings are rejected.
        """
        safe_name = sanitize_filename(filename)
        file_type = detect_document_type(safe_name, content_type)
        chunking = self._resolve_chunking(chunk_size, chunk_overlap)

        if len(content) > self.limits.max_upload_bytes:
            raise self.too_large_error()
        if not content:
            raise EmptyDocumentError("The uploaded file is empty.")

        if file_type is DocumentType.PDF:
            extracted = extract_pdf(
                content, self.limits.max_pages, self.limits.max_text_chars
            )
        else:
            extracted = extract_text(content, self.limits.max_text_chars)

        document_id = uuid4().hex
        chunks: list[DocumentChunk] = []
        for page in extracted.pages:
            for span in split_text(page.text, chunking):
                index = len(chunks)
                if index >= self.limits.max_chunks:
                    raise DocumentTooLargeError(
                        f"The document would produce more than "
                        f"{self.limits.max_chunks} chunks. Increase chunk_size "
                        "or reduce chunk_overlap."
                    )
                chunks.append(
                    DocumentChunk(
                        id=f"{document_id}-{index:05d}",
                        text=span.text,
                        metadata=ChunkMetadata(
                            document_id=document_id,
                            source_filename=safe_name,
                            file_type=file_type,
                            page_number=page.page_number,
                            chunk_index=index,
                            start_char=span.start,
                            end_char=span.end,
                        ),
                    )
                )

        document = Document(
            id=document_id,
            filename=safe_name,
            file_type=file_type,
            size_bytes=len(content),
            page_count=extracted.page_count,
            character_count=sum(len(page.text) for page in extracted.pages),
            chunk_count=len(chunks),
            chunk_size=chunking.chunk_size,
            chunk_overlap=chunking.chunk_overlap,
            created_at=datetime.now(timezone.utc),
        )
        self._repository.add(document, chunks)
        return document

    def list_documents(self) -> list[Document]:
        """Return all stored documents."""
        return self._repository.list_documents()

    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        """Return the chunks of a single document."""
        return self._repository.get_chunks(document_id)

    def delete(self, document_id: str) -> None:
        """Delete one document and its chunks."""
        self._repository.delete(document_id)
