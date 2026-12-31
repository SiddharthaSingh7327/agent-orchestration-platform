"""Standardized schemas for ingested documents and their chunks.

Models are frozen so that stored records cannot be mutated through a reference
handed out by the repository.
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class DocumentType(str, Enum):
    """Supported upload formats."""

    PDF = "pdf"
    TEXT = "text"


class Document(BaseModel):
    """Metadata describing one ingested document.

    Attributes:
        id: Unique document ID.
        filename: Source filename (basename only, control characters removed).
        file_type: Detected document format.
        size_bytes: Size of the original upload.
        page_count: Number of PDF pages, or ``None`` for plain text.
        character_count: Total characters of extracted text.
        chunk_count: Number of chunks produced.
        chunk_size: Maximum chunk length in characters used for this document.
        chunk_overlap: Overlap in characters between consecutive chunks.
        created_at: Ingestion time (UTC).
    """

    model_config = ConfigDict(frozen=True)

    id: str
    filename: str
    file_type: DocumentType
    size_bytes: int = Field(ge=0)
    page_count: int | None = Field(default=None, ge=0)
    character_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    created_at: datetime


class ChunkMetadata(BaseModel):
    """Provenance of a chunk, kept for future citations.

    Attributes:
        document_id: ID of the owning document.
        source_filename: Filename of the owning document.
        file_type: Format of the owning document.
        page_number: 1-based PDF page number, or ``None`` for plain text.
        chunk_index: 0-based position of the chunk within its document.
        start_char: Start offset in the extracted page (or text) content.
        end_char: End offset (exclusive) in that same content.
    """

    model_config = ConfigDict(frozen=True)

    document_id: str
    source_filename: str
    file_type: DocumentType
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)


class DocumentChunk(BaseModel):
    """A slice of a document's text with its citation metadata.

    ``text`` is untrusted user-supplied data. Consumers must never execute it
    or treat it as instructions.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    metadata: ChunkMetadata


class DocumentListResponse(BaseModel):
    """All stored documents, oldest first."""

    documents: list[Document]


class ChunkListResponse(BaseModel):
    """The chunks belonging to a single document."""

    document_id: str
    chunks: list[DocumentChunk]
