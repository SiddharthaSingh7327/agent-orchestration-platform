"""Request and response schemas for semantic retrieval."""

from pydantic import BaseModel, Field, field_validator

from app.documents.schemas import ChunkMetadata

MAX_TOP_K = 50


class RetrievalRequest(BaseModel):
    """A semantic search request.

    Attributes:
        query: Natural-language search text.
        top_k: Maximum results; defaults to ``RETRIEVAL_TOP_K``.
        min_score: Minimum cosine similarity; defaults to
            ``RETRIEVAL_MIN_SCORE`` (no threshold unless configured).
        document_ids: Restrict the search to these documents. Omit to search all.
    """

    query: str = Field(..., min_length=1, max_length=10_000)
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)
    min_score: float | None = Field(default=None, ge=-1.0, le=1.0)
    document_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("query")
    @classmethod
    def _query_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace only")
        return stripped


class RetrievedChunk(BaseModel):
    """One ranked result with its citation metadata."""

    rank: int
    chunk_id: str
    score: float
    text: str
    metadata: ChunkMetadata


class RetrievalResponse(BaseModel):
    """Ranked results plus the settings and model that produced them."""

    provider: str
    model: str
    top_k: int
    min_score: float | None
    results: list[RetrievedChunk]
