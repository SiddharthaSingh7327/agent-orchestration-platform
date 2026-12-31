"""REST API route for semantic retrieval (API v1)."""

from fastapi import APIRouter, Depends, HTTPException

from app.api.documents import to_http_error
from app.core.container import get_document_service
from app.documents.exceptions import DocumentError
from app.documents.service import DocumentService
from app.embeddings.exceptions import EmbeddingError
from app.retrieval.schemas import RetrievalRequest, RetrievalResponse

router = APIRouter(prefix="/api/v1/retrieval", tags=["retrieval"])


@router.post("/search", response_model=RetrievalResponse)
async def search(
    request: RetrievalRequest,
    service: DocumentService = Depends(get_document_service),
) -> RetrievalResponse:
    """Return the chunks most similar to the query, with citation metadata."""
    if service.retrieval is None:
        raise HTTPException(status_code=503, detail="Retrieval is not configured.")
    try:
        return await service.search(request)
    except (DocumentError, EmbeddingError) as exc:
        raise to_http_error(exc) from None
