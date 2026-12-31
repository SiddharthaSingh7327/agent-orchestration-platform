"""REST API routes for document ingestion (API v1)."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.container import get_document_service
from app.documents.exceptions import (
    DocumentError,
    DocumentNotFoundError,
    DocumentTooLargeError,
    StorageLimitError,
    UnsupportedFileTypeError,
)
from app.documents.schemas import ChunkListResponse, Document, DocumentListResponse
from app.documents.service import DocumentService
from app.embeddings.exceptions import EmbeddingError, InvalidEmbeddingInputError

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

# Allowance for multipart boundaries, headers, and form fields.
_MULTIPART_OVERHEAD_BYTES = 64 * 1024


def to_http_error(exc: DocumentError | EmbeddingError) -> HTTPException:
    """Map a document or embedding error to HTTP. Messages are safe to expose."""
    if isinstance(exc, InvalidEmbeddingInputError):
        code = 422
    elif isinstance(exc, EmbeddingError):
        code = 503
    elif isinstance(exc, UnsupportedFileTypeError):
        code = 415
    elif isinstance(exc, DocumentTooLargeError):
        code = 413
    elif isinstance(exc, StorageLimitError):
        code = 507
    elif isinstance(exc, DocumentNotFoundError):
        code = 404
    else:
        code = 422
    return HTTPException(status_code=code, detail=str(exc))


class UploadSizeLimitMiddleware:
    """Reject oversized upload requests before multipart parsing begins.

    FastAPI reads the whole multipart body before calling the endpoint, so the
    limit is enforced here on the raw request stream. The service then applies
    the exact limit to the file itself.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/") != router.prefix
        ):
            await self.app(scope, receive, send)
            return

        overrides = getattr(scope.get("app"), "dependency_overrides", {})
        service: DocumentService = overrides.get(
            get_document_service, get_document_service
        )()
        limit = service.limits.max_upload_bytes + _MULTIPART_OVERHEAD_BYTES
        rejection = JSONResponse(
            status_code=413, content={"detail": str(service.too_large_error())}
        )

        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            await rejection(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > limit:
                await rejection(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        pending: list[Message] = [
            {"type": "http.request", "body": bytes(body), "more_body": False}
        ]

        async def replay() -> Message:
            return pending.pop() if pending else await receive()

        await self.app(scope, replay, send)


@router.post("", response_model=Document, status_code=201)
async def upload_document(
    file: UploadFile = File(..., description="A .pdf or UTF-8 .txt file."),
    chunk_size: int | None = Form(
        default=None, description="Maximum chunk length in characters."
    ),
    chunk_overlap: int | None = Form(
        default=None, description="Overlap between chunks in characters."
    ),
    service: DocumentService = Depends(get_document_service),
) -> Document:
    """Upload, extract, chunk, and index a document.

    Parsing and embedding run in worker threads, off the event loop.
    """
    content = await file.read(service.limits.max_upload_bytes + 1)
    try:
        return await service.aingest(
            filename=file.filename,
            content=content,
            content_type=file.content_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except (DocumentError, EmbeddingError) as exc:
        raise to_http_error(exc) from None


@router.get("", response_model=DocumentListResponse)
def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """List metadata for all stored documents."""
    return DocumentListResponse(documents=service.list_documents())


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_document_chunks(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> ChunkListResponse:
    """List the chunks of a single document with their citation metadata."""
    try:
        chunks = service.get_chunks(document_id)
    except DocumentError as exc:
        raise to_http_error(exc) from None
    return ChunkListResponse(document_id=document_id, chunks=chunks)


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> Response:
    """Delete a document and all of its chunks."""
    try:
        service.delete(document_id)
    except DocumentError as exc:
        raise to_http_error(exc) from None
    return Response(status_code=204)
