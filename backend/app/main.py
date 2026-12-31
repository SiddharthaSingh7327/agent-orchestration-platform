"""Application entry point for the Agent Orchestration Platform backend.

This module creates a minimal FastAPI application. For now it only exposes a
health-check endpoint so the service can be started and verified. Additional
routers (agents, evaluation, etc.) will be wired in here as the platform grows.
"""

from fastapi import FastAPI

from app.api.documents import UploadSizeLimitMiddleware
from app.api.documents import router as documents_router
from app.api.retrieval import router as retrieval_router
from app.api.routes import router as api_router

app = FastAPI(
    title="Agent Orchestration Platform",
    description="A full-stack platform for building, executing, evaluating, "
    "and monitoring AI agents.",
    version="0.1.0",
)

app.include_router(api_router)
app.include_router(documents_router)
app.include_router(retrieval_router)
app.add_middleware(UploadSizeLimitMiddleware)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Return a simple status payload used for health checks.

    Returns:
        A JSON object of the form ``{"status": "ok"}``.
    """
    return {"status": "ok"}
