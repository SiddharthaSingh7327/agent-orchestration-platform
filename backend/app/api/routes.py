"""REST API routes for the orchestration engine (API v1).

Exposes endpoints to list registered agents and to execute a request through
the orchestrator. The orchestrator, registry, and router are reused as-is via
dependency injection; this layer only adapts them to HTTP.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from app.agents.registry import AgentNotFoundError, AgentRegistry
from app.core.container import get_orchestrator, get_registry
from app.models.schemas import AgentListResponse, AgentRequest, AgentResponse
from app.services.orchestrator import Orchestrator

router = APIRouter(prefix="/api/v1", tags=["agents"])


@router.get("/agents", response_model=AgentListResponse)
def list_agents(
    registry: AgentRegistry = Depends(get_registry),
) -> AgentListResponse:
    """Return the names of all registered agents."""
    return AgentListResponse(agents=registry.list_agents())


@router.post("/execute", response_model=AgentResponse)
async def execute(
    request: AgentRequest,
    orchestrator: Orchestrator = Depends(get_orchestrator),
) -> AgentResponse:
    """Execute a request via automatic routing or explicit agent selection.

    Pydantic validates the body (e.g. empty queries yield HTTP 422). An
    explicitly requested but unregistered agent yields HTTP 404.
    """
    try:
        return await orchestrator.run(request)
    except AgentNotFoundError:
        # Return a safe, generic message; do not leak internal exception text.
        requested = request.agent or "selected by routing"
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Requested agent '{requested}' is not available.",
        ) from None
