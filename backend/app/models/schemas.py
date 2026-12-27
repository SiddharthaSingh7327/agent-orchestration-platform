"""Pydantic schemas for agent requests and responses.

These models define the public data contract for the orchestration engine.
They are intentionally transport-agnostic: the FastAPI layer, the orchestrator,
and the tests all share the same types.
"""

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class AgentStatus(str, Enum):
    """Outcome of an agent execution."""

    SUCCESS = "success"
    ERROR = "error"


class AgentRequest(BaseModel):
    """Incoming request to run an agent.

    Attributes:
        query: The user's natural-language query. Must be non-empty.
        agent: Optional explicit agent name. When provided, routing is
            bypassed and this agent is used directly.
    """

    query: str = Field(..., min_length=1, description="Non-empty user query.")
    agent: str | None = Field(
        default=None,
        description="Optional explicit agent name to bypass routing.",
    )

    @field_validator("query")
    @classmethod
    def _query_must_not_be_blank(cls, value: str) -> str:
        """Reject queries that are empty or only whitespace."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace only")
        return stripped


class AgentResponse(BaseModel):
    """Result of running an agent.

    Attributes:
        request_id: Unique identifier for this execution.
        agent: Name of the agent that handled the request.
        status: Whether execution succeeded or failed.
        output: The agent's textual output (or an error message).
        latency_ms: Wall-clock execution time in milliseconds.
    """

    request_id: str
    agent: str
    status: AgentStatus
    output: str
    latency_ms: float


class AgentListResponse(BaseModel):
    """List of registered agent names.

    Attributes:
        agents: Sorted names of all agents currently registered.
    """

    agents: list[str]
