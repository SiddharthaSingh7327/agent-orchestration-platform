"""Integration tests: orchestrator + API with the new routing strategies."""

import pytest
from fastapi.testclient import TestClient

from app.agents.registry import AgentRegistry
from app.core.container import get_orchestrator
from app.llm.exceptions import ProviderTimeoutError
from app.main import app
from app.models.schemas import AgentRequest, AgentStatus
from app.services.orchestrator import Orchestrator
from app.services.routing.llm import LLMRouter
from tests.conftest import MockAgent, ScriptedLLMProvider


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    for name in ("rag", "sql", "search"):
        registry.register(MockAgent(name=name))
    return registry


@pytest.mark.anyio
async def test_orchestrator_uses_llm_routing() -> None:
    orchestrator = Orchestrator(
        registry=_registry(),
        router=LLMRouter(provider=ScriptedLLMProvider(text="sql")),
    )
    # Query has no SQL keywords; the LLM classifier decides "sql".
    response = await orchestrator.run(AgentRequest(query="anything ambiguous"))

    assert response.agent == "sql"
    assert response.status is AgentStatus.SUCCESS


@pytest.mark.anyio
async def test_explicit_agent_bypasses_llm_routing() -> None:
    # Provider would raise if called; explicit agent must skip routing entirely.
    orchestrator = Orchestrator(
        registry=_registry(),
        router=LLMRouter(provider=ScriptedLLMProvider(error=ProviderTimeoutError("t"))),
    )
    response = await orchestrator.run(
        AgentRequest(query="anything", agent="search")
    )
    assert response.agent == "search"
    assert response.status is AgentStatus.SUCCESS


def test_api_backward_compatible_keyword_routing() -> None:
    # Default app uses keyword routing; existing behavior is preserved.
    client = TestClient(app)
    response = client.post(
        "/api/v1/execute", json={"query": "show rows in the users table"}
    )
    assert response.status_code == 200
    assert response.json()["agent"] == "sql"


def test_api_returns_sanitized_502_on_llm_routing_failure() -> None:
    # Override the orchestrator dependency with an LLM-only router that fails.
    failing = Orchestrator(
        registry=_registry(),
        router=LLMRouter(provider=ScriptedLLMProvider(error=ProviderTimeoutError("t"))),
    )
    app.dependency_overrides[get_orchestrator] = lambda: failing
    try:
        client = TestClient(app)
        response = client.post("/api/v1/execute", json={"query": "ambiguous"})
        assert response.status_code == 502
        detail = response.json()["detail"]
        assert "routing" in detail.lower()
        # No upstream/internal details leaked.
        assert "Timeout" not in detail and "provider" not in detail.lower()
    finally:
        app.dependency_overrides.clear()
