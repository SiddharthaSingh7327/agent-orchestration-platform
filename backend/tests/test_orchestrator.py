"""Tests for the Orchestrator."""

import pytest

from app.agents.registry import AgentNotFoundError, AgentRegistry
from app.models.schemas import AgentRequest, AgentStatus
from app.services.orchestrator import Orchestrator
from app.services.router import KeywordRouter
from tests.conftest import FailingAgent, MockAgent


def build_orchestrator(*agents: object) -> Orchestrator:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)  # type: ignore[arg-type]
    return Orchestrator(registry=registry, router=KeywordRouter())


@pytest.mark.anyio
async def test_run_routes_and_executes() -> None:
    orchestrator = build_orchestrator(MockAgent(name="rag"))
    response = await orchestrator.run(AgentRequest(query="explain the policy"))

    assert response.agent == "rag"
    assert response.status is AgentStatus.SUCCESS
    assert response.output == "rag:explain the policy"
    assert response.request_id
    assert response.latency_ms >= 0


@pytest.mark.anyio
async def test_explicit_agent_overrides_routing() -> None:
    orchestrator = build_orchestrator(MockAgent(name="sql"))
    # Query would route to rag, but we force the sql agent explicitly.
    response = await orchestrator.run(
        AgentRequest(query="anything at all", agent="sql")
    )
    assert response.agent == "sql"
    assert response.status is AgentStatus.SUCCESS


@pytest.mark.anyio
async def test_unavailable_agent_raises() -> None:
    orchestrator = build_orchestrator()  # empty registry
    with pytest.raises(AgentNotFoundError):
        await orchestrator.run(AgentRequest(query="explain the policy"))


@pytest.mark.anyio
async def test_execution_failure_is_captured() -> None:
    orchestrator = build_orchestrator(FailingAgent(name="rag"))
    response = await orchestrator.run(AgentRequest(query="explain the policy"))

    assert response.status is AgentStatus.ERROR
    assert "boom" in response.output
    assert response.latency_ms >= 0
