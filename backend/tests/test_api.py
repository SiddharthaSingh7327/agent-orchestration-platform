"""Integration tests for the REST API (API v1)."""

from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import AgentResponse

client = TestClient(app)


def test_list_agents() -> None:
    response = client.get("/api/v1/agents")
    assert response.status_code == 200
    assert response.json() == {"agents": ["rag", "search", "sql"]}


def test_automatic_sql_routing() -> None:
    response = client.post(
        "/api/v1/execute", json={"query": "show rows in the users table"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["agent"] == "sql"
    assert body["status"] == "success"
    assert "[MOCK][SQL]" in body["output"]


def test_automatic_search_routing() -> None:
    response = client.post(
        "/api/v1/execute", json={"query": "search the web for the latest news"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["agent"] == "search"
    assert "[MOCK][SEARCH]" in body["output"]


def test_default_rag_routing() -> None:
    response = client.post(
        "/api/v1/execute", json={"query": "explain the onboarding policy"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["agent"] == "rag"
    assert "[MOCK][RAG]" in body["output"]


def test_explicit_agent_selection_overrides_routing() -> None:
    # Query would route to rag, but we explicitly request the search agent.
    response = client.post(
        "/api/v1/execute",
        json={"query": "explain the onboarding policy", "agent": "search"},
    )
    assert response.status_code == 200
    assert response.json()["agent"] == "search"


def test_invalid_agent_selection_returns_404() -> None:
    response = client.post(
        "/api/v1/execute",
        json={"query": "anything", "agent": "does-not-exist"},
    )
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert "does-not-exist" in detail
    # Safe message only: the internal registry listing must not be leaked.
    assert "(available:" not in detail
    assert "rag" not in detail and "sql" not in detail


def test_empty_query_returns_422() -> None:
    response = client.post("/api/v1/execute", json={"query": "   "})
    assert response.status_code == 422


def test_missing_query_returns_422() -> None:
    response = client.post("/api/v1/execute", json={})
    assert response.status_code == 422


def test_response_matches_schema() -> None:
    response = client.post("/api/v1/execute", json={"query": "hello there"})
    assert response.status_code == 200
    # Parsing through the Pydantic model validates field names and types.
    parsed = AgentResponse.model_validate(response.json())
    assert parsed.request_id
    assert parsed.agent == "rag"
    assert parsed.status.value == "success"
    assert isinstance(parsed.latency_ms, float)
