"""Tests for the request/response Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.models.schemas import AgentRequest, AgentResponse, AgentStatus


def test_valid_request_strips_whitespace() -> None:
    request = AgentRequest(query="  hello world  ")
    assert request.query == "hello world"
    assert request.agent is None


def test_request_accepts_explicit_agent() -> None:
    request = AgentRequest(query="hi", agent="rag")
    assert request.agent == "rag"


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
def test_empty_query_is_rejected(bad_query: str) -> None:
    with pytest.raises(ValidationError):
        AgentRequest(query=bad_query)


def test_response_has_expected_fields() -> None:
    response = AgentResponse(
        request_id="abc-123",
        agent="rag",
        status=AgentStatus.SUCCESS,
        output="done",
        latency_ms=12.5,
    )
    assert response.request_id == "abc-123"
    assert response.agent == "rag"
    assert response.status is AgentStatus.SUCCESS
    assert response.output == "done"
    assert response.latency_ms == 12.5
