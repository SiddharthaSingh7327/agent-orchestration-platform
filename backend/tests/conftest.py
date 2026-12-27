"""Shared test fixtures and mock agents."""

import pytest

from app.agents.base import BaseAgent
from app.models.schemas import AgentRequest


class MockAgent(BaseAgent):
    """A trivial agent that echoes its name and the query."""

    async def execute(self, request: AgentRequest) -> str:
        return f"{self.name}:{request.query}"


class FailingAgent(BaseAgent):
    """An agent that always raises to exercise error handling."""

    async def execute(self, request: AgentRequest) -> str:
        raise RuntimeError("boom")


@pytest.fixture
def anyio_backend() -> str:
    """Run anyio-marked async tests on the asyncio backend only."""
    return "asyncio"


@pytest.fixture
def mock_agent() -> MockAgent:
    return MockAgent(name="rag")


@pytest.fixture
def failing_agent() -> FailingAgent:
    return FailingAgent(name="rag")
