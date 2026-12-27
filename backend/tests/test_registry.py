"""Tests for the AgentRegistry."""

import pytest

from app.agents.registry import (
    AgentNotFoundError,
    AgentRegistry,
    DuplicateAgentError,
)
from tests.conftest import MockAgent


def test_register_and_get() -> None:
    registry = AgentRegistry()
    agent = MockAgent(name="rag")
    registry.register(agent)
    assert registry.get("rag") is agent
    assert "rag" in registry
    assert len(registry) == 1


def test_list_agents_is_sorted() -> None:
    registry = AgentRegistry()
    registry.register(MockAgent(name="sql"))
    registry.register(MockAgent(name="rag"))
    assert registry.list_agents() == ["rag", "sql"]


def test_duplicate_registration_raises() -> None:
    registry = AgentRegistry()
    registry.register(MockAgent(name="rag"))
    with pytest.raises(DuplicateAgentError, match="rag"):
        registry.register(MockAgent(name="rag"))


def test_get_unknown_agent_raises() -> None:
    registry = AgentRegistry()
    with pytest.raises(AgentNotFoundError, match="missing"):
        registry.get("missing")
