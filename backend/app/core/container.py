"""Application container: builds and wires the orchestration components.

This module assembles the registry (with the three mock agents registered),
the keyword router, and the orchestrator. It exposes lightweight accessors used
as FastAPI dependencies so the same singletons are reused across requests.
"""

from functools import lru_cache

from app.agents.rag_agent import RAGAgent
from app.agents.registry import AgentRegistry
from app.agents.search_agent import SearchAgent
from app.agents.sql_agent import SQLAgent
from app.llm.providers.mock import MockLLMProvider
from app.llm.registry import LLMProviderRegistry
from app.services.orchestrator import Orchestrator
from app.services.router import KeywordRouter


def build_registry() -> AgentRegistry:
    """Create a registry with all built-in mock agents registered."""
    registry = AgentRegistry()
    registry.register(RAGAgent())
    registry.register(SQLAgent())
    registry.register(SearchAgent())
    return registry


def build_llm_registry() -> LLMProviderRegistry:
    """Create an LLM provider registry with the offline mock provider."""
    registry = LLMProviderRegistry()
    registry.register(MockLLMProvider())
    return registry


@lru_cache(maxsize=1)
def get_registry() -> AgentRegistry:
    """Return the process-wide agent registry singleton."""
    return build_registry()


@lru_cache(maxsize=1)
def get_llm_registry() -> LLMProviderRegistry:
    """Return the process-wide LLM provider registry singleton."""
    return build_llm_registry()


@lru_cache(maxsize=1)
def get_orchestrator() -> Orchestrator:
    """Return the process-wide orchestrator singleton."""
    return Orchestrator(registry=get_registry(), router=KeywordRouter())
