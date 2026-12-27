"""Abstract base class for all agents.

Every concrete agent (RAG, Text-to-SQL, web search, ...) subclasses
``BaseAgent`` and implements the asynchronous :meth:`execute` method. Keeping a
single, minimal interface lets the registry, router, and orchestrator treat all
agents uniformly.
"""

from abc import ABC, abstractmethod

from app.models.schemas import AgentRequest


class BaseAgent(ABC):
    """Abstract agent with a name and an async execute method."""

    def __init__(self, name: str) -> None:
        """Store the agent's unique name.

        Args:
            name: Identifier used to register and route to this agent.
        """
        self.name = name

    @abstractmethod
    async def execute(self, request: AgentRequest) -> str:
        """Run the agent against a request and return its textual output.

        Args:
            request: The validated incoming request.

        Returns:
            The agent's output as a string.
        """
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return f"{type(self).__name__}(name={self.name!r})"
