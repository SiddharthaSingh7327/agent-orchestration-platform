"""Common router interface.

All routers expose the same asynchronous :meth:`decide` method returning a
``RoutingDecision``. This keeps the orchestrator agnostic to which strategy is
in use (keyword, LLM, or hybrid).
"""

from abc import ABC, abstractmethod

from app.services.routing.schemas import RoutingDecision, RoutingStrategy


class BaseRouter(ABC):
    """Abstract router: turns a query into a :class:`RoutingDecision`."""

    #: The strategy this router implements.
    strategy: RoutingStrategy

    @abstractmethod
    async def decide(self, query: str) -> RoutingDecision:
        """Select an agent for the query and return a structured decision."""
        raise NotImplementedError
