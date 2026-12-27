"""In-memory registry of available agents.

The registry is the single source of truth for which agents exist. The
orchestrator looks agents up here by name. Registration and lookup failures
raise explicit, descriptive errors.
"""

from app.agents.base import BaseAgent


class DuplicateAgentError(Exception):
    """Raised when registering an agent whose name is already taken."""


class AgentNotFoundError(Exception):
    """Raised when requesting an agent that is not registered."""


class AgentRegistry:
    """Stores agents keyed by their unique name."""

    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        """Register an agent.

        Args:
            agent: The agent instance to add.

        Raises:
            DuplicateAgentError: If an agent with the same name exists.
        """
        if agent.name in self._agents:
            raise DuplicateAgentError(
                f"an agent named '{agent.name}' is already registered"
            )
        self._agents[agent.name] = agent

    def get(self, name: str) -> BaseAgent:
        """Retrieve an agent by name.

        Args:
            name: The agent's registered name.

        Returns:
            The matching agent instance.

        Raises:
            AgentNotFoundError: If no agent with that name is registered.
        """
        try:
            return self._agents[name]
        except KeyError:
            available = ", ".join(sorted(self._agents)) or "none"
            raise AgentNotFoundError(
                f"no agent named '{name}' is registered (available: {available})"
            ) from None

    def list_agents(self) -> list[str]:
        """Return the sorted names of all registered agents."""
        return sorted(self._agents)

    def __contains__(self, name: object) -> bool:
        return name in self._agents

    def __len__(self) -> int:
        return len(self._agents)
