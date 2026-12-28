"""Orchestrator that ties routing, the registry, and execution together.

The orchestrator is the single entry point for running a request end to end:

1. Determine the target agent (explicit override or keyword router).
2. Look the agent up in the registry.
3. Execute the agent while measuring wall-clock latency.
4. Return a structured :class:`AgentResponse`.
"""

import time
from uuid import uuid4

from app.agents.registry import AgentRegistry
from app.models.schemas import AgentRequest, AgentResponse, AgentStatus
from app.services.routing.base import BaseRouter


class Orchestrator:
    """Coordinates routing, registry lookup, and timed agent execution."""

    def __init__(self, registry: AgentRegistry, router: BaseRouter) -> None:
        """Create an orchestrator.

        Args:
            registry: Registry used to resolve agent names to instances.
            router: Router used to choose an agent when none is specified.
                Any :class:`BaseRouter` (keyword, LLM, or hybrid) works.
        """
        self._registry = registry
        self._router = router

    async def run(self, request: AgentRequest) -> AgentResponse:
        """Route, execute, and time a single request.

        Args:
            request: The validated incoming request.

        Returns:
            A structured response including the request id, chosen agent,
            status, output, and measured latency.

        Raises:
            AgentNotFoundError: If the selected agent is not registered.
            RoutingError: If LLM-only routing fails (propagated to the API).
        """
        # Step 1: choose an agent. An explicit agent bypasses routing entirely
        # (no LLM call); otherwise the configured router decides.
        if request.agent:
            agent_name = request.agent
        else:
            decision = await self._router.decide(request.query)
            agent_name = decision.agent

        # Step 2: resolve it (raises AgentNotFoundError with a clear message).
        agent = self._registry.get(agent_name)

        # Step 3: execute while measuring latency, capturing runtime failures.
        start = time.perf_counter()
        try:
            output = await agent.execute(request)
            status = AgentStatus.SUCCESS
        except Exception as exc:  # noqa: BLE001 - surface failure in response
            output = f"agent '{agent_name}' failed: {exc}"
            status = AgentStatus.ERROR
        latency_ms = (time.perf_counter() - start) * 1000

        # Step 4: assemble the structured response.
        return AgentResponse(
            request_id=str(uuid4()),
            agent=agent_name,
            status=status,
            output=output,
            latency_ms=round(latency_ms, 3),
        )
