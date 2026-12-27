"""Mock web search agent.

Returns a deterministic, clearly-labelled mock response. No real web requests
are made at this stage.
"""

from app.agents.base import BaseAgent
from app.models.schemas import AgentRequest
from app.services.router import SEARCH_AGENT


class SearchAgent(BaseAgent):
    """Mock web search agent that pretends to fetch web results."""

    def __init__(self) -> None:
        super().__init__(name=SEARCH_AGENT)

    async def execute(self, request: AgentRequest) -> str:
        return (
            f"[MOCK][SEARCH] Top mock web result for query: '{request.query}' -> "
            f"https://example.com/mock-result"
        )
