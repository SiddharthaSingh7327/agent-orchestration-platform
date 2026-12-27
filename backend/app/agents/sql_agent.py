"""Mock Text-to-SQL agent.

Returns a deterministic, clearly-labelled mock response. No database connection
or query execution happens at this stage.
"""

from app.agents.base import BaseAgent
from app.models.schemas import AgentRequest
from app.services.router import SQL_AGENT


class SQLAgent(BaseAgent):
    """Mock Text-to-SQL agent that pretends to generate and run SQL."""

    def __init__(self) -> None:
        super().__init__(name=SQL_AGENT)

    async def execute(self, request: AgentRequest) -> str:
        return (
            f"[MOCK][SQL] Generated SQL for query: '{request.query}' -> "
            f"SELECT * FROM items LIMIT 5; (mock result: 5 rows)."
        )
