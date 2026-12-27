"""Mock retrieval-augmented generation (RAG) agent.

Returns a deterministic, clearly-labelled mock response. No real retrieval,
embeddings, or LLM calls are performed at this stage.
"""

from app.agents.base import BaseAgent
from app.models.schemas import AgentRequest
from app.services.router import RAG_AGENT


class RAGAgent(BaseAgent):
    """Mock RAG agent that pretends to retrieve context and answer."""

    def __init__(self) -> None:
        super().__init__(name=RAG_AGENT)

    async def execute(self, request: AgentRequest) -> str:
        return (
            f"[MOCK][RAG] Retrieved 3 mock context snippets and generated an "
            f"answer for query: '{request.query}'."
        )
