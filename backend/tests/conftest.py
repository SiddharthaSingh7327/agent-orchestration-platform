"""Shared test fixtures and mock agents."""

import pytest

from app.agents.base import BaseAgent
from app.llm.base import BaseLLMProvider
from app.llm.schemas import LLMRequest, LLMResponse
from app.models.schemas import AgentRequest


class MockAgent(BaseAgent):
    """A trivial agent that echoes its name and the query."""

    async def execute(self, request: AgentRequest) -> str:
        return f"{self.name}:{request.query}"


class FailingAgent(BaseAgent):
    """An agent that always raises to exercise error handling."""

    async def execute(self, request: AgentRequest) -> str:
        raise RuntimeError("boom")


class ScriptedLLMProvider(BaseLLMProvider):
    """An offline LLM provider returning canned text or raising a set error.

    Used to drive routing tests deterministically without any SDK or network.
    """

    def __init__(
        self,
        text: str = "rag",
        error: Exception | None = None,
        name: str = "mock",
        model: str = "router-model",
        usage: tuple[int | None, int | None, int | None] = (5, 1, 6),
    ) -> None:
        super().__init__(name=name, default_model=model)
        self._text = text
        self._error = error
        self._usage = usage

    async def generate(self, request: LLMRequest) -> LLMResponse:
        if self._error is not None:
            raise self._error
        input_tokens, output_tokens, total_tokens = self._usage
        return LLMResponse(
            text=self._text,
            provider=self.name,
            model=self.resolve_model(request),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=0.1,
            cost_usd=None,
        )


@pytest.fixture
def anyio_backend() -> str:
    """Run anyio-marked async tests on the asyncio backend only."""
    return "asyncio"


def make_pdf(*pages: str, password: str | None = None) -> bytes:
    """Build a synthetic in-memory PDF; an empty string yields a blank page."""
    import pymupdf

    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
        if password:
            return pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw=password,
                user_pw=password,
            )
        return pdf.tobytes()


@pytest.fixture(autouse=True)
def _no_real_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to load or download a real embedding model."""
    from app.embeddings.providers.sentence_transformer import (
        SentenceTransformerProvider,
    )

    def _blocked(self: SentenceTransformerProvider) -> None:
        pytest.fail("tests must not load a real embedding model")

    monkeypatch.setattr(SentenceTransformerProvider, "_build_encoder", _blocked)
